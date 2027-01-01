"""Starts jobs so that they outlive the backend, and stops them again."""

import fcntl
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

import psutil

WRAPPER = Path(__file__).with_name("job_wrapper.py")
STOP_TIMEOUT_S = 30


log = logging.getLogger(__name__)


class LaunchPending(Exception):
    """The launch may have happened, and it is not yet known whether it did."""


@contextmanager
def _launch_lock(job_dir: Path) -> Iterator[None]:
    with (job_dir / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _save_launch(job_dir: Path, record: dict) -> None:
    temporary = job_dir / "launch.json.tmp"
    temporary.write_text(json.dumps(record), encoding="utf-8")
    os.replace(temporary, job_dir / "launch.json")


def has_launch(job_dir: Path) -> bool:
    return (job_dir / "launch.json").is_file()


def _prepare(launcher: str, name: str, job_dir: Path) -> tuple[str, str | None]:
    """Record the launch before starting anything, so a restart can find it."""
    job_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    handle = None
    if launcher == "systemd":
        where = hashlib.sha256(str(job_dir.resolve()).encode()).hexdigest()[:10]
        handle = f"microduck-workbench-{name}-{where}-{token[:12]}.service"
    with _launch_lock(job_dir):
        _save_launch(
            job_dir,
            {"token": token, "launcher": launcher, "handle": handle, "state": "starting"},
        )
    return token, handle


def process_start(pid: int) -> str | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    return stat.rsplit(")", 1)[1].split()[19]


def _process_handle(pid: int, started: str | None = None) -> str:
    try:
        process = psutil.Process(pid)
        if started is not None and process_start(pid) != started:
            return f"{pid}:0.00"
        return f"{pid}:{process.create_time():.2f}"
    except psutil.NoSuchProcess:
        return f"{pid}:0.00"


def _find_wrapper(job_dir: Path, token: str) -> str | None:
    for process in psutil.process_iter():
        try:
            args = process.cmdline()
            if (
                len(args) >= 5
                and Path(args[2]).name == "job_wrapper.py"
                and args[3] == str(job_dir)
                and args[4] == token
            ):
                return _process_handle(process.pid)
        except (psutil.Error, OSError):
            continue
    return None


def recover_launch(job_dir: Path) -> str | None:
    """Find a launch whose result was not saved. Never starts anything.

    If nothing started, cancel this launch so that a delayed wrapper cannot start it later.
    """
    try:
        with _launch_lock(job_dir):
            record = json.loads((job_dir / "launch.json").read_text(encoding="utf-8"))
            if record["state"] == "cancelled":
                return None
            if record["state"] == "started":
                if record["launcher"] == "systemd":
                    return str(record["handle"])
                return _process_handle(int(record["pid"]), record.get("started"))
            found = None
            if record["launcher"] == "systemd":
                result = subprocess.run(
                    [
                        "systemctl",
                        "--user",
                        "show",
                        str(record["handle"]),
                        "--property=LoadState,ActiveState",
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if result.returncode:
                    raise OSError(result.stderr.strip() or "systemctl failed")
                values = dict(
                    line.split("=", 1) for line in result.stdout.splitlines() if "=" in line
                )
                if values.get("LoadState") == "loaded" and values.get("ActiveState") not in (
                    "inactive",
                    "failed",
                    None,
                    "",
                ):
                    found = str(record["handle"])
            else:
                found = _find_wrapper(job_dir, record["token"])
            if found:
                return found
            record["state"] = "cancelled"
            _save_launch(job_dir, record)
            # The wrapper will not run, so remove the environment it would have removed.
            spec_file = job_dir / "spec.json"
            try:
                spec = json.loads(spec_file.read_text(encoding="utf-8"))
                if "env" in spec:
                    spec.pop("env")
                    spec_file.write_text(json.dumps(spec, indent=2), encoding="utf-8")
            except FileNotFoundError:
                pass
            return None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
        raise LaunchPending(f"無法確認是否已啟動，稍後再檢查：{error}") from error


def _after_uncertain_start(job_dir: Path, reason: str) -> str:
    handle = recover_launch(job_dir)
    if handle:
        log.warning("Launch reported an error (%s); continuing with %s", reason, handle)
        return handle
    raise OSError(f"無法啟動：{reason}")


class Launcher(Protocol):
    name: str

    def start(self, name: str, job_dir: Path) -> str:
        """Start the job and return a handle that stays valid after a backend restart."""

    def alive(self, handle: str) -> bool: ...

    def stop(self, handle: str) -> None:
        """Ask the job to stop, and kill it if it has not stopped after STOP_TIMEOUT_S."""


def job_environment() -> dict[str, str]:
    # The backend's own virtual environment, and a ROS setup's PYTHONPATH, must not leak in.
    dropped = {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"}
    env = {key: value for key, value in os.environ.items() if key not in dropped}
    home = Path.home()
    tools = [str(home / ".local" / "bin"), str(home / ".cargo" / "bin")]
    env["PATH"] = os.pathsep.join([env.get("PATH", os.defpath), *tools])
    env["PYTHONUNBUFFERED"] = "1"
    return env


def write_spec(job_dir: Path, argv: list[str], cwd: Path, extra_env: dict[str, str]) -> None:
    """Tell the wrapper what to run."""
    job_dir.mkdir(parents=True, exist_ok=True)
    spec = {"argv": argv, "cwd": str(cwd), "env": job_environment() | extra_env}
    path = job_dir / "spec.json"
    path.touch(mode=0o600)
    path.write_text(json.dumps(spec), encoding="utf-8")


ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def log_tail(path: Path) -> str:
    """The last lines a program printed, without colour codes."""
    try:
        data = path.read_bytes()[-8192:]
    except OSError:
        return ""
    return "\n".join(ANSI.sub("", data.decode("utf-8", errors="replace")).splitlines()[-30:])


def _wrapper_command(job_dir: Path, token: str) -> list[str]:
    return [sys.executable, "-I", str(WRAPPER), str(job_dir), token]


class SystemdLauncher:
    """One transient ``systemd --user`` service per job."""

    name = "systemd"

    @staticmethod
    def available() -> bool:
        try:
            result = subprocess.run(
                ["systemctl", "--user", "show", "--property=Version"],
                check=False,
                capture_output=True,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0

    def start(self, name: str, job_dir: Path) -> str:
        token, unit = _prepare(self.name, name, job_dir)
        assert unit is not None
        command = ["systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}"]
        command += [f"--description=Microduck workbench {name}"]
        for prop in ("Type=exec", "KillSignal=SIGINT", f"TimeoutStopSec={STOP_TIMEOUT_S}"):
            command.append(f"--property={prop}")
        try:
            result = subprocess.run(
                [*command, "--", *_wrapper_command(job_dir, token)],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (subprocess.TimeoutExpired, OSError) as error:
            reason = "啟動逾時" if isinstance(error, subprocess.TimeoutExpired) else str(error)
            return _after_uncertain_start(job_dir, reason)
        if result.returncode:
            return _after_uncertain_start(job_dir, result.stderr.strip() or "systemd-run failed")
        return unit

    def alive(self, handle: str) -> bool:
        result = subprocess.run(
            ["systemctl", "--user", "show", handle, "--property=ActiveState", "--value"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode:
            raise OSError(result.stderr.strip() or "systemctl failed")
        return result.stdout.strip() not in ("inactive", "failed", "")

    def stop(self, handle: str) -> None:
        subprocess.run(
            ["systemctl", "--user", "stop", "--no-block", handle],
            capture_output=True,
            timeout=10,
            check=True,
        )


class ProcessLauncher:
    """A detached process group, for systems without a systemd user session."""

    name = "process"

    def __init__(self) -> None:
        self._kill_at: dict[str, float] = {}

    def start(self, name: str, job_dir: Path) -> str:
        token, _ = _prepare(self.name, name, job_dir)
        try:
            process = subprocess.Popen(
                _wrapper_command(job_dir, token),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as error:
            return _after_uncertain_start(job_dir, str(error))
        # The start time tells this process apart from a later one with the same number.
        return _process_handle(process.pid)

    @staticmethod
    def _process(handle: str) -> psutil.Process | None:
        pid, created = handle.split(":")
        try:
            process = psutil.Process(int(pid))
            if abs(process.create_time() - float(created)) > 1:
                return None
            if process.status() == psutil.STATUS_ZOMBIE:
                process.wait(timeout=0)
                return None
            return process
        except (psutil.NoSuchProcess, psutil.TimeoutExpired):
            return None

    def alive(self, handle: str) -> bool:
        process = self._process(handle)
        if process is None:
            self._kill_at.pop(handle, None)
            return False
        if time.monotonic() > self._kill_at.get(handle, float("inf")):
            os.killpg(process.pid, signal.SIGKILL)
        return True

    def stop(self, handle: str) -> None:
        process = self._process(handle)
        if process is not None:
            os.killpg(process.pid, signal.SIGINT)
            self._kill_at[handle] = time.monotonic() + STOP_TIMEOUT_S


def make_launcher(kind: str) -> Launcher:
    if kind == "systemd" or (kind == "auto" and SystemdLauncher.available()):
        return SystemdLauncher()
    return ProcessLauncher()
