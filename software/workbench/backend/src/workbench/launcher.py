"""Starts jobs so that they outlive the backend, and stops them again."""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Protocol

import psutil

WRAPPER = Path(__file__).with_name("job_wrapper.py")
STOP_TIMEOUT_S = 30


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


def _wrapper_command(job_dir: Path) -> list[str]:
    return [sys.executable, "-I", str(WRAPPER), str(job_dir)]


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
        unit = f"microduck-workbench-{name}-{int(time.time())}.service"
        command = ["systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}"]
        command += [f"--description=Microduck workbench {name}"]
        for prop in ("Type=exec", "KillSignal=SIGINT", f"TimeoutStopSec={STOP_TIMEOUT_S}"):
            command.append(f"--property={prop}")
        result = subprocess.run(
            [*command, "--", *_wrapper_command(job_dir)],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode:
            raise OSError(result.stderr.strip() or "systemd-run failed")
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
        process = subprocess.Popen(
            _wrapper_command(job_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        # The start time tells this process apart from a later one with the same number.
        return f"{process.pid}:{psutil.Process(process.pid).create_time():.2f}"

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
