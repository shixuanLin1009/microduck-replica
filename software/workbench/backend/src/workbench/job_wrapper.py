"""Runs one job and records how it ended. Standard library only.

    python job_wrapper.py <job directory>

The job directory holds ``spec.json`` (argv, cwd, env). Output goes to ``output.log`` and the
exit code to ``exit.json``. This process is what systemd (or the backend) supervises, so the
result is recorded even while the backend is restarting.
"""

import fcntl
import json
import os
import signal
import subprocess
import sys
from pathlib import Path


def claim(job_dir: Path, token: str) -> bool:
    """Run a launch only once, and not after the backend has given it up."""
    with (job_dir / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = job_dir / "launch.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["token"] != token or record["state"] != "starting":
            return False
        pid = os.getpid()
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            started = stat.rsplit(")", 1)[1].split()[19]
        except OSError:
            started = None
        record.update(state="started", pid=pid, started=started)
        temporary = job_dir / "launch.json.tmp"
        temporary.write_text(json.dumps(record), encoding="utf-8")
        os.replace(temporary, path)
        return True


def main(job_dir: Path, token: str | None = None) -> int:
    # A stop signal reaches the whole group. Outlive the job so its exit code can be saved.
    # A handler, unlike SIG_IGN, is not inherited by the job itself.
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: None)

    if token is not None and not claim(job_dir, token):
        return 0

    spec_file = job_dir / "spec.json"
    spec = json.loads(spec_file.read_text(encoding="utf-8"))
    environment = spec.pop("env")
    # The environment can hold tokens, so it does not stay on disk once it has been read.
    spec_file.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    with (job_dir / "output.log").open("ab", buffering=0) as log:
        try:
            code = subprocess.Popen(
                spec["argv"],
                cwd=spec["cwd"],
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            ).wait()
        except OSError as error:
            log.write(f"Could not start the job: {error}\n".encode())
            code = 127
    temporary = job_dir / "exit.json.tmp"
    temporary.write_text(json.dumps({"code": code}), encoding="utf-8")
    os.replace(temporary, job_dir / "exit.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None))
