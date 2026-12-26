"""Runs one job and records how it ended. Standard library only.

    python job_wrapper.py <job directory>

The job directory holds ``spec.json`` (argv, cwd, env). Output goes to ``output.log`` and the
exit code to ``exit.json``. This process is what systemd (or the backend) supervises, so the
result is recorded even while the backend is restarting.
"""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path


def main(job_dir: Path) -> int:
    # A stop signal reaches the whole group. Outlive the job so its exit code can be saved.
    # A handler, unlike SIG_IGN, is not inherited by the job itself.
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: None)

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
    sys.exit(main(Path(sys.argv[1])))
