"""Keeps a copy of the code and settings each training started with.

A training started here is copied just before it starts. One started in a terminal is copied when
its folder appears, a few seconds later. For a run without a copy, the code is taken out of git
when the run recorded its commit.
"""

import io
import json
import logging
import re
import shutil
import subprocess
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from pydantic import BaseModel

from .config import Config, EngineConfig
from .engines import EngineId, engine_config
from .origins import (
    Origin,
    RecordedCode,
    git,
    origin_of_run,
    recorded_code,
    registers,
    running_origin,
)
from .runs import CODE, RunLibrary, recorded_task
from .sources import CodeFile, project_folder

log = logging.getLogger(__name__)

SCAN_INTERVAL_S = 5
# A run found later than this may have started with other code than what is on disk now.
MAX_AGE_S = 300
MAX_DIFF_BYTES = 5 * 1024 * 1024


class SavedFile(BaseModel):
    name: str
    path: str
    own: bool
    module: str | None
    size_bytes: int


class GitState(BaseModel):
    folder: str
    commit: str
    branch: str
    subject: str
    # Changes to tracked files that were not committed, as a patch.
    diff: str
    # New files that git does not know yet; only their names.
    untracked: list[str]


class Snapshot(BaseModel):
    created_at: datetime
    # True: saved just before the training started. False: saved after its folder appeared.
    before_start: bool
    seconds_after_start: float | None
    # True: read from git later, at the commit that the run recorded. No time applies then.
    from_git: bool = False
    # Saved files that changed between the start and the copy, so they may differ from what ran.
    changed_since_start: list[str]
    command: list[str]
    environment: dict[str, str]
    files: list[SavedFile]
    git: list[GitState]
    packages: list[str]


class SnapshotView(BaseModel):
    snapshot: Snapshot | None
    # The copy that was made is of another checkout than the one that trained the run.
    wrong_copy: bool
    # Patches the training program wrote itself; the only code record of older runs.
    engine_diffs: dict[str, str]


def _git(folder: Path, *args: str) -> str:
    return git(folder, *args)[:MAX_DIFF_BYTES].decode("utf-8", errors="replace")


def git_state(folder: Path) -> GitState | None:
    try:
        top = Path(_git(folder, "rev-parse", "--show-toplevel").strip())
        return GitState(
            folder=str(top),
            commit=_git(top, "rev-parse", "HEAD").strip(),
            branch=_git(top, "rev-parse", "--abbrev-ref", "HEAD").strip(),
            subject=_git(top, "log", "-1", "--format=%s").strip(),
            diff=_git(top, "diff", "HEAD", "--no-ext-diff", "--no-color"),
            untracked=_git(
                top,
                "ls-files",
                "--others",
                "--exclude-standard",
                "--directory",
                "--no-empty-directory",
            ).splitlines()[:200],
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def installed_packages(config: EngineConfig) -> list[str]:
    names = set()
    for folder in config.root.glob(".venv/lib/python*/site-packages/*.dist-info"):
        name, _, version = folder.name.removesuffix(".dist-info").rpartition("-")
        names.add(f"{name}=={version}")
    return sorted(names, key=str.lower)


class SnapshotStore:
    def __init__(self, config: Config, runs: RunLibrary):
        self._config = config
        self._runs = runs
        # Only for jobs that have no run folder yet.
        self._root = config.server.state_dir / "snapshots"
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._recovering = Lock()
        self._next_scan = 0.0
        self._fitting: dict[str, bool] = {}
        self._origins: dict[str, Origin] = {}

    def _folder(self, run_id: str) -> Path:
        return self._runs.path(run_id) / CODE

    # Saving -----------------------------------------------------------------------------------

    def before_job(
        self, job_id: int, run_name: str, origin: Origin, command: list[str], env: dict[str, str]
    ) -> None:
        """Copy the code for a job that is about to start. Its run folder does not exist yet."""
        folder = self._root / f"job-{job_id}"
        shutil.rmtree(folder, ignore_errors=True)
        self._save(folder, origin, command=command, environment=env)
        (folder / "run-name").write_text(run_name, encoding="utf-8")

    def attach(self, job_id: int, run_id: str) -> None:
        """Give a job's copy to the run it turned into."""
        source, target = self._root / f"job-{job_id}", self._folder(run_id)
        partial = target.with_name(f".{target.name}.partial")
        with self._lock:
            if source.is_dir() and not target.exists():
                # The runs may be on another disk, where a folder cannot simply be renamed to.
                shutil.rmtree(partial, ignore_errors=True)
                shutil.copytree(source, partial)
                partial.rename(target)
                shutil.rmtree(source)

    def tick(self) -> None:
        """Copy the code for trainings that were started somewhere else."""
        if time.monotonic() < self._next_scan:
            return
        self._next_scan = time.monotonic() + SCAN_INTERVAL_S
        pending = [path.read_text(encoding="utf-8") for path in self._root.glob("job-*/run-name")]
        for engine, run in self._runs.folders():
            target = run / CODE
            if target.exists() or any(run.name.endswith(f"_{name}") for name in pending):
                continue
            started = self._started_at(run)
            if started is None or not 0 <= time.time() - started <= MAX_AGE_S:
                continue
            try:
                self._save(target, self._origin_at_start(engine, run, started), started=started)
            except OSError:
                log.exception("Could not save the code of %s", run)

    def _origin_at_start(self, engine: EngineId, run: Path, started: float) -> Origin:
        config = engine_config(self._config, engine)
        if engine == "isaaclab":
            return running_origin(config, recorded_task(run), started)
        return origin_of_run(engine, config, run, None)

    @staticmethod
    def _started_at(run: Path) -> float | None:
        match = re.match(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", run.name)
        return datetime.strptime(match[0], "%Y-%m-%d_%H-%M-%S").timestamp() if match else None

    def _save(
        self,
        target: Path,
        origin: Origin,
        started: float | None = None,
        command: list[str] | None = None,
        environment: dict[str, str] | None = None,
    ) -> None:
        cfg = origin.config
        now = time.time()
        # Build it aside, so that a copy that exists is always complete.
        partial = target.with_name(f".{target.name}.partial")
        shutil.rmtree(partial, ignore_errors=True)
        saved, changed, repositories = [], [], {}
        for file in origin.files():
            try:
                data = file.path.read_bytes()
                modified = file.path.stat().st_mtime
            except OSError:
                continue  # removed while copying
            if started is not None and modified > started:
                changed.append(file.name)
            saved.append(self._write_file(partial, file, data))
            if file.own and not repositories:
                repositories[project_folder(file.path.parent)] = None
        repositories[cfg.root] = None
        states: dict[str, GitState] = {}
        for folder in repositories:
            if state := git_state(folder):
                states[state.folder] = state
        snapshot = Snapshot(
            created_at=datetime.now(UTC),
            before_start=started is None,
            seconds_after_start=None if started is None else round(now - started, 1),
            changed_since_start=changed,
            command=command or [],
            environment=environment or {},
            files=saved,
            git=list(states.values()),
            packages=installed_packages(cfg),
        )
        self._finish(partial, target, snapshot)

    @staticmethod
    def _write_file(folder: Path, file: CodeFile, data: bytes) -> SavedFile:
        copy = folder / "files" / file.name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(data)
        return SavedFile(
            name=file.name,
            path=str(file.path),
            own=file.own,
            module=file.module,
            size_bytes=len(data),
        )

    def _finish(self, partial: Path, target: Path, snapshot: Snapshot) -> None:
        partial.mkdir(parents=True, exist_ok=True)
        (partial / "snapshot.json").write_text(snapshot.model_dump_json(indent=1), encoding="utf-8")
        with self._lock:
            if not target.exists():
                partial.rename(target)
        shutil.rmtree(partial, ignore_errors=True)

    # Reading ----------------------------------------------------------------------------------

    def get(self, run_id: str) -> Snapshot | None:
        """The code a run was trained with, or None when it is not known."""
        run = self._runs.path(run_id)  # also checks that the id is a run's, and not a path
        snapshot = self._read(run_id)
        if snapshot and self._fits(run_id, run, snapshot):
            return snapshot
        with self._recovering:  # the page asks for several things at once
            snapshot = self._read(run_id)
            if snapshot and snapshot.from_git:
                return snapshot
            return self._read(run_id) if self._recover(run_id, run) else None

    def _read(self, run_id: str) -> Snapshot | None:
        try:
            text = (self._folder(run_id) / "snapshot.json").read_text(encoding="utf-8")
            return Snapshot.model_validate_json(text)
        except (OSError, ValueError):
            return None

    def _fits(self, run_id: str, run: Path, snapshot: Snapshot) -> bool:
        """Copies made by older versions are always of the configured checkout, even when another
        one trained the run."""
        if snapshot.before_start or snapshot.from_git:
            return True
        if run_id not in self._fitting:
            self._fitting[run_id] = self._is_of_run(run_id, run, snapshot)
        return self._fitting[run_id]

    def _is_of_run(self, run_id: str, run: Path, snapshot: Snapshot) -> bool:
        engine: EngineId = run_id.split("~")[0]
        config, task = engine_config(self._config, engine), recorded_task(run)
        own = [CodeFile(f.name, Path(f.path), True, f.module) for f in snapshot.files if f.own]
        if engine == "mjlab":
            root = origin_of_run(engine, config, run, None).config.root
            return root == config.root or any(f.path.is_relative_to(root) for f in own)
        if task is None:
            return True
        return registers(own, read_texts(own, self._folder(run_id) / "files"), task)

    def _recover(self, run_id: str, run: Path) -> bool:
        """Take the run's code out of git. Replaces a copy of the wrong checkout."""
        if not any(run.glob("git/*.diff")):
            return False
        with TemporaryDirectory() as scratch:
            code = recorded_code(self.origin(run_id), run, Path(scratch))
        if code is None:
            return False
        target = self._folder(run_id)
        partial = target.with_name(f".{target.name}.recovered")
        shutil.rmtree(partial, ignore_errors=True)
        snapshot = self._recovered_snapshot(partial, code)
        with self._lock:
            shutil.rmtree(target, ignore_errors=True)
        self._finish(partial, target, snapshot)
        return True

    def _recovered_snapshot(self, partial: Path, code: RecordedCode) -> Snapshot:
        state = GitState(
            folder=str(code.checkout),
            commit=code.commit,
            branch="",
            subject=_git(code.checkout, "log", "-1", "--format=%s", code.commit).strip(),
            diff="",
            untracked=[],
        )
        return Snapshot(
            created_at=datetime.now(UTC),
            before_start=False,
            seconds_after_start=None,
            from_git=True,
            changed_since_start=[],
            command=[],
            environment={},
            files=[self._write_file(partial, file, data) for file, data in code.files],
            git=[state],
            packages=[],
        )

    def origin(self, run_id: str) -> Origin:
        """Where the code of a run is on disk now."""
        origin = self._origins.get(run_id)
        if origin is None or origin.project is None:
            engine: EngineId = run_id.split("~")[0]
            run = self._runs.path(run_id)
            config = engine_config(self._config, engine)
            origin = origin_of_run(engine, config, run, recorded_task(run))
            self._origins[run_id] = origin
        return origin

    def other_checkout(self, run_id: str) -> str | None:
        """The project folder a run was trained from, when it is not the configured one."""
        used = self.origin(run_id).project
        usual = Origin(engine_config(self._config, run_id.split("~")[0])).project
        return str(used) if used and used != usual else None

    def view(self, run_id: str) -> SnapshotView:
        diffs = {}
        for path in sorted(self._runs.path(run_id).glob("git/*.diff")):
            with path.open("rb") as stream:
                diffs[path.name] = stream.read(MAX_DIFF_BYTES).decode("utf-8", errors="replace")
        snapshot = self.get(run_id)
        wrong = snapshot is None and self._read(run_id) is not None
        return SnapshotView(snapshot=snapshot, wrong_copy=wrong, engine_diffs=diffs)

    def files(self, run_id: str) -> tuple[list[CodeFile], dict[str, str]] | None:
        """The saved files and their text, or None when nothing was saved."""
        snapshot = self.get(run_id)
        if snapshot is None:
            return None
        files = [CodeFile(f.name, Path(f.path), f.own, f.module) for f in snapshot.files]
        return files, read_texts(files, self._folder(run_id) / "files")

    def text(self, run_id: str, name: str) -> str:
        snapshot = self.get(run_id)
        if snapshot is None or name not in {file.name for file in snapshot.files}:
            raise KeyError(name)
        path = self._folder(run_id) / "files" / name
        return path.read_text(encoding="utf-8", errors="replace")

    def archive(self, run_id: str) -> bytes:
        """Everything that was saved, with the run's settings, as a zip file."""
        if self.get(run_id) is None:
            raise KeyError(run_id)
        folder, buffer = self._folder(run_id), io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.name != "run-name":
                    archive.write(path, path.relative_to(folder))
            for path in sorted((self._runs.path(run_id) / "params").glob("*.yaml")):
                archive.write(path, Path("params", path.name))
            for state in json.loads((folder / "snapshot.json").read_text("utf-8"))["git"]:
                archive.writestr(f"git/{Path(state['folder']).name}.patch", state["diff"])
        return buffer.getvalue()


def read_texts(files: list[CodeFile], saved: Path | None = None) -> dict[str, str]:
    texts = {}
    for file in files:
        path = saved / file.name if saved else file.path
        try:
            texts[file.name] = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return texts
