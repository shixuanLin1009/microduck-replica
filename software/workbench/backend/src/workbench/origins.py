"""Finds the copy of the code that a run was trained with.

The repository can be checked out more than once (``git worktree``), and a training started in a
terminal can use any of these checkouts:

- mjlab writes a run below the project that trained it. The configured log folder may only link to
  it, so the run's real path tells which project that is. The training program also records the
  commit, so the code can be read from git later.
- Isaac Lab writes every run below its own folder. Another checkout reaches it through PYTHONPATH,
  which only the running process knows. For a finished run the checkout that has its task and its
  functions is taken.
"""

import io
import os
import re
import subprocess
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

import psutil

from .config import Config, EngineConfig
from .engines import PACKAGE_ENV_VAR, EngineId
from .sources import (
    CodeFile,
    CodeIndex,
    find_module,
    library_files,
    live_files,
    project_files,
    project_folder,
    search_folders,
)

MAX_ARCHIVE_BYTES = 500 * 1024 * 1024
_COMMIT = re.compile(r"--- git commit ---\n([0-9a-f]{40})\n")


@dataclass(frozen=True)
class Origin:
    """Which project an engine takes the tasks from."""

    config: EngineConfig
    # Searched before the engine's own packages, as with PYTHONPATH.
    first: tuple[Path, ...] = ()

    @property
    def project(self) -> Path | None:
        """The folder of the task project."""
        package = find_module([*self.first, *search_folders(self.config)], self.config.project)
        return project_folder(package) if package else None

    def files(self) -> list[CodeFile]:
        return live_files(self.config, self.first)


@dataclass(frozen=True)
class Setup:
    """What it takes to run an engine with the code of one checkout."""

    # With the engine's settings for that checkout.
    config: Config
    root: Path
    first: tuple[Path, ...]
    package: str

    @staticmethod
    def of(config: Config, engine: EngineId, origin: Origin) -> "Setup":
        engines = config.engines.model_copy(update={engine: origin.config})
        return Setup(
            config.model_copy(update={"engines": engines}),
            origin.config.root,
            origin.first,
            origin.config.project,
        )

    def environment(self, *first: Path) -> dict[str, str]:
        """Extra variables. ``first`` comes before the checkout's own folders."""
        folders = os.pathsep.join(map(str, (*first, *self.first)))
        return {"PYTHONPATH": folders} if folders else {}

    def test_environment(self, *first: Path) -> dict[str, str]:
        """The same for the programs that play or test a policy."""
        return {PACKAGE_ENV_VAR: self.package} | self.environment(*first)


def git(folder: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-c", "core.fsmonitor=false", "-C", str(folder), *args],
        check=False,
        capture_output=True,
        timeout=20,
        # Never take the lock that the user's own git commands need.
        env=os.environ | {"GIT_OPTIONAL_LOCKS": "0"},
    )
    if result.returncode:
        raise OSError(result.stderr.decode(errors="replace").strip() or "git failed")
    return result.stdout


# In the folder of an mjlab run that was moved: the root of the checkout that trained it.
CHECKOUT_NOTE = "checkout.txt"


def mjlab_origin(config: EngineConfig, run: Path) -> Origin:
    if (noted := Path(_text(run / CHECKOUT_NOTE).strip())).is_absolute():
        # The checkout may have been removed since.
        root = noted if noted.is_dir() else config.root
        return Origin(config.model_copy(update={"root": root}))
    root = run.resolve().parents[3]  # <root>/logs/rsl_rl/<experiment>/<run>
    if root == config.root.resolve() or root / "logs" / "rsl_rl" != run.resolve().parents[1]:
        return Origin(config)
    return Origin(config.model_copy(update={"root": root}))


def running_origin(config: EngineConfig, task: str | None, started: float) -> Origin:
    """From the process of a training that started a moment ago."""
    found = []
    for process in psutil.process_iter():
        try:
            words = process.cmdline()
            named = _option(words, "--task")
            if named is None or (task and named != task) or process.create_time() > started + 1:
                continue
            if Path(process.cwd()).resolve() == config.root.resolve():
                found.append((process.create_time(), process.environ().get("PYTHONPATH", "")))
        except (psutil.Error, OSError):  # ended meanwhile, or belongs to someone else
            continue
    if not found:
        return Origin(config)
    folders = [Path(folder) for folder in max(found)[1].split(os.pathsep) if folder]
    return Origin(config, tuple(folder for folder in folders if folder.is_absolute()))


def _option(words: list[str], name: str) -> str | None:
    for index, word in enumerate(words):
        if word == name:
            return next(iter(words[index + 1 :]), None)
        if word.startswith(f"{name}="):
            return word.partition("=")[2]
    return None


def matching_origin(config: EngineConfig, task: str, env_text: str) -> Origin:
    """The checkout whose code has the task and most of the functions that the run names."""
    functions = set(re.findall(rf"\b({re.escape(config.project)}[\w.]*):(\w+)", env_text))
    best, most = Origin(config), -1
    for origin in checkouts(config):
        files = [f for f in project_files(origin.project, config.project) if f.module]
        texts = {file.module: _text(file.path) for file in files}
        if not registers(files, {file.name: texts[file.module] for file in files}, task):
            continue
        known = sum(
            bool(re.search(rf"^(def|class) {name}\b", texts.get(module, ""), re.MULTILINE))
            for module, name in functions
        )
        if known > most:
            best, most = origin, known
    return best


def checkouts(config: EngineConfig) -> Iterator[Origin]:
    """The configured checkout, and the others of the same repository."""
    here = Origin(config)
    if here.project is None:
        return
    yield here
    try:
        top = Path(git(here.project, "rev-parse", "--show-toplevel").decode().strip())
        listed = git(top, "worktree", "list", "--porcelain").decode()
        inside = here.project.resolve().relative_to(top)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return
    for folder in re.findall(r"^worktree (.+)$", listed, re.MULTILINE):
        for source in (Path(folder, inside, "src"), Path(folder, inside)):
            if Path(folder) != top and (source / config.project).is_dir():
                yield replace(here, first=(source,))
                break


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def registers(files: list[CodeFile], texts: dict[str, str], task: str) -> bool:
    """Whether the code has a task of this name."""
    likely = [file for file in files if "register" in texts.get(file.name, "")]
    return any(found.task == task for found in CodeIndex(likely, texts).registrations)


@dataclass(frozen=True)
class RecordedCode:
    """A run's code, taken out of git."""

    checkout: Path
    commit: str
    # Each file as it was on disk, with its content.
    files: list[tuple[CodeFile, bytes]]


def recorded_commit(run: Path, checkout: Path) -> str | None:
    """The commit a run was trained with, when nothing in the checkout differed from it."""
    try:
        text = (run / "git" / f"{checkout.name}.diff").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = _COMMIT.search(text)
    return found[1] if found and "working tree clean" in text else None


def recorded_code(origin: Origin, run: Path, scratch: Path) -> RecordedCode | None:
    """The code of a finished run, or None when its commit is not known. Uses an empty folder."""
    project = origin.project
    if project is None:
        return None
    try:
        checkout = Path(git(project, "rev-parse", "--show-toplevel").decode().strip())
        inside = PurePosixPath(project.resolve().relative_to(checkout))
        if (commit := recorded_commit(run, checkout)) is None:
            return None
        packed = git(checkout, "archive", "--format=tar", commit, "--", str(inside))
        if len(packed) > MAX_ARCHIVE_BYTES:
            return None
        with tarfile.open(fileobj=io.BytesIO(packed)) as archive:
            archive.extractall(scratch, filter="data")
    except (OSError, ValueError, tarfile.TarError, subprocess.TimeoutExpired):
        return None
    then = scratch / inside
    files = [
        (replace(file, path=project / file.path.relative_to(then)), file.path.read_bytes())
        for file in project_files(then, origin.config.project)
    ]
    # The engine's packages are not in this repository.
    files += [(file, file.path.read_bytes()) for file in library_files(origin.config)]
    return RecordedCode(checkout, commit, files)


def origin_of_run(engine: EngineId, config: EngineConfig, run: Path, task: str | None) -> Origin:
    """Where the code of a run is now."""
    if engine == "mjlab":
        return mjlab_origin(config, run)
    if task is None:
        return Origin(config)
    return matching_origin(config, task, _text(run / "params" / "env.yaml"))
