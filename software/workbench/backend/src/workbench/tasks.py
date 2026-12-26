"""Lists what can be trained, by reading the task packages.

A task that the code registers shows up on the page by itself, also when it only exists in another
checkout of the repository (``git worktree``). The configured checkout comes first, then the one
with the newest commit. The package may describe its skills in ``skill_tests.py``, see
``in_engine/skill_test.py``; their titles are read from there.
"""

import ast
import logging
import re
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from pydantic import BaseModel

from .config import Config
from .engines import EngineId, SettingsError, engine_config, skill_name, walks
from .origins import Origin, Setup, checkouts, git
from .sources import CodeFile, CodeIndex, project_files

log = logging.getLogger(__name__)

LOOK_AGAIN_S = 10.0
SKILL_TESTS = "skill_tests"


class TaskInfo(BaseModel):
    name: str
    # What the task package calls the skill, such as 跳躍.
    title: str | None = None
    # Walking takes commands, and is tested with walks and pushes.
    walks: bool
    # The project folder that has the task, when it is not the configured one.
    checkout: str | None = None


@dataclass(frozen=True)
class _Checkout:
    origin: Origin
    tasks: tuple[str, ...]
    titles: dict[str, str]


def skill_titles(text: str) -> dict[str, str]:
    """Titles in the ``SKILLS`` of a ``skill_tests.py``, read without running it."""
    titles = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            named = any(isinstance(t, ast.Name) and t.id == "SKILLS" for t in targets)
            if named and isinstance(node.value, ast.Dict):
                for name, skill in _entries(node.value):
                    for key, value in _entries(skill) if isinstance(skill, ast.Dict) else ():
                        if key == "title" and isinstance(value, ast.Constant):
                            titles[name] = str(value.value)
    return titles


def _entries(node: ast.Dict) -> Iterable[tuple[str, ast.expr]]:
    return (
        (key.value, value)
        for key, value in zip(node.keys, node.values, strict=True)
        if isinstance(key, ast.Constant)
    )


class TaskCatalog:
    def __init__(self, config: Config):
        self._config = config
        self._lock = Lock()
        self._found: dict[EngineId, tuple[float, list[_Checkout]]] = {}
        self._read: dict[Path, tuple[object, tuple[tuple[str, ...], dict[str, str]]]] = {}

    def tasks(self, engine: EngineId) -> list[TaskInfo]:
        found: dict[str, TaskInfo] = {}
        for number, checkout in enumerate(self._checkouts(engine)):
            for task in checkout.tasks:
                if task not in found:
                    found[task] = TaskInfo(
                        name=task,
                        title=checkout.titles.get(skill_name(task)),
                        walks=walks(task),
                        checkout=str(checkout.origin.project) if number else None,
                    )
        first = engine_config(self._config, engine).default_task
        return sorted(found.values(), key=lambda task: (task.name != first, not task.walks))

    def title(self, engine: EngineId, task: str) -> str | None:
        """From any checkout that describes the skill, also when the task itself is gone."""
        name = skill_name(task)
        titles = (checkout.titles.get(name) for checkout in self._checkouts(engine))
        return next((title for title in titles if title), None)

    def origin(self, engine: EngineId, task: str) -> Origin:
        """Where a new training of this task takes its code from. Refuses unknown tasks."""
        for checkout in self._checkouts(engine):
            if task in checkout.tasks:
                return checkout.origin
        raise SettingsError(f"訓練程式裡沒有這個任務：{task}")

    def setup(self, engine: EngineId, task: str) -> Setup:
        return Setup.of(self._config, engine, self.origin(engine, task))

    def _checkouts(self, engine: EngineId) -> list[_Checkout]:
        with self._lock:
            looked, found = self._found.get(engine, (0.0, []))
            if not looked or time.monotonic() - looked > LOOK_AGAIN_S:
                found = list(self._look(engine))
                self._found[engine] = (time.monotonic(), found)
        return found

    def _look(self, engine: EngineId) -> Iterable[_Checkout]:
        config = engine_config(self._config, engine)
        # mjlab writes its runs below the checkout that trains, where the workbench would not find
        # them. Isaac Lab has one folder for all.
        origins = list(checkouts(config)) if engine == "isaaclab" else [Origin(config)]
        for origin in [*origins[:1], *sorted(origins[1:], key=_committed, reverse=True)]:
            if (project := origin.project) is None:
                continue
            files = [f for f in project_files(project, config.project) if f.module]
            tasks, titles = self._read_package(project, files)
            wanted = tuple(t for t in tasks if re.search(config.task_filter, t))
            yield _Checkout(origin, wanted, titles)

    def _read_package(
        self, project: Path, files: list[CodeFile]
    ) -> tuple[tuple[str, ...], dict[str, str]]:
        """Reads the files again only after a change."""
        texts, stamp = {}, []
        for file in files:
            try:
                state = file.path.stat()
            except OSError:
                continue  # removed meanwhile
            stamp.append((file.path, state.st_mtime_ns, state.st_size))
        known = self._read.get(project)
        if known and known[0] == stamp:
            return known[1]
        for file in files:
            try:
                texts[file.name] = file.path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
        likely = [file for file in files if "register" in texts.get(file.name, "")]
        index = CodeIndex(likely, texts)
        titles = {}
        for file in files:
            if file.module.rpartition(".")[2] == SKILL_TESTS:
                try:
                    titles = skill_titles(texts.get(file.name, ""))
                except SyntaxError:
                    log.warning("Cannot read %s", file.path)
        result = tuple(dict.fromkeys(item.task for item in index.registrations)), titles
        self._read[project] = (stamp, result)
        return result


def _committed(origin: Origin) -> int:
    try:
        return int(git(origin.project, "log", "-1", "--format=%ct").strip() or 0)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0
