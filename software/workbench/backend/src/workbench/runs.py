"""Finds training runs on disk, whoever started them, and reads their settings."""

import json
import math
import os
import re
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock

import psutil
import yaml
from pydantic import BaseModel
from send2trash import send2trash

from .config import Config
from .engines import ENGINE_LABELS, CheckpointRef, EngineId, SettingsError, engine_config
from .events import ScalarStore, downsample
from .world import World, describe_world

REWARD_TAGS = ("Training/mean_reward", "Train/mean_reward")
LENGTH_TAGS = ("Training/mean_episode_length", "Train/mean_episode_length")
# Raise this when the facts kept about a run change, so that they are read again.
FACTS_VERSION = 2
# A run that changed this recently may still be training, whoever started it.
QUIET_SECONDS = 600
_CHECKPOINT = re.compile(r"model_(\d+)\.pt")
_RUN_ID = re.compile(r"(isaaclab|mjlab)~([\w.-]+)~([\w.-]+)", re.ASCII)
_RUN_DIR = re.compile(r"(\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d)(?:_(.+))?")


class _ConfigLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    """Reads the engines' YAML without running the Python objects named in it."""


def _plain(loader: yaml.Loader, _suffix: str, node: yaml.Node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return _suffix or node.value


_ConfigLoader.add_multi_constructor("tag:yaml.org,2002:python/", _plain)


def read_yaml(path: Path) -> dict:
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_ConfigLoader)
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


class RunSummary(BaseModel):
    id: str
    engine: EngineId
    engine_label: str
    experiment: str
    folder: str
    name: str
    # None when the training did not record it, as in mjlab.
    task: str | None
    # What the task package calls the skill, when it says so.
    task_title: str | None = None
    world: World
    started_at: datetime | None
    updated_at: datetime
    iterations_planned: int | None
    iteration: int | None
    reward: float | None
    episode_length: float | None
    checkpoints: int
    # Left out of the lists on the page. The files stay where they are.
    hidden: bool


class Checkpoint(BaseModel):
    file: str
    iteration: int
    size_bytes: int


class RewardTerm(BaseModel):
    name: str
    weight: float
    # A curriculum changes this weight during training, so a value set at the start is replaced.
    scheduled: bool


class RunDetail(BaseModel):
    summary: RunSummary
    path: str
    checkpoints: list[Checkpoint]
    tags: list[str]
    rewards: list[RewardTerm]
    agent_config: str


class MetricSeries(BaseModel):
    tag: str
    steps: list[int]
    values: list[float | None]


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _short(value: float) -> float | None:
    """Six digits are plenty for a curve and halve what is sent to the browser."""
    return float(f"{value:.6g}") if math.isfinite(value) else None


def reward_terms(env: dict) -> list[RewardTerm]:
    scheduled = set()
    for term in (env.get("curriculum") or {}).values():
        params = (term or {}).get("params") or {}
        if match := re.fullmatch(r"rewards\.(\w+)\.weight", str(params.get("address"))):
            scheduled.add(match[1])  # Isaac Lab
        if "weight_stages" in params:
            scheduled.add(params.get("reward_name"))  # mjlab
    return [
        RewardTerm(name=name, weight=term["weight"], scheduled=name in scheduled)
        for name, term in (env.get("rewards") or {}).items()
        if isinstance(term, dict) and isinstance(term.get("weight"), (int, float))
    ]


def _write(path: Path, text: str) -> None:
    """Replaces the file in one step, so that a crash cannot leave half of it."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


@lru_cache(maxsize=64)
def _settings(engine: EngineId, path: Path, _modified: float) -> tuple[list[RewardTerm], World]:
    """Settings files do not change, but are long and slow to read."""
    env = read_yaml(path)
    return reward_terms(env), describe_world(engine, env)


def recorded_task(run: Path) -> str | None:
    try:
        task = json.loads((run / "run.json").read_text(encoding="utf-8")).get("task")
    except (OSError, ValueError):
        return None  # mjlab does not write one
    return task if isinstance(task, str) else None


def _last_change(folder: Path) -> float:
    newest = folder.stat().st_mtime
    for path in folder.rglob("*"):
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:  # replaced meanwhile, or a broken link
            continue
    return newest


def _is_written(folder: Path) -> bool:
    """Whether a program has a file in the folder open for writing. TensorBoard only reads."""
    inside = str(folder) + os.sep
    for process in psutil.process_iter():
        try:
            for file in process.open_files():
                if file.path.startswith(inside) and getattr(file, "mode", "r") != "r":
                    return True
        except (psutil.Error, OSError):  # ended meanwhile, or belongs to someone else
            continue
    return False


class RunLibrary:
    def __init__(self, config: Config):
        self._config = config
        self._scalars = ScalarStore()
        self._cache_path = config.server.state_dir / "run-summaries.json"
        self._lock = Lock()
        self._hidden_path = config.server.state_dir / "hidden-runs.json"
        try:
            self._hidden = set(json.loads(self._hidden_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            self._hidden = set()
        try:
            self._cache = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._cache = {}

    def path(self, run_id: str) -> Path:
        """Folder of a run. Raises KeyError for anything that is not an existing run."""
        match = _RUN_ID.fullmatch(run_id)
        if not match or {".", ".."} & {match[2], match[3]}:
            raise KeyError(run_id)
        path = engine_config(self._config, match[1]).log_root / match[2] / match[3]
        if not (path / "params").is_dir():
            raise KeyError(run_id)
        return path

    def hide(self, run_id: str, hidden: bool) -> None:
        self.path(run_id)
        self._set_hidden(run_id, hidden)

    def _set_hidden(self, run_id: str, hidden: bool) -> None:
        with self._lock:
            changed = self._hidden | {run_id} if hidden else self._hidden - {run_id}
            if changed != self._hidden:
                _write(self._hidden_path, json.dumps(sorted(changed)))
                self._hidden = changed

    def trash(self, run_id: str) -> None:
        """Move a run to the trash of the desktop, from where it can be put back."""
        path = self.path(run_id)
        # An experiment's folder can be a link to another checkout. Only the run itself moves.
        path = path.parent.resolve() / path.name
        if path.is_symlink():
            raise SettingsError("這筆訓練的資料夾是一個連結，請在電腦上直接處理")
        # A training may close its files between two writes, so what counts first is the time.
        if time.time() - _last_change(path) < QUIET_SECONDS:
            minutes = QUIET_SECONDS // 60
            raise SettingsError(
                f"這筆訓練在 {minutes} 分鐘內還有更新，可能還在訓練中，所以沒有刪除。"
                f"確定已經結束的話，請過 {minutes} 分鐘再刪除"
            )
        if _is_written(path):
            raise SettingsError("有程式正在寫入這筆訓練，可能還在訓練中，所以沒有刪除")
        try:
            send2trash(path)
        except OSError as error:
            raise SettingsError(f"沒辦法移到垃圾桶：{error}") from error
        self._set_hidden(run_id, False)

    def checkpoint(self, ref: CheckpointRef) -> Path:
        try:
            path = self.path(ref.run_id) / ref.file
        except KeyError:
            raise SettingsError("找不到這個檢查點的訓練紀錄") from None
        if not path.is_file():
            raise SettingsError(f"找不到檢查點 {ref.file}")
        return path

    def newest_checkpoint(self, run_id: str) -> CheckpointRef | None:
        found = [
            int(m[1])
            for p in self.path(run_id).glob("model_*.pt")
            if (m := _CHECKPOINT.fullmatch(p.name))
        ]
        return CheckpointRef(run_id=run_id, file=f"model_{max(found)}.pt") if found else None

    def folders(self) -> list[tuple[EngineId, Path]]:
        return [
            (engine, params.parent)
            for engine in ENGINE_LABELS
            for params in engine_config(self._config, engine).log_root.glob("*/*/params")
        ]

    def summaries(self) -> list[RunSummary]:
        runs = [self._summary(engine, path) for engine, path in self.folders()]
        self._save_cache({run.id for run in runs})
        return sorted(runs, key=lambda run: run.updated_at, reverse=True)

    def find_by_suffix(self, engine: EngineId, name: str) -> str | None:
        """Run whose folder ends in the unique name that a job was given."""
        for params in engine_config(self._config, engine).log_root.glob(f"*/*_{name}/params"):
            return self.run_id(engine, params.parent)
        return None

    @staticmethod
    def run_id(engine: EngineId, path: Path) -> str:
        return f"{engine}~{path.parent.name}~{path.name}"

    def detail(self, run_id: str) -> RunDetail:
        path = self.path(run_id)
        checkpoints = [
            Checkpoint(file=p.name, iteration=int(m[1]), size_bytes=p.stat().st_size)
            for p in path.glob("model_*.pt")
            if (m := _CHECKPOINT.fullmatch(p.name))
        ]
        agent = path / "params" / "agent.yaml"
        return RunDetail(
            summary=self._summary(run_id.split("~")[0], path),
            path=str(path),
            checkpoints=sorted(checkpoints, key=lambda c: c.iteration, reverse=True),
            tags=self._scalars.tags(path),
            rewards=self.rewards(run_id),
            agent_config=agent.read_text(encoding="utf-8") if agent.is_file() else "",
        )

    def rewards(self, run_id: str) -> list[RewardTerm]:
        return self._settings(run_id.split("~")[0], self.path(run_id))[0]

    @staticmethod
    def _settings(engine: EngineId, folder: Path) -> tuple[list[RewardTerm], World]:
        path = folder / "params" / "env.yaml"
        try:
            return _settings(engine, path, path.stat().st_mtime)
        except OSError:
            return [], World()

    def metrics(self, run_id: str, tags: list[str], max_points: int) -> list[MetricSeries]:
        scalars = self._scalars.load(self.path(run_id), tags)
        result = []
        for tag in tags:
            if tag in scalars:
                steps, values = downsample(scalars[tag], max_points)
                result.append(
                    MetricSeries(tag=tag, steps=steps, values=[_short(v) for v in values])
                )
        return result

    def last_values(self, run_id: str, prefix: str, count: int) -> dict[str, list[float]]:
        """The newest points of every curve whose name starts with ``prefix``."""
        scalars = self._scalars.load(self.path(run_id))
        return {t: list(s.values[-count:]) for t, s in scalars.items() if t.startswith(prefix)}

    def _summary(self, engine: EngineId, path: Path) -> RunSummary:
        run_id = self.run_id(engine, path)
        events = list(path.glob("events.out.tfevents.*"))
        stats = [p.stat() for p in events] or [path.stat()]
        updated = max(s.st_mtime for s in stats)
        stamp = [FACTS_VERSION, updated, sum(s.st_size for s in stats) if events else 0]
        with self._lock:
            cached = self._cache.get(run_id)
        if cached and cached["stamp"] == stamp:
            facts = cached["facts"]
        else:
            facts = self._facts(engine, path)
            with self._lock:
                self._cache[run_id] = {"stamp": stamp, "facts": facts}
        folder = _RUN_DIR.fullmatch(path.name)
        return RunSummary(
            id=run_id,
            engine=engine,
            engine_label=ENGINE_LABELS[engine],
            experiment=path.parent.name,
            folder=path.name,
            name=(folder and folder[2]) or path.name,
            started_at=datetime.strptime(folder[1], "%Y-%m-%d_%H-%M-%S").astimezone()
            if folder
            else None,
            updated_at=datetime.fromtimestamp(updated).astimezone(),
            checkpoints=len(list(path.glob("model_*.pt"))),
            hidden=run_id in self._hidden,
            **facts,
        )

    def _facts(self, engine: EngineId, path: Path) -> dict:
        planned = read_yaml(path / "params" / "agent.yaml").get("max_iterations")
        step_tags = (*REWARD_TAGS, "Loss/value")
        scalars = self._scalars.load(path, (*step_tags, *LENGTH_TAGS))

        def last(tags):
            return next((_finite(scalars[t].values[-1]) for t in tags if t in scalars), None)

        steps = [s.steps[-1] for t in step_tags if (s := scalars.get(t))]
        return {
            "task": recorded_task(path),
            "world": self._settings(engine, path)[1].model_dump(),
            "iterations_planned": planned if isinstance(planned, int) else None,
            "iteration": max(steps) + 1 if steps else None,
            "reward": last(REWARD_TAGS),
            "episode_length": last(LENGTH_TAGS),
        }

    def _save_cache(self, known: set[str]) -> None:
        with self._lock:
            self._cache = {k: v for k, v in self._cache.items() if k in known}
            text = json.dumps(self._cache)
        if not self._cache_path.is_file() or self._cache_path.read_text(encoding="utf-8") != text:
            _write(self._cache_path, text)
