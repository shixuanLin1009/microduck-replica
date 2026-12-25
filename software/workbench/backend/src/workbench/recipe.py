"""Explains a training: its rewards and penalties, everything else that shapes it, and where in
the code each of these is set. Also lists what differs between two trainings."""

import difflib
import hashlib
import json
import logging
import math
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from pydantic import BaseModel, JsonValue

from .config import Config
from .engines import EngineId, SettingsError, build_dump_command, engine_config, engine_problem
from .launcher import ANSI, job_environment
from .runs import RunLibrary, read_yaml, recorded_task
from .snapshots import SnapshotStore, read_texts
from .sources import (
    MAX_FILE_BYTES,
    CodeFile,
    CodeIndex,
    CodeRef,
    SettingRef,
    TaskCode,
    live_files,
)

log = logging.getLogger(__name__)

DUMP_TIMEOUT_S = 180
CONTRIBUTION_POINTS = 50
MAX_DIFF_CHARS = 200_000
SECTIONS = ("commands", "observations", "actions", "terminations", "curriculum", "events")
SectionId = Literal["commands", "observations", "actions", "terminations", "curriculum", "events"]
# A run also records what was worked out while it started, such as paths of the simulated robots,
# so only these parts can be compared with the settings the code gives.
_TASK_SETTINGS = re.compile(
    r"env\.(rewards|commands|observations|actions|terminations|curriculum|events)\..+"
    r"|env\.(decimation|episode_length_s|sim\.dt|sim\.mujoco\.timestep)"
    r"|agent\.(?!(max_iterations|save_interval|seed)$).+"
)
# Settings that only name or place a run.
_NOT_SETTINGS = re.compile(
    r"(agent\.(run_name|experiment_name|device|load_\w+|resume)|env\.log_dir)"
)


class Stage(BaseModel):
    """From this training iteration on, a value applies."""

    iteration: float
    value: JsonValue


class Term(BaseModel):
    name: str
    group: str | None = None
    # When the term runs, for events: startup, reset or interval.
    mode: str | None = None
    params: dict[str, JsonValue]
    stages: list[Stage] = []
    function: str | None
    code: CodeRef | None
    settings: list[SettingRef]


class RewardTermInfo(Term):
    weight: float
    # Judged by the last weight of the schedule, because a penalty can start at zero, and by the
    # sign of what the function returns: a positive weight on a negative value is a penalty too.
    kind: Literal["reward", "penalty", "off"]
    negative_function: bool
    # Mean of the newest values of this term's curve, or None without a curve.
    contribution: float | None


class Section(BaseModel):
    id: SectionId
    terms: list[Term]
    override: CodeRef | None


class Timing(BaseModel):
    simulation_step_s: float | None
    actions_per_second: float | None
    episode_s: float | None
    steps_per_iteration: int | None
    environments: int | None


class Recipe(BaseModel):
    engine: EngineId
    task: str | None
    # The run did not record its task; this one fits its name and terrain.
    task_guessed: bool = False
    run_id: str | None
    run_name: str | None
    # Which code the places refer to. "current" for a run means that its own code was not saved.
    code: Literal["saved", "current"]
    # The project folder that trained the run, when it is not the configured one.
    other_checkout: str | None = None
    rewards: list[RewardTermInfo]
    # Where to change rewards in your own project.
    override: CodeRef | None
    sections: list[Section]
    timing: Timing
    agent: dict[str, JsonValue]


class SettingChange(BaseModel):
    name: str
    before: JsonValue
    after: JsonValue


class FileChange(BaseModel):
    name: str
    own: bool
    status: Literal["added", "removed", "changed"]
    diff: str


class Comparison(BaseModel):
    settings: list[SettingChange]
    # None when the code of one side was not saved.
    files: list[FileChange] | None
    missing: list[str]


def simplify(value: Any) -> JsonValue:
    """Leave out what says nothing: empty selections and names of Python objects."""
    if isinstance(value, dict):
        kept = {str(k): simplify(v) for k, v in value.items()}
        return {k: v for k, v in kept.items() if v is not None and v != [] and v != {}}
    if isinstance(value, (list, tuple)):
        if len(value) == 3 and all(item is None for item in value):
            return None  # slice(None)
        return [simplify(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _function(term: dict) -> str | None:
    value = term.get("func") or term.get("class_type")
    return value.removeprefix("name:") if isinstance(value, str) else None


_HOUSEKEEPING = {
    "func",
    "class_type",
    "weight",
    "mode",
    "time_out",
    "params",
    "debug_vis",
    "is_global_time",
    "resample_interval_on_reset",
    "min_step_count_between_reset",
}


def _params(term: dict) -> dict[str, JsonValue]:
    own = {k: v for k, v in term.items() if k not in _HOUSEKEEPING and "visualizer" not in k}
    return simplify(own | (term.get("params") or {}))


def _stages(term: dict, steps: int | None) -> tuple[str | None, list[Stage]]:
    """The schedule of a curriculum term, and the setting it changes."""
    params = term.get("params") or {}
    steps = steps or 1
    address = params.get("address")
    if isinstance(address, str):  # Isaac Lab
        found = []
        for stage in (params.get("modify_params") or {}).get("stages") or []:
            if (
                isinstance(stage, list)
                and len(stage) == 2
                and (step := _step(stage[0])) is not None
            ):
                found.append(Stage(iteration=step / steps, value=simplify(stage[1])))
        return address, found
    if "weight_stages" in params:  # mjlab
        address = f"rewards.{params.get('reward_name')}.weight"
    for name, stages in params.items():
        if name.endswith("_stages") and isinstance(stages, list):
            found = []
            for stage in stages:
                if isinstance(stage, dict) and isinstance(stage.get("step"), (int, float)):
                    rest = {k: v for k, v in stage.items() if k != "step"}
                    value = next(iter(rest.values())) if len(rest) == 1 else rest
                    found.append(Stage(iteration=stage["step"] / steps, value=simplify(value)))
            return address, found
    return address, []


def _step(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return value
    # Isaac Lab tasks can write "name:12000,..." where the number is chosen by a preset.
    match = re.search(r":(\d+)", value) if isinstance(value, str) else None
    return float(match[1]) if match else None


def _terms(section: str, data: Any) -> list[tuple[str | None, str, dict]]:
    """(group, name, settings) of every term; observations are grouped."""
    if not isinstance(data, dict):
        return []
    if section != "observations":
        return [(None, name, term) for name, term in data.items() if isinstance(term, dict)]
    found = []
    for group, content in data.items():
        if isinstance(content, dict):
            terms = content.get("terms") if isinstance(content.get("terms"), dict) else content
            found += [
                (group, name, term)
                for name, term in terms.items()
                if isinstance(term, dict) and "func" in term
            ]
    return found


def _number(value: Any) -> float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def flatten(value: Any, name: str) -> dict[str, JsonValue]:
    if isinstance(value, dict) and value:
        result = {}
        for key, item in value.items():
            result |= flatten(item, f"{name}.{key}")
        return result
    return {name: simplify(value)}


def guess_task(index: CodeIndex, experiment: str, env: dict) -> tuple[str | None, bool]:
    """mjlab does not record a run's task. The code tells which task writes to its experiment
    folder; when that was renamed since, the skill in the folder's name does. The second value is
    True for a name that only resembles the folder's."""
    terrain = (env.get("scene") or {}).get("terrain")
    kind = terrain.get("terrain_type") if isinstance(terrain, dict) else None
    ground = "flat" if kind == "plane" else "rough"
    exact = [r.task for r in index.registrations if index.experiment(r) == experiment]
    skill = "".join(
        word
        for word in experiment.lower().split("_")
        if not re.fullmatch(r"microduck|hd1910(ft)?|v\d+", word)
    )
    # Such as Mjlab-Hop-Flat-MicroDuck-HD1910FT.
    similar = [
        r.task
        for r in index.registrations
        if skill == (r.task.lower().split("-") + [""])[1]
        and ("hd1910" in experiment.lower()) == ("hd1910" in r.task.lower())
    ]
    for found, guessed in ((exact, False), (similar, True)):
        fitting = sorted({task for task in found if ground in task.lower()}) or found
        if len(fitting) == 1:
            return fitting[0], guessed
    return None, False


SettingsCode = tuple[dict, TaskCode, Callable[[str], str | None]]


def _reader(files: list[CodeFile], texts: dict[str, str]) -> Callable[[str], str | None]:
    """Reads a parameter file as it was saved with the run, or else as it is on disk now."""

    def read(path: str) -> str | None:
        for file in files:
            if str(file.path) == path and file.name in texts:
                return texts[file.name]
        try:
            if path.endswith(".json") and Path(path).stat().st_size <= MAX_FILE_BYTES:
                return Path(path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            pass
        return None

    return read


class Recipes:
    def __init__(self, config: Config, runs: RunLibrary, snapshots: SnapshotStore):
        self._config = config
        self._runs = runs
        self._snapshots = snapshots
        self._root = config.server.state_dir / "current"
        self._lock = Lock()
        self._indexes: dict[str, CodeIndex] = {}

    # Settings ---------------------------------------------------------------------------------

    def _live(
        self, engine: EngineId, run_id: str | None = None
    ) -> tuple[list[CodeFile], dict[str, str]]:
        """The code on disk now, in the checkout that a run was trained from."""
        if run_id:
            files = self._snapshots.origin(run_id).files()
        else:
            files = live_files(engine_config(self._config, engine))
        return files, read_texts(files)

    def _current_params(self, engine: EngineId, task: str, texts: dict[str, str]) -> Path:
        """Folder with the settings the code gives now; runs the engine only after a change."""
        digest = hashlib.sha256()
        for name in sorted(texts):
            digest.update(f"{name}\0{texts[name]}\0".encode())
        stamp = digest.hexdigest()
        command = build_dump_command(self._config, engine, task, self._root / engine / task)
        folder = self._root / engine / task
        with self._lock:
            try:
                if (folder / "stamp").read_text() == stamp:
                    return folder
            except OSError:
                pass
            if problem := engine_problem(self._config, engine):
                raise SettingsError(problem)
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
            try:
                result = subprocess.run(
                    command,
                    cwd=engine_config(self._config, engine).root,
                    # Reading settings needs no GPU, which may be busy training.
                    env=job_environment() | {"CUDA_VISIBLE_DEVICES": ""},
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=DUMP_TIMEOUT_S,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                raise SettingsError(f"讀不到目前程式碼的設定：{error}") from None
            if result.returncode or not (folder / "env.yaml").is_file():
                output = ANSI.sub("", result.stdout.decode("utf-8", errors="replace"))
                last = "\n".join(output.strip().splitlines()[-8:])
                raise SettingsError(f"目前的程式碼讀不出設定，可能有錯誤：\n{last}")
            (folder / "stamp").write_text(stamp)
        return folder

    def _index(self, key: str, files: list[CodeFile], texts: dict[str, str]) -> CodeIndex:
        """Parsing takes about a second, so the last few are kept."""
        with self._lock:
            index = self._indexes.pop(key, None) or CodeIndex(files, texts)
            self._indexes[key] = index
            while len(self._indexes) > 4:
                self._indexes.pop(next(iter(self._indexes)))
        return index

    # Recipes ----------------------------------------------------------------------------------

    def current(self, engine: EngineId, task: str) -> Recipe:
        files, texts = self._live(engine)
        folder = self._current_params(engine, task, texts)
        index = self._index(self._key(texts), files, texts)
        return self._build(engine, task, folder, index)

    def of_run(self, run_id: str, task: str | None) -> Recipe:
        engine: EngineId = run_id.split("~")[0]
        folder = self._runs.path(run_id)
        saved, _, _, index = self._code(run_id)
        guessed = False
        if task is None:
            task, guessed = self._guess(run_id, index)
        recipe = self._build(engine, task, folder / "params", index, run_id)
        return recipe.model_copy(
            update={
                "task_guessed": guessed,
                "code": "saved" if saved else "current",
                "other_checkout": self._snapshots.other_checkout(run_id),
                "run_id": run_id,
                "run_name": folder.name,
            }
        )

    # For the page that lists the simulated world: its settings, the code that sets them, and a way
    # to read a file that the settings name.
    def code_now(self, engine: EngineId, task: str) -> SettingsCode:
        files, texts = self._live(engine)
        env = read_yaml(self._current_params(engine, task, texts) / "env.yaml")
        code = self._index(self._key(texts), files, texts).task(task)
        return env, code, _reader(files, texts)

    def code_of_run(self, run_id: str, task: str | None) -> SettingsCode:
        _, files, texts, index = self._code(run_id)
        env = read_yaml(self._runs.path(run_id) / "params" / "env.yaml")
        return env, index.task(task or ""), _reader(files, texts)

    def _code(self, run_id: str) -> tuple[bool, list[CodeFile], dict[str, str], CodeIndex]:
        """The code of a run, and whether it is the code that trained it."""
        saved = self._snapshots.files(run_id)
        files, texts = saved or self._live(run_id.split("~")[0], run_id)
        return saved is not None, files, texts, self._index(self._key(texts), files, texts)

    def setup(self, run_id: str, task: str) -> tuple[Config, tuple[Path, ...]]:
        """What it takes to run a policy with the code that it was trained with: the settings for
        that checkout, and folders to put on PYTHONPATH. Also allows the run's own task, which may
        not be one that can be trained from here."""
        engine: EngineId = run_id.split("~")[0]
        origin = self._snapshots.origin(run_id)
        engine_settings = origin.config
        if task not in engine_settings.tasks and task == self._own_task(run_id):
            allowed = [*engine_settings.tasks, task]
            engine_settings = engine_settings.model_copy(update={"tasks": allowed})
        engines = self._config.engines.model_copy(update={engine: engine_settings})
        return self._config.model_copy(update={"engines": engines}), origin.first

    def _own_task(self, run_id: str) -> str | None:
        recorded = recorded_task(self._runs.path(run_id))
        return recorded or self._guess(run_id, self._code(run_id)[3])[0]

    def _guess(self, run_id: str, index: CodeIndex) -> tuple[str | None, bool]:
        # The configured folder can be a link with another name than the code gave it.
        folder = self._runs.path(run_id).resolve()
        env = read_yaml(folder / "params" / "env.yaml")
        return guess_task(index, folder.parent.name, env)

    @staticmethod
    def _key(texts: dict[str, str]) -> str:
        return hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()

    def _build(
        self,
        engine: EngineId,
        task: str | None,
        params: Path,
        index: CodeIndex,
        run_id: str | None = None,
    ) -> Recipe:
        env, agent = read_yaml(params / "env.yaml"), read_yaml(params / "agent.yaml")
        if not env:
            raise SettingsError("這筆訓練沒有留下設定檔（params/env.yaml）")
        code = index.task(task or "")
        steps = agent.get("num_steps_per_env")
        steps = steps if isinstance(steps, int) and steps > 0 else None

        def base(section: str, name: str, term: dict, group: str | None = None) -> dict:
            function = _function(term)
            return {
                "name": name,
                "params": _params(term),
                "function": function,
                "code": index.function(function) if function else None,
                "settings": code.settings(section, name, group),
            }

        schedules, sections = {}, []
        for section in SECTIONS:
            terms = []
            for group, name, term in _terms(section, env.get(section)):
                stages = []
                if section == "curriculum":
                    address, stages = _stages(term, steps)
                    schedules[address] = stages
                mode = term.get("mode")
                terms.append(
                    Term(
                        **base(section, name, term, group),
                        group=group,
                        mode=mode if isinstance(mode, str) else None,
                        stages=stages,
                    )
                )
            sections.append(Section(id=section, terms=terms, override=code.override(section)))

        contributions = self._contributions(run_id) if run_id else {}
        rewards = []
        for _, name, term in _terms("rewards", env.get("rewards")):
            weight = _number(term.get("weight"))
            if weight is None:
                continue
            stages = schedules.get(f"rewards.{name}.weight", [])
            final = _number(stages[-1].value) if stages else None
            final = weight if final is None else final
            function = _function(term)
            negative = bool(function) and index.returns_negative(function)
            sign = -final if negative else final
            rewards.append(
                RewardTermInfo(
                    **base("rewards", name, term),
                    stages=stages,
                    weight=weight,
                    kind="reward" if sign > 0 else "penalty" if sign < 0 else "off",
                    negative_function=negative,
                    contribution=contributions.get(name),
                )
            )

        dt = _number(self._simulation_step(env))
        decimation = _number(env.get("decimation"))
        scene = env.get("scene")
        environments = scene.get("num_envs") if isinstance(scene, dict) else None
        return Recipe(
            engine=engine,
            task=task,
            run_id=None,
            run_name=None,
            code="current",
            rewards=rewards,
            override=code.override("rewards"),
            sections=sections,
            timing=Timing(
                simulation_step_s=dt,
                actions_per_second=1 / (dt * decimation) if dt and decimation else None,
                episode_s=_number(env.get("episode_length_s")),
                steps_per_iteration=steps,
                environments=environments if isinstance(environments, int) else None,
            ),
            agent=simplify(agent),
        )

    @staticmethod
    def _simulation_step(env: dict) -> Any:
        sim = env.get("sim")
        if not isinstance(sim, dict):
            return None
        mujoco = sim.get("mujoco")
        return sim.get("dt") or (mujoco.get("timestep") if isinstance(mujoco, dict) else None)

    def _contributions(self, run_id: str) -> dict[str, float]:
        prefix = "Episode_Reward/"
        result = {}
        for tag, values in self._runs.last_values(run_id, prefix, CONTRIBUTION_POINTS).items():
            finite = [value for value in values if math.isfinite(value)]
            if finite:
                result[tag.removeprefix(prefix)] = sum(finite) / len(finite)
        return result

    # Comparison -------------------------------------------------------------------------------

    def compare(self, before: str, after: str | None, task: str | None) -> Comparison:
        """What changed from one run to another, or to the code on disk when ``after`` is None."""
        engine: EngineId = before.split("~")[0]
        if after is not None and not after.startswith(f"{engine}~"):
            raise SettingsError("兩筆訓練必須來自同一套訓練框架")
        first = self._runs.path(before) / "params"
        old = self._snapshots.files(before)
        if after is None:
            task = task or self._guess(before, self._code(before)[3])[0]
            if task is None:
                raise SettingsError("不知道這筆訓練的任務，所以不能和目前的程式碼比較")
            new = self._live(engine)
            second = self._current_params(engine, task, new[1])
        else:
            new = self._snapshots.files(after)
            second = self._runs.path(after) / "params"
        missing = [run for run, code in ((before, old), (after, new)) if run and code is None]
        return Comparison(
            settings=[
                change
                for change in self._changed_settings(first, second)
                if after is not None or _TASK_SETTINGS.fullmatch(change.name)
            ],
            files=self._changed_files(old, new) if old and new else None,
            missing=missing,
        )

    @staticmethod
    def _changed_settings(first: Path, second: Path) -> list[SettingChange]:
        def load(folder: Path) -> dict[str, JsonValue]:
            result = {}
            for part in ("env", "agent"):
                result |= flatten(read_yaml(folder / f"{part}.yaml"), part)
            return result

        old, new = load(first), load(second)
        return [
            SettingChange(name=name, before=old.get(name), after=new.get(name))
            for name in dict.fromkeys([*old, *new])
            if old.get(name) != new.get(name) and not _NOT_SETTINGS.fullmatch(name)
        ]

    @staticmethod
    def _changed_files(
        old: tuple[list[CodeFile], dict[str, str]], new: tuple[list[CodeFile], dict[str, str]]
    ) -> list[FileChange]:
        own = {file.name: file.own for file in [*old[0], *new[0]]}
        changes = []
        for name in sorted(own, key=lambda name: (not own[name], name)):
            before, after = old[1].get(name), new[1].get(name)
            if before == after:
                continue
            lines = difflib.unified_diff(
                (before or "").splitlines(), (after or "").splitlines(), "之前", "之後", lineterm=""
            )
            changes.append(
                FileChange(
                    name=name,
                    own=own[name],
                    status="added" if before is None else "removed" if after is None else "changed",
                    diff="\n".join(lines)[:MAX_DIFF_CHARS],
                )
            )
        return changes
