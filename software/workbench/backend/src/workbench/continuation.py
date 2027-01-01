"""The settings to offer when a training continues from a checkpoint."""

import math
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, TypeAdapter, ValidationError

from .engines import MASS_ENV_VAR, TrainSettings, run_environment, walks
from .jobs import JobQueue
from .recipe import Recipes
from .runs import RunLibrary, read_yaml, recorded_task
from .scores import Scorer
from .world import has_backlash, lookup

LABELS = {
    "num_envs": "同時模擬的環境數",
    "max_iterations": "訓練輪數",
    "seed": "亂數種子",
    "save_interval": "每幾輪存一次檢查點",
    "learning_rate": "學習率",
    "mass_kg": "整機重量",
}


class RewardTerm(BaseModel):
    name: str
    weight: float
    # A curriculum changes this weight during training, so a value set at the start is replaced.
    scheduled: bool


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


class Continuation(BaseModel):
    # "job": the workbench started the training. "recorded": read from the files of the run.
    source: Literal["job", "recorded"]
    task: str | None
    # Only values that are known. Missing ones keep the defaults of the form.
    settings: dict[str, Any]
    # Values that could not be restored.
    missing: list[str]


def _valid(name: str, value: Any) -> Any:
    if value is None or isinstance(value, bool):
        raise ValueError(name)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(name)
    field = TrainSettings.model_fields[name]
    annotation = field.annotation
    if field.metadata:
        annotation = Annotated[(annotation, *field.metadata)]
    return TypeAdapter(annotation).validate_python(value)


def continuation(
    run_id: str, runs: RunLibrary, jobs: JobQueue, scores: Scorer, recipes: Recipes
) -> Continuation:
    folder = runs.path(run_id)
    job = next((job for job in jobs.views() if job.run_id == run_id), None)
    if job is not None:
        values = job.settings.model_dump(exclude={"engine", "task", "name", "checkpoint"})
        return Continuation(source="job", task=job.settings.task, settings=values, missing=[])

    engine: Literal["isaaclab", "mjlab"] = "mjlab" if run_id.startswith("mjlab~") else "isaaclab"
    env = read_yaml(folder / "params" / "env.yaml")
    agent = read_yaml(folder / "params" / "agent.yaml")
    task = recorded_task(folder)
    if not task:
        task = next(
            (s.settings.task for s in scores.views() if s.settings.checkpoint.run_id == run_id),
            None,
        )
    if not task:
        task = recipes.own_task(run_id)

    mass = run_environment(folder).get(MASS_ENV_VAR)
    seed = agent.get("seed")
    recorded: dict[str, Any] = {
        "num_envs": lookup(env, "scene.num_envs"),
        "max_iterations": agent.get("max_iterations"),
        "seed": env.get("seed") if seed is None else seed,
        "save_interval": agent.get("save_interval"),
        "learning_rate": lookup(agent, "algorithm.learning_rate"),
    }
    if mass is not None:
        recorded["mass_kg"] = float(mass)

    values = {}
    missing = []
    for name, value in recorded.items():
        try:
            parsed = _valid(name, value)
            if name == "num_envs" and engine == "mjlab" and parsed % 4:
                raise ValueError(name)
            if name == "mass_kg" and task and "HD1910" not in task:
                continue
            values[name] = parsed
        except (ValueError, ValidationError):
            missing.append(LABELS[name])

    if engine == "isaaclab" and (task is None or walks(task)):
        values["symmetry"] = bool(lookup(agent, "algorithm.symmetry_cfg"))
        values["backlash"] = has_backlash(engine, env)

    rewards: dict[str, float] = {}
    skipped = False
    for term in reward_terms(env):
        if term.scheduled:
            continue
        weight = term.weight
        if (
            re.fullmatch(r"[a-z][a-z0-9_]{0,63}", term.name)
            and isinstance(weight, (int, float))
            and not isinstance(weight, bool)
            and math.isfinite(weight)
            and -1000 <= weight <= 1000
            and len(rewards) < 64
        ):
            rewards[term.name] = float(weight)
        else:
            skipped = True
    values["reward_weights"] = rewards
    if skipped:
        missing.append("部分獎勵權重")
    return Continuation(source="recorded", task=task, settings=values, missing=missing)
