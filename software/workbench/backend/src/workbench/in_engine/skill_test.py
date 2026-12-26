"""Tests skills other than walking, such as a jump or a flip, and records them.

This file knows no skill. The task package describes its skills in ``skill_tests.py``, in a
dictionary ``SKILLS`` with one entry per skill, named like the second part of the task's name.
``Skill`` below lists the keys of an entry; all are optional. ``software/training-isaaclab`` has an
example with an explanation of each.

A skill is judged in the environment it was trained in, at the end of its curriculum: no walking
command, no pushes, and a fall does not end the episode. Like ``robot_test.py`` this file runs
inside the environment of either engine. Beside the parts described there, the robot needs:

    env                     the engine's environment
    things()                objects in the scene: {name, shape "ball" or "box", size [m]}
    thing(name)             pose (x, y, z, quaternion x, y, z, w) of one; (num_envs, 7)
"""

import importlib
import importlib.util
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from robot_test import RECORD_HZ, _rounded

ROBOTS = 256
# Longer than any training, so that every curriculum is at its last stage.
FINAL_STEP = 10**7
STAND_COS, STAND_Z = math.cos(math.radians(20.0)), 0.095  # it stands at 0.115 m
FALLEN_COS = 0.5
# The workbench puts the name of the task package here.
PACKAGE_ENV_VAR = "WORKBENCH_TASK_PACKAGE"
TESTS_MODULE = "skill_tests"


@dataclass
class Skill:
    title: str = ""
    # Length of the test, or else one episode.
    seconds: float | None = None
    # (cfg, repeat) -> None. Changes the task's settings.
    prepare: Callable | None = None
    # (env) -> dict of tensors (num_envs, ...) to keep of every step.
    watch: Callable | None = None
    # (env, seen, standing, dt) -> which robots did it, and a dict of numbers, one per robot.
    judge: Callable | None = None
    # Title and unit of each number.
    metrics: dict[str, tuple[str, str]] = field(default_factory=dict)
    # Title and (env) -> mask of each way to start.
    starts: dict[str, tuple[str, Callable]] = field(default_factory=dict)
    # Meant to be on the ground or upside down, so that this is no fall.
    may_lie: bool = False
    note: str = ""


def skill_of(task: str, described: dict | None = None) -> Skill | None:
    """How to test a task, or None for walking. ``described`` helps out for packages from before
    they described their skills."""
    words = task.split("-")
    name = words[1] if len(words) > 1 else ""
    if name in ("", "Velocity"):
        return None
    module = f"{os.environ.get(PACKAGE_ENV_VAR, '')}.{TESTS_MODULE}"
    if not module.startswith(".") and importlib.util.find_spec(module):
        described = importlib.import_module(module).SKILLS
    return Skill(**(described or {}).get(name, {}))


# Settings are a dictionary in mjlab and an object in Isaac Lab, where None switches a term off.


def _names(section) -> list[str]:
    return list(section if isinstance(section, dict) else vars(section))


def _drop(section, name: str) -> None:
    if isinstance(section, dict):
        section.pop(name, None)
    elif hasattr(section, name):
        setattr(section, name, None)


def prepare_skill(cfg, skill: Skill, repeat: bool) -> None:
    """``repeat`` starts the skill again and again, to watch it. Otherwise it is done once."""
    skill.seconds = skill.seconds or cfg.episode_length_s
    _drop(cfg.events, "push_robot")
    _drop(cfg.curriculum, "push_magnitude")
    kept = ("nan_state", "time_out") if repeat else ("nan_state",)
    for name in _names(cfg.terminations):
        if name not in kept:
            _drop(cfg.terminations, name)
    if not repeat:
        cfg.episode_length_s = 1.0e5
    if skill.prepare:
        skill.prepare(cfg, repeat)


def run_skill(env, policy, robot, motions: Path, skill: Skill) -> dict:
    robot.env.common_step_counter = FINAL_STEP
    obs, _ = env.reset()
    dt = robot.step_dt
    trunk = robot.bodies.index("trunk_base")
    things = robot.things()
    every = max(1, round(1 / (RECORD_HZ * dt)))
    recorded: list[tuple[torch.Tensor, ...]] = []
    log: dict[str, list[torch.Tensor]] = {}

    def observe(step: int) -> None:
        poses = robot.poses()
        x, y = poses[:, trunk, 3], poses[:, trunk, 4]
        now = {"cos": 1 - 2 * (x * x + y * y), "z": poses[:, trunk, 2]}
        if skill.watch:
            now |= skill.watch(robot.env)
        for name, value in now.items():
            log.setdefault(name, []).append(value.clone())
        if step % every == 0:
            seen = [poses, *(robot.thing(thing["name"])[:, None] for thing in things)]
            frame = (torch.cat(seen, dim=1), robot.rewards(), robot.velocity())
            recorded.append(tuple(part.float().cpu() for part in frame))

    observe(0)
    starts = {name: mask(robot.env).clone() for name, (_, mask) in skill.starts.items()}
    broken = torch.zeros(robot.num_envs, dtype=torch.bool, device=robot.device)
    for step in range(1, round(skill.seconds / dt) + 1):
        obs, _, dones, _ = env.step(policy(obs))
        broken |= dones.bool()  # only a simulation that broke down still ends an episode
        observe(step)

    seen = {name: torch.stack(values) for name, values in log.items()}  # (time, num_envs, ...)
    upright = (seen["cos"] > STAND_COS) & (seen["z"] > STAND_Z)
    standing = upright[-round(1 / dt) :].all(dim=0) & ~broken
    done, numbers = skill.judge(robot.env, seen, standing, dt) if skill.judge else (standing, {})
    done = done & ~broken

    titles = dict(skill.metrics)
    order = [*(name for name in titles if name in numbers), *numbers]
    metrics = {name: _summary(numbers[name]) for name in dict.fromkeys(order)}
    for name, group in starts.items():
        if group.any():
            metrics[f"success_{name}"] = _summary(done[group])
            titles[f"success_{name}"] = (skill.starts[name][0], "%")
    metrics["standing"] = _summary(standing)
    if not skill.may_lie:
        metrics["fell"] = _summary((seen["cos"] < FALLEN_COS).any(dim=0) | broken)

    chosen = {}
    for name, group in starts.items():
        if group.any():
            chosen[name] = _first(group & done, group)
    if not starts:
        if done.any():
            chosen["success"] = _first(done, done)
        if not done.all():
            chosen["failure"] = _first(~done, ~done)

    poses, rewards, velocities = (torch.stack(part) for part in zip(*recorded, strict=True))
    motions.mkdir(parents=True, exist_ok=True)
    robot_poses = poses[:, :, : len(robot.bodies)]
    thing_poses = poses[:, :, len(robot.bodies) :]
    for name, i in chosen.items():
        motion = {
            "test": name,
            "fps": 1 / (every * dt),
            "command": [0.0, 0.0, 0.0],
            "push": None,
            "fell_at": None,
            "bodies": robot.bodies,
            "poses": _rounded(robot_poses[:, i].flatten(1), 4),
            "things": things,
            "thing_poses": _rounded(thing_poses[:, i].flatten(1), 4) if things else [],
            "velocity": _rounded(velocities[:, i], 3),
            "terms": robot.terms,
            "rewards": _rounded(rewards[:, i], 5),
        }
        text = json.dumps(motion, separators=(",", ":"))
        (motions / f"{name}.json").write_text(text, encoding="utf-8")
    return {
        "robots_per_test": robot.num_envs,
        "seconds": skill.seconds,
        "push_seconds": 0.0,
        "walks": [],
        "pushes": [],
        "skill": {
            "success_rate": done.float().mean().item(),
            "metrics": metrics,
            "titles": {name: titles[name] for name in metrics if name in titles},
            "starts": {name: title for name, (title, _) in skill.starts.items()},
            "things": [thing["name"] for thing in things],
            "note": skill.note,
        },
    }


def _first(wanted: torch.Tensor, otherwise: torch.Tensor) -> int:
    return int((wanted if wanted.any() else otherwise).int().argmax())


def _summary(values: torch.Tensor) -> float | None:
    """The share of the robots, or the median of those that have a number."""
    if values.dtype == torch.bool:
        return values.float().mean().item()
    known = values[~values.isnan()]
    return known.float().median().item() if len(known) else None


def described_thing(name: str, spawn) -> dict | None:
    """An object as the page draws it, from how the scene makes it. None for other shapes."""
    if (radius := getattr(spawn, "radius", None)) and not hasattr(spawn, "height"):
        return {"name": name, "shape": "ball", "size": [float(radius)]}
    if size := getattr(spawn, "size", None):
        return {"name": name, "shape": "box", "size": [float(side) for side in size]}
    return None
