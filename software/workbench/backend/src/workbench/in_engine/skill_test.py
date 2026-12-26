"""Tests skills other than walking, such as a jump or a flip, and records them.

A skill is judged in the environment it was trained in, at the end of its curriculum: no walking
command, no pushes, and a fall does not end the episode. Like ``robot_test.py`` this file runs
inside the environment of either engine. Beside the parts described there, the robot needs:

    env                     the engine's environment
    air_time()              time since the last foot left the ground [s]; (num_envs,)
    turned()                rotation of the best single flight, or of a tumble, which may touch the
                            ground on the way [rad]; (num_envs,)
    turned_in_air()         the part of a tumble without ground contact [rad]; (num_envs,)
    thing(name)             pose (x, y, z, quaternion x, y, z, w) and linear velocity of an object
                            in the scene; (num_envs, 10), or None without such an object
"""

import json
import math
from pathlib import Path

import torch
from robot_test import RECORD_HZ, _rounded

ROBOTS = 256
# Longer than any training, so that every curriculum is at its last stage.
FINAL_STEP = 10**7
START_AT_S = 0.5
STAND_COS, STAND_Z = math.cos(math.radians(20.0)), 0.095  # it stands at 0.115 m
FALLEN_COS = 0.5
MIN_FLIGHT_S = 0.04
FULL_TURN_DEG = 330.0
SECOND_TURN_DEG = 540.0
MIN_BALL_SPEED = 0.1
GRAVITY = 9.81

# Name in the task id: (kind, seconds to run)
SKILLS = {
    "StandUp": ("standup", 8.0),
    "KickRight": ("kick", 5.0),
    "KickLeft": ("kick", 5.0),
    "BallKickRight": ("kick", 5.0),
    "BallKickLeft": ("kick", 5.0),
    "Hop": ("hop", 3.0),
    "Backflip": ("flip", 5.0),
    "FrontFlip": ("flip", 5.0),
    "BackTumble": ("tumble", 6.0),
    "FrontTumble": ("tumble", 6.0),
    "Dance": ("dance", 18.2),  # it is back at the stand only after 17.3 s
}
# What a skill has in its scene, as the page draws it: shape and size [m].
THINGS = {
    "ball": {"name": "ball", "shape": "ball", "size": [0.035]},
    "plate": {"name": "plate", "shape": "box", "size": [0.18, 0.18, 0.02]},
}


def skill_of(task: str) -> tuple[str, float] | None:
    """Kind and length of the skill, or None for a walking task."""
    words = task.split("-")
    name = words[1] if len(words) > 1 else ""
    return None if name in ("", "Velocity") else SKILLS.get(name, ("other", 8.0))


# Settings are a dictionary in mjlab and an object in Isaac Lab, where None switches a term off.


def _names(section) -> list[str]:
    return list(section if isinstance(section, dict) else vars(section))


def _get(section, name: str):
    return section.get(name) if isinstance(section, dict) else getattr(section, name, None)


def _drop(section, name: str) -> None:
    if isinstance(section, dict):
        section.pop(name, None)
    elif hasattr(section, name):
        setattr(section, name, None)


def prepare_skill(cfg, kind: str, repeat: bool) -> None:
    """``repeat`` starts the skill again and again, to watch it. Otherwise it is done once."""
    _drop(cfg.events, "push_robot")
    _drop(cfg.curriculum, "push_magnitude")
    kept = ("nan_state", "time_out") if repeat else ("nan_state",)
    for name in _names(cfg.terminations):
        if name not in kept:
            _drop(cfg.terminations, name)
    if not repeat:
        cfg.episode_length_s = 1.0e5
    if kind == "standup":
        _drop(cfg.curriculum, "ground_state_mix")
        _drop(cfg.events, "lean")  # half fallen starts, which only help the training
        starts = _get(cfg.events, "set_ground_state").params
        starts.update(face_down_prob=0.4, face_up_prob=0.4, sitting_prob=0.2, standing_prob=0.0)
        if "face_up_roll_max" in starts:  # how far a robot on its back may lie on its side
            starts["face_up_roll_max"] = math.radians(90.0)
        for name in ("head_pose", "body_pose"):
            if command := _get(cfg.commands, name):
                command.zero_command_prob = 1.0
    elif kind == "flip":
        toss = _get(cfg.events, "draw_toss") or _get(cfg.events, "backflip_launch_params")
        if toss is not None:  # only a robot that is thrown up by a plate has one
            toss.params["hold_range"] = (1.0, 2.0)
    elif kind == "tumble":  # training starts some robots in the middle of the turn
        _drop(cfg.curriculum, "midway_starts")
        _get(cfg.events, "start_tumble").params["midway_prob"] = 0.0
        command = _get(cfg.commands, "base_velocity")
        if hasattr(command, "delay_range_s"):  # the first version turned without a command
            command.delay_range_s = (START_AT_S, START_AT_S)
    elif kind == "hop" and not repeat:
        command = _get(cfg.commands, "base_velocity") or _get(cfg.commands, "twist")
        command.delay_range_s = (START_AT_S, START_AT_S)
        command.recover_s = 1.0e6  # one jump only


def run_skill(env, policy, robot, motions: Path, kind: str, seconds: float) -> dict:
    robot.env.common_step_counter = FINAL_STEP
    obs, _ = env.reset()
    dt = robot.step_dt
    trunk = robot.bodies.index("trunk_base")
    things = [name for name in THINGS if robot.thing(name) is not None]
    every = max(1, round(1 / (RECORD_HZ * dt)))
    recorded: list[tuple[torch.Tensor, ...]] = []
    log: dict[str, list[torch.Tensor]] = {}

    def observe(step: int) -> None:
        poses = robot.poses()
        x, y, z, w = poses[:, trunk, 3:].unbind(dim=1)
        now = {
            # Height of the body's up direction, and of its forward direction.
            "cos": 1 - 2 * (x * x + y * y),
            "nose": 2 * (x * z - w * y),
            "z": poses[:, trunk, 2],
        }
        if kind == "hop":
            now["air"] = robot.air_time()
        if "ball" in things:
            now["ball"] = robot.thing("ball")
            now["ahead"] = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z)), dim=1)
        for name, value in now.items():
            log.setdefault(name, []).append(value.clone())
        if step % every == 0:
            seen = [poses, *(robot.thing(name)[:, None, :7] for name in things)]
            frame = (torch.cat(seen, dim=1), robot.rewards(), robot.velocity())
            recorded.append(tuple(part.float().cpu() for part in frame))

    observe(0)
    broken = torch.zeros(robot.num_envs, dtype=torch.bool, device=robot.device)
    for step in range(1, round(seconds / dt) + 1):
        obs, _, dones, _ = env.step(policy(obs))
        broken |= dones.bool()  # only a simulation that broke down still ends an episode
        observe(step)

    seen = {name: torch.stack(values) for name, values in log.items()}  # (time, num_envs, ...)
    upright = (seen["cos"] > STAND_COS) & (seen["z"] > STAND_Z)
    standing = upright[-round(1 / dt) :].all(dim=0) & ~broken
    done, metrics = _judge(kind, seen, upright, standing, robot, dt)
    metrics["standing"] = _share(standing)
    if kind in ("hop", "kick", "dance"):
        metrics["fell"] = _share((seen["cos"] < FALLEN_COS).any(dim=0) | broken)

    chosen = {}
    if kind == "standup":
        for name, group in _starts(seen).items():
            if group.any():
                metrics[f"standing_{name}"] = _share(standing[group])
                chosen[name] = _first(group & done, group)
    else:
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
            "things": [THINGS[thing] for thing in things],
            "thing_poses": _rounded(thing_poses[:, i].flatten(1), 4) if things else [],
            "velocity": _rounded(velocities[:, i], 3),
            "terms": robot.terms,
            "rewards": _rounded(rewards[:, i], 5),
        }
        text = json.dumps(motion, separators=(",", ":"))
        (motions / f"{name}.json").write_text(text, encoding="utf-8")
    return {
        "robots_per_test": robot.num_envs,
        "seconds": seconds,
        "push_seconds": 0.0,
        "walks": [],
        "pushes": [],
        "skill": {"kind": kind, "success_rate": _share(done), "metrics": metrics, "things": things},
    }


def _judge(kind: str, seen: dict, upright, standing, robot, dt: float) -> tuple:
    """Which robots did it, and the numbers of the skill."""
    if kind == "hop":
        start = round(START_AT_S / dt)
        # Lying on the back also keeps both feet in the air, so only an upright robot flies.
        tilted = (seen["cos"] < 0.87).int().cumsum(dim=0) > 0
        flight = (seen["air"] * ~tilted)[start:].max(dim=0).values
        flew = flight >= MIN_FLIGHT_S
        height = 100 * GRAVITY * flight.median() ** 2 / 8
        done = flew & standing
        return done, {
            "flew": _share(flew),
            "landed": _share(done),
            "flight_s": _middle(flight),
            "height_cm": height.item(),
        }
    if kind in ("flip", "tumble"):
        turned = torch.rad2deg(robot.turned())
        full = turned >= FULL_TURN_DEG
        # One turn is asked for. A tumble must not go on with a second one.
        again = (turned > SECOND_TURN_DEG) & (kind == "tumble")
        done = full & standing & ~again
        numbers = {"full_turn": _share(full), "landed": _share(done), "turn_deg": _middle(turned)}
        if kind == "tumble":
            numbers["air_turn_deg"] = _middle(torch.rad2deg(robot.turned_in_air()))
            numbers["turned_again"] = _share(again)
        return done, numbers
    if kind == "kick":
        ahead = seen["ahead"][0] / seen["ahead"][0].norm(dim=1, keepdim=True)
        ball = seen["ball"]
        speed = (ball[..., 7:9] * ahead).sum(dim=-1).max(dim=0).values
        rolled = ((ball[-1, :, :2] - ball[0, :, :2]) * ahead).sum(dim=1)
        hit = speed > MIN_BALL_SPEED
        numbers = {
            "hit": _share(hit),
            "ball_speed": _middle(speed),
            "ball_distance": _middle(rolled),
        }
        return hit & standing, numbers
    if kind == "standup" and standing.any():
        # The first moment after which it stays standing to the end.
        since = len(upright) - upright.flip(0).int().cumprod(dim=0).sum(dim=0)
        return standing, {"stand_up_s": _middle(since[standing] * dt)}
    return standing, {}


def _starts(seen: dict) -> dict[str, torch.Tensor]:
    """How the robots lay when it began."""
    nose, cos = seen["nose"][0], seen["cos"][0]
    groups = {"face_down": nose < -0.5, "face_up": nose > 0.5}
    lying = groups["face_down"] | groups["face_up"]
    groups["sitting"] = ~lying & (cos > 0.8)
    groups["on_side"] = ~lying & ~groups["sitting"]
    return groups


def _first(wanted: torch.Tensor, otherwise: torch.Tensor) -> int:
    return int((wanted if wanted.any() else otherwise).int().argmax())


def _share(mask: torch.Tensor) -> float:
    return mask.float().mean().item()


def _middle(values: torch.Tensor) -> float:
    return values.float().median().item()
