"""Fixed walking and push tests of a policy, and a recording of one robot per test.

Runs inside the environment of either engine, so it only uses torch. The engine's own program gives
it a robot with these parts:

    num_envs, device, step_dt
    bodies, terms           names, in the order of ``poses`` and ``rewards``
    set_command(target)     forward and left [m/s], turn [rad/s]; (num_envs, 3)
    velocity()              the same three, measured in the heading frame
    from_side(side)         world direction from the robot towards the side; (num_envs, 3)
    push(forces, env_ids)   hold a world-frame force [N] at the trunk until ``release()``
    poses()                 position and quaternion x, y, z, w of each body; (num_envs, bodies, 7)
    rewards()               reward per second of each term, without its weight; (num_envs, terms)
"""

import json
import math
from pathlib import Path

import torch

WALKS = (
    ("stand", (0.0, 0.0, 0.0)),
    ("forward_slow", (0.15, 0.0, 0.0)),
    ("forward_fast", (0.3, 0.0, 0.0)),
    ("backward", (-0.2, 0.0, 0.0)),
    ("left", (0.0, 0.2, 0.0)),
    ("right", (0.0, -0.2, 0.0)),
    ("turn_left", (0.0, 0.0, 0.8)),
    ("turn_right", (0.0, 0.0, -0.8)),
)
PUSHES = tuple(
    (side, force) for force in (1.0, 2.0, 3.0) for side in ("front", "back", "left", "right")
)
PUSH_COMMAND = (0.2, 0.0, 0.0)
PUSH_START_S = 3.0
PUSH_SECONDS = 0.2
ROBOTS = 16  # per test
SECONDS = 8.0
SETTLE_S = 1.0
RECORD_HZ = 25

NUM_ENVS = (len(WALKS) + len(PUSHES)) * ROBOTS


def push_name(side: str, force: float) -> str:
    return f"push_{side}_{force:g}"


def run_tests(env, policy, robot, motions: Path) -> dict:
    """Run every test at the same time and count the first fall of each robot.

    ``env`` is the engine's rsl_rl wrapper. One recording per test is written to ``motions``.
    """
    commands = [command for _, command in WALKS] + [PUSH_COMMAND] * len(PUSHES)
    target = torch.tensor(commands, device=robot.device).repeat_interleave(ROBOTS, dim=0)
    robot.set_command(target)
    first_push = len(WALKS) * ROBOTS
    pushed = torch.arange(first_push, robot.num_envs, device=robot.device, dtype=torch.int32)

    never = -1.0
    fell_at = torch.full((robot.num_envs,), never, device=robot.device)
    total = torch.zeros(robot.num_envs, 3, device=robot.device)
    samples = torch.zeros(robot.num_envs, 1, device=robot.device)
    push_start = round(PUSH_START_S / robot.step_dt)
    push_end = push_start + round(PUSH_SECONDS / robot.step_dt)
    every = max(1, round(1 / (RECORD_HZ * robot.step_dt)))
    recorded = []
    obs, _ = env.reset()
    for step in range(round(SECONDS / robot.step_dt)):
        if step == push_start:
            forces = torch.cat(
                [
                    -force * robot.from_side(side)[first_push + i * ROBOTS :][:ROBOTS]
                    for i, (side, force) in enumerate(PUSHES)
                ]
            )
            robot.push(forces, pushed)
        elif step == push_end:
            robot.release()
        obs, _, dones, _ = env.step(policy(obs))
        policy.reset(dones)
        fell_at = torch.where(
            (fell_at == never) & dones.bool(), (step + 1) * robot.step_dt, fell_at
        )
        velocity = robot.velocity()
        if step % every == 0:
            # A robot that fell has already been put back on its feet here; see _motion.
            frame = (robot.poses(), robot.rewards(), velocity)
            recorded.append(tuple(part.float().cpu() for part in frame))
        if step * robot.step_dt >= SETTLE_S:
            standing = (fell_at == never).unsqueeze(1)
            total += velocity * standing
            samples += standing

    fell = fell_at != never
    mean = total / samples.clamp(min=1)
    measured = samples.squeeze(1) > 0

    def average(values: torch.Tensor, rows: slice) -> list[float] | None:
        """Mean over the robots that stood long enough to be measured."""
        kept = values[rows][measured[rows]]
        return kept.mean(dim=0).tolist() if len(kept) else None

    speed_error = (mean[:, :2] - target[:, :2]).norm(dim=1, keepdim=True)
    turn_error = (mean[:, 2:] - target[:, 2:]).abs()
    errors = torch.cat((speed_error, turn_error), dim=1)
    walks = []
    for i, (name, command) in enumerate(WALKS):
        rows = slice(i * ROBOTS, (i + 1) * ROBOTS)
        error = average(errors, rows)
        walks.append(
            {
                "name": name,
                "command": command,
                "velocity": average(mean, rows),
                "speed_error": error and error[0],
                "turn_error": error and error[1],
                "fall_rate": fell[rows].float().mean().item(),
            }
        )
    pushes = [
        {
            "side": side,
            "force": force,
            "fall_rate": fell[first_push + i * ROBOTS :][:ROBOTS].float().mean().item(),
        }
        for i, (side, force) in enumerate(PUSHES)
    ]

    poses, rewards, velocities = (torch.stack(part) for part in zip(*recorded, strict=True))
    names = [name for name, _ in WALKS] + [push_name(side, force) for side, force in PUSHES]
    # The robot worth looking at: the first one that fell, or else the one with the largest error.
    rank = torch.where(fell, 1e6 - fell_at, errors.sum(dim=1)).cpu()
    motions.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        chosen = i * ROBOTS + int(rank[i * ROBOTS :][:ROBOTS].argmax())
        end = fell_at[chosen].item() if fell[chosen] else None
        frames = len(poses)
        if end is not None:
            # Frames of the steps before the one in which it fell: 0, every, 2 * every, ...
            fall_step = round(end / robot.step_dt) - 1
            frames = max(1, math.ceil(fall_step / every))
        push = None
        if i >= len(WALKS):
            side, force = PUSHES[i - len(WALKS)]
            push = {"side": side, "force": force, "start": PUSH_START_S, "seconds": PUSH_SECONDS}
        motion = {
            "test": name,
            "fps": 1 / (every * robot.step_dt),
            "command": commands[i],
            "push": push,
            "fell_at": None if end is None else round(end, 3),
            "bodies": robot.bodies,
            "poses": _rounded(poses[:frames, chosen].flatten(1), 4),
            "velocity": _rounded(velocities[:frames, chosen], 3),
            "terms": robot.terms,
            "rewards": _rounded(rewards[:frames, chosen], 5),
        }
        (motions / f"{name}.json").write_text(
            json.dumps(motion, separators=(",", ":")), encoding="utf-8"
        )
    return {
        "robots_per_test": ROBOTS,
        "seconds": SECONDS,
        "push_seconds": PUSH_SECONDS,
        "walks": walks,
        "pushes": pushes,
    }


def _rounded(values: torch.Tensor, digits: int) -> list[list[float]]:
    return [
        [round(value, digits) for value in row]
        for row in torch.nan_to_num(values).double().tolist()
    ]


def measure_all(terms) -> None:
    """Engines skip reward terms whose weight is 0, also those that a curriculum turns on later."""
    for term in terms:
        if term is not None and term.weight == 0:
            term.weight = 1.0


def without_weights(rewards: torch.Tensor, weights: list[float]) -> torch.Tensor:
    """Engines keep each term multiplied by its weight. Terms that are off become NaN."""
    return rewards / torch.tensor(weights, device=rewards.device)
