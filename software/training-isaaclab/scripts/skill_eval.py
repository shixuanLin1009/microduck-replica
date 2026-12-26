#!/usr/bin/env python3
"""Headless score, and optional video, of a skill checkpoint on the HD-1910 robot.

Runs one episode per environment in the skill's training environment at its final curriculum
stage: domain randomization stays on, pushes and early terminations are off. What a skill has to do
is described in ``skill_tests.py`` of the package. Run it from the Isaac Lab folder:

    uv run --no-sync python .../scripts/skill_eval.py hop model_4999.pt --json hop.json --onnx hop.onnx
    uv run --no-sync python .../scripts/skill_eval.py hop model_4999.pt --num_envs 1 --video hop.mp4
"""

import argparse
import contextlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import warp as wp

# Isaac Lab's own entry points set this before other imports; it halves the kernel build time.
wp.config.enable_backward = False

import gymnasium as gym
import onnx
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.cli import load_external_tasks
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
from isaaclab.utils.math import quat_apply_yaw
from isaaclab.visualizers import VisualizerCfg
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_tasks.utils import resolve_task_config

from microduck_hd1910_isaaclab.skill_tests import SKILLS
from microduck_hd1910_isaaclab.skills.common_mdp import trunk_cos_tilt, trunk_height

# The names on the command line: kick-right, kickright and KickRight are the same.
NAMES = {name.lower(): name for name in SKILLS}
CAMERA_HEIGHT = 0.1
STAND_COS, STAND_Z = math.cos(math.radians(20.0)), 0.095  # the nominal stand is z = 0.115


def skill_name(text: str) -> str:
    name = NAMES.get(text.replace("-", "").lower())
    if name is None:
        raise argparse.ArgumentTypeError(f"unknown skill {text}, expected one of {', '.join(NAMES)}")
    return name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("skill", type=skill_name, help=", ".join(NAMES))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--num_envs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--json", type=Path, help="also write the result here")
    parser.add_argument("--onnx", type=Path, help="export the policy here")
    parser.add_argument("--video", type=Path, help="film into this MP4; use --num_envs 1")
    add_launcher_args(parser)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]  # Hydra reads what is left
    return args


def prepare(cfg, skill: str, args: argparse.Namespace, video_dir: str) -> None:
    cfg.scene.num_envs, cfg.seed = args.num_envs, args.seed
    cfg.episode_length_s = 1.0e5
    cfg.events.push_robot = None
    cfg.curriculum.push_magnitude = None
    for name in vars(cfg.terminations):
        if name != "nan_state":
            setattr(cfg.terminations, name, None)
    if "prepare" in SKILLS[skill]:
        SKILLS[skill]["prepare"](cfg, False)
    if args.video:
        # Camera decides the view at every step; this only makes the visualizer exist from the start.
        cfg.sim.visualizer_cfgs = VisualizerCfg(eye=(0.5, -0.5, 0.25), lookat=(0.0, 0.0, CAMERA_HEIGHT), focal_length=24.0)
        cfg.video_recorders = [
            VideoRecorderCfg(source="viz:newton", output_dir=video_dir, video_length=round(SKILLS[skill]["seconds"] / 0.02))
        ]


class Camera:
    """Follows the first robot from the side: along the ground, and also upwards in a flip."""

    def __init__(self, env, skill: str):
        self.env, self.flies = env, skill in ("Backflip", "FrontFlip")
        self.target = None
        # Mostly from the side, a little from the front, and on the side of the kicking foot.
        distance, side = (1.05, -1.0) if self.flies else (0.8, 1.0 if skill == "KickLeft" else -1.0)
        offset = torch.tensor([[0.45 * distance, 0.89 * side * distance, 0.0]], device=env.device)
        self.offset = quat_apply_yaw(env.scene["robot"].data.root_link_quat_w.torch[:1], offset)[0].tolist()
        self.follow()

    def follow(self) -> None:
        x, y, z = self.env.scene["robot"].data.root_link_pos_w.torch[0].tolist()
        now = (x, y, z if self.flies else CAMERA_HEIGHT)
        old = self.target or now
        # Smoothed, so that a shaking robot does not shake the picture.
        self.target = tuple(a + 0.25 * (b - a) for a, b in zip(old, now, strict=True))
        x, y, z = self.target
        self.env.sim.set_camera_view((x + self.offset[0], y + self.offset[1], z + 0.2), self.target)


def pct(mask: torch.Tensor) -> float:
    return round(100.0 * mask.float().mean().item(), 1)


def summary(name: str, values: torch.Tensor) -> dict[str, float | None]:
    """The share of the robots for true-or-false values, the median of the others."""
    if values.dtype == torch.bool:
        return {f"{name}_pct": pct(values)}
    values = values[~values.isnan()]
    return {name: round(values.median().item(), 3) if len(values) else None}


def score(env, policy, skill: str, filmed: bool) -> dict:
    task, test = env.unwrapped, SKILLS[skill]
    task.common_step_counter = 10**7  # every curriculum at its last stage
    obs, _ = env.reset()
    starts = {name: mask(task) for name, (_, mask) in test.get("starts", {}).items()}
    camera = Camera(task, skill) if filmed else None
    broken = torch.zeros(task.num_envs, dtype=torch.bool, device=task.device)
    log: dict[str, list[torch.Tensor]] = {}

    def snapshot() -> None:
        now = {"cos": trunk_cos_tilt(task), "z": trunk_height(task)} | (test["watch"](task) if "watch" in test else {})
        for name, value in now.items():
            log.setdefault(name, []).append(value.clone())

    snapshot()
    for _ in range(round(test["seconds"] / task.step_dt)):
        obs, _, dones, _ = env.step(policy(obs))
        broken |= dones.bool()  # nan_state is the only termination left
        snapshot()
        if camera:
            camera.follow()
    seen, dt = {name: torch.stack(values) for name, values in log.items()}, task.step_dt
    upright = (seen["cos"] > STAND_COS) & (seen["z"] > STAND_Z)
    standing = upright[-round(1.0 / dt) :].all(0) & ~broken
    done, numbers = test["judge"](task, seen, standing, dt) if "judge" in test else (standing, {})
    out = {"skill": skill, "envs": task.num_envs, "nan_envs": int(broken.sum()), "success_pct": pct(done)}
    out["standing_end_pct"] = pct(standing)
    if not test.get("may_lie"):
        out["fell_pct"] = pct((seen["cos"] < 0.5).any(0) | broken)
    for name, values in numbers.items():
        out |= summary(name, values)
    for name, group in starts.items():
        if group.any():
            out[name] = {"envs": int(group.sum()), "success_pct": pct(done[group])}
            for number, values in numbers.items():
                out[name] |= summary(number, values[group])
    return out


def export_onnx(runner, path: Path) -> None:
    """Write the policy as one file. RSL-RL's exporter may put the weights in a second one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        runner.export_policy_to_onnx(path=folder, filename="policy.onnx")
        onnx.save(onnx.load(f"{folder}/policy.onnx"), path)


def main() -> None:
    args = parse_args()
    load_external_tasks()
    task = f"Replica-{args.skill}-Flat-MicroDuck-HD1910FT"
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    with tempfile.TemporaryDirectory() as video_dir:
        prepare(env_cfg, args.skill, args, video_dir)
        with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
            agent_cfg.device = env_cfg.sim.device
            configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
            env = gym.make(task, cfg=env_cfg)
            cleanup.callback(close_env, env)
            env = wrap_rsl_rl_env(env, agent_cfg)
            runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
            runner.load(str(args.checkpoint), map_location=agent_cfg.device)
            if args.onnx:
                export_onnx(runner, args.onnx)
            with torch.inference_mode():
                policy = runner.get_inference_policy(device=env.unwrapped.device)
                result = score(env, policy, args.skill, filmed=args.video is not None)
        if args.video:
            (clip,) = Path(video_dir).glob("*.mp4")
            shutil.move(clip, args.video)
    result["checkpoint"] = str(args.checkpoint)
    print("RESULT " + json.dumps(result), flush=True)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
