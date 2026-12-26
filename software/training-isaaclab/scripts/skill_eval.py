#!/usr/bin/env python3
"""Headless score, and optional video, of a skill checkpoint on the HD-1910 robot.

Runs one episode per environment in the skill's training environment at its final curriculum
stage: domain randomization stays on, pushes and early terminations are off. The numbers mean the
same as those of ``software/training/scripts/skill_eval.py``. Run it from the Isaac Lab folder:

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
from isaaclab.utils.math import quat_apply, quat_apply_yaw
from isaaclab.visualizers import VisualizerCfg
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_tasks.utils import resolve_task_config

from microduck_hd1910_isaaclab.skills import dance_mdp, flip_mdp, hop_mdp, tumble_mdp
from microduck_hd1910_isaaclab.skills.common_mdp import trunk_cos_tilt, trunk_height

# skill: (name in the task id, seconds to run)
SKILLS = {
    "standup": ("StandUp", 8.0),
    "kick-right": ("KickRight", 5.0),
    "kick-left": ("KickLeft", 5.0),
    "hop": ("Hop", 3.0),
    "backflip": ("Backflip", 5.0),
    "frontflip": ("FrontFlip", 5.0),
    "backtumble": ("BackTumble", 6.0),
    "fronttumble": ("FrontTumble", 6.0),
    "dance": ("Dance", 18.2),
}
HOP_AT_S = 0.5
CAMERA_HEIGHT = 0.1
STAND_COS, STAND_Z = math.cos(math.radians(20.0)), 0.095  # the nominal stand is z = 0.115
FULL_TURN_DEG = 330.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("skill", choices=list(SKILLS))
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
    if skill == "standup":
        cfg.curriculum.ground_state_mix = None
        cfg.events.lean = None
        cfg.events.set_ground_state.params.update(
            face_down_prob=0.4, face_up_prob=0.4, sitting_prob=0.2, standing_prob=0.0,
            face_up_roll_max=math.radians(90.0),
        )
        # The plain "get up and stand" case: head and trunk commands at zero.
        cfg.commands.head_pose.zero_command_prob = cfg.commands.body_pose.zero_command_prob = 1.0
    elif skill == "hop":
        cfg.commands.base_velocity.delay_range_s = (HOP_AT_S, HOP_AT_S)
        cfg.commands.base_velocity.recover_s = 1.0e6  # one jump only
    elif skill in ("backflip", "frontflip"):
        cfg.events.draw_toss.params["hold_range"] = (1.0, 2.0)
    elif skill in ("backtumble", "fronttumble"):
        cfg.curriculum.midway_starts = None
        cfg.events.start_tumble.params["midway_prob"] = 0.0
        cfg.commands.base_velocity.delay_range_s = (HOP_AT_S, HOP_AT_S)
    if args.video:
        # Camera decides the view at every step; this only makes the visualizer exist from the start.
        cfg.sim.visualizer_cfgs = VisualizerCfg(eye=(0.5, -0.5, 0.25), lookat=(0.0, 0.0, CAMERA_HEIGHT), focal_length=24.0)
        cfg.video_recorders = [
            VideoRecorderCfg(source="viz:newton", output_dir=video_dir, video_length=round(SKILLS[skill][1] / 0.02))
        ]


class Camera:
    """Follows the first robot from the side: along the ground, and also upwards in a flip."""

    def __init__(self, env, skill: str):
        self.env, self.flies = env, skill in ("backflip", "frontflip")
        self.target = None
        # Mostly from the side, a little from the front, and on the side of the kicking foot.
        distance, side = (1.05, -1.0) if self.flies else (0.8, 1.0 if skill == "kick-left" else -1.0)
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


class Recorder:
    """What the robots did, as one tensor per quantity of shape (time, num_envs, ...)."""

    def __init__(self, env, skill: str):
        self.env, self.skill = env, skill
        self.log: dict[str, list[torch.Tensor]] = {}
        self.robot = env.scene["robot"]
        ahead = torch.tensor([[1.0, 0.0, 0.0]], device=env.device).repeat(env.num_envs, 1)
        heading = quat_apply(self.robot.data.root_link_quat_w.torch, ahead)[:, :2]
        self.heading = heading / heading.norm(dim=1, keepdim=True)
        self.dance_params = env.reward_manager.get_term_cfg("feet_drift").params if skill == "dance" else None
        self.feet = env.reward_manager.get_term_cfg("hop_landing").params["sensor_cfg"] if skill == "hop" else None
        self.snapshot()

    def snapshot(self) -> None:
        env = self.env
        now = {
            "gx": self.robot.data.projected_gravity_b.torch[:, 0],
            "cos": trunk_cos_tilt(env),
            "z": trunk_height(env),
            "xy": self.robot.data.root_link_pos_w.torch[:, :2],
        }
        if self.skill.startswith("kick"):
            ball = env.scene["ball"].data
            now["ball_speed"] = (ball.root_link_lin_vel_w.torch[:, :2] * self.heading).sum(1)
            now["ball_xy"] = ball.root_link_pos_w.torch[:, :2]
        elif self.skill == "hop":
            now["crashed"] = hop_mdp.ground_contact(env, "nonfoot_ground_contact")
            now["air"] = hop_mdp._air_time(env, self.feet).min(dim=1).values
        elif self.skill == "dance":
            now["error"] = dance_mdp.error_obs(env, **self.dance_params)
        for name, value in now.items():
            self.log.setdefault(name, []).append(value.clone())

    def stacked(self) -> dict[str, torch.Tensor]:
        return {name: torch.stack(values) for name, values in self.log.items()}


def pct(mask: torch.Tensor) -> float:
    return round(100.0 * mask.float().mean().item(), 1)


def median(values: torch.Tensor, scale: float = 1.0, digits: int = 3) -> float:
    return round(scale * values.float().median().item(), digits)


def standup_result(s, standing, upright, dt) -> dict:
    gx, cos = s["gx"][0], s["cos"][0]
    groups = {"face_down": gx > 0.5, "face_up": gx < -0.5, "sitting": cos > 0.8}
    groups["on_side"] = ~(groups["face_down"] | groups["face_up"] | groups["sitting"])
    # The first moment after which the robot stays standing to the end.
    since = len(upright) - upright.flip(0).int().cumprod(0).sum(0)
    out = {"standing_pct": pct(standing)}
    for name, group in groups.items():
        if group.any():
            up = group & standing
            out[name] = {
                "envs": int(group.sum()),
                "standing_pct": pct(standing[group]),
                "median_time_s": median(since[up] * dt) if up.any() else None,
            }
    return out


def kick_result(s, heading) -> dict:
    peak = s["ball_speed"].max(0).values
    rolled = ((s["ball_xy"][-1] - s["ball_xy"][0]) * heading).sum(1)
    return {"hit_pct": pct(peak > 0.1), "ball_peak_speed_mps": median(peak), "ball_distance_m": median(rolled)}


def hop_result(s, standing, dt) -> dict:
    on = round(HOP_AT_S / dt)
    # Lying on the back also keeps both feet in the air, so only an upright robot that has touched
    # the ground with nothing but its feet is flying.
    ok = (s["crashed"].int().cumsum(0) == 0) & (s["cos"] > 0.87)
    flight = (s["air"] * ok)[on:].max(0).values
    flew = flight >= 0.04
    return {
        "flew_pct": pct(flew),
        "landed_pct": pct(flew & standing),
        "flight_s": median(flight),
        "ballistic_height_cm": round(100 * 9.81 * median(flight) ** 2 / 8, 2),
        "trunk_rise_cm": median((s["z"] * ok)[on:].max(0).values - s["z"][on], 100, 2),
        "drift_cm": median((s["xy"][-1] - s["xy"][on]).norm(dim=1), 100, 1),
        "crashed_pct": pct(s["crashed"].any(0)),
    }


def flip_result(s, standing, state) -> dict:
    turned = torch.rad2deg(state.best_turned)  # the best single flight
    full = turned >= FULL_TURN_DEG
    return {
        "median_turn_deg": median(turned, digits=0),
        "full_turn_pct": pct(full),
        "launched_standing_pct": pct(state.launch_quality > 0.5),
        "landed_pct": pct(full & standing),
        "apex_trunk_height_m": median(s["z"].max(0).values),
    }


def tumble_result(standing, state) -> dict:
    turned = torch.rad2deg(state.best)
    full = turned >= FULL_TURN_DEG
    return {
        "median_turn_deg": median(turned, digits=0),
        "median_turn_in_air_deg": median(torch.rad2deg(state.air), digits=0),
        "median_sideways_tilt_deg": median(torch.rad2deg(torch.asin(state.lean.clamp(max=1.0))), digits=0),
        "full_turn_pct": pct(full),
        "turned_again_pct": pct(turned > 540.0),
        "landed_pct": pct(full & standing),
    }


def dance_result(s) -> dict:
    rms = s["error"][1:].square().mean(0).sqrt()  # (num_envs, channel)
    degrees = 180.0 / math.pi
    return {
        "trunk_rms_deg": {n: median(rms[:, i], degrees, 1) for i, n in enumerate(("roll", "pitch", "yaw"))},
        "trunk_height_rms_mm": median(rms[:, 3], 1000, 1),
        "head_rms_deg": median(rms[:, 4:], degrees, 1),
    }


def score(env, policy, skill: str, filmed: bool) -> dict:
    task = env.unwrapped
    task.common_step_counter = 10**7  # every curriculum at its last stage
    obs, _ = env.reset()
    recorder = Recorder(task, skill)
    camera = Camera(task, skill) if filmed else None
    broken = torch.zeros(task.num_envs, dtype=torch.bool, device=task.device)
    for _ in range(round(SKILLS[skill][1] / task.step_dt)):
        obs, _, dones, _ = env.step(policy(obs))
        broken |= dones.bool()  # nan_state is the only termination left
        recorder.snapshot()
        if camera:
            camera.follow()
    s, dt = recorder.stacked(), task.step_dt
    upright = (s["cos"] > STAND_COS) & (s["z"] > STAND_Z)
    standing = upright[-round(1.0 / dt) :].all(0) & ~broken
    out = {"skill": skill, "envs": task.num_envs, "nan_envs": int(broken.sum())}
    if skill == "standup":
        return out | standup_result(s, standing, upright, dt)
    if skill in ("backflip", "frontflip"):
        out |= flip_result(s, standing, flip_mdp.flip_state(task))
    elif skill in ("backtumble", "fronttumble"):
        out |= tumble_result(standing, tumble_mdp.tumble_state(task))
    else:
        if skill == "hop":
            out |= hop_result(s, standing, dt)
        elif skill == "dance":
            out |= dance_result(s)
        else:
            out |= kick_result(s, recorder.heading)
        out["fell_pct"] = pct((s["cos"] < 0.5).any(0) | broken)
    return out | {"standing_end_pct": pct(standing)}


def export_onnx(runner, path: Path) -> None:
    """Write the policy as one file. RSL-RL's exporter may put the weights in a second one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        runner.export_policy_to_onnx(path=folder, filename="policy.onnx")
        onnx.save(onnx.load(f"{folder}/policy.onnx"), path)


def main() -> None:
    args = parse_args()
    load_external_tasks()
    task = f"Replica-{SKILLS[args.skill][0]}-Flat-MicroDuck-HD1910FT"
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
