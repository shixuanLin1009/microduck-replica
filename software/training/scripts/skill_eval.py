#!/usr/bin/env python3
"""Headless evaluation (and optional video) of a skill policy on the HD-1910 robot.

Runs an exported 61 -> 14 ONNX in its training env at the final curriculum stage,
with domain randomization but no pushes and no early terminations, one episode per env.

  uv run scripts/skill_eval.py standup policy.onnx
  uv run scripts/skill_eval.py kick-right policy.onnx --video out.mp4   # MUJOCO_GL=egl
  uv run scripts/skill_eval.py hop policy.onnx --json out.json

A policy trained for the XL330 robot (Pollen's releases) can be passed too: it then
runs on the HD-1910 robot, which is the baseline for "do we need to retrain?".
"""

import argparse
import json
import math

import onnx
import torch
from onnx import numpy_helper

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks import mdp as microduck_mdp

TASKS = {
    "standup": "Mjlab-StandUp-Flat-MicroDuck-HD1910FT",
    "kick-right": "Mjlab-BallKickRight-Flat-MicroDuck-HD1910FT",
    "kick-left": "Mjlab-BallKickLeft-Flat-MicroDuck-HD1910FT",
    "hop": "Mjlab-Hop-Flat-MicroDuck-HD1910FT",
    "dance": "Mjlab-Dance-Flat-MicroDuck-HD1910FT",
    "backflip": "Mjlab-Backflip-Flat-MicroDuck-HD1910FT",
    "frontflip": "Mjlab-FrontFlip-Flat-MicroDuck-HD1910FT",
}
SECONDS = {
    "standup": 8.0, "kick-right": 5.0, "kick-left": 5.0, "hop": 3.0,
    "dance": 18.2, "backflip": 5.0, "frontflip": 5.0,
}
STAND_COS, STAND_Z = math.cos(math.radians(20.0)), 0.095  # nominal stand is z = 0.115


class OrtPolicy:
    """onnxruntime, one env at a time: for graphs that are more than a plain MLP."""

    def __init__(self, path: str, device: str):
        import onnxruntime as ort

        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.name, self.device = self.session.get_inputs()[0].name, device

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        rows = [self.session.run(None, {self.name: r[None]})[0] for r in x.cpu().numpy()]
        return torch.cat([torch.from_numpy(a) for a in rows]).to(self.device)


class OnnxMlp(torch.nn.Module):
    """Batched torch replica of an exported actor (normalizer, Gemm, Elu)."""

    OPS = {"Sub", "Add", "Mul", "Div", "Gemm", "Elu", "Constant", "Identity"}

    def __init__(self, path: str, device: str):
        super().__init__()
        graph = onnx.load(path).graph
        self.const = {
            i.name: torch.as_tensor(numpy_helper.to_array(i).copy(), device=device)
            for i in graph.initializer
        }
        self.nodes = list(graph.node)
        self.input, self.output = graph.input[0].name, graph.output[0].name

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        val = {**self.const, self.input: x}
        for n in self.nodes:
            a = [val[i] for i in n.input if i]
            attr = {k.name: onnx.helper.get_attribute_value(k) for k in n.attribute}
            if n.op_type == "Sub":
                out = a[0] - a[1]
            elif n.op_type == "Add":
                out = a[0] + a[1]
            elif n.op_type == "Mul":
                out = a[0] * a[1]
            elif n.op_type == "Div":
                out = a[0] / a[1]
            elif n.op_type == "Gemm":
                w = a[1].T if attr.get("transB", 0) else a[1]
                out = a[0] @ w * attr.get("alpha", 1.0)
                if len(a) > 2:
                    out = out + a[2] * attr.get("beta", 1.0)
            elif n.op_type == "Elu":
                out = torch.nn.functional.elu(a[0], alpha=attr.get("alpha", 1.0))
            elif n.op_type == "Constant":
                out = torch.as_tensor(numpy_helper.to_array(attr["value"]).copy(), device=x.device)
            elif n.op_type == "Identity":
                out = a[0]
            else:
                raise ValueError(f"unsupported ONNX op {n.op_type}")
            val[n.output[0]] = out
        return val[self.output]


def build_env(skill: str, num_envs: int, device: str, seed: int, video: bool) -> ManagerBasedRlEnv:
    cfg = load_env_cfg(TASKS[skill])
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.episode_length_s = 1e5
    cfg.events.pop("push_robot", None)
    cfg.curriculum.pop("push_magnitude", None)
    for name in [k for k in cfg.terminations if k != "nan_state"]:
        cfg.terminations.pop(name)
    if skill == "standup":
        cfg.curriculum.pop("ground_state_mix", None)
        cfg.events["set_ground_state"].params.update(
            face_down_prob=0.4, face_up_prob=0.4, sitting_prob=0.2, standing_prob=0.0
        )
        # The plain "get up and stand" case: head and trunk commands at zero.
        for name in ("head_pose", "body_pose"):
            if name in cfg.commands:
                cfg.commands[name].zero_command_prob = 1.0
    if skill == "hop":
        # One trigger at t = 0.5 s in every env.
        cfg.commands["twist"].delay_range_s = (0.5, 0.5)
        cfg.commands["twist"].recover_s = 1e6
    if skill in ("backflip", "frontflip"):
        cfg.events["backflip_launch_params"].params["hold_range"] = (1.0, 2.0)
    cfg.viewer.width, cfg.viewer.height = 640, 480
    cfg.viewer.distance, cfg.viewer.elevation = 0.8, -12.0
    env = ManagerBasedRlEnv(cfg, device=device, render_mode="rgb_array" if video else None)
    env.common_step_counter = 10**7  # every curriculum at its last stage
    return env


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("skill", choices=list(TASKS))
    ap.add_argument("onnx_file")
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json", dest="json_file")
    ap.add_argument("--video", help="write an MP4 of env 0")
    args = ap.parse_args()

    ops = {n.op_type for n in onnx.load(args.onnx_file).graph.node}
    policy = (OnnxMlp if ops <= OnnxMlp.OPS else OrtPolicy)(args.onnx_file, args.device)
    env = build_env(args.skill, args.num_envs, args.device, args.seed, bool(args.video))
    robot = env.scene["robot"]
    obs, _ = env.reset()

    log: dict[str, list[torch.Tensor]] = {}
    frames = []

    def record(**values):
        for k, v in values.items():
            log.setdefault(k, []).append(v.clone())

    kick_dir = None
    if args.skill.startswith("kick"):
        from mjlab.utils.lab_api.math import quat_apply  # robot heading at the start

        fwd = torch.tensor([1.0, 0.0, 0.0], device=args.device).repeat(args.num_envs, 1)
        kick_dir = quat_apply(robot.data.root_link_quat_w, fwd)[:, :2]
        kick_dir = kick_dir / kick_dir.norm(dim=1, keepdim=True)
    nan_resets = torch.zeros(args.num_envs, dtype=torch.bool, device=args.device)

    def snapshot():
        d = robot.data
        air = env.scene.sensors["feet_ground_contact"].data.current_air_time[:, :2]
        if args.skill == "hop":
            record(crashed=microduck_mdp.balance_nonfoot_contact(env))
        record(
            g=d.projected_gravity_b,
            z=d.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
            xy=d.root_link_pos_w[:, :2],
            flight=air.min(dim=1).values,
        )
        if kick_dir is not None:
            ball = env.scene["ball"].data
            record(ball_v=(ball.root_link_lin_vel_w[:, :2] * kick_dir).sum(1), ball_xy=ball.root_link_pos_w[:, :2])

        if args.skill == "dance":
            record(dance_err=microduck_mdp.ex_error_obs(env, "Tremendous-V4"))

    snapshot()
    for _ in range(round(SECONDS[args.skill] / env.step_dt)):
        obs, _, terminated, _, _ = env.step(policy(obs["actor"]))
        nan_resets |= terminated
        snapshot()
        if args.video:
            frame = env.render()
            frames.append(frame[0] if frame.ndim == 4 else frame)

    s = {k: torch.stack(v) for k, v in log.items()}  # [time, env, ...]
    dt = env.step_dt
    upright = (-s["g"][..., 2] > STAND_COS) & (s["z"] > STAND_Z)
    last = round(1.0 / dt)
    standing_end = upright[-last:].all(0) & ~nan_resets
    fell = (-s["g"][..., 2] < 0.5).any(0) | nan_resets
    pct = lambda m: round(100.0 * m.float().mean().item(), 1)  # noqa: E731
    med = lambda v: round(v.float().median().item(), 3)  # noqa: E731

    out = {"skill": args.skill, "policy": args.onnx_file, "envs": args.num_envs, "nan_envs": int(nan_resets.sum())}
    if args.skill == "standup":
        gx = s["g"][0, :, 0]
        groups = {"face_down": gx > 0.5, "face_up": gx < -0.5}
        groups["sitting"] = -s["g"][0, :, 2] > 0.8
        groups["on_side"] = ~(groups["face_down"] | groups["face_up"] | groups["sitting"])
        # First moment after which the robot stays standing to the end.
        still_from = len(upright) - upright.flip(0).int().cumprod(0).sum(0)
        for name, mask in groups.items():
            if mask.any():
                ok = mask & standing_end
                out[name] = {
                    "envs": int(mask.sum()),
                    "standing_pct": pct(standing_end[mask]),
                    "median_time_s": med(still_from[ok] * dt) if ok.any() else None,
                }
        out["standing_pct"] = pct(standing_end)
    elif kick_dir is not None:
        peak = s["ball_v"].max(0).values
        roll = ((s["ball_xy"][-1] - s["ball_xy"][0]) * kick_dir).sum(1)
        out.update(hit_pct=pct(peak > 0.1), ball_peak_speed_mps=med(peak), ball_distance_m=med(roll),
                   fell_pct=pct(fell), standing_end_pct=pct(standing_end))
    elif args.skill == "dance":
        rms = s["dance_err"][1:].square().mean(dim=0).sqrt()  # [env, channel]
        deg = lambda i: round(math.degrees(rms[:, i].median().item()), 1)  # noqa: E731
        out.update(
            trunk_rms_deg={"roll": deg(0), "pitch": deg(1), "yaw": deg(2)},
            trunk_height_rms_mm=round(1000 * med(rms[:, 3]), 1),
            head_rms_deg=round(math.degrees(rms[:, 4:].median().item()), 1),
            fell_pct=pct(fell), standing_end_pct=pct(standing_end),
        )
    elif args.skill in ("backflip", "frontflip"):
        turned = torch.rad2deg(env._backflip_max)  # best single airborne arc
        out.update(
            median_turn_deg=round(turned.median().item()), full_turn_pct=pct(turned >= 330.0),
            launched_standing_pct=pct(env._backflip_launch_gate > 0.5),
            landed_pct=pct((turned >= 330.0) & standing_end), standing_end_pct=pct(standing_end),
            apex_trunk_height_m=med(s["z"].max(0).values),
        )
    else:
        on = round(0.5 / dt)
        # Only an upright robot that has not touched the ground with anything but
        # its feet is flying: lying on the back also keeps both feet in the air.
        ok = (s["crashed"].int().cumsum(0) == 0) & (-s["g"][..., 2] > 0.87)
        flight = (s["flight"] * ok)[on:].max(0).values
        flew = flight >= 0.04
        z0 = s["z"][on]
        out.update(
            flew_pct=pct(flew), landed_pct=pct(flew & standing_end), flight_s=med(flight),
            ballistic_height_cm=round(100 * 9.81 * med(flight) ** 2 / 8, 2),
            trunk_rise_cm=round(100 * med((s["z"] * ok)[on:].max(0).values - z0), 2),
            drift_cm=round(100 * med((s["xy"][-1] - s["xy"][on]).norm(dim=1)), 1),
            fell_pct=pct(fell | s["crashed"].any(0)), standing_end_pct=pct(standing_end),
        )
    print("RESULT " + json.dumps(out))
    if args.json_file:
        with open(args.json_file, "w") as f:
            json.dump(out, f, indent=2)
    if args.video:
        import mediapy

        mediapy.write_video(args.video, frames, fps=round(1.0 / dt))
    env.close()


if __name__ == "__main__":
    main()
