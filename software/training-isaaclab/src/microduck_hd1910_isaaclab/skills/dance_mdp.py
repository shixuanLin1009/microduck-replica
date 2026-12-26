"""Follow the dance of dance_motion.py. The command is its clock: ``[cos 2 pi phi, sin 2 pi phi, 0]``.

Ported from pollen-robotics/microduck_rl, branch expressive-motions, by way of software/training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply

from .common_mdp import joint_offset, robot_data
from .dance_motion import CHANNELS, SETTLE_FROM, SETTLE_RAMP, reference

STAND_HEIGHT = 0.1152
"""Trunk height above the feet when standing, servo sag included [m]."""

FOOT_POINT = (0.0, -0.0238146, -0.0140852)
"""Centre of the sole in the ankle frame [m], the ``left_foot`` / ``right_foot`` site of the model."""

CAPTURE_STEPS = 6
"""The heading and the footprint that count as zero are read during these first steps of an episode."""


@dataclass
class DanceState:
    yaw0: torch.Tensor
    feet0: torch.Tensor
    step: int = -1
    offset: torch.Tensor | None = None
    rate: torch.Tensor | None = None
    feet: torch.Tensor | None = None
    feet_vel: torch.Tensor | None = None
    target: torch.Tensor | None = None
    target_rate: torch.Tensor | None = None


def dance_phase(env) -> torch.Tensor:
    return env.command_manager.get_term("base_velocity").phase


def dance_state(env, foot_cfg: SceneEntityCfg, head_cfg: SceneEntityCfg) -> DanceState:
    """The robot's offsets in the dance's channels, their rates, and the feet. Computed once per step.

    Rewards run before resets and observations after them, so an episode's first steps are read again
    until CAPTURE_STEPS have passed.
    """
    if not hasattr(env, "_microduck_dance"):
        env._microduck_dance = DanceState(
            torch.zeros(env.num_envs, device=env.device), torch.zeros(env.num_envs, 2, 3, device=env.device)
        )
    s = env._microduck_dance
    data = robot_data(env)
    x, y, z, w = torch.nan_to_num(data.root_link_quat_w.torch, nan=0.0).unbind(-1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin((2.0 * (w * y - z * x)).clamp(-1.0, 1.0))
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    ids = foot_cfg.body_ids
    arm = torch.tensor(FOOT_POINT, device=env.device).expand(env.num_envs, 2, 3)
    arm = quat_apply(data.body_link_quat_w.torch[:, ids], arm)
    s.feet = data.body_link_pos_w.torch[:, ids] + arm
    s.feet_vel = data.body_link_lin_vel_w.torch[:, ids] + torch.cross(
        data.body_link_ang_vel_w.torch[:, ids], arm, dim=-1
    )
    if s.step != env.common_step_counter:
        s.step = int(env.common_step_counter)
        fresh = env.episode_length_buf <= CAPTURE_STEPS
        s.yaw0 = torch.where(fresh, yaw, s.yaw0)
        s.feet0 = torch.where(fresh[:, None, None], s.feet, s.feet0)

    turn = torch.atan2(torch.sin(yaw - s.yaw0), torch.cos(yaw - s.yaw0))
    dz = data.root_link_pos_w.torch[:, 2] - s.feet[:, :, 2].mean(dim=1) - STAND_HEIGHT
    s.offset = torch.cat((torch.stack((roll, pitch, turn, dz), dim=-1), joint_offset(env, head_cfg)), dim=-1)

    p, q, r = data.root_link_ang_vel_b.torch.unbind(-1)
    cos_pitch = torch.cos(pitch).clamp(min=0.1)
    turning = torch.sin(roll) * q + torch.cos(roll) * r
    s.rate = torch.stack(
        (
            p + turning * torch.sin(pitch) / cos_pitch,
            torch.cos(roll) * q - torch.sin(roll) * r,
            turning / cos_pitch,
            data.root_link_lin_vel_w.torch[:, 2] - s.feet_vel[:, :, 2].mean(dim=1),
        ),
        dim=-1,
    )
    s.target, s.target_rate = reference(dance_phase(env))
    return s


def _columns(channels) -> list[int]:
    return [CHANNELS.index(ch) for ch in channels]


def track(env, channels, std: float, foot_cfg: SceneEntityCfg, head_cfg: SceneEntityCfg) -> torch.Tensor:
    s = dance_state(env, foot_cfg, head_cfg)
    err = (s.offset - s.target)[:, _columns(channels)]
    return torch.nan_to_num(torch.exp(-((err / std) ** 2)).mean(dim=-1), nan=0.0)


def track_rate(env, channel: str, std: float, foot_cfg: SceneEntityCfg, head_cfg: SceneEntityCfg) -> torch.Tensor:
    s = dance_state(env, foot_cfg, head_cfg)
    i = CHANNELS.index(channel)
    return torch.nan_to_num(torch.exp(-(((s.rate[:, i] - s.target_rate[:, i]) / std) ** 2)), nan=0.0)


def deviation(env, channels, free: float, foot_cfg: SceneEntityCfg, head_cfg: SceneEntityCfg) -> torch.Tensor:
    """Error beyond ``free`` [rad], summed over the channels."""
    s = dance_state(env, foot_cfg, head_cfg)
    err = (s.offset - s.target)[:, _columns(channels)]
    return torch.nan_to_num((err.abs() - free).clamp(min=0.0).sum(dim=-1), nan=0.0)


def feet_drift(env, foot_cfg: SceneEntityCfg, head_cfg: SceneEntityCfg) -> torch.Tensor:
    s = dance_state(env, foot_cfg, head_cfg)
    distance = (s.feet - s.feet0)[:, :, :2].norm(dim=-1)
    return torch.nan_to_num(distance.clamp(max=0.05).sum(dim=-1), nan=0.0)


def feet_lift(env, foot_cfg: SceneEntityCfg, head_cfg: SceneEntityCfg) -> torch.Tensor:
    s = dance_state(env, foot_cfg, head_cfg)
    lift = (s.feet - s.feet0)[:, :, 2] - 0.003
    return torch.nan_to_num(lift.clamp(0.0, 0.05).sum(dim=-1), nan=0.0)


def feet_slip(env, foot_cfg: SceneEntityCfg, head_cfg: SceneEntityCfg) -> torch.Tensor:
    s = dance_state(env, foot_cfg, head_cfg)
    return torch.nan_to_num(s.feet_vel[:, :, :2].norm(dim=-1).sum(dim=-1), nan=0.0)


def _settle_gate(env) -> torch.Tensor:
    ramp = ((dance_phase(env) - SETTLE_FROM) / SETTLE_RAMP).clamp(0.0, 1.0)
    return 0.5 - 0.5 * torch.cos(math.pi * ramp)


def settle_pose(env, asset_cfg: SceneEntityCfg, std: float = 0.15) -> torch.Tensor:
    err = joint_offset(env, asset_cfg)
    return torch.nan_to_num(_settle_gate(env) * torch.exp(-((err / std) ** 2)).mean(dim=-1), nan=0.0)


def settle_pose_deviation(env, asset_cfg: SceneEntityCfg, free: float = 0.03) -> torch.Tensor:
    err = joint_offset(env, asset_cfg).abs()
    return torch.nan_to_num(_settle_gate(env) * (err - free).clamp(min=0.0).sum(dim=-1), nan=0.0)


def settle_still(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    vel = robot_data(env).joint_vel.torch[:, asset_cfg.joint_ids]
    return torch.nan_to_num(_settle_gate(env) * vel.square().sum(dim=-1), nan=0.0)


def joint_overspeed(env, asset_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    vel = torch.nan_to_num(robot_data(env).joint_vel.torch[:, asset_cfg.joint_ids], nan=0.0)
    return (vel.abs() - threshold).clamp(min=0.0).square().sum(dim=-1)


def joint_limit_proximity(env, asset_cfg: SceneEntityCfg, margin: float) -> torch.Tensor:
    data = robot_data(env)
    pos = torch.nan_to_num(data.joint_pos.torch[:, asset_cfg.joint_ids], nan=0.0)
    limits = data.joint_pos_limits.torch[:, asset_cfg.joint_ids]
    room = torch.minimum(pos - limits[..., 0], limits[..., 1] - pos)
    return ((margin - room).clamp(min=0.0) / margin).square().sum(dim=-1)


def action_overrun(env, asset_cfg: SceneEntityCfg, action_name: str = "joint_pos") -> torch.Tensor:
    """How far the unclipped targets go beyond the joint limits [rad], summed over the joints."""
    data = robot_data(env)
    ids = asset_cfg.joint_ids
    target = data.default_joint_pos.torch[:, ids] + env.action_manager.get_term(action_name).raw_actions
    limits = data.joint_pos_limits.torch[:, ids]
    over = (limits[..., 0] - target).clamp(min=0.0) + (target - limits[..., 1]).clamp(min=0.0)
    return torch.nan_to_num(over, nan=0.0).sum(dim=-1)


def reference_obs(env) -> torch.Tensor:
    return reference(dance_phase(env))[0]


def error_obs(env, foot_cfg: SceneEntityCfg, head_cfg: SceneEntityCfg) -> torch.Tensor:
    s = dance_state(env, foot_cfg, head_cfg)
    return torch.nan_to_num(s.offset - s.target, nan=0.0)


def feet_offset_obs(env, foot_cfg: SceneEntityCfg, head_cfg: SceneEntityCfg) -> torch.Tensor:
    s = dance_state(env, foot_cfg, head_cfg)
    return torch.nan_to_num((s.feet - s.feet0).flatten(start_dim=1), nan=0.0)


def set_joint_limits(env, env_ids, asset_cfg: SceneEntityCfg, limit: float) -> None:
    """Startup event: symmetric position limits [rad] for the selected joints."""
    robot = env.scene[asset_cfg.name]
    limits = torch.tensor([-limit, limit], device=env.device).expand(env.num_envs, len(asset_cfg.joint_ids), 2)
    robot.write_joint_position_limit_to_sim_index(limits=limits.clone(), joint_ids=asset_cfg.joint_ids)
