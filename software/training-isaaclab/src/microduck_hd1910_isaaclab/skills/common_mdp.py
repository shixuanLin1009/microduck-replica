"""Small readers shared by the hop, flip and dance terms. Quaternions are (x, y, z, w)."""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg


def robot_data(env):
    return env.scene["robot"].data


def trunk_height(env) -> torch.Tensor:
    """Trunk height above the ground of its environment [m]."""
    return torch.nan_to_num(robot_data(env).root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2], nan=0.0)


def trunk_cos_tilt(env) -> torch.Tensor:
    """1 upright, 0 lying, -1 upside down. A broken state reads as upside down."""
    return -torch.nan_to_num(robot_data(env).projected_gravity_b.torch[:, 2], nan=1.0)


def joint_offset(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Selected joints relative to the standing pose [rad]."""
    data = robot_data(env)
    ids = asset_cfg.joint_ids
    return data.joint_pos.torch[:, ids] - data.default_joint_pos.torch[:, ids]


def touches_ground(env, sensor_name: str) -> torch.Tensor:
    """Whether any shape of a terrain-filtered contact sensor touches the ground. Shape is (num_envs,)."""
    forces = env.scene.sensors[sensor_name].data.force_matrix_w.torch
    return (forces.norm(dim=-1) > 0.0).flatten(start_dim=1).any(dim=1)


def smoothstep(t: torch.Tensor) -> torch.Tensor:
    t = t.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def tilt_gate(env, full_deg: float, zero_deg: float) -> torch.Tensor:
    """1 while the trunk tilts less than ``full_deg``, 0 beyond ``zero_deg``."""
    tilt = torch.rad2deg(torch.acos(trunk_cos_tilt(env).clamp(-1.0, 1.0)))
    return smoothstep((zero_deg - tilt) / (zero_deg - full_deg))
