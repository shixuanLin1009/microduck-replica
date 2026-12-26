"""What the get-up task needs beyond Isaac Lab's own: the standing rewards count only for a robot on its feet.

The original rewards were trained for 6000 iterations and the robot stopped at a tripod of both feet
and the top of its head: trunk at standing height, legs in the standing pose, most of the pay.
"""

from __future__ import annotations

import math

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz

from .common_mdp import robot_data, touches_ground
from .pollen import mdp


def _share(env, share: float) -> torch.Tensor:
    """1 while only the feet touch the ground, ``share`` while anything else does."""
    return 1.0 - (1.0 - share) * touches_ground(env, "nonfoot_ground_contact").float()


def joint_pose_gaussian(env, share: float, std: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return _share(env, share) * mdp.joint_pose_gaussian(env, std, asset_cfg)


def root_height_gaussian(env, share: float, target_height: float, std: float) -> torch.Tensor:
    return _share(env, share) * mdp.root_height_gaussian(env, target_height, std)


def upright_gaussian_at_height(
    env, share: float, std: float, height_low: float, height_high: float
) -> torch.Tensor:
    return _share(env, share) * mdp.upright_gaussian_at_height(env, std, height_low, height_high)


def standing_composite_score(
    env,
    share: float,
    target_height: float,
    height_std: float,
    upright_std: float,
    pose_std: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    return _share(env, share) * mdp.standing_composite_score(
        env, target_height, height_std, upright_std, pose_std, asset_cfg
    )


def body_pose_tracking_6d(
    env,
    share: float,
    command_name: str,
    nominal_height: float,
    xy_std: float,
    z_std: float,
    angle_std: float,
    axis_weights: tuple[float, float, float, float, float, float],
) -> torch.Tensor:
    return _share(env, share) * mdp.body_pose_tracking_6d(
        env, command_name, nominal_height, xy_std, z_std, angle_std, axis_weights=axis_weights
    )


def lean_some_robots(env, env_ids, prob: float, max_pitch: float) -> None:
    """Start a share of the episodes half fallen, forwards or backwards, with the feet near the ground.

    These starts are the middle of a recovery, so the robot meets the last part of the movement
    before it can do the first. Runs after ``reset_ground_state`` and overwrites its pose.
    """
    ids = torch.arange(env.num_envs, device=env.device)
    if env_ids is not None:
        ids = ids[env_ids]
    ids = ids[torch.rand(len(ids), device=env.device) < prob]
    if len(ids) == 0:
        return
    pitch = (2.0 * torch.rand(len(ids), device=env.device) - 1.0) * max_pitch
    yaw = (2.0 * torch.rand(len(ids), device=env.device) - 1.0) * math.pi
    data = robot_data(env)
    pose = torch.zeros(len(ids), 7, device=env.device)
    pose[:, :3] = data.root_link_pos_w.torch[ids]
    pose[:, 2] = env.scene.env_origins[ids, 2] + (0.115 * torch.cos(pitch) + 0.01).clamp(min=0.06)
    pose[:, 3:] = quat_from_euler_xyz(torch.zeros_like(pitch), pitch, yaw)
    robot = env.scene["robot"]
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    robot.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros_like(pose[:, :6]), env_ids=ids)
    joints = data.default_joint_pos.torch[ids]
    robot.write_joint_position_to_sim_index(position=joints, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joints), env_ids=ids)


def reset_turn_to_front(env, env_ids) -> None:
    """Forget the last episode's best. NaN: the first step of the episode sets it without pay."""
    if not hasattr(env, "_microduck_front_best"):
        env._microduck_front_best = torch.full((env.num_envs,), float("nan"), device=env.device)
    env._microduck_front_best[slice(None) if env_ids is None else env_ids] = float("nan")


def turn_to_front(env) -> torch.Tensor:
    """New progress of turning from the back over the side to the front. Sums to 1 for half a turn.

    From the front the robot always got up, from the back and the side never: lying there pays the
    same in every direction, so nothing led it over. Rolling and tipping over the head both count.
    """
    front = torch.nan_to_num(robot_data(env).projected_gravity_b.torch[:, 0], nan=-1.0).clamp(-1.0, 0.8)
    best = torch.where(env._microduck_front_best.isnan(), front, env._microduck_front_best)
    env._microduck_front_best = torch.maximum(best, front)
    return (env._microduck_front_best - best) / (1.8 * env.step_dt)
