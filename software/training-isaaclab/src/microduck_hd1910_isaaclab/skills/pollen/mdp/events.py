# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Robot reset, calibration, payload and perturbation events."""

from __future__ import annotations

import torch
from isaaclab.actuators import BamActuatorCfg
from isaaclab.actuators.newton import read_group_parameter, write_group_parameter
from isaaclab.managers import SceneEntityCfg
import math
from isaaclab.utils.math import quat_from_angle_axis, quat_from_euler_xyz, quat_mul

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from collections.abc import Mapping
    from isaaclab.assets import RigidObject


def randomize_bam_friction(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    scale_range: tuple[float, float] = (0.9, 1.1),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Sample one friction-budget multiplier per environment and broadcast it to all BAM servos."""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    elif isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    scales = torch.empty(len(env_ids), 1, device=env.device).uniform_(*scale_range)
    for name, actuator_cfg in asset.cfg.actuators.items():
        if not isinstance(actuator_cfg, BamActuatorCfg):
            continue
        num_group_joints = read_group_parameter(asset.actuators, name, "drive", "friction_scale").shape[1]
        write_group_parameter(
            asset.actuators,
            name,
            "drive",
            "friction_scale",
            values=scales.expand(len(env_ids), num_group_joints),
            env_ids=env_ids,
        )


_ENCODER_BIAS_ATTR = "_microduck_encoder_bias"

"""Attribute the per-environment encoder bias is cached under on the environment."""


_GROUND_STATE_JOINT_IDS_ATTR = "_microduck_ground_state_joint_ids"

"""Attribute the resolved sitting-pose joint indices are cached under on the environment."""


_CROUCH_PITCH_JITTER = math.radians(10.0)

"""Half-width [rad] of the pitch noise added to a crouch spawn's depth-scaled forward lean."""


_CROUCH_PITCH_MIN = math.radians(5.0)

"""Floor [rad] on a crouch spawn's forward lean, so the shallowest draw is still leaning."""


_CROUCH_ROLL_MAX = math.radians(8.0)

"""Half-width [rad] of the roll noise on a crouch spawn, so no episode starts perfectly sagittal."""


_CROUCH_Z_MARGIN = 0.01

"""Upward margin [m] added to a crouch spawn's height so it settles onto the floor rather than through it."""


def encoder_bias(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """The per-environment, per-joint encoder bias [rad] of an articulation.

    The bias models a joint-encoder calibration error: a constant offset between the joint position
    the servo reports and the one the simulation holds. It is a single quantity read by three
    parties, so it cannot live in any one of them:

    * :func:`~isaaclab_tasks.contrib.microduck.mdp.observations.joint_pos_rel_articulation_biased` **adds** it,
      because that is what the encoders report to the policy;
    * :class:`~isaaclab_tasks.contrib.microduck.mdp.actions.ArticulationEncoderBiasAction`
      **subtracts** it, because the servo closes its position loop on the same biased reading;
    * :func:`randomize_articulation_encoder_bias` samples it.

    A task that never wires :func:`randomize_articulation_encoder_bias` therefore reads an all-zero bias, and
    the biased terms degenerate to their unbiased counterparts.

    Args:
        env: The environment holding the articulation.
        asset_cfg: The articulation the bias belongs to. Only its name is used; the returned tensor
            spans every joint of the articulation, not the selection.

    Returns:
        The encoder bias [rad]. Shape is (num_envs, num_joints).
    """
    store: dict[str, torch.Tensor] | None = getattr(env, _ENCODER_BIAS_ATTR, None)
    if store is None:
        store = {}
        setattr(env, _ENCODER_BIAS_ATTR, store)
    bias = store.get(asset_cfg.name)
    if bias is None:
        asset: Articulation = env.scene[asset_cfg.name]
        bias = torch.zeros(env.num_envs, asset.num_joints, device=env.device)
        store[asset_cfg.name] = bias
    return bias


def randomize_articulation_encoder_bias(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    bias_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Randomize the joint-encoder calibration error of an articulation.

    Args:
        env: The environment holding the articulation.
        env_ids: The environments to resample. Defaults to None, which resamples all of them.
        bias_range: The ``(low, high)`` bounds [rad] of the bias.
        asset_cfg: The articulation and the joints to bias.
    """
    bias = encoder_bias(env, asset_cfg)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    elif isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    joint_ids = asset_cfg.joint_ids
    num_joints = bias.shape[1] if isinstance(joint_ids, slice) else len(joint_ids)
    samples = torch.empty(len(env_ids), num_joints, device=env.device).uniform_(*bias_range)
    if isinstance(joint_ids, slice):
        bias[env_ids] = samples
    else:
        bias[env_ids[:, None], torch.as_tensor(joint_ids, device=env.device)] = samples


def _keyframe_joint_ids(env: ManagerBasedEnv, asset: Articulation, joint_names: tuple[str, ...]) -> list[int]:
    """Resolve, and cache on the environment, the indices of the joints a keyframe overrides."""
    cache: dict[tuple[int, tuple[str, ...]], list[int]] = env.__dict__.setdefault(_GROUND_STATE_JOINT_IDS_ATTR, {})
    key = (id(asset), joint_names)
    joint_ids = cache.get(key)
    if joint_ids is None:
        joint_ids, _ = asset.find_joints(list(joint_names), preserve_order=True)
        cache[key] = joint_ids
    return joint_ids


def reset_ground_state(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    face_down_prob: float,
    face_up_prob: float,
    sitting_prob: float,
    standing_prob: float,
    crouch_prob: float = 0.0,
    prone_z_range: tuple[float, float] | None = None,
    sitting_z_range: tuple[float, float] | None = None,
    standing_z_range: tuple[float, float] | None = None,
    crouch_z_range: tuple[float, float] | None = None,
    sitting_joint_pos: Mapping[str, float] | None = None,
    sitting_joint_noise_std: float = 0.0,
    sitting_tilt_max: float = 0.0,
    face_up_roll_max: float = 0.0,
    crouch_joint_pos: Mapping[str, float] | None = None,
    crouch_depth_range: tuple[float, float] = (0.0, 1.0),
    crouch_pitch_max: float = 0.0,
    crouch_joint_noise: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset an articulation into a named ground pose: face-down, face-up, sitting, standing or crouching.

    The five buckets:

    The probabilities are normalized and need not sum to one. Only the sitting and crouching buckets
    touch the joints; the other three keep whatever the joint reset wrote.

    This term overwrites the root height and orientation, so it must run **after** any root reset it
    shares an episode with, and that reset's horizontal spread is what survives. Isaac Lab fires
    reset events in configuration declaration order.

    Args:
        env: The environment holding the articulation.
        env_ids: The environments to reset. Defaults to None, which resets all of them.
        face_down_prob: Relative probability of the face-down bucket.
        face_up_prob: Relative probability of the face-up bucket.
        sitting_prob: Relative probability of the sitting bucket.
        standing_prob: Relative probability of the standing bucket.
        crouch_prob: Relative probability of the crouching bucket. Defaults to 0.0, which is what
            the tasks with a fixed set of keyframes want.
        prone_z_range: Trunk height band [m] the two prone buckets spawn in, above the environment
            origin. Defaults to None, which is only allowed when both prone buckets are disabled.
        sitting_z_range: Trunk height band [m] the sitting bucket spawns in. Defaults to None, which
            is only allowed when that bucket is disabled.
        standing_z_range: Trunk height band [m] the standing bucket spawns in. Defaults to None,
            which is only allowed when that bucket is disabled.
        crouch_z_range: Trunk height band [m] the crouching bucket **interpolates across**, ordered
            ``(deepest, standing)``. Unlike the other three this is not sampled independently: the
            same depth draw that folds the legs picks the height, so the pose stays self-consistent.
            Defaults to None, which is only allowed when that bucket is disabled.
        sitting_joint_pos: Joint name to angle [rad] the sitting bucket folds its legs into. Joints
            left out of it stay at the stand pose, which is how the neck and head are handled.
            Defaults to None, which is only allowed when that bucket is disabled.
        sitting_joint_noise_std: Standard deviation [rad] of the zero-mean **Gaussian** noise added
            to *every* joint selected by :attr:`asset_cfg` in the sitting bucket, on top of the
            overrides. Defaults to 0.0, which writes the keyframe exactly.
        sitting_tilt_max: Bound [rad] on the uniform pitch and roll the sitting and standing buckets
            are tilted by. Defaults to 0.0, which spawns them exactly upright.
        face_up_roll_max: Bound [rad] on the uniform roll about the body long axis applied to the
            face-up bucket. Defaults to 0.0, which spawns it flat on its back.
        crouch_joint_pos: Joint name to angle [rad] of the *deepest* crouch, which the crouching
            bucket lerps toward by its depth draw. Defaults to None, which is only allowed when that
            bucket is disabled.
        crouch_depth_range: Bounds [-] on the per-environment depth draw, 0 being the stand pose and
            1 being :attr:`crouch_joint_pos` at the bottom of :attr:`crouch_z_range`. Defaults to
            ``(0.0, 1.0)``, the whole stretch.
        crouch_pitch_max: Forward trunk lean [rad] at full depth, before the fixed jitter and floor.
            Defaults to 0.0, which leaves only the jitter.
        crouch_joint_noise: Half-width [rad] of the zero-mean **uniform** noise added to every joint
            selected by :attr:`asset_cfg` in the crouching bucket, on top of the lerp. uses
            a uniform draw here and a Gaussian one for the sitting bucket; both are reproduced.
            Defaults to 0.0.
        asset_cfg: The articulation to reset, and the joints the sitting and crouching noise reach.
            Selecting them by name reproduces exclusion of passive joints, which are not
            part of any keyframe.

    Raises:
        ValueError: If the five probabilities do not sum to a positive number, or if a bucket with a
            positive probability is missing the parameters it spawns from.
    """
    total = face_down_prob + face_up_prob + sitting_prob + standing_prob + crouch_prob
    if total <= 0.0:
        raise ValueError(
            "'reset_ground_state' needs at least one bucket with a positive probability. Received"
            f" face_down={face_down_prob}, face_up={face_up_prob}, sitting={sitting_prob},"
            f" standing={standing_prob}, crouch={crouch_prob}."
        )
    # A task that uses only some of the five buckets configures only their parameters: the ball-kick
    # task, for instance, is standing-only and has no seated keyframe to name. Leaving a *live*
    # bucket's parameters out is a configuration error rather than a default, so it is caught here
    # rather than sampled from a fallback band the task never chose.
    for probability, missing, names in (
        (face_down_prob + face_up_prob, prone_z_range is None, "prone_z_range"),
        (sitting_prob, sitting_z_range is None or sitting_joint_pos is None, "sitting_z_range/sitting_joint_pos"),
        (standing_prob, standing_z_range is None, "standing_z_range"),
        (crouch_prob, crouch_z_range is None or crouch_joint_pos is None, "crouch_z_range/crouch_joint_pos"),
    ):
        if probability > 0.0 and missing:
            raise ValueError(
                f"'reset_ground_state' samples a bucket with probability {probability} whose"
                f" '{names}' is not configured."
            )

    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    elif isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    num_resets = len(env_ids)
    if num_resets == 0:
        return

    # Bucket assignment from one uniform draw, over the normalized cumulative probabilities.
    # Face-down needs no mask of its own: it is the first bucket, so it is what the orientation and
    # the height fall back to when none of the other four masks select an environment.
    bucket = torch.rand(num_resets, device=env.device) * total
    is_face_up = (bucket >= face_down_prob) & (bucket < face_down_prob + face_up_prob)
    is_sitting = (bucket >= face_down_prob + face_up_prob) & (bucket < face_down_prob + face_up_prob + sitting_prob)
    is_standing = (bucket >= face_down_prob + face_up_prob + sitting_prob) & (
        bucket < face_down_prob + face_up_prob + sitting_prob + standing_prob
    )
    is_crouching = bucket >= face_down_prob + face_up_prob + sitting_prob + standing_prob

    # One depth draw per environment, shared by the crouching bucket's lean, height and leg fold, so
    # the three cannot disagree about how deep the crouch is. A caller whose crouch bucket is closed
    # -- including one whose curriculum has not opened it yet -- skips every crouch draw below, so it
    # neither pays for the work nor shifts the random stream the live buckets sample from. The zeros
    # keep the symbol defined for the guarded consumers rather than standing for a shallow crouch.
    if crouch_prob > 0.0:
        depth = torch.empty(num_resets, device=env.device).uniform_(*crouch_depth_range)
    else:
        depth = torch.zeros(num_resets, device=env.device)

    # orientation. The yaw is shared by all five buckets, so an episode's heading does not correlate
    # with the pose it starts from.
    yaw = (torch.rand(num_resets, device=env.device) * 2.0 - 1.0) * torch.pi
    zeros = torch.zeros_like(yaw)
    half_pi = torch.full_like(yaw, torch.pi / 2.0)
    face_down_quat = quat_from_euler_xyz(zeros, half_pi, yaw)
    face_up_quat = quat_from_euler_xyz(zeros, -half_pi, yaw)
    if face_up_roll_max > 0.0:
        roll_angle = (torch.rand(num_resets, device=env.device) * 2.0 - 1.0) * face_up_roll_max
        long_axis = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(num_resets, 3)
        # right-multiplied, so the roll is about the body's own long axis rather than the world's
        face_up_quat = quat_mul(face_up_quat, quat_from_angle_axis(roll_angle, long_axis))
    if sitting_tilt_max > 0.0:
        tilt = (torch.rand(num_resets, 2, device=env.device) * 2.0 - 1.0) * sitting_tilt_max
        upright_quat = quat_from_euler_xyz(tilt[:, 1], tilt[:, 0], yaw)
    else:
        upright_quat = quat_from_euler_xyz(zeros, zeros, yaw)
    quat = torch.where(is_face_up.unsqueeze(-1), face_up_quat, face_down_quat)
    quat = torch.where((is_sitting | is_standing).unsqueeze(-1), upright_quat, quat)
    if crouch_prob > 0.0:
        # The crouch leans forward in proportion to its depth. The floor keeps even the shallowest
        # draw leaning, because the basin this bucket seeds is a *forward* crouch whichever way the
        # fall came.
        crouch_pitch = depth * crouch_pitch_max
        crouch_pitch = crouch_pitch + (torch.rand(num_resets, device=env.device) * 2.0 - 1.0) * _CROUCH_PITCH_JITTER
        crouch_pitch = torch.clamp(crouch_pitch, min=_CROUCH_PITCH_MIN)
        crouch_roll = (torch.rand(num_resets, device=env.device) * 2.0 - 1.0) * _CROUCH_ROLL_MAX
        crouch_quat = quat_from_euler_xyz(crouch_roll, crouch_pitch, yaw)
        quat = torch.where(is_crouching.unsqueeze(-1), crouch_quat, quat)

    # Height, drawn per bucket. An unconfigured band belongs to a bucket with zero probability --
    # the validation above is what guarantees that -- so the branch it fills selects nothing.
    def _uniform(bounds: tuple[float, float] | None) -> torch.Tensor:
        if bounds is None:
            return torch.zeros(num_resets, device=env.device)
        return torch.empty(num_resets, device=env.device).uniform_(*bounds)

    height = _uniform(prone_z_range)
    height = torch.where(is_sitting, _uniform(sitting_z_range), height)
    height = torch.where(is_standing, _uniform(standing_z_range), height)
    if crouch_prob > 0.0:
        # the validation above is what makes the band safe to unpack under this guard
        deepest, standing = crouch_z_range
        crouch_height = standing + depth * (deepest - standing)
        crouch_height = crouch_height + torch.rand(num_resets, device=env.device) * _CROUCH_Z_MARGIN
        height = torch.where(is_crouching, crouch_height, height)

    # The horizontal position is left alone: it is what an earlier root reset spread out. ``cat``
    # already allocates, so the assignments below cannot reach the articulation's own buffers.
    pose = torch.cat((asset.data.root_link_pos_w.torch[env_ids], asset.data.root_link_quat_w.torch[env_ids]), dim=-1)
    pose[:, 2] = env.scene.env_origins[env_ids, 2] + height
    pose[:, 3:7] = quat
    asset.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    asset.write_root_com_velocity_to_sim_index(
        root_velocity=torch.zeros(num_resets, 6, device=env.device), env_ids=env_ids
    )

    sitting_env_ids = env_ids[is_sitting]
    if len(sitting_env_ids) > 0:
        joint_pos = asset.data.default_joint_pos.torch[sitting_env_ids].clone()
        override_ids = _keyframe_joint_ids(env, asset, tuple(sitting_joint_pos))
        angles = torch.tensor(list(sitting_joint_pos.values()), device=env.device)
        joint_pos[:, override_ids] = angles
        if sitting_joint_noise_std > 0.0:
            noise = torch.randn(len(sitting_env_ids), len(joint_pos[0, asset_cfg.joint_ids]), device=env.device)
            joint_pos[:, asset_cfg.joint_ids] += noise * sitting_joint_noise_std
        asset.write_joint_position_to_sim_index(position=joint_pos, env_ids=sitting_env_ids)
        asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=sitting_env_ids)

    crouching_env_ids = env_ids[is_crouching]
    if len(crouching_env_ids) > 0:
        # lerped from the stand pose rather than from the live one: the crouch is a fraction of the
        # way from standing to the anchor, and the joint reset has just written the stand pose anyway
        joint_pos = asset.data.default_joint_pos.torch[crouching_env_ids].clone()
        anchor_ids = _keyframe_joint_ids(env, asset, tuple(crouch_joint_pos))
        angles = torch.tensor(list(crouch_joint_pos.values()), device=env.device)
        blend = depth[is_crouching].unsqueeze(-1)
        joint_pos[:, anchor_ids] += blend * (angles - joint_pos[:, anchor_ids])
        if crouch_joint_noise > 0.0:
            noise = torch.rand(len(crouching_env_ids), len(joint_pos[0, asset_cfg.joint_ids]), device=env.device)
            joint_pos[:, asset_cfg.joint_ids] += (noise * 2.0 - 1.0) * crouch_joint_noise
        asset.write_joint_position_to_sim_index(position=joint_pos, env_ids=crouching_env_ids)
        asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=crouching_env_ids)


_BALL_KICK_DIRECTION_ATTR = "_microduck_ball_kick_direction"

"""Attribute the per-environment ball-kick direction is cached under on the environment."""


def ball_kick_direction(env: ManagerBasedEnv) -> torch.Tensor:
    """The world-frame direction "forward" means to the ball-kick rewards, allocated on first use.

    Args:
        env: The environment the direction is bookkept for.

    Returns:
        The shared per-environment unit direction in the horizontal plane. Shape is (num_envs, 2).
        The same tensor on every call for a given environment.
    """
    direction: torch.Tensor | None = getattr(env, _BALL_KICK_DIRECTION_ATTR, None)
    if direction is None:
        direction = torch.zeros(env.num_envs, 2, device=env.device)
        direction[:, 0] = 1.0
        setattr(env, _BALL_KICK_DIRECTION_ATTR, direction)
    return direction


def reset_ball_in_front_of_foot(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    offset: tuple[float, float],
    noise_xy: float = 0.0,
    ball_radius: float = 0.035,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Place the ball just in front of one foot, in the robot's own yaw frame, and freeze the kick
    direction for the episode.

    The ball is set down at rest, exactly touching the ground, with an identity orientation -- a
    sphere has no meaningful one, and the initial spin is what the kick has to create.

    This term reads the robot's root pose, so it must run **after** every reset event that writes it.
    Isaac Lab fires reset events in configuration declaration order.

    Args:
        env: The environment holding the two assets.
        env_ids: The environments to reset. Defaults to None, which resets all of them.
        offset: Ball centre offset ``(forward, left)`` [m] from the robot root, in the robot's yaw
            frame. Negative ``left`` places it in front of the right foot.
        noise_xy: Half-width [m] of the uniform noise added to both offset components. Defaults to
            0.0, which places the ball exactly at the offset.
        ball_radius: Radius [m] of the ball, which is how high its centre is set above the ground.
            Defaults to 0.035, the radius of :data:`~isaaclab_tasks.contrib.microduck.assets.MICRODUCK_BALL_CFG`.
        asset_cfg: The rigid object to place.
        robot_cfg: The articulation whose root pose the placement is measured from.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    elif isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    num_resets = len(env_ids)
    if num_resets == 0:
        return

    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[asset_cfg.name]

    # Isaac Lab's root writes update the articulation's buffers as they go, so the pose read here is the one the
    # preceding reset events wrote.
    root_pos = robot.data.root_link_pos_w.torch[env_ids]
    quat = robot.data.root_link_quat_w.torch[env_ids]

    qx, qy, qz, qw = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)

    planar_offset = torch.tensor(offset, device=env.device, dtype=root_pos.dtype).repeat(num_resets, 1)
    if noise_xy > 0.0:
        planar_offset += (torch.rand(num_resets, 2, device=env.device) * 2.0 - 1.0) * noise_xy

    pose = torch.zeros(num_resets, 7, device=env.device, dtype=root_pos.dtype)
    pose[:, 0] = root_pos[:, 0] + cos_yaw * planar_offset[:, 0] - sin_yaw * planar_offset[:, 1]
    pose[:, 1] = root_pos[:, 1] + sin_yaw * planar_offset[:, 0] + cos_yaw * planar_offset[:, 1]
    pose[:, 2] = env.scene.env_origins[env_ids, 2] + ball_radius
    pose[:, 6] = 1.0  # (x, y, z, w) identity
    ball.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    ball.write_root_com_velocity_to_sim_index(
        root_velocity=torch.zeros(num_resets, 6, device=env.device, dtype=root_pos.dtype), env_ids=env_ids
    )

    direction = ball_kick_direction(env)
    direction[env_ids, 0] = cos_yaw
    direction[env_ids, 1] = sin_yaw
