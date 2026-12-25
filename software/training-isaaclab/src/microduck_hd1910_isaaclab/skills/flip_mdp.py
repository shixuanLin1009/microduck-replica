"""Backflip and front flip. A moving plate stands in for the human hands that toss the robot.

Timeline of an episode: HOLD (stand on the still plate), LAUNCH (the plate accelerates up and
pitches), GONE (the plate is teleported away and the robot flies). Rotation counts only from the
launch on, and only while nothing touches the ground: with rotation counted during the hold,
training in mjlab learned to rock on the plate and never flipped.

Ported from pollen-robotics/microduck_rl, branch feat/backflip, by way of software/training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from isaaclab.managers import SceneEntityCfg

from .common_mdp import joint_offset, robot_data, smoothstep, tilt_gate, touches_ground, trunk_cos_tilt, trunk_height
from .pollen.mdp import ball_pos_in_base, ball_vel_in_base, body_ang_vel_at_height

HOLD, LAUNCH, GONE = 0, 1, 2
GONE_POS = (5.0, 5.0, 5.0)
"""Where the plate goes after the launch, relative to the environment origin [m].

With 2 m between environments this is inside another one, which is harmless: environments do not
collide with each other.
"""

LANDING_GATE = (math.radians(300.0), math.radians(345.0))
"""Rotation at which the landing starts to pay, and pays in full."""


@dataclass
class FlipState:
    hold_s: torch.Tensor
    launch_s: torch.Tensor
    vz: torch.Tensor
    w0: torch.Tensor
    turned: torch.Tensor
    """Rotation of the current flight in the wanted direction [rad]."""
    best_turned: torch.Tensor
    paid: torch.Tensor
    landed_step: torch.Tensor
    """Step of the first ground contact, -1 before it."""
    launch_quality: torch.Tensor
    """How well the robot stood when it was tossed, 0 to 1; -1 before the toss."""
    direction: float = 1.0
    """1 for a backflip, -1 for a front flip."""
    updated_step: int = -1


def flip_state(env) -> FlipState:
    if not hasattr(env, "_microduck_flip"):

        def full(v: float) -> torch.Tensor:
            return torch.full((env.num_envs,), v, device=env.device)

        env._microduck_flip = FlipState(
            full(1.0), full(0.24), full(2.4), full(5.5), full(0.0), full(0.0), full(0.0), full(-1.0), full(-1.0)
        )
    return env._microduck_flip


def plate_motion(t, hold_s, launch_s, z0: float, vz, w):
    """Prescribed plate motion at time ``t``: height, pitch, their rates, and the phase.

    Constant acceleration over ``launch_s``, reaching ``vz`` [m/s] and a pitch rate of ``-w`` [rad/s].
    """
    since = t - hold_s
    phase = torch.where(since < 0.0, HOLD, torch.where(since < launch_s + 1e-6, LAUNCH, GONE))
    tau = since.clamp(min=0.0).minimum(launch_s)
    here = (phase != GONE).float()
    z = here * (z0 + 0.5 * vz / launch_s * tau**2) + (1.0 - here) * GONE_POS[2]
    pitch = -here * 0.5 * w / launch_s * tau**2
    return z, pitch, here * vz * tau / launch_s, -here * w * tau / launch_s, phase


def _time(env) -> torch.Tensor:
    return env.episode_length_buf.float() * env.step_dt


def phase(env) -> torch.Tensor:
    s = flip_state(env)
    since = _time(env) - s.hold_s
    return torch.where(since < 0.0, HOLD, torch.where(since < s.launch_s + 1e-6, LAUNCH, GONE))


##
# Events
##


def reset_flip(env, env_ids, hold_range, launch_range, vz_range, w0_range, direction: float) -> None:
    """Draw the toss of the next episode and clear the records of the last one."""
    s = flip_state(env)
    for buf, (lo, hi) in (
        (s.hold_s, hold_range),
        (s.launch_s, launch_range),
        (s.vz, vz_range),
        (s.w0, w0_range),
    ):
        buf[env_ids] = lo + (hi - lo) * torch.rand_like(buf[env_ids])
    s.direction = direction
    for buf in (s.turned, s.best_turned, s.paid):
        buf[env_ids] = 0.0
    for buf in (s.landed_step, s.launch_quality):
        buf[env_ids] = -1.0


def reset_robot_on_plate(env, env_ids, height: float) -> None:
    """Lift the robot, already posed by the earlier reset events, onto the plate and stop it."""
    robot = env.scene["robot"]
    pose = torch.cat((robot.data.root_link_pos_w.torch, robot.data.root_link_quat_w.torch), dim=-1)[env_ids].clone()
    pose[:, 2] = env.scene.env_origins[env_ids, 2] + height
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    robot.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros_like(pose[:, :6]), env_ids=env_ids)


def move_plate(env, env_ids, z0: float, at_start: bool = False) -> None:
    """Write the plate's prescribed pose and velocity. Runs at reset and then every control step."""
    s = flip_state(env)
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    t = torch.zeros_like(s.hold_s) if at_start else _time(env)
    z, pitch, vz, w, ph = (x[ids] for x in plate_motion(t, s.hold_s, s.launch_s, z0, s.vz, s.w0 * s.direction))
    gone = (ph == GONE).float()
    pose = torch.zeros(len(z), 7, device=env.device)
    pose[:, :3] = env.scene.env_origins[ids]
    pose[:, 0] += gone * GONE_POS[0]
    pose[:, 1] += gone * GONE_POS[1]
    pose[:, 2] += z
    pose[:, 4] = torch.sin(0.5 * pitch)
    pose[:, 6] = torch.cos(0.5 * pitch)
    vel = torch.zeros(len(z), 6, device=env.device)
    vel[:, 2] = vz
    vel[:, 4] = w
    plate = env.scene["plate"]
    plate.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    plate.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=ids)


##
# Rewards
##


def _update(env, stand_on_plate_z: float) -> FlipState:
    """Integrate the rotation and latch the launch quality and the landing, once per step."""
    s = flip_state(env)
    step = int(env.common_step_counter)
    if step == s.updated_step:
        return s
    s.updated_step = step
    data = robot_data(env)
    tossed = phase(env) != HOLD
    grounded = touches_ground(env, "robot_ground_contact")

    rate = -s.direction * torch.nan_to_num(data.root_link_ang_vel_b.torch[:, 1], nan=0.0)
    # A sideways tumble does not count: the body's lateral axis has to stay level.
    x, y, z, w = torch.nan_to_num(data.root_link_quat_w.torch, nan=0.0).unbind(-1)
    level = smoothstep((0.866 - (2.0 * (y * z + w * x)).abs()) / (0.866 - 0.5))
    flying = (tossed & ~grounded).float()
    s.turned = (s.turned + rate * level * env.step_dt).clamp(min=0.0) * flying
    s.best_turned = torch.maximum(s.best_turned, s.turned)

    quality = torch.exp(-(((trunk_height(env) - stand_on_plate_z) / 0.04) ** 2)) * tilt_gate(env, 10.0, 45.0)
    s.launch_quality = torch.where((s.launch_quality < 0.0) & tossed, quality, s.launch_quality)
    s.landed_step = torch.where(
        (s.landed_step < 0.0) & grounded, torch.full_like(s.landed_step, float(step)), s.landed_step
    )
    return s


def _launch_factor(s: FlipState, floor: float) -> torch.Tensor:
    """Scales the flip's pay by how the robot stood at the toss, so that collapsing first does not pay."""
    quality = torch.where(s.launch_quality < 0.0, torch.ones_like(s.launch_quality), s.launch_quality)
    return floor + (1.0 - floor) * quality


def flip_progress(env, stand_on_plate_z: float, launch_floor: float, max_rate: float = 25.0) -> torch.Tensor:
    """New rotation beyond the best so far, up to one full turn. Sums to 1 per flip."""
    s = _update(env, stand_on_plate_z)
    turn = 2.0 * math.pi
    reached = s.best_turned.clamp(max=turn)
    gain = (reached - s.paid).clamp(0.0, max_rate * env.step_dt)
    s.paid = torch.maximum(s.paid, reached)
    return gain / (turn * env.step_dt) * _launch_factor(s, launch_floor)


def _on_feet(env) -> torch.Tensor:
    """Feet on the ground and nothing else: the first front flip rested on its feet and its head."""
    return touches_ground(env, "feet_ground_contact") & ~touches_ground(env, "nonfoot_ground_contact")


def _turn_done(s: FlipState) -> torch.Tensor:
    return smoothstep((s.best_turned - LANDING_GATE[0]) / (LANDING_GATE[1] - LANDING_GATE[0]))


def flip_touchdown(env, stand_on_plate_z: float, launch_floor: float) -> torch.Tensor:
    """Paid once, at the first contact after a turn: feet first, upright, and with little spin left.

    It tells the robot to stop turning in time. The landing term alone hardly does: a robot that
    arrives 45 degrees too far falls, however it moves afterwards.
    """
    s = _update(env, stand_on_plate_z)
    now = (s.landed_step == float(env.common_step_counter)) & touches_ground(env, "feet_ground_contact")
    tilt = torch.acos(trunk_cos_tilt(env).clamp(-1.0, 1.0))
    spin = torch.nan_to_num(robot_data(env).root_link_ang_vel_b.torch, nan=0.0).norm(dim=-1)
    quality = torch.exp(-((tilt / 0.5) ** 2) - (spin / 8.0) ** 2)
    return now.float() * _turn_done(s) * quality * _launch_factor(s, launch_floor) / env.step_dt


def flip_landing(
    env, stand_z: float, stand_on_plate_z: float, launch_floor: float, window_s: float = 1.4
) -> torch.Tensor:
    """Standing still on the feet during the window after touchdown, once the turn is nearly complete."""
    s = _update(env, stand_on_plate_z)
    data = robot_data(env)
    spin = torch.nan_to_num(data.root_link_ang_vel_b.torch, nan=0.0).norm(dim=-1)
    speed = torch.nan_to_num(data.root_link_lin_vel_w.torch, nan=0.0).norm(dim=-1)
    # The wide half already pays a robot that is still catching itself.
    still = 0.5 * torch.exp(-((spin / 3.0) ** 2) - (speed / 0.5) ** 2)
    still += 0.5 * torch.exp(-((spin / 8.0) ** 2) - (speed / 1.5) ** 2)
    height = torch.exp(-(((trunk_height(env) - stand_z) / 0.04) ** 2))
    since = (env.common_step_counter - s.landed_step) * env.step_dt
    in_window = (s.landed_step >= 0.0) & (since < window_s) & _on_feet(env)
    stance = trunk_cos_tilt(env).clamp(min=0.0) * height * still
    return _turn_done(s) * stance * in_window.float() * _launch_factor(s, launch_floor)


def flip_recovery(
    env,
    asset_cfg: SceneEntityCfg,
    stand_z: float,
    stand_on_plate_z: float,
    launch_floor: float,
    height_std: float = 0.02,
    pose_std: float = 0.25,
) -> torch.Tensor:
    """Stand straight in the default pose after a landed flip, until the episode ends.

    Without it the backflip stayed on its feet but froze where it had caught itself, leaning 28 degrees.
    """
    s = _update(env, stand_on_plate_z)
    tilt = torch.acos(trunk_cos_tilt(env).clamp(-1.0, 1.0))
    straight = 0.5 * torch.exp(-((tilt / 0.5) ** 2)) + 0.5 * torch.exp(-((tilt / 0.15) ** 2))
    height = torch.exp(-(((trunk_height(env) - stand_z) / height_std) ** 2))
    err = torch.nan_to_num(joint_offset(env, asset_cfg), nan=1.0)
    pose = torch.exp(-err.square().mean(dim=1) / pose_std**2)
    # The mean, not the product: each part pays on the way back up.
    stance = straight * (1.0 + height + pose) / 3.0
    landed = (s.landed_step >= 0.0) & _on_feet(env)
    return landed.float() * _turn_done(s) * stance * _launch_factor(s, launch_floor)


def ready_stance(
    env, asset_cfg: SceneEntityCfg, stand_on_plate_z: float, height_std: float = 0.03, pose_std: float = 0.2
) -> torch.Tensor:
    """Stand straight on the still plate and wait."""
    height = torch.exp(-(((trunk_height(env) - stand_on_plate_z) / height_std) ** 2))
    err = torch.nan_to_num(joint_offset(env, asset_cfg), nan=1.0)
    pose = torch.exp(-err.square().mean(dim=1) / pose_std**2)
    return (phase(env) == HOLD).float() * height * pose * tilt_gate(env, 10.0, 45.0)


def arrival_damping(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Trunk wobble after landing. The ceiling at standing height keeps the flight itself free."""
    cost = body_ang_vel_at_height(env, 0.09, 0.11, 20.0, 45.0, asset_cfg)
    return cost * (1.0 - smoothstep((trunk_height(env) - 0.121) / (0.132 - 0.121)))


##
# Termination and critic observations
##


def hold_lost(env, max_tilt_deg: float = 50.0) -> torch.Tensor:
    """The robot fell over or off the plate before the toss."""
    lost = trunk_cos_tilt(env) < math.cos(math.radians(max_tilt_deg))
    lost |= touches_ground(env, "robot_ground_contact")
    return lost & (phase(env) == HOLD)


def plate_here(env) -> torch.Tensor:
    return (phase(env) != GONE).float().unsqueeze(-1)


def phase_obs(env) -> torch.Tensor:
    return phase(env).float().unsqueeze(-1)


def hold_remaining(env) -> torch.Tensor:
    return (flip_state(env).hold_s - _time(env)).clamp(min=0.0).unsqueeze(-1)


def plate_pos(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return ball_pos_in_base(env, asset_cfg=asset_cfg) * plate_here(env)


def plate_vel(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return ball_vel_in_base(env, asset_cfg=asset_cfg) * plate_here(env)
