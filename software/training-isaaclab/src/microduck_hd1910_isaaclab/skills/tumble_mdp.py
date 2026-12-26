"""Back and front tumble: a full turn from standing with the robot's own motors and nothing else.

The HD-1910 cannot keep the robot in the air long enough for a whole somersault (see the README),
so here the turn may use the ground: the robot throws itself over, pushes off with head or back,
and stands up again. Turning counts with or without ground contact, and turning in the air pays extra.

The idea is Pollen Robotics' roulade (microduck_rl): pay only new rotation, open the standing
rewards by the rotation reached, and start half of the episodes in the middle of the turn.

The first version had no command and turned again and again, over the shoulder: the policy cannot
tell "not turned yet" from "turned and standing". Now a short command pulse, as for the hop, starts
one turn; without it the robot stands. The turn has to stay in its plane.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

from .common_mdp import joint_offset, robot_data, smoothstep, touches_ground, trunk_cos_tilt, trunk_height
from .hop_mdp import HopCommand, HopCommandCfg

TURN = 2.0 * math.pi
STAND_GATE = (math.radians(260.0), math.radians(330.0))
"""Rotation at which standing starts to pay, and pays in full."""
RISE_GATE = (math.radians(180.0), math.radians(260.0))


@dataclass
class TumbleState:
    turned: torch.Tensor
    """Rotation in the wanted direction since the start of the episode [rad]."""
    best: torch.Tensor
    paid: torch.Tensor
    air: torch.Tensor
    """Part of ``best`` that was turned with nothing on the ground [rad]."""
    air_gain: torch.Tensor
    """The same for the current step only."""
    started_at: torch.Tensor
    """Rotation the episode started with: 0 from standing, more in the middle of a turn."""
    lean: torch.Tensor
    """Largest sideways tilt during the turn, as the sine of the angle."""
    direction: float = 1.0
    """1 backwards, -1 forwards."""
    updated_step: int = -1


def tumble_state(env) -> TumbleState:
    if not hasattr(env, "_microduck_tumble"):
        env._microduck_tumble = TumbleState(*(torch.zeros(env.num_envs, device=env.device) for _ in range(7)))
    return env._microduck_tumble


##
# Command and event
##


class TumbleCommand(HopCommand):
    """One pulse per episode. Robots that start in the middle of a turn get none: theirs is over."""

    def _start_cycle(self, env_ids) -> None:
        super()._start_cycle(env_ids)
        midway = tumble_state(self._env).started_at[env_ids] > 0.0
        self.delay[env_ids] = torch.where(midway, 1.0e6, self.delay[env_ids])


@configclass
class TumbleCommandCfg(HopCommandCfg):
    class_type: type[TumbleCommand] = TumbleCommand
    delay_range_s: tuple[float, float] = (0.3, 1.5)
    hop_s: float = 0.5
    recover_s: float = 1.0e6


def _triggered(env) -> torch.Tensor:
    """Whether this episode's turn has been asked for."""
    command = env.command_manager.get_term("base_velocity")
    return (command.time >= command.delay) | (tumble_state(env).started_at > 0.0)


def reset_tumble(
    env,
    env_ids,
    direction: float,
    midway_prob: float,
    angle_range: tuple[float, float],
    height_range: tuple[float, float],
    spin_range: tuple[float, float],
    tuck: dict[str, float],
    joint_noise: float,
) -> None:
    """Clear the records, and put a share of the robots into the middle of the turn, tucked and turning.

    Runs after the events that put the robot into its standing pose.
    """
    s = tumble_state(env)
    s.direction = direction
    ids = torch.arange(env.num_envs, device=env.device)
    if env_ids is not None:
        ids = ids[env_ids]
    for buf in (s.turned, s.best, s.paid, s.air, s.air_gain, s.started_at, s.lean):
        buf[ids] = 0.0
    ids = ids[torch.rand(len(ids), device=env.device) < midway_prob]
    if len(ids) == 0:
        return

    def draw(low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(len(ids), device=env.device)

    angle = draw(*angle_range)
    for buf in (s.turned, s.best, s.paid, s.started_at):
        buf[ids] = angle

    robot, data = env.scene["robot"], robot_data(env)
    pose = torch.zeros(len(ids), 7, device=env.device)
    pose[:, :3] = data.root_link_pos_w.torch[ids]
    pose[:, 2] = env.scene.env_origins[ids, 2] + draw(*height_range)
    # Forwards is a positive pitch.
    pose[:, 3:] = quat_from_euler_xyz(draw(-0.09, 0.09), -direction * angle, draw(-math.pi, math.pi))
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    spin = torch.zeros(len(ids), 3, device=env.device)
    spin[:, 1] = -direction * draw(*spin_range)
    velocity = torch.zeros(len(ids), 6, device=env.device)
    velocity[:, 3:] = quat_apply(pose[:, 3:], spin)
    robot.write_root_link_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)

    joints = data.default_joint_pos.torch[ids].clone()
    share = draw(0.3, 1.0)
    for name, target in tuck.items():
        (column,), _ = robot.find_joints(name)
        joints[:, column] += share * (target - joints[:, column])
    joints += joint_noise * torch.randn_like(joints)
    limits = data.soft_joint_pos_limits.torch[ids]
    joints = joints.clamp(limits[..., 0], limits[..., 1])
    robot.write_joint_position_to_sim_index(position=joints, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joints), env_ids=ids)


##
# Rewards
##


def _lateral_axis_z(env) -> torch.Tensor:
    """Height component of the body's lateral axis: 0 while the turn stays in its plane."""
    x, y, z, w = torch.nan_to_num(robot_data(env).root_link_quat_w.torch, nan=0.0).unbind(-1)
    return 2.0 * (y * z + w * x)


def _update(env) -> TumbleState:
    """Integrate the rotation once per step. Rolling over the shoulder does not count."""
    s = tumble_state(env)
    step = int(env.common_step_counter)
    if step == s.updated_step:
        return s
    s.updated_step = step
    rate = -s.direction * torch.nan_to_num(robot_data(env).root_link_ang_vel_b.torch[:, 1], nan=0.0)
    lean, triggered = _lateral_axis_z(env).abs(), _triggered(env)
    turning = triggered & (s.best < STAND_GATE[1])
    s.lean = torch.where(turning, torch.maximum(s.lean, lean), s.lean)
    # Full credit below 20 degrees of sideways tilt, none from 45 degrees on.
    in_plane = smoothstep((0.707 - lean) / (0.707 - 0.342))
    s.turned = s.turned + rate * in_plane * triggered.float() * env.step_dt
    best = torch.maximum(s.best, s.turned)
    flying = ~touches_ground(env, "robot_ground_contact")
    s.air_gain = (best.clamp(max=TURN) - s.best.clamp(max=TURN)) * flying.float()
    s.air = s.air + s.air_gain
    s.best = best
    return s


def _gate(s: TumbleState, gate: tuple[float, float]) -> torch.Tensor:
    return smoothstep((s.best - gate[0]) / (gate[1] - gate[0]))


def _stand_gate(env) -> torch.Tensor:
    """When to stand: before the command, and after the turn. A turn over the shoulder opens it by 40 %."""
    s = _update(env)
    straight = 0.4 + 0.6 * torch.exp(-((s.lean / 0.5) ** 2))
    return torch.where(_triggered(env), _gate(s, STAND_GATE) * straight, torch.ones_like(s.lean))


def tumble_progress(env, max_rate: float = 25.0) -> torch.Tensor:
    """New rotation beyond the best so far, up to one full turn. Sums to 1 per turn."""
    s = _update(env)
    reached = s.best.clamp(max=TURN)
    gain = (reached - s.paid).clamp(0.0, max_rate * env.step_dt)
    s.paid = torch.maximum(s.paid, reached)
    return gain / (TURN * env.step_dt)


def tumble_air_progress(env) -> torch.Tensor:
    """The same, for the part turned with nothing on the ground: prefers a leap to a roll."""
    return _update(env).air_gain / (TURN * env.step_dt)


def tumble_upright(env) -> torch.Tensor:
    """Before and after the turn, the trunk's uprightness. It has a slope from every orientation."""
    return _stand_gate(env) * trunk_cos_tilt(env).clamp(min=0.0)


def tumble_height(env, stand_z: float, std: float = 0.04) -> torch.Tensor:
    return _stand_gate(env) * torch.exp(-(((trunk_height(env) - stand_z) / std) ** 2))


def tumble_stand(
    env, asset_cfg: SceneEntityCfg, stand_z: float, off_feet_share: float = 0.2, height_std: float = 0.02,
    pose_std: float = 0.25,
) -> torch.Tensor:
    """Before and after the turn, stand straight in the default pose with only the feet on the ground, to the end."""
    tilt = torch.acos(trunk_cos_tilt(env).clamp(-1.0, 1.0))
    straight = 0.5 * torch.exp(-((tilt / 0.5) ** 2)) + 0.5 * torch.exp(-((tilt / 0.15) ** 2))
    height = torch.exp(-(((trunk_height(env) - stand_z) / height_std) ** 2))
    err = torch.nan_to_num(joint_offset(env, asset_cfg), nan=1.0)
    pose = torch.exp(-err.square().mean(dim=1) / pose_std**2)
    on_feet = touches_ground(env, "feet_ground_contact") & ~touches_ground(env, "nonfoot_ground_contact")
    share = off_feet_share + (1.0 - off_feet_share) * on_feet.float()
    return _stand_gate(env) * share * straight * (1.0 + height + pose) / 3.0


def tumble_shortfall(env, stand_z: float) -> torch.Tensor:
    """After the turn, the missing trunk height as a share of standing: lying in a heap must cost."""
    return _stand_gate(env) * ((stand_z - trunk_height(env)) / stand_z).clamp(0.0, 1.0)


def tumble_rise(env, stand_z: float) -> torch.Tensor:
    """Upward trunk speed late in the turn [m/s], until standing height."""
    up = torch.nan_to_num(robot_data(env).root_link_lin_vel_w.torch[:, 2], nan=0.0).clamp(0.0, 1.0)
    return _gate(_update(env), RISE_GATE) * up * (trunk_height(env) < stand_z + 0.01).float()


def out_of_plane(env) -> torch.Tensor:
    """Squared tilt of the lateral axis: turning over the shoulder instead of straight."""
    return _lateral_axis_z(env).square()


def over_the_shoulder(env, max_tilt_deg: float) -> torch.Tensor:
    """End the episode when the turn leaves its plane. Lost pay alone still left 76 degrees of tilt."""
    return _update(env).lean > math.sin(math.radians(max_tilt_deg))


def turned_obs(env) -> torch.Tensor:
    s = tumble_state(env)
    return torch.stack((s.turned, s.best), dim=-1) / TURN
