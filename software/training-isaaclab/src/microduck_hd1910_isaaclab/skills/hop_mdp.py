"""One small jump in place on command, then stand.

The command is ``[1, 0, 0]`` while the jump is requested and zero otherwise. Leaving the ground
pays little; the main reward comes once, after the robot has stood on both feet again. With the
pay at takeoff, 5000 iterations in mjlab learned to dive forward and fall.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.managers import CommandTerm, SceneEntityCfg
from isaaclab.utils.configclass import configclass

from .common_mdp import joint_offset, robot_data, touches_ground, trunk_cos_tilt, trunk_height


class HopCommand(UniformVelocityCommand):
    """Runs wait -> trigger -> recover on its own clock and holds the per-jump records."""

    cfg: HopCommandCfg

    def __init__(self, cfg: HopCommandCfg, env):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.time = torch.zeros(n, device=dev)
        self.delay = torch.zeros(n, device=dev)
        self.best_speed = torch.zeros(n, device=dev)
        self.best_flight = torch.zeros(n, device=dev)
        self.settled = torch.zeros(n, device=dev)
        self.landing_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.metrics.clear()

    @property
    def active(self) -> torch.Tensor:
        return self.vel_command_b[:, 0] > 0.5

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> dict[str, float]:
        # Not UniformVelocityCommand.reset: that one reports the tracking metrics cleared above.
        extras = CommandTerm.reset(self, env_ids)
        self._start_cycle(slice(None) if env_ids is None else env_ids)
        return extras

    def _start_cycle(self, env_ids) -> None:
        lo, hi = self.cfg.delay_range_s
        self.time[env_ids] = 0.0
        self.delay[env_ids] = lo + (hi - lo) * torch.rand_like(self.delay[env_ids])
        self.best_speed[env_ids] = 0.0
        self.best_flight[env_ids] = 0.0
        self.settled[env_ids] = 0.0
        self.landing_paid[env_ids] = False
        self.vel_command_b[env_ids] = 0.0

    def compute(self, dt: float) -> None:
        self.time += dt
        done = (self.time >= self.delay + self.cfg.hop_s + self.cfg.recover_s).nonzero().flatten()
        if len(done) > 0:
            self._start_cycle(done)
        on = (self.time >= self.delay) & (self.time < self.delay + self.cfg.hop_s)
        self.vel_command_b[:, 0] = on.float()

    def _resample_command(self, env_ids) -> None:
        pass

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        pass


@configclass
class HopCommandCfg(UniformVelocityCommandCfg):
    class_type: type[HopCommand] = HopCommand
    delay_range_s: tuple[float, float] = (0.4, 1.2)
    hop_s: float = 0.8
    recover_s: float = 1.5


def _command(env, command_name: str) -> HopCommand:
    return env.command_manager.get_term(command_name)


def _air_time(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Time since each foot last touched anything [s], 0 while touching. Shape is (num_envs, 2)."""
    return env.scene.sensors[sensor_cfg.name].data.current_air_time.torch[:, sensor_cfg.body_ids]


def hop_takeoff_speed_gain(env, command_name: str, max_speed: float = 1.0, min_cos: float = 0.87) -> torch.Tensor:
    """Improvement of the best upward speed of this jump. Sums to 1 per jump."""
    cmd = _command(env, command_name)
    vz = torch.nan_to_num(robot_data(env).root_link_lin_vel_w.torch[:, 2], nan=0.0)
    ok = cmd.active & (trunk_cos_tilt(env) > min_cos)
    speed = torch.where(ok, vz.clamp(0.0, max_speed), torch.zeros_like(vz))
    gain = (speed - cmd.best_speed).clamp(min=0.0)
    cmd.best_speed = torch.maximum(cmd.best_speed, speed)
    return gain / max_speed / env.step_dt


def hop_flight_time_gain(
    env, command_name: str, sensor_cfg: SceneEntityCfg, max_flight_s: float = 0.2, min_cos: float = 0.87
) -> torch.Tensor:
    """Improvement of the longest time with both feet in the air. Sums to 1 per jump."""
    cmd = _command(env, command_name)
    flight = torch.nan_to_num(_air_time(env, sensor_cfg), nan=0.0).amin(dim=1).clamp(max=max_flight_s)
    ok = cmd.active & (trunk_cos_tilt(env) > min_cos)
    flight = torch.where(ok, flight, torch.zeros_like(flight))
    gain = (flight - cmd.best_flight).clamp(min=0.0)
    cmd.best_flight = torch.maximum(cmd.best_flight, flight)
    return gain / max_flight_s / env.step_dt


def hop_landing(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    max_flight_s: float = 0.2,
    min_flight_s: float = 0.04,
    settle_s: float = 0.3,
    min_cos: float = 0.94,
    min_height: float = 0.1,
) -> torch.Tensor:
    """Paid once per jump, after ``settle_s`` of standing on both feet, in proportion to the flight."""
    cmd = _command(env, command_name)
    planted = (torch.nan_to_num(_air_time(env, sensor_cfg), nan=1.0) <= 0.0).all(dim=1)
    planted &= (trunk_cos_tilt(env) > min_cos) & (trunk_height(env) > min_height)
    cmd.settled = torch.where(planted, cmd.settled + env.step_dt, torch.zeros_like(cmd.settled))
    due = (cmd.best_flight >= min_flight_s) & (cmd.settled >= settle_s) & ~cmd.landing_paid
    cmd.landing_paid |= due
    return due.float() * cmd.best_flight.clamp(max=max_flight_s) / max_flight_s / env.step_dt


def hop_idle_stance(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_z: float = 0.115,
    height_std: float = 0.02,
    pose_std: float = 0.2,
) -> torch.Tensor:
    """Stand tall in the default pose while no jump is requested."""
    height = torch.exp(-(((trunk_height(env) - stand_z) / height_std) ** 2))
    err = torch.nan_to_num(joint_offset(env, asset_cfg), nan=1.0)
    pose = torch.exp(-err.square().mean(dim=1) / pose_std**2)
    return (~_command(env, command_name).active).float() * height * pose


def hop_idle_airborne(env, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Fraction of feet in the air while no jump is requested."""
    air = torch.nan_to_num(_air_time(env, sensor_cfg), nan=0.0) > 0.0
    return (~_command(env, command_name).active).float() * air.float().mean(dim=1)


def horizontal_speed_l2(env) -> torch.Tensor:
    v = torch.nan_to_num(robot_data(env).root_link_lin_vel_w.torch[:, :2], nan=0.0)
    return v.square().sum(dim=1).clamp(max=10.0)


def hop_progress(env, command_name: str) -> torch.Tensor:
    """The command's clock and records, for the critic. Shape is (num_envs, 5)."""
    cmd = _command(env, command_name)
    return torch.stack(
        [
            cmd.time - cmd.delay,
            cmd.best_speed,
            cmd.best_flight * 5.0,
            cmd.settled.clamp(max=1.0),
            cmd.landing_paid.float(),
        ],
        dim=1,
    )


def ground_contact(env, sensor_name: str) -> torch.Tensor:
    """Termination: a shape of the sensor touches the ground."""
    return touches_ground(env, sensor_name)
