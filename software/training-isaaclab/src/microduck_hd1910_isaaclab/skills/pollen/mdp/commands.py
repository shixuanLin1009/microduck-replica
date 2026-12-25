# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity, pose, posture and phase commands for MicroDuck."""

from __future__ import annotations

from collections.abc import Sequence
import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils.configclass import configclass
import math

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ZeroablePoseDeltaCommand(CommandTerm):
    """Generic N-dimensional uniform pose-delta command.

    Each dimension is drawn independently and uniformly from its own range and then held until the
    next resample. The width of the command is the length of :attr:`ZeroablePoseDeltaCommandCfg.ranges`,
    so one term serves both MicroDuck pose commands:

    The ranges are read on every resample rather than cached, so a curriculum can widen them by
    reassigning :attr:`ZeroablePoseDeltaCommandCfg.ranges` on the live term configuration. Widening
    only: the command width is fixed at construction, and a resample asserts that the replacement
    tuple still has one range per dimension.
    """

    cfg: ZeroablePoseDeltaCommandCfg
    """Configuration for the command term."""

    def __init__(self, cfg: ZeroablePoseDeltaCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        super().__init__(cfg, env)

        self.dim = len(cfg.ranges)
        """Number of commanded dimensions."""

        self._command = torch.zeros(self.num_envs, self.dim, device=self.device)

    def __str__(self) -> str:
        msg = "UniformPoseDeltaCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The commanded pose delta. Shape is (num_envs, dim)."""
        return self._command

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        pass

    def _update_command(self):
        pass

    def _resample_command(self, env_ids: Sequence[int] | slice):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        num_envs = len(env_ids)
        if num_envs == 0:
            return
        # a curriculum that shortened the tuple would silently leave the dropped dimensions holding
        # their last sampled value rather than fail
        assert len(self.cfg.ranges) == self.dim, (
            f"Command width is fixed at {self.dim} dimensions but the configuration now lists"
            f" {len(self.cfg.ranges)} ranges."
        )
        r = torch.empty(num_envs, device=self.device)
        for dim, (low, high) in enumerate(self.cfg.ranges):
            self._command[env_ids, dim] = r.uniform_(low, high)
        if self.cfg.zero_command_prob > 0.0:
            zeroed = torch.as_tensor(env_ids, device=self.device)[
                torch.rand(num_envs, device=self.device) < self.cfg.zero_command_prob
            ]
            self._command[zeroed] = 0.0


@configclass
class ZeroablePoseDeltaCommandCfg(CommandTermCfg):
    """Configuration for the N-dimensional uniform pose-delta command term.

    Please refer to the :class:`ZeroablePoseDeltaCommand` class for more details.
    """

    class_type: type[ZeroablePoseDeltaCommand] = ZeroablePoseDeltaCommand

    ranges: tuple[tuple[float, float], ...] = ()
    """Per-dimension ``(low, high)`` sampling range. Its length sets the command width.

    Left as a plain tuple rather than a structured range class because a curriculum reassigns it
    wholesale as the training progresses.
    """

    zero_command_prob: float = 0.0
    """Probability that a resample yields the exact all-zero command. Defaults to 0.0.

    Independent uniform sampling of several dimensions essentially never produces the all-zero
    command, so without this bucket the deployment idle case -- "hold the nominal pose, no request"
    -- is absent from training and the policy only holds still when it is asked to.
    """


class ForwardMaskVelocityCommand(UniformVelocityCommand):
    """Velocity command with MicroDuck's forward-only and turn-in-place buckets.

    On top of the stock uniform sampling and the standing bucket, a resample assigns two further
    buckets:

    Both fractions and :attr:`~UniformVelocityCommandCfg.rel_standing_envs` are read on every
    resample, so a curriculum can ramp them on the live term configuration.
    """

    cfg: ForwardMaskVelocityCommandCfg
    """Configuration for the command term."""

    def __init__(self, cfg: ForwardMaskVelocityCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        super().__init__(cfg, env)

        self.is_forward_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """Whether each environment is currently in the forward-only bucket."""

    def __str__(self) -> str:
        msg = super().__str__().replace("UniformVelocityCommand:", "MicroDuckVelocityCommand:", 1)
        msg += f"\n\tForward-only probability: {self.cfg.rel_forward_envs}"
        msg += f"\n\tTurn-in-place probability: {self.cfg.rel_turn_in_place_envs}"
        return msg

    """
    Implementation specific functions.
    """

    def _resample_command(self, env_ids: Sequence[int] | slice):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        # the bucket masks index into ``env_ids``, which the command manager may hand over as a
        # plain sequence
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        super()._resample_command(env_ids)

        r = torch.empty(len(env_ids), device=self.device)
        self.is_forward_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_forward_envs
        forward_ids = env_ids[self.is_forward_env[env_ids]]
        if len(forward_ids) > 0:
            self.vel_command_b[forward_ids, 0] = self.vel_command_b[forward_ids, 0].abs().clamp(min=0.3)
            self.vel_command_b[forward_ids, 1] = 0.0
            self.vel_command_b[forward_ids, 2] = 0.0

        if self.cfg.rel_turn_in_place_envs <= 0.0:
            return
        turn_ids = env_ids[r.uniform_(0.0, 1.0) < self.cfg.rel_turn_in_place_envs]
        if len(turn_ids) == 0:
            return
        self.vel_command_b[turn_ids, :2] = 0.0
        low, high = self.cfg.ranges.ang_vel_z
        max_rate = max(abs(low), abs(high))
        turn_r = torch.empty(len(turn_ids), device=self.device)
        sign = torch.where(turn_r.uniform_(0.0, 1.0) < 0.5, -1.0, 1.0)
        magnitude = turn_r.uniform_(0.4 * max_rate, max_rate)
        self.vel_command_b[turn_ids, 2] = sign * magnitude
        # these environments must actually turn, so un-mark them as standing -- otherwise
        # ``_update_command`` would zero the command they were just given
        self.is_standing_env[turn_ids] = False


@configclass
class ForwardMaskVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for the MicroDuck velocity command term.

    Please refer to the :class:`ForwardMaskVelocityCommand` class for more details.
    """

    class_type: type[ForwardMaskVelocityCommand] = ForwardMaskVelocityCommand

    rel_forward_envs: float = 0.0
    """Probability that an environment is commanded to walk straight forward. Defaults to 0.0.

    Such an environment gets ``vx = |vx|.clamp(min=0.3)`` [m/s] and zero sway and yaw rate.
    """

    rel_turn_in_place_envs: float = 0.0
    """Probability that an environment is commanded to turn on the spot. Defaults to 0.0.

    Such an environment gets a zero linear command and a yaw rate of ``±U(0.4 * max, max)``
    [rad/s], where ``max`` is the larger magnitude of :attr:`Ranges.ang_vel_z`.
    """


class GroundPickPhaseCommand(UniformVelocityCommand):
    """Open-loop cycle clock riding in the twist slot: ``[cos(2*pi*phi), sin(2*pi*phi), 0]``.

    The clock is **open loop**. It advances by ``dt / period`` every control step and neither the
    robot's state nor the resampling timer can move it, so a policy trained here follows a schedule
    rather than a goal; on the robot the runtime plays the same clock from a button press.

    The starting phase is drawn uniformly at every reset by default
    (:attr:`GroundPickPhaseCommandCfg.randomize_phase`), which decorrelates the environments. With it
    off, every episode starts standing at phase 0, which is what a task whose deployed cycle begins
    on a button press wants instead.
    """

    cfg: GroundPickPhaseCommandCfg
    """Configuration for the command term."""

    def __init__(self, cfg: GroundPickPhaseCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        super().__init__(cfg, env)

        self._phase = torch.zeros(self.num_envs, device=self.device)

        self.metrics.clear()
        self._write_command()

    def __str__(self) -> str:
        msg = super().__str__().replace("UniformVelocityCommand:", "GroundPickPhaseCommand:", 1)
        msg += f"\n\tCycle period: {self.cfg.period} s"
        msg += f"\n\tRandomized start phase: {self.cfg.randomize_phase}"
        return msg

    """
    Properties
    """

    @property
    def phase(self) -> torch.Tensor:
        """Position in the cycle, in ``[0, 1)``. Shape is (num_envs,)."""
        return self._phase

    """
    Implementation specific functions.
    """

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> dict[str, float]:
        # Skips ``UniformVelocityCommand.reset``, which would finalize the tracking metrics cleared
        # in ``__init__`` and raise on their absence; see :meth:`SitStandCommand.reset` for the cost
        # of that skip.
        extras = CommandTerm.reset(self, env_ids)
        if env_ids is None:
            env_ids = slice(None)
        if self.cfg.randomize_phase:
            self._phase[env_ids] = torch.rand_like(self._phase[env_ids])
        else:
            self._phase[env_ids] = 0.0
        self._write_command()
        return extras

    def _update_metrics(self):
        pass

    def _update_command(self):
        pass  # no heading controller and no standing-environment machinery on a phase clock

    def _resample_command(self, env_ids: Sequence[int] | slice):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        pass  # the phase is continuous, so there is nothing to resample

    def compute(self, dt: float):
        """Advance the clock by one control step and re-encode it into the command slot.

        Args:
            dt: Time [s] since the last call.
        """
        self._phase = (self._phase + dt / max(self.cfg.period, 1e-6)) % 1.0
        self._write_command()

    """
    Helper functions.
    """

    def _write_command(self) -> None:
        """Encode the current phase into the three-wide twist slot."""
        angle = 2.0 * math.pi * self._phase
        self.vel_command_b[:, 0] = torch.cos(angle)
        self.vel_command_b[:, 1] = torch.sin(angle)
        self.vel_command_b[:, 2] = 0.0


@configclass
class GroundPickPhaseCommandCfg(UniformVelocityCommandCfg):
    """Configuration for the ground-pick phase command term.

    Please refer to the :class:`GroundPickPhaseCommand` class for more details.

    The inherited velocity ranges, the resampling time and the heading and standing-environment
    fractions are all inert: the clock writes the slot directly and the overridden ``compute`` never
    reaches the machinery that would read them.
    """

    class_type: type[GroundPickPhaseCommand] = GroundPickPhaseCommand

    period: float = 4.0
    """Length [s] of one bend-and-return cycle. Defaults to 4.0, ``GP_PERIOD``."""

    randomize_phase: bool = True
    """Whether each episode starts at a uniformly drawn phase. Defaults to True."""
