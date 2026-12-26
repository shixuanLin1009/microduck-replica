"""Feetech servos in BAM's mjlab bridge: the HD-1910 control law, and the goal limiter.

HD1910Actuator is the law Feetech fitted its own HD-1910 parameters with
(ftservo-bam 79eff6d, bam/feetech/actuator.py), which the pinned BAM does not have.

The rest initializes and resets the stateful STS3215 goal limiter.

The pinned BAM version initializes STS3215.q_target_smooth only in load_log(),
which mjlab never calls. Seed from measured position on each world's first
compute after reset, once reset events have set that world's new joint pose.
"""

from dataclasses import dataclass

import torch
from bam.actuator import VoltageControlledActuator
from bam.actuators import actuators
from bam.parameter import Parameter
from bam.testbench import Pendulum
from mjlab.actuator.actuator import ActuatorCmd

from .friction_dr_bam import FrictionDRBamActuator, FrictionDRBamActuatorCfg


class HD1910Actuator(VoltageControlledActuator):
    """duty = clip((q* - q) * kp * 0.163, +-0.97); no current or goal-rate limiter."""

    def __init__(self, testbench_class):
        super().__init__(testbench_class, vin=7.4, kp=32, error_gain=0.163, max_pwm=0.97)

    def initialize(self):
        super().initialize()  # kt, R
        self.model.armature = Parameter(0.0001, 0.00001, 0.04)
        self.model.q_offset = Parameter(0.0, -0.2, 0.2)

    def get_extra_inertia(self) -> float:
        return self.model.armature.value


# The name that "actuator" has in Feetech's JSON.
actuators.setdefault("hd1910", lambda: HD1910Actuator(Pendulum))


class FeetechBamActuator(FrictionDRBamActuator):
    def initialize(self, mj_model, model, data, device) -> None:
        super().initialize(mj_model, model, data, device)
        self._bam_model.actuator.q_target_smooth = torch.zeros_like(self._prev_motor_torque)
        self._goal_reset_pending = torch.ones(
            (data.nworld, 1), dtype=torch.bool, device=device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._goal_reset_pending.fill_(True)
        else:
            self._goal_reset_pending[env_ids] = True

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        actuator = self._bam_model.actuator
        # Use a tensor mask to avoid synchronizing the GPU and leave the other
        # worlds' goal histories intact during a partial reset.
        actuator.q_target_smooth = torch.where(
            self._goal_reset_pending, cmd.pos, actuator.q_target_smooth
        )
        self._goal_reset_pending.zero_()
        return super().compute(cmd)


@dataclass(kw_only=True)
class FeetechBamActuatorCfg(FrictionDRBamActuatorCfg):
    def build(self, entity, target_ids, target_names) -> FeetechBamActuator:
        return FeetechBamActuator(self, entity, target_ids, target_names)
