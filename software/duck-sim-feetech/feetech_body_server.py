"""duck-sim's MuJoCo body with Feetech HD-1910 servos instead of XL330s.

Runs inside the microduck_rl venv and reuses its `body_server` (protocol, scenes, ToF, camera,
viewer) unchanged. Only two things differ from the official body:

* every joint is driven by the BAM m6 model of the HD-1910 (voltage limit, back-EMF, load-dependent
  friction, armature, battery sag) instead of the XML's XL330 position actuator;
* the robot's mass and inertia are scaled to the Feetech build.

The module name matters: `duck-sim down` only stops a process whose command line contains
"body_server --port".

Settings are environment variables because scripts/duck-sim fixes the command line; see README.md.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from bam.model import load_model_from_dict
from bam.mujoco import MujocoController
from mjlab_microduck.sim import body_server as official

SOFTWARE = Path(__file__).resolve().parents[1]

# The daemon speaks XL330 register units: its running gain is 200. The replica's servos run at P=5
# (KP_FW in software/training's HD-1910 tasks), so gains are translated as a ratio, which also keeps
# the daemon's softer gains (limp fall, standing) proportionally soft.
DAEMON_KP = 200.0

# bam's STS3215 controller law is duty = error * kp * 0.166 * error_gain_ratio.
STS3215_ERROR_GAIN = 0.166
# Feetech's HD1910Actuator: duty = error * kp * 0.163, with no goal-rate limiter.
FEETECH_ERROR_GAIN = 0.163
NO_RATE_LIMIT = 1.0e6  # rad/s

FITS = {
    "luwu": SOFTWARE / "training/src/mjlab_microduck/robot/hd1910/1910_m6.json",
    "feetech": SOFTWARE / "training-isaaclab/params/feetech_hd1910_7_4V_m6.json",
}

# Same as bam.mjlab.BamActuator(stiff_frictionloss=True), which the policies are trained with: keeps
# a joint held by friction from creeping.
SOLREF_FRICTION = (-5.0e4, -2.0e2)
SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)


@dataclass(frozen=True)
class Settings:
    fit: str = "luwu"
    mass_kg: float = 0.820
    kp: float = 5.0
    vin: float = 7.4
    sag: float = 0.2  # V per N·m of summed motor torque; training samples 0-0.4
    vin_min: float = 5.0

    def __post_init__(self):
        if self.fit not in FITS:
            raise SystemExit(f"DUCK_SIM_FT_FIT={self.fit!r}: choose one of {', '.join(FITS)}")
        for name, value, low, high in (
            ("MICRODUCK_HD1910_MASS_KG", self.mass_kg, 0.3, 2.0),
            ("DUCK_SIM_FT_KP", self.kp, 0.1, 254.0),
            ("DUCK_SIM_FT_VIN", self.vin, 4.0, 9.0),
            ("DUCK_SIM_FT_SAG", self.sag, 0.0, 5.0),
        ):
            if not low <= value <= high:
                raise SystemExit(f"{name}={value} is outside {low}-{high}")

    @classmethod
    def from_env(cls, env=os.environ) -> Settings:
        def number(name: str, default: float) -> float:
            raw = env.get(name, "").strip()
            try:
                return float(raw) if raw else default
            except ValueError:
                raise SystemExit(f"{name}={raw!r} is not a number") from None

        return cls(
            fit=env.get("DUCK_SIM_FT_FIT", "").strip() or cls.fit,
            mass_kg=number("MICRODUCK_HD1910_MASS_KG", cls.mass_kg),
            kp=number("DUCK_SIM_FT_KP", cls.kp),
            vin=number("DUCK_SIM_FT_VIN", cls.vin),
            sag=number("DUCK_SIM_FT_SAG", cls.sag),
        )


def servo_model(settings: Settings):
    params = json.loads(FITS[settings.fit].read_text())
    if params["actuator"] == "hd1910":
        # The pinned bam has no HD1910Actuator; the STS3215 one is the same law once its gain is
        # rescaled and its rate limiter is out of reach.
        params |= {
            "actuator": "sts3215",
            "error_gain_ratio": FEETECH_ERROR_GAIN / STS3215_ERROR_GAIN,
            "max_velocity": NO_RATE_LIMIT,
        }
    model = load_model_from_dict(params)
    model.actuator.kp = settings.kp
    model.actuator.vin = settings.vin
    return model


def scale_mass(spec: mujoco.MjSpec, total_kg: float) -> None:
    """Scale mass and inertia of each duck to `total_kg`, centre of mass unchanged."""
    for trunk in [b for b in spec.bodies if b.name.endswith("trunk_base")]:
        bodies, stack = [], [trunk]
        while stack:
            body = stack.pop()
            bodies.append(body)
            stack.extend(body.bodies)
        factor = total_kg / sum(b.mass for b in bodies)
        for body in bodies:
            body.mass *= factor
            body.inertia = body.inertia * factor
            body.fullinertia = body.fullinertia * factor


def convert_actuators(spec: mujoco.MjSpec, torque_limit: float) -> None:
    """XL330 position actuators -> torque motors, with joint friction left to BAM."""
    joints = {j.name: j for j in spec.joints}
    for actuator in spec.actuators:
        actuator.set_to_motor()
        actuator.forcelimited = True
        actuator.forcerange = (-torque_limit, torque_limit)
        actuator.ctrllimited = False
        actuator.gear = [1.0, 0, 0, 0, 0, 0]
        target = actuator.target
        joint = joints[target if isinstance(target, str) else target.name]
        joint.damping = np.zeros((3, 1))
        joint.frictionloss = 0.0
        joint.solref_friction = SOLREF_FRICTION
        joint.solimp_friction = SOLIMP_FRICTION


def build_world(scene: Path, count: int, settings: Settings) -> mujoco.MjModel:
    # Same assembly as the official build_world, which returns a compiled model: too late to edit.
    spec = mujoco.MjSpec.from_file(str(scene))
    for index in range(1, count):
        robot = mujoco.MjSpec.from_file(str(official.ROBOT_ONLY))
        frame = spec.worldbody.add_frame(pos=[0.0, index * official.SPACING, 0.0])
        spec.attach(robot, prefix=official.duck_prefix(index), frame=frame)
    scale_mass(spec, settings.mass_kg)
    servo = servo_model(settings)
    convert_actuators(spec, settings.vin * servo.kt.value / servo.R.value)
    return spec.compile()


class FeetechWorld(official.World):
    def __init__(self, scene: Path, count: int = 1):
        self.settings = Settings.from_env()
        # The official constructor calls the module's build_world by name.
        original = official.build_world
        official.build_world = lambda s, n: build_world(s, n, self.settings)
        try:
            super().__init__(scene, count)
        finally:
            official.build_world = original
        s = self.settings
        print(
            f"== Feetech HD-1910: fit {s.fit}, {s.mass_kg:.3f} kg, P {s.kp:g}, "
            f"{s.vin:g} V, sag {s.sag:g} V/Nm",
            flush=True,
        )

    def step(self, times: int = 1) -> None:
        with self.lock:
            for _ in range(times):
                for body in self.bodies:
                    body.drive()
                mujoco.mj_step(self.model, self.data)
                for body in self.bodies:
                    if not body.released:
                        body.restore()


class FeetechBody(official.Body):
    """The official body, with `ctrl` meaning servo torque instead of a target angle."""

    def __init__(self, world: FeetechWorld, index: int, limp: bool = False, kp: float = DAEMON_KP):
        super().__init__(world, index, limp=limp, kp=kp)
        model = world.model
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in self.actuators]
        # One controller per duck: each has its own battery to sag.
        self.servos = MujocoController(
            servo_model(world.settings), names, model, world.data,
            vin_drop_gain=world.settings.sag, vin_min=world.settings.vin_min,
        )
        self._aim_here()

    def _aim_here(self) -> None:
        self.servos.reset(self.world.data.qpos)
        self.servos.model.actuator.q_target_smooth = self.servos.q_target.copy()

    def _apply_torque(self) -> None:
        """Called by the official class whenever gain or torque changes."""
        if hasattr(self, "servos"):
            self.servos.model.actuator.kp = self.world.settings.kp * self.kp / DAEMON_KP

    def place(self, pose, trunk_z: float, offset_y: float) -> None:
        super().place(pose, trunk_z, offset_y)
        self.world.data.ctrl[self.actuator_slice] = 0.0
        self._aim_here()

    def set_targets(self, wire_targets: list[float]) -> None:
        if len(wire_targets) != len(official.JOINT_NAMES):
            raise ValueError(
                f"expected {len(official.JOINT_NAMES)} targets, got {len(wire_targets)}"
            )
        with self.world.lock:
            self.servos.q_target[:] = [wire_targets[i] for i in self.to_wire]

    def set_torque(self, on: bool) -> None:
        with self.world.lock:
            self.torque_on = bool(on)
            if on:
                self.released = True
                # Torque arriving must not fling the robot at a stale target.
                self._aim_here()

    def drive(self) -> None:
        """One physics step of servo: torque and friction for the current state. Lock held."""
        self.servos.update()
        if not self.torque_on:
            self.world.data.ctrl[self.actuator_slice] = 0.0
            self.servos._prev_motor_torque[:] = 0.0

    def _torques(self) -> np.ndarray:
        return np.abs(self.world.data.ctrl[self.actuator_slice])

    def sensors(self) -> dict:
        reading = super().sensors()
        with self.world.lock:
            torques = self._torques()
        # Motor current from the fitted torque constant, not the official body's placeholder.
        milliamps = 1000.0 * torques / self.servos.model.kt.value
        for slot, wire_index in enumerate(self.to_wire):
            reading["currents_ma"][wire_index] = float(milliamps[slot])
        return reading

    def slow_sensors(self) -> dict:
        s = self.world.settings
        with self.world.lock:
            load = float(self._torques().sum())
        return super().slow_sensors() | {"volts": max(s.vin - s.sag * load, s.vin_min)}


def main() -> None:
    official.World = FeetechWorld
    official.Body = FeetechBody
    official.main()


if __name__ == "__main__":
    main()
