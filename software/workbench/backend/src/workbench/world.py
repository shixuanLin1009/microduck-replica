"""What a training simulated, in the few words that tell runs apart: simulator, physics engine,
motor, terrain. ``environment.py`` lists every number.
"""

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from .config import REPO_ROOT
from .engines import EngineId

log = logging.getLogger(__name__)

FitId = Literal["feetech", "luwu"]

# The two published fits of the HD-1910, to name the one in use and to compare with.
FITS: dict[FitId, Path] = {
    "feetech": REPO_ROOT / "software/training-isaaclab/params/feetech_hd1910_7_4V_m6.json",
    "luwu": REPO_ROOT / "software/training/src/mjlab_microduck/robot/hd1910/1910_m6.json",
}
# BAM's control law for each motor type: duty = error * kp * error_gain * error_gain_ratio,
# limited to max_pwm. The parameter files leave these two numbers to the code of BAM.
BAM_LAWS = {
    "sts3215": {"error_gain": 0.166, "max_pwm": 0.97},
    "hd1910": {"error_gain": 0.163, "max_pwm": 0.97},
}

FRICTION = (
    "friction_base",
    "friction_stribeck",
    "dtheta_stribeck",
    "alpha",
    "friction_viscous",
    "load_friction_motor",
    "load_friction_external",
    "load_friction_motor_stribeck",
    "load_friction_external_stribeck",
    "load_friction_motor_quad",
    "load_friction_external_quad",
)

ROBOT = {"isaaclab": "scene.robot", "mjlab": "scene.entities.robot"}
MOTOR = {
    "isaaclab": "scene.robot.actuators.servos",
    "mjlab": "scene.entities.robot.articulation.actuators.0",
}
# Torque constant and resistance in BAM's fit of the XL330, the servo of the official robot.
XL330 = {"kt": 0.36601349688984386, "resistance": 2.8113923539223227}


class World(BaseModel):
    """Every field is read from the settings the training saved. None when they do not tell."""

    simulator: str | None = None
    physics_engine: str | None = None
    motor: FitId | Literal["xl330"] | None = None
    terrain: Literal["flat", "rough"] | None = None
    # True when each servo has a hinge with gear play.
    backlash: bool = False


def lookup(data: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(data, dict):
            data = data.get(part)
        elif isinstance(data, (list, tuple)) and part.isdigit() and int(part) < len(data):
            data = data[int(part)]
        else:
            return None
    return data


def read_fit(text: str) -> dict[str, float]:
    """A BAM parameter file, with the names that Isaac Lab uses."""
    data = json.loads(text)
    law = BAM_LAWS.get(str(data.get("actuator")).lower(), {})
    result = {key: data[key] for key in ("kt", "armature", *FRICTION) if key in data}
    if "R" in data:
        result["resistance"] = data["R"]
    if law:
        result["error_gain"] = law["error_gain"] * data.get("error_gain_ratio", 1.0)
        result["max_pwm"] = law["max_pwm"]
    return result


def published_fits() -> dict[FitId, dict[str, float]]:
    found = {}
    for name, path in FITS.items():
        try:
            found[name] = read_fit(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            log.warning("Cannot read %s: %s", path, error)
    return found


def same_fit(values: dict[str, Any], fit: dict[str, float]) -> bool:
    return all(
        isinstance(values.get(name), (int, float)) and math.isclose(values[name], number)
        for name, number in fit.items()
    )


def has_backlash(engine: EngineId, env: dict) -> bool:
    if engine == "isaaclab":
        return bool(lookup(env, f"{MOTOR[engine]}.backlash_joint_template"))
    # mjlab only records which function loads the robot's model.
    return "backlash" in str(lookup(env, f"{ROBOT[engine]}.spec_fn"))


def _physics(engine: EngineId, env: dict) -> tuple[str | None, str | None]:
    """The simulator that builds and steps the world, and the engine that solves its physics."""
    if engine == "mjlab":  # always runs MuJoCo's own GPU version
        return ("MuJoCo", "MuJoCo Warp") if lookup(env, "sim.mujoco") else (None, None)
    manager = str(lookup(env, "sim.physics.class_type")).lower()
    if "newton" in manager:
        solver = str(lookup(env, "sim.physics.solver_cfg.class_type"))
        name = re.split(r"[.:]", solver)[-1].removesuffix("Solver")
        return "Newton", {"MJWarp": "MuJoCo Warp", "None": None}.get(name, name)
    if "ovphysx" in manager:  # PhysX without Isaac Sim
        return "OvPhysX", "PhysX"
    return ("Isaac Sim", "PhysX") if "physx" in manager else (None, None)


def _motor_name(engine: EngineId, env: dict) -> str | None:
    """Whose measurements the motor uses. Two numbers are enough to tell them apart."""
    motor = lookup(env, MOTOR[engine]) or {}
    if engine == "mjlab":  # names a file or one of BAM's own motors
        named = Path(str(motor.get("json_path"))).name
        found = next((name for name, path in FITS.items() if path.name == named), None)
        return "xl330" if motor.get("motor_name") == "xl330" else found
    values = motor.get("motor") or {}
    for name, fit in {**published_fits(), "xl330": XL330}.items():
        numbers = [(values.get(key), fit[key]) for key in ("kt", "resistance")]
        if all(
            isinstance(a, (int, float)) and math.isclose(a, b, rel_tol=1e-4) for a, b in numbers
        ):
            return name
    return None


def describe_world(engine: EngineId, env: dict) -> World:
    simulator, physics_engine = _physics(engine, env)
    terrain = {"plane": "flat", "generator": "rough"}
    return World(
        simulator=simulator,
        physics_engine=physics_engine,
        motor=_motor_name(engine, env),
        terrain=terrain.get(str(lookup(env, "scene.terrain.terrain_type"))),
        backlash=has_backlash(engine, env),
    )
