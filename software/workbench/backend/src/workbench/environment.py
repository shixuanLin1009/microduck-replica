"""Lists what the simulated world is made of: motor, supply, delays, sensors, body, contact,
terrain and physics solver. Rewards, commands and PPO are explained by ``recipe.py``.

Every value comes from the settings a training uses. Nothing is copied into this file, except the
data sheet of the servo, which no engine knows.
"""

import json
import logging
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, JsonValue

from .config import REPO_ROOT
from .engines import EngineId
from .recipe import Recipe, Recipes, Stage, Term, flatten, simplify
from .sources import CodeRef, TaskCode

log = logging.getLogger(__name__)

GroupId = Literal[
    "motor",
    "joint_friction",
    "supply",
    "sensors",
    "body",
    "contact",
    "terrain",
    "disturbance",
    "physics",
]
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
# HD-1910-C001 data sheet of 2026-09-07, at 7.4 V: 15 kg.cm and 113 rpm.
DATASHEET_STALL_NM = 1.471
DATASHEET_SPEED = 11.83
NOMINAL_VOLTAGE = 7.4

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

# Where each engine keeps a setting: (group, name on the page, path). A name is used by both
# engines when it means the same. ``{robot}`` and ``{motor}`` are filled in below.
SETTINGS: dict[EngineId, list[tuple[GroupId, str, str]]] = {
    "isaaclab": [
        ("motor", "kp_fw", "{motor}.kp_fw"),
        ("motor", "error_gain", "{motor}.motor.error_gain"),
        ("motor", "max_pwm", "{motor}.motor.max_pwm"),
        ("motor", "max_current", "{motor}.motor.max_current"),
        ("motor", "kt", "{motor}.motor.kt"),
        ("motor", "resistance", "{motor}.motor.resistance"),
        ("motor", "armature", "{motor}.armature"),
        *(("joint_friction", name, f"{{motor}}.motor.{name}") for name in FRICTION),
        ("supply", "vin_range", "{motor}.vin_range"),
        ("supply", "vin_drop_gain_range", "{motor}.vin_drop_gain_range"),
        ("supply", "vin_min", "{motor}.vin_min"),
        ("body", "self_collision", "{robot}.spawn.articulation_props.self_collision_enabled"),
        ("body", "soft_joint_pos_limit_factor", "{robot}.soft_joint_pos_limit_factor"),
        ("body", "standing_pose", "{robot}.init_state.joint_pos"),
        ("contact", "ground_friction", "scene.terrain.physics_material.static_friction"),
        ("contact", "ground_restitution", "scene.terrain.physics_material.restitution"),
        ("contact", "contact_stiffness", "sim.physics.default_shape_cfg.ke"),
        ("contact", "contact_damping", "sim.physics.default_shape_cfg.kd"),
        ("contact", "contact_margin", "sim.physics.default_shape_cfg.margin"),
        ("contact", "contact_gap", "sim.physics.default_shape_cfg.gap"),
        ("physics", "timestep", "sim.dt"),
        ("physics", "decimation", "decimation"),
        ("physics", "gravity", "sim.gravity"),
        ("physics", "substeps", "sim.physics.num_substeps"),
        ("physics", "integrator", "sim.physics.solver_cfg.integrator"),
        ("physics", "solver", "sim.physics.solver_cfg.solver"),
        ("physics", "iterations", "sim.physics.solver_cfg.iterations"),
        ("physics", "ls_iterations", "sim.physics.solver_cfg.ls_iterations"),
        ("physics", "tolerance", "sim.physics.solver_cfg.tolerance"),
        ("physics", "cone", "sim.physics.solver_cfg.cone"),
        ("physics", "impratio", "sim.physics.solver_cfg.impratio"),
        ("physics", "nconmax", "sim.physics.solver_cfg.nconmax"),
        ("physics", "njmax", "sim.physics.solver_cfg.njmax"),
    ],
    "mjlab": [
        ("motor", "kp_fw", "{motor}.kp_fw"),
        ("supply", "vin_range", "{motor}.vin_range"),
        ("supply", "vin_drop_gain_range", "{motor}.vin_drop_gain_range"),
        ("supply", "vin_min", "{motor}.vin_min"),
        ("body", "soft_joint_pos_limit_factor", "{robot}.articulation.soft_joint_pos_limit_factor"),
        ("body", "standing_pose", "{robot}.init_state.joint_pos"),
        ("contact", "collision_friction", "{robot}.collisions.0.friction"),
        ("contact", "collision_condim", "{robot}.collisions.0.condim"),
        ("contact", "collision_solref", "{robot}.collisions.0.solref"),
        ("contact", "collision_solimp", "{robot}.collisions.0.solimp"),
        ("physics", "timestep", "sim.mujoco.timestep"),
        ("physics", "decimation", "decimation"),
        ("physics", "gravity", "sim.mujoco.gravity"),
        ("physics", "integrator", "sim.mujoco.integrator"),
        ("physics", "solver", "sim.mujoco.solver"),
        ("physics", "iterations", "sim.mujoco.iterations"),
        ("physics", "ls_iterations", "sim.mujoco.ls_iterations"),
        ("physics", "tolerance", "sim.mujoco.tolerance"),
        ("physics", "cone", "sim.mujoco.cone"),
        ("physics", "impratio", "sim.mujoco.impratio"),
        ("physics", "nconmax", "sim.nconmax"),
        ("physics", "njmax", "sim.njmax"),
    ],
}
ROBOT = {"isaaclab": "scene.robot", "mjlab": "scene.entities.robot"}
MOTOR = {
    "isaaclab": "scene.robot.actuators.servos",
    "mjlab": "scene.entities.robot.articulation.actuators.0",
}
# Settings of the terrain generator that shape the ground the robot walks on.
TERRAIN_SHAPES = ("step_height_range", "grid_height_range", "slope_range", "noise_range")

# Which part of the world an event changes. The rest are disturbances.
EVENT_GROUPS: list[tuple[GroupId, str]] = [
    ("motor", r"armature|gain|\bkp\b|effort"),
    ("joint_friction", r"joint_friction|joint_damping|frictionloss"),
    ("contact", r"friction|material|solref|restitution"),
    ("sensors", r"encoder|imu|sensor"),
    ("body", r"mass|inertia|com$|_com_"),
]
# An event's main range. The others are shown with it when they are set.
EVENT_RANGES = (
    "dr_range",
    "scale_range",
    "static_friction_range",
    "com_range",
    "bias_range",
    "armature_distribution_params",
    "mass_distribution_params",
    "velocity_range",
    "pose_range",
    "position_range",
    "ranges",
)
# Left out of the list of all other settings: they draw or name things, or only say how the
# program is built.
_NOT_PHYSICS = re.compile(
    r"(^|[._])(visual\w*|viz|viewer|debug\w*|class_type|func|function|prim_path|usd\w*|lights"
    r"|textures|materials|cameras|sky_light|log\w*|save\w*|seed|device|color\w*|spec_fn|name"
    r"|nan_guard|cache_dir|use_cache|launcher_type|transmission_type|json_path|semantic_tags"
    r"|cloning_contexts|clone_cfg|\w+_visualizer_cfg|copy_from_source|spawn_path|rot)(\.|$)"
)


class Setting(BaseModel):
    # What it is; the page has a name and an explanation for each.
    id: str
    # The event, observation or terrain that it belongs to.
    term: str | None = None
    # Address in the settings of the task, or in the motor's parameter file.
    path: str
    value: JsonValue
    # For events: startup, reset or interval.
    mode: str | None = None
    # Values that replace this one during training.
    stages: list[Stage] = []
    place: CodeRef | None = None


class SettingGroup(BaseModel):
    id: GroupId
    settings: list[Setting]


class Motor(BaseModel):
    """What decides the strongest torque at each speed, before friction."""

    kt: float
    resistance: float
    max_pwm: float
    # None or 0 means no limit.
    max_current: float | None = None


class Datasheet(BaseModel):
    voltage: float = NOMINAL_VOLTAGE
    stall_torque: float = DATASHEET_STALL_NM
    no_load_speed: float = DATASHEET_SPEED


class Environment(BaseModel):
    engine: EngineId
    task: str | None
    task_guessed: bool
    run_id: str | None
    code: Literal["saved", "current"]
    simulation_step_s: float | None
    actions_per_second: float | None
    groups: list[SettingGroup]
    motor: Motor | None
    # Which published fit the motor's numbers are equal to.
    fit: FitId | None
    # Both published fits, to compare with.
    fits: dict[FitId, Motor]
    datasheet: Datasheet = Datasheet()
    # True when each servo has a hinge with gear play.
    backlash: bool
    # Everything else that is set about the world, by its address.
    other: dict[str, JsonValue]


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


def _motor(values: dict[str, Any]) -> Motor | None:
    needed = ("kt", "resistance", "max_pwm")
    if not all(isinstance(values.get(name), (int, float)) for name in needed):
        return None
    return Motor(**{name: values.get(name) for name in (*needed, "max_current")})


def _published() -> dict[FitId, dict[str, float]]:
    found = {}
    for name, path in FITS.items():
        try:
            found[name] = read_fit(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            log.warning("Cannot read %s: %s", path, error)
    return found


def _same_fit(values: dict[str, Any], fit: dict[str, float]) -> bool:
    return all(
        isinstance(values.get(name), (int, float)) and math.isclose(values[name], number)
        for name, number in fit.items()
    )


class Environments:
    def __init__(self, recipes: Recipes):
        self._recipes = recipes

    def current(self, engine: EngineId, task: str) -> Environment:
        return self._build(
            self._recipes.current(engine, task), *self._recipes.code_now(engine, task)
        )

    def of_run(self, run_id: str, task: str | None) -> Environment:
        recipe = self._recipes.of_run(run_id, task)
        return self._build(recipe, *self._recipes.code_of_run(run_id, recipe.task))

    def _build(
        self, recipe: Recipe, env: dict, code: TaskCode, read_file: Callable[[str], str | None]
    ) -> Environment:
        engine = recipe.engine
        used: set[str] = set()
        groups: dict[GroupId, list[Setting]] = {group: [] for group in GroupId.__args__}

        def add(group: GroupId, name: str, path: str, **more: Any) -> None:
            value = lookup(env, path)
            used.add(path)
            if value is None or value == {}:
                return
            groups[group].append(
                Setting(
                    id=name,
                    path=path,
                    value=simplify(value),
                    place=code.place(path.split(".")[-1], value),
                    **more,
                )
            )

        for group, name, path in SETTINGS[engine]:
            add(group, name, path.format(robot=ROBOT[engine], motor=MOTOR[engine]))

        motor = lookup(env, MOTOR[engine]) or {}
        if engine == "mjlab":
            values = self._motor_file(motor, groups, read_file, code)
        else:
            values = (motor.get("motor") or {}) | {"armature": motor.get("armature")}
            if motor.get("vin_range") is None:  # otherwise the range replaces it
                add("supply", "vin", f"{MOTOR[engine]}.vin")
        self._delay(engine, env, code, groups, used)
        self._sensors(engine, env, code, recipe, groups)
        self._mass(engine, env, code, groups)
        self._events(env, recipe, code, groups)
        self._terrain(env, add)

        fits = _published()
        return Environment(
            engine=engine,
            task=recipe.task,
            task_guessed=recipe.task_guessed,
            run_id=recipe.run_id,
            code=recipe.code,
            simulation_step_s=recipe.timing.simulation_step_s,
            actions_per_second=recipe.timing.actions_per_second,
            groups=[SettingGroup(id=id_, settings=items) for id_, items in groups.items() if items],
            motor=_motor(values),
            fit=next((name for name, fit in fits.items() if _same_fit(values, fit)), None),
            fits={name: parsed for name, fit in fits.items() if (parsed := _motor(fit))},
            backlash=self._has_backlash(engine, env, motor),
            other=self._other(env, used),
        )

    @staticmethod
    def _has_backlash(engine: EngineId, env: dict, motor: dict) -> bool:
        if engine == "isaaclab":
            return bool(motor.get("backlash_joint_template"))
        # mjlab only records which function loads the robot's model.
        return "backlash" in str(lookup(env, f"{ROBOT[engine]}.spec_fn"))

    @staticmethod
    def _motor_file(
        motor: dict,
        groups: dict[GroupId, list[Setting]],
        read_file: Callable[[str], str | None],
        code: TaskCode,
    ) -> dict[str, float]:
        """mjlab names a file with the motor's numbers instead of writing them down."""
        path = motor.get("json_path")
        text = read_file(path) if isinstance(path, str) else None
        if text is None:
            return {}
        try:
            values = read_fit(text)
        except ValueError:
            return {}
        place = code.place("json_path", path) or code.file(path)
        order = ("error_gain", "max_pwm", "kt", "resistance", "armature", *FRICTION)
        for name in order:
            if name in values:
                group: GroupId = "joint_friction" if name in FRICTION else "motor"
                key = "R" if name == "resistance" else name
                address = f"{Path(path).name}: {key}"
                groups[group].append(
                    Setting(id=name, path=address, value=values[name], place=place)
                )
        return values

    @staticmethod
    def _delay(engine: EngineId, env: dict, code: TaskCode, groups: dict, used: set[str]) -> None:
        names = (
            ("min_delay", "max_delay")
            if engine == "isaaclab"
            else (
                "delay_min_lag",
                "delay_max_lag",
            )
        )
        paths = [f"{MOTOR[engine]}.{name}" for name in names]
        used.update(paths)
        low, high = (lookup(env, path) for path in paths)
        if isinstance(low, int) and isinstance(high, int):
            groups["supply"].append(
                Setting(
                    id="command_delay",
                    path=paths[0],
                    value=[low, high],
                    place=code.place(names[0], low),
                )
            )

    @staticmethod
    def _sensors(engine: EngineId, env: dict, code: TaskCode, recipe: Recipe, groups: dict) -> None:
        """Noise and delay of what the policy sees. The critic sees the exact state."""
        terms = next(s.terms for s in recipe.sections if s.id == "observations")
        for term in terms:
            if term.group not in ("policy", "actor"):
                continue
            base = f"observations.{term.group}." + ("terms." if engine == "mjlab" else "")
            raw = lookup(env, f"{base}{term.name}") or {}
            place = next(iter(term.settings), None)

            def add(name: str, address: str, value: JsonValue, raw_term=term, at=place, top=base):
                path = f"{top}{raw_term.name}.{address}"
                item = Setting(id=name, term=raw_term.name, path=path, value=value, place=at)
                groups["sensors"].append(item)

            noise = simplify(raw.get("noise"))
            if isinstance(noise, dict):
                numbers = {
                    key: value
                    for key, value in noise.items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                }
                if set(numbers) == {"n_min", "n_max"}:
                    add("noise", "noise", [numbers["n_min"], numbers["n_max"]])
                elif numbers:
                    add("noise", "noise", numbers)
            params = raw.get("params") or {}
            if isinstance(angle := params.get("max_angle_deg"), (int, float)):
                at = code.place("max_angle_deg", angle) or place
                add("misalignment", "params.max_angle_deg", angle, at=at)
            low, high = raw.get("delay_min_lag"), raw.get("delay_max_lag")
            address = "delay_max_lag"
            if not high:  # Isaac Lab's IMU term delays itself
                low, high, address = params.get("min_lag"), params.get("max_lag"), "params.max_lag"
            if high:
                add("sensor_delay", address, [low or 0, high])

    @staticmethod
    def _mass(engine: EngineId, env: dict, code: TaskCode, groups: dict) -> None:
        """The total mass, which both engines get by scaling every part of the robot's model."""
        if engine == "isaaclab":
            path = "events.mass_inertia.params.target_mass_kg"
            mass = lookup(env, path)
        else:
            path = f"{ROBOT[engine]}.spec_fn"
            state = lookup(env, f"{path}.state.1")
            mass = state[-1] if isinstance(state, (list, tuple)) and state else None
        if isinstance(mass, (int, float)):
            place = code.definition("total_mass_kg")
            groups["body"].insert(0, Setting(id="mass", path=path, value=mass, place=place))

    @staticmethod
    def _events(env: dict, recipe: Recipe, code: TaskCode, groups: dict) -> None:
        terms = {section.id: section.terms for section in recipe.sections}
        stages: dict[str, list[Stage]] = {}
        for schedule in terms.get("curriculum", []):
            address = str(schedule.params.get("address", ""))
            event = schedule.params.get("event_name")
            if address.startswith("events."):
                event = address.split(".")[1]
            if isinstance(event, str):
                stages[event] = schedule.stages
        for term in terms.get("events", []):
            raw = lookup(env, f"events.{term.name}") or {}
            chosen = _event_value(term)
            if chosen is None or _selects_nothing(raw):
                continue
            key, value = chosen
            group = next(
                (name for name, words in EVENT_GROUPS if re.search(words, term.name)), "disturbance"
            )
            # A test mode that switches the event off says nothing about its range.
            sets = [ref for ref in term.settings if not ref.text.endswith("= None")]
            place = next(iter(sets), None)
            if key == "alpha_range":  # set by a function that computes it from a plain range
                place = code.definition("mass_dr") or place
            elif group == "sensors":
                place = code.place(key, value) or place
            common = {"term": term.name, "mode": term.mode, "place": place}
            path = f"events.{term.name}.params.{key}"
            groups[group].append(
                Setting(
                    id="event", path=path, value=value, stages=stages.get(term.name, []), **common
                )
            )
            if term.mode == "interval" and (every := raw.get("interval_range_s")):
                path = f"events.{term.name}.interval_range_s"
                groups[group].append(Setting(id="event_interval", path=path, value=every, **common))

    @staticmethod
    def _terrain(env: dict, add: Callable[..., None]) -> None:
        add("terrain", "terrain_type", "scene.terrain.terrain_type")
        generator = lookup(env, "scene.terrain.terrain_generator")
        if not isinstance(generator, dict):
            return
        top = "scene.terrain.terrain_generator"
        for name, shape in (generator.get("sub_terrains") or {}).items():
            add("terrain", "proportion", f"{top}.sub_terrains.{name}.proportion", term=name)
            for key in TERRAIN_SHAPES:
                if isinstance(shape, dict) and shape.get(key) is not None:
                    add("terrain", key, f"{top}.sub_terrains.{name}.{key}", term=name)
        add("terrain", "terrain_levels", f"{top}.num_rows")
        add("terrain", "max_init_terrain_level", "scene.terrain.max_init_terrain_level")

    @staticmethod
    def _other(env: dict, used: set[str]) -> dict[str, JsonValue]:
        world = {part: _indexed(env.get(part)) for part in ("sim", "scene")}
        found = {}
        for part, content in world.items():
            for path, value in flatten(content, part).items():
                shown = any(path == name or path.startswith(f"{name}.") for name in used)
                if value in (None, [], {}) or shown or _NOT_PHYSICS.search(path):
                    continue
                found[path] = value
        return found


def _indexed(value: Any) -> Any:
    """Lists of settings as dictionaries, so that ``flatten`` gives each its own address."""
    if isinstance(value, (list, tuple)) and any(isinstance(item, dict) for item in value):
        value = dict(enumerate(value))
    if isinstance(value, dict):
        return {str(key): _indexed(item) for key, item in value.items()}
    return value


def _event_value(term: Term) -> tuple[str, JsonValue] | None:
    """The range an event draws from. None for events that only keep the books."""
    params = {key: value for key, value in term.params.items() if key != "interval_range_s"}
    low_high = params.get("alpha_range")
    if isinstance(low_high, list) and len(low_high) == 2:
        # mjlab scales mass and inertia by e^(2 alpha).
        return "alpha_range", [round(math.exp(2 * alpha), 6) for alpha in low_high]
    for name in EVENT_RANGES:
        if params.get(name) is not None:
            return name, params[name]
    rest = {key: value for key, value in params.items() if key not in ("asset_cfg", "sensor_cfg")}
    return ("", rest) if rest else None


def _selects_nothing(event: dict) -> bool:
    """mjlab's base task has an event for bodies that each robot must name; ours names none."""
    chosen = lookup(event, "params.asset_cfg.body_names")
    return isinstance(chosen, (list, tuple)) and len(chosen) == 0
