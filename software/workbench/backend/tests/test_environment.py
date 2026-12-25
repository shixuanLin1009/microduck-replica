import json
import runpy

from conftest import ISAAC_TASK
from test_recipe import OWN, place, train

from workbench.config import REPO_ROOT
from workbench.environment import SETTINGS
from workbench.sources import CodeFile, CodeIndex
from workbench.world import FITS, read_fit


def settings_of(environment: dict) -> dict[tuple[str, str], dict]:
    return {
        (group["id"], s["term"] or s["id"])
        if s["id"] != "event_interval"
        else ("interval", s["term"]): s
        for group in environment["groups"]
        for s in group["settings"]
    }


def test_simulated_world_is_listed(client):
    query = {"engine": "isaaclab", "task": ISAAC_TASK}
    response = client.get("/api/environment", params=query)
    assert response.status_code == 200, response.text
    world = response.json()
    found = settings_of(world)

    # A constant is the place to change, also when it reaches the motor through a function.
    kt = found["motor", "kt"]
    assert (kt["value"], place(kt["place"])) == (0.6, (f"{OWN}/constants.py", 1))
    assert place(found["motor", "armature"]["place"]) == (f"{OWN}/constants.py", 5)
    assert place(found["supply", "vin_range"]["place"]) == (f"{OWN}/constants.py", 2)
    assert place(found["motor", "resistance"]["place"]) == (f"{OWN}/robot.py", 7)
    delay = found["supply", "command_delay"]
    assert (delay["value"], place(delay["place"])) == ([3, 6], (f"{OWN}/constants.py", 3))
    # The code says 4.0, but the settings 5.0: no place rather than a wrong one.
    assert found["supply", "vin_min"]["place"] is None

    assert found["sensors", "joint_pos"]["value"] == [-0.01, 0.01]
    push = found["disturbance", "push_robot"]
    assert (push["value"], push["mode"]) == ({"x": [-0.3, 0.3]}, "interval")
    assert found["interval", "push_robot"]["value"] == [3, 6]
    com = found["body", "randomize_com"]
    assert com["stages"] == [{"iteration": 500, "value": {"x": [-0.01, 0.01]}}]
    assert not any("no_bodies" in key for key in found)

    assert world["motor"]["max_pwm"] == 0.97 and world["fit"] is None
    assert set(world["fits"]) == {"feetech", "luwu"}
    # The rest is listed too, without what is shown above or only names a class.
    assert world["other"] == {"sim.physics.solver_cfg.ccd_iterations": 35}


def test_world_of_a_run(client):
    run_id = train(client)
    world = client.get(f"/api/runs/{run_id}/environment").json()
    assert world["code"] == "saved" and world["run_id"] == run_id
    assert settings_of(world)["motor", "kp_fw"]["value"] == 5
    assert client.get("/api/runs/isaaclab~a~b/environment").status_code == 404


def test_published_fits_can_be_read():
    feetech, luwu = (read_fit(FITS[name].read_text()) for name in ("feetech", "luwu"))
    assert feetech["error_gain"] == 0.163
    # The same product as in the Isaac Lab task, which is tested against BAM's own numbers.
    source = REPO_ROOT / "software/training-isaaclab/src/microduck_hd1910_isaaclab/constants.py"
    constants = runpy.run_path(str(source))
    assert luwu["error_gain"] == constants["ERROR_GAIN"]
    assert (luwu["max_pwm"], feetech["max_pwm"]) == (constants["MAX_PWM"], constants["FT_MAX_PWM"])
    assert feetech["resistance"] == constants["FT_RESISTANCE"]


def test_names_are_used_once_per_engine():
    for settings in SETTINGS.values():
        names = [name for _, name, _ in settings]
        assert len(names) == len(set(names))


def test_motor_file_of_mjlab(client, config, tmp_path):
    motor = tmp_path / "motor.json"
    motor.write_text(json.dumps({"kt": 0.5, "R": 2.0, "actuator": "hd1910"}))
    run = config.engines.mjlab.log_root / "duck" / "2026-12-25_10-00-00_a"
    (run / "params").mkdir(parents=True)
    robot = {
        "spec_fn": {"state": ["scale", ["walk", 0.82], {}, None]},
        "articulation": {"actuators": [{"json_path": str(motor), "kp_fw": 5.0}]},
    }
    env = {
        "scene": {"entities": {"robot": robot}},
        "events": {
            "randomize_mass_inertia": {
                "mode": "startup",
                "params": {"alpha_range": [-0.05268025782891314, 0.04765508990216247]},
            }
        },
    }
    (run / "params" / "env.yaml").write_text(json.dumps(env))
    world = client.get(f"/api/runs/mjlab~duck~{run.name}/environment").json()
    found = settings_of(world)
    assert found["body", "mass"]["value"] == 0.82
    assert found["body", "randomize_mass_inertia"]["value"] == [0.9, 1.1]
    assert found["motor", "resistance"]["value"] == 2.0
    assert found["motor", "resistance"]["path"] == "motor.json: R"
    assert world["motor"]["kt"] == 0.5

    motor.unlink()
    world = client.get(f"/api/runs/mjlab~duck~{run.name}/environment").json()
    assert world["motor"] is None and ("motor", "kp_fw") in settings_of(world)


def test_place_needs_the_same_value(tmp_path):
    text = """\
import missing as m

A = 2
CFG = Sim(dt=0.005, steps=A * 2, gain=m.GAIN, limits={"x": (-1, 1)})


def make():
    cfg = CFG
    cfg.dt = 0.002
    return cfg


register(task_id="Duck", env_cfg=make())
"""
    files = [CodeFile("own.py", tmp_path / "own.py", True, "own")]
    code = CodeIndex(files, {"own.py": text}).task("Duck")
    assert code.place("dt", 0.002).line == 9
    assert code.place("dt", 0.005).line == 4
    assert code.place("dt", 0.001) is None
    assert code.place("steps", 4).line == 4
    assert code.place("gain", 1.0) is None
    assert code.place("limits", {"x": [-1, 1]}).line == 4
    # True is not the number 1.
    assert code.place("steps", True) is None
