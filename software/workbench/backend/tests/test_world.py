import json

import pytest
from test_recipe import train

from workbench import runs
from workbench.world import FITS, XL330, World, describe_world, read_fit

NEWTON = {
    "class_type": "isaaclab_newton.physics.newton_manager:NewtonManager",
    "solver_cfg": {"class_type": "isaaclab_newton.physics.mjwarp_solver:MJWarpSolver"},
}


def isaaclab(motor: dict, physics: dict, terrain: str = "plane", **servo) -> dict:
    motor = dict(motor)
    servos = {"armature": motor.pop("armature", None), "motor": motor, **servo}
    return {
        "sim": {"physics": physics},
        "scene": {
            "terrain": {"terrain_type": terrain},
            "robot": {"actuators": {"servos": servos}},
        },
    }


def mjlab(**motor) -> dict:
    robot = {"articulation": {"actuators": [motor]}}
    return {"sim": {"mujoco": {"timestep": 0.005}}, "scene": {"entities": {"robot": robot}}}


@pytest.mark.parametrize("fit", ["feetech", "luwu"])
def test_isaac_lab_motor_is_told_from_its_numbers(fit):
    numbers = read_fit(FITS[fit].read_text())
    world = describe_world("isaaclab", isaaclab(numbers, NEWTON, backlash_joint_template="{}_b"))
    assert world == World(
        simulator="Newton", physics_engine="MuJoCo Warp", motor=fit, terrain="flat", backlash=True
    )
    changed = isaaclab(numbers | {"kt": 1.0}, NEWTON, "generator")
    assert describe_world("isaaclab", changed).motor is None
    assert describe_world("isaaclab", changed).terrain == "rough"


@pytest.mark.parametrize(
    ("physics", "expected"),
    [
        ({"class_type": "isaaclab_physx.physics:PhysxManager"}, ("Isaac Sim", "PhysX")),
        ({"class_type": "isaaclab_ovphysx.physics:OvPhysxManager"}, ("OvPhysX", "PhysX")),
        (NEWTON | {"solver_cfg": {"class_type": "a.b:XPBDSolver"}}, ("Newton", "XPBD")),
        ({"class_type": "some.module:Manager"}, (None, None)),
        ({}, (None, None)),
    ],
)
def test_isaac_lab_physics(physics, expected):
    world = describe_world("isaaclab", isaaclab(XL330, physics))
    assert (world.simulator, world.physics_engine) == expected
    assert world.motor == "xl330"


@pytest.mark.parametrize(
    ("motor", "expected"),
    [
        ({"json_path": "/a/hd1910/1910_m6.json"}, "luwu"),
        ({"json_path": "/feetech/other.json"}, None),
        ({"json_path": "/a/feetech_hd1910_7_4V_m6.json"}, "feetech"),
        ({"json_path": None, "motor_name": "xl330"}, "xl330"),
        ({}, None),
    ],
)
def test_mjlab(motor, expected):
    world = describe_world("mjlab", mjlab(**motor))
    assert (world.simulator, world.physics_engine) == ("MuJoCo", "MuJoCo Warp")
    assert world.motor == expected


def test_list_of_runs_tells_the_world(client, config):
    train(client)
    [run] = client.get("/api/runs").json()
    assert run["world"]["terrain"] == "flat"

    # Facts kept by an earlier version of the workbench are read again.
    path = config.server.state_dir / "run-summaries.json"
    kept = json.loads(path.read_text())
    stamp = kept[run["id"]]["stamp"]
    assert stamp[0] == runs.FACTS_VERSION
    old = {"stamp": stamp[1:], "facts": {"task": "old"}}
    path.write_text(json.dumps({run["id"]: old}))
    assert runs.RunLibrary(config).summaries()[0].world.terrain == "flat"
