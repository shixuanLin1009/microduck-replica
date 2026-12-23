"""Run with the microduck_rl venv: see README.md."""

import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import feetech_body_server as ft
from mjlab_microduck.sim import body_server as official

SCENE = official.SCENES / "scene_backlash.xml"


def duck(count=1, **env):
    import os
    from unittest import mock

    with mock.patch.dict(os.environ, {k: str(v) for k, v in env.items()}):
        world = ft.FeetechWorld(SCENE, count)
    for index in range(count):
        body = ft.FeetechBody(world, index)
        body.place(None, 0.125, index * official.SPACING)
        world.bodies.append(body)
    mujoco.mj_forward(world.model, world.data)
    return world


class SettingsTest(unittest.TestCase):
    def test_bad_values_are_refused(self):
        for env in ({"DUCK_SIM_FT_FIT": "xl330"}, {"DUCK_SIM_FT_VIN": "abc"},
                    {"MICRODUCK_HD1910_MASS_KG": "820"}):
            with self.assertRaises(SystemExit):
                ft.Settings.from_env(env)

    def test_defaults_match_training(self):
        text = (ft.SOFTWARE / "training/scripts/infer_policy.py").read_text()
        s = ft.Settings.from_env({})
        self.assertIn(f"HD1910_KP_FW = {s.kp}", text)
        self.assertIn("HD1910_DEFAULT_MASS_KG = 0.820", text)
        self.assertEqual(s.mass_kg, 0.820)
        self.assertIn(f"HD1910_VIN_MIN = {s.vin_min}", text)


class BodyTest(unittest.TestCase):
    def test_every_duck_weighs_the_feetech_mass(self):
        world = duck(2, MICRODUCK_HD1910_MASS_KG=0.9)
        for prefix in ("", "d1_"):
            trunk = world.model.body(prefix + "trunk_base").id
            self.assertAlmostEqual(world.model.body_subtreemass[trunk], 0.9, places=6)

    def test_servo_tracks_a_target_for_both_fits(self):
        for fit in ft.FITS:
            world = duck(DUCK_SIM_FT_FIT=fit)
            body = world.bodies[0]
            world.model.opt.gravity[:] = 0
            body.set_torque(True)
            targets = list(official.HOME_POSE)
            yaw = official.JOINT_NAMES.index("head_yaw")
            targets[yaw] = 0.4
            body.set_targets(targets)
            world.step(200)
            self.assertAlmostEqual(body.sensors()["positions"][yaw], 0.4, delta=0.08, msg=fit)

    def test_torque_never_exceeds_the_voltage_limit(self):
        world = duck()
        body = world.bodies[0]
        body.set_torque(True)
        body.set_targets([3.0] * 15)
        limit = 7.4 * 0.6237611 / 4.9101916
        for _ in range(50):
            world.step()
            self.assertLessEqual(np.abs(world.data.actuator_force).max(), limit + 1e-6)

    def test_torque_off_is_limp(self):
        world = duck()
        body = world.bodies[0]
        body.set_torque(True)
        body.set_torque(False)
        world.step(100)
        self.assertEqual(np.abs(world.data.actuator_force).max(), 0.0)
        self.assertLess(body.sensors()["trunk_z"], 0.11)

    def test_held_until_enabled(self):
        world = duck()
        world.step(200)
        self.assertAlmostEqual(world.bodies[0].sensors()["trunk_z"], 0.125, places=6)

    def test_daemon_gain_scales_servo_p(self):
        body = duck().bodies[0]
        body.set_gain(50)
        self.assertAlmostEqual(body.servos.model.actuator.kp, 5.0 * 50 / 200)

    def test_load_sags_the_battery(self):
        world = duck(DUCK_SIM_FT_SAG=0.4)
        body = world.bodies[0]
        self.assertAlmostEqual(body.slow_sensors()["volts"], 7.4)
        body.set_torque(True)
        body.set_targets([1.0] * 15)
        world.step(2)  # the rate limiter has no elapsed time on the first
        self.assertLess(body.slow_sensors()["volts"], 7.4)


if __name__ == "__main__":
    unittest.main()
