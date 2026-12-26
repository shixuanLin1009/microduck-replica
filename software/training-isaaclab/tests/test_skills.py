"""Skill tasks: configuration and reward logic. Needs Isaac Lab (skipped otherwise), no GPU or USD."""

import math
from types import SimpleNamespace

import pytest

pytest.importorskip("isaaclab_tasks.contrib.microduck.flat_env_cfg")

import torch  # noqa: E402

import microduck_hd1910_isaaclab.tasks  # noqa: E402, F401  (registers the tasks)
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

from microduck_hd1910_isaaclab import skill_tests  # noqa: E402
from microduck_hd1910_isaaclab import constants as c  # noqa: E402
from microduck_hd1910_isaaclab.skills import flip_mdp, hop_mdp, recover_mdp, tumble_mdp  # noqa: E402

SKILLS = ["StandUp", "KickRight", "KickLeft", "Hop", "Backflip", "FrontFlip", "BackTumble", "FrontTumble", "Dance"]
ENTRY = "env_cfg_entry_point"


def _load(skill, entry=ENTRY):
    return load_cfg_from_registry(f"Replica-{skill}-Flat-MicroDuck-HD1910FT", entry)


@pytest.mark.parametrize("skill", SKILLS)
def test_every_skill_uses_the_feetech_robot_and_the_walking_interface(skill):
    cfg = _load(skill)
    walk = load_cfg_from_registry("Replica-Velocity-Flat-MicroDuck-HD1910FT", ENTRY)
    servo, reference = cfg.scene.robot.actuators["servos"], walk.scene.robot.default.actuators["servos"]
    assert servo.motor.kt == c.FT_KT and servo.motor.resistance == c.FT_RESISTANCE
    assert servo.armature == c.FT_ARMATURE
    for name in ("kp_fw", "vin_range", "vin_drop_gain_range", "vin_min", "min_delay", "max_delay"):
        assert getattr(servo, name) == getattr(reference, name), name
    assert cfg.events.mass_inertia.params["target_mass_kg"] == c.total_mass_kg()
    assert cfg.events.mass_inertia.params["asset_cfg"].body_names == [".*"]
    assert cfg.sim.dt * cfg.decimation == pytest.approx(0.02)
    for physics in (cfg.sim.physics.default, cfg.sim.physics.newton_mjwarp):
        assert (physics.solver_cfg.iterations, physics.solver_cfg.ls_iterations) == (100, 50)
    assert list(vars(cfg.actions)) == list(vars(walk.actions))


def test_every_skill_has_a_test_that_fits_its_task():
    """The workbench and skill_eval.py use these entries; ``prepare`` names settings of the task."""
    assert set(SKILLS) == set(skill_tests.SKILLS)
    for skill, test in skill_tests.SKILLS.items():
        assert test["title"] and test["seconds"] > 0.0
        for repeat in (False, True):
            test.get("prepare", lambda cfg, repeat: None)(_load(skill), repeat)


def test_solver_changes_reach_the_default_preset():
    flip, dance = _load("Backflip").sim.physics.default, _load("Dance").sim.physics.default
    assert (flip.solver_cfg.nconmax, flip.solver_cfg.njmax) == (50, 200)
    assert (dance.solver_cfg.cone, dance.solver_cfg.impratio) == ("elliptic", 10.0)


def test_experiment_names_are_distinct():
    names = [_load(s, "rsl_rl_cfg_entry_point").experiment_name for s in SKILLS]
    assert len(set(names)) == len(SKILLS)


def test_the_left_kick_mirrors_the_right_one():
    right, left = _load("KickRight"), _load("KickLeft")
    assert "right" in str(vars(left.scene.support_foot_ground_contact))
    assert "left" in str(vars(right.scene.support_foot_ground_contact))


def test_the_front_flip_turns_the_other_way():
    assert _load("Backflip").events.draw_toss.params["direction"] == 1.0
    assert _load("FrontFlip").events.draw_toss.params["direction"] == -1.0


def test_plate_motion():
    t = torch.tensor([0.5, 1.0, 1.2, 1.3])
    z, pitch, vz, w, phase = flip_mdp.plate_motion(
        t, torch.full((4,), 1.0), torch.full((4,), 0.2), 0.1, torch.full((4,), 3.0), torch.full((4,), 8.0)
    )
    assert phase.tolist() == [flip_mdp.HOLD, flip_mdp.LAUNCH, flip_mdp.LAUNCH, flip_mdp.GONE]
    assert z[:3].tolist() == pytest.approx([0.1, 0.1, 0.4]) and z[3] == flip_mdp.GONE_POS[2]
    assert vz.tolist() == pytest.approx([0.0, 0.0, 3.0, 0.0])
    assert w.tolist() == pytest.approx([0.0, 0.0, -8.0, 0.0])
    assert pitch[2] == pytest.approx(-0.8)


# Reward logic, on a stand-in for the environment ----------------------------------------------


def _wrap(value):
    return SimpleNamespace(torch=torch.as_tensor(value, dtype=torch.float32))


@pytest.fixture
def env(monkeypatch):
    """One robot that stands. ``ground`` and ``air`` replace the contact sensors."""
    data = SimpleNamespace(
        root_link_pos_w=_wrap([[0.0, 0.0, 0.115]]),
        root_link_quat_w=_wrap([[0.0, 0.0, 0.0, 1.0]]),
        root_link_lin_vel_w=_wrap([[0.0, 0.0, 0.0]]),
        root_link_ang_vel_b=_wrap([[0.0, 0.0, 0.0]]),
        projected_gravity_b=_wrap([[0.0, 0.0, -1.0]]),
    )

    class Scene(dict):
        env_origins = torch.zeros(1, 3)

    command = SimpleNamespace(
        active=torch.tensor([True]),
        best_speed=torch.zeros(1),
        best_flight=torch.zeros(1),
        settled=torch.zeros(1),
        landing_paid=torch.tensor([False]),
        time=torch.zeros(1),
        delay=torch.zeros(1),
    )
    fake = SimpleNamespace(
        num_envs=1, device="cpu", step_dt=0.02, common_step_counter=0,
        episode_length_buf=torch.zeros(1, dtype=torch.long),
        scene=Scene(robot=SimpleNamespace(data=data)),
        command_manager=SimpleNamespace(get_term=lambda name: command),
        data=data, command=command, ground=False, head_down=False, air=0.0,
    )
    for module in (flip_mdp, tumble_mdp):
        monkeypatch.setattr(module, "touches_ground", lambda e, sensor: torch.tensor([e.head_down if "nonfoot" in sensor else e.ground]))
    monkeypatch.setattr(hop_mdp, "_air_time", lambda e, cfg: torch.full((1, 2), e.air))
    return fake


def _spin(env, seconds, rate):
    env.data.root_link_ang_vel_b = _wrap([[0.0, rate, 0.0]])
    paid = 0.0
    for _ in range(round(seconds / env.step_dt)):
        env.common_step_counter += 1
        env.episode_length_buf += 1
        paid += flip_mdp.flip_progress(env, 0.115, launch_floor=1.0).item() * env.step_dt
    return paid


def test_rocking_on_the_plate_does_not_count_as_a_flip(env):
    flip_mdp.flip_state(env).hold_s[:] = 1.0
    assert _spin(env, 0.8, -10.0) == 0.0


@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_a_full_turn_after_the_toss_pays_one_in_the_wanted_direction_only(env, direction):
    s = flip_mdp.flip_state(env)
    s.hold_s[:], s.direction = 0.0, direction
    assert _spin(env, 0.4, 10.0 * direction) == 0.0
    assert _spin(env, 1.0, -10.0 * direction) == pytest.approx(1.0, abs=0.01)
    assert _spin(env, 0.5, -10.0 * direction) == pytest.approx(0.0, abs=1e-5)  # no pay for a second turn


def _touch_down(env, tilt, spin, turned=2.0 * math.pi):
    s = flip_mdp.flip_state(env)
    s.hold_s[:], s.best_turned[:], env.ground = 0.0, turned, True
    env.episode_length_buf[:] = 50
    env.data.projected_gravity_b = _wrap([[math.sin(tilt), 0.0, -math.cos(tilt)]])
    env.data.root_link_ang_vel_b = _wrap([[0.0, spin, 0.0]])
    paid = 0.0
    for _ in range(20):
        env.common_step_counter += 1
        paid += flip_mdp.flip_touchdown(env, 0.115, launch_floor=1.0).item() * env.step_dt
    return paid


def test_touchdown_pays_once_for_an_upright_arrival_after_a_full_turn(env):
    assert _touch_down(env, 0.0, 0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("tilt,spin,turned,most", [(0.84, 0.0, 6.28, 0.1), (0.0, 12.0, 6.28, 0.15), (0.0, 0.0, 3.0, 0.0)])
def test_touchdown_pays_little_when_tilted_spinning_or_not_turned(env, tilt, spin, turned, most):
    assert _touch_down(env, tilt, spin, turned) <= most


def test_recovery_prefers_standing_straight_to_leaning(env, monkeypatch):
    monkeypatch.setattr(flip_mdp, "joint_offset", lambda e, cfg: torch.zeros(1, 14))

    def pay():
        return flip_mdp.flip_recovery(env, None, 0.115, 0.115, launch_floor=1.0).item()

    _touch_down(env, 0.0, 0.0)
    straight = pay()
    env.data.projected_gravity_b = _wrap([[math.sin(0.49), 0.0, -math.cos(0.49)]])
    assert straight == pytest.approx(1.0, abs=0.02) and pay() < 0.3 * straight
    env.data.projected_gravity_b = _wrap([[0.0, 0.0, -1.0]])
    env.head_down = True
    assert pay() == 0.0
    env.head_down = False
    flip_mdp.flip_state(env).best_turned[:] = 3.0
    assert pay() == 0.0


def test_rolling_on_the_ground_does_not_count_as_a_flip(env):
    flip_mdp.flip_state(env).hold_s[:] = 0.0
    env.ground = True
    assert _spin(env, 0.5, -10.0) == 0.0


@pytest.mark.parametrize("cos,ground,step,lost", [(1.0, False, 0, False), (0.0, False, 0, True),
                                                  (1.0, True, 0, True), (0.0, True, 100, False)])
def test_hold_lost_ends_only_a_failed_hold(env, cos, ground, step, lost):
    env.data.projected_gravity_b = _wrap([[math.sqrt(1.0 - cos**2), 0.0, -cos]])
    env.ground, env.episode_length_buf[:] = ground, step
    assert bool(flip_mdp.hold_lost(env)[0]) is lost


def _tumble(env, seconds, rate):
    """Pay for turning, and the part of it for turning in the air."""
    env.data.root_link_ang_vel_b = _wrap([[0.0, rate, 0.0]])
    total = air = 0.0
    for _ in range(round(seconds / env.step_dt)):
        env.common_step_counter += 1
        total += tumble_mdp.tumble_progress(env).item() * env.step_dt
        air += tumble_mdp.tumble_air_progress(env).item() * env.step_dt
    return total, air


@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_a_tumble_pays_one_turn_and_extra_in_the_air(env, direction):
    tumble_mdp.tumble_state(env).direction = direction
    env.ground = True
    assert _tumble(env, 0.1, 10.0 * direction) == (0.0, 0.0)
    assert _tumble(env, 0.1 + math.pi / 10.0, -10.0 * direction) == pytest.approx((0.5, 0.0), abs=0.02)
    env.ground = False
    assert _tumble(env, 1.0, -10.0 * direction) == pytest.approx((0.5, 0.5), abs=0.02)


def test_turning_without_the_command_does_not_count(env):
    env.command.delay[:] = 1.0
    assert _tumble(env, 1.0, -10.0) == (0.0, 0.0)


def test_turning_over_the_shoulder_does_not_count(env):
    env.data.root_link_quat_w = _wrap([[math.sin(0.5), 0.0, 0.0, math.cos(0.5)]])  # 57 degrees of roll
    assert _tumble(env, 1.0, -10.0) == (0.0, 0.0)
    assert bool(tumble_mdp.over_the_shoulder(env, 45.0)[0]) and not bool(tumble_mdp.over_the_shoulder(env, 60.0)[0])


def test_getting_up_pays_the_way_from_the_back_to_the_front_once(env):
    recover_mdp.reset_turn_to_front(env, None)
    paid = 0.0
    for gx in (-1.0, -0.5, 0.0, -1.0, 0.5, 1.0, 0.0, 1.0):
        env.data.projected_gravity_b = _wrap([[gx, 0.0, 0.0]])
        paid += recover_mdp.turn_to_front(env).item() * env.step_dt
    assert paid == pytest.approx(1.0)


def test_standing_pays_only_after_the_tumble_and_only_on_the_feet(env, monkeypatch):
    monkeypatch.setattr(tumble_mdp, "joint_offset", lambda e, cfg: torch.zeros(1, 14))
    s, env.ground = tumble_mdp.tumble_state(env), True

    def pay():
        return tumble_mdp.tumble_stand(env, None, 0.115).item()

    assert pay() == 0.0
    s.best[:] = 2.0 * math.pi
    assert pay() == pytest.approx(1.0)
    env.head_down = True
    assert pay() == pytest.approx(0.2)
    env.head_down, s.lean[:] = False, 1.0  # over the shoulder
    assert pay() < 0.45
    s.best[:], env.command.delay[:] = 0.0, 1.0  # not asked to turn yet
    assert pay() == pytest.approx(1.0)


def _land(env, flight, z=0.115, cos=1.0):
    env.command.best_flight[:] = flight
    env.data.root_link_pos_w = _wrap([[0.0, 0.0, z]])
    env.data.projected_gravity_b = _wrap([[math.sqrt(1.0 - cos**2), 0.0, -cos]])
    return sum(hop_mdp.hop_landing(env, "base_velocity", None).item() * env.step_dt for _ in range(50))


def test_a_landed_jump_pays_once_in_proportion_to_the_flight(env):
    assert _land(env, 0.1) == pytest.approx(0.5)


@pytest.mark.parametrize("flight,z,cos", [(0.0, 0.115, 1.0), (0.1, 0.09, 1.0), (0.1, 0.115, 0.5)])
def test_no_landing_pay_without_a_jump_or_when_crouched_or_tilted(env, flight, z, cos):
    assert _land(env, flight, z, cos) == 0.0


@pytest.mark.parametrize(
    "name", ["pose_stand_legs", "height_stand", "height_stand_sharp", "upright_sharp", "standing_composite", "body_pose_tracking"]
)
def test_the_get_up_task_pays_little_for_standing_on_the_head(name, monkeypatch):
    from microduck_hd1910_isaaclab.skills import recover_mdp

    term = getattr(_load("StandUp").rewards, name)
    on_body = SimpleNamespace(value=False)
    monkeypatch.setattr(recover_mdp, "touches_ground", lambda e, sensor: torch.tensor([on_body.value]))
    monkeypatch.setattr(recover_mdp.mdp, term.func.__name__, lambda *a, **k: torch.ones(1))
    assert term.func(None, **term.params).item() == pytest.approx(1.0)
    on_body.value = True
    assert term.func(None, **term.params).item() == pytest.approx(0.2)
