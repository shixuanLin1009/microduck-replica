"""HD1910 skill tasks: only the robot differs from the base task; hop reward maths."""

from types import SimpleNamespace

import pytest
import torch
from bam.model import load_model
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

from mjlab_microduck.actuator.feetech_bam import FeetechBamActuatorCfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_backflip_env_cfg import make_microduck_backflip_env_cfg
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import make_microduck_ball_kick_env_cfg
from mjlab_microduck.tasks.microduck_expressive_env_cfg import make_microduck_expressive_env_cfg
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import hd1910_total_mass_kg
from mjlab_microduck.tasks.microduck_hop_env_cfg import make_microduck_hop_env_cfg
from mjlab_microduck.tasks.microduck_standup_env_cfg import make_microduck_standup_env_cfg

BASES = {
    "StandUp": make_microduck_standup_env_cfg,
    "BallKickRight": lambda: make_microduck_ball_kick_env_cfg(kick_foot="right"),
    "BallKickLeft": lambda: make_microduck_ball_kick_env_cfg(kick_foot="left"),
    "Hop": make_microduck_hop_env_cfg,
    "Dance": lambda: make_microduck_expressive_env_cfg("Tremendous-V4"),
    "Backflip": make_microduck_backflip_env_cfg,
    "FrontFlip": lambda: make_microduck_backflip_env_cfg(forward=True),
}


def task_id(skill):
    return f"Mjlab-{skill}-Flat-MicroDuck-HD1910FT"


@pytest.mark.parametrize("skill", BASES)
def test_only_the_robot_differs(skill):
    assert task_id(skill) in list_tasks()
    cfg, base = load_env_cfg(task_id(skill)), BASES[skill]()
    robot = cfg.scene.entities["robot"]
    assert isinstance(robot.articulation.actuators[0], FeetechBamActuatorCfg)
    assert robot.spec_fn().compile().body_mass.sum() == pytest.approx(hd1910_total_mass_kg())
    # The shared XL330 robot must be untouched.
    assert not isinstance(
        base.scene.entities["robot"].articulation.actuators[0], FeetechBamActuatorCfg
    )
    assert {k: v.weight for k, v in cfg.rewards.items()} == {
        k: v.weight for k, v in base.rewards.items()
    }
    assert list(cfg.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert "expand_bam_friction_fields" in cfg.events


def test_runs_do_not_share_a_log_folder():
    names = [load_rl_cfg(task_id(s)).experiment_name for s in BASES]
    assert len(set(names)) == len(names)


def test_kick_foot_sides():
    y = {s: load_env_cfg(task_id(f"BallKick{s}")).events["reset_ball"].params["offset"][1]
         for s in ("Left", "Right")}
    assert y["Left"] > 0 > y["Right"]


def test_skills_use_feetechs_own_servo_fit():
    robot = load_env_cfg(task_id("Hop")).scene.entities["robot"]
    model = load_model(robot.articulation.actuators[0].json_path)
    act = model.actuator
    assert type(act).__name__ == "HD1910Actuator"
    assert (model.kt.value, model.R.value) == pytest.approx((0.5644993, 2.9664762), rel=1e-6)
    assert act.get_extra_inertia() == pytest.approx(0.00182738611)
    # Control law of Feetech's ftservo-bam: 0.163 * kp * error, clipped to +-0.97.
    act.kp, act.vin = 5.0, 7.4
    assert act.compute_control(0.1, 0.0, 0.0, 0.005) == pytest.approx(7.4 * 0.163 * 5 * 0.1)
    assert act.compute_control(9.0, 0.0, 0.0, 0.005) == pytest.approx(7.4 * 0.97)
    # The walking tasks stay on LuwuDynamics' fit.
    walk = load_env_cfg("Mjlab-Velocity-Flat-MicroDuck-HD1910").scene.entities["robot"]
    assert walk.articulation.actuators[0].json_path.endswith("/1910_m6.json")


def _hop_env(vz, air, active=True, gz=-1.0, z=0.115):
    cmd = SimpleNamespace(
        active=torch.tensor([active]), best_speed=torch.zeros(1), best_flight=torch.zeros(1),
        settled=torch.zeros(1), landing_paid=torch.zeros(1, dtype=torch.bool),
    )
    robot = SimpleNamespace(data=SimpleNamespace(
        root_link_lin_vel_w=torch.tensor([[0.0, 0.0, vz]]),
        projected_gravity_b=torch.tensor([[0.0, 0.0, gz]]),
        root_link_pos_w=torch.tensor([[0.0, 0.0, z]]),
    ))
    sensor = SimpleNamespace(data=SimpleNamespace(current_air_time=torch.tensor([air])))

    class Scene(dict):
        sensors = {"feet_ground_contact": sensor}
        terrain = SimpleNamespace(env_origins=torch.zeros(1, 3))

    return SimpleNamespace(
        scene=Scene(robot=robot), step_dt=0.02, num_envs=1, device="cpu",
        command_manager=SimpleNamespace(get_term=lambda _: cmd),
    )


def test_hop_pays_a_best_value_once():
    env = _hop_env(vz=0.5, air=[0.1, 0.3])
    # weight * reward * step_dt summed over the jump = the fraction of a full jump.
    assert mdp.hop_takeoff_speed_gain(env).item() * 0.02 == pytest.approx(0.5)
    assert mdp.hop_flight_time_gain(env).item() * 0.02 == pytest.approx(0.5)  # min of the feet
    assert mdp.hop_takeoff_speed_gain(env).item() == 0.0
    assert mdp.hop_flight_time_gain(env).item() == 0.0


@pytest.mark.parametrize("kw", [{"active": False}, {"gz": 0.0}])
def test_hop_pays_nothing_untriggered_or_tipped_over(kw):
    env = _hop_env(vz=0.5, air=[0.1, 0.1], **kw)
    assert mdp.hop_takeoff_speed_gain(env).item() == 0.0
    assert mdp.hop_flight_time_gain(env).item() == 0.0


def test_hop_one_foot_down_is_not_flight():
    assert mdp.hop_flight_time_gain(_hop_env(vz=0.0, air=[0.2, 0.0])).item() == 0.0


def _landing_payout(best_flight, gz, z=0.115, steps=40):
    env = _hop_env(vz=0.0, air=[0.0, 0.0], active=False, gz=gz, z=z)
    env.command_manager.get_term("twist").best_flight[:] = best_flight
    return [mdp.hop_landing(env).item() * 0.02 for _ in range(steps)]


def test_hop_landing_pays_once_after_settling():
    pay = _landing_payout(best_flight=0.1, gz=-1.0)
    assert sum(pay) == pytest.approx(0.5)  # half of a full 0.2 s flight, once
    assert 13 <= next(i for i, p in enumerate(pay) if p > 0) <= 15  # after 0.3 s


@pytest.mark.parametrize(
    "best_flight,gz,z", [(0.0, -1.0, 0.115), (0.1, 0.0, 0.115), (0.1, -1.0, 0.09)]
)
def test_hop_landing_needs_a_jump_and_a_robot_standing_tall(best_flight, gz, z):
    assert sum(_landing_payout(best_flight, gz, z)) == 0.0


def test_hop_takeoff_earns_no_more_than_a_crash_costs():
    cfg = make_microduck_hop_env_cfg()
    rewards = cfg.rewards
    dt = cfg.sim.mujoco.timestep * cfg.decimation
    takeoff = rewards["hop_takeoff_speed"].weight + rewards["hop_flight_time"].weight
    assert takeoff + rewards["crash"].weight * dt <= 0
    assert rewards["hop_landing"].weight > takeoff


def test_hop_idle_airborne_only_costs_when_told_to_stand():
    assert mdp.hop_idle_airborne(_hop_env(0.0, [0.1, 0.0], active=False)).item() == 0.5
    assert mdp.hop_idle_airborne(_hop_env(0.0, [0.1, 0.1], active=True)).item() == 0.0


@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_flip_direction_mirrors_the_toss(direction):
    env = SimpleNamespace(num_envs=2, device="cpu", step_dt=0.02)
    mdp.reset_backflip_launch_params(env, torch.arange(2), direction=direction)
    _, pitch, vz, w, phase = mdp.backflip_plate_kinematics(
        env._backflip_t_hold + env._backflip_t_launch / 2, env._backflip_t_hold,
        env._backflip_t_launch, env._backflip_z0, env._backflip_vz,
        env._backflip_w0 * env._backflip_dir,
    )
    # A backflip pitches the plate about -y, a front flip about +y; both go up.
    assert (torch.sign(pitch) == -direction).all() and (torch.sign(w) == -direction).all()
    assert (vz > 0).all() and (phase == mdp.BACKFLIP_PHASE_LAUNCH).all()


@pytest.mark.parametrize("direction,rate", [(1.0, -10.0), (-1.0, 10.0)])
def test_flip_counts_only_its_own_direction(direction, rate, monkeypatch):
    monkeypatch.setattr(mdp, "_sensor_any_contact", lambda *a: torch.zeros(1, dtype=torch.bool))
    env = SimpleNamespace(num_envs=1, device="cpu", step_dt=0.02, common_step_counter=1,
                          episode_length_buf=torch.full((1,), 100))
    mdp.reset_backflip_launch_params(env, torch.arange(1), hold_range=(1.0, 1.0), direction=direction)

    def asset(omega_y):
        return SimpleNamespace(data=SimpleNamespace(
            root_link_ang_vel_b=torch.tensor([[0.0, omega_y, 0.0]]),
            root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        ))

    mdp._update_backflip_accum(env, asset(rate))
    assert env._backflip_max.item() == pytest.approx(0.2)
    env.common_step_counter = 2
    mdp._update_backflip_accum(env, asset(-rate))
    assert env._backflip_max.item() == pytest.approx(0.2)
