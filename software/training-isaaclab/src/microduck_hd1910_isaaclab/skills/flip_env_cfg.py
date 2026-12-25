"""Backflip and front flip, tossed by a plate. See flip_mdp.py. For simulation, not for the real robot.

The backflip's toss is stronger than a hand's (landing at about 3.6 m/s): with a gentle toss the
HD-1910 robot does not turn far enough. Upstream's hardware limit is about 2.6 m/s.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils.configclass import configclass

from . import flip_mdp
from .base import MIRROR_LOSS_CFG, TERRAIN_SHAPE_EXPR, SkillPPORunnerCfg, iterations, set_solver
from .hop_env_cfg import NONFOOT_SHAPE_EXPR
from .pollen import ballkick_env_cfg as kick
from .pollen import mdp
from .pollen.names import (
    MICRODUCK_ALLCOLLISIONS_COLLIDER_SHAPE_EXPR,
    MICRODUCK_JOINT_NAMES,
    MICRODUCK_TRUNK_BODY_NAME,
)
from .recover_kick_env_cfg import KickEventsCfg, KickRightEnvCfg, KickSceneCfg

SERVO_CFG = SceneEntityCfg("robot", joint_names=MICRODUCK_JOINT_NAMES, preserve_order=True)
TRUNK_CFG = SceneEntityCfg("robot", body_names=[MICRODUCK_TRUNK_BODY_NAME])
PLATE_CFG = SceneEntityCfg("plate")

STAND_Z = 0.115
PLATE_HALF_THICKNESS = 0.01
PLATE_Z0 = PLATE_HALF_THICKNESS  # the still plate rests on the floor
STAND_ON_PLATE_Z = PLATE_Z0 + PLATE_HALF_THICKNESS + STAND_Z

HOLD_RANGE = (1.0, 5.0)
LAUNCH_RANGE = (0.22, 0.26)
BACK_VZ_RANGE, BACK_W0_RANGE = (2.6, 3.0), (7.0, 9.0)
FRONT_VZ_RANGE, FRONT_W0_RANGE = (2.2, 2.6), (5.0, 6.0)

LAUNCH_FLOOR = 0.3
"""Share of the flip's pay left after a collapsed launch; lowered to 0.05 once the robot can stand."""

FOOT_SHAPE_EXPR = (
    "{ENV_REGEX_NS}/Robot/Geometry/trunk_base/(.*/)?(left_foot_collision|right_foot_collision)/[^/]*"
)


def _ground_sensor(shape_expr: str) -> ContactSensorCfg:
    return ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base",
        sensor_shape_prim_expr=[shape_expr],
        filter_shape_prim_expr=[TERRAIN_SHAPE_EXPR],
    )


@configclass
class FlipSceneCfg(KickSceneCfg):
    ball = None
    support_foot_ground_contact = None
    # Heavy, so that the robot pushing off does not disturb the prescribed motion within a step.
    plate = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        spawn=sim_utils.CuboidCfg(
            size=(0.18, 0.18, 2.0 * PLATE_HALF_THICKNESS),
            rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg()],
            collision_props=[sim_utils.UsdPhysicsCollisionCfg()],
            mass_props=[sim_utils.MassCfg(mass=50.0)],
            physics_material=UsdPhysicsRigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.5, restitution=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.35, 0.4)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, PLATE_Z0)),
    )
    feet_ground_contact = _ground_sensor(FOOT_SHAPE_EXPR)
    nonfoot_ground_contact = _ground_sensor(NONFOOT_SHAPE_EXPR)
    robot_ground_contact = _ground_sensor(MICRODUCK_ALLCOLLISIONS_COLLIDER_SHAPE_EXPR)


@configclass
class FlipObservationsCfg(kick.ObservationsCfg):
    """The policy never sees the plate: on the robot nothing senses the hands either."""

    @configclass
    class CriticCfg(kick.ObservationsCfg.CriticCfg):
        ball_position = None
        ball_velocity = None
        plate_position = ObsTerm(func=flip_mdp.plate_pos, params={"asset_cfg": PLATE_CFG})
        plate_velocity = ObsTerm(func=flip_mdp.plate_vel, params={"asset_cfg": PLATE_CFG})
        phase = ObsTerm(func=flip_mdp.phase_obs)
        hold_remaining = ObsTerm(func=flip_mdp.hold_remaining)

    critic: CriticCfg = CriticCfg()


@configclass
class FlipEventsCfg(KickEventsCfg):
    """Order matters: the toss is drawn, then the robot is lifted onto the plate, then the plate moves."""

    # Small scatter and almost no yaw: the plate is 18 cm wide and pitches about the world y axis.
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.01, 0.01),
                "y": (-0.01, 0.01),
                "roll": (-0.02, 0.02),
                "pitch": (-0.02, 0.02),
                "yaw": (-0.05, 0.05),
            },
            "velocity_range": {},
        },
    )
    set_ground_state = None
    reset_ball = None
    push_robot = None

    draw_toss = EventTerm(
        func=flip_mdp.reset_flip,
        mode="reset",
        params={
            "hold_range": HOLD_RANGE,
            "launch_range": LAUNCH_RANGE,
            "vz_range": BACK_VZ_RANGE,
            "w0_range": BACK_W0_RANGE,
            "direction": 1.0,
        },
    )
    robot_on_plate = EventTerm(
        func=flip_mdp.reset_robot_on_plate, mode="reset", params={"height": STAND_ON_PLATE_Z}
    )
    plate_at_start = EventTerm(func=flip_mdp.move_plate, mode="reset", params={"z0": PLATE_Z0, "at_start": True})
    # An interval of zero runs the term on every control step.
    plate = EventTerm(
        func=flip_mdp.move_plate,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=True,
        params={"z0": PLATE_Z0},
    )


_LAUNCH = {"stand_on_plate_z": STAND_ON_PLATE_Z, "launch_floor": LAUNCH_FLOOR}


@configclass
class FlipRewardsCfg:
    # One full turn pays 8 in total, a perfect touchdown 4, standing after it up to
    # 4 * 1.4 s = 5.6 plus 4 per second for standing straight again, the wait 3 per second.
    flip_progress = RewTerm(func=flip_mdp.flip_progress, weight=8.0, params=_LAUNCH)
    touchdown = RewTerm(func=flip_mdp.flip_touchdown, weight=4.0, params=_LAUNCH)
    landing = RewTerm(func=flip_mdp.flip_landing, weight=4.0, params={**_LAUNCH, "stand_z": STAND_Z})
    recovery = RewTerm(
        func=flip_mdp.flip_recovery,
        weight=4.0,
        params={**_LAUNCH, "asset_cfg": SERVO_CFG, "stand_z": STAND_Z},
    )
    ready_stance = RewTerm(
        func=flip_mdp.ready_stance,
        weight=3.0,
        params={"asset_cfg": SERVO_CFG, "stand_on_plate_z": STAND_ON_PLATE_Z},
    )

    body_ang_vel = RewTerm(func=mdp.body_ang_vel_xy_l2_raw, weight=-0.002, params={"asset_cfg": TRUNK_CFG})
    angular_momentum = RewTerm(func=mdp.angular_momentum_l2_raw, weight=-0.001)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    self_collisions = RewTerm(
        func=mdp.self_collision_cost_saturable,
        weight=-0.1,
        params={"sensor_cfg": SceneEntityCfg("self_collision"), "saturate": True},
    )
    # This term is already negative, hence the positive weight.
    gentle_landing = RewTerm(func=mdp.trunk_vertical_accel_penalty, weight=0.004)
    arrival_damping = RewTerm(func=flip_mdp.arrival_damping, weight=0.0, params={"asset_cfg": TRUNK_CFG})
    joint_torque_rate_l2 = RewTerm(func=mdp.joint_torque_rate_l2, weight=0.0, params={"asset_cfg": SERVO_CFG})


@configclass
class FlipTerminationsCfg(kick.TerminationsCfg):
    fell_over = None
    hold_lost = DoneTerm(func=flip_mdp.hold_lost)


def reward_param_stages(env, env_ids, reward_name: str, param_stages) -> float:
    """Set reward parameters by training step: the last stage reached applies."""
    term = env.reward_manager.get_term_cfg(reward_name)
    index = max(i for i, stage in enumerate(param_stages) if env.common_step_counter >= stage["step"])
    term.params.update(param_stages[index]["params"])
    return float(index)


def _weights(reward_name: str, *stages: tuple[int, float]) -> CurrTerm:
    return CurrTerm(
        func=mdp.reward_weight_stages,
        params={
            "reward_name": reward_name,
            "weight_stages": [{"step": iterations(i), "weight": w} for i, w in stages],
        },
    )


def _launch_floor(reward_name: str) -> CurrTerm:
    return CurrTerm(
        func=reward_param_stages,
        params={
            "reward_name": reward_name,
            "param_stages": [
                {"step": iterations(i), "params": {"launch_floor": f}}
                for i, f in ((0, LAUNCH_FLOOR), (2000, 0.15), (4000, 0.05))
            ],
        },
    )


@configclass
class FlipCurriculumCfg(kick.CurriculumCfg):
    push_magnitude = None
    launch_floor_progress = _launch_floor("flip_progress")
    launch_floor_touchdown = _launch_floor("touchdown")
    launch_floor_recovery = _launch_floor("recovery")
    launch_floor_landing = _launch_floor("landing")
    action_rate_weight = _weights("action_rate_l2", (0, -0.05), (1500, -0.1), (3000, -0.2))
    arrival_damping_weight = _weights("arrival_damping", (0, 0.0), (2000, -0.025), (3000, -0.05))
    torque_rate_weight = _weights("joint_torque_rate_l2", (0, 0.0), (2000, -5e-4), (3000, -1e-3))
    gentle_landing_weight = _weights("gentle_landing", (0, 0.004), (1500, 0.008), (3000, 0.0125))


@configclass
class BackflipEnvCfg(KickRightEnvCfg):
    scene: FlipSceneCfg = FlipSceneCfg(num_envs=4096, env_spacing=2.0)
    observations: FlipObservationsCfg = FlipObservationsCfg()
    rewards: FlipRewardsCfg = FlipRewardsCfg()
    terminations: FlipTerminationsCfg = FlipTerminationsCfg()
    events: FlipEventsCfg = FlipEventsCfg()
    curriculum: FlipCurriculumCfg = FlipCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # Longest hold 5.0 s + launch 0.26 s + flight 0.88 s + landing window 1.4 s.
        self.episode_length_s = 7.6
        self.scene.feet_ground_contact.update_period = self.sim.dt
        self.scene.nonfoot_ground_contact.update_period = self.sim.dt
        self.scene.robot_ground_contact.update_period = self.sim.dt
        set_solver(self, nconmax=50, njmax=200)  # the plate adds contacts


@configclass
class FrontFlipEnvCfg(BackflipEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.draw_toss.params.update(vz_range=FRONT_VZ_RANGE, w0_range=FRONT_W0_RANGE, direction=-1.0)


@configclass
class BackflipPPORunnerCfg(SkillPPORunnerCfg):
    experiment_name = "microduck_hd1910ft_backflip"
    max_iterations = 6000

    def __post_init__(self):
        self.algorithm.symmetry_cfg = MIRROR_LOSS_CFG


@configclass
class FrontFlipPPORunnerCfg(BackflipPPORunnerCfg):
    experiment_name = "microduck_hd1910ft_frontflip"
