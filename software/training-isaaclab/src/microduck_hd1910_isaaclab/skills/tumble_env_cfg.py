"""Back and front tumble: over and back onto the feet without a toss. See tumble_mdp.py."""

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass

from . import tumble_mdp
from .base import MIRROR_LOSS_CFG, NONFOOT_SHAPE_EXPR, SkillPPORunnerCfg, ground_sensor, iterations, set_solver
from .flip_env_cfg import FOOT_SHAPE_EXPR, SERVO_CFG, STAND_Z, TRUNK_CFG, _weights
from .pollen import ballkick_env_cfg as kick
from .pollen import mdp
from .pollen.names import MICRODUCK_ALLCOLLISIONS_COLLIDER_SHAPE_EXPR
from .recover_kick_env_cfg import KickEventsCfg, KickRightEnvCfg, KickSceneCfg

TUCK = {
    "left_hip_pitch": -1.15,
    "left_knee": 1.25,
    "left_ankle": 1.05,
    "neck_pitch": -1.0,
    "head_pitch": 1.0,
    "right_hip_pitch": 1.15,
    "right_knee": -1.25,
    "right_ankle": -1.05,
}
"""Legs folded and chin tucked, from the original roulade."""


@configclass
class TumbleSceneCfg(KickSceneCfg):
    ball = None
    support_foot_ground_contact = None
    feet_ground_contact = ground_sensor(FOOT_SHAPE_EXPR)
    nonfoot_ground_contact = ground_sensor(NONFOOT_SHAPE_EXPR)
    robot_ground_contact = ground_sensor(MICRODUCK_ALLCOLLISIONS_COLLIDER_SHAPE_EXPR)


@configclass
class TumbleCommandsCfg:
    base_velocity = tumble_mdp.TumbleCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),  # the command runs its own clock
        heading_command=False,
        debug_vis=False,
        ranges=tumble_mdp.TumbleCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0), heading=None
        ),
    )


@configclass
class TumbleObservationsCfg(kick.ObservationsCfg):
    @configclass
    class CriticCfg(kick.ObservationsCfg.CriticCfg):
        ball_position = None
        ball_velocity = None
        turned = ObsTerm(func=tumble_mdp.turned_obs)

    critic: CriticCfg = CriticCfg()


@configclass
class TumbleEventsCfg(KickEventsCfg):
    reset_ball = None
    push_robot = None
    # Last of the reset events: it overwrites the standing pose of the robots that start midway.
    start_tumble = EventTerm(
        func=tumble_mdp.reset_tumble,
        mode="reset",
        params={
            "direction": 1.0,
            "midway_prob": 0.5,
            "angle_range": (math.radians(50.0), math.radians(340.0)),
            "height_range": (0.05, 0.10),
            "spin_range": (0.0, 5.0),
            "tuck": TUCK,
            "joint_noise": 0.08,
        },
    )


@configclass
class TumbleRewardsCfg:
    # A full turn pays 8 in total and up to 4 more in the air; standing after it about 9 per second.
    progress = RewTerm(func=tumble_mdp.tumble_progress, weight=8.0)
    air_progress = RewTerm(func=tumble_mdp.tumble_air_progress, weight=4.0)
    stand = RewTerm(func=tumble_mdp.tumble_stand, weight=6.0, params={"asset_cfg": SERVO_CFG, "stand_z": STAND_Z})
    upright = RewTerm(func=tumble_mdp.tumble_upright, weight=1.5)
    height = RewTerm(func=tumble_mdp.tumble_height, weight=1.5, params={"stand_z": STAND_Z})
    rise = RewTerm(func=tumble_mdp.tumble_rise, weight=1.0, params={"stand_z": STAND_Z})
    shortfall = RewTerm(func=tumble_mdp.tumble_shortfall, weight=-1.5, params={"stand_z": STAND_Z})
    out_of_plane = RewTerm(func=tumble_mdp.out_of_plane, weight=-4.0)

    body_ang_vel = RewTerm(func=mdp.body_ang_vel_xy_l2_raw, weight=-0.002, params={"asset_cfg": TRUNK_CFG})
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    self_collisions = RewTerm(
        func=mdp.self_collision_cost_saturable,
        weight=-0.1,
        params={"sensor_cfg": SceneEntityCfg("self_collision"), "saturate": True},
    )
    # This term is already negative, hence the positive weight.
    gentle_landing = RewTerm(func=mdp.trunk_vertical_accel_penalty, weight=0.002)
    joint_torque_rate_l2 = RewTerm(func=mdp.joint_torque_rate_l2, weight=0.0, params={"asset_cfg": SERVO_CFG})


@configclass
class TumbleTerminationsCfg(kick.TerminationsCfg):
    fell_over = None
    over_the_shoulder = DoneTerm(func=tumble_mdp.over_the_shoulder, params={"max_tilt_deg": 45.0})


@configclass
class TumbleCurriculumCfg(kick.CurriculumCfg):
    push_magnitude = None
    midway_starts = CurrTerm(
        func=mdp.event_param_stages,
        params={
            "event_name": "start_tumble",
            "param_stages": [
                {"step": iterations(i), "params": {"midway_prob": p}} for i, p in ((0, 0.5), (1500, 0.3), (2500, 0.15))
            ],
        },
    )
    action_rate_weight = _weights("action_rate_l2", (0, -0.05), (2000, -0.1), (3000, -0.2))
    torque_rate_weight = _weights("joint_torque_rate_l2", (0, 0.0), (2500, -5e-4), (3000, -1e-3))
    gentle_landing_weight = _weights("gentle_landing", (0, 0.002), (2500, 0.004), (3000, 0.008))


@configclass
class BackTumbleEnvCfg(KickRightEnvCfg):
    scene: TumbleSceneCfg = TumbleSceneCfg(num_envs=4096, env_spacing=2.0)
    observations: TumbleObservationsCfg = TumbleObservationsCfg()
    commands: TumbleCommandsCfg = TumbleCommandsCfg()
    rewards: TumbleRewardsCfg = TumbleRewardsCfg()
    terminations: TumbleTerminationsCfg = TumbleTerminationsCfg()
    events: TumbleEventsCfg = TumbleEventsCfg()
    curriculum: TumbleCurriculumCfg = TumbleCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 6.0
        for sensor in ("feet_ground_contact", "nonfoot_ground_contact", "robot_ground_contact"):
            getattr(self.scene, sensor).update_period = self.sim.dt
        set_solver(self, nconmax=50, njmax=200)  # a tucked robot on its back has many contacts


@configclass
class FrontTumbleEnvCfg(BackTumbleEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.start_tumble.params["direction"] = -1.0


@configclass
class BackTumblePPORunnerCfg(SkillPPORunnerCfg):
    experiment_name = "microduck_hd1910ft_back_tumble"
    max_iterations = 4000

    def __post_init__(self):
        self.algorithm.symmetry_cfg = MIRROR_LOSS_CFG


@configclass
class FrontTumblePPORunnerCfg(BackTumblePPORunnerCfg):
    experiment_name = "microduck_hd1910ft_front_tumble"
