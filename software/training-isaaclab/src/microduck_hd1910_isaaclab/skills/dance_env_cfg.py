"""Dance: 18 s to the music with both feet planted. See dance_mdp.py and dance_motion.py."""

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass

from . import dance_mdp
from .base import TERRAIN_SHAPE_EXPR, SkillPPORunnerCfg, iterations, set_solver
from .dance_motion import PERIOD_S, peak_rate
from .flip_env_cfg import FOOT_SHAPE_EXPR
from .pollen import ballkick_env_cfg as kick
from .pollen import mdp
from .pollen.names import (
    MICRODUCK_FOOT_BODY_NAMES,
    MICRODUCK_HEAD_JOINT_NAMES,
    MICRODUCK_JOINT_NAMES,
    MICRODUCK_LEG_JOINT_NAMES,
    MICRODUCK_TRUNK_BODY_NAME,
)
from .recover_kick_env_cfg import KickEventsCfg, KickRightEnvCfg, KickSceneCfg

SERVO_CFG = SceneEntityCfg("robot", joint_names=MICRODUCK_JOINT_NAMES, preserve_order=True)
LEG_CFG = SceneEntityCfg("robot", joint_names=MICRODUCK_LEG_JOINT_NAMES, preserve_order=True)
HEAD_CFG = SceneEntityCfg("robot", joint_names=MICRODUCK_HEAD_JOINT_NAMES, preserve_order=True)
FOOT_CFG = SceneEntityCfg("robot", body_names=MICRODUCK_FOOT_BODY_NAMES, preserve_order=True)
TRUNK_CFG = SceneEntityCfg("robot", body_names=[MICRODUCK_TRUNK_BODY_NAME])
_BODY = {"foot_cfg": FOOT_CFG, "head_cfg": HEAD_CFG}

HIP_ROLL_LIMIT = 0.52
"""The dance leans further than the +-0.384 rad of the exported model; the real joint allows it [rad]."""

HEAD_SHAPE_EXPR = (
    "{ENV_REGEX_NS}/Robot/Geometry/trunk_base/(.*/)?(top_head_shell_1|jaw_1|bottom_head_shell_1)/[^/]*"
)

# Joint limits of the model [rad], with the wider hip roll. Targets are clipped 0.1 rad beyond them.
_JOINT_LIMITS = {
    "left_hip_yaw": (-0.4363, 0.5236),
    "right_hip_yaw": (-0.5236, 0.4363),
    ".*_hip_roll": (-HIP_ROLL_LIMIT, HIP_ROLL_LIMIT),
    ".*_(hip_pitch|knee|ankle)": (-math.pi / 2, math.pi / 2),
    "neck_pitch": (-math.pi / 2, 1.0472),
    "head_pitch": (-math.pi / 2, math.pi / 2),
    "head_yaw": (-2.9671, 2.9671),
    "head_roll": (-0.4363, 0.4363),
}
TARGET_CLIP = {name: (lo - 0.1, hi + 0.1) for name, (lo, hi) in _JOINT_LIMITS.items()}


@configclass
class DanceSceneCfg(KickSceneCfg):
    ball = None
    support_foot_ground_contact = None
    feet_ground_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base",
        sensor_shape_prim_expr=[FOOT_SHAPE_EXPR],
        filter_shape_prim_expr=[TERRAIN_SHAPE_EXPR],
    )
    head_impact_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base",
        sensor_shape_prim_expr=[HEAD_SHAPE_EXPR],
        filter_shape_prim_expr=[TERRAIN_SHAPE_EXPR],
    )


@configclass
class DanceCommandsCfg:
    base_velocity = mdp.GroundPickPhaseCommandCfg(
        asset_name="robot",
        resampling_time_range=(PERIOD_S, PERIOD_S),
        heading_command=False,
        debug_vis=False,
        period=PERIOD_S,
        randomize_phase=False,
        ranges=mdp.GroundPickPhaseCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0), heading=None
        ),
    )


@configclass
class DanceObservationsCfg(kick.ObservationsCfg):
    @configclass
    class CriticCfg(kick.ObservationsCfg.CriticCfg):
        ball_position = None
        ball_velocity = None
        reference = ObsTerm(func=dance_mdp.reference_obs)
        error = ObsTerm(func=dance_mdp.error_obs, params=_BODY)
        feet_offset = ObsTerm(func=dance_mdp.feet_offset_obs, params=_BODY)

    critic: CriticCfg = CriticCfg()


@configclass
class DanceEventsCfg(KickEventsCfg):
    reset_ball = None
    hip_roll_limit = EventTerm(
        func=dance_mdp.set_joint_limits,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["left_hip_roll", "right_hip_roll"]),
            "limit": HIP_ROLL_LIMIT,
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.08, 0.08), "velocity_range": (0.0, 0.0)},
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(3.0, 6.0),
        params={"velocity_range": {"x": (-0.15, 0.15), "y": (-0.15, 0.15)}},
    )

    def __post_init__(self):
        self.foot_friction.params.update(static_friction_range=(1.0, 2.0), dynamic_friction_range=(1.0, 2.0))


def _track(channels: tuple[str, ...], weight: float, std: float) -> RewTerm:
    return RewTerm(func=dance_mdp.track, weight=weight, params={"channels": channels, "std": std, **_BODY})


def _track_rate(channel: str, min_std: float) -> RewTerm:
    std = max(0.35 * peak_rate(channel), min_std)
    return RewTerm(func=dance_mdp.track_rate, weight=3.0, params={"channel": channel, "std": std, **_BODY})


def _deviation(channels: tuple[str, ...], weight: float, free: float) -> RewTerm:
    return RewTerm(func=dance_mdp.deviation, weight=weight, params={"channels": channels, "free": free, **_BODY})


_HEAD = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")


@configclass
class DanceRewardsCfg:
    track_roll = _track(("roll",), 4.0, 0.04)
    track_pitch = _track(("pitch",), 4.0, 0.05)
    track_yaw = _track(("yaw",), 4.8, 0.08)
    track_height = _track(("dz",), 3.2, 0.004)
    track_head = _track(_HEAD, 3.0, 0.12)
    track_trunk_wide = _track(("roll", "pitch", "yaw"), 1.5, 0.15)
    track_height_wide = _track(("dz",), 1.0, 0.012)
    track_head_wide = _track(_HEAD, 1.5, 0.4)
    track_roll_rate = _track_rate("roll", 0.15)
    track_pitch_rate = _track_rate("pitch", 0.15)
    track_yaw_rate = _track_rate("yaw", 0.15)
    track_height_rate = _track_rate("dz", 0.01)

    neck_dev = _deviation(("neck_pitch",), -5.0, 0.3)
    head_dev = _deviation(("head_pitch", "head_yaw"), -5.0, 0.25)
    head_roll_dev = _deviation(("head_roll",), -5.0, 0.15)
    trunk_roll_dev = _deviation(("roll",), -10.0, 0.05)
    # The original leaves the pitch out. The first policy then did not lean at all: 19.5 degrees off, the
    # same as standing still.
    trunk_pitch_dev = _deviation(("pitch",), -10.0, 0.05)
    trunk_yaw_dev = _deviation(("yaw",), -10.0, 0.05)

    settle_legs = RewTerm(func=dance_mdp.settle_pose, weight=4.0, params={"asset_cfg": LEG_CFG})
    settle_legs_dev = RewTerm(func=dance_mdp.settle_pose_deviation, weight=-4.0, params={"asset_cfg": LEG_CFG})
    settle_still = RewTerm(func=dance_mdp.settle_still, weight=-0.05, params={"asset_cfg": SERVO_CFG})

    feet_drift = RewTerm(func=dance_mdp.feet_drift, weight=-40.0, params=_BODY)
    feet_lift = RewTerm(func=dance_mdp.feet_lift, weight=-100.0, params=_BODY)
    foot_slip = RewTerm(func=dance_mdp.feet_slip, weight=-2.0, params=_BODY)
    feet_grounded = RewTerm(
        func=mdp.feet_grounded_reward, weight=3.0, params={"sensor_cfg": SceneEntityCfg("feet_ground_contact")}
    )
    feet_flat = RewTerm(
        func=mdp.feet_flat_penalty, weight=-2.0, params={"asset_cfg": FOOT_CFG, "normal_axis": (0.0, 1.0, 0.0)}
    )

    body_ang_vel = RewTerm(func=mdp.body_ang_vel_xy_l2_raw, weight=-0.02, params={"asset_cfg": TRUNK_CFG})
    angular_momentum = RewTerm(func=mdp.angular_momentum_l2_raw, weight=-0.01)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)
    joint_limit_proximity = RewTerm(
        func=dance_mdp.joint_limit_proximity, weight=-2.0, params={"asset_cfg": SERVO_CFG, "margin": 0.05}
    )
    action_overrun = RewTerm(func=dance_mdp.action_overrun, weight=-10.0, params={"asset_cfg": SERVO_CFG})
    joint_overspeed = RewTerm(
        func=dance_mdp.joint_overspeed, weight=-0.15, params={"asset_cfg": SERVO_CFG, "threshold": 7.0}
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.5)
    neck_action_rate_l2 = RewTerm(
        func=mdp.joint_action_rate_l2, weight=-1.0, params={"action_name": "joint_pos", "asset_cfg": HEAD_CFG}
    )
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-0.005, params={"asset_cfg": SERVO_CFG})
    self_collisions = RewTerm(
        func=mdp.self_collision_cost_saturable,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("self_collision"), "saturate": True},
    )
    head_impact = RewTerm(
        func=mdp.body_impact_cost,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("head_impact_contact"), "threshold": 1.0},
    )


@configclass
class DanceTerminationsCfg(kick.TerminationsCfg):
    fell_over = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(60.0)})


@configclass
class DanceCurriculumCfg(kick.CurriculumCfg):
    push_magnitude = None
    action_rate_weight = CurrTerm(
        func=mdp.reward_weight_stages,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": iterations(0), "weight": -0.5},
                {"step": iterations(500), "weight": -1.0},
                {"step": iterations(1000), "weight": -1.5},
            ],
        },
    )


@configclass
class DanceEnvCfg(KickRightEnvCfg):
    scene: DanceSceneCfg = DanceSceneCfg(num_envs=4096, env_spacing=2.0)
    observations: DanceObservationsCfg = DanceObservationsCfg()
    commands: DanceCommandsCfg = DanceCommandsCfg()
    rewards: DanceRewardsCfg = DanceRewardsCfg()
    terminations: DanceTerminationsCfg = DanceTerminationsCfg()
    events: DanceEventsCfg = DanceEventsCfg()
    curriculum: DanceCurriculumCfg = DanceCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = PERIOD_S
        self.actions.joint_pos.clip = TARGET_CLIP
        self.scene.feet_ground_contact.update_period = self.sim.dt
        self.scene.head_impact_contact.update_period = self.sim.dt
        # Feet stay planted while the trunk throws itself around: stiffer friction cone.
        set_solver(self, cone="elliptic", impratio=10.0)


@configclass
class DancePPORunnerCfg(SkillPPORunnerCfg):
    experiment_name = "microduck_hd1910ft_dance"
    max_iterations = 7000
