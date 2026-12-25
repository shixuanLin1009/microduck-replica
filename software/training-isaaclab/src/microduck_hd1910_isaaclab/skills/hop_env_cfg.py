"""Hop: the ball-kick recipe without the ball. See hop_mdp.py for the idea."""

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass

from . import hop_mdp
from .base import CONTROL_DT, TERRAIN_SHAPE_EXPR, SkillPPORunnerCfg, iterations
from .pollen import ballkick_env_cfg as kick
from .pollen import mdp
from .pollen.names import (
    MICRODUCK_ALLCOLLISIONS_COLLIDER_XFORMS,
    MICRODUCK_FOOT_BODY_NAMES,
    MICRODUCK_JOINT_NAMES,
)
from .recover_kick_env_cfg import KickEventsCfg, KickRightEnvCfg, KickSceneCfg

FEET_CFG = SceneEntityCfg("contact_forces", body_names=MICRODUCK_FOOT_BODY_NAMES, preserve_order=True)
SERVO_CFG = SceneEntityCfg("robot", joint_names=MICRODUCK_JOINT_NAMES, preserve_order=True)
_COMMAND = {"command_name": "base_velocity"}

# The standing rewards pay about 6 per second. One saturated jump pays 5 + 5 for leaving the ground
# and 50 for the landing; a crash costs 10, so only a landed jump is worth it.
CRASH_COST = 10.0

_NONFOOT = [n for n in MICRODUCK_ALLCOLLISIONS_COLLIDER_XFORMS if "foot" not in n]
NONFOOT_SHAPE_EXPR = "{ENV_REGEX_NS}/Robot/Geometry/trunk_base/(.*/)?(" + "|".join(_NONFOOT) + ")/[^/]*"


@configclass
class HopSceneCfg(KickSceneCfg):
    ball = None
    support_foot_ground_contact = None
    nonfoot_ground_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base",
        sensor_shape_prim_expr=[NONFOOT_SHAPE_EXPR],
        filter_shape_prim_expr=[TERRAIN_SHAPE_EXPR],
    )


@configclass
class HopCommandsCfg:
    base_velocity = hop_mdp.HopCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),  # HopCommand runs its own clock
        heading_command=False,
        debug_vis=False,
        ranges=hop_mdp.HopCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0), heading=None
        ),
    )


@configclass
class HopObservationsCfg(kick.ObservationsCfg):
    @configclass
    class CriticCfg(kick.ObservationsCfg.CriticCfg):
        ball_position = None
        ball_velocity = None
        hop_progress = ObsTerm(func=hop_mdp.hop_progress, params=_COMMAND)

    critic: CriticCfg = CriticCfg()


@configclass
class HopEventsCfg(KickEventsCfg):
    reset_ball = None


@configclass
class HopRewardsCfg(kick.RewardsCfg):
    ball_forward_velocity = None
    ball_speed_overshoot = None
    support_foot_grounded = None

    hop_takeoff_speed = RewTerm(func=hop_mdp.hop_takeoff_speed_gain, weight=5.0, params=_COMMAND)
    hop_flight_time = RewTerm(
        func=hop_mdp.hop_flight_time_gain, weight=5.0, params={**_COMMAND, "sensor_cfg": FEET_CFG}
    )
    hop_landing = RewTerm(func=hop_mdp.hop_landing, weight=50.0, params={**_COMMAND, "sensor_cfg": FEET_CFG})
    hop_idle_stance = RewTerm(func=hop_mdp.hop_idle_stance, weight=4.0, params={**_COMMAND, "asset_cfg": SERVO_CFG})
    # Divided by the control step, so one crash costs CRASH_COST in total.
    crash = RewTerm(func=mdp.is_terminated, weight=-CRASH_COST / CONTROL_DT)
    hop_idle_airborne = RewTerm(
        func=hop_mdp.hop_idle_airborne, weight=-3.0, params={**_COMMAND, "sensor_cfg": FEET_CFG}
    )
    horizontal_speed = RewTerm(func=hop_mdp.horizontal_speed_l2, weight=-2.0)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)


@configclass
class HopTerminationsCfg(kick.TerminationsCfg):
    fell_over = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(50.0)})
    # Only the feet may touch the ground, so "feet off the ground" never means lying on the back.
    nonfoot_contact = DoneTerm(func=hop_mdp.ground_contact, params={"sensor_name": "nonfoot_ground_contact"})


@configclass
class HopCurriculumCfg(kick.CurriculumCfg):
    # A jump needs large fast actions: smoothness comes later and ends at half the kick's weight.
    action_rate_weight = CurrTerm(
        func=mdp.reward_weight_stages,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": iterations(0), "weight": -0.05},
                {"step": iterations(1500), "weight": -0.15},
                {"step": iterations(2250), "weight": -0.3},
                {"step": iterations(3000), "weight": -0.5},
            ],
        },
    )


@configclass
class HopEnvCfg(KickRightEnvCfg):
    scene: HopSceneCfg = HopSceneCfg(num_envs=4096, env_spacing=2.0)
    observations: HopObservationsCfg = HopObservationsCfg()
    commands: HopCommandsCfg = HopCommandsCfg()
    rewards: HopRewardsCfg = HopRewardsCfg()
    terminations: HopTerminationsCfg = HopTerminationsCfg()
    events: HopEventsCfg = HopEventsCfg()
    curriculum: HopCurriculumCfg = HopCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 8.0  # two to three jumps
        self.scene.nonfoot_ground_contact.update_period = self.sim.dt


@configclass
class HopPPORunnerCfg(SkillPPORunnerCfg):
    experiment_name = "microduck_hd1910ft_hop"
    max_iterations = 5000
