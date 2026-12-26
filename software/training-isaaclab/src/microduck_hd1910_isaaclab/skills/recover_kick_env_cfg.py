"""Get up and ball kick: Isaac Lab's own tasks with the HD-1910 robot."""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils.configclass import configclass

from . import recover_mdp
from .base import (
    CONTACT_SOLVER,
    NONFOOT_SHAPE_EXPR,
    ROBOT_CFG,
    SkillPPORunnerCfg,
    feetech_mass,
    ground_sensor,
    set_solver,
)
from .pollen import ballkick_env_cfg as kick
from .pollen import standup_env_cfg as standup


@configclass
class StandUpSceneCfg(standup.MicroDuckStandUpSceneCfg):
    robot = ROBOT_CFG
    nonfoot_ground_contact = ground_sensor(NONFOOT_SHAPE_EXPR)


@configclass
class StandUpEventsCfg(standup.EventsCfg):
    mass_inertia = feetech_mass()
    lean = EventTerm(
        func=recover_mdp.lean_some_robots, mode="reset", params={"prob": 0.3, "max_pitch": math.radians(80.0)}
    )
    turn_to_front = EventTerm(func=recover_mdp.reset_turn_to_front, mode="reset")


@configclass
class StandUpRewardsCfg(standup.RewardsCfg):
    turn_to_front = RewTerm(func=recover_mdp.turn_to_front, weight=8.0)


SHARE_OFF_FEET = 0.2
"""Share of the standing rewards left while the head or the body still rests on the ground."""


@configclass
class StandUpEnvCfg(standup.MicroDuckStandUpFlatEnvCfg):
    scene: StandUpSceneCfg = StandUpSceneCfg(num_envs=4096, env_spacing=2.0)
    events: StandUpEventsCfg = StandUpEventsCfg()
    rewards: StandUpRewardsCfg = StandUpRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.nonfoot_ground_contact.update_period = self.sim.dt
        for name, func in (
            ("pose_stand_legs", recover_mdp.joint_pose_gaussian),
            ("height_stand", recover_mdp.root_height_gaussian),
            ("height_stand_sharp", recover_mdp.root_height_gaussian),
            ("upright_sharp", recover_mdp.upright_gaussian_at_height),
            ("standing_composite", recover_mdp.standing_composite_score),
            ("body_pose_tracking", recover_mdp.body_pose_tracking_6d),
        ):
            term = getattr(self.rewards, name)
            term.func = func
            term.params["share"] = SHARE_OFF_FEET
        self.rewards.upright_linear.weight = 3.0
        # The robots on their back start rolled by up to 150 degrees, many of them nearly on their
        # front, from the first iteration on. The original brings them in later and rolls them less.
        self.curriculum.ground_state_mix = None
        self.events.set_ground_state.params.update(
            face_down_prob=0.2, face_up_prob=0.45, sitting_prob=0.2, standing_prob=0.15,
            face_up_roll_max=math.radians(150.0),
        )
        set_solver(self, **CONTACT_SOLVER)


@configclass
class KickSceneCfg(kick.MicroDuckBallKickSceneCfg):
    robot = ROBOT_CFG


@configclass
class KickEventsCfg(kick.EventsCfg):
    mass_inertia = feetech_mass()


@configclass
class KickRightEnvCfg(kick.MicroDuckBallKickFlatEnvCfg):
    """The original kicks with the right foot."""

    scene: KickSceneCfg = KickSceneCfg(num_envs=4096, env_spacing=2.0)
    events: KickEventsCfg = KickEventsCfg()

    def __post_init__(self):
        super().__post_init__()
        set_solver(self, **CONTACT_SOLVER)


@configclass
class KickLeftEnvCfg(KickRightEnvCfg):
    """The original fixes the foot in a module constant, so the two places that read it are mirrored here."""

    def __post_init__(self):
        super().__post_init__()
        x, y = self.events.reset_ball.params["offset"]
        self.events.reset_ball.params["offset"] = (x, -y)
        support = self.scene.support_foot_ground_contact
        support.sensor_shape_prim_expr = [
            e.replace("left_foot_collision", "right_foot_collision") for e in support.sensor_shape_prim_expr
        ]


@configclass
class StandUpPPORunnerCfg(SkillPPORunnerCfg):
    experiment_name = "microduck_hd1910ft_standup"
    max_iterations = 6000


@configclass
class KickRightPPORunnerCfg(SkillPPORunnerCfg):
    experiment_name = "microduck_hd1910ft_kick_right"
    max_iterations = 3000


@configclass
class KickLeftPPORunnerCfg(SkillPPORunnerCfg):
    experiment_name = "microduck_hd1910ft_kick_left"
    max_iterations = 3000
