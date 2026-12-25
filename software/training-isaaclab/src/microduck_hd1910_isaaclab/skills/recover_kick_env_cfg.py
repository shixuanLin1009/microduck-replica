"""Get up and ball kick: Isaac Lab's own tasks with the HD-1910 robot."""

from isaaclab.utils.configclass import configclass

from .base import CONTACT_SOLVER, ROBOT_CFG, SkillPPORunnerCfg, feetech_mass, set_solver
from .pollen import ballkick_env_cfg as kick
from .pollen import standup_env_cfg as standup


@configclass
class StandUpSceneCfg(standup.MicroDuckStandUpSceneCfg):
    robot = ROBOT_CFG


@configclass
class StandUpEventsCfg(standup.EventsCfg):
    mass_inertia = feetech_mass()


@configclass
class StandUpEnvCfg(standup.MicroDuckStandUpFlatEnvCfg):
    scene: StandUpSceneCfg = StandUpSceneCfg(num_envs=4096, env_spacing=2.0)
    events: StandUpEventsCfg = StandUpEventsCfg()

    def __post_init__(self):
        super().__post_init__()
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
