"""What every HD-1910 skill task changes on the XL330 originals: robot, mass, and the PPO recipe."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from .. import constants as c
from ..events import scale_robot_mass
from ..robot import MICRODUCK_HD1910_FT_ALLCOLLISIONS_CFG
from .pollen.mdp.symmetry import compute_mirror_states
from .pollen.names import MICRODUCK_ALLCOLLISIONS_COLLIDER_XFORMS, MICRODUCK_STEPS_PER_ITERATION

ROBOT_CFG = MICRODUCK_HD1910_FT_ALLCOLLISIONS_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
TERRAIN_SHAPE_EXPR = "/World/ground/.*"
CONTROL_DT = 0.02

_NONFOOT = [n for n in MICRODUCK_ALLCOLLISIONS_COLLIDER_XFORMS if "foot" not in n]
NONFOOT_SHAPE_EXPR = "{ENV_REGEX_NS}/Robot/Geometry/trunk_base/(.*/)?(" + "|".join(_NONFOOT) + ")/[^/]*"


def ground_sensor(shape_expr: str) -> ContactSensorCfg:
    """Contact between the robot's shapes that match ``shape_expr`` and the terrain only."""
    return ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base",
        sensor_shape_prim_expr=[shape_expr],
        filter_shape_prim_expr=[TERRAIN_SHAPE_EXPR],
    )


def iterations(count: int) -> int:
    """PPO iterations to environment steps, the unit of the curriculum boundaries."""
    return count * MICRODUCK_STEPS_PER_ITERATION


def feetech_mass() -> EventTerm:
    """The same startup mass event as the walking tasks (820 g, every body +-10 %)."""
    return EventTerm(
        func=scale_robot_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*"]),
            "target_mass_kg": c.total_mass_kg(),
            "dr_range": c.MASS_DR_RANGE,
        },
    )


CONTACT_SOLVER = {"iterations": 100, "ls_iterations": 50}
"""The walking tasks' limits. The originals' 10 / 20 stop many contact solves short.

A world that converges earlier stops earlier, so on a GPU this costs no measurable time.
"""


def set_solver(cfg, **values) -> None:
    """Change MuJoCo Warp settings in both names of the preset: ``default`` is a copy, not an alias."""
    for physics in (cfg.sim.physics.default, cfg.sim.physics.newton_mjwarp):
        for name, value in values.items():
            setattr(physics.solver_cfg, name, value)


@configclass
class SkillPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """The MicroDuck family's PPO recipe. Subclasses set the name and the iteration budget."""

    num_steps_per_env = MICRODUCK_STEPS_PER_ITERATION
    max_iterations = 6000
    save_interval = 250
    experiment_name = "microduck_hd1910ft_skill"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar"),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


MIRROR_LOSS_CFG = RslRlSymmetryCfg(
    use_data_augmentation=False,
    use_mirror_loss=True,
    mirror_loss_coeff=0.5,
    data_augmentation_func=compute_mirror_states,
)
"""Left-right mirror loss on the actor only, for skills that are themselves symmetric."""
