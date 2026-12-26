"""Writes a small task package the way Isaac Lab and mjlab tasks are written.

python fake_project.py ISAACLAB_ROOT PROJECT_FOLDER MJLAB_ROOT
"""

import sys
from pathlib import Path

FILES = {
    "pyproject.toml": '[project]\nname = "fake"\n',
    "src/microduck_hd1910_isaaclab/__init__.py": "from . import tasks\n",
    "src/microduck_hd1910_isaaclab/tasks.py": """\
import gymnasium as gym

_CFG = "microduck_hd1910_isaaclab.env_cfg"

gym.register(
    id="Replica-Velocity-Flat-MicroDuck-HD1910",
    kwargs={"env_cfg_entry_point": f"{_CFG}:DuckEnvCfg"},
)
gym.register(
    id="Replica-Velocity-Flat-MicroDuck-HD1910FT",
    kwargs={"env_cfg_entry_point": f"{_CFG}:DuckEnvCfg"},
)
""",
    "src/microduck_hd1910_isaaclab/env_cfg.py": '''\
from isaaclab_tasks.contrib.microduck.flat_env_cfg import BaseEnvCfg, CurriculumCfg, RewardsCfg

from . import rewards as mdp


class DuckRewardsCfg(RewardsCfg):
    """Rewards of this project."""

    track_lin_vel = RewTerm(func=mdp.track_lin_vel, weight=2.0, params={"std": 0.3})
    head_bias = RewTerm(func=mdp.head_bias, weight=0.5)


class DuckEnvCfg(BaseEnvCfg):
    rewards: DuckRewardsCfg = DuckRewardsCfg()

    def __post_init__(self):
        self.rewards.air_time.weight = 3.0

    scene = SceneCfg(robot=DUCK)


from .robot import DUCK  # at the end, so that the lines above keep their numbers
''',
    "src/microduck_hd1910_isaaclab/constants.py": """\
KT = 0.6
VIN_RANGE = (6.4, 8.4)
DELAY = (3, 6)
OTHER_ARMATURE = 0.001
ARMATURE = 0.002
""",
    "src/microduck_hd1910_isaaclab/robot.py": """\
from . import constants as c


def with_motor(cfg, armature=c.OTHER_ARMATURE):
    return Actuator(
        cfg,
        motor=Motor(kt=c.KT, resistance=6.0 / 2),
        armature=armature,
        vin_range=c.VIN_RANGE,
        vin_min=4.0,
        min_delay=c.DELAY[0],
    )


DUCK = with_motor(None, c.ARMATURE)
""",
    "src/microduck_hd1910_isaaclab/rewards.py": '''\
def track_lin_vel(env, std):
    """Follow the commanded walking speed."""
    return exp(-error(env) / std**2)


def head_bias(env):
    """Keep the head from drooping."""
    out = -droop(env).abs()
    out = out * upright(env)
    return out
''',
}
LIBRARY = {
    "source/isaaclab_tasks/isaaclab_tasks/__init__.py": "",
    "source/isaaclab_tasks/isaaclab_tasks/contrib/microduck/__init__.py": "",
    "source/isaaclab_tasks/isaaclab_tasks/contrib/microduck/flat_env_cfg.py": """\
from . import mdp


class RewardsCfg:
    track_lin_vel = RewTerm(func=mdp.other, weight=4.0)
    air_time = RewTerm(func=mdp.air_time, weight=1.0)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.1)


class CurriculumCfg:
    action_rate_weight = CurrTerm(func=mdp.modify)


class TerminationsCfg:
    fell_over = DoneTerm(func=mdp.fell_over)


class ObservationsCfg:
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos)

    policy: PolicyCfg = PolicyCfg()


class BaseEnvCfg:
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    terminations: TerminationsCfg = TerminationsCfg()
""",
    "source/isaaclab_tasks/isaaclab_tasks/contrib/microduck/mdp.py": '''\
def air_time(env):
    """Lift the feet."""
    return in_the_air(env)


def action_rate_l2(env):
    return square(env)
''',
}
MJLAB = {
    "src/mjlab_microduck/__init__.py": "",
    "src/mjlab_microduck/tasks.py": """\
register_mjlab_task(task_id="Mjlab-Velocity-Flat-MicroDuck-HD1910", env_cfg=None)
register_mjlab_task(task_id="Mjlab-Velocity-Flat-MicroDuck", env_cfg=None)
""",
}


def write_mjlab(root: Path) -> None:
    for name, text in MJLAB.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    site = root / ".venv/lib/python3.12/site-packages"
    site.mkdir(parents=True)
    (site / "project.pth").write_text(f"{root / 'src'}\n")


def write(root: Path, project: Path) -> None:
    for folder, files in ((project, FILES), (root, LIBRARY)):
        for name, text in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(text, encoding="utf-8")
    site = root / ".venv/lib/python3.12/site-packages"
    site.mkdir(parents=True)
    (site / "fake.pth").write_text(f"import something\n{project / 'src'}\n")
    (site / "rsl_rl-6.0.dist-info").mkdir()


if __name__ == "__main__":
    write(Path(sys.argv[1]), Path(sys.argv[2]))
    write_mjlab(Path(sys.argv[3]))
