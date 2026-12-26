"""mjlab's play program for skills other than walking, such as a jump.

The workbench runs this file inside mjlab's own Python environment, with the arguments of mjlab's
``play``. The skill is repeated in its training environment, as in the test of ``skill_test.py``.
"""

import sys
from pathlib import Path

from mjlab.scripts import play
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

sys.path.append(str(Path(__file__).resolve().parents[1] / "in_engine"))
from known_skills import SKILLS
from skill_test import FINAL_STEP, prepare_skill, skill_of

SMALLEST_SLIDER = 0.1  # mjlab's limit; its sliders fail on a smaller velocity range


def load_skill_cfg(task: str, play: bool = False):
    # Not mjlab's play variant, which pushes the robot more often.
    cfg = load_env_cfg(task)
    prepare_skill(cfg, skill_of(task, SKILLS), repeat=True)
    return cfg


class SkillEnv(play.ManagerBasedRlEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.common_step_counter = FINAL_STEP  # the end of every curriculum


velocity_sliders = UniformVelocityCommand.create_gui


def create_gui(self, *args, **kwargs) -> None:
    ranges = self.cfg.ranges
    if min(ranges.lin_vel_x[1], ranges.lin_vel_y[1], ranges.ang_vel_z[1]) >= SMALLEST_SLIDER:
        velocity_sliders(self, *args, **kwargs)


UniformVelocityCommand.create_gui = create_gui
play.load_env_cfg = load_skill_cfg
play.ManagerBasedRlEnv = SkillEnv

if __name__ == "__main__":
    play.main()
