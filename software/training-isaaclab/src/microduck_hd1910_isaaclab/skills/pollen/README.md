# Skill tasks from Isaac Lab

Copied from [isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab), branch `exp/microduck`,
commit `802b8d5` (2026-11-20), `source/isaaclab_tasks/isaaclab_tasks/contrib/microduck/`,
under BSD-3-Clause (see `LICENSE`). They are not in the Isaac Lab release this package runs on
(`ed56359`), which only has walking.

- `standup_env_cfg.py`, `ballkick_env_cfg.py`: unchanged except for imports.
- `mdp/`: only the terms that the skill tasks use, unchanged; `mdp/symmetry.py` is the forward
  roll's mirror table under a neutral name.
- `names.py`, `assets.py`: the constants and the ball those files import.

Changes for the Feetech robot are one level up, never here.
