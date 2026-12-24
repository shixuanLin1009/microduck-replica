"""Writes the settings a task has right now, in the files a training would write.

    dump_config.py --task T --output FOLDER

The workbench runs this file inside Isaac Lab's own Python environment, so it must not import
anything from the workbench. It starts no simulation.
"""

import argparse
from pathlib import Path

import isaaclab_tasks  # noqa: F401
from isaaclab.cli import load_external_tasks
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.entrypoints.common import set_hydra_args
from isaaclab_tasks.utils import resolve_task_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

set_hydra_args([])
load_external_tasks()
env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
dump_yaml(str(args.output / "env.yaml"), env_cfg)
dump_yaml(str(args.output / "agent.yaml"), agent_cfg)
