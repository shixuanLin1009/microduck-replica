"""Writes the settings a task has right now, in the files a training would write.

    dump_config.py --task T --output FOLDER

The workbench runs this file inside mjlab's own Python environment, so it must not import
anything from the workbench. It starts no simulation.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

dump_yaml(args.output / "env.yaml", asdict(load_env_cfg(args.task)))
dump_yaml(args.output / "agent.yaml", asdict(load_rl_cfg(args.task)))
