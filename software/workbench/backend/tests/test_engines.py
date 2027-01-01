from pathlib import Path

import pytest
from conftest import ISAAC_TASK, MJLAB_TASK, settings
from pydantic import ValidationError

from workbench.engines import SettingsError, TrainSettings, build_command, run_name


def command(config, checkpoint=None, **changes):
    s = TrainSettings.model_validate(settings(**changes))
    argv, env = build_command(config, s, run_name(s, 7), checkpoint)
    return argv[3:], env


def test_isaaclab_command(config):
    argv, env = command(
        config,
        checkpoint=Path("/runs/a/model_250.pt"),
        name="FT 平地 v2",
        symmetry=True,
        backlash=True,
        learning_rate=0.0005,
        mass_kg=0.835,
        reward_weights={"air_time": 1.5},
        experiment="2027-01-05_ankle",
    )
    assert argv == [
        *("--task", ISAAC_TASK, "--rl_library", "rsl_rl", "--num_envs", "64"),
        *("--max_iterations", "6", "--seed", "42", "--run_name", "ft_v2_wb7"),
        *("--logger", "tensorboard", "--experiment_name", "2027-01-05_ankle"),
        *("--agent", "rsl_rl_with_symmetry_cfg_entry_point"),
        *("--checkpoint", "/runs/a/model_250.pt", "presets=backlash"),
        *("agent.save_interval=250", "agent.algorithm.learning_rate=0.0005"),
        "env.rewards.air_time.weight=1.5",
    ]
    assert env == {"MICRODUCK_HD1910_MASS_KG": "0.835"}


def test_mjlab_command(config):
    argv, env = command(
        config,
        checkpoint=Path("/runs/2026-12-01_10-00-00_a.b/model_250.pt"),
        engine="mjlab",
        task=MJLAB_TASK,
        name="平地",
        reward_weights={"air_time": -2.0},
    )
    assert argv == [
        *(MJLAB_TASK, "--env.scene.num-envs", "64", "--agent.max-iterations", "6"),
        *("--agent.seed", "42", "--agent.save-interval", "250", "--agent.run-name", "wb7"),
        *("--agent.logger", "tensorboard", "--env.rewards.air-time.weight", "-2.0"),
        *("--agent.resume", "True", "--agent.load-run", r"^2026\-12\-01_10\-00\-00_a\.b$"),
        *("--agent.load-checkpoint", r"^model_250\.pt$"),
    ]
    assert env == {}


@pytest.mark.parametrize(
    "changes",
    [
        {"task": "Replica-Hop-Flat-MicroDuck-HD1910FT", "symmetry": True},
        {"engine": "mjlab", "task": MJLAB_TASK, "symmetry": True},
        {"engine": "mjlab", "task": MJLAB_TASK, "num_envs": 66},
    ],
)
def test_unusable_settings(config, changes):
    with pytest.raises(SettingsError):
        command(config, **changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"num_envs": 1},
        {"reward_weights": {"air_time.func=os.system": 1.0}},
        {"reward_weights": {"air_time": float("nan")}},
        {"checkpoint": {"run_id": "x", "file": "../../model_1.pt"}},
        {"extra": "--anything"},
    ],
)
def test_rejected_input(changes):
    with pytest.raises(ValidationError):
        TrainSettings.model_validate(settings(**changes))
