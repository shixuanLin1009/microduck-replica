"""What can be trained, which settings are accepted, and the command each engine gets.

The command is always a list of arguments built from checked values. Nothing the browser
sends reaches a shell or becomes a free-form argument.
"""

import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import Config, EngineConfig

EngineId = Literal["isaaclab", "mjlab"]
ENGINE_LABELS: dict[EngineId, str] = {"isaaclab": "Isaac Lab", "mjlab": "mjlab"}

ARENA = Path(__file__).with_name("isaac") / "arena.py"

MJLAB_SCORE = Path(__file__).with_name("mjlab_env") / "score.py"
MJLAB_PLAY = Path(__file__).with_name("mjlab_env") / "play.py"

DUMP_CONFIG: dict[EngineId, Path] = {
    "isaaclab": Path(__file__).with_name("isaac") / "dump_config.py",
    "mjlab": Path(__file__).with_name("mjlab_env") / "dump_config.py",
}

# Tells ``in_engine/skill_test.py`` which package describes the skills.
PACKAGE_ENV_VAR = "WORKBENCH_TASK_PACKAGE"
# Read by the HD-1910 tasks of both engines.
MASS_ENV_VAR = "MICRODUCK_HD1910_MASS_KG"

RewardName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
# Becomes a folder and a part of the run's id.
ExperimentName = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")]
RewardWeight = Annotated[float, Field(ge=-1000, le=1000, allow_inf_nan=False)]


class SettingsError(ValueError):
    """The settings are well formed but cannot be used."""


class CheckpointRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    file: str = Field(pattern=r"^model_\d+\.pt$")


class TrainSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine: EngineId
    task: str
    name: str = Field(min_length=1, max_length=60)
    num_envs: int = Field(ge=16, le=65536)
    max_iterations: int = Field(ge=1, le=200_000)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    save_interval: int = Field(default=250, ge=1, le=10_000)
    learning_rate: float | None = Field(default=None, ge=1e-6, le=1e-2, allow_inf_nan=False)
    mass_kg: float | None = Field(default=None, ge=0.3, le=2.0, allow_inf_nan=False)
    symmetry: bool = False
    backlash: bool = False
    checkpoint: CheckpointRef | None = None
    # Isaac Lab only: show the robot in 3D during training, and test it afterwards.
    watch: bool = True
    score: bool = True
    reward_weights: dict[RewardName, RewardWeight] = Field(default_factory=dict, max_length=64)
    # Isaac Lab only: the experiment that the run belongs to. None: the task's own folder.
    experiment: ExperimentName | None = None


def skill_name(task: str) -> str:
    """Such as Hop for Replica-Hop-Flat-MicroDuck-HD1910FT."""
    return (task.split("-") + [""])[1]


def walks(task: str) -> bool:
    return skill_name(task) == "Velocity"


def engine_config(config: Config, engine: EngineId) -> EngineConfig:
    return getattr(config.engines, engine)


def engine_problem(config: Config, engine: EngineId) -> str | None:
    """Why the engine cannot run on this PC, or None when it looks ready."""
    cfg = engine_config(config, engine)
    if not cfg.root.is_dir():
        return f"找不到資料夾 {cfg.root}"
    if cfg.command[0] == "uv" and not (cfg.root / ".venv").exists():
        return f"{cfg.root} 還沒有安裝環境（缺少 .venv）"
    return None


def viser_problem(config: Config, engine: EngineId) -> str | None:
    """Isaac Lab does not install the Viser package unless asked to."""
    cfg = engine_config(config, engine)
    venv = cfg.root / ".venv"
    if cfg.play_command[0] != "uv" or any(venv.glob("lib/python*/site-packages/viser")):
        return None
    return (
        f"{ENGINE_LABELS[engine]} 的環境沒有安裝 viser 套件，所以不能播放 3D。"
        "安裝方法在 software/workbench/README.md 的「The 3D view」"
    )


def run_name(settings: TrainSettings, job_id: int) -> str:
    """Folder suffix for the run; the job id makes it unique, so the run can be found again."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", settings.name).strip("_").lower()[:40]
    return f"{slug}_wb{job_id}" if slug else f"wb{job_id}"


def check_settings(settings: TrainSettings) -> None:
    if not walks(settings.task) and (settings.symmetry or settings.backlash):
        raise SettingsError("左右對稱和齒隙選項只有走路的任務支援")
    if settings.engine == "mjlab":
        if settings.symmetry or settings.backlash:
            raise SettingsError("左右對稱和齒隙選項只有 Isaac Lab 支援")
        if settings.experiment is not None:
            raise SettingsError("只有 Isaac Lab 的訓練可以放進實驗資料夾")
        if settings.num_envs % 4:
            raise SettingsError("mjlab 的環境數必須是 4 的倍數")
    if settings.mass_kg is not None and "HD1910" not in settings.task:
        raise SettingsError("只有 HD-1910 任務可以設定整機重量")


def build_command(
    config: Config, settings: TrainSettings, name: str, checkpoint: Path | None
) -> tuple[list[str], dict[str, str]]:
    """Return the argument list and the extra environment variables."""
    check_settings(settings)
    env = {} if settings.mass_kg is None else {MASS_ENV_VAR: repr(settings.mass_kg)}
    build = _isaaclab_args if settings.engine == "isaaclab" else _mjlab_args
    return [
        *engine_config(config, settings.engine).command,
        *build(settings, name, checkpoint),
    ], env


def _isaaclab_args(s: TrainSettings, name: str, checkpoint: Path | None) -> list[str]:
    args = ["--task", s.task, "--rl_library", "rsl_rl", "--num_envs", str(s.num_envs)]
    args += ["--max_iterations", str(s.max_iterations), "--seed", str(s.seed)]
    args += ["--run_name", name, "--logger", "tensorboard"]
    if s.experiment is not None:
        # Not agent.experiment_name=..., where our tasks only accept the names of their presets.
        args += ["--experiment_name", s.experiment]
    if s.symmetry:
        args += ["--agent", "rsl_rl_with_symmetry_cfg_entry_point"]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    if s.backlash:
        args.append("presets=backlash")
    args.append(f"agent.save_interval={s.save_interval}")
    if s.learning_rate is not None:
        args.append(f"agent.algorithm.learning_rate={s.learning_rate!r}")
    args += [f"env.rewards.{term}.weight={weight!r}" for term, weight in s.reward_weights.items()]
    return args


def _mjlab_args(s: TrainSettings, name: str, checkpoint: Path | None) -> list[str]:
    args = [s.task, "--env.scene.num-envs", str(s.num_envs)]
    args += ["--agent.max-iterations", str(s.max_iterations), "--agent.seed", str(s.seed)]
    args += ["--agent.save-interval", str(s.save_interval)]
    args += ["--agent.run-name", name, "--agent.logger", "tensorboard"]
    if s.learning_rate is not None:
        args += ["--agent.algorithm.learning-rate", repr(s.learning_rate)]
    for term, weight in s.reward_weights.items():
        args += [f"--env.rewards.{term.replace('_', '-')}.weight", repr(weight)]
    if checkpoint is not None:
        # mjlab only looks inside the task's own experiment folder and takes patterns.
        args += ["--agent.resume", "True"]
        args += ["--agent.load-run", f"^{re.escape(checkpoint.parent.name)}$"]
        args += ["--agent.load-checkpoint", f"^{re.escape(checkpoint.name)}$"]
    return args


def _arena_command(config: Config, mode: str, task: str, run: Path) -> list[str]:
    command = [*config.engines.isaaclab.play_command, str(ARENA), mode, "--task", task]
    # The robot with gear play is another model, so it must be the one the policy was trained on.
    return [*command, "presets=backlash"] if _has_gear_play(run) else command


def _has_gear_play(run: Path) -> bool:
    try:
        text = (run / "params" / "env.yaml").read_text(encoding="utf-8")
    except OSError:
        return False
    return bool(re.search(r"^\s+backlash_joint_template: (?!null$|''$)\S", text, re.MULTILINE))


def build_play_command(
    config: Config, engine: EngineId, task: str, checkpoint: Path, follow: bool, state_dir: Path
) -> list[str]:
    """Show one robot. ``follow`` moves on to each newer checkpoint of the same run."""
    if engine == "mjlab":
        if follow:
            raise SettingsError("只有 Isaac Lab 可以自動換成最新的檢查點")
        args = [task, "--checkpoint-file", str(checkpoint), "--num-envs", "1", "--viewer", "viser"]
        if walks(task):
            return [*config.engines.mjlab.play_command, *args]
        # mjlab's own program cannot show the other skills.
        return [*_mjlab_python(config), str(MJLAB_PLAY), *args]
    source = ["--follow", str(checkpoint.parent)] if follow else ["--checkpoint", str(checkpoint)]
    files = [
        "--control",
        str(state_dir / "control.sock"),
        "--status",
        str(state_dir / "robot.json"),
    ]
    return [
        *_arena_command(config, "play", task, checkpoint.parent),
        *source,
        *files,
        "--viz",
        "viser",
    ]


def _mjlab_python(config: Config) -> list[str]:
    """``play_command`` with Python in place of mjlab's play program."""
    command = list(config.engines.mjlab.play_command)
    if command[-1] == "play":
        command[-1] = "python"
    return command


def build_score_command(
    config: Config, engine: EngineId, task: str, checkpoint: Path, folder: Path
) -> list[str]:
    """Test a checkpoint. Writes ``result.json`` and the folder ``motions``."""
    if engine == "mjlab":
        command = [*_mjlab_python(config), str(MJLAB_SCORE), "--task", task]
    else:
        command = _arena_command(config, "score", task, checkpoint.parent)
    files = {
        "--checkpoint": checkpoint,
        "--output": folder / "result.json",
        "--motions": folder / "motions",
    }
    return [*command, *(str(part) for item in files.items() for part in item)]


def build_dump_command(config: Config, engine: EngineId, task: str, output: Path) -> list[str]:
    """Write the settings that the task's code gives right now."""
    command = _mjlab_python(config) if engine == "mjlab" else config.engines.isaaclab.play_command
    return [*command, str(DUMP_CONFIG[engine]), "--task", task, "--output", str(output)]


def run_environment(run: Path) -> dict[str, str]:
    """The robot mass the run was trained with, which is otherwise the task's default."""
    try:
        text = (run / "params" / "env.yaml").read_text(encoding="utf-8")
    except OSError:
        return {}
    match = re.search(r"^\s+target_mass_kg: ([\d.]+)$", text, re.MULTILINE)
    return {MASS_ENV_VAR: match[1]} if match else {}
