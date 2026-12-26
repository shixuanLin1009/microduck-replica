"""Settings, read from ``software/workbench/workbench.toml`` when it exists."""

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

WORKBENCH_DIR = Path(__file__).resolve().parents[3]
REPO_ROOT = WORKBENCH_DIR.parents[1]
# Linux refuses longer paths for Unix sockets, and the 3D view takes its commands through one.
MAX_SOCKET_PATH = 107


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServerConfig(_Section):
    host: str = "127.0.0.1"
    port: int = 8200
    allowed_hosts: list[str] = []
    # Where the menu of all services (software/portal) listens. 0 hides the link to it.
    menu_port: int = Field(default=8100, ge=0, le=65535)
    state_dir: Path = Path("~/.local/state/microduck-workbench")
    launcher: Literal["auto", "systemd", "process"] = "auto"


class EngineConfig(_Section):
    root: Path
    command: list[str]
    play_command: list[str]
    # Which of the tasks that the code registers are offered: a regular expression for the name.
    task_filter: str = "HD1910"
    # Comes first in the list, so a new training starts with it.
    default_task: str = ""
    # The Python package that holds your own tasks. Its whole project folder is saved with each run.
    project: str
    # Packages of the engine that the tasks build on; only these parts are saved.
    libraries: list[str]

    @property
    def log_root(self) -> Path:
        """Both engines write runs to ``logs/rsl_rl/<experiment>/<run>`` below their root."""
        return self.root / "logs" / "rsl_rl"


class IsaacLabConfig(EngineConfig):
    root: Path = Path("~/IsaacLab-3.1")
    default_task: str = "Replica-Velocity-Flat-MicroDuck-HD1910FT"
    command: list[str] = ["uv", "run", "--no-sync", "isaaclab", "train"]
    # Runs the workbench's own play and test program inside Isaac Lab's environment.
    play_command: list[str] = ["uv", "run", "--no-sync", "python"]
    project: str = "microduck_hd1910_isaaclab"
    libraries: list[str] = [
        "isaaclab_tasks.contrib.microduck",
        "isaaclab_assets.robots.microduck",
        "isaaclab.envs.mdp",
    ]


class MjlabConfig(EngineConfig):
    root: Path = Path("software/training")
    command: list[str] = ["uv", "run", "--frozen", "--no-sync", "train"]
    play_command: list[str] = ["uv", "run", "--frozen", "--no-sync", "play"]
    project: str = "mjlab_microduck"
    libraries: list[str] = ["mjlab.tasks.velocity", "mjlab.envs.mdp", "mjlab.sim"]


class EnginesConfig(_Section):
    isaaclab: IsaacLabConfig = Field(default_factory=IsaacLabConfig)
    mjlab: MjlabConfig = Field(default_factory=MjlabConfig)


class ModelsConfig(_Section):
    # Searched for .3mf and .stl files, including subfolders.
    folders: list[Path] = [Path("../microduck-replica-cad")]


class RobotConfig(_Section):
    # MuJoCo description whose bodies have the same names as in both engines.
    model: Path = Path("software/training/src/mjlab_microduck/robot/microduck/robot_walk.xml")


class Config(_Section):
    server: ServerConfig = Field(default_factory=ServerConfig)
    engines: EnginesConfig = Field(default_factory=EnginesConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    robot: RobotConfig = Field(default_factory=RobotConfig)

    def resolved(self) -> "Config":
        """Expand ``~`` and make relative paths start at the repository root."""

        def absolute(path: Path) -> Path:
            return (REPO_ROOT / path.expanduser()).resolve()

        for section, name in (
            (self.server, "state_dir"),
            (self.engines.isaaclab, "root"),
            (self.engines.mjlab, "root"),
            (self.robot, "model"),
        ):
            setattr(section, name, absolute(getattr(section, name)))
        self.models.folders = [absolute(folder) for folder in self.models.folders]
        socket = self.server.state_dir / "viewer" / "control.sock"
        if (excess := len(bytes(socket)) - MAX_SOCKET_PATH) > 0:
            raise ValueError(
                f"state_dir is {excess} bytes too long for the 3D view: {self.server.state_dir}"
            )
        return self


def load_config(path: Path | None = None) -> Config:
    path = path or WORKBENCH_DIR / "workbench.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    # Older files listed other services and the tasks here. The menu and the code tell them now.
    data.pop("projects", None)
    for engine in data.get("engines", {}).values():
        engine.pop("tasks", None)
    return Config.model_validate(data).resolved()
