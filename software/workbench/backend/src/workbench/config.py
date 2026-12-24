"""Settings, read from ``software/workbench/workbench.toml`` when it exists."""

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

WORKBENCH_DIR = Path(__file__).resolve().parents[3]
REPO_ROOT = WORKBENCH_DIR.parents[1]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServerConfig(_Section):
    host: str = "127.0.0.1"
    port: int = 8200
    allowed_hosts: list[str] = []
    state_dir: Path = Path("~/.local/state/microduck-workbench")
    launcher: Literal["auto", "systemd", "process"] = "auto"


class EngineConfig(_Section):
    root: Path
    command: list[str]
    tasks: list[str]

    @property
    def log_root(self) -> Path:
        """Both engines write runs to ``logs/rsl_rl/<experiment>/<run>`` below their root."""
        return self.root / "logs" / "rsl_rl"


class IsaacLabConfig(EngineConfig):
    root: Path = Path("~/IsaacLab-3.1")
    command: list[str] = ["uv", "run", "--no-sync", "isaaclab", "train"]
    tasks: list[str] = [
        "Replica-Velocity-Flat-MicroDuck-HD1910FT",
        "Replica-Velocity-Flat-MicroDuck-HD1910",
        "Replica-Velocity-Rough-MicroDuck-HD1910",
    ]


class MjlabConfig(EngineConfig):
    root: Path = Path("software/training")
    command: list[str] = ["uv", "run", "--frozen", "--no-sync", "train"]
    tasks: list[str] = [
        "Mjlab-Velocity-Flat-MicroDuck-HD1910",
        "Mjlab-Velocity-Rough-MicroDuck-HD1910",
    ]


class EnginesConfig(_Section):
    isaaclab: IsaacLabConfig = Field(default_factory=IsaacLabConfig)
    mjlab: MjlabConfig = Field(default_factory=MjlabConfig)


class Config(_Section):
    server: ServerConfig = Field(default_factory=ServerConfig)
    engines: EnginesConfig = Field(default_factory=EnginesConfig)

    def resolved(self) -> "Config":
        """Expand ``~`` and make relative paths start at the repository root."""
        for section, name in (
            (self.server, "state_dir"),
            (self.engines.isaaclab, "root"),
            (self.engines.mjlab, "root"),
        ):
            setattr(section, name, (REPO_ROOT / getattr(section, name).expanduser()).resolve())
        return self


def load_config(path: Path | None = None) -> Config:
    path = path or WORKBENCH_DIR / "workbench.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return Config.model_validate(data).resolved()
