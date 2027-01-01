"""Live 3D view of one policy.

Isaac Lab runs use the workbench's own program (``isaac/arena.py``), which also takes commands.
mjlab runs use mjlab's play program, which has its own controls in the picture.
"""

import json
import socket
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .engines import (
    CheckpointRef,
    SettingsError,
    build_play_command,
    engine_problem,
    run_environment,
    viser_problem,
)
from .launcher import STOP_TIMEOUT_S, Launcher, LaunchPending, log_tail, write_spec
from .recipe import Recipes
from .runs import RunLibrary

LOCAL_ONLY = Path(__file__).with_name("local_only")
FIRST_PORT = 8210


class ViewerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint: CheckpointRef
    task: str
    # Move on to each newer checkpoint of the run, to watch a training that is still going.
    follow: bool = False


class _Message(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Walk(_Message):
    """Walk at this velocity until told otherwise. The robot's own limits apply on top."""

    type: Literal["walk"]
    forward: float = Field(ge=-2, le=2)  # m/s
    left: float = Field(ge=-2, le=2)  # m/s
    turn: float = Field(ge=-5, le=5)  # rad/s, positive turns left


class AutoWalk(_Message):
    """Walk through a fixed series of directions."""

    type: Literal["auto"]


class Push(_Message):
    """Press on the body, coming from ``side``."""

    type: Literal["push"]
    side: Literal["front", "back", "left", "right", "top"]
    force: float = Field(gt=0, le=20)  # N
    seconds: float = Field(gt=0, le=5)


class Throw(_Message):
    type: Literal["throw"]
    ball: Literal["light", "tennis", "heavy"]
    side: Literal["front", "back", "left", "right"]
    speed: float = Field(ge=1, le=8)  # m/s


class Reset(_Message):
    type: Literal["reset"]


class Camera(_Message):
    type: Literal["camera"]
    follow: bool


Command = Annotated[Walk | AutoWalk | Push | Throw | Reset | Camera, Field(discriminator="type")]


class RobotStatus(BaseModel):
    checkpoint: str
    # False for other skills, such as a jump, which take no walking commands.
    walks: bool = True
    auto: bool
    # Forward and left [m/s], turn [rad/s]; the velocity is smoothed over about half a second.
    command: tuple[float, float, float]
    velocity: tuple[float, float, float]
    # None for a skill that puts the robot on the ground anyway.
    falls: int | None
    real_time_factor: float


class ViewerView(BaseModel):
    settings: ViewerSettings
    status: Literal["starting", "ready", "failed"]
    started_at: datetime
    # Only for Isaac Lab runs, once the robot moves.
    robot: RobotStatus | None
    # The end of the output, only after a failure.
    log: str


class _State(BaseModel):
    settings: ViewerSettings
    handle: str
    port: int
    started_at: datetime


def accepts(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def _free_port() -> int:
    for port in range(FIRST_PORT, FIRST_PORT + 50):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise SettingsError("找不到可用的連接埠")


class Viewer:
    """At most one viewer is open. It runs beside the job queue, not in it."""

    def __init__(self, runs: RunLibrary, recipes: Recipes, launcher: Launcher, state_dir: Path):
        self._recipes = recipes
        self._runs = runs
        self._launcher = launcher
        self._dir = state_dir / "viewer"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._state_file = self._dir / "state.json"
        self._lock = threading.Lock()
        # The viewer that has answered once. Each further probe would put an error in its log.
        self._ready: str | None = None

    def _state(self) -> _State | None:
        try:
            return _State.model_validate_json(self._state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def view(self) -> ViewerView | None:
        state = self._state()
        if state is None:
            return None
        log = ""
        if not self._launcher.alive(state.handle):
            status, log = "failed", log_tail(self._dir / "output.log")
        elif self._ready == state.handle or accepts(state.port):
            self._ready, status = state.handle, "ready"
        else:
            status = "starting"
        return ViewerView(
            settings=state.settings,
            status=status,
            started_at=state.started_at,
            robot=self._robot() if status == "ready" else None,
            log=log,
        )

    def port(self) -> int | None:
        """Where the picture is served, for the proxy."""
        state = self._state()
        return state and state.port

    def _robot(self) -> RobotStatus | None:
        try:
            return RobotStatus.model_validate_json((self._dir / "robot.json").read_bytes())
        except (OSError, ValueError):
            return None

    def send(self, command: Command) -> None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            sender.setblocking(False)
            try:
                sender.sendto(command.model_dump_json().encode(), str(self._dir / "control.sock"))
            except OSError:
                raise SettingsError("目前沒有可以操控的機器人") from None

    def watch(self, run_id: str, task: str) -> bool:
        """Show a training that just started. False when it has no checkpoint yet.

        A view that somebody opened or steers is left alone.
        """
        checkpoint = self._runs.newest_checkpoint(run_id)
        if checkpoint is None:
            return False
        current = self.view()
        if current and current.status != "failed":
            robot = current.robot
            if not current.settings.follow or (robot and not robot.auto):
                return True
        self.open(ViewerSettings(checkpoint=checkpoint, task=task, follow=True))
        return True

    def open(self, settings: ViewerSettings) -> ViewerView:
        checkpoint = self._runs.checkpoint(settings.checkpoint)
        engine = settings.checkpoint.run_id.split("~")[0]
        setup = self._recipes.setup(settings.checkpoint.run_id, settings.task)
        config = setup.config
        command = build_play_command(
            config, engine, settings.task, checkpoint, settings.follow, self._dir
        )
        if problem := engine_problem(config, engine):
            raise SettingsError(problem)
        if problem := viser_problem(config, engine):
            raise SettingsError(problem)
        with self._lock:
            self._close()
            port = _free_port()
            for name in ("output.log", "robot.json", "control.sock"):
                (self._dir / name).unlink(missing_ok=True)
            write_spec(
                self._dir,
                command,
                setup.root,
                # Viser takes its port from this variable, whichever engine starts it.
                {
                    "_VISER_PORT_OVERRIDE": str(port),
                    **setup.test_environment(LOCAL_ONLY),
                    **run_environment(checkpoint.parent),
                },
            )
            try:
                handle = self._launcher.start("viewer", self._dir)
            except OSError as error:
                raise SettingsError(f"無法啟動 3D 播放：{error}") from None
            except LaunchPending as error:
                # Keep the known systemd unit so the view can still be closed.
                known = json.loads((self._dir / "launch.json").read_text(encoding="utf-8"))
                if not known.get("handle"):
                    raise SettingsError(f"無法確認 3D 播放是否已啟動：{error}") from None
                handle = str(known["handle"])
            state = _State(
                settings=settings, handle=handle, port=port, started_at=datetime.now(UTC)
            )
            self._state_file.write_text(state.model_dump_json(), encoding="utf-8")
        return self.view()

    def close(self) -> None:
        with self._lock:
            self._close()

    def _close(self) -> None:
        state = self._state()
        if state is None:
            return
        if self._launcher.alive(state.handle):
            self._launcher.stop(state.handle)
            deadline = time.monotonic() + STOP_TIMEOUT_S + 5
            while self._launcher.alive(state.handle):
                if time.monotonic() > deadline:
                    raise SettingsError("上一個 3D 播放還沒有結束，請稍後再試")
                time.sleep(0.1)
        self._state_file.unlink(missing_ok=True)
