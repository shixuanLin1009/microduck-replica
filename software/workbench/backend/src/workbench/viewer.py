"""Live 3D view of one checkpoint: runs the engine's own play program with its Viser page."""

import re
import socket
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import Config
from .engines import (
    CheckpointRef,
    SettingsError,
    build_play_command,
    engine_config,
    engine_problem,
    viser_problem,
)
from .launcher import STOP_TIMEOUT_S, Launcher, write_spec
from .runs import RunLibrary

LOCAL_ONLY = Path(__file__).with_name("local_only")
FIRST_PORT = 8210


class ViewerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint: CheckpointRef
    task: str
    num_envs: int = Field(default=1, ge=1, le=64)


class ViewerView(BaseModel):
    settings: ViewerSettings
    status: Literal["starting", "ready", "failed"]
    port: int
    started_at: datetime
    # The end of the output, only after a failure.
    log: str


class _State(BaseModel):
    settings: ViewerSettings
    handle: str
    port: int
    started_at: datetime


def _accepts(port: int) -> bool:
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

    def __init__(self, config: Config, runs: RunLibrary, launcher: Launcher):
        self._config = config
        self._runs = runs
        self._launcher = launcher
        self._dir = config.server.state_dir / "viewer"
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
            status, log = "failed", self._log_tail()
        elif self._ready == state.handle or _accepts(state.port):
            self._ready, status = state.handle, "ready"
        else:
            status = "starting"
        return ViewerView(
            settings=state.settings,
            status=status,
            port=state.port,
            started_at=state.started_at,
            log=log,
        )

    def _log_tail(self) -> str:
        try:
            data = (self._dir / "output.log").read_bytes()[-8192:]
        except OSError:
            return ""
        text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", data.decode("utf-8", errors="replace"))
        return "\n".join(text.splitlines()[-30:])

    def open(self, settings: ViewerSettings) -> ViewerView:
        checkpoint = self._runs.checkpoint(settings.checkpoint)
        engine = settings.checkpoint.run_id.split("~")[0]
        command = build_play_command(
            self._config, engine, settings.task, checkpoint, settings.num_envs
        )
        if problem := engine_problem(self._config, engine):
            raise SettingsError(problem)
        if problem := viser_problem(self._config, engine):
            raise SettingsError(problem)
        with self._lock:
            self._close()
            port = _free_port()
            (self._dir / "output.log").unlink(missing_ok=True)
            write_spec(
                self._dir,
                command,
                engine_config(self._config, engine).root,
                # Viser takes its port from this variable, whichever engine starts it.
                {"_VISER_PORT_OVERRIDE": str(port), "PYTHONPATH": str(LOCAL_ONLY)},
            )
            try:
                handle = self._launcher.start("viewer", self._dir)
            except OSError as error:
                raise SettingsError(f"無法啟動 3D 播放：{error}") from None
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
