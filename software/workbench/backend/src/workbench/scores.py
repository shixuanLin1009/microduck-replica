"""Fixed tests of a checkpoint (walking and pushes, or the skill it was trained for), run one at a time, with a recording of each.

They run beside the job queue: a test takes about a minute, and the next training may already use
the GPU. Results stay in the workbench's own state folder, not in the training folder.
"""

import logging
import os
import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .engines import (
    CheckpointRef,
    EngineId,
    SettingsError,
    build_score_command,
    check_task,
    engine_config,
    engine_problem,
    run_environment,
)
from .launcher import Launcher, log_tail, write_spec
from .recipe import Recipes
from .runs import RunLibrary

log = logging.getLogger(__name__)


class ScoreSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint: CheckpointRef
    task: str


class WalkResult(BaseModel):
    name: str
    # Forward and left [m/s], turn [rad/s].
    command: tuple[float, float, float]
    # Mean over the robots; None when all of them fell at once.
    velocity: tuple[float, float, float] | None
    speed_error: float | None
    turn_error: float | None
    fall_rate: float


class PushResult(BaseModel):
    side: Literal["front", "back", "left", "right"]
    force: float
    fall_rate: float


class SkillResult(BaseModel):
    kind: Literal["standup", "kick", "hop", "flip", "tumble", "dance", "other"]
    # Share of the robots that did the whole skill and then stood.
    success_rate: float
    # Shares of the robots, and medians such as the height of a jump, by name.
    metrics: dict[str, float]
    # Objects in the scene, such as the ball to kick or the plate that throws the robot up.
    things: list[str] = []


class ScoreResult(BaseModel):
    robots_per_test: int
    seconds: float
    push_seconds: float
    walks: list[WalkResult]
    pushes: list[PushResult]
    # For a skill other than walking, which has no walking and push tests.
    skill: SkillResult | None = None


class RecordedPush(BaseModel):
    side: Literal["front", "back", "left", "right"]
    force: float  # N
    start: float  # s
    seconds: float


class Thing(BaseModel):
    """An object that a skill needs, such as the ball to kick."""

    name: str
    shape: Literal["ball", "box"]
    # Radius, or the length of each side [m].
    size: list[float]


class Motion(BaseModel):
    """One robot of one test. Every list has one entry per frame."""

    test: str
    fps: float
    command: tuple[float, float, float]
    push: RecordedPush | None
    # When it fell [s]; the recording ends there.
    fell_at: float | None
    bodies: list[str]
    # Position [m] and quaternion x, y, z, w of each body, one after the other.
    poses: list[list[float]]
    things: list[Thing] = []
    # The same for each thing.
    thing_poses: list[list[float]] = []
    velocity: list[tuple[float, float, float]]
    terms: list[str]
    # Reward per second of each term before its weight.
    rewards: list[list[float]]


class ScoreSummary(BaseModel):
    speed_error: float | None
    turn_error: float | None
    walk_fall_rate: float | None
    push_fall_rate: float | None
    success_rate: float | None


class ScoreView(BaseModel):
    settings: ScoreSettings
    status: Literal["queued", "running", "completed", "failed"]
    created_at: datetime
    summary: ScoreSummary | None
    result: ScoreResult | None
    # Names of the recorded tests. Empty for results from before recording was added.
    motions: list[str]
    # The end of the output, only after a failure.
    log: str


class _State(BaseModel):
    settings: ScoreSettings
    created_at: datetime
    handle: str | None = None
    error: str | None = None


def summarize(result: ScoreResult) -> ScoreSummary:
    def mean(values: list[float | None]) -> float | None:
        known = [value for value in values if value is not None]
        return fmean(known) if known else None

    return ScoreSummary(
        speed_error=mean([walk.speed_error for walk in result.walks]),
        turn_error=mean([walk.turn_error for walk in result.walks]),
        walk_fall_rate=mean([walk.fall_rate for walk in result.walks]),
        push_fall_rate=mean([push.fall_rate for push in result.pushes]),
        success_rate=result.skill.success_rate if result.skill else None,
    )


def _engine(ref: CheckpointRef) -> EngineId:
    return ref.run_id.split("~")[0]


class Scorer:
    def __init__(self, runs: RunLibrary, recipes: Recipes, launcher: Launcher, state_dir: Path):
        self._recipes = recipes
        self._runs = runs
        self._launcher = launcher
        self._root = state_dir / "scores"
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _dir(self, ref: CheckpointRef) -> Path:
        return self._root / ref.run_id / ref.file.removesuffix(".pt")

    def _states(self, run_id: str = "*") -> list[tuple[Path, _State]]:
        found = []
        for path in self._root.glob(f"{run_id}/*/state.json"):
            try:
                state = _State.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            found.append((path.parent, state))
        return sorted(found, key=lambda item: item[1].created_at)

    def _status(self, folder: Path, state: _State) -> str:
        if state.error:
            return "failed"
        if state.handle is None:
            return "queued"
        if (folder / "result.json").is_file():
            return "completed"
        return "running" if self._launcher.alive(state.handle) else "failed"

    def add(self, settings: ScoreSettings) -> ScoreView:
        """Queue a test. A finished one for the same checkpoint is replaced."""
        ref = settings.checkpoint
        self._runs.checkpoint(ref)
        engine = _engine(ref)
        config, _ = self._recipes.setup(ref.run_id, settings.task)
        check_task(config, engine, settings.task)
        if problem := engine_problem(config, engine):
            raise SettingsError(problem)
        folder = self._dir(ref)
        with self._lock:
            for known, state in self._states(ref.run_id):
                if known == folder and self._status(folder, state) in ("queued", "running"):
                    return self._view(folder, state)
            folder.mkdir(parents=True, exist_ok=True)
            for name in ("result.json", "output.log"):
                (folder / name).unlink(missing_ok=True)
            shutil.rmtree(folder / "motions", ignore_errors=True)
            state = _State(settings=settings, created_at=datetime.now(UTC))
            self._save(folder, state)
        return self._view(folder, state)

    @staticmethod
    def _save(folder: Path, state: _State) -> None:
        temporary = folder / "state.tmp"
        temporary.write_text(state.model_dump_json(), encoding="utf-8")
        temporary.replace(folder / "state.json")

    def tick(self) -> None:
        """Start the oldest waiting test when none is running."""
        with self._lock:
            states = [
                (folder, state, self._status(folder, state)) for folder, state in self._states()
            ]
            if any(status == "running" for *_, status in states):
                return
            for folder, state, status in states:
                if status == "queued":
                    self._launch(folder, state)
                    return

    def _launch(self, folder: Path, state: _State) -> None:
        try:
            checkpoint = self._runs.checkpoint(state.settings.checkpoint)
            engine = _engine(state.settings.checkpoint)
            task = state.settings.task
            config, first = self._recipes.setup(state.settings.checkpoint.run_id, task)
            command = build_score_command(config, engine, task, checkpoint, folder)
            env = run_environment(checkpoint.parent)
            if first:
                env["PYTHONPATH"] = os.pathsep.join(map(str, first))
            write_spec(folder, command, engine_config(config, engine).root, env)
            state.handle = self._launcher.start("score", folder)
        except (OSError, SettingsError) as error:
            state.error = str(error)
        self._save(folder, state)

    def _view(self, folder: Path, state: _State) -> ScoreView:
        status, result, output = self._status(folder, state), None, ""
        if status == "completed":
            try:
                result = ScoreResult.model_validate_json((folder / "result.json").read_bytes())
            except ValueError:
                log.exception("Unreadable score in %s", folder)
                status = "failed"
        if status == "failed":
            output = state.error or log_tail(folder / "output.log")
        return ScoreView(
            settings=state.settings,
            status=status,
            created_at=state.created_at,
            summary=summarize(result) if result else None,
            result=result,
            motions=sorted(p.stem for p in folder.glob("motions/*.json")) if result else [],
            log=output,
        )

    def views(self) -> list[ScoreView]:
        """Newest first."""
        return [self._view(folder, state) for folder, state in reversed(self._states())]

    def uses(self, run_id: str) -> bool:
        """Whether a test of this run waits or runs."""
        return any(
            self._status(folder, state) in ("queued", "running")
            for folder, state in self._states(run_id)
        )

    def motion(self, ref: CheckpointRef, test: str) -> bytes:
        """The recording as JSON, in the form of ``Motion``."""
        self._runs.checkpoint(ref)
        path = self._dir(ref) / "motions" / f"{test}.json"
        try:
            return path.read_bytes()
        except OSError:
            raise KeyError(test) from None
