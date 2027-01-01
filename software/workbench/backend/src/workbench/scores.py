"""Fixed tests of a checkpoint (walking and pushes, or the skill it was trained for), run one at a time, with a recording of each.

They run beside the job queue: a test takes about a minute, and the next training may already use
the GPU. Results are kept in ``evaluation/<checkpoint>`` of the run's folder.
"""

import logging
import shutil
import threading
import uuid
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
    engine_problem,
    run_environment,
)
from .launcher import Launcher, LaunchPending, has_launch, log_tail, recover_launch, write_spec
from .recipe import Recipes
from .runs import EVALUATION, RunLibrary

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
    # Share of the robots that did the whole skill and then stood.
    success_rate: float
    # Shares of the robots, and medians such as the height of a jump, by name.
    metrics: dict[str, float | None]
    # Title and unit of the numbers, and titles of the ways to start, from the task package.
    titles: dict[str, tuple[str, str]] = {}
    starts: dict[str, str] = {}
    note: str = ""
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
    # The result shown is from an earlier test, because the latest one has not succeeded.
    previous_result: bool = False
    result_created_at: datetime | None = None


class _Saved(BaseModel):
    settings: ScoreSettings
    created_at: datetime
    # Relative to the folder of the checkpoint. Empty for tests of older versions.
    directory: str = ""


class _State(BaseModel):
    settings: ScoreSettings
    created_at: datetime
    handle: str | None = None
    error: str | None = None
    attempt: str | None = None
    finished: Literal["completed", "failed"] | None = None
    previous: _Saved | None = None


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


def _work(folder: Path, state: _State) -> Path:
    return folder / state.attempt if state.attempt else folder


class Scorer:
    def __init__(self, runs: RunLibrary, recipes: Recipes, launcher: Launcher):
        self._recipes = recipes
        self._runs = runs
        self._launcher = launcher
        self._lock = threading.RLock()

    def _dir(self, ref: CheckpointRef) -> Path:
        return self._runs.path(ref.run_id) / EVALUATION / ref.file.removesuffix(".pt")

    def _states(self, run_id: str | None = None) -> list[tuple[Path, _State]]:
        if run_id is None:
            runs = [(self._runs.run_id(engine, run), run) for engine, run in self._runs.folders()]
        else:
            runs = [(run_id, self._runs.path(run_id))]
        found = []
        for known_as, run in runs:
            for path in run.glob(f"{EVALUATION}/*/state.json"):
                try:
                    state = _State.model_validate_json(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                # The run may have been moved to another experiment since.
                for saved in filter(None, (state, state.previous)):
                    saved.settings.checkpoint.run_id = known_as
                found.append((path.parent, state))
        return sorted(found, key=lambda item: item[1].created_at)

    def _status(self, folder: Path, state: _State) -> str:
        if state.finished:
            return state.finished
        if state.error:
            return "failed"
        if state.handle is None:
            if state.attempt and has_launch(_work(folder, state)):
                return "running"  # the launch is being checked; nothing else may start
            return "queued"
        if state.attempt is None:
            # Written by an older version of the workbench.
            if (folder / "result.json").is_file():
                return "completed"
            return "running" if self._launcher.alive(state.handle) else "failed"
        return "running"

    def _saved(self, folder: Path, state: _State) -> _Saved | None:
        """The latest successful result, which stays until another test succeeds."""
        if self._status(folder, state) == "completed":
            work = _work(folder, state)
            try:
                ScoreResult.model_validate_json((work / "result.json").read_bytes())
            except (OSError, ValueError):
                return state.previous
            return _Saved(
                settings=state.settings,
                created_at=state.created_at,
                directory=state.attempt or "",
            )
        return state.previous

    def add(self, settings: ScoreSettings) -> ScoreView:
        """Queue a test. The earlier result stays until this one succeeds."""
        ref = settings.checkpoint
        self._runs.checkpoint(ref)
        engine = _engine(ref)
        config = self._recipes.setup(ref.run_id, settings.task).config
        if problem := engine_problem(config, engine):
            raise SettingsError(problem)
        folder = self._dir(ref)
        with self._lock:
            previous = None
            old = None
            for known, state in self._states(ref.run_id):
                if known == folder:
                    if self._status(folder, state) in ("queued", "running"):
                        return self._view(folder, state)
                    if (
                        state.attempt is None
                        and state.finished is None
                        and state.handle
                        and self._launcher.alive(state.handle)
                    ):
                        return self._view(folder, state)
                    previous = self._saved(folder, state)
                    old = state
            folder.mkdir(parents=True, exist_ok=True)
            attempt = f"attempts/{uuid.uuid4().hex}"
            (folder / attempt).mkdir(parents=True)
            state = _State(
                settings=settings,
                created_at=datetime.now(UTC),
                attempt=attempt,
                previous=previous,
            )
            self._save(folder, state)
            if old is not None:
                self._clean(folder, {attempt, previous.directory if previous else attempt})
            return self._view(folder, state)

    @staticmethod
    def _clean(folder: Path, keep: set[str]) -> None:
        """Remove results that are no longer shown. Only called after the state was saved."""
        try:
            if "" not in keep:
                for name in (
                    "result.json",
                    "result.tmp",
                    "output.log",
                    "spec.json",
                    "exit.json",
                    "launch.json",
                    "launch.lock",
                ):
                    (folder / name).unlink(missing_ok=True)
                shutil.rmtree(folder / "motions", ignore_errors=True)
            attempts = folder / "attempts"
            if attempts.is_dir():
                for path in attempts.iterdir():
                    if path.is_dir() and f"attempts/{path.name}" not in keep:
                        shutil.rmtree(path, ignore_errors=True)
        except OSError:
            log.exception("Could not remove old tests in %s", folder)

    @staticmethod
    def _save(folder: Path, state: _State) -> None:
        temporary = folder / "state.tmp"
        temporary.write_text(state.model_dump_json(), encoding="utf-8")
        temporary.replace(folder / "state.json")

    def _settle(self, folder: Path, state: _State) -> None:
        """Recover an interrupted launch, or record how an ended test went."""
        if state.finished or state.error:
            return
        work = _work(folder, state)
        if state.handle is None:
            if not (state.attempt and has_launch(work)):
                return
            try:
                handle = recover_launch(work)
            except LaunchPending as error:
                log.warning("Test in %s: %s", folder, error)
                return
            if handle is None:
                state.error = "評估啟動中斷，沒有找到這次評估的程序，因此沒有重新啟動"
                state.finished = "failed"
                self._save(folder, state)
                return
            state.handle = handle
            self._save(folder, state)
        if self._launcher.alive(state.handle):
            return
        try:
            ScoreResult.model_validate_json((work / "result.json").read_bytes())
        except FileNotFoundError:
            state.finished = "failed"
        except (OSError, ValueError):
            log.exception("Unreadable score in %s", work)
            state.finished = "failed"
            output = log_tail(work / "output.log")
            state.error = "\n".join(filter(None, ["評估結果無法讀取", output]))
        else:
            # The result is written last, in one step. Simulators may exit badly while closing.
            state.finished = "completed"
            state.previous = None
        self._save(folder, state)
        if state.finished == "completed" and state.attempt:
            self._clean(folder, {state.attempt})

    def tick(self) -> None:
        """Start the oldest waiting test when none is running."""
        with self._lock:
            for folder, state in self._states():
                self._settle(folder, state)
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
            if state.attempt is None:
                # Queued by an older version.
                state.attempt = f"attempts/{uuid.uuid4().hex}"
                (folder / state.attempt).mkdir(parents=True)
                self._save(folder, state)
            work = _work(folder, state)
            checkpoint = self._runs.checkpoint(state.settings.checkpoint)
            engine = _engine(state.settings.checkpoint)
            task = state.settings.task
            setup = self._recipes.setup(state.settings.checkpoint.run_id, task)
            command = build_score_command(setup.config, engine, task, checkpoint, work)
            env = setup.test_environment() | run_environment(checkpoint.parent)
            write_spec(work, command, setup.root, env)
            state.handle = self._launcher.start("score", work)
        except LaunchPending as error:
            log.warning("Test in %s: %s", folder, error)
        except (OSError, SettingsError) as error:
            state.error = str(error)
        self._save(folder, state)

    def _view(self, folder: Path, state: _State) -> ScoreView:
        status, result, output = self._status(folder, state), None, ""
        saved = None
        if status == "completed":
            work = _work(folder, state)
            try:
                result = ScoreResult.model_validate_json((work / "result.json").read_bytes())
                saved = _Saved(
                    settings=state.settings,
                    created_at=state.created_at,
                    directory=state.attempt or "",
                )
            except (OSError, ValueError):
                log.exception("Unreadable score in %s", work)
                status = "failed"
        if status == "failed":
            output = state.error or log_tail(_work(folder, state) / "output.log")
        previous = False
        if result is None and state.previous is not None:
            try:
                result = ScoreResult.model_validate_json(
                    (folder / state.previous.directory / "result.json").read_bytes()
                )
                saved = state.previous
                previous = True
            except (OSError, ValueError):
                log.exception("Unreadable earlier score in %s", folder)
        return ScoreView(
            settings=state.settings,
            status=status,
            created_at=state.created_at,
            summary=summarize(result) if result else None,
            result=result,
            motions=(
                sorted(p.stem for p in (folder / saved.directory / "motions").glob("*.json"))
                if saved
                else []
            ),
            log=output,
            previous_result=previous,
            result_created_at=saved.created_at if saved else None,
        )

    def views(self) -> list[ScoreView]:
        """Newest first."""
        with self._lock:
            return [self._view(folder, state) for folder, state in reversed(self._states())]

    def uses(self, run_id: str) -> bool:
        """Whether a test of this run waits or runs."""
        with self._lock:
            return any(
                self._status(folder, state) in ("queued", "running")
                for folder, state in self._states(run_id)
            )

    def motion(self, ref: CheckpointRef, test: str) -> bytes:
        """The recording as JSON, in the form of ``Motion``."""
        self._runs.checkpoint(ref)
        folder = self._dir(ref)
        with self._lock:
            try:
                state = _State.model_validate_json(
                    (folder / "state.json").read_text(encoding="utf-8")
                )
                saved = self._saved(folder, state)
                if saved is None:
                    raise KeyError(test)
                return (folder / saved.directory / "motions" / f"{test}.json").read_bytes()
            except (OSError, ValueError):
                raise KeyError(test) from None
