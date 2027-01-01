"""The job queue: one training job uses the GPU at a time, the rest wait in order."""

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from sqlalchemy import Engine
from sqlmodel import Field, Session, SQLModel, create_engine, select

from .config import Config
from .engines import (
    SettingsError,
    TrainSettings,
    build_command,
    check_settings,
    engine_problem,
    run_name,
)
from .experiments import Experiments
from .launcher import ANSI, Launcher, LaunchPending, has_launch, recover_launch, write_spec
from .runs import RunLibrary
from .scores import Scorer, ScoreSettings
from .snapshots import SnapshotStore
from .tasks import TaskCatalog
from .viewer import Viewer

log = logging.getLogger(__name__)

JobStatus = Literal["queued", "running", "stopping", "completed", "stopped", "failed"]
ACTIVE = ("running", "stopping")


class Job(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str
    engine: str
    task: str
    settings: str  # TrainSettings as JSON
    status: str = Field(default="queued", index=True)
    created_at: datetime
    started_at: datetime | None = None
    ended_at: datetime | None = None
    exit_code: int | None = None
    error: str | None = None
    handle: str | None = None
    run_id: str | None = None


class JobView(BaseModel):
    id: int
    name: str
    settings: TrainSettings
    status: JobStatus
    created_at: datetime
    started_at: datetime | None
    ended_at: datetime | None
    exit_code: int | None
    error: str | None
    run_id: str | None


class LogChunk(BaseModel):
    text: str
    next_offset: int
    # True when older output was left out.
    skipped: bool


def _now() -> datetime:
    return datetime.now(UTC)


def _aware(value: datetime | None) -> datetime | None:
    """SQLite drops the time zone; everything stored is UTC."""
    return value.replace(tzinfo=UTC) if value and value.tzinfo is None else value


def view(job: Job) -> JobView:
    return JobView(
        id=job.id,
        name=job.name,
        settings=TrainSettings.model_validate_json(job.settings),
        status=job.status,
        created_at=_aware(job.created_at),
        started_at=_aware(job.started_at),
        ended_at=_aware(job.ended_at),
        exit_code=job.exit_code,
        error=job.error,
        run_id=job.run_id,
    )


class JobQueue:
    def __init__(
        self,
        config: Config,
        runs: RunLibrary,
        launcher: Launcher,
        viewer: Viewer,
        scorer: Scorer,
        snapshots: SnapshotStore,
        tasks: TaskCatalog,
        experiments: Experiments,
    ):
        self._experiments = experiments
        self._config = config
        self._runs = runs
        self._launcher = launcher
        self._viewer = viewer
        self._scorer = scorer
        self._snapshots = snapshots
        self._tasks = tasks
        self._jobs_dir = config.server.state_dir / "jobs"
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        self._db: Engine = create_engine(f"sqlite:///{config.server.state_dir / 'workbench.db'}")
        SQLModel.metadata.create_all(self._db)
        # Guards every change of a job's status, from requests and from the worker thread.
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._closing = False
        self._thread: threading.Thread | None = None

    # Worker -----------------------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._work, name="job-queue", daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop watching. Running jobs carry on and are picked up at the next start."""
        self._closing = True
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=10)
        self._db.dispose()

    def _work(self) -> None:
        while not self._closing:
            try:
                self.tick()
                self._scorer.tick()
                self._snapshots.tick()
            except Exception:
                log.exception("Job queue step failed; trying again")
            self._wake.wait(1.0)
            self._wake.clear()

    def tick(self) -> None:
        with self._lock, Session(self._db) as session:
            for job in session.exec(select(Job).where(Job.status.in_(ACTIVE))).all():
                self._watch(job)
                session.add(job)
                session.commit()
            if session.exec(select(Job).where(Job.status.in_(ACTIVE))).first():
                return
            job = session.exec(select(Job).where(Job.status == "queued").order_by(Job.id)).first()
            if job:
                if has_launch(self._dir(job.id)):
                    self._recover(job)
                else:
                    self._launch(job)
                session.add(job)
                session.commit()

    def _recover(self, job: Job) -> None:
        """Take over a launch that was interrupted. Do not start the job a second time."""
        try:
            handle = recover_launch(self._dir(job.id))
        except LaunchPending as error:
            log.warning("Job %s: %s", job.id, error)
            job.error = str(error)
            return
        job.error = None
        if handle:
            job.handle, job.status = handle, "running"
        else:
            job.status, job.ended_at = "failed", _now()
            job.error = "啟動中斷，沒有找到這次訓練的程序，因此沒有重新啟動"

    def _watch(self, job: Job) -> None:
        settings = TrainSettings.model_validate_json(job.settings)
        if job.run_id is None:
            job.run_id = self._runs.find_by_suffix(settings.engine, run_name(settings, job.id))
            if job.run_id:
                self._snapshots.attach(job.id, job.run_id)
        if self._launcher.alive(job.handle):
            if settings.watch and settings.engine == "isaaclab" and job.run_id:
                self._show(job, settings)
            return
        # The wrapper writes this file before it exits, so look only once it is gone.
        try:
            code = json.loads((self._dir(job.id) / "exit.json").read_text())["code"]
        except (OSError, ValueError, KeyError):
            code = None
        job.exit_code, job.ended_at = code, _now()
        if job.status == "stopping":
            job.status = "stopped"
        elif code == 0:
            job.status = "completed"
        else:
            job.status = "failed"
            job.error = (
                "工作意外中斷，沒有留下結束代碼（可能是電腦重新開機或登出）"
                if code is None
                else f"訓練程式以代碼 {code} 結束，原因請看紀錄最後幾行"
            )

        if settings.score and job.status != "failed":
            self._score(job, settings)

    def _show(self, job: Job, settings: TrainSettings) -> None:
        """Open the 3D view once per job, so that closing it is respected."""
        done = self._dir(job.id) / "shown"
        if done.exists():
            return
        try:
            if not self._viewer.watch(job.run_id, settings.task):
                return
        except (OSError, SettingsError) as error:
            log.warning("No 3D view for job %s: %s", job.id, error)
        done.touch()

    def _score(self, job: Job, settings: TrainSettings) -> None:
        checkpoint = self._runs.newest_checkpoint(job.run_id) if job.run_id else None
        # The first checkpoint is saved before any learning.
        if checkpoint is None or checkpoint.file == "model_0.pt":
            return
        try:
            self._scorer.add(ScoreSettings(checkpoint=checkpoint, task=settings.task))
        except (OSError, SettingsError) as error:
            log.warning("No test for job %s: %s", job.id, error)

    def _launch(self, job: Job) -> None:
        settings = TrainSettings.model_validate_json(job.settings)
        job.started_at = _now()
        try:
            setup = self._tasks.setup(settings.engine, settings.task)
            if problem := engine_problem(setup.config, settings.engine):
                raise SettingsError(problem)
            name = run_name(settings, job.id)
            argv, extra_env = build_command(
                setup.config, settings, name, self._checkpoint(settings)
            )
            extra_env |= setup.environment()
            try:
                self._snapshots.before_job(
                    job.id,
                    name,
                    self._tasks.origin(settings.engine, settings.task),
                    argv,
                    extra_env,
                )
            except OSError:  # such as a full disk; the training itself can still work
                log.exception("Could not save the code of job %s", job.id)
            folder = self._dir(job.id)
            write_spec(folder, argv, setup.root, extra_env)
            job.handle = self._launcher.start(str(job.id), folder)
            job.status = "running"
        except LaunchPending as error:
            # Keep it queued and only look for the existing launch on the next tick.
            log.warning("Job %s: %s", job.id, error)
            job.error = str(error)
        except (OSError, SettingsError) as error:
            job.status, job.error, job.ended_at = "failed", str(error), _now()

    def _checkpoint(self, settings: TrainSettings) -> Path | None:
        if settings.checkpoint is None:
            return None
        if not settings.checkpoint.run_id.startswith(f"{settings.engine}~"):
            raise SettingsError("檢查點必須來自同一套訓練框架")
        return self._runs.checkpoint(settings.checkpoint)

    def _dir(self, job_id: int) -> Path:
        return self._jobs_dir / str(job_id)

    # Requests ---------------------------------------------------------------------------------

    def create(self, settings: TrainSettings) -> JobView:
        check_settings(settings)
        self._tasks.origin(settings.engine, settings.task)
        self._checkpoint(settings)
        if problem := engine_problem(self._config, settings.engine):
            raise SettingsError(problem)
        if settings.experiment is not None:
            self._experiments.prepare(settings.experiment)
        with self._lock, Session(self._db) as session:
            job = Job(
                name=settings.name,
                engine=settings.engine,
                task=settings.task,
                settings=settings.model_dump_json(),
                created_at=_now(),
            )
            session.add(job)
            session.commit()
            session.refresh(job)
            result = view(job)
        self._wake.set()
        return result

    def views(self) -> list[JobView]:
        with Session(self._db) as session:
            return [view(job) for job in session.exec(select(Job).order_by(Job.id.desc())).all()]

    def uses(self, run_id: str) -> bool:
        """Whether a job writes to this run, or waits to continue from it."""
        for job in self.views():
            source = job.settings.checkpoint
            if job.status in ACTIVE and job.run_id == run_id:
                return True
            if job.status in ("queued", *ACTIVE) and source and source.run_id == run_id:
                return True
        return False

    def get(self, job_id: int) -> JobView:
        with Session(self._db) as session:
            job = session.get(Job, job_id)
            if job is None:
                raise KeyError(job_id)
            return view(job)

    def stop(self, job_id: int) -> JobView:
        """Cancel a queued job or stop a running one. A finished job is left as it is."""
        with self._lock, Session(self._db) as session:
            job = session.get(Job, job_id)
            if job is None:
                raise KeyError(job_id)
            if job.status == "queued" and has_launch(self._dir(job_id)):
                self._recover(job)
                if job.status == "queued":
                    raise SettingsError("還無法確認訓練是否已啟動，請稍後再停止")
            if job.status == "queued":
                job.status, job.ended_at = "stopped", _now()
            elif job.status == "running":
                self._launcher.stop(job.handle)
                job.status = "stopping"
            session.add(job)
            session.commit()
            session.refresh(job)
            return view(job)

    def log(self, job_id: int, offset: int | None, limit: int = 256 * 1024) -> LogChunk:
        """Output from ``offset`` on, or the last part when no offset is given."""
        self.get(job_id)
        path = self._dir(job_id) / "output.log"
        if not path.is_file():
            return LogChunk(text="", next_offset=0, skipped=False)
        size = path.stat().st_size
        start = min(offset, size) if offset is not None else max(0, size - limit // 4)
        skipped = offset is None and start > 0
        if size - start > limit:
            start, skipped = size - limit, True
        with path.open("rb") as stream:
            stream.seek(start)
            data = stream.read(limit)
        # Hand out whole lines only, so no character or colour code is cut in half.
        end = data.rfind(b"\n") + 1
        text = data[:end].decode("utf-8", errors="replace")
        if skipped:
            text = text.partition("\n")[2]
        text = ANSI.sub("", text).replace("\r\n", "\n")
        return LogChunk(text=text, next_offset=start + end, skipped=skipped)
