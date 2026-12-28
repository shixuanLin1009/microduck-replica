"""HTTP interface. ``/api/docs`` lists every endpoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParameter
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from .access import AccessMiddleware
from .config import WORKBENCH_DIR, Config
from .continuation import Continuation, continuation
from .engines import (
    ENGINE_LABELS,
    CheckpointRef,
    EngineId,
    SettingsError,
    TrainSettings,
    engine_problem,
)
from .engines import engine_config as get_engine_config
from .environment import Environment, Environments
from .jobs import JobQueue, JobView, LogChunk
from .launcher import make_launcher
from .models import ModelDetail, ModelError, ModelFile, ModelLibrary
from .proxy import make_router
from .recipe import Comparison, Recipe, Recipes
from .robot import RobotModel
from .runs import MetricSeries, RewardTerm, RunDetail, RunLibrary, RunSummary
from .scores import Motion, Scorer, ScoreSettings, ScoreView
from .snapshots import SnapshotStore, SnapshotView
from .system import SystemStatus, read_system
from .tasks import TaskCatalog, TaskInfo
from .viewer import Command, Viewer, ViewerSettings, ViewerView

FRONTEND = WORKBENCH_DIR / "frontend" / "dist"


class EngineInfo(BaseModel):
    id: EngineId
    label: str
    root: str
    tasks: list[TaskInfo]
    problem: str | None


class MenuView(BaseModel):
    port: int | None


class RunChange(BaseModel):
    hidden: bool


class RewardDefaults(BaseModel):
    """Reward weights of a task, read from the newest run that did not change them."""

    run_id: str | None
    run_name: str | None
    run_started_at: datetime | None
    terms: list[RewardTerm]


def create_app(config: Config, frontend: Path = FRONTEND) -> FastAPI:
    config.server.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    runs = RunLibrary(config)
    launcher = make_launcher(config.server.launcher)
    snapshots = SnapshotStore(config, runs)
    catalog = TaskCatalog(config)
    recipes = Recipes(config, runs, snapshots, catalog)
    viewer = Viewer(runs, recipes, launcher, config.server.state_dir)
    scorer = Scorer(runs, recipes, launcher, config.server.state_dir)
    environments = Environments(recipes)
    jobs = JobQueue(config, runs, launcher, viewer, scorer, snapshots, catalog)
    models = ModelLibrary(config)
    robot = RobotModel(config.robot.model)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        jobs.start()
        yield
        jobs.close()

    app = FastAPI(
        title="Microduck workbench",
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )

    # Curves, parts and the page itself shrink to half or less, which matters over Tailscale.
    # Added first, so it is innermost: the check below hides an answer's size from what is outside.
    app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=4)

    # The page can start programs, so other web sites must not be able to use it. The host check
    # defeats DNS rebinding; the origin check defeats requests sent from another site.
    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        writes = request.method not in ("GET", "HEAD")
        if writes and origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "不接受其他網站送來的請求"}, status_code=403)
        return await call_next(request)

    hosts = {"127.0.0.1", "localhost", config.server.host, *config.server.allowed_hosts}
    app.add_middleware(AccessMiddleware, hosts=hosts)

    @app.exception_handler(ModelError)
    @app.exception_handler(SettingsError)
    async def bad_settings(_request: Request, error: ValueError):
        return JSONResponse({"detail": str(error)}, status_code=422)

    @app.exception_handler(KeyError)
    async def not_found(_request: Request, _error: KeyError):
        return JSONResponse({"detail": "找不到這筆資料"}, status_code=404)

    @app.get("/api/engines")
    def list_engines() -> list[EngineInfo]:
        return [
            EngineInfo(
                id=engine,
                label=label,
                root=str(get_engine_config(config, engine).root),
                tasks=catalog.tasks(engine),
                problem=engine_problem(config, engine),
            )
            for engine, label in ENGINE_LABELS.items()
        ]

    @app.get("/api/system")
    def system() -> SystemStatus:
        return read_system(config)

    @app.get("/api/jobs")
    def list_jobs() -> list[JobView]:
        return jobs.views()

    @app.post("/api/jobs", status_code=201)
    def create_job(settings: TrainSettings) -> JobView:
        return jobs.create(settings)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: int) -> JobView:
        return jobs.get(job_id)

    @app.post("/api/jobs/{job_id}/stop")
    def stop_job(job_id: int) -> JobView:
        return jobs.stop(job_id)

    @app.get("/api/jobs/{job_id}/log")
    def job_log(job_id: int, offset: Annotated[int | None, Query(ge=0)] = None) -> LogChunk:
        return jobs.log(job_id, offset)

    def with_tasks(found: list[RunSummary]) -> list[RunSummary]:
        """mjlab runs do not name their task; for runs started here the job knows it."""
        tasks = {job.run_id: job.settings.task for job in jobs.views() if job.run_id}
        named = []
        for run in found:
            task = run.task or tasks.get(run.id)
            title = catalog.title(run.engine, task) if task else None
            named.append(run.model_copy(update={"task": task, "task_title": title}))
        return named

    @app.get("/api/runs")
    def list_runs() -> list[RunSummary]:
        return with_tasks(runs.summaries())

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> RunDetail:
        detail = runs.detail(run_id)
        return detail.model_copy(update={"summary": with_tasks([detail.summary])[0]})

    @app.patch("/api/runs/{run_id}", status_code=204)
    def change_run(run_id: str, change: RunChange) -> None:
        runs.hide(run_id, change.hidden)

    @app.get("/api/runs/{run_id}/continuation")
    def get_continuation(run_id: str) -> Continuation:
        """Settings of an earlier training, to continue from one of its checkpoints."""
        return continuation(run_id, runs, jobs, scorer, recipes)

    @app.delete("/api/runs/{run_id}", status_code=204)
    def delete_run(run_id: str) -> None:
        """Move a run to the trash of this PC. Refused while something uses it."""
        if jobs.uses(run_id):
            raise SettingsError("這筆訓練還在跑，或有排隊中的工作要從它接續，所以沒有刪除")
        if (view := viewer.view()) and view.settings.checkpoint.run_id == run_id:
            raise SettingsError("這筆訓練正開著即時操控，請先關閉再刪除")
        if scorer.uses(run_id):
            raise SettingsError("這筆訓練正在評估，請等評估完成再刪除")
        runs.trash(run_id)

    @app.get("/api/runs/{run_id}/metrics")
    def run_metrics(
        run_id: str,
        tag: Annotated[list[str], Query(max_length=64)],
        max_points: Annotated[int, Query(ge=10, le=5000)] = 800,
    ) -> list[MetricSeries]:
        return runs.metrics(run_id, tag, max_points)

    def task_of(run_id: str) -> str | None:
        return with_tasks([runs.detail(run_id).summary])[0].task

    @app.get("/api/recipe")
    def current_recipe(engine: EngineId, task: str) -> Recipe:
        """How the code on disk now would train. Slow after a change to the code."""
        return recipes.current(engine, task)

    @app.get("/api/runs/{run_id}/recipe")
    def run_recipe(run_id: str) -> Recipe:
        return recipes.of_run(run_id, task_of(run_id))

    @app.get("/api/environment")
    def current_environment(engine: EngineId, task: str) -> Environment:
        """The simulated world that the code on disk now gives. Slow after a change to the code."""
        return environments.current(engine, task)

    @app.get("/api/runs/{run_id}/environment")
    def run_environment(run_id: str) -> Environment:
        """The simulated world that a run was trained in."""
        return environments.of_run(run_id, task_of(run_id))

    @app.get("/api/runs/{run_id}/code")
    def run_code(run_id: str) -> SnapshotView:
        """The code that was saved when the run started."""
        return snapshots.view(run_id)

    @app.get("/api/runs/{run_id}/code/file")
    def run_code_file(run_id: str, name: str) -> str:
        return snapshots.text(run_id, name)

    @app.get("/api/runs/{run_id}/code.zip", response_class=Response)
    def run_code_archive(run_id: str) -> Response:
        name = run_id.split("~")[-1]
        return Response(
            snapshots.archive(run_id),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{name}-code.zip"'},
        )

    @app.get("/api/runs/{run_id}/changes")
    def run_changes(run_id: str, after: str | None = None) -> Comparison:
        """What changed from this run to another one, or to the code on disk now."""
        return recipes.compare(run_id, after, task_of(run_id))

    @app.get("/api/reward-defaults")
    def reward_defaults(engine: EngineId, task: str) -> RewardDefaults:
        changed = {job.run_id for job in jobs.views() if job.settings.reward_weights}
        for run in with_tasks(runs.summaries()):
            matches = run.engine == engine and run.task == task and run.id not in changed
            if matches and (terms := runs.rewards(run.id)):
                return RewardDefaults(
                    run_id=run.id,
                    run_name=run.name,
                    run_started_at=run.started_at,
                    terms=terms,
                )
        return RewardDefaults(run_id=None, run_name=None, run_started_at=None, terms=[])

    @app.get("/api/viewer")
    def get_viewer() -> ViewerView | None:
        return viewer.view()

    @app.post("/api/viewer", status_code=201)
    def open_viewer(settings: ViewerSettings) -> ViewerView:
        """Open a checkpoint in 3D. A viewer that is already open is closed first."""
        return viewer.open(settings)

    @app.post("/api/viewer/close", status_code=204)
    def close_viewer() -> None:
        viewer.close()

    @app.post("/api/viewer/command", status_code=204)
    def command_robot(command: Command) -> None:
        viewer.send(command)

    @app.get("/api/scores")
    def list_scores() -> list[ScoreView]:
        """Tests of checkpoints, newest first."""
        return scorer.views()

    @app.post("/api/scores", status_code=201)
    def add_score(settings: ScoreSettings) -> ScoreView:
        return scorer.add(settings)

    @app.get("/api/scores/{run_id}/{file}/motions/{test}", response_model=Motion)
    def get_motion(
        run_id: str,
        file: Annotated[str, PathParameter(pattern=r"^model_\d+\.pt$")],
        test: Annotated[str, PathParameter(pattern=r"^[a-z0-9_.]+$")],
    ) -> Response:
        """How one robot moved in one test."""
        data = scorer.motion(CheckpointRef(run_id=run_id, file=file), test)
        return Response(data, media_type="application/json")

    @app.get("/api/robot.glb", response_class=Response)
    def robot_model(request: Request) -> Response:
        """The robot's parts, with one node per body."""
        headers = {"ETag": robot.version(), "Cache-Control": "no-cache"}
        if request.headers.get("if-none-match", "").removeprefix("W/") == headers["ETag"]:
            return Response(status_code=304, headers=headers)
        return Response(robot.glb(), media_type="model/gltf-binary", headers=headers)

    @app.get("/api/menu")
    def menu() -> MenuView:
        """Where the menu of all services on this PC listens."""
        return MenuView(port=config.server.menu_port or None)

    @app.get("/api/models")
    def list_models() -> list[ModelFile]:
        return models.files()

    @app.get("/api/models/{file_id}")
    def get_model(file_id: str) -> ModelDetail:
        return models.detail(file_id)

    @app.get("/api/models/{file_id}/parts/{index}.stl", response_class=Response)
    def part_stl(file_id: str, index: int) -> Response:
        return Response(models.stl(file_id, index), media_type="model/stl")

    app.include_router(make_router(viewer.port))

    @app.get("/{path:path}", include_in_schema=False)
    def page(path: str) -> FileResponse:
        if path.startswith("api/"):
            raise HTTPException(404)
        root = frontend.resolve()
        file = (root / path).resolve()
        if path and file.is_relative_to(root) and file.is_file():
            # The build puts a hash of the content in these names, so they never change.
            built = file.parent == root / "assets"
            kept = "public, max-age=31536000, immutable" if built else "no-cache"
            return FileResponse(file, headers={"Cache-Control": kept})
        if not (root / "index.html").is_file():
            raise HTTPException(503, "前端還沒有建置，請執行 start.sh")
        return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})

    return app
