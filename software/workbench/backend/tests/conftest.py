import sys
import time
from pathlib import Path

import fake_project
import pytest
from fastapi.testclient import TestClient

from workbench.app import create_app
from workbench.config import Config

FAKE = Path(__file__).with_name("fake_train.py")
FAKE_PLAY = Path(__file__).with_name("fake_play.py")
ISAAC_TASK = "Replica-Velocity-Flat-MicroDuck-HD1910"
MJLAB_TASK = "Mjlab-Velocity-Flat-MicroDuck-HD1910"


@pytest.fixture
def config(tmp_path) -> Config:
    engines = {}
    for engine in ("isaaclab", "mjlab"):
        (tmp_path / engine).mkdir()
        engines[engine] = {
            "root": tmp_path / engine,
            "command": [sys.executable, str(FAKE), engine],
            "play_command": [sys.executable, str(FAKE_PLAY)],
        }
    fake_project.write(tmp_path / "isaaclab", tmp_path / "project")
    fake_project.write_mjlab(tmp_path / "mjlab")
    robot = {"model": tmp_path / "robot" / "robot_walk.xml"}
    server = {"state_dir": tmp_path / "state", "launcher": "process"}
    return Config.model_validate(
        {
            "server": server,
            "engines": engines,
            "models": {"folders": [tmp_path / "cad"]},
            "robot": robot,
        }
    ).resolved()


@pytest.fixture
def client(config):
    with TestClient(
        create_app(config), base_url="http://127.0.0.1:8200", client=("127.0.0.1", 5)
    ) as client:
        yield client
        client.post("/api/viewer/close")


def settings(**changes) -> dict:
    base = {
        "engine": "isaaclab",
        "task": ISAAC_TASK,
        "name": "Test run",
        "num_envs": 64,
        "max_iterations": 6,
        "watch": False,  # the 3D view would outlive the test
    }
    return base | changes


def wait_for(client, job_id: int, *statuses: str, timeout: float = 20) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in statuses:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} is {job['status']}, expected {statuses}")
