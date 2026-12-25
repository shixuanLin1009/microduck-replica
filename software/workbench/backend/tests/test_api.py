import json
import os
import signal
import subprocess
import time

from conftest import MJLAB_TASK, settings, wait_for
from fastapi.testclient import TestClient

from workbench.app import create_app


def create(client, **changes) -> int:
    response = client.post("/api/jobs", json=settings(**changes))
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_job_runs_and_its_results_can_be_read(client):
    job = wait_for(client, create(client, mass_kg=0.9), "completed")
    assert job["exit_code"] == 0

    log = client.get(f"/api/jobs/{job['id']}/log").json()
    assert "mass 0.9" in log["text"] and "Learning iteration 5/6" in log["text"]
    assert "\x1b" not in log["text"]
    again = client.get(f"/api/jobs/{job['id']}/log", params={"offset": log["next_offset"]}).json()
    assert again["text"] == ""

    [run] = client.get("/api/runs").json()
    assert run["id"] == job["run_id"]
    assert (run["iteration"], run["iterations_planned"], run["checkpoints"]) == (6, 6, 2)

    detail = client.get(f"/api/runs/{run['id']}").json()
    assert [c["iteration"] for c in detail["checkpoints"]] == [5, 0]
    assert {r["name"]: r["scheduled"] for r in detail["rewards"]} == {
        "track_lin_vel": False,
        "air_time": False,
        "action_rate_l2": True,
        "head_bias": False,
        "gone": False,
    }
    tags = {"tag": ["Training/mean_reward", "Loss/value", "missing"]}
    reward, loss = client.get(f"/api/runs/{run['id']}/metrics", params=tags).json()
    assert len(reward["values"]) == 6
    assert loss["values"][0] is None  # NaN is not valid JSON


def test_failed_job_is_reported(client):
    job = wait_for(client, create(client, name="crash"), "failed")
    assert job["exit_code"] == 1 and "代碼 1" in job["error"]
    assert "simulated failure" in client.get(f"/api/jobs/{job['id']}/log").json()["text"]


def test_queue_order_stop_and_cancel(client):
    first = create(client, name="slow", max_iterations=500)
    second = create(client, name="second")
    third = create(client, name="third")
    wait_for(client, first, "running")
    time.sleep(0.5)
    assert client.get(f"/api/jobs/{second}").json()["status"] == "queued"

    assert client.post(f"/api/jobs/{third}/stop").json()["status"] == "stopped"
    assert client.post(f"/api/jobs/{first}/stop").json()["status"] == "stopping"
    wait_for(client, first, "stopped")
    wait_for(client, second, "completed")
    assert client.get(f"/api/jobs/{third}").json()["status"] == "stopped"


def test_running_job_survives_a_backend_restart(config):
    with TestClient(
        create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 5)
    ) as client:
        job_id = create(client, name="slow", max_iterations=15)
        wait_for(client, job_id, "running")
    with TestClient(
        create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 5)
    ) as client:
        assert client.get(f"/api/jobs/{job_id}").json()["status"] == "running"
        job = wait_for(client, job_id, "completed")
        assert job["exit_code"] == 0 and job["run_id"]


def test_killed_job_is_reported(client, config):
    job_id = create(client, name="slow", max_iterations=500)
    wait_for(client, job_id, "running")
    wrapper = f"job_wrapper.py {config.server.state_dir}/jobs/{job_id}"
    pid = int(subprocess.check_output(["pgrep", "-f", wrapper], text=True).split()[0])
    os.killpg(pid, signal.SIGKILL)
    job = wait_for(client, job_id, "failed")
    assert job["exit_code"] is None and "意外中斷" in job["error"]


def test_continue_from_checkpoint(client, config):
    run_id = wait_for(client, create(client), "completed")["run_id"]
    checkpoint = {"run_id": run_id, "file": "model_5.pt"}
    job_id = create(client, name="more", checkpoint=checkpoint)
    wait_for(client, job_id, "completed")
    spec = json.loads((config.server.state_dir / "jobs" / str(job_id) / "spec.json").read_text())
    assert "env" not in spec  # it can hold tokens
    path = spec["argv"][spec["argv"].index("--checkpoint") + 1]
    assert path.endswith("_test_run_wb1/model_5.pt")

    missing = checkpoint | {"file": "model_99.pt"}
    assert client.post("/api/jobs", json=settings(checkpoint=missing)).status_code == 422
    other = settings(engine="mjlab", task=MJLAB_TASK, checkpoint=checkpoint)
    assert client.post("/api/jobs", json=other).status_code == 422


def test_reward_defaults_skip_runs_that_changed_them(client):
    query = {"engine": "mjlab", "task": MJLAB_TASK}
    assert client.get("/api/reward-defaults", params=query).json()["terms"] == []
    mjlab = {"engine": "mjlab", "task": MJLAB_TASK}
    plain = wait_for(client, create(client, **mjlab), "completed")
    wait_for(client, create(client, **mjlab, reward_weights={"air_time": 9.0}), "completed")
    defaults = client.get("/api/reward-defaults", params=query).json()
    assert defaults["run_id"] == plain["run_id"]
    assert {t["name"] for t in defaults["terms"]} == {
        "track_lin_vel",
        "air_time",
        "action_rate_l2",
        "head_bias",
        "gone",
    }


def test_other_sites_are_refused(client):
    body = settings()
    evil = {"origin": "http://evil.example"}
    assert client.post("/api/jobs", json=body, headers=evil).status_code == 403
    assert client.get("/api/jobs", headers={"host": "evil.example"}).status_code == 400
    for host in ("192.168.1.5:8200", "100.63.0.1", "x.ts.net.evil.example"):
        assert client.get("/api/jobs", headers={"host": host}).status_code == 400
    for host in ("100.101.102.103", "pc.tail1234.ts.net:8200", "[fd7a:115c:a1e0::1]:8200"):
        assert client.get("/api/jobs", headers={"host": host}).status_code == 200
    same = {"origin": "http://127.0.0.1:8200"}
    assert client.post("/api/jobs", json=body, headers=same).status_code == 201


def test_paths_cannot_leave_the_log_folder(client):
    for run_id in ("isaaclab~..~..", "isaaclab~a~b", "other~a~b", "isaaclab~%2e%2e~x"):
        assert client.get(f"/api/runs/{run_id}").status_code == 404


def test_large_answers_are_compressed_and_built_files_are_kept(config, tmp_path):
    (tmp_path / "dist/assets").mkdir(parents=True)
    (tmp_path / "dist/index.html").write_text("page")
    (tmp_path / "dist/icon.svg").write_text("icon")
    (tmp_path / "dist/assets/index-abc.js").write_text("let a = 1;" * 1000)
    app = create_app(config, frontend=tmp_path / "dist")
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5)) as client:
        script = client.get("/assets/index-abc.js", headers={"accept-encoding": "gzip"})
        assert script.headers["content-encoding"] == "gzip"
        assert script.num_bytes_downloaded < 1000 and len(script.text) == 10_000
        assert "immutable" in script.headers["cache-control"]
        for path in ("/", "/icon.svg", "/runs/some-page"):
            assert client.get(path).headers["cache-control"] == "no-cache"
        assert "content-encoding" not in client.get("/api/projects").headers  # too small to gain
