import time

import httpx
import psutil
from conftest import ISAAC_TASK, settings, wait_for


def make_run(client) -> str:
    job = client.post("/api/jobs", json=settings()).json()
    return wait_for(client, job["id"], "completed")["run_id"]


def body(run_id: str, file: str = "model_5.pt", **changes) -> dict:
    return {"checkpoint": {"run_id": run_id, "file": file}, "task": ISAAC_TASK} | changes


def wait_ready(client, status: str = "ready") -> dict:
    deadline = time.monotonic() + 15
    while (view := client.get("/api/viewer").json())["status"] != status:
        assert time.monotonic() < deadline, view
        time.sleep(0.05)
    return view


def test_viewer_opens_is_local_only_and_closes(client):
    assert client.get("/api/viewer").json() is None
    run_id = make_run(client)
    assert client.post("/api/viewer", json=body(run_id, num_envs=4)).status_code == 201
    port = wait_ready(client)["port"]
    page = httpx.get(f"http://127.0.0.1:{port}").text
    assert "--num_envs 4 --viz viser" in page and "model_5.pt" in page

    # The program asked for 0.0.0.0, which would open it to the whole network.
    children = psutil.Process().children(recursive=True)
    addresses = {
        c.laddr.ip
        for process in children
        for c in process.net_connections("tcp")
        if c.laddr.port == port and c.status == psutil.CONN_LISTEN
    }
    assert addresses == {"127.0.0.1"}

    # Opening another one replaces it.
    assert client.post("/api/viewer", json=body(run_id)).status_code == 201
    second = wait_ready(client)
    assert "--num_envs 1 " in httpx.get(f"http://127.0.0.1:{second['port']}").text

    assert client.post("/api/viewer/close").status_code == 204
    assert client.get("/api/viewer").json() is None
    assert not any("fake_play" in " ".join(p.cmdline()) for p in children if p.is_running())


def test_viewer_reports_failure_and_bad_input(client):
    run_id = make_run(client)
    client.post("/api/viewer", json=body(run_id, "model_0.pt"))
    assert "cannot load this checkpoint" in wait_ready(client, "failed")["log"]
    assert client.post("/api/viewer", json=body(run_id, "model_99.pt")).status_code == 422
    assert client.post("/api/viewer", json=body(run_id, task="Other")).status_code == 422
    assert client.post("/api/viewer", json=body("isaaclab~..~x")).status_code == 422


def test_missing_viser_is_explained(client, config):
    run_id = make_run(client)
    engine = config.engines.isaaclab
    engine.play_command = ["uv", "run", "play"]
    answer = client.post("/api/viewer", json=body(run_id))
    assert answer.status_code == 422 and "viser" in answer.json()["detail"]
    assert client.get("/api/viewer").json() is None
