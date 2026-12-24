import socket
import time

import psutil
import pytest
from conftest import ISAAC_TASK, MJLAB_TASK, settings, wait_for
from starlette.websockets import WebSocketDisconnect

QUIET = {"watch": False, "score": False}


def make_run(client, **changes) -> str:
    job = client.post("/api/jobs", json=settings(**QUIET, **changes)).json()
    return wait_for(client, job["id"], "completed")["run_id"]


def body(run_id: str, file: str = "model_5.pt", **changes) -> dict:
    return {"checkpoint": {"run_id": run_id, "file": file}, "task": ISAAC_TASK} | changes


def wait_view(client, done) -> dict:
    deadline = time.monotonic() + 15
    while not ((view := client.get("/api/viewer").json()) and done(view)):
        assert time.monotonic() < deadline, view
        time.sleep(0.05)
    return view


def wait_robot(client, done=lambda robot: True) -> dict:
    return wait_view(client, lambda v: v["robot"] and done(v["robot"]))["robot"]


def test_viewer_opens_is_local_only_and_closes(client):
    assert client.get("/api/viewer").json() is None
    assert client.get("/viser/").status_code == 404
    run_id = make_run(client)
    assert client.post("/api/viewer", json=body(run_id)).status_code == 201
    wait_robot(client)
    page = client.get("/viser/").text
    assert "arena.py play" in page and "--viz viser" in page and "model_5.pt" in page

    # The program asked for 0.0.0.0, which would open it to the whole network.
    children = psutil.Process().children(recursive=True)
    listening = [
        c.laddr
        for process in children
        for c in process.net_connections("tcp")
        if c.status == psutil.CONN_LISTEN
    ]
    assert {address.ip for address in listening} == {"127.0.0.1"}

    # Opening another one replaces it.
    assert client.post("/api/viewer", json=body(run_id, follow=True)).status_code == 201
    wait_robot(client)
    assert "--follow" in client.get("/viser/").text

    assert client.post("/api/viewer/close").status_code == 204
    assert client.get("/api/viewer").json() is None
    assert not any("fake_play" in " ".join(p.cmdline()) for p in children if p.is_running())


def test_picture_stream_passes_through_for_this_page_only(client):
    client.post("/api/viewer", json=body(make_run(client)))
    wait_robot(client)
    own = {"origin": "http://127.0.0.1:8200"}
    url = "ws://127.0.0.1:8200/viser"
    with client.websocket_connect(url, headers=own, subprotocols=["viser-v1"]) as stream:
        assert stream.accepted_subprotocol == "viser-v1"
        stream.send_bytes(b"\x00\x01")
        assert stream.receive_bytes() == b"\x00\x01"
        stream.send_text("hello")
        assert stream.receive_text() == "hello"
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(url, headers={"origin": "http://evil.example"}),
    ):
        pass


def test_robot_obeys_commands(client):
    push = {"type": "push", "side": "left", "force": 3, "seconds": 0.2}
    assert client.post("/api/viewer/command", json=push).status_code == 422  # nothing is open
    client.post("/api/viewer", json=body(make_run(client)))
    assert wait_robot(client)["auto"]

    def send(**command):
        return client.post("/api/viewer/command", json=command).status_code

    assert send(type="walk", forward=0.2, left=0, turn=-0.5) == 204
    robot = wait_robot(client, lambda r: not r["auto"])
    assert robot["command"] == [0.2, 0, -0.5]
    assert send(**push) == 204
    assert send(type="throw", ball="tennis", side="front", speed=4) == 204
    wait_robot(client, lambda r: r["falls"] == 2)
    assert send(type="auto") == 204
    wait_robot(client, lambda r: r["auto"])
    assert send(type="push", side="left", force=500, seconds=1) == 422
    assert send(type="explode") == 422


def test_training_is_shown_and_follows_new_checkpoints(client):
    job = settings(name="slow walk", max_iterations=100, score=False)
    first = client.post("/api/jobs", json=job).json()
    view = wait_view(client, lambda v: v["robot"])
    assert view["settings"]["follow"]
    wait_robot(client, lambda r: r["checkpoint"] != "model_0.pt")

    # A closed view stays closed for this job.
    client.post("/api/viewer/close")
    time.sleep(1.5)
    assert client.get("/api/viewer").json() is None
    client.post(f"/api/jobs/{first['id']}/stop")
    run_id = wait_for(client, first["id"], "stopped")["run_id"]

    # A view that somebody opened is not replaced by the next training.
    client.post("/api/viewer", json=body(run_id, "model_5.pt"))
    second = client.post("/api/jobs", json=job).json()
    wait_for(client, second["id"], "running")
    time.sleep(2.5)
    assert client.get("/api/viewer").json()["settings"]["checkpoint"]["run_id"] == run_id
    client.post(f"/api/jobs/{second['id']}/stop")


def test_mjlab_uses_its_own_play_program(client):
    run_id = make_run(client, engine="mjlab", task=MJLAB_TASK)
    client.post("/api/viewer", json=body(run_id, task=MJLAB_TASK))
    assert wait_view(client, lambda v: v["status"] == "ready")["robot"] is None
    assert "--viewer viser" in client.get("/viser/").text
    answer = client.post("/api/viewer", json=body(run_id, task=MJLAB_TASK, follow=True))
    assert answer.status_code == 422


def test_viewer_reports_failure_and_bad_input(client):
    run_id = make_run(client)
    client.post("/api/viewer", json=body(run_id, "model_0.pt"))
    failed = wait_view(client, lambda v: v["status"] == "failed")
    assert "cannot load this checkpoint" in failed["log"]
    assert client.get("/viser/").status_code == 502
    assert client.post("/api/viewer", json=body(run_id, "model_99.pt")).status_code == 422
    assert client.post("/api/viewer", json=body(run_id, task="Other")).status_code == 422
    assert client.post("/api/viewer", json=body("isaaclab~..~x")).status_code == 422


def test_missing_viser_is_explained(client, config):
    run_id = make_run(client)
    engine = config.engines.isaaclab
    engine.play_command = ["uv", "run", "python"]
    answer = client.post("/api/viewer", json=body(run_id))
    assert answer.status_code == 422 and "viser" in answer.json()["detail"]
    assert client.get("/api/viewer").json() is None


def test_other_projects_are_listed(client, config):
    with socket.create_server(("127.0.0.1", 0)) as server:
        config.projects[0].port = server.getsockname()[1]
        assert client.get("/api/projects").json()[0]["running"]
    assert not client.get("/api/projects").json()[0]["running"]
