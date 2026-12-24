import time

from conftest import ISAAC_TASK, MJLAB_TASK, settings, wait_for


def wait_score(client, *statuses: str) -> dict:
    deadline = time.monotonic() + 15
    while not ((found := client.get("/api/scores").json()) and found[0]["status"] in statuses):
        assert time.monotonic() < deadline, found
        time.sleep(0.05)
    return found[0]


def test_finished_training_is_tested(client, config):
    job = client.post("/api/jobs", json=settings(watch=False)).json()
    run_id = wait_for(client, job["id"], "completed")["run_id"]
    score = wait_score(client, "completed")
    assert score["settings"] == {
        "checkpoint": {"run_id": run_id, "file": "model_5.pt"},
        "task": ISAAC_TASK,
    }
    assert score["summary"]["walk_fall_rate"] == 0.125 / 8
    assert score["summary"]["push_fall_rate"] == 0.25
    assert len(score["result"]["pushes"]) == 12
    # Nothing is written into the training folder.
    run = config.engines.isaaclab.log_root.joinpath(*run_id.split("~")[1:])
    assert not list(run.rglob("result.json"))

    # The same checkpoint again replaces the result.
    again = client.post("/api/scores", json=score["settings"])
    assert again.status_code == 201 and again.json()["result"] is None
    wait_score(client, "completed")
    assert len(client.get("/api/scores").json()) == 1


def test_smoke_and_unwanted_tests_are_skipped(client):
    for changes in ({"score": False}, {"max_iterations": 1}):
        job = client.post("/api/jobs", json=settings(watch=False, **changes)).json()
        wait_for(client, job["id"], "completed")
    assert client.get("/api/scores").json() == []


def test_failed_and_refused_tests(client):
    quiet = {"watch": False, "score": False}
    job = client.post("/api/jobs", json=settings(**quiet)).json()
    run_id = wait_for(client, job["id"], "completed")["run_id"]
    body = {"checkpoint": {"run_id": run_id, "file": "model_0.pt"}, "task": ISAAC_TASK}
    assert client.post("/api/scores", json=body).status_code == 201
    assert "cannot load this checkpoint" in wait_score(client, "failed")["log"]

    mjlab = settings(engine="mjlab", task=MJLAB_TASK, **quiet)
    job = client.post("/api/jobs", json=mjlab).json()
    other = wait_for(client, job["id"], "completed")["run_id"]
    body["checkpoint"] = {"run_id": other, "file": "model_5.pt"}
    assert client.post("/api/scores", json=body).status_code == 422
