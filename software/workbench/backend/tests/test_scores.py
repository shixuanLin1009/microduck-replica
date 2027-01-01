import time

from conftest import ISAAC_TASK, MJLAB_TASK, settings, wait_for

from workbench.scores import Motion


def wait_score(client, *statuses: str) -> dict:
    deadline = time.monotonic() + 15
    while not ((found := client.get("/api/scores").json()) and found[0]["status"] in statuses):
        assert time.monotonic() < deadline, found
        time.sleep(0.05)
    return found[0]


def test_finished_training_is_tested(client, config):
    job = client.post("/api/jobs", json=settings()).json()
    run_id = wait_for(client, job["id"], "completed")["run_id"]
    score = wait_score(client, "completed")
    assert score["settings"] == {
        "checkpoint": {"run_id": run_id, "file": "model_5.pt"},
        "task": ISAAC_TASK,
    }
    assert score["summary"]["walk_fall_rate"] == 0.125 / 8
    assert score["summary"]["push_fall_rate"] == 0.25
    assert len(score["result"]["pushes"]) == 12 and score["summary"]["success_rate"] is None
    # The result is kept with the run, and nowhere else.
    run = config.engines.isaaclab.log_root.joinpath(*run_id.split("~")[1:])
    assert list((run / "evaluation/model_5").rglob("result.json"))
    assert not list(config.server.state_dir.rglob("result.json"))

    # Each test was recorded.
    assert len(score["motions"]) == 20
    url = f"/api/scores/{run_id}/model_5.pt/motions"
    motion = Motion.model_validate(client.get(f"{url}/push_left_3").json())
    assert motion.fell_at == 4.0 and len(motion.poses) == len(motion.rewards) == 99
    assert len(motion.poses[0]) == 7 * len(motion.bodies)
    assert client.get(f"{url}/unknown").status_code == 404
    assert client.get(f"/api/scores/{run_id}/state.json/motions/stand").status_code == 422

    # The same checkpoint again keeps the earlier result until the new one succeeds.
    again = client.post("/api/scores", json=score["settings"])
    assert again.status_code == 201 and again.json()["result"] == score["result"]
    assert again.json()["previous_result"] is True
    assert client.get(f"{url}/stand").status_code == 200
    deadline = time.monotonic() + 15
    while wait_score(client, "completed")["previous_result"]:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert len(client.get("/api/scores").json()) == 1


def test_smoke_and_unwanted_tests_are_skipped(client):
    for changes in ({"score": False}, {"max_iterations": 1}):
        job = client.post("/api/jobs", json=settings(**changes)).json()
        wait_for(client, job["id"], "completed")
    assert client.get("/api/scores").json() == []


def test_failed_and_refused_tests(client):
    job = client.post("/api/jobs", json=settings(score=False)).json()
    run_id = wait_for(client, job["id"], "completed")["run_id"]
    body = {"checkpoint": {"run_id": run_id, "file": "model_0.pt"}, "task": ISAAC_TASK}
    assert client.post("/api/scores", json=body).status_code == 201
    assert "cannot load this checkpoint" in wait_score(client, "failed")["log"]
    assert client.post("/api/scores", json=body | {"task": MJLAB_TASK}).status_code == 422


def test_mjlab_training_is_tested(client):
    job = client.post("/api/jobs", json=settings(engine="mjlab", task=MJLAB_TASK)).json()
    wait_for(client, job["id"], "completed")
    score = wait_score(client, "completed")
    assert score["settings"]["task"] == MJLAB_TASK and len(score["motions"]) == 20
