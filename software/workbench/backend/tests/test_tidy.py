import os
import subprocess
import sys
import time

import pytest
from conftest import settings, wait_for
from test_recipe import train

from workbench import runs


@pytest.fixture
def trash(monkeypatch, tmp_path):
    """The real trash belongs to whoever runs the tests."""
    folder = tmp_path / "trash"
    folder.mkdir()
    monkeypatch.setattr(runs, "send2trash", lambda path: path.rename(folder / path.name))
    return folder


def age(folder):
    """As if the training had ended an hour ago."""
    for path in [*folder.rglob("*"), folder]:
        os.utime(path, (time.time() - 3600,) * 2)


def test_hidden_runs_stay_hidden_until_shown(client, config):
    run_id = train(client, score=False)
    url = f"/api/runs/{run_id}"
    assert client.get("/api/runs").json()[0]["hidden"] is False
    assert client.patch(url, json={"hidden": True}).status_code == 204
    assert client.get("/api/runs").json()[0]["hidden"] is True
    # Also after a restart, and the files are still there.
    again = runs.RunLibrary(config)
    assert again.summaries()[0].hidden and again.path(run_id).is_dir()
    client.patch(url, json={"hidden": False})
    assert client.get(url).json()["summary"]["hidden"] is False
    assert client.patch("/api/runs/isaaclab~a~b", json={"hidden": True}).status_code == 404


def test_deleted_run_goes_to_the_trash(client, config, trash):
    run_id = train(client, score=False)
    path = runs.RunLibrary(config).path(run_id)
    age(path)
    assert client.delete(f"/api/runs/{run_id}").status_code == 204
    assert not path.exists() and (trash / path.name / "params" / "env.yaml").is_file()
    assert path.parent.is_dir()
    assert client.get("/api/runs").json() == []
    assert client.delete(f"/api/runs/{run_id}").status_code == 404


def test_run_in_a_linked_experiment(client, config, trash, tmp_path):
    run_id = train(client, score=False)
    path = runs.RunLibrary(config).path(run_id)
    age(path)
    real = tmp_path / "worktree"
    path.parent.rename(real)
    path.parent.symlink_to(real)
    assert client.delete(f"/api/runs/{run_id}").status_code == 204
    assert path.parent.is_symlink() and real.is_dir() and not (real / path.name).exists()


def test_run_in_use_is_not_deleted(client, config, trash):
    job = client.post("/api/jobs", json=settings(name="slow", max_iterations=60)).json()
    wait_for(client, job["id"], "running")
    while not (run_id := client.get(f"/api/jobs/{job['id']}").json()["run_id"]):
        pass
    refused = client.delete(f"/api/runs/{run_id}")
    assert refused.status_code == 422 and "還在跑" in refused.json()["detail"]
    # The same for a training that the workbench did not start.
    with pytest.raises(runs.SettingsError, match="還有更新"):
        runs.RunLibrary(config).trash(run_id)
    client.post(f"/api/jobs/{job['id']}/stop")
    wait_for(client, job["id"], "stopped")
    assert runs.RunLibrary(config).path(run_id).is_dir()


def test_training_started_elsewhere_is_not_deleted(client, config, trash):
    run_id = train(client, score=False)
    path = runs.RunLibrary(config).path(run_id)
    url = f"/api/runs/{run_id}"
    # mjlab closes its files between two writes, so only their time tells.
    age(path)
    events = next(path.glob("events*"))
    os.utime(events)
    refused = client.delete(url)
    assert refused.status_code == 422 and "還有更新" in refused.json()["detail"]
    # A slow one keeps its file open without writing to it for a long time.
    age(path)
    hold = "import sys; f = open(sys.argv[1], sys.argv[2]); print('open', flush=True); input()"
    for mode, answer in (("ab", 422), ("rb", 204)):  # TensorBoard only reads
        command = [sys.executable, "-c", hold, str(events), mode]
        with subprocess.Popen(command, stdin=-1, stdout=-1, text=True) as process:
            process.stdout.readline()
            assert client.delete(url).status_code == answer
            process.communicate("\n")
    assert (trash / path.name).is_dir()
