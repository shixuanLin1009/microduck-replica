import json
import shutil

import pytest
from conftest import MJLAB_TASK, settings
from fastapi.testclient import TestClient
from test_recipe import train
from test_tidy import age

from workbench import relocate, runs
from workbench.app import create_app
from workbench.engines import _has_gear_play
from workbench.runs import RunLibrary


def test_run_goes_into_its_experiment_with_everything(client, config):
    logs = config.engines.isaaclab.log_root
    (logs / "_template/media").mkdir(parents=True)
    (logs / "_template/README.md").write_text("# Title\n\n- Date:\n")
    run_id = train(client, experiment="2027-01-05_ankle")
    assert run_id.startswith("isaaclab~2027-01-05_ankle~")
    folder = logs / "2027-01-05_ankle"
    assert (folder / "media").is_dir()
    assert (folder / "README.md").read_text().startswith("# 2027-01-05_ankle\n")

    (folder / "README.md").write_text("# 腳踝\n")
    train(client, experiment="2027-01-05_ankle", score=False)
    assert (folder / "README.md").read_text() == "# 腳踝\n"
    # Neither the template nor the folder of a task is an experiment.
    train(client, score=False)
    assert client.get("/api/experiments").json() == [
        {"name": "2027-01-05_ankle", "title": "腳踝", "runs": 2}
    ]

    run = RunLibrary(config).path(run_id)
    assert (run / "code/snapshot.json").is_file() and (run / "evaluation").is_dir()
    assert not list((config.server.state_dir / "snapshots").iterdir())


@pytest.mark.parametrize(
    "change",
    [
        {"experiment": "../up"},
        {"experiment": "_template"},
        {"experiment": "a/b"},
        {"experiment": "a b=c"},
        {"experiment": "x", "engine": "mjlab", "task": MJLAB_TASK},
    ],
)
def test_bad_experiments_are_refused(client, change):
    assert client.post("/api/jobs", json=settings(**change)).status_code == 422


def test_results_follow_a_run_that_is_moved_to_another_experiment(client, config):
    run_id = train(client, experiment="first")
    client.post("/api/viewer/close")
    wait_for_score(client)
    logs = config.engines.isaaclab.log_root
    (logs / "second").mkdir()
    name = run_id.split("~")[2]
    (logs / "first" / name).rename(logs / "second" / name)
    score = client.get("/api/scores").json()[0]
    assert score["settings"]["checkpoint"]["run_id"] == f"isaaclab~second~{name}"
    assert score["status"] == "completed"
    code = client.get(f"/api/runs/isaaclab~second~{name}/code").json()
    assert code["snapshot"]["before_start"]


def wait_for_score(client):
    import time

    for _ in range(150):
        found = client.get("/api/scores").json()
        if found and found[0]["status"] in ("completed", "failed"):
            return
        time.sleep(0.1)
    raise AssertionError("no test result")


def test_a_fresh_test_does_not_block_deleting(client, config):
    run = RunLibrary(config).path(train(client))
    wait_for_score(client)
    age(run)
    before = runs._last_change(run)
    (run / "evaluation/new.json").write_text("{}")
    assert runs._last_change(run) == before


def test_gear_play_is_read_from_the_settings(tmp_path):
    run = tmp_path / "backlash-off" / "run"
    (run / "params").mkdir(parents=True)
    line = "    actuators:\n      backlash_joint_template: {}\n"
    for value, expected in (("'{}_backlash'", True), ("null", False), ("''", False)):
        (run / "params/env.yaml").write_text(line.replace("{}", value, 1))
        assert _has_gear_play(run) is expected


def test_old_data_is_moved_and_nothing_is_deleted(config, tmp_path):
    def open_client():
        app = create_app(config)
        return TestClient(app, base_url="http://127.0.0.1:8200", client=("127.0.0.1", 5))

    with open_client() as client:
        ids = [train(client), train(client, engine="mjlab", task=MJLAB_TASK)]
        for _ in range(2):
            wait_for_score(client)
    state, library = config.server.state_dir, RunLibrary(config)
    for run_id in ids:  # as older versions kept them
        for old, new in (("scores", "evaluation"), ("snapshots", "code")):
            (state / old).mkdir(exist_ok=True)
            source = library.path(run_id) / new
            if source.exists():
                shutil.move(source, state / old / run_id)
    saved = sorted(path.name for path in (state / "scores").iterdir())
    assert saved
    # A linked experiment of another checkout.
    mjlab = config.engines.mjlab.log_root
    other = tmp_path / "other/training"
    (other / "logs/rsl_rl").mkdir(parents=True)
    (mjlab / "fake_mjlab").rename(other / "logs/rsl_rl/hop")
    (mjlab / "fake_mjlab").symlink_to(other / "logs/rsl_rl/hop")

    (mjlab / "gone").symlink_to(tmp_path / "gone")
    # An experiment that was already written to the new place, through a link.
    target = tmp_path / "experiments"
    (target / "trial").mkdir(parents=True)
    (config.engines.isaaclab.log_root / "trial").symlink_to(target / "trial")

    relocate.move_state(config, apply=False)
    relocate.move_runs(config, target, apply=False)
    assert [path.name for path in target.iterdir()] == ["trial"]
    assert (state / "scores" / saved[0]).is_dir()

    relocate.move_state(config, apply=True)
    done = relocate.move_runs(config, target, apply=True)
    assert sum(line.startswith("left:") for line in done) == 2
    name = ids[1].split("~")[2]
    assert (target / "_mjlab/fake_mjlab" / name / "code/snapshot.json").is_file()
    assert (target / "_mjlab/fake_mjlab" / name / "checkout.txt").read_text() == f"{other}\n"
    assert (other / "logs/rsl_rl/hop" / name / "params").is_dir()
    assert config.engines.isaaclab.log_root.is_symlink()
    with open_client() as client:
        assert sorted(run["id"] for run in client.get("/api/runs").json()) == sorted(ids)
        scores = client.get("/api/scores").json()
        assert sorted(s["settings"]["checkpoint"]["run_id"] for s in scores) == saved
        assert all(s["status"] == "completed" for s in scores)
        for run_id in ids:
            assert client.get(f"/api/runs/{run_id}/code").json()["snapshot"]
    # A second time there is nothing left to do.
    assert all(line.startswith("left:") for line in relocate.move_runs(config, target, True))
    assert json.loads((target / "fake_isaac" / ids[0].split("~")[2] / "run.json").read_text())


def test_a_conflict_is_found_before_anything_moves(config, tmp_path, monkeypatch):
    (config.engines.isaaclab.log_root / "flat/run/params").mkdir(parents=True)
    old = config.server.state_dir / "scores/isaaclab~flat~run"
    old.mkdir(parents=True)
    (tmp_path / "experiments/flat").mkdir(parents=True)
    monkeypatch.setattr(relocate, "load_config", lambda _path: config)
    arguments = ["relocate", "--experiments", str(tmp_path / "experiments"), "--apply"]
    monkeypatch.setattr("sys.argv", arguments)
    with pytest.raises(SystemExit, match="Already in"):
        relocate.main()
    assert old.is_dir()
