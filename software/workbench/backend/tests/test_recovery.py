import json
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml
from conftest import ISAAC_TASK, settings, wait_for
from fastapi.testclient import TestClient

from workbench import job_wrapper, launcher
from workbench.app import create_app
from workbench.launcher import LaunchPending, ProcessLauncher, write_spec
from workbench.runs import RunLibrary


def until(check, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


def open_client(config):
    return TestClient(create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 5))


class FakeSystemd:
    """Runs the real wrapper as a process, and answers systemctl like systemd."""

    def __init__(self, monkeypatch):
        self.real = subprocess.run
        self.processes = ProcessLauncher()
        self.units: dict[str, str] = {}
        self.starts = 0
        self.mode = "ok"
        self.delayed = None
        monkeypatch.setattr(launcher.subprocess, "run", self.run)

    def run(self, command, *args, **kwargs):
        if command[0] == "systemd-run":
            self.starts += 1
            unit = next(a.split("=", 1)[1] for a in command if a.startswith("--unit="))
            wrapper = command[command.index("--") + 1 :]
            if self.mode == "timeout-before":
                self.delayed = wrapper
                raise subprocess.TimeoutExpired(command, 30)
            process = subprocess.Popen(
                wrapper,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            self.units[unit] = launcher._process_handle(process.pid)
            if self.mode in ("timeout-after", "unknown"):
                raise subprocess.TimeoutExpired(command, 30)
            return subprocess.CompletedProcess(command, 0, "", "")
        if command[0] == "systemctl":
            if command[2] == "show":
                if self.mode == "unknown":
                    raise subprocess.TimeoutExpired(command, 10)
                unit = command[3]
                alive = unit in self.units and self.processes.alive(self.units[unit])
                if "--value" in command:
                    return subprocess.CompletedProcess(
                        command, 0, "active\n" if alive else "inactive\n", ""
                    )
                output = (
                    "LoadState=loaded\nActiveState=active\n"
                    if alive
                    else "LoadState=not-found\nActiveState=inactive\n"
                )
                return subprocess.CompletedProcess(command, 0, output, "")
            if command[2] == "stop":
                self.processes.stop(self.units[command[-1]])
                return subprocess.CompletedProcess(command, 0, "", "")
        return self.real(command, *args, **kwargs)


@pytest.mark.parametrize("mode", ["timeout-after", "timeout-before", "unknown"])
def test_training_timeout_never_starts_twice(config, monkeypatch, mode):
    systemd = FakeSystemd(monkeypatch)
    config.server.launcher = "systemd"
    systemd.mode = mode
    with open_client(config) as client:
        job = client.post(
            "/api/jobs", json=settings(name="slow", max_iterations=8, score=False)
        ).json()
        if mode == "unknown":
            until(lambda: client.get(f"/api/jobs/{job['id']}").json()["error"])
            time.sleep(1.2)
            assert systemd.starts == 1
            systemd.mode = "ok"
        done = wait_for(client, job["id"], "completed", "failed")
        time.sleep(1.2)
        assert systemd.starts == 1
        if mode == "timeout-before":
            assert done["status"] == "failed"
            assert "啟動逾時" in done["error"]
            # A delayed wrapper must not start the training afterwards.
            subprocess.run(systemd.delayed, check=True, timeout=10)
            folder = config.server.state_dir / "jobs" / str(job["id"])
            assert not (folder / "output.log").exists()
            assert "env" not in json.loads((folder / "spec.json").read_text())
        else:
            assert done["status"] == "completed", done
            assert done["error"] is None


@pytest.mark.parametrize("scored", [False, True])
def test_restart_recovers_a_launch_that_was_not_saved(config, scored):
    with open_client(config) as client:
        job = client.post(
            "/api/jobs",
            json=settings(name="slow", max_iterations=12, score=scored),
        ).json()
        if scored:
            wait_for(client, job["id"], "completed")
            folder = config.engines.isaaclab.log_root
            found = "*/*/evaluation/*/state.json"
            state_file = until(lambda: next(folder.glob(found), None))
            until(lambda: json.loads(state_file.read_text()).get("handle"))
        else:
            wait_for(client, job["id"], "running")

    # As if the backend stopped after starting the process and before saving its handle.
    if scored:
        state = json.loads(state_file.read_text())
        token = json.loads((state_file.parent / state["attempt"] / "launch.json").read_text())
        state["handle"] = None
        state["finished"] = None
        state_file.write_text(json.dumps(state))
    else:
        folder = config.server.state_dir / "jobs" / str(job["id"])
        token = json.loads((folder / "launch.json").read_text())
        with sqlite3.connect(config.server.state_dir / "workbench.db") as db:
            db.execute("update job set status='queued', handle=null where id=?", (job["id"],))

    with open_client(config) as client:
        if scored:
            until(lambda: client.get("/api/scores").json()[0]["status"] == "completed")
            state = json.loads(state_file.read_text())
            again = json.loads((state_file.parent / state["attempt"] / "launch.json").read_text())
        else:
            done = wait_for(client, job["id"], "completed")
            assert done["exit_code"] == 0
            again = json.loads((folder / "launch.json").read_text())
        assert again["token"] == token["token"]


def test_evaluation_timeout_keeps_one_process(config, monkeypatch):
    systemd = FakeSystemd(monkeypatch)
    config.server.launcher = "systemd"
    with open_client(config) as client:
        job = client.post("/api/jobs", json=settings(score=False)).json()
        run_id = wait_for(client, job["id"], "completed")["run_id"]
        systemd.mode = "timeout-after"
        body = {"checkpoint": {"run_id": run_id, "file": "model_5.pt"}, "task": ISAAC_TASK}
        assert client.post("/api/scores", json=body).status_code == 201
        until(lambda: client.get("/api/scores").json()[0]["status"] == "completed")
        assert systemd.starts == 2  # one training and one test


def test_process_recovery_finds_a_wrapper_before_it_claims(tmp_path):
    folder = tmp_path / "job"
    write_spec(folder, [sys.executable, "-c", "pass"], tmp_path, {})
    token, _ = launcher._prepare("process", "1", folder)
    assert launcher.recover_launch(folder) is None
    assert job_wrapper.main(folder, token) == 0
    assert not (folder / "output.log").exists()


def test_recovery_reports_when_systemd_does_not_answer(tmp_path, monkeypatch):
    folder = tmp_path / "job"
    write_spec(folder, [sys.executable, "-c", "pass"], tmp_path, {})
    launcher._prepare("systemd", "1", folder)

    def fail(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 10)

    monkeypatch.setattr(launcher.subprocess, "run", fail)
    with pytest.raises(LaunchPending):
        launcher.recover_launch(folder)
    assert json.loads((folder / "launch.json").read_text())["state"] == "starting"


def score_folder(config, run_id) -> Path:
    return RunLibrary(config).path(run_id) / "evaluation" / "model_5"


def control_tests(config, tmp_path):
    """Let a file decide how the next test behaves."""
    control = tmp_path / "control"
    script = tmp_path / "controlled_play.py"
    original = config.engines.isaaclab.play_command[1]
    script.write_text(
        f"""
import json, runpy, sys, time
from pathlib import Path
control = Path({str(control)!r})
mode = control.read_text() if control.exists() else ""
if "--motions" in sys.argv and mode:
    if mode == "fail":
        Path(sys.argv[sys.argv.index("--motions") + 1]).mkdir()
        raise SystemExit("controlled failure")
    if mode == "invalid":
        Path(sys.argv[sys.argv.index("--output") + 1]).write_text("not json")
        raise SystemExit(0)
    if mode == "hold":
        sys.path.insert(0, {str(Path(original).parent)!r})
        source = Path({original!r}).read_text().replace("asyncio.run(main())", "")
        namespace = {{"__name__": "fake_play", "__file__": {original!r}}}
        exec(compile(source, {original!r}, "exec"), namespace)
        namespace["write_motions"](Path(sys.argv[sys.argv.index("--motions") + 1]))
        result = dict(namespace["SCORE"], seconds=9.0)
        Path(sys.argv[sys.argv.index("--output") + 1]).write_text(json.dumps(result))
        while control.read_text() == "hold":
            time.sleep(0.05)
        raise SystemExit(0)
sys.path.insert(0, {str(Path(original).parent)!r})
runpy.run_path({original!r}, run_name="__main__")
"""
    )
    config.engines.isaaclab.play_command = [sys.executable, str(script)]
    return control


@pytest.mark.parametrize("legacy", [False, True])
def test_previous_evaluation_stays_until_success(config, tmp_path, legacy):
    control = control_tests(config, tmp_path)
    with open_client(config) as client:
        job = client.post("/api/jobs", json=settings()).json()
        run_id = wait_for(client, job["id"], "completed")["run_id"]
        first = until(
            lambda: next(
                (s for s in client.get("/api/scores").json() if s["status"] == "completed"), None
            )
        )
        folder = score_folder(config, run_id)
        url = f"/api/scores/{run_id}/model_5.pt/motions/stand"
        motion = client.get(url).json()

        if legacy:
            # Move the result to where older versions kept it.
            state = json.loads((folder / "state.json").read_text())
            work = folder / state["attempt"]
            for name in ("result.json", "motions", "output.log"):
                shutil.move(str(work / name), str(folder / name))
            shutil.rmtree(folder / "attempts")
            for name in ("attempt", "finished", "previous"):
                state.pop(name)
            (folder / "state.json").write_text(json.dumps(state))
            assert client.get("/api/scores").json()[0]["result"] == first["result"]
            assert client.get(url).json() == motion

        for mode in ("fail", "invalid"):
            control.write_text(mode)
            assert client.post("/api/scores", json=first["settings"]).status_code == 201
            failed = until(
                lambda: next(
                    (s for s in client.get("/api/scores").json() if s["status"] == "failed"),
                    None,
                )
            )
            assert failed["result"] == first["result"]
            assert failed["previous_result"] is True
            assert failed["result_created_at"] == first["result_created_at"]
            assert failed["motions"] == first["motions"]
            assert failed["log"]
            assert client.get(url).json() == motion

        control.write_text("hold")
        assert client.post("/api/scores", json=first["settings"]).status_code == 201
        until(lambda: list((folder / "attempts").glob("*/result.json")))
        time.sleep(1.2)
        running = client.get("/api/scores").json()[0]
        # The result file exists, but the process has not ended.
        assert running["status"] == "running"
        assert running["result"] == first["result"]
        assert client.get(url).json() == motion
        # Asking again does not replace the running test.
        assert client.post("/api/scores", json=first["settings"]).json()["status"] == "running"

        control.write_text("")
        done = until(
            lambda: next(
                (s for s in client.get("/api/scores").json() if s["status"] == "completed"),
                None,
            )
        )
        assert done["result"]["seconds"] == 9.0
        assert done["previous_result"] is False
        assert len(list((folder / "attempts").iterdir())) == 1
        assert not (folder / "result.json").exists()


def test_continuation_restores_settings(client, config):
    custom = settings(
        name="custom",
        num_envs=128,
        max_iterations=6,
        seed=7,
        save_interval=5,
        learning_rate=0.0003,
        mass_kg=0.91,
        symmetry=True,
        backlash=True,
        score=False,
        reward_weights={"air_time": 1.5},
    )
    job = client.post("/api/jobs", json=custom).json()
    run_id = wait_for(client, job["id"], "completed")["run_id"]
    restored = client.get(f"/api/runs/{run_id}/continuation").json()
    assert restored["source"] == "job"
    assert restored["task"] == ISAAC_TASK
    for key, value in custom.items():
        if key not in ("engine", "task", "name"):
            assert restored["settings"][key] == value

    # A training started in a terminal has only the files it wrote.
    source = config.engines.isaaclab.log_root.joinpath(*run_id.split("~")[1:])
    terminal = source.with_name("2026-01-01_00-00-00_terminal")
    shutil.copytree(source, terminal)
    env_path = terminal / "params" / "env.yaml"
    text = env_path.read_text()
    text = text.replace("scene:\n", "scene:\n  num_envs: 256\n", 1)
    text = text.replace("      servos:\n", "      servos:\n        backlash_joint_template: x\n")
    text += "mass:\n  target_mass_kg: 0.88\n"
    env_path.write_text(text)
    agent_path = terminal / "params" / "agent.yaml"
    agent = yaml.safe_load(agent_path.read_text())
    agent.update(seed=11, save_interval=20)
    agent["algorithm"].update(learning_rate=0.0002, symmetry_cfg={"use_mirror_loss": True})
    agent_path.write_text(yaml.safe_dump(agent))

    terminal_id = f"isaaclab~{terminal.parent.name}~{terminal.name}"
    restored = client.get(f"/api/runs/{terminal_id}/continuation").json()
    assert restored["source"] == "recorded"
    assert restored["task"] == ISAAC_TASK
    values = restored["settings"]
    assert values["num_envs"] == 256
    assert values["seed"] == 11
    assert values["save_interval"] == 20
    assert values["learning_rate"] == 0.0002
    assert values["mass_kg"] == 0.88
    assert values["symmetry"] is True and values["backlash"] is True
    assert values["reward_weights"]["air_time"] == 1.5
    assert "action_rate_l2" not in values["reward_weights"]
    assert restored["missing"] == []

    (terminal / "params" / "agent.yaml").unlink()
    partial = client.get(f"/api/runs/{terminal_id}/continuation").json()
    assert "訓練輪數" in partial["missing"]
    assert client.get("/api/runs/isaaclab~none~none/continuation").status_code == 404
