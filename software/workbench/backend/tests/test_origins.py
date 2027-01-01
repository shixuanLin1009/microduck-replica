"""Runs that were trained from another checkout of the repository than the configured one."""

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta

import pytest
from conftest import settings, wait_for
from fake_project import FILES
from fastapi.testclient import TestClient

from workbench.app import create_app
from workbench.runs import RunLibrary
from workbench.snapshots import SnapshotStore
from workbench.tasks import TaskCatalog, skill_titles
from workbench.viewer import LOCAL_ONLY

PACKAGE = "src/microduck_hd1910_isaaclab"
SKILL = "Replica-Hop-Flat-MicroDuck-HD1910FT"
SKILL_FILES = {
    f"{PACKAGE}/tasks.py": FILES[f"{PACKAGE}/tasks.py"]
    + """
for _name, _module, _cfg in (("Hop", "hop_env_cfg", "Hop"),):
    gym.register(
        id=f"Replica-{_name}-Flat-MicroDuck-HD1910FT",
        kwargs={"env_cfg_entry_point": f"microduck_hd1910_isaaclab.{_module}:{_cfg}EnvCfg"},
    )
""",
    f"{PACKAGE}/hop_env_cfg.py": """\
from . import env_cfg as walk
from . import hop_mdp as mdp


class HopRewardsCfg(walk.DuckRewardsCfg):
    jump = RewTerm(func=mdp.jump, weight=5.0)


class HopEnvCfg:
    rewards: HopRewardsCfg = HopRewardsCfg()
""",
    f"{PACKAGE}/hop_mdp.py": "def jump(env):\n    return height(env)\n",
}
MJLAB_FILES = {
    "pyproject.toml": "",
    "src/mjlab_microduck/__init__.py": "",
    "src/mjlab_microduck/tasks.py": """\
def make_walk():
    return Env(rewards={"track": Term(weight=1.0)})


register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck-HD1910",
    env_cfg=make_walk(),
    rl_cfg=RunnerCfg(experiment_name="walk"),
)
""",
}
MJLAB_SKILL = """

def make_hop():
    return Env(rewards={"jump": Term(weight=5.0)})


for _skill, _make in (("Hop", make_hop),):
    register_mjlab_task(
        task_id=f"Mjlab-{_skill}-Flat-MicroDuck-HD1910FT",
        env_cfg=_make(),
        rl_cfg=RunnerCfg(experiment_name=f"duck_{_skill.lower()}"),
    )
"""


def git(folder, *args) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    return subprocess.run(
        ["git", *identity, "-C", folder, *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def write(folder, files):
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)


def link_package(root, source):
    site = root / ".venv/lib/python3.12/site-packages"
    site.mkdir(parents=True, exist_ok=True)
    (site / "project.pth").write_text(f"{source}\n")


@pytest.fixture
def checkouts(config, tmp_path):
    """A repository with only the walking tasks, and a second checkout that adds a hop."""
    main, skills = tmp_path / "repo", tmp_path / "skills"
    write(main / "training", MJLAB_FILES)
    write(main / "training-isaaclab", FILES)
    write(main, {".gitignore": ".venv\nlogs\n"})
    git(tmp_path, "init", "-q", str(main))
    git(main, "add", ".")
    git(main, "commit", "-qm", "walk")
    git(main, "worktree", "add", "-q", "--detach", str(skills))
    tasks = MJLAB_FILES["src/mjlab_microduck/tasks.py"] + MJLAB_SKILL
    write(skills / "training", {"src/mjlab_microduck/tasks.py": tasks})
    write(skills / "training-isaaclab", SKILL_FILES)
    git(skills, "add", ".")
    git(skills, "commit", "-qm", "hop")
    config.engines.mjlab.root = main / "training"
    for checkout in (main, skills):
        link_package(checkout / "training", checkout / "training/src")
    (config.engines.isaaclab.root / ".venv/lib/python3.12/site-packages/fake.pth").write_text(
        f"{main / 'training-isaaclab/src'}\n"
    )
    return main, skills


def run_name(age: int) -> str:
    return f"{datetime.now() - timedelta(seconds=age):%Y-%m-%d_%H-%M-%S}"


def mjlab_run(checkouts, age: int) -> str:
    main, skills = checkouts
    run = skills / "training/logs/rsl_rl/duck_hop" / run_name(age)
    env = "scene: {terrain: {terrain_type: plane}}\nrewards: {jump: {weight: 5.0, func: x:jump}}\n"
    write(run, {"params/env.yaml": env, "params/agent.yaml": "num_steps_per_env: 24\n"})
    logs = main / "training/logs/rsl_rl"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "duck_hop_v2").symlink_to(run.parent)
    state = f"--- git commit ---\n{git(skills, 'rev-parse', 'HEAD')}\n\n\n--- git status ---\n"
    write(run, {"git/skills.diff": state + "nothing to commit, working tree clean \n"})
    return f"mjlab~duck_hop_v2~{run.name}"


def isaac_run(config, age: int) -> str:
    run = config.engines.isaaclab.log_root / "duck_hop" / run_name(age)
    env = "rewards: {jump: {weight: 5.0, func: 'microduck_hd1910_isaaclab.hop_mdp:jump'},\n"
    env += "  head_bias: {weight: 0.5}}\n"
    write(run, {"params/env.yaml": env, "run.json": json.dumps({"task": SKILL})})
    return f"isaaclab~duck_hop~{run.name}"


def places(client, run_id) -> tuple[dict, list]:
    recipe = client.get(f"/api/runs/{run_id}/recipe").json()
    return recipe, [(s["path"], s["line"]) for s in recipe["rewards"][0]["settings"]]


@pytest.fixture
def pages(config):
    config.server.state_dir.mkdir(exist_ok=True)
    return TestClient(create_app(config), base_url="http://127.0.0.1:8200", client=("127.0.0.1", 5))


def test_finished_mjlab_run_gets_its_code_from_git(checkouts, pages):
    _, skills = checkouts
    run_id = mjlab_run(checkouts, 4000)
    # The checkout has moved on since.
    write(skills / "training", {"src/mjlab_microduck/tasks.py": "# rewritten\n"})
    recipe, found = places(pages, run_id)
    assert recipe["task"] == "Mjlab-Hop-Flat-MicroDuck-HD1910FT" and not recipe["task_guessed"]
    assert recipe["code"] == "saved" and recipe["other_checkout"] == str(skills / "training")
    assert found == [(str(skills / "training/src/mjlab_microduck/tasks.py"), 13)]
    view = pages.get(f"/api/runs/{run_id}/code").json()
    assert view["snapshot"]["from_git"] and view["snapshot"]["git"][0]["subject"] == "hop"
    assert pages.get(f"/api/runs/{run_id}/code.zip").status_code == 200


def test_changed_checkout_is_not_taken_for_the_commit(checkouts, pages):
    _, skills = checkouts
    run_id = mjlab_run(checkouts, 4000)
    diff = next(skills.glob("training/logs/rsl_rl/duck_hop/*/git/skills.diff"))
    diff.write_text(
        diff.read_text().replace("nothing to commit, working tree clean", "modified: x")
    )
    recipe, found = places(pages, run_id)
    assert recipe["code"] == "current" and len(found) == 1


def test_mjlab_run_is_saved_from_its_own_checkout(config, checkouts):
    config.server.state_dir.mkdir(exist_ok=True)
    run_id = mjlab_run(checkouts, 5)
    store = SnapshotStore(config, RunLibrary(config))
    store.tick()
    snapshot = store.get(run_id)
    assert not snapshot.from_git
    assert all(f.path.startswith(str(checkouts[1])) for f in snapshot.files if f.own)


def test_copy_of_the_wrong_checkout_is_not_shown(config, checkouts, pages):
    _, skills = checkouts
    run_id = isaac_run(config, 5)
    SnapshotStore(config, RunLibrary(config)).tick()  # no process says where the code is
    view = pages.get(f"/api/runs/{run_id}/code").json()
    assert view["snapshot"] is None and view["wrong_copy"]
    recipe, found = places(pages, run_id)
    assert recipe["code"] == "current"
    assert recipe["other_checkout"] == str(skills / "training-isaaclab")
    assert found == [(str(skills / f"training-isaaclab/{PACKAGE}/hop_env_cfg.py"), 6)]
    # From a class that is named through its module.
    assert recipe["rewards"][1]["settings"][0]["file"].endswith("/env_cfg.py")


def test_isaaclab_run_is_saved_from_the_path_of_its_process(config, checkouts):
    source = checkouts[1] / "training-isaaclab/src"
    training = subprocess.Popen(
        [sys.executable, "-c", "input()", "--task", SKILL],
        cwd=config.engines.isaaclab.root,
        env=os.environ | {"PYTHONPATH": str(source)},
        stdin=subprocess.PIPE,
    )
    try:
        run_id = isaac_run(config, 0)
        config.server.state_dir.mkdir(exist_ok=True)
        store = SnapshotStore(config, RunLibrary(config))
        store.tick()
    finally:
        training.communicate(b"\n")
    shutil.rmtree(source)
    snapshot = store.get(run_id)
    assert f"microduck_hd1910_isaaclab/{PACKAGE}/hop_mdp.py" in {f.name for f in snapshot.files}


def score(client, config, run_id, task) -> tuple[dict, str]:
    body = {"checkpoint": {"run_id": run_id, "file": "model_5.pt"}, "task": task}
    assert client.post("/api/scores", json=body).status_code == 201
    deadline = time.monotonic() + 15
    while (found := client.get("/api/scores").json()[0])["status"] in ("queued", "running"):
        assert time.monotonic() < deadline
        time.sleep(0.1)
    folder = RunLibrary(config).path(run_id) / "evaluation" / "model_5"
    attempt = json.loads((folder / "state.json").read_text())["attempt"]
    return found, (folder / attempt / "output.log").read_text()


def test_skill_is_tested_with_the_code_of_its_checkout(config, checkouts, client):
    _, skills = checkouts
    isaac, mjlab = isaac_run(config, 4000), mjlab_run(checkouts, 4000)
    for root, run_id in ((config.engines.isaaclab.root, isaac), (skills / "training", mjlab)):
        (next(root.glob(f"logs/rsl_rl/*/{run_id.split('~')[2]}")) / "model_5.pt").write_bytes(b"x")
    found, log = score(client, config, isaac, SKILL)
    assert found["summary"]["success_rate"] == 0.98 and found["summary"]["walk_fall_rate"] is None
    assert found["motions"] == ["failure", "success"]
    source = skills / "training-isaaclab/src"
    assert f"path {source} in {config.engines.isaaclab.root}" in log
    found, log = score(client, config, mjlab, "Mjlab-Hop-Flat-MicroDuck-HD1910FT")
    assert found["status"] == "completed" and f"in {skills / 'training'}" in log

    # The jump is not a task of any other run.
    body = {"checkpoint": {"run_id": isaac, "file": "model_5.pt"}, "task": f"{SKILL}-other"}
    assert client.post("/api/scores", json=body).status_code == 422

    view = client.post("/api/viewer", json={"checkpoint": body["checkpoint"], "task": SKILL})
    assert view.status_code == 201
    spec = json.loads((config.server.state_dir / "viewer" / "spec.json").read_text())
    assert spec["env"]["PYTHONPATH"].split(os.pathsep) == [str(LOCAL_ONLY), str(source)]


def test_skill_of_another_checkout_is_offered_and_trained(config, checkouts, client):
    main, skills = checkouts
    described = 'SKILLS = {"Hop": {"title": "跳躍", **OTHER}, "Spin": SPIN}\n'
    write(skills / "training-isaaclab", {f"{PACKAGE}/skill_tests.py": described})
    source = skills / "training-isaaclab/src"
    isaac, mjlab = client.get("/api/engines").json()
    tasks = {task["name"]: task for task in isaac["tasks"]}
    assert tasks[SKILL] == {
        "name": SKILL,
        "title": "跳躍",
        "walks": False,
        "checkout": str(skills / "training-isaaclab"),
    }
    assert isaac["tasks"][0]["name"] == "Replica-Velocity-Flat-MicroDuck-HD1910FT"
    walk = tasks["Replica-Velocity-Flat-MicroDuck-HD1910"]
    assert walk["walks"] and walk["checkout"] is None
    # mjlab would write the runs of another checkout to a folder of its own.
    assert [task["name"] for task in mjlab["tasks"]] == ["Mjlab-Velocity-Flat-MicroDuck-HD1910"]

    job = client.post("/api/jobs", json=settings(task=SKILL, score=False)).json()
    done = wait_for(client, job["id"], "completed")
    saved = client.get(f"/api/runs/{done['run_id']}/code").json()["snapshot"]
    assert saved["environment"] == {"PYTHONPATH": str(source)}
    assert str(source / "microduck_hd1910_isaaclab/hop_mdp.py") in {
        file["path"] for file in saved["files"]
    }
    [run] = client.get("/api/runs").json()
    assert run["task_title"] == "跳躍"

    assert client.post("/api/jobs", json=settings(task="Other-HD1910")).status_code == 422
    assert client.post("/api/jobs", json=settings(task=SKILL, symmetry=True)).status_code == 422

    # Merged into the main checkout, it is taken from there.
    git(main, "merge", "-q", git(skills, "rev-parse", "HEAD"))
    assert TaskCatalog(config).origin("isaaclab", SKILL).first == ()


def test_skill_without_a_description_and_one_that_cannot_be_read(tmp_path):
    assert skill_titles("SKILLS: dict = {'Hop': {'seconds': 3}, 'Spin': {'title': '轉'}}") == {
        "Spin": "轉"
    }
    assert skill_titles("SKILLS = make()") == {}
