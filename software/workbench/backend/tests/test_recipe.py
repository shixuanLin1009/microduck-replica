import io
import shutil
import subprocess
import time
import zipfile
from datetime import datetime, timedelta

from conftest import ISAAC_TASK, settings, wait_for

from workbench.origins import Origin
from workbench.recipe import flatten, guess_task
from workbench.runs import RunLibrary
from workbench.snapshots import SnapshotStore
from workbench.sources import CodeFile, CodeIndex, live_files

OWN = "microduck_hd1910_isaaclab/src/microduck_hd1910_isaaclab"
LIBRARY = "isaaclab_tasks/contrib/microduck"


def train(client, **changes) -> str:
    job = client.post("/api/jobs", json=settings(**changes)).json()
    return wait_for(client, job["id"], "completed")["run_id"]


def rewards(recipe: dict) -> dict[str, dict]:
    return {term["name"]: term for term in recipe["rewards"]}


def place(ref: dict) -> tuple[str, int]:
    return ref["file"], ref["line"]


def test_current_code_is_explained(client, config):
    query = {"engine": "isaaclab", "task": ISAAC_TASK}
    response = client.get("/api/recipe", params=query)
    assert response.status_code == 200, response.text
    recipe = response.json()
    terms = rewards(recipe)
    assert {name: term["kind"] for name, term in terms.items()} == {
        "track_lin_vel": "reward",
        "air_time": "reward",
        "action_rate_l2": "penalty",
        "head_bias": "penalty",  # its function returns a negative number
        "gone": "off",
    }

    walk = terms["track_lin_vel"]
    assert walk["params"] == {"std": 0.3}
    assert place(walk["code"]) == (f"{OWN}/rewards.py", 1)
    assert "Follow the commanded walking speed" in walk["code"]["text"]
    # Your own class wins over the one it inherits from.
    assert [place(ref) for ref in walk["settings"]] == [
        (f"{OWN}/env_cfg.py", 9),
        (f"{LIBRARY}/flat_env_cfg.py", 5),
    ]
    # A change in __post_init__ happens after the class is made.
    assert place(terms["air_time"]["settings"][0]) == (f"{OWN}/env_cfg.py", 17)
    assert [ref["own"] for ref in terms["action_rate_l2"]["settings"]] == [False]
    assert terms["gone"]["code"] is None
    assert place(recipe["override"]) == (f"{OWN}/env_cfg.py", 6)

    assert terms["action_rate_l2"]["stages"] == [
        {"iteration": 500, "value": -0.2},
        {"iteration": 1500, "value": -1.0},
    ]
    sections = {section["id"]: section["terms"] for section in recipe["sections"]}
    [joint_pos] = sections["observations"]
    assert joint_pos["group"] == "policy"
    assert place(joint_pos["settings"][0]) == (f"{LIBRARY}/flat_env_cfg.py", 20)
    assert sections["terminations"][0]["params"] == {"limit_angle": 1.22}
    assert sections["terminations"][0]["settings"][0]["line"] == 15
    assert recipe["timing"]["actions_per_second"] == 50

    # The engine is only started again after the code changed.
    dumps = config.server.state_dir / "current" / "isaaclab" / "dumps"
    client.get("/api/recipe", params=query)
    assert dumps.read_text() == "x"
    source = config.engines.isaaclab.root.parent / "project/src/microduck_hd1910_isaaclab"
    (source / "env_cfg.py").write_text("# moved\n" + (source / "env_cfg.py").read_text())
    recipe = client.get("/api/recipe", params=query).json()
    assert dumps.read_text() == "xx"
    assert rewards(recipe)["track_lin_vel"]["settings"][0]["line"] == 10

    unknown = {"engine": "isaaclab", "task": "../../x"}
    assert client.get("/api/recipe", params=unknown).status_code == 422


def test_code_is_saved_with_each_training(client, config):
    project = config.engines.isaaclab.root.parent / "project"
    git = ["git", "-C", str(project), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "first version"]):
        subprocess.run([*git, *command], check=True)
    source = project / "src/microduck_hd1910_isaaclab/rewards.py"
    original = source.read_text()
    source.write_text(original + "\n\ndef deleted_function(env):\n    return tried(env)\n")
    first = train(client, name="first", mass_kg=0.9)

    # The function is removed again, as happens after an experiment.
    source.write_text(original)
    second = train(client, name="second", reward_weights={"air_time": 1.5})

    saved = client.get(f"/api/runs/{first}/code").json()["snapshot"]
    assert saved["before_start"] is True
    assert saved["environment"] == {"MICRODUCK_HD1910_MASS_KG": "0.9"}
    assert "--run_name" in saved["command"] and saved["packages"] == ["rsl_rl==6.0"]
    [state] = [s for s in saved["git"] if s["folder"] == str(project)]
    assert state["subject"] == "first version" and "+def deleted_function" in state["diff"]
    names = {file["name"] for file in saved["files"]}
    assert {f"{OWN}/rewards.py", f"{LIBRARY}/mdp.py"} <= names
    assert "microduck_hd1910_isaaclab/pyproject.toml" in names

    url = f"/api/runs/{first}/code/file"
    text = client.get(url, params={"name": f"{OWN}/rewards.py"}).json()
    assert "def deleted_function" in text
    assert client.get(url, params={"name": "../snapshot.json"}).status_code == 404
    archive = zipfile.ZipFile(io.BytesIO(client.get(f"/api/runs/{first}/code.zip").content))
    assert {f"files/{OWN}/rewards.py", "params/env.yaml", "git/project.patch"} <= set(
        archive.namelist()
    )

    recipe = client.get(f"/api/runs/{first}/recipe").json()
    assert recipe["code"] == "saved"
    assert "tried(env)" in rewards(recipe)["gone"]["code"]["text"]
    assert rewards(recipe)["air_time"]["contribution"] > 0

    changes = client.get(f"/api/runs/{first}/changes", params={"after": second}).json()
    assert {"name": "env.rewards.air_time.weight", "before": 3.0, "after": 1.5} in changes[
        "settings"
    ]
    [file] = changes["files"]
    assert (file["name"], file["status"]) == (f"{OWN}/rewards.py", "changed")
    assert "-def deleted_function(env):" in file["diff"]

    other = client.get(f"/api/runs/{first}/changes", params={"after": "mjlab~a~b"})
    assert other.status_code == 422

    # Against the code on disk now, which the second run used too.
    now = client.get(f"/api/runs/{second}/changes").json()
    assert now["files"] == []
    # The run's own weight is a difference; its number of iterations is not one of the task.
    assert [change["name"] for change in now["settings"]] == ["env.rewards.air_time.weight"]


def test_training_from_a_terminal_is_saved_too(config):
    config.server.state_dir.mkdir()
    runs = RunLibrary(config)
    store = SnapshotStore(config, runs)
    logs = config.engines.isaaclab.log_root / "flat"
    new, old = (
        logs / f"{datetime.now() - timedelta(seconds=age):%Y-%m-%d_%H-%M-%S}_{name}"
        for name, age in (("new", 20), ("old", 4000))
    )
    for run in (new, old):
        (run / "params").mkdir(parents=True)
    store.tick()
    snapshot = store.get(f"isaaclab~flat~{new.name}")
    assert snapshot.before_start is False and 19 <= snapshot.seconds_after_start <= 40
    # The files were written by the test just now, so after that start.
    assert f"{OWN}/rewards.py" in snapshot.changed_since_start
    assert store.get(f"isaaclab~flat~{old.name}") is None


def test_run_of_a_waiting_job_is_not_saved_twice(config):
    config.server.state_dir.mkdir()
    store = SnapshotStore(config, RunLibrary(config))
    store.before_job(7, "walk_wb7", Origin(config.engines.isaaclab), ["train"], {})
    name = f"{datetime.now():%Y-%m-%d_%H-%M-%S}_walk_wb7"
    (config.engines.isaaclab.log_root / "flat" / name / "params").mkdir(parents=True)
    store.tick()
    run_id = f"isaaclab~flat~{name}"
    assert store.get(run_id) is None
    store.attach(7, run_id)
    assert store.get(run_id).before_start is True


def test_training_starts_even_if_the_code_cannot_be_saved(client, config):
    folder = config.server.state_dir / "snapshots"
    time.sleep(0.1)
    shutil.rmtree(folder)
    folder.write_text("in the way")
    run_id = train(client)
    folder.unlink()
    assert client.get(f"/api/runs/{run_id}/code").json()["snapshot"] is None
    recipe = client.get(f"/api/runs/{run_id}/recipe").json()
    assert recipe["code"] == "current" and rewards(recipe)["track_lin_vel"]["code"]


MJLAB = """\
from lib import make_base

for _terrain, _rough in (("Flat", False), ("Rough", True)):
    register_mjlab_task(
        task_id=f"Duck-{_terrain}-HD1910",
        env_cfg=make_duck_env_cfg(rough=_rough),
    )


def make_duck_env_cfg(rough):
    cfg = make_base()
    cfg.rewards["pose"].params["std"] = 1
    cfg.rewards["pose"].weight = 0.5
    cfg.rewards["pose"].weight = 1.0
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head"] = Obs(func=mdp.head)
    cfg.observations["actor"].terms["imu"].noise = None
    return cfg
"""
BASE = """\
def make_base():
    rewards = {
        "pose": RewardTermCfg(func=mdp.pose, weight=0.0),
        "slip": RewardTermCfg(func=mdp.slip, weight=-1.0),
    }
    actor_terms = {"imu": Obs(func=mdp.imu)}
    critic_terms = {
        **actor_terms,
        "height": Obs(func=mdp.height),
    }
    return Cfg(rewards=rewards, terminations={"fell": Done(func=mdp.fell)})
"""


def test_mjlab_style_settings_are_found(tmp_path):
    files = [
        CodeFile("own.py", tmp_path / "own.py", True, "own"),
        CodeFile("lib.py", tmp_path / "lib.py", False, "lib"),
    ]
    code = CodeIndex(files, {"own.py": MJLAB, "lib.py": BASE}).task("Duck-Flat-HD1910")

    def lines(section, term, group=None):
        return [(r.file, r.line, r.sets_weight) for r in code.settings(section, term, group)]

    assert lines("rewards", "pose") == [
        ("own.py", 14, True),
        ("own.py", 13, True),
        ("own.py", 12, False),
        ("lib.py", 3, True),
    ]
    assert lines("rewards", "slip") == [("lib.py", 4, True)]
    assert lines("terminations", "fell") == [("lib.py", 11, False)]
    assert lines("observations", "imu", "actor") == [("own.py", 17, False), ("lib.py", 6, False)]
    assert lines("observations", "imu", "critic") == [("lib.py", 6, False)]
    assert lines("observations", "height", "critic") == [("lib.py", 9, False)]
    assert lines("observations", "height", "actor") == []
    assert lines("observations", "head", "critic") == [("own.py", 16, False)]
    assert code.override("rewards").line == 10


def test_big_and_hidden_files_are_left_out(config):
    project = config.engines.isaaclab.root.parent / "project"
    (project / "logs").mkdir()
    (project / "logs" / "a.py").write_text("x")
    (project / ".secret.toml").write_text("x")
    (project / "mesh.stl").write_text("x")
    (project / "big.json").write_text("x" * 3_000_000)
    names = {file.name for file in live_files(config.engines.isaaclab)}
    assert not {name for name in names if any(w in name for w in ("logs", "secret", "stl", "big"))}


TASKS = """\
from lib import make_hop, make_walk

WALK = RunnerCfg(experiment_name="duck_walk")

for _ground, _rough in (("Flat", False), ("Rough", True)):
    register_mjlab_task(
        task_id=f"Mjlab-Walk-{_ground}-MicroDuck-HD1910", env_cfg=make_walk(_rough), rl_cfg=WALK
    )
for _skill, _make in (("Hop", make_hop), ("KickLeft", make_walk)):
    register_mjlab_task(
        task_id=f"Mjlab-{_skill}-Flat-MicroDuck-HD1910FT",
        env_cfg=_make(),
        rl_cfg=replace(WALK, experiment_name=f"microduck_hd1910ft_{_skill.lower()}"),
    )
for _name in names_made_by_code():
    register_mjlab_task(task_id=_name)
"""
SKILLS = """\
def make_walk(rough=False):
    return Env(rewards={"track": Term(weight=1.0)})


def make_hop():
    cfg = make_walk()
    cfg.rewards["jump"] = Term(weight=5.0)
    return cfg
"""


def test_tasks_registered_in_a_loop(tmp_path):
    files = [CodeFile(f"{n}.py", tmp_path / f"{n}.py", True, n) for n in ("tasks", "lib")]
    index = CodeIndex(files, {"tasks.py": TASKS, "lib.py": SKILLS})
    assert [(r.task, index.experiment(r)) for r in index.registrations] == [
        ("Mjlab-Walk-Flat-MicroDuck-HD1910", "duck_walk"),
        ("Mjlab-Walk-Rough-MicroDuck-HD1910", "duck_walk"),
        ("Mjlab-Hop-Flat-MicroDuck-HD1910FT", "microduck_hd1910ft_hop"),
        ("Mjlab-KickLeft-Flat-MicroDuck-HD1910FT", "microduck_hd1910ft_kickleft"),
    ]
    hop = index.task("Mjlab-Hop-Flat-MicroDuck-HD1910FT")
    assert [(ref.file, ref.line) for ref in hop.settings("rewards", "jump")] == [("lib.py", 7)]
    assert index.task("Mjlab-KickLeft-Flat-MicroDuck-HD1910FT").settings("rewards", "jump") == []

    def guess(experiment: str, terrain: str = "plane") -> tuple[str | None, bool]:
        return guess_task(index, experiment, {"scene": {"terrain": {"terrain_type": terrain}}})

    assert guess("duck_walk") == ("Mjlab-Walk-Flat-MicroDuck-HD1910", False)
    assert guess("duck_walk", "generator") == ("Mjlab-Walk-Rough-MicroDuck-HD1910", False)
    assert guess("microduck_hd1910ft_hop") == ("Mjlab-Hop-Flat-MicroDuck-HD1910FT", False)
    # The folder had another name when this one was trained.
    assert guess("microduck_hd1910_hop_v2") == ("Mjlab-Hop-Flat-MicroDuck-HD1910FT", True)
    assert guess("microduck_hd1910_dance") == (None, False)


def test_terms_that_code_names(tmp_path):
    lines = """\
from lib import base

def make():
    cfg = base()
    critic = cfg.observations["critic"].terms
    critic["height"] = Term(func=mdp.height)
    for name, weight in [
        ("head", 1.0),
        ("trunk", 2.0),
    ]:
        cfg.rewards[name] = Term(weight=weight)
        cfg.rewards[f"{name}_rate"] = Term(weight=0.5)
    return cfg

register_mjlab_task(task_id="T", env_cfg=make())
"""
    index = CodeIndex([CodeFile("a.py", tmp_path / "a.py", True, "a")], {"a.py": lines})

    def places(*where: str) -> list[int]:
        return [ref.line for ref in index.task("T").settings(*where)]

    assert places("observations", "height", "critic") == [6]
    assert places("observations", "height", "actor") == []
    assert places("rewards", "trunk") == [9]
    assert places("rewards", "trunk_rate") == [12]
    assert places("rewards", "unknown") == []


def test_flatten():
    assert flatten({"a": {"b": 1, "c": [1, 2]}, "d": {}}, "env") == {
        "env.a.b": 1,
        "env.a.c": [1, 2],
        "env.d": {},
    }
