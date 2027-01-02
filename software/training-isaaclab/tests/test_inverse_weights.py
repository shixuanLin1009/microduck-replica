"""The fast ``set_const_0`` must give what MuJoCo Warp's own gives. Runs on the CPU, needs mujoco-warp."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

HERE = Path(__file__).resolve().parents[1]
ROBOT = HERE.parent / "training/src/mjlab_microduck/robot/microduck/robot_allcollisions.xml"
# Loaded by path: importing the package would import Isaac Lab.
_spec = importlib.util.spec_from_file_location(
    "inverse_weights", HERE / "src/microduck_hd1910_isaaclab/inverse_weights.py"
)
fast = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fast)

WORLDS = 5
OUTPUTS = ("dof_invweight0", "body_invweight0", "actuator_acc0", "cam_pos0", "cam_poscom0", "cam_mat0")
STATE = ("qpos", "xpos", "xquat", "xipos", "subtree_com", "cdof", "M", "qLD", "qLDiagInv", "actuator_moment")

# Two trees, a ball joint, a slide, a static body and a welded one.
MIXED = """
<mujoco>
  <worldbody>
    <body name="static" pos="0 0 1"><geom size=".1"/><camera name="c" pos="0 0 1"/></body>
    <body pos="1 0 0"><joint name="ball" type="ball"/><geom size=".1" pos=".1 0 0"/>
      <body pos=".2 0 0"><joint name="slide" type="slide" axis="1 1 0"/><geom size=".05 .1" type="capsule"/>
        <body pos=".1 0 0"><geom size=".03" mass=".2"/></body></body></body>
    <body pos="3 0 0"><freejoint/><geom type="box" size=".1 .2 .3"/></body>
  </worldbody>
  <actuator><motor joint="slide" gear="3"/><motor joint="ball" gear="1 2 3"/></actuator>
</mujoco>
"""


def robot_spec():
    spec = mujoco.MjSpec.from_file(str(ROBOT))
    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_HINGE:
            spec.add_actuator(target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    return spec


def randomized(mjm):
    """A batch in which every world has its own masses, centers, armatures and state."""
    m, d = mjwarp.put_model(mjm), mjwarp.make_data(mjm, nworld=WORLDS)
    rng = np.random.default_rng(0)
    for name, low, high in (("body_mass", 0.8, 1.2), ("body_ipos", 0.9, 1.1), ("dof_armature", 0.8, 1.2)):
        nominal = getattr(m, name)
        values = np.repeat(nominal.numpy()[:1], WORLDS, 0) * rng.uniform(low, high, (WORLDS, *nominal.numpy().shape[1:]))
        setattr(m, name, wp.array(values, dtype=nominal.dtype))
    for name in OUTPUTS:
        nominal = getattr(m, name)
        # Nonsense that the function has to overwrite.
        setattr(m, name, wp.array(np.full((WORLDS, *nominal.numpy().shape[1:]), 7.0), dtype=nominal.dtype))
    d.qpos = wp.array(d.qpos.numpy() + rng.uniform(-0.2, 0.2, d.qpos.shape), dtype=float)
    return m, d


@pytest.mark.parametrize("source", ["robot", "mixed"])
def test_equals_original(source, monkeypatch):
    mjm = robot_spec().compile() if source == "robot" else mujoco.MjModel.from_xml_string(MIXED)
    (m1, d1), (m2, d2) = randomized(mjm), randomized(mjm)
    fast.original_set_const_0(m1, d1)
    with monkeypatch.context() as patch:
        patch.setattr(fast, "original_set_const_0", lambda *a: pytest.fail("fell back to the original"))
        fast.set_const_0(m2, d2)
    for name in OUTPUTS:
        expected = getattr(m1, name).numpy()
        np.testing.assert_allclose(getattr(m2, name).numpy(), expected, rtol=2e-5, atol=1e-6, err_msg=name)
    assert np.ptp(m2.body_invweight0.numpy(), axis=0).max() > 0  # the worlds do differ
    for name in STATE:
        np.testing.assert_array_equal(getattr(d2, name).numpy(), getattr(d1, name).numpy(), err_msg=name)


def test_replay_equals_computing(monkeypatch):
    """The third call replays a graph: it must see new values in the arrays, and new arrays."""
    mjm = robot_spec().compile()
    (m1, d1), (m2, d2) = randomized(mjm), randomized(mjm)
    computed, compute = [], fast._compute
    monkeypatch.setattr(fast, "_compute", lambda *a: (computed.append(1), compute(*a)))

    def compare():
        fast.set_const_0(m2, d2)
        compute(m1, d1, True, fast._blocks(m1))
        for name in OUTPUTS:
            np.testing.assert_array_equal(getattr(m2, name).numpy(), getattr(m1, name).numpy(), err_msg=name)
        for name in STATE:
            np.testing.assert_array_equal(getattr(d2, name).numpy(), getattr(d1, name).numpy(), err_msg=name)

    compare()  # computes
    compare()  # records and replays
    for scale in (1.1, 1.2):
        before = m2.body_invweight0.numpy().copy()
        for m, d in ((m1, d1), (m2, d2)):
            m.body_mass.assign(m.body_mass.numpy() * scale)
            d.qpos.assign(d.qpos.numpy() + 0.01)
        compare()
        assert np.ptp(before - m2.body_invweight0.numpy()) > 0
    assert len(computed) == 2
    for m in (m1, m2):
        m.dof_armature = wp.array(m.dof_armature.numpy() * 2, dtype=float)
    compare()
    compare()
    assert len(computed) == 4


def test_few_launches(monkeypatch):
    """The point of it: the number of launches must not grow with bodies and joints."""
    m, d = randomized(robot_spec().compile())
    counts, launch = [], wp.launch
    monkeypatch.setattr(wp, "launch", lambda *a, **k: (counts.append(1), launch(*a, **k))[1])
    fast._update_position(m, d)
    position = len(counts)
    counts.clear()
    fast.set_const_0(m, d)
    assert len(counts) - 2 * position <= 10


def test_other_models_use_original(monkeypatch):
    mjm = mujoco.MjModel.from_xml_string(
        MIXED.replace("</worldbody>", '</worldbody><tendon><fixed name="t"><joint joint="slide" coef="1"/></fixed></tendon>')
    )
    m, d = mjwarp.put_model(mjm), mjwarp.make_data(mjm, nworld=2)
    called = []
    monkeypatch.setattr(fast, "original_set_const_0", lambda *a: called.append(a))
    fast.set_const_0(m, d)
    assert called


def test_only_replaces_the_known_version(monkeypatch):
    monkeypatch.setattr(mjwarp, "set_const_0", fast.original_set_const_0)
    monkeypatch.setattr(fast, "original_sha256", lambda: "another version")
    assert not fast.install() and mjwarp.set_const_0 is fast.original_set_const_0
    monkeypatch.undo()
    monkeypatch.setattr(mjwarp, "set_const_0", fast.original_set_const_0)
    assert fast.install() and mjwarp.set_const_0 is fast.set_const_0
