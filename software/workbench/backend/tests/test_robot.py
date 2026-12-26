import io

import numpy as np
import trimesh

from workbench.config import REPO_ROOT, RobotConfig


def write_robot(folder):
    (folder / "assets").mkdir(parents=True)
    trimesh.creation.box((0.02, 0.02, 0.02)).export(folder / "assets" / "box.stl")
    (folder / "robot_walk.xml").write_text("""
<mujoco><compiler meshdir="assets"/>
  <asset><mesh file="box.stl"/><material name="red" rgba="1 0 0 1"/></asset>
  <worldbody><body name="trunk" pos="0 0 0.1">
    <geom type="mesh" class="visual" mesh="box" material="red"/>
    <geom type="mesh" class="collision" mesh="box"/>
    <body name="leg" pos="0 0 -0.05"><joint axis="0 0 1"/>
      <geom type="mesh" class="visual" mesh="box" pos="0.01 0 0"/>
    </body>
  </body></worldbody>
</mujoco>""")
    (folder / "scene_walk.xml").write_text(
        '<mujoco><keyframe><key name="STAND" qpos="0 0 0 1 0 0 0 1.5707963"/></keyframe></mujoco>'
    )


def test_robot_parts_are_named_after_bodies(client, config):
    assert client.get("/api/robot.glb").status_code == 422  # not there yet
    write_robot(config.robot.model.parent)
    answer = client.get("/api/robot.glb")
    assert answer.status_code == 200
    scene = trimesh.load_scene(io.BytesIO(answer.content), file_type="glb")
    np.testing.assert_allclose(scene.graph["trunk"][0][:3, 3], (0, 0, 0.1), atol=1e-6)
    leg = scene.graph["leg"][0]
    np.testing.assert_allclose(leg[:3, 3], (0, 0, 0.05), atol=1e-6)
    np.testing.assert_allclose(leg[:3, 0], (0, 1, 0), atol=1e-6)  # turned as in STAND
    assert len(scene.geometry) == 2  # collision shapes are left out

    again = client.get("/api/robot.glb", headers={"If-None-Match": answer.headers["etag"]})
    assert again.status_code == 304 and not again.content


def test_default_model_exists():
    assert (REPO_ROOT / RobotConfig().model).is_file()
