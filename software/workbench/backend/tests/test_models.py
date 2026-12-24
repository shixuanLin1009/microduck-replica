import io
import zipfile

import pytest
import trimesh

SETTINGS = """<config>
  <object id="9"><metadata key="name" value="group"/>
    <part id="{part}"><metadata key="name" value="bracket.STL"/></part></object>
  <plate><metadata key="plater_name" value="PLA white"/>
    <model_instance><metadata key="object_id" value="9"/></model_instance></plate>
</config>"""


@pytest.fixture
def library(config):
    folder = config.models.folders[0] / "sub"
    folder.mkdir(parents=True)
    scene = trimesh.Scene()
    box = trimesh.creation.box((10, 20, 30))
    scene.add_geometry(box, node_name="a", geom_name="box")
    moved = trimesh.transformations.translation_matrix((50, 0, 0))
    scene.graph.update(frame_to="b", matrix=moved, geometry="box")
    path = folder / "project.3mf"
    path.write_bytes(scene.export(file_type="3mf"))
    key = next(iter(trimesh.load_scene(path).geometry))
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("Metadata/model_settings.config", SETTINGS.format(part=key))
    (folder / "broken.3mf").write_text("not a model")
    (folder / "notes.txt").write_text("ignored")


def test_parts_of_a_print_project(library, client):
    files = {f["name"]: f for f in client.get("/api/models").json()}
    assert files.keys() == {"project.3mf", "broken.3mf"}
    assert files["project.3mf"]["folder"] == "cad/sub"

    url = f"/api/models/{files['project.3mf']['id']}"
    [part] = client.get(url).json()["parts"]
    assert (part["name"], part["plate"], part["copies"]) == ("bracket", "PLA white", 2)
    assert part["size_mm"] == [10, 20, 30]
    assert part["closed"] and part["volume_cm3"] == 6

    mesh = trimesh.load(io.BytesIO(client.get(f"{url}/parts/0.stl").content), file_type="stl")
    assert mesh.bounds.tolist() == [[-5, -10, -15], [5, 10, 15]]
    assert client.get(f"{url}/parts/1.stl").status_code == 404


def test_unreadable_and_unknown_files(library, client):
    files = {f["name"]: f["id"] for f in client.get("/api/models").json()}
    assert client.get(f"/api/models/{files['broken.3mf']}").status_code == 422
    assert client.get("/api/models/0000").status_code == 404
