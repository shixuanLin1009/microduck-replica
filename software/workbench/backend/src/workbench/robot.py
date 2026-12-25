"""The robot's visible parts as one glTF file, read from its MuJoCo description.

Each body of the description is one node with the same name, so the page can place it with the
recorded pose of that body.
"""

import threading
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import trimesh
from trimesh.transformations import quaternion_matrix, rotation_matrix

from .models import ModelError

# Screws and bearings do not need the triangles that a shell needs.
MAX_TRIANGLES = 1100
MAX_TRIANGLES_LARGE = 5000
LARGE_M = 0.045


def _numbers(element: ElementTree.Element, name: str, default: str) -> np.ndarray:
    return np.array(element.get(name, default).split(), dtype=float)


def _transform(element: ElementTree.Element) -> np.ndarray:
    matrix = quaternion_matrix(_numbers(element, "quat", "1 0 0 0"))
    matrix[:3, 3] = _numbers(element, "pos", "0 0 0")
    return matrix


def _load_part(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path)
    large = mesh.extents.max() > LARGE_M
    limit = MAX_TRIANGLES_LARGE if large else MAX_TRIANGLES
    if len(mesh.faces) > limit:
        mesh = mesh.simplify_quadric_decimation(face_count=limit, aggression=4)
    return trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)


def _standing_joints(description: Path) -> list[float]:
    """Joint angles of the STAND keyframe, which is in the scene file beside the robot's file."""
    scene = description.with_name(description.name.replace("robot_", "scene_"))
    try:
        key = ElementTree.parse(scene).find(".//key[@name='STAND']")
    except (OSError, ElementTree.ParseError):
        return []
    return [] if key is None else [float(value) for value in key.get("qpos", "").split()[7:]]


@lru_cache(maxsize=2)
def _build(description: Path, _modified: float) -> bytes:
    root = ElementTree.parse(description).getroot()
    compiler = root.find("compiler")
    folder = description.parent / (compiler.get("meshdir", "") if compiler is not None else "")
    files = {
        mesh.get("name") or Path(mesh.get("file")).stem: folder / mesh.get("file")
        for mesh in root.iter("mesh")
        if mesh.get("file")
    }
    colors = {
        material.get("name"): _numbers(material, "rgba", "0.7 0.7 0.7 1")
        for material in root.iter("material")
    }
    angles = iter(_standing_joints(description))
    parts: dict[str, trimesh.Trimesh] = {}
    scene = trimesh.Scene()

    def add(body: ElementTree.Element, parent: np.ndarray) -> None:
        pose = parent @ _transform(body)
        for joint in body.findall("joint"):
            pose = pose @ rotation_matrix(next(angles, 0.0), _numbers(joint, "axis", "0 0 1"))
        name = body.get("name")
        by_color: dict[tuple[float, ...], list[trimesh.Trimesh]] = {}
        for geom in body.findall("geom"):
            if geom.get("class") != "visual" or geom.get("mesh") not in files:
                continue
            key = geom.get("mesh")
            if key not in parts:
                parts[key] = _load_part(files[key])
            color = colors.get(geom.get("material"), np.array([0.7, 0.7, 0.7, 1.0]))
            piece = parts[key].copy().apply_transform(_transform(geom))
            by_color.setdefault(tuple(color), []).append(piece)
        scene.graph.update(frame_to=name, matrix=pose)
        for i, (color, pieces) in enumerate(by_color.items()):
            mesh = trimesh.util.concatenate(pieces)
            mesh.visual = trimesh.visual.TextureVisuals(
                material=trimesh.visual.material.PBRMaterial(
                    baseColorFactor=color, metallicFactor=0.0, roughnessFactor=0.65
                )
            )
            scene.add_geometry(
                mesh,
                node_name=f"{name}__{i}",
                geom_name=f"{name}__{i}",
                parent_node_name=name,
            )
        for child in body.findall("body"):
            add(child, pose)

    for body in root.findall("worldbody/body"):
        add(body, np.eye(4))
    if not scene.geometry:
        raise ModelError(f"{description.name} 裡沒有可以顯示的零件")
    # Without normals the page shades each triangle flat, which suits printed parts.
    return scene.export(file_type="glb", include_normals=False)


class RobotModel:
    def __init__(self, description: Path):
        self._description = description
        self._lock = threading.Lock()

    def version(self) -> str:
        try:
            return f'"{self._description.stat().st_mtime_ns:x}"'
        except OSError:
            raise ModelError(f"找不到機器人的模型檔 {self._description}") from None

    def glb(self) -> bytes:
        self.version()
        with self._lock:  # so that two requests do not simplify the same meshes twice
            try:
                return _build(self._description, self._description.stat().st_mtime)
            except (OSError, ValueError, ElementTree.ParseError) as error:
                raise ModelError(f"無法讀取機器人的模型：{error}") from error
