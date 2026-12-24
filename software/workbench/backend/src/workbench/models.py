"""Reads printable parts (3MF and STL) for the parts page. Files are never changed."""

import hashlib
import re
import threading
import zipfile
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import trimesh
from pydantic import BaseModel

from .config import Config

SUFFIXES = (".3mf", ".stl")


class ModelFile(BaseModel):
    id: str
    name: str
    folder: str
    size_bytes: int
    modified_at: float


class Part(BaseModel):
    index: int
    name: str
    # Print plate in a Bambu Studio project, e.g. its material and colour.
    plate: str | None
    copies: int
    size_mm: list[float]  # x, y, z
    triangles: int
    # Only a closed surface has a volume.
    closed: bool
    volume_cm3: float | None


class ModelDetail(BaseModel):
    file: ModelFile
    parts: list[Part]


def _bambu_names(path: Path) -> dict[str, tuple[str, str | None]]:
    """Part id -> (name, plate name), from the settings Bambu Studio adds to a 3MF."""
    try:
        with zipfile.ZipFile(path) as archive:
            root = ElementTree.fromstring(archive.read("Metadata/model_settings.config"))
    except (KeyError, zipfile.BadZipFile, ElementTree.ParseError):
        return {}

    def value(element, key: str) -> str | None:
        found = element.find(f"metadata[@key='{key}']")
        return None if found is None else found.get("value")

    plates = {
        value(instance, "object_id"): value(plate, "plater_name")
        for plate in root.iter("plate")
        for instance in plate.iter("model_instance")
    }
    return {
        part.get("id"): (value(part, "name") or "", plates.get(item.get("id")) or None)
        for item in root.iter("object")
        for part in item.iter("part")
    }


@lru_cache(maxsize=4)
def _load(path: Path, _modified: float) -> list[tuple[Part, bytes]]:
    scene = trimesh.load_scene(path)
    names = _bambu_names(path) if path.suffix.lower() == ".3mf" else {}
    copies: dict[str, list] = {}
    for node in scene.graph.nodes_geometry:
        transform, geometry = scene.graph[node]
        copies.setdefault(geometry, []).append(transform)

    parts = []
    for key, transforms in copies.items():
        mesh = scene.geometry[key].copy()
        if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
            continue
        # As it lies on the print bed, moved to the origin.
        mesh.apply_transform(transforms[0])
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
        name, plate = names.get(key, (path.stem if len(copies) == 1 else key, None))
        closed = bool(mesh.is_watertight)
        part = Part(
            index=len(parts),
            name=re.sub(r"\.stl$", "", name, flags=re.IGNORECASE),
            plate=plate,
            copies=len(transforms),
            size_mm=[round(float(v), 2) for v in mesh.extents],
            triangles=len(mesh.faces),
            closed=closed,
            volume_cm3=round(abs(float(mesh.volume)) / 1000, 2) if closed else None,
        )
        parts.append((part, mesh.export(file_type="stl")))
    return parts


class ModelLibrary:
    def __init__(self, config: Config):
        self._folders = config.models.folders
        self._lock = threading.Lock()

    def _files(self) -> dict[str, tuple[Path, Path]]:
        """File id -> (path, library folder)."""
        return {
            hashlib.sha256(str(path).encode()).hexdigest()[:16]: (path, folder)
            for folder in self._folders
            for path in folder.rglob("*")
            if path.suffix.lower() in SUFFIXES and path.is_file()
        }

    @staticmethod
    def _describe(file_id: str, path: Path, folder: Path) -> ModelFile:
        stat = path.stat()
        return ModelFile(
            id=file_id,
            name=path.name,
            folder=str(path.parent.relative_to(folder.parent)),
            size_bytes=stat.st_size,
            modified_at=stat.st_mtime,
        )

    def files(self) -> list[ModelFile]:
        found = [self._describe(key, *paths) for key, paths in self._files().items()]
        return sorted(found, key=lambda file: file.modified_at, reverse=True)

    def _parts(self, file_id: str) -> list[tuple[Part, bytes]]:
        path, _ = self._files()[file_id]
        with self._lock:  # so that two requests do not read the same large file twice
            try:
                return _load(path, path.stat().st_mtime)
            except Exception as error:
                raise ModelError(f"無法讀取 {path.name}：{error}") from error

    def detail(self, file_id: str) -> ModelDetail:
        parts = [part for part, _ in self._parts(file_id)]
        return ModelDetail(file=self._describe(file_id, *self._files()[file_id]), parts=parts)

    def stl(self, file_id: str, index: int) -> bytes:
        parts = self._parts(file_id)
        if not 0 <= index < len(parts):
            raise KeyError(index)
        return parts[index][1]


class ModelError(ValueError):
    """The file exists but cannot be read as a model."""
