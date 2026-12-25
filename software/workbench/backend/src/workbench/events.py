"""Incremental reader for TensorBoard event files.

TensorBoard's own loader checks every record's checksum in Python, which takes about 18 s for a
20,000-iteration run. This one skips the checksum and remembers where it stopped, so polling a
run that is still training only reads the new bytes. Trainers write one record per value, and
between the step and the value all records of a tag are equal, so only the first is fully decoded.
"""

import struct
from array import array
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from google.protobuf.message import DecodeError
from tensorboard.compat.proto.event_pb2 import Event

_LENGTH = struct.Struct("<Q")
_HEADER = 12  # length + its checksum
_FOOTER = 4  # payload checksum
_FLOAT = struct.Struct("<f")
_STEP = 10  # where the step's digits start, after the wall time and the step's own marker
_MAX_RECORD = 64 * 1024 * 1024


@dataclass
class Series:
    steps: array = field(default_factory=lambda: array("q"))
    values: array = field(default_factory=lambda: array("f"))  # stored as 32 bits in the file


@dataclass
class ScalarFile:
    """All scalars of one event file, extended by :meth:`refresh`."""

    path: Path
    offset: int = 0
    series: dict[str, Series] = field(default_factory=dict)
    broken: bool = False
    lock: Lock = field(default_factory=Lock)
    # The bytes between step and value -> the series they belong to.
    _known: dict[bytes, Series] = field(default_factory=dict)

    def read(self, tags: Iterable[str] | None = None) -> dict[str, Series]:
        """Copies of the wanted series, or of all, so a later refresh cannot change them."""
        with self.lock:
            self.refresh()
            wanted = self.series if tags is None else tags
            found = {tag: self.series[tag] for tag in wanted if tag in self.series}
            return {tag: Series(s.steps[:], s.values[:]) for tag, s in found.items()}

    def tags(self) -> list[str]:
        with self.lock:
            self.refresh()
            return sorted(self.series)

    def refresh(self) -> None:
        if self.broken or self.path.stat().st_size <= self.offset:
            return
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            data = stream.read()
        position = 0
        while position + _HEADER <= len(data):
            (length,) = _LENGTH.unpack_from(data, position)
            end = position + _HEADER + length + _FOOTER
            if length > _MAX_RECORD:
                self.broken = True
                break
            if end > len(data):
                break  # still being written
            if not self._add(data[position + _HEADER : end - _FOOTER]):
                self.broken = True
                break
            position = end
        self.offset += position

    def _add(self, record: bytes) -> bool:
        """Store the scalars of one record. False when it is damaged."""
        middle = None
        if record[:1] == b"\x09" and record[9:_STEP] == b"\x10":  # wall time, then step
            step = shift = 0
            for index in range(_STEP, min(_STEP + 9, len(record))):
                byte = record[index]
                step |= (byte & 0x7F) << shift
                shift += 7
                if byte < 0x80:
                    middle = record[index + 1 : -_FLOAT.size]
                    break
            if series := self._known.get(middle):
                series.steps.append(step)
                series.values.append(_FLOAT.unpack_from(record, len(record) - _FLOAT.size)[0])
                return True
        try:
            event = Event.FromString(record)
        except DecodeError:
            return False
        for value in event.summary.value:
            if value.HasField("simple_value"):
                series = self.series.setdefault(value.tag, Series())
                series.steps.append(event.step)
                series.values.append(value.simple_value)
                if middle and middle == _middle(value.tag):
                    self._known[middle] = series
        return True


@lru_cache(maxsize=1024)
def _middle(tag: str) -> bytes:
    """What stands between step and value in a record that holds only this tag and its value."""
    value = Event(summary={"value": [{"tag": tag, "simple_value": 1.0}]})
    return value.SerializeToString()[: -_FLOAT.size]


class ScalarStore:
    """Keeps the most recently used event files in memory."""

    def __init__(self, keep: int = 8):
        self._keep = keep
        self._files: dict[Path, ScalarFile] = {}
        self._lock = Lock()

    def file(self, run_dir: Path) -> ScalarFile | None:
        """A run directory holds one event file; the newest wins if there are more."""
        files = sorted(run_dir.glob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
        if not files:
            return None
        # Reading happens under the file's own lock, so a long file does not hold up other runs.
        with self._lock:
            entry = self._files.pop(files[-1], None) or ScalarFile(files[-1])
            self._files[files[-1]] = entry
            while len(self._files) > self._keep:
                self._files.pop(next(iter(self._files)))
            return entry

    def load(self, run_dir: Path, tags: Iterable[str] | None = None) -> dict[str, Series]:
        file = self.file(run_dir)
        return file.read(tags) if file else {}

    def tags(self, run_dir: Path) -> list[str]:
        file = self.file(run_dir)
        return file.tags() if file else []


def downsample(series: Series, max_points: int) -> tuple[list[int], list[float]]:
    """Average neighbouring points so that at most ``max_points`` remain."""
    count = len(series.steps)
    if count <= max_points:
        return list(series.steps), list(series.values)
    edges = np.arange(max_points + 1) * count // max_points
    values = np.asarray(series.values, dtype=np.float64)
    means = np.add.reduceat(values, edges[:-1]) / np.diff(edges)
    return np.asarray(series.steps)[edges[1:] - 1].tolist(), means.tolist()
