"""Incremental reader for TensorBoard event files.

TensorBoard's own loader checks every record's checksum in Python, which takes about 18 s for a
20,000-iteration run. This one skips the checksum and remembers where it stopped, so polling a
run that is still training only reads the new bytes.
"""

import struct
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from google.protobuf.message import DecodeError
from tensorboard.compat.proto.event_pb2 import Event

_LENGTH = struct.Struct("<Q")
_HEADER = 12  # length + its checksum
_FOOTER = 4  # payload checksum
_MAX_RECORD = 64 * 1024 * 1024


@dataclass
class Series:
    steps: array = field(default_factory=lambda: array("q"))
    values: array = field(default_factory=lambda: array("d"))


@dataclass
class ScalarFile:
    """All scalars of one event file, extended by :meth:`refresh`."""

    path: Path
    offset: int = 0
    series: dict[str, Series] = field(default_factory=dict)
    broken: bool = False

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
            try:
                event = Event.FromString(data[position + _HEADER : end - _FOOTER])
            except DecodeError:
                self.broken = True
                break
            for value in event.summary.value:
                if value.HasField("simple_value"):
                    series = self.series.get(value.tag)
                    if series is None:
                        series = self.series[value.tag] = Series()
                    series.steps.append(event.step)
                    series.values.append(value.simple_value)
            position = end
        self.offset += position


class ScalarStore:
    """Keeps the most recently used event files in memory."""

    def __init__(self, keep: int = 8):
        self._keep = keep
        self._files: dict[Path, ScalarFile] = {}
        self._lock = Lock()

    def load(self, run_dir: Path) -> dict[str, Series]:
        """Scalars by tag. A run directory holds one event file; the newest wins if there are more."""
        files = sorted(run_dir.glob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
        if not files:
            return {}
        with self._lock:
            entry = self._files.pop(files[-1], None) or ScalarFile(files[-1])
            entry.refresh()
            self._files[files[-1]] = entry
            while len(self._files) > self._keep:
                self._files.pop(next(iter(self._files)))
            # Copies, so a later refresh cannot change what the caller is reading.
            return {tag: Series(s.steps[:], s.values[:]) for tag, s in entry.series.items()}


def downsample(series: Series, max_points: int) -> tuple[list[int], list[float]]:
    """Average neighbouring points so that at most ``max_points`` remain."""
    count = len(series.steps)
    if count <= max_points:
        return list(series.steps), list(series.values)
    steps, values = [], []
    for index in range(max_points):
        start, stop = index * count // max_points, (index + 1) * count // max_points
        steps.append(series.steps[stop - 1])
        values.append(sum(series.values[start:stop]) / (stop - start))
    return steps, values
