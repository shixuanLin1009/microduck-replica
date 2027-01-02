"""Incremental reader for TensorBoard event files.

TensorBoard's own loader checks every record's checksum in Python, which takes about 18 s for a
20,000-iteration run. This one skips the checksum and remembers where it stopped, so polling a
run that is still training only reads the new bytes.

Trainers write one record per value and the same tags in the same order at every iteration. So an
iteration is a row of bytes in which only the wall times, steps, values and checksums change, and
a file is a table of such rows. Rows are decoded many at a time with numpy, after checking that
all their other bytes are equal. Where the table breaks, for example when the step number needs
one more byte, records are read one by one until the next whole iteration.
"""

import struct
from array import array
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import NamedTuple

import numpy as np
from google.protobuf.message import DecodeError
from tensorboard.compat.proto.event_pb2 import Event

_LENGTH = struct.Struct("<Q")
_HEADER = 12  # length + its checksum
_FOOTER = 4  # payload checksum
_FLOAT = struct.Struct("<f")
_STEP = 10  # where the step's digits start, after the wall time and the step's own marker
_MAX_DIGITS = 9  # of 7 bits each
_MAX_RECORD = 64 * 1024 * 1024
_BLOCK = 4 * 1024 * 1024  # read at once
_STRIPE = 256  # rows compared at once; few enough to stay in the processor's cache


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
        unread = self.path.stat().st_size - self.offset
        if self.broken or unread <= 0:
            return
        buffer = bytearray(min(_BLOCK, unread))
        kept = 0  # bytes at the start of the buffer that belong to a record not yet complete
        with self.path.open("rb", buffering=0) as stream:
            stream.seek(self.offset)
            while count := stream.readinto(memoryview(buffer)[kept:]):
                filled = kept + count
                used = self._read(memoryview(buffer)[:filled])
                self.offset += used
                if self.broken:
                    return
                kept = filled - used
                buffer[:kept] = buffer[used:filled]
                if kept == len(buffer):
                    buffer = buffer + bytes(kept)  # a record longer than the buffer

    def _read(self, data: memoryview) -> int:
        """Store the scalars of all complete records. Returns where they end."""
        position = 0
        row: list[_Cell] = []  # the records since the last time the first one's tag was written
        while position + _HEADER <= len(data):
            (length,) = _LENGTH.unpack_from(data, position)
            end = position + _HEADER + length + _FOOTER
            if length > _MAX_RECORD:
                self.broken = True
                break
            if end > len(data):
                break  # still being written, or in the next block
            record = bytes(data[position + _HEADER : end - _FOOTER])
            step, middle = _split(record)
            series = self._known.get(middle)
            if row and series is row[0].series:
                if rows := self._read_rows(data, position, row):
                    position += rows * (position - row[0].start)
                    row = []
                    continue
                row = []
            if series is not None:
                series.steps.append(step)
                series.values.append(_FLOAT.unpack_from(record, len(record) - _FLOAT.size)[0])
                row.append(_Cell(series, position, end, len(record) - len(middle) - _FLOAT.size))
            elif self._add(record, middle):
                row = []
            else:
                self.broken = True
                break
            position = end
        return position

    @staticmethod
    def _read_rows(data: memoryview, position: int, row: list["_Cell"]) -> int:
        """Store the iterations from ``position`` on that look like ``row``. Returns how many."""
        start = row[0].start
        width = position - start
        count = (len(data) - position) // width
        if not count:
            return 0
        pattern = np.frombuffer(data, np.uint8, width, start)
        fixed = np.full(width, 0xFF, np.uint8)  # the bits that are equal in all rows
        digits = np.zeros((len(row), _MAX_DIGITS), np.intp)
        present = np.zeros((len(row), _MAX_DIGITS), np.uint8)
        values = np.empty((len(row), _FLOAT.size), np.intp)
        for index, cell in enumerate(row):
            first = cell.start - start + _HEADER
            last = cell.end - start - _FOOTER
            step, size = first + _STEP, cell.head - _STEP
            fixed[first + 1 : first + 9] = 0  # wall time
            fixed[step : first + cell.head] = 0x80  # the step's digits; this bit says "more follow"
            fixed[last - _FLOAT.size : last + _FOOTER] = 0  # value and checksum
            digits[index, :size] = range(step, step + size)
            present[index, :size] = 0x7F
            values[index] = range(last - _FLOAT.size, last)
        table = np.frombuffer(data, np.uint8, count * width, position).reshape(count, width)
        count = _equal_rows(table, pattern, fixed)
        table = table[:count]
        steps = np.zeros((count, len(row)), np.int64)
        for place in range(max(cell.head for cell in row) - _STEP):
            part = np.take(table, digits[:, place], axis=1) & present[:, place]
            steps |= part.astype(np.int64) << 7 * place
        floats = np.take(table, values.ravel(), axis=1).view("<f4")
        for index, cell in enumerate(row):
            cell.series.steps.frombytes(steps[:, index].tobytes())
            cell.series.values.frombytes(floats[:, index].tobytes())
        return count

    def _add(self, record: bytes, middle: bytes) -> bool:
        """Store the scalars of a record of a new form. False when it is damaged."""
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


class _Cell(NamedTuple):
    """Where a record is, and how many of its bytes come before its tag."""

    series: Series
    start: int
    end: int
    head: int


def _equal_rows(table: np.ndarray, pattern: np.ndarray, fixed: np.ndarray) -> int:
    """How many rows from the first on have the ``fixed`` bits of ``pattern``."""
    scratch = np.empty((min(len(table), _STRIPE), len(pattern)), np.uint8)
    for first in range(0, len(table), _STRIPE):
        rows = table[first : first + _STRIPE]
        differs = scratch[: len(rows)]
        np.bitwise_xor(rows, pattern, out=differs)
        np.bitwise_and(differs, fixed, out=differs)
        if differs.max():
            return first + int(differs.any(axis=1).argmax())
    return len(table)


def _split(record: bytes) -> tuple[int, bytes]:
    """The step, and what stands between step and value. Empty if the record looks different."""
    if record[:1] == b"\x09" and record[9:_STEP] == b"\x10":  # wall time, then step
        step = shift = 0
        for index in range(_STEP, min(_STEP + _MAX_DIGITS, len(record))):
            byte = record[index]
            step |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                return step, record[index + 1 : -_FLOAT.size]
    return 0, b""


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
