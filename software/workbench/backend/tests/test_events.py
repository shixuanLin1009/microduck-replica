import math

import pytest
from fake_train import write_scalars

from workbench import events
from workbench.events import ScalarFile, ScalarStore, Series, downsample


def test_reads_only_complete_records_and_continues(tmp_path):
    path = tmp_path / "events.out.tfevents.1.pc.1.0"
    with path.open("wb") as stream:
        write_scalars(stream, 0, {"reward": 1.0})
        write_scalars(stream, 1, {"reward": 2.0})
    data = path.read_bytes()
    store = ScalarStore()

    path.write_bytes(data[:-5])  # the second record is still being written
    assert list(store.load(tmp_path, ["reward"])["reward"].values) == [1.0]
    path.write_bytes(data)
    series = store.load(tmp_path, ["reward"])["reward"]
    assert (list(series.steps), list(series.values)) == ([0, 1], [1.0, 2.0])


def test_quick_and_full_decoding_agree(tmp_path):
    """Records with one value take a shortcut after the first; others must not."""
    steps = [0, 1, 127, 128, 20_000, 3_000_000_000]
    long_tag = "Episode_Reward/" + "x" * 200  # its length needs two bytes
    with (tmp_path / "events.out.tfevents.1.pc.1.0").open("wb") as stream:
        for step in steps:
            write_scalars(stream, step, {"a": step / 2})
            write_scalars(stream, step, {long_tag: -step, "b": 1.5})
            write_scalars(stream, step, {long_tag: 7.0})
        write_scalars(stream, 5, {"a": float("nan")})
    store = ScalarStore()
    found = store.load(tmp_path, ["a", "b", long_tag, "missing"])
    assert store.tags(tmp_path) == sorted(found) == sorted(["a", "b", long_tag])
    assert store.load(tmp_path).keys() == found.keys()
    assert list(found["a"].steps) == [*steps, 5]
    assert list(found["a"].values)[:-1] == [step / 2 for step in steps]
    assert math.isnan(found["a"].values[-1])
    assert list(found["b"].values) == [1.5] * len(steps)
    assert list(found[long_tag].steps) == [step for step in steps for _ in range(2)]
    assert list(found[long_tag].values) == [v for step in steps for v in (-step, 7.0)]


@pytest.fixture
def table(tmp_path):
    """A training's file with everything that breaks its regular rows, and its true content."""
    path, truth = tmp_path / "events.out.tfevents.1.pc.1.0", {}
    tags = ["Loss/value", "Performance/collection_time", "Episode_Reward/" + "x" * 200]
    with path.open("wb") as stream:
        for iteration in range(700):
            step = iteration + 16_000 if iteration < 600 else iteration  # more, then fewer digits
            row = {tag: math.sin(iteration * (i + 1)) for i, tag in enumerate(tags)}
            if iteration == 50:
                del row[tags[1]]  # a value is missing once
            if iteration > 300:
                row["Loss/valuf"] = iteration  # a new tag of a known length
            if iteration == 400:
                row = dict(reversed(row.items()))
            for tag, value in row.items():
                write_scalars(stream, step + (tag == tags[2]), {tag: value})
                truth.setdefault(tag, []).append((step + (tag == tags[2]), value))
            if iteration == 500:
                write_scalars(stream, step, {tags[0]: 1.0, tags[1]: 2.0})  # two in one record
                truth[tags[0]].append((step, 1.0))
                truth[tags[1]].append((step, 2.0))
    return path, truth


def check(found, truth):
    assert found.keys() == truth.keys()
    for tag, points in truth.items():
        assert list(found[tag].steps) == [step for step, _ in points]
        assert list(found[tag].values) == pytest.approx([value for _, value in points], abs=1e-6)


@pytest.mark.parametrize("block", [64, 1000, 4096, 4 * 1024 * 1024])
def test_rows_are_read_like_single_records(table, block, monkeypatch):
    monkeypatch.setattr(events, "_BLOCK", block)
    path, truth = table
    file = ScalarFile(path)
    check(file.read(), truth)
    assert file.offset == path.stat().st_size


def test_growing_file(table, tmp_path):
    path, truth = table
    data = path.read_bytes()
    growing = tmp_path / "growing"
    file = ScalarFile(growing)
    for end in [*range(0, len(data), 7919), len(data)]:
        growing.write_bytes(data[:end])
        file.refresh()
    check(file.read(), truth)


def test_most_records_are_read_as_rows(table, monkeypatch):
    """Reading record by record is about 20 times slower."""
    single = []
    split = events._split
    monkeypatch.setattr(events, "_split", lambda record: (single.append(1), split(record))[1])
    path, truth = table
    ScalarFile(path).refresh()
    assert len(single) < 0.05 * sum(map(len, truth.values()))


def test_damaged_file_keeps_what_was_read(tmp_path):
    path = tmp_path / "events.out.tfevents.1.pc.1.0"
    with path.open("wb") as stream:
        write_scalars(stream, 0, {"reward": 1.0})
        stream.write(b"\xff" * 64)
    assert list(ScalarStore().load(tmp_path, ["reward"])["reward"].values) == [1.0]


def test_downsample_averages_and_keeps_the_last_step():
    series = Series()
    series.steps.extend(range(1000))
    series.values.extend(float(i) for i in range(1000))
    steps, values = downsample(series, 100)
    assert len(steps) == 100 and steps[-1] == 999
    assert math.isclose(values[0], 4.5)
