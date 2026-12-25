import math

from fake_train import write_scalars

from workbench.events import ScalarStore, Series, downsample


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
