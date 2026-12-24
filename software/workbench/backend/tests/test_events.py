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
    assert list(store.load(tmp_path)["reward"].values) == [1.0]
    path.write_bytes(data)
    series = store.load(tmp_path)["reward"]
    assert (list(series.steps), list(series.values)) == ([0, 1], [1.0, 2.0])


def test_damaged_file_keeps_what_was_read(tmp_path):
    path = tmp_path / "events.out.tfevents.1.pc.1.0"
    with path.open("wb") as stream:
        write_scalars(stream, 0, {"reward": 1.0})
        stream.write(b"\xff" * 64)
    assert list(ScalarStore().load(tmp_path)["reward"].values) == [1.0]


def test_downsample_averages_and_keeps_the_last_step():
    series = Series()
    series.steps.extend(range(1000))
    series.values.extend(float(i) for i in range(1000))
    steps, values = downsample(series, 100)
    assert len(steps) == 100 and steps[-1] == 999
    assert math.isclose(values[0], 4.5)
