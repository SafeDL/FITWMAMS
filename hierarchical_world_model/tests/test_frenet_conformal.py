import gzip
from types import SimpleNamespace

import numpy as np
import pytest

from hierarchical_world_model.comparison import conformal_evaluation as pilot
from hierarchical_world_model.comparison import conformal_train as train
from hierarchical_world_model.src import frenet_conformal as fc


def test_merge_only_complete_batches(tmp_path):
    parts = [tmp_path / f"{index:04}.csv" for index in range(2)]
    target = tmp_path / "spatial.csv.gz"
    parts[0].write_bytes(b"instance,risk\n001,0.19000000000000003\n")
    with pytest.raises(FileNotFoundError):
        pilot.seal_batches(parts, target)
    parts[1].write_bytes(b"instance,other\n002,0\n")
    with pytest.raises(ValueError, match="批次列名"):
        pilot.seal_batches(parts, target)
    assert not target.exists() and all(p.exists() for p in parts)

    parts[1].write_bytes(b"instance,risk\n002,1\n")
    expected = parts[0].read_bytes() + b"002,1\n"
    pilot.seal_batches(parts, target)
    assert gzip.decompress(target.read_bytes()) == expected
    assert all(not p.exists() for p in parts)
    with pytest.raises(FileExistsError):
        pilot.seal_batches(parts, target)


@pytest.mark.parametrize("domain", train.BLIND_DOMAINS)
def test_first_batch_parity_before_and_after_merge(tmp_path, monkeypatch, domain):
    from hierarchical_world_model.comparison import compliant_mechanism as mechanism

    planner = mechanism.panel.GROUPS[domain][1]
    batches = tmp_path / planner
    batches.mkdir()
    monkeypatch.setattr(pilot, "folder", lambda _: tmp_path)
    width = 8 if domain == "rounD" else 1
    header = "instance,method,archive_match\n"
    rows = [f"{index:04},{pilot.EMP},True\n" for index in range(1024)]
    first = batches / "0000.csv"
    first.write_text(header + "".join(rows[:width]))
    pilot.verify_parity(domain)
    merged = batches.with_suffix(".csv.gz")
    second = batches / f"{width:04}.csv"
    second.write_text(header + "".join(rows[width:]))
    pilot.seal_batches([first, second], merged)
    pilot.verify_parity(domain)
    merged.write_bytes(gzip.compress((header + rows[0]).encode()))
    with pytest.raises(ValueError, match="不完整"):
        pilot.verify_parity(domain)


@pytest.mark.parametrize("domain, counts", [("rounD", (15, 3, 4)), ("inD", (21, 6, 6))])
def test_partition_and_context(domain, counts):
    split = train.partition(domain)
    assert tuple(len(split[key]) for key in train.SPLITS) == counts
    assert len(set().union(*split.values())) == sum(counts)
    recording = split["train"][0]
    windows = (
        train.ring_windows(recording)
        if domain == "rounD"
        else train.lane_windows(domain, recording)
    )
    window = next(windows)
    samples = train.route_samples([window, window], True)
    assert len(np.unique(samples["identity"], axis=0)) == len(samples["h"])
    assert np.isfinite(samples["x"]).all() and samples["x"].shape[1] == 12
    assert np.any(samples["x"][:, 8:])
    if domain == "rounD":
        graph = train.RoundaboutRoadGraph()
        for key, path in zip(window[-1], window[1].paths, strict=True):
            rebuilt = graph.route(tuple(map(int, key.split(","))))
            np.testing.assert_array_equal(rebuilt.points, path.points)


@pytest.mark.parametrize("domain", train.BLIND_DOMAINS)
def test_gate_identity_no_bank(domain, monkeypatch):
    model = fc.Predictor().eval()
    monkeypatch.setattr(pilot, "predictor", lambda name: model)
    monkeypatch.setattr(
        np, "load", lambda *args, **kwargs: pytest.fail("unexpected load")
    )
    world = SimpleNamespace(
        mode="selective",
        frame=0,
        present=np.ones((1, 2), bool),
        assets=SimpleNamespace(deviation_m=0.1, deviation_speed=0.1),
        references=np.zeros((2, 150, 6)),
        switched=np.zeros(2, bool),
        takeovers=[],
    )
    with pilot.gate(domain, pilot.Config(5, 0.25, 3.0)):
        method = (
            pilot.curved.ring.World.check_takeover
            if domain == "rounD"
            else pilot.curved.lane.CurvedWorld._takeover
        )
        method(world, np.zeros((2, 6)), True)
    assert not world.takeovers and not world.switched.any()


@pytest.mark.parametrize("steps", pilot.HORIZONS)
def test_ring_identity_after_guard(monkeypatch, steps):
    scene = next(train.ring_windows(train.partition("rounD")["train"][0]))[1]
    world = SimpleNamespace(
        scene=scene,
        size=scene.size,
        mode="selective",
        frame=0,
        deviated_frame=-1,
        first_conflict_frame=-1,
        takeovers=[],
        assets=SimpleNamespace(
            deviation_m=0.1, deviation_speed=0.1, npc=SimpleNamespace(accepted_gap=1.2)
        ),
        references=np.zeros((len(scene.paths), 150, 6)),
        switched=np.zeros(len(scene.paths), bool),
        trace=np.zeros((1, len(scene.paths), 6)),
        historical=np.zeros((len(scene.paths), 50, 6)),
        present=np.ones((1, len(scene.paths)), bool),
    )
    world.trace[0, 0, 0] = 1.0
    monkeypatch.setattr(pilot, "predictor", lambda name: None)
    monkeypatch.setattr(
        np, "load", lambda *args, **kwargs: pytest.fail("unexpected load")
    )
    monkeypatch.setattr(fc, "predict", lambda *args, **kwargs: np.zeros((1, steps, 6)))
    with pilot.gate("rounD", pilot.Config(5, 0.25, 3.0, steps)):
        pilot.curved.ring.World.check_takeover(world, world.trace[0], True)
    assert world.m2_counts[0] > 0 and not world.m2_counts[2]
    assert not world.takeovers and not world.switched.any()
