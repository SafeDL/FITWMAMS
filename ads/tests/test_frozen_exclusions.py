"""Frozen history, intake compatibility and full retained pool coverage."""

import hashlib
import pickle
from types import SimpleNamespace

import pandas as pd
import pytest

from ads.comparison import (
    closed_loop_discovery,
    closed_loop_supply,
    curved_intake,
    lane_panels,
)
from ads.comparison import frozen_exclusions as frozen
from ads.comparison.protocol import ADS, DOMAINS


@pytest.fixture
def small_freeze(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(frozen, "POOL_SIZE", 2)
    frozen.QUOTA.mkdir(parents=True)
    for name in frozen.POOLS:
        rows = [
            dict(domain=d, **{k: f"{d}-{name}-{k}-{i}" for k in frozen.POOL_FIELDS})
            for d in DOMAINS
            for i in range(2)
        ]
        pd.DataFrame(rows).to_csv(frozen.QUOTA / name, index=False)
    path = ADS / "exiD/carl"
    path.mkdir(parents=True)
    (path / "roster.csv").write_text("instance,policy_stream_id\n001,123\n001,123\n")
    (path / "progress.pkl").write_bytes(
        pickle.dumps(
            {
                "rows": [
                    {"instance": "001", "root": "A"},
                    {"root": "B", "physical": "abc"},
                ]
            }
        )
    )
    (path / "selection.csv").write_text("domain,root_id\nexiD,A\ninD,wrong\n")
    (path / "panel.json").write_text('{"cases":[{"instance_id":"panel"}]}')
    (path / "metrics.csv").write_text("risk,step\n1,42\n")
    knots = frozen.QUOTA / "rounD_conditional_knots"
    knots.mkdir()
    (knots / "000.csv").write_text("root_sha256\nknot\n")
    loop = frozen.COMPARISON / "closed_loop"
    loop.mkdir()
    (loop / "natural_repair_test.csv").write_text(
        "domain,policy_stream,reference_identity\nrounD,abc,ref\nexiD,xyz,\n"
    )
    return frozen.build()


def test_sources_and_replay(small_freeze):
    assert frozen.verify() == small_freeze == frozen.build()
    assert set(small_freeze["missing_legacy_sources"]) == {
        str(p) for p in frozen.LEGACY
    }
    data = frozen.load_exclusions("exiD")
    assert data.by_field["instance"] == {"001"}
    assert {"001", "A", "B", "abc", "xyz", "123", "panel"} <= data.all_ids
    assert not {"knot", "wrong", "ref", "42"} & data.all_ids
    assert len(data.all_ids) == 2 * 2 * 4 + 7
    assert frozen.overlaps(SimpleNamespace(instance_id="001"), data)
    assert not frozen.overlaps({"ignored": "A", "root_id": "new"}, data)
    sources = data.manifest["sources"]
    for p in (ADS / "exiD/carl/roster.csv", ADS / "exiD/carl/progress.pkl"):
        info = sources[str(p)]
        assert info["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
        assert info["bytes"] == p.stat().st_size
        assert info["contributions"]["exiD"]["instance"] == 1
    assert not any("frozen_exclusions/" in p for p in sources)
    assert "knot" in frozen.load_exclusions("rounD").by_field["root_sha256"]


def test_guard_and_integrity(small_freeze):
    source = ADS / "exiD/carl/roster.csv"
    source.write_text("instance\nchanged\n")
    with pytest.raises(ValueError, match="Source mismatch"):
        frozen.verify()
    with pytest.raises(FileExistsError):
        frozen.build()
    assert "changed" not in frozen.load_exclusions("exiD").all_ids
    frozen.build(force=True)
    assert "changed" in frozen.load_exclusions("exiD").all_ids
    (frozen.OUTPUT / "exiD_exclusions.csv.gz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Frozen file mismatch"):
        frozen.load_exclusions("exiD")


def test_pool_incomplete(small_freeze):
    path = frozen.QUOTA / "natural_pool.csv"
    table = pd.read_csv(path)
    table.loc[0, "root_id"] = ""
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="natural_pool.csv"):
        frozen.build(force=True)


def test_ring_source_without_legacy_files(small_freeze, monkeypatch):
    ring = curved_intake.ring
    legacy = ring.fresh_search.legacy
    original = ring.exclusions
    monkeypatch.setattr(legacy, "configuration", lambda: (1, 2, 3, 4))
    monkeypatch.setattr(ring.base, "world_setup", lambda: [None])
    monkeypatch.setattr(legacy, "ScenarioSampler", lambda *a: None)
    monkeypatch.setattr(legacy, "References", lambda *a: None)
    monkeypatch.setattr(legacy, "graph", lambda: None)
    with frozen.use_frozen_exclusions("rounD") as data:
        denied = curved_intake.RingSource("tail", 20260926).denied
        assert denied == ring.exclusions(ring.ROOT)
        assert set(denied) == set(ring.fresh_search.FIELDS)
        assert "knot" in denied["physical"] and "ref" in denied["external"]
        for name in frozen.POOLS:
            for key, field in (
                ("root", "root_id"),
                ("physical", "root_sha256"),
                ("external", "exogenous_sha256"),
            ):
                assert f"rounD-{name}-{field}-0" in denied[key]
        assert (
            closed_loop_discovery.reservations(domain="rounD")["history"]
            == data.all_ids
        )
    assert ring.exclusions is original


@pytest.mark.parametrize("domain", ["exiD", "inD"])
def test_lane_source_and_restoration(small_freeze, monkeypatch, domain):
    lane = curved_intake.lane
    original = (
        lane.history,
        curved_intake.collect,
        lane_panels.collect,
        closed_loop_supply.reservations,
    )
    for name in ("ScenarioSampler", "Observations", "ReferenceSampler"):
        monkeypatch.setattr(curved_intake.search, name, lambda *a: None)
    monkeypatch.setattr(curved_intake, "world_assets", lambda *a: None)
    with pytest.raises(RuntimeError, match="stop"), frozen.use_frozen_exclusions(
        domain
    ) as data:
        denied = curved_intake.LaneSource(domain, "natural", 20260926).denied
        assert (
            denied == lane_panels.collect(domain=domain, final=True)[0] == data.all_ids
        )
        assert closed_loop_supply.reservations(domain)["history"] == denied
        if domain == "exiD":
            assert lane.history() == denied
        for name in frozen.POOLS:
            assert f"{domain}-{name}-instance_id-1" in denied
        denied.clear()
        assert data.all_ids
        raise RuntimeError("stop")
    assert original == (
        lane.history,
        curved_intake.collect,
        lane_panels.collect,
        closed_loop_supply.reservations,
    )


@pytest.mark.parametrize("domain", DOMAINS)
def test_real_frozen_coverage(domain):
    data = frozen.load_exclusions(domain)
    for name in ("quota_pool.csv", "natural_pool.csv"):
        table = pd.read_csv(frozen.QUOTA / name, dtype=str)
        rows = table[table.domain == domain]
        assert len(rows) == 7500
        for field in ("root_id", "root_sha256", "exogenous_sha256", "instance_id"):
            assert rows[field].nunique() == 7500
            assert set(rows[field]) <= data.by_field[field] <= data.all_ids


def test_training_cohorts_are_not_datasets(small_freeze):
    path = ADS / "highD/keep_inventory.json"
    path.parent.mkdir()
    path.write_text(
        '{"rows":[{"domain":"tail_generated","root":"kept"},'
        '{"domain":"exiD","root":"wrong"}]}'
    )
    frozen.build(force=True)
    assert frozen.load_exclusions("highD").by_field["root"] == {"kept"}
