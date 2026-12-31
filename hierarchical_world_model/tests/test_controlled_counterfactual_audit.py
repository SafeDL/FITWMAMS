"""Zero-advance regression checks for controlled Benchmark B scoring."""

import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from hierarchical_world_model.comparison import controlled_counterfactual_audit as audit
from hierarchical_world_model.src import frenet_conformal as fc


def test_truth_table_matches_native_geometry(tmp_path):
    audit.main(["truth-table", "--out-dir", str(tmp_path)])
    data = pd.read_csv(tmp_path / "spatial_criterion_truth_table.csv")
    assert data.match.all() and data.actual.equals(data.expected)
    assert {0.02, 0.35} <= set(data.D) and 0.02 in set(data.P) and 0 in set(data.L)
    for r in data.itertuples():
        prior = np.array([[-r.m0, r.lateral, 0.0]])
        actual = np.array([[-r.m1, 0.0, 0.0, 0.0, 1.0, 1.0]])
        size = np.array([r.length, 2.0])
        assert (
            fc.conflict(prior, actual, np.array([[r.length, 0.0, 0.0]]), size, size, r.q, 0.35)
            == r.expected
        )
    assert not data.loc[data.D.isin([0.02, 0.35]) | (data.P == 0.02), "actual"].any()
    assert data.query("m0 == -0.50 and m1 == -0.10").actual.item()
    assert not data.query("m0 == 0.005 and m1 == -0.005").actual.item()
    assert data.query("D > 0.35 and L == 0").actual.item()
    assert not data.query("L > 0").actual.any()


@pytest.mark.parametrize("domain", audit.BOX)
def test_sealed_calibration(domain):
    spec = audit.calibration(domain)
    assert round(spec["box_q"], 6) == audit.BOX[domain]
    assert spec["alpha_pct"] == (5 if domain == "exiD" else 1)


def test_bad_digest(monkeypatch):
    monkeypatch.setattr(audit, "digest", lambda path: "changed")
    with pytest.raises(ValueError, match="SHA-256"):
        audit.calibration("exiD")


def test_assignment_independent_of_input_order_and_limit():
    sites = {f"{i:064x}": i % 7 for i in range(1024)}
    rows = audit.assign(sites)
    assert audit.assign(dict(reversed(list(sites.items())))) == rows
    assert set(sites) == {r["instance"] for r in rows}
    for n in (16, 1024):
        assert Counter(r["stimulus"] for r in rows[:n]) == {"brake": n // 2, "lateral_cutin": n // 2}
    for site in set(sites.values()):
        a, b = Counter(r["stimulus"] for r in rows if r["site_id"] == site).values()
        assert abs(a - b) <= 1


def test_visible_legal_direction_and_duration():
    # Ego points north. Nearest visible actor lies on the forbidden left.
    poses = np.array([[0, 0, np.pi / 2, 10], [-1, 0, 0, 5], [2, 0, 0, 5]], float)
    valid = np.ones(3, bool)
    size = np.tile([4.0, 2.0], (3, 1))

    def choose():
        return audit.stimulus("lateral_cutin", poses, valid, size, lambda path, dims: path[:, 0] > 0)

    assert choose() == -1
    valid[2] = False
    assert choose() == 0
    valid[1] = False
    assert audit.stimulus("brake", poses, valid, size, None) == 0
    commands = [audit.command("highD", None, f, "brake", 1, 15)[0] for f in range(149)]
    assert commands == [0.0] * 40 + [-4.5] * 30 + [0.0] * 79


def test_enlarged_box_preserves_counterfactual_guard():
    a = np.array([[0.0, 0.0, 0.0, 0.0, 0.5, 0.01]])
    b = np.array([[0.0, 2.4, 0.0]])
    size = np.array([4.0, 2.0])
    prior = np.array([[0.0, -1.0, 0.0]])
    assert audit.box_conflict(prior, a, b, size, size, 1.0, 0.35)
    assert not fc.conflict(prior, a, b, size, size, 1.0, 0.35)
    assert not audit.box_conflict(a, a, b, size, size, 1.0, 0.35)


def test_litsim_last_node():
    states = np.array([[0.0, 0.0, 0.0, 10.0], [20.0, 0.0, 0.0, 0.0]])
    size = np.tile([4.0, 2.0], (2, 1))
    assert audit.litsim(states, size, np.ones(2, bool), 0.0).tolist() == [1]
    states[1, 0] += 1e-3
    assert not len(audit.litsim(states, size, np.ones(2, bool), 0.0))


def fixture_run():
    return audit.Rollout(
        np.zeros((150, 2, 4)),
        np.ones((150, 2), bool),
        np.tile([4.0, 2.0], (2, 1)),
        np.zeros((149, 2)),
        [],
        [],
        np.zeros(2, bool),
        "stream",
        1,
        {},
    )


def test_count_prefix_and_stream_guards():
    runs = {name: fixture_run() for name in audit.BRANCHES}
    assert audit.check_runs(runs) == 0
    base = runs["nominal"]
    for bad in (
        replace(base, stream="wrong"),
        replace(base, controls=base.controls[:-1]),
        replace(base, transfers=[{"frame": 39, "hop": 1}]),
    ):
        with pytest.raises(ValueError):
            audit.check_runs({**runs, "hop2": bad})
    runs["hop1"].poses[39, 1, 0] = 1.1e-9
    with pytest.raises(ValueError, match="divergence"):
        audit.check_runs(runs)
    runs["hop1"].poses[39, 1, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        audit.check_runs(runs)


def test_physical_closing_and_zone(monkeypatch):
    run = fixture_run()
    run.poses[:, 0, 0] = 7
    run.poses[55, 1, 3] = 10
    run.contacts = [(0, 1, 60)]
    (event,) = audit.physical_events(run, "highD")
    assert event["frame"] == 55 and event["kinds"] == ["closing", "contact"]
    run.contacts = []
    run.poses[55, 1, 3] = 0
    run.poses[70, 0, 0] = 22
    run.poses[72, 1, 0] = 22
    p = np.array([22.0, 0.0, 0.0])
    monkeypatch.setattr(audit.paired_control, "gates", lambda *args: [(p, p, 0.5)])
    (event,) = audit.physical_events(run, "exiD")
    assert event["frame"] == 72 and event["kinds"] == ["zone"]


def test_matching_pair_timing_and_intrinsic():
    events = audit.episodes([(1, 80, "contact"), (1, 81, "contact"), (1, 130, "zone"), (2, 82, "zone")])
    labeled = audit.label_events([deepcopy(events[2])], events)
    assert [e["intrinsic"] for e in labeled] == [False, False, True]
    alarms = audit.match_alarms(labeled, [(1, 40), (1, 41), (1, 90), (2, 45), (3, 70)])
    row = {"detectors": {"dual": alarms}, "true_events": 2}
    scores = audit.detector_metrics([row], "dual")
    assert (scores["tp"], scores["fp"], scores["fn"], scores["intrinsic_alarms"]) == (2, 1, 0, 1)
    assert scores["mean_lead_s"] == 1.6
    assert scores["precision"] == 2 / 3 and scores["recall"] == 1
    for f in (39, 80, 81):
        assert audit.match_alarms(labeled[:1], [(1, f)])[0]["label"] == "false_positive"
    assert audit.detector_metrics([], "dual")["recall"] is None


def test_pair_orientation_and_empty_subset():
    rows = [
        {"hop1_secondary": a, "hop2_secondary": b}
        for a, b in [(True, False), (True, True), (False, False)]
    ]
    stats = audit.paired(rows, "secondary")
    assert stats["eliminated"] == 1 and stats["added"] == 0 and stats["difference_pp"] < 0
    assert stats["mcnemar_exact_p"] == 1 and stats["tango_low99_pp"] < stats["newcombe_high95_pp"]
    assert audit.paired([], "rescue")["pairs"] == 0


def test_atomic_resume_and_reject_wrong_identity(tmp_path):
    path = tmp_path / "chunk_0000.json"
    record = {"instance": "x"}
    row = {
        **record,
        "steps": 596,
        "max_prefix_error": 0.0,
        "nan_count": 0,
        "detectors": {key: [] for key in audit.DETECTORS},
        **{name + "_steps": 149 for name in audit.BRANCHES},
    }
    audit.atomic(path, json.dumps({"identity": "seal", "rows": [row]}))
    assert not list(tmp_path.glob("*.tmp"))
    assert audit.read_part(path, "seal", [record])["rows"] == [row]
    with pytest.raises(ValueError):
        audit.read_part(path, "other", [record])
    with pytest.raises(ValueError):
        audit.read_part(path, "seal", [{"instance": "y"}])


@pytest.mark.parametrize(
    "sign,frame,eligible", [(1, 39, False), (-1, 40, False), (1, 41, True), (0, 41, False)]
)
def test_contact_at_anchor_prevents_effective_command(sign, frame, eligible):
    row = {"sign": sign, "nominal_contacts": [(1, 2, 1), (0, 2, frame)], "stimulus": "brake"}
    audit.classify_stimulus(row)
    assert row["eligible_stimulus"] is eligible


def test_no_mixing_different_sources_on_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "calibration", lambda domain: {})
    monkeypatch.setattr(audit, "pool_records", lambda domain: ({}, [{"instance": "test"}]))

    class StopBeforeSteps(Exception):
        pass

    def stop(*args, **kwargs):
        raise StopBeforeSteps

    monkeypatch.setattr(audit, "ProcessPoolExecutor", stop)
    with pytest.raises(StopBeforeSteps):
        audit.run_domain(tmp_path, "highD", 1, 1)
    monkeypatch.setattr(audit, "digest", lambda path: "different")
    with pytest.raises(ValueError, match="cannot mix"):
        audit.run_domain(tmp_path, "highD", 1, 1)
