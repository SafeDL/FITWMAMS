"""Regression checks on matching, stop rules and comparison order."""

import numpy as np
import pandas as pd
import pytest

from ads.comparison.highD.early_evaluation import METRICS, compare
from ads.comparison.highD.early_final import decision
from ads.comparison.highD.early_fit import schedule, selection
from ads.comparison.highD.early_gate import choose, plan
from ads.flow_planner.rounD.receipt_history import changes


@pytest.mark.parametrize(
    ("b", "d", "sizes"),
    [
        (7, 20, {}),
        (11, 7, {"B": 11}),
        (17, 13, {"B": 13, "D": 13}),
        (8, 14, {"B": 8, "D": 8}),
    ],
)
def test_no_gradient_filter_and_matched_indices(b, d, sizes):
    pools = {
        k: pd.DataFrame(
            {"accepted": np.arange(25) < n, "root": range(25), "gradient": 0.0}
        )
        for k, n in (("B", b), ("D", d))
    }
    selected = selection(pools)
    assert {k: len(v) for k, v in selected.items()} == sizes
    for v in selected.values():
        ids = schedule(len(v))
        assert ids.shape == (32, 8) and all(len(set(row)) == 8 for row in ids)
        assert v.root.is_unique and v.accepted.all()


def test_joint_power_and_fallback():
    table = pd.DataFrame(
        {
            "reference": ["base"] * 3 + ["D"] * 3,
            "target_pairs": [512, 1024, 1536] * 2,
            "power": [0.8, 0.87, 0.98, 0.79, 0.91, 0.94],
        }
    )
    assert choose(table, {"base": True, "D": True}, 0.85) == (1536, True)
    assert choose(table, {"base": True, "D": False}, 0.85) == (1024, False)
    assert choose(table, {"base": False, "D": True}, 0.85) == (None, False)
    assert choose(
        table[table.target_pairs <= 1024], {"base": True, "D": True}, 0.85
    ) == (1024, False)


def test_secondary_requires_primary_and_guards():
    table = pd.DataFrame(
        [
            {
                "panel": p,
                "metric": m,
                "before_arm": arm,
                "after_arm": "B",
                "alpha": 0.05,
                "high_pp": -0.02,
                "delta_pp": -1.0,
                "progress_delta_m": -2.0,
            }
            for arm in ("base", "D")
            for p in ("tail", "natural")
            for m in METRICS
        ]
    )
    assert decision(table, True).B_superior_to_D.item()
    assert decision(table, False).B_superior_to_D.isna().all()
    changed = table.copy()
    changed.loc[0, "high_pp"] = 0.0
    status = decision(changed, True)
    assert not status.accepted.item() and not status.secondary_open.item()
    table.loc[5, "delta_pp"] = 0.001
    assert not decision(table, True).accepted.item()


def test_four_keys_and_union():
    table = pd.DataFrame(
        [
            {
                "instance": i,
                "root": i,
                "exogenous": i,
                "stream": i,
                "arm": arm,
                "collision": arm == "base" and i == 0,
                "offroad": arm == "base" and i == 0,
                "panel": "tail",
                "progress_m": 4.0 if arm == "base" else 1.0,
            }
            for i in range(4)
            for arm in ("base", "B")
        ]
    )
    pair = compare(table, [("base", "B")])
    assert pair.removed.tolist() == [1, 1, 1] and pair.common_safe.eq(3).all()
    assert pair.gate.all() and pair.progress_delta_m.eq(-3.0).all()
    only_failure = compare(table[table.instance == 0], [("base", "B")])
    assert only_failure.gate.all() and only_failure.common_safe.eq(0).all()
    assert only_failure.progress_delta_m.isna().all()
    table.loc[1, "exogenous"] = 7
    with pytest.raises(ValueError, match="Different matched"):
        compare(table, [("base", "B")])


def test_inadequate_secondary_and_development_stop():
    table = pd.DataFrame(
        [
            {
                "instance": i,
                "arm": a,
                "panel": "tail",
                "collision": i < n,
                "offroad": False,
            }
            for a, n in [("base", 22), ("B", 3), ("D", 4)]
            for i in range(1024)
        ]
    )
    gates = pd.DataFrame(
        [
            {
                "panel": p,
                "before_arm": "base",
                "after_arm": a,
                "metric": "violation",
                "gate": True,
            }
            for a in ("B", "D")
            for p in ("tail", "natural")
        ]
    )
    spec = {
        "order": ["base", "D"],
        "minimum_pp": {"base": 0.5, "D": 0.25},
        "candidates": [512, 4096],
        "alpha": 0.05,
        "shrinkage": 0.7,
        "target": 0.85,
    }
    _, result = plan(table, gates, spec)
    assert result["final_arms"] == ["base", "B", "D"] and not result["secondary"]
    gates.loc[gates.after_arm == "D", "gate"] = False
    assert plan(table, gates, spec)[1]["final_arms"] == ["base", "B"]
    gates.loc[0, "gate"] = False
    assert not plan(table, gates, spec)[1]["final_arms"]


def test_receipt_differences_are_not_masked():
    a = {"scope": {"protocol_sha256": "a"}, "costs": {"steps": 1}}
    b = {"scope": {"protocol_sha256": "b"}, "costs": {"steps": 2}}
    assert changes(a, b) == ["costs.steps", "scope.protocol_sha256"]
