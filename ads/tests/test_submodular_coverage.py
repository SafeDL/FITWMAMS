"""验证轨迹分离边界、嵌套收益、分配器与离线贪心的适用范围。"""

import json
import math
import pickle
from itertools import permutations, product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ads.common.counterfactual_world import CAUSAL_CLASSES, CELLS, RISK_BANDS
from ads.comparison import closed_loop_discovery as discovery
from ads.comparison import closed_loop_discovery_report as report
from ads.comparison import discovery_alignment
from ads.comparison.closed_loop_discovery import CoveragePolicy
from ads.comparison.curved_intake import LaneSource, RingSource
from ads.comparison.protocol import ADS, SEED, sha256
from ads.failure_search.submodular_coverage import (
    PRIOR_STEPS,
    RADII,
    WINDOW,
    SubmodularAllocator,
    SubmodularCoverage,
    offline_submodular_select,
)


def shape(offset):
    return {
        "ego": np.zeros((31, 2)),
        "npc": np.empty((31, 0, 2)),
        "duration_s": 1 + offset / 2,
    }


def candidate(root, cell, offset):
    return {"root_id": root, "cell_g": cell, "shape": shape(offset)}


@pytest.mark.parametrize(
    "folder, allocation",
    [
        ("exiD/carl/closed_loop/discovery/development/0/submodular_handback", CoveragePolicy),
        ("highD/carl/closed_loop/discovery/alignment/0/cem", discovery_alignment.AlignmentAllocation),
    ],
)
def test_archived_search_progress(folder, allocation):
    path = ADS / folder / "progress.pkl"
    receipt = json.loads(path.with_name("receipt.json").read_text())
    assert sha256(path) == receipt[path.name]
    state = discovery.read_progress(path)
    assert isinstance(state["allocation"], allocation)
    assert state["spec"] == json.loads(path.with_name("protocol.json").read_text())


def test_empty_and_nested_utility_across_cells_and_seeds():
    assert CELLS == list(product(RISK_BANDS, CAUSAL_CLASSES))
    assert len(set(CELLS)) == 12
    assert RADII == (0.5, 1.0, 2.0, 4.0)
    coverage = SubmodularCoverage()
    assert coverage.utility() == 0
    empty = coverage.summary()
    first = 4 * math.log1p(math.log(2))
    assert coverage.marginal_gain(1, CELLS[0], shape(0)) == pytest.approx(first)
    assert coverage.potential_gain(1, CELLS[0]) == pytest.approx(first)
    assert coverage.summary() == empty
    for cell in CELLS:
        assert coverage.add(1, cell, shape(0)) == pytest.approx(first)
    assert coverage.summary()["covered_cells"] == 12
    assert coverage.utility() == pytest.approx(12 * first)
    coverage.add(1, CELLS[0], shape(5))
    coverage.add(2, CELLS[0], shape(0))
    expected = 11 * first + 4 * math.log1p(math.log(3) + math.log(2))
    assert coverage.utility() == pytest.approx(expected)
    assert coverage.summary()["root_counts"] == {1: 13, 2: 1}
    with pytest.raises(ValueError):
        coverage.add(3, ("below_B1", CAUSAL_CLASSES[0]), shape(0))


@pytest.mark.parametrize("offset", [0, 0.5, 1, 2, 4, 4.25])
def test_strict_radius_boundary(offset):
    coverage = SubmodularCoverage()
    coverage.add(1, CELLS[0], shape(0))
    gain = coverage.add(1, CELLS[0], shape(offset))
    counts = {radius: 1 + (offset > radius) for radius in RADII}
    assert coverage.summary()["per_radius_counts"] == counts
    assert (gain > 0) == (offset > 0.5)


def test_neighbour_assignment_permutation_is_redundant():
    trajectory = shape(0)
    trajectory["npc"] = np.tile([[[10, 0], [-10, 0]]], (31, 1, 1))
    other = dict(trajectory, npc=trajectory["npc"][:, ::-1])
    coverage = SubmodularCoverage()
    coverage.add(1, CELLS[0], trajectory)
    assert coverage.add(1, CELLS[0], other) == 0
    assert coverage.add(1, CELLS[0], shape(0)) > 0


def test_diminishing_gain_within_and_between_seeds():
    coverage = SubmodularCoverage()
    target = candidate(1, CELLS[0], 0)
    previous = coverage.marginal_gain(**target)
    for root, offset in [(1, 5), (2, 0), (1, 10), (1, 1), (1, 0)]:
        before = coverage.utility()
        delta = coverage.add(root, CELLS[0], shape(offset))
        assert coverage.utility() == pytest.approx(before + delta)
        assert delta > 0
        current = coverage.marginal_gain(**target)
        assert 0 <= current < previous
        previous = current
    assert previous == 0


def test_parent_potential_precedes_score_and_respects_native_cursor():
    allocator = SubmodularAllocator()
    pool = SimpleNamespace(current=[], cursor=0)
    assert allocator.select_parent(pool, {}.__getitem__) is None
    rows = [
        {
            "root_id": root,
            "risk_band": CELLS[0][0],
            "causal_class": CELLS[0][1],
            "score": score,
        }
        for root, score in [(1, 1.0), (2, 0.2), (3, 0.3)]
    ]
    for step in range(6):
        allocator.coverage.add(1, CELLS[0], shape(step * 5))
    gain = allocator.coverage.potential_gain(1, CELLS[0])
    assert gain == pytest.approx(
        allocator.coverage.marginal_gain(1, CELLS[0], shape(30))
    )
    pool.current = [0, 1, 2]
    assert allocator.select_parent(pool, rows.__getitem__) == 2
    pool.cursor += 1
    assert allocator.select_parent(pool, rows.__getitem__) == 1
    assert pool.current == [2, 1, 0]


def test_window_phase_exploration_and_cost_in_physical_steps():
    allocator = SubmodularAllocator()
    weights = {"joint": 0.2, "initial": 0.4, "knots": 0.4}
    reserve = {"fresh": 0.25, "joint": 0.15, "initial": 0.045, "knots": 0.045}
    row = {"phase": "progress", "physical_steps": 149, "Q_hb": False}
    result = {}
    for action, minimum in reserve.items():
        p = allocator.probabilities("progress", 1, weights, row=result)
        assert result["cold"] and p[action] > minimum
        assert sum(p.values()) == pytest.approx(1)
        assert all(p[name] >= floor - 1e-12 for name, floor in reserve.items())
        allocator.observe(dict(row, operator=action))
    hit = dict(
        row,
        operator="knots",
        Q_hb=True,
        root_id=1,
        risk_band=CELLS[0][0],
        causal_class=CELLS[0][1],
    )
    gain = allocator.observe(hit, shape(0))
    assert gain > 0
    assert allocator.rate("progress", "knots", 2) == pytest.approx(
        (1 + gain) / (149 * 2 + PRIOR_STEPS)
    )
    assert (
        allocator.rate("progress", "knots", 1)
        == allocator.rate("progress", "knots", 2) / 2
    )
    assert allocator.rate("progress", "fresh", 1) == allocator.rate(
        "progress", "fresh", 2
    )
    restored = pickle.loads(pickle.dumps(allocator))
    p = restored.probabilities("progress", 1, weights, row=result)
    assert not result["cold"] and p["knots"] > p["initial"]
    assert p["fresh"] > restored.probabilities("progress", 2, weights)["fresh"]
    restored.probabilities("terminal", 1, weights, row=result)
    assert result["cold"]
    assert WINDOW == 32 and PRIOR_STEPS == 149
    for _ in range(WINDOW):
        restored.observe(dict(row, operator="knots", physical_steps=250))
    assert restored.rate("progress", "knots", 2) == 1 / (PRIOR_STEPS + WINDOW * 250)


def utility(candidates):
    coverage = SubmodularCoverage()
    for item in candidates:
        coverage.add(item["root_id"], item["cell_g"], item["shape"])
    return coverage.utility()


def test_offline_greedy_matches_exhaustive_separated_example():
    cases = [
        dict(candidate(root, CELLS[cell], offset), id=i)
        for i, (root, cell, offset) in enumerate(
            [(1, 0, 0), (1, 0, 0), (1, 0, 5), (2, 0, 5), (2, 1, 0)]
        )
    ]
    ranking = offline_submodular_select(cases)
    assert [row["id"] for row in ranking] == [0, 4, 3, 2, 1]
    assert all("marginal_gain" not in row for row in cases)
    assert ranking[-1]["marginal_gain"] == 0
    for k in range(len(cases) + 1):
        selected = offline_submodular_select(cases, k)
        optimum = max(utility(group) for group in permutations(cases, k))
        value = utility(selected)
        assert value == pytest.approx(optimum)
        assert value >= (1 - 1 / math.e) * optimum
        assert sum(row["marginal_gain"] for row in selected) == pytest.approx(value)


def test_offline_geometry_updates_only_at_admitted_radii():
    cases = [candidate(1, CELLS[0], x) for x in (0, 1, 1.5, 2, 3.25, 4.5, 5)]
    selected = offline_submodular_select(cases)
    coverage = SubmodularCoverage()
    for pick in selected:
        expected = max(coverage.marginal_gain(**row) for row in cases)
        assert pick["marginal_gain"] == pytest.approx(expected)
        coverage.add(1, CELLS[0], pick["shape"])


def test_distance_threshold_alone_is_not_a_partition():
    # 中心与所有邻居距离小于 0.5 m，邻居彼此距离均在 (0.5, 1] m。
    # 先收中心将压制全部邻居，反序可在最细尺度保留 120 个代表。
    center = candidate(1, CELLS[0], 0)
    neighbours = []
    for frame, axis, sign in product(range(1, 31), range(2), (-1, 1)):
        point = candidate(1, CELLS[0], 0)
        point["shape"]["ego"][frame, axis] = sign * 0.49 * math.sqrt(31)
        neighbours.append(point)
    greedy = offline_submodular_select([center, *neighbours], len(neighbours))
    assert utility(greedy) < (1 - 1 / math.e) * utility(neighbours)


@pytest.mark.parametrize(
    ("domain", "planner", "source_cls"),
    [("exiD", "carl", LaneSource), ("rounD", "flow_planner", RingSource)],
)
def test_native_parent_and_operator_feedback(domain, planner, source_cls):
    """只驱动原生采样、扰动与成本回传，合成反馈不作为仿真证据。"""
    source = SimpleNamespace(
        flow=SimpleNamespace(count=3),
        stream=SEED,
        draws=0,
        rng=np.random.default_rng(SEED),
    )
    source.sample = source_cls.sample.__get__(source)
    policy = CoveragePolicy(domain, planner, SEED)
    policy.initial = 8
    earned = []
    for attempt in range(128):
        row = {"attempt": attempt, "site_id": 0}
        latent = policy.propose(source, row)
        if row["parent"] is not None:
            assert policy.state.pool.parent() == row["parent"]
        qualified = attempt % 3 == 0
        row.update(
            risk_band=CELLS[attempt % 12][0],
            causal_class=CELLS[attempt % 12][1],
            eligible=True,
            score=1.0 if qualified else 0.5,
            outcome_sha256=str(attempt),
            violation=qualified,
            world_valid_prefix=True,
            F=qualified,
            Q=qualified,
            Q_hb=qualified,
            background_steps=149,
            ads_steps=149,
            witness_steps=298 if qualified else 0,
            physical_steps=596 if qualified else 298,
        )
        if domain == "rounD":
            row.update(
                outcome_hash=str(attempt),
                reference_identity=latent[1],
                terminal=149 if qualified else None,
                background_valid=True,
                maneuver="circulating",
                collision_family="front",
                failure_type="collision",
                context="front_only",
            )
        policy.register(row, latent, None, {"shape": shape(0)})
        earned.append(row["marginal_gain"])
    assert not policy.shared
    assert sum(earned) == pytest.approx(policy.reward.coverage.utility())
    assert any(action != "fresh" for _, action in policy.reward.history)
    assert any(action == "fresh" for _, action in policy.reward.history)


def test_paired_development_gate_and_offline_bound():
    records = []
    for domain, method, run in product(discovery.DOMAINS, discovery.METHODS, range(3)):
        target = method == report.TARGET
        records.append(
            {
                "domain": domain,
                "method": method,
                "run": run,
                "stream": run + 37,
                "failure_distinct": 95 if target else 100,
                "failure_max_share": 0.1 if target else 0.2,
                "qualified_roots": 5 if target else 4,
                "handback_roots": (5 if target else 3)
                if method in discovery.FAST
                else np.nan,
                "Q_hb": (5 if target else 3) if method in discovery.FAST else 0,
                "failure_cover_1m": 15 if target else 14,
                "failure_cover_4m": 10 if target else 9,
                "qualification": method,
            }
        )
    summary = report.paired_summary(pd.DataFrame(records))
    assert summary.loc[summary.method == report.REFERENCE, "Q_hb"].isna().all()
    assert (
        summary.loc[summary.method == report.TARGET, "paired_delta_failure_distinct"]
        .eq(-5)
        .all()
    )
    assert report.gate(summary, [])["passed"]
    summary.loc[
        (summary.method == report.TARGET) & (summary.domain == "rounD"),
        "failure_cover_4m",
    ] = 9
    assert not report.gate(summary, [])["wider_1m_4m_coverage"]
    with pytest.raises(ValueError):
        report.paired_summary(pd.DataFrame(records[:-1]))
    rows = [dict(candidate(1, CELLS[0], x), id=j) for j, x in enumerate((0, 0, 5))]
    preview = report._preview("exiD", 0, rows)
    assert len(preview["ranking"]) == len(rows)
    assert preview["utility"] == pytest.approx(utility(rows))
    assert 0 < preview["full_pool_ratio_lower_bound"] < 1


def test_discovery_checks_identity_fields_and_output_boundaries():
    data = pd.DataFrame(
        [
            {"admitted": True, "root_id": "seed", "exogenous_sha256": "reference"},
            {"admitted": False, "root_id": "excluded", "exogenous_sha256": "other"},
        ]
    )
    audit = discovery.audit(data, {"past": {"reference"}, "held_out": {"excluded"}})
    assert audit.overlap.tolist() == [1, 0]
    with pytest.raises(ValueError):
        discovery.output_root("smoke", discovery.ADS)
    with pytest.raises(ValueError):
        discovery.Campaign("exiD", report.TARGET, stage="development", limit=15000)
    paths = {
        discovery.folder(discovery.ADS, domain, "development", run, method)
        for domain, method, run in product(
            discovery.DOMAINS, discovery.METHODS, range(3)
        )
    }
    assert len(paths) == 42
