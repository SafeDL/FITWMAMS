import numpy as np
import pandas as pd
import pytest

from ads.comparison.discovery_decision import (
    FORMAL,
    SCREEN,
    compare_counts,
    formal_counts,
    screen,
)
from ads.comparison.discovery_tables import counts
from ads.comparison.highD.discovery import StraightMeter
from ads.comparison.nominal_mechanism import compare
from ads.comparison.physical_budget import Exhausted
from ads.failure_search.trajectory_diversity import representation
from hierarchical_world_model.src.core.dynamics import KinematicTrafficDynamics


def test_step_limit_in_background():
    import torch

    from hierarchical_world_model.src.core.dynamics import DynamicsConfig

    dynamics = KinematicTrafficDynamics(DynamicsConfig())
    args = (
        torch.zeros((1, 1, 4)),
        torch.zeros((1, 1, 2)),
        torch.ones((1, 1), dtype=torch.bool),
        0.04,
    )
    meter = StraightMeter(2)
    with meter.track():
        dynamics.step(*args)
        dynamics.step(*args)
        with pytest.raises(Exhausted):
            dynamics.step(*args)
    assert meter.paid == {"background": 2} and meter.remaining == 0


def test_qualification_does_not_backdate_or_double_count_failures():
    data = pd.DataFrame(
        {
            "attempt": [0, 1, 2],
            "root_id": ["x", "x", "y"],
            "signature": ["a", "a", "b"],
            "instance_id": ["1", "2", "3"],
            "collision": [True, True, False],
            "offroad": [False, False, True],
            "F": [True] * 3,
            "Q": [True, True, False],
            "f_at": [4, 10, 13],
            "q_at": [7, 12, np.nan],
        }
    )
    shape = representation(np.zeros((2, 1, 4)), [True])
    shapes = dict.fromkeys(range(3), shape)
    first = counts(data, "signature", shapes, 4)
    assert first["failure_distinct"] == 1 and first["witnessed_distinct"] == 0
    final = counts(data, "signature", shapes, 13)
    assert final["failure_distinct"] == final["failure_roots"] == 2
    assert final["witnessed_distinct"] == final["failure_cover_1m"] == 1
    assert final["failure_raw"] == 3


def test_paired_screen_requires_both_domains_and_keeps_simpler_ties():
    data = pd.DataFrame(
        [
            {
                "stage": "screen",
                "domain": d,
                "run": r,
                "stream": r,
                "arm": arm,
                "budget": 450000,
                "failure_distinct": v,
                "witnessed_distinct": v,
                "witnessed_cover_1m": v,
                "failure_roots": v,
                "admitted": 50,
                "invalid": 1,
            }
            for d in ("exiD", "rounD")
            for r in range(3)
            for arm, v in zip(SCREEN, (10, 8, 11, 11), strict=True)
        ]
    )
    assert screen(data)[0] == "half"
    data.loc[data.arm.eq("fitted"), "failure_distinct"] = 12
    assert screen(data)[0] == "fitted"
    data.loc[data.domain.eq("rounD") & data.arm.isin(["half", "fitted"]), "invalid"] = 2
    assert screen(data)[0] == "adaptive"
    with pytest.raises(ValueError):
        screen(data.iloc[:-1])


@pytest.mark.parametrize(("rounds", "needed"), [(14, 12), (20, 16)])
def test_joint_comparison_requires_every_opponent_and_includes_ties(rounds, needed):
    data = pd.DataFrame(
        [
            {
                "run": r,
                "arm": a,
                "budget": 450000,
                "stream": r,
                "failure_distinct": int(a == "full" or r >= needed),
            }
            for a in FORMAL
            for r in range(rounds)
        ]
    )
    pairs, results = formal_counts(data, rounds)
    assert results.passes.all() and results.ties.eq(rounds - needed).all()
    assert pairs.relative.isna().sum() == 3 * needed
    data.loc[data.arm.eq("fresh") & data.run.eq(0), "failure_distinct"] = 1
    assert not formal_counts(data, rounds)[1].passes.any()
    assert compare_counts([1, 1, 1], [0, 0, 0])["p_greater"] == 0.125


def test_nominal_split_prefix_uses_only_actions_before_the_switch():
    a = {
        "states": np.zeros((8, 2, 4)),
        "visible": np.ones((8, 2), bool),
        "commands": np.zeros((7, 2, 2)),
        "size": np.ones((2, 2)),
        "handover": np.array([[5, 1]]),
    }
    b = {k: v.copy() for k, v in a.items()}
    b["handover"] = np.empty((0, 2), int)
    b["commands"][5, 1, 0] = 1.0
    result = compare(a, b)
    assert result["prefix_match"] and result["split_at"] == result["action_at"] == 5
    b["states"][4, 0, 1] = 0.1
    assert not compare(a, b)["prefix_match"]


def test_frozen_ranking_does_not_consult_outcome_and_preserves_ties():
    from ads.comparison.prior_controls import select

    group = pd.DataFrame(
        {
            "risk": [2.0, 4.0, 1.0, 4.0],
            "gap": [1.0, 2.0, 0.1, 1.0],
            "admitted": [True, True, False, True],
            "F": [True, False, True, True],
        }
    )
    expected = {"order": [0, 1], "gap": [0, 3], "risk": [1, 3]}
    for table in (group, group.assign(F=~group.F)):
        assert {k: list(v) for k, v in select(table).items()} == expected


def test_two_sided_acceptance_projects_exact_discordance_bounds():
    from scipy.stats import beta

    from ads.comparison.acceptance_power import paired_bounds, size_options

    lo, hi = paired_bounds(2, 25, 400)
    assert lo == pytest.approx(beta.ppf(0.0025, 2, 399) - beta.ppf(0.9975, 26, 375))
    assert hi == pytest.approx(beta.ppf(0.9975, 3, 398) - beta.ppf(0.0025, 25, 376))
    assert paired_bounds(25, 2, 400) == pytest.approx((-hi, -lo))
    with pytest.raises(ValueError):
        paired_bounds(7, 6, 10)
    base = pd.Series([True] * 10 + [False] * 90)
    keep = pd.Series([True] * 9 + [False] * 91)
    repaired = pd.Series([True] * 5 + [False] * 95)
    options = size_options(base, keep, repaired)
    assert [row["planned_per_layer"] for row in options] == [5000, 7500, 10000]
    for x in options:
        assert x["base_discounted_reduction"] == pytest.approx(0.035)
        assert x["joint_lower"] == pytest.approx(
            max(0.0, x["base_power"] + x["keep_power"] - 1)
        )
    with pytest.raises(ValueError):
        size_options(base, keep[::-1], repaired)


def test_sorted_batch_charges_intake_before_policy():
    from ads.comparison.discovery_trial import Trial, ordered
    from ads.comparison.physical_budget import Meter

    rows = [
        {
            "admitted": ok,
            "gap": gap,
            "risk": risk,
            "attempt": n,
            "physical_steps": 0,
            "background_steps": 0,
            "ads_steps": 0,
            "witness_steps": 0,
        }
        for n, (ok, gap, risk) in enumerate(
            [(False, 0, 9), (True, 4, 3), (True, 1, 2), (True, 2, 2)]
        )
    ]
    assert [r["attempt"] for r in ordered(rows, "gap")] == [2, 3]
    assert [r["attempt"] for r in ordered(rows, "risk")] == [1, 2]
    trial = Trial.__new__(Trial)
    trial.used, trial.events, trial.limit = 0, [], 52
    for row, phase, steps in [
        *((r, "background", 5) for r in rows),
        (rows[2], "ads", 12),
        (rows[2], "witness", 20),
    ]:
        meter = Meter(trial.limit - trial.used)
        meter.remaining -= steps
        meter.paid[phase] = steps
        meter.runs.append({"steps": steps, "stage": phase})
        trial.pay(row, meter)
    assert trial.events[-2:] == [(2, "ads", 20, 12, 32), (2, "witness", 32, 20, 52)]
    assert sum(r["physical_steps"] for r in rows) == trial.limit


@pytest.mark.parametrize(
    "domain,planner",
    [
        ("exiD", "carl"),
        ("inD", "vector_planner"),
        ("rounD", "flow_planner"),
        ("highD", "carl"),
        ("highD", "diffusion_planner"),
    ],
)
def test_allocations_pickle_and_initial_quotas(domain, planner):
    import pickle

    from ads.comparison.discovery_allocation import INITIAL, Allocation

    a = Allocation(domain, planner, 20260926, True)
    a = pickle.loads(pickle.dumps(a))
    topologies = {"exiD": 7, "inD": 5}.get(domain, 1)
    while a.shared:
        a.counts[a.topology(topologies)] += 1
    assert a.counts.total() == INITIAL[domain]
    assert max(a.counts.values()) - min(a.counts.values()) <= 1
    with pytest.raises(ValueError):
        a.topology(topologies)


def test_prefix_constraint_keeps_initial_and_interior_knots():
    from types import SimpleNamespace

    from ads.comparison.tangent import constrain

    plan = np.zeros((2, 150, 6))
    plan[:, :, 0] = plan[:, :, 4] = np.arange(150) * 0.4
    plan[:, :, 3] = 10.0
    plan[0, 1:50, 3] = 3.0
    before = plan.copy()
    s = SimpleNamespace(
        activity=np.array([[0, 149]] * 2),
        size=np.ones((2, 2)),
        paths=[SimpleNamespace(s=[100.0], to_frenet=lambda xy: xy)],
        graph=SimpleNamespace(on_road=lambda x, size: np.ones(len(x), bool)),
    )
    candidate, reason = constrain(
        s, plan, SimpleNamespace(accel_limit=4, brake_limit=7)
    )
    assert reason == "changed"
    np.testing.assert_array_equal(plan, before)
    np.testing.assert_allclose(candidate[0, :, 3], 10.0)
    plan[0, 50, 0] = 80
    same, reason = constrain(s, plan, SimpleNamespace(accel_limit=4, brake_limit=7))
    assert same is plan and reason == "acceleration"


def test_ranking_when_every_proposal_fails_before_decoding():
    from ads.comparison.discovery_trial import ordered

    assert ordered([{"admitted": False} for _ in range(8)], "gap") == []


def test_event_meter_does_not_double_count_native_totals():
    from ads.comparison.discovery_trial import Trial
    from ads.comparison.physical_budget import Meter

    trial = Trial.__new__(Trial)
    trial.limit, trial.used, trial.events = 40, 15, [(0, "background", 0, 15, 15)]
    row = {
        "attempt": 0,
        "background_steps": 15,
        "ads_steps": 10,
        "witness_steps": 15,
        "physical_steps": 10,
    }
    meter = Meter(25)
    meter.paid.update(ads=10, witness=15)
    meter.runs = [{"stage": "ads", "steps": 10}, {"stage": "witness", "steps": 15}]
    meter.remaining = 0
    trial.pay(row, meter)
    assert trial.used == row["physical_steps"] == 40
    assert trial.events[-1] == (0, "witness", 25, 15, 40)


def test_whole_cell_mixtures_and_shared_quota_contrasts():
    from ads.comparison.mixture_estimates import summarize

    cells = {(0, i): np.arange(i * 3, i * 3 + 3) for i in range(3)}
    y = pd.Series([False] * 6 + [True] * 3)
    inventory, rows = summarize(cells, y, 1, {"dataset": "example", "method": "evt"})
    assert len(inventory) == 3
    for r in rows:
        if r["profile"] == "1:2:3":
            assert r["difference"] == pytest.approx(1 / 3)
            assert r["low99"] == pytest.approx(r["high99"])
    cells[0, 1] = np.array([], dtype=int)
    _, missing = summarize(cells, y, 0, {"dataset": "example", "method": "evt"})
    assert all(x["empty_cells"] == 1 and np.isnan(x["difference"]) for x in missing)
