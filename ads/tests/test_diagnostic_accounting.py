from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from ads.comparison.diagnostic_preflight import branches
from ads.comparison.diagnostic_tables import checkpoints, increment, outcomes, validate
from ads.comparison.reallocation import MAX_VISITS, choose, estimate, observations
from ads.comparison.source_support import context


def test_future_command_cannot_change_state_at_fork():
    original = {
        "commands": np.zeros((4, 1, 2)),
        "states": np.zeros(5),
        "visible": np.ones(5, bool),
        "takeovers": [],
    }

    class World:
        def __init__(self, mode):
            self.frame = 0
            self.trace = original["states"].copy()
            self.present = original["visible"].copy()
            self.takeovers = []
            self.commands = original["commands"].copy()
            self.leak = mode == "leak"

        def step(self, command, external):
            self.commands[self.frame, 0] = command
            self.frame += 1
            self.trace[self.frame - int(self.leak)] = command[0]

    report = list(branches("pilot", "causal", original, World))
    assert [r["delta"] for r in report] == [-2, 2]
    assert all(r["branch"] == 3 and r["steps"] == 4 for r in report)
    with pytest.raises(AssertionError):
        list(branches("pilot", "leak", original, World))
    assert not original["commands"].any()


def attempts():
    rows = []
    for i, (root, found, passed) in enumerate(
        [("A", True, False), ("A", False, False), ("A", True, True), ("B", True, False)]
    ):
        rows.append(
            {
                "root_id": root,
                "attempt": i,
                "parent": None if i in (0, 3) else 0,
                "operator": "fresh" if i in (0, 3) else "knots",
                "eligible": True,
                "world_valid_prefix": True,
                "violation": found,
                "first_failure": i in (0, 3),
                "F": found,
                "Q": passed,
                "D": False,
                "both": False,
                "det_valid": True,
                "reason": "executed",
                "instance_id": str(i),
                "direction_missing": found and not passed,
                "physical_steps": 100,
                "before": i * 100,
                "after": (i + 1) * 100,
                "background_steps": 5,
                "ads_steps": 15,
                "witness_steps": 80,
                "replay_steps": 0,
                "det_steps": 0,
                "joint_steps": 0,
                "f_at": 20 + i * 100 if found else np.nan,
                "q_at": 100 + i * 100 if passed else np.nan,
                "score": 0.6,
                "maneuver": "through",
            }
        )
    return pd.DataFrame(rows)


def test_root_labels_and_lower_evidence_survive_truncation():
    t = attempts().astype({"det_valid": object})
    t.loc[3, ["reason", "first_failure", "det_valid"]] = [
        "budget_censored",
        False,
        None,
    ]
    validate(t, 400)
    increment(t)
    roots = outcomes(t)
    assert roots.Q_status.tolist() == ["qualified", "censored"]
    assert roots.D_status.tolist() == ["emp_only", "truncated"]
    assert checkpoints(t).Q.tolist() == [0, 0, 1, 1]
    assert t.new_F.sum() == 2 and t.repeated.sum() == 1
    assert t.new_Q.sum() == 1


@pytest.mark.parametrize(
    "field,bad",
    [("q_at", 301), ("physical_steps", 99), ("D", True), ("first_failure", True)],
)
def test_bad_stage_cost_or_descendant_credit_fails(field, bad):
    t = attempts()
    t.loc[2, field] = bad
    with pytest.raises(AssertionError):
        validate(t, 400)


def test_no_return_to_diagnosed_root_and_only_observed_support():
    t = attempts().to_dict("records")
    for r in t:
        r["parent"] = None if pd.isna(r["parent"]) else int(r["parent"])
    assert [x["attempt"] for x in observations(t, ring=False)] == [0, 3]
    rates = {("fresh", "unobserved", "new"): 0.1, ("knots", "through", "high"): 0.9}
    rng = np.random.default_rng(20260926)
    assert choose(t, False, rates, rng) is None
    candidate = dict(t[0], F=False, violation=False)
    assert choose([candidate], False, rates, rng) == (0, "knots")
    short = deepcopy(candidate)
    short["score"] = 0.2
    assert choose([short], False, rates, rng) is None
    assert (
        choose(
            [candidate] + [dict(candidate, parent=0)] * MAX_VISITS, False, rates, rng
        )
        is None
    )


def test_shrinkage_and_zero_cost_support():
    examples = [
        {"action": "knots", "maneuver": "turn", "state": "low", "cost": 100, "gain": 1},
        {
            "action": "knots",
            "maneuver": "turn",
            "state": "high",
            "cost": 1500,
            "gain": 0,
        },
        {
            "action": "initial",
            "maneuver": "turn",
            "state": "high",
            "cost": 0,
            "gain": 0,
        },
    ]
    first, second = estimate(examples)
    assert first["state"] == "high" and first["rate"] == pytest.approx(1 / 3200)
    assert second["prior"] == pytest.approx(1 / 1600)


def test_missing_vehicle_is_distinct_from_infinite_ttc():
    x = np.zeros((6, 2, 5))
    x[:, 1, 0] = 10
    valid = np.ones((6, 2), bool)
    dims = np.array([[4.0, 2.0], [4.0, 2.0]])
    obs = context(x, valid, dims)
    assert obs["gap"] == 6 and np.isinf(obs["time_to_contact"])
    valid[0, 1] = False
    missing = context(x, valid, dims)
    assert missing["role"] == "no_visible" and np.isnan(missing["gap"])


def test_opponent_prior_discount_cache_and_fallback():
    from collections import deque

    from ads.comparison.opponent_pilot import select

    candidates = np.zeros((2, 4, 4))
    candidates[:, :, 0] = [[6, 1, 1, 1], [6, 5, 1, 1]]
    sizes = np.full((2, 2), 2.0)
    ego = np.zeros((4, 3))
    buf = deque([ego], maxlen=1)
    idx, zero, score, steps = select(candidates, [0.5, 0.5], buf, sizes, gamma=0.5)
    assert not zero and idx == 0
    np.testing.assert_array_equal(steps, [[1, 2]])
    np.testing.assert_allclose(score, [0.25, 0.125])
    assert select(candidates, [0.1, 0.9], buf, sizes, gamma=0.5)[0] == 1
    changed = ego.copy()
    changed[:, 0] = [12, 6, 9, 9]
    buf.append(changed)
    idx, zero, _, steps = select(candidates, [0.9, 0.1], buf, sizes)
    assert idx == 1 and not zero
    np.testing.assert_array_equal(steps, [[-1, 1]])
    changed[:, 0] = [20, 12, 12, 12]
    buf.append(changed)
    idx, zero, values, _ = select(candidates, [0.9, 0.1], buf, sizes)
    assert idx == 1 and zero and not values.any()


def test_emp_screen_pays_direction_and_repeat_without_det_or_future():
    from ads.comparison.third_response import emp_screen

    trials = []
    for candidate, family in enumerate(("yield", "clear", "yield")):
        for repeat in (1, 2):
            for mode in ("Emp", "Det"):
                trials.append(
                    {
                        "candidate": candidate,
                        "family": family,
                        "mode": mode,
                        "safe": True,
                        "usable": True,
                        "repeat": repeat,
                        "steps": 149,
                        "speed_1s": 8 if family == "clear" else 5,
                    }
                )
    assert emp_screen("rounD", trials, True) == (0, 298)
    assert emp_screen("exiD", trials, True) == (0, 596)
    assert emp_screen("exiD", trials[:6], True) == (-1, 447)


def test_restart_billed_outside_sealed_budget(tmp_path):
    from ads.comparison.diagnostic_tables import extra_cost

    t = attempts()
    path = tmp_path / "restart_cost.csv"
    pd.DataFrame(
        [{"repetitions": 2, "attempt": 2, "extra_steps": 200, "equal": True}]
    ).to_csv(path, index=False)
    assert extra_cost(tmp_path, t, 0)["restart_steps"] == 200
    t.loc[2, "physical_steps"] += 1
    with pytest.raises(AssertionError):
        extra_cost(tmp_path, t, 0)


def test_ring_cem_direction_and_disabled_updates_reproduce_mutations():
    from ads.flow_planner.rounD import elite_search as cem

    result = cem.control()
    assert result["objective_mean"] > 0
    rng = np.random.default_rng(20260926)
    parent = cem.base.draw_latents(rng)
    frozen = cem.Elite()
    for operator in (*cem.base.OPERATORS, "joint"):
        for _ in range(2 * cem.BATCH):
            sample = cem.base.mutate(parent, operator, rng).to_record()
            original = deepcopy(sample)
            frozen.transform(
                {"operator": operator, "latent": sample}, parent.to_record()
            )
            assert sample == original
