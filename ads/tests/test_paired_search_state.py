"""Failure qualification, repeated supervision and resource boundary regressions."""

import itertools
import math
from dataclasses import replace

import pytest

from ads.search.paired_state import (
    AttemptScheduler,
    BudgetExceeded,
    GainConfig,
    PairedFrontier,
    PairedSeed,
    Qualification,
    QualifiedArchive,
    ResourceCaps,
    ResourceLedger,
)


def seed(identity="a", *, failed=True, labels=True, safe=True, root="root-a", **kw):
    return PairedSeed(
        identity,
        root,
        "physical-" + identity,
        "cut-in/front",
        True,
        1.0,
        (0.0, 0.0),
        Qualification(True, failed, safe, labels),
        "same-supervision",
        "same-exact",
        frozenset({"front/brake"}),
        **kw,
    )


def test_qualification_truth_table_has_no_unverified_parent_or_output():
    for v, f, s, l in itertools.product(
        (False, True), (False, True), (False, True), (None, False, True)
    ):
        q = Qualification(v, f, s, l)
        assert q.frontier == (v and s and (not f or l is True))
        assert q.output == (v and f and s and l is True)
    assert Qualification(True, True, True, None).status == "tracking_pending"


def test_failure_hash_cannot_transfer_witness_and_pending_cannot_be_parent():
    archive, frontier = QualifiedArchive(), PairedFrontier()
    good = seed()
    assert archive.insert(good) > 0
    for q in (
        Qualification(True, True, False),
        Qualification(True, True, True, None),
        Qualification(True, True, True, False),
    ):
        other_instance = replace(
            good, instance_id="different-exogenous", qualification=q
        )
        assert archive.insert(other_instance) == 0
        assert not frontier.insert(other_instance)
    assert len(archive.outputs) == 1


def test_two_slots_prefer_risk_then_other_root_not_maximum_distance():
    f = PairedFrontier()
    first = seed("a")
    distant_same_root = replace(seed("b"), summary=(100.0, 100.0))
    near_other_root = replace(seed("c", root="root-c"), summary=(0.1, 0.1))
    for s in (first, distant_same_root, near_other_root):
        f.insert(s)
    assert [s.instance_id for s in f.cells[first.cell]] == ["a", "c"]
    # A nonfailed stepping stone may be a parent, but cannot displace a failure
    # in the primary risk slot or obtain failure reward.
    stepping = replace(seed("d", failed=False, labels=None), risk=1e5, root_id="root-d")
    f.insert(stepping)
    assert f.cells[first.cell][0].instance_id == "a"
    assert QualifiedArchive().insert(stepping) == 0


def test_repeated_supervision_stops_quantity_and_q_gain_but_outputs_remain():
    a = QualifiedArchive(GainConfig(saturation=2))
    gains = [a.insert(seed(str(i))) for i in range(5)]
    assert len(a.outputs) == 5
    assert len(a.exact_supervision) == len(a.groups) == len(a.conditions) == 1
    assert gains[0] == pytest.approx(2 + math.log(2))
    assert gains[2] == pytest.approx(math.log(4 / 3))
    assert sum(gains) == pytest.approx(a.objective)
    assert a.insert(seed("0")) == 0


def test_unknown_behavior_has_no_behavior_reward_but_can_add_supervision():
    a = QualifiedArchive()
    assert a.insert(replace(seed(), known_behavior=False, cell="unknown")) == 2
    assert not a.cells


def test_submodularity_for_overlapping_supervision_and_contexts():
    universe = [
        replace(
            seed(str(i)),
            supervision_group=str(i % 2),
            cell=str(i % 3),
            known_behavior=i != 4,
            conditions=frozenset({str(i % 2), str(i % 3)}),
        )
        for i in range(5)
    ]

    def marginal(indices, x):
        a = QualifiedArchive()
        for i in sorted(indices):
            a.insert(universe[i])
        before = a.objective
        gain = a.insert(universe[x])
        assert gain == pytest.approx(a.objective - before)
        return gain

    for x in range(5):
        others = set(range(5)) - {x}
        for states in itertools.product(range(3), repeat=4):
            a = {i for i, s in zip(sorted(others), states) if s == 2}
            b = {i for i, s in zip(sorted(others), states) if s >= 1}
            assert marginal(a, x) >= marginal(b, x) - 1e-12


def test_scheduler_full_failed_attempt_cost_changes_selection_and_keeps_rewards():
    s = AttemptScheduler(window=2, epsilon=0, root_fraction=0.01)
    assert s.choose(["a", "b"]) == "new_root"
    assert s.choose(["a", "b"]) == "a"
    s.record("a", 2, 1)
    assert s.choose(["a", "b"]) == "b"
    s.record("b", 1, 1)
    assert s.choose(["a", "b"]) == "a"
    s.record("a", 0, 100)  # 100 spent on an unsolved witness, not omitted.
    assert s.choose(["a", "b"]) == "b"
    assert s.state()["history"]["a"][0] == (2.0, 1.0)
    s.record("a", 0, 1)
    assert s.index("a") == 0


def test_scheduler_guarantees_new_root_floor_and_determinism():
    a, b = AttemptScheduler(), AttemptScheduler()
    for i in range(100):
        x, y = a.choose(["a", "b"]), b.choose(["b", "a"])
        assert x == y
        a.record(x, i % 3, i + 1)
        b.record(y, i % 3, i + 1)
        assert a.roots >= math.ceil(a.selected * a.root_fraction)


def test_resource_reservation_prevents_physics_overrun_and_interrupted_reexecution():
    ledger = ResourceLedger(ResourceCaps(1, 1, 2, 150))
    t = ledger.reserve("ads", physics_limit=149, instance_id="full-instance")
    with pytest.raises(RuntimeError, match="unresolved"):
        ledger.reserve("witness", physics_limit=1)
    with pytest.raises(ValueError, match="exceeded"):
        ledger.settle(t, physics_steps=150, wall_s=1, cpu_s=1)
    ledger.settle(t, physics_steps=10, wall_s=1, cpu_s=0.1)
    with pytest.raises(BudgetExceeded, match="physics_steps"):
        ledger.reserve("witness", physics_limit=149)
    with pytest.raises(BudgetExceeded, match="ads_executions"):
        ledger.reserve("ads", physics_limit=1)
    t = ledger.reserve("generation")
    ledger.settle(t, physics_steps=0, wall_s=0.1, cpu_s=0.1, status="rejected")
    assert ledger.used["generation_attempts"] == 1
    assert ledger.used["physics_steps"] == 10
    assert ledger.calls[-1]["status"] == "rejected"
