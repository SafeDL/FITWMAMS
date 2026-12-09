"""The first trackable safe candidate, not the first safe flag, stops search."""

from types import SimpleNamespace

import pytest

from ads.common import witness
from ads.common.expert import Candidate, TeacherExecution
from ads.search.paired_state import BudgetExceeded


def fake_trace(candidate, safe):
    return SimpleNamespace(
        success=safe,
        execution=TeacherExecution(candidate, safe, 0, 0, [], []),
    )


def test_parent_reexecuted_and_failed_labels_continue_to_next_candidate(instance):
    coarse = witness.coarse_candidates(instance.event)
    calls = []

    def execute(c):
        calls.append(("witness", c))
        return fake_trace(c, True)

    def track(w):
        calls.append(("tracking", w.execution.candidate))
        return fake_trace(w.execution.candidate, len(calls) == 4)

    result = witness.solve(
        instance, failed=True, execute=execute, track=track, parent=coarse[0]
    )
    assert result.qualified
    assert len(calls) == 4
    assert calls[0][0] == "witness" and calls[0][1].speed == 20
    assert result.attempts[0]["origin"] == "nominal"
    assert calls[2] == ("witness", coarse[0])
    assert result.attempts[0]["status"] == "labels_failed"
    assert result.attempts[1]["origin"] == "parent"


@pytest.mark.parametrize("cap,expected", [(1, 1), (2, 2), (3, 3), (4, 4)])
def test_every_failed_tracker_is_charged_to_same_cap(instance, cap, expected):
    calls = []

    def execute(c):
        calls.append("witness")
        return fake_trace(c, True)

    def track(w):
        calls.append("tracking")
        return fake_trace(w.execution.candidate, False)

    result = witness.solve(instance, failed=True, execute=execute, track=track, cap=cap)
    assert len(calls) == expected
    assert not result.qualified
    assert result.witness is None
    assert result.status == "instance_budget_exhausted"


def test_safe_stepping_stone_does_not_run_tracker_or_claim_label_qualification(
    instance,
):
    calls = []

    def execute(c):
        calls.append(c)
        return fake_trace(c, True)

    result = witness.solve(
        instance,
        failed=False,
        execute=execute,
        track=lambda _: pytest.fail("tracker ran"),
    )
    assert result.witness.success
    assert result.tracking is None
    assert not result.qualified
    assert len(calls) == 1


def test_global_resource_failure_does_not_get_counted_as_executed_candidate(instance):
    def execute(c):
        raise BudgetExceeded("physics_steps")

    result = witness.solve(instance, failed=True, execute=execute, track=None)
    assert result.status == "global_budget_exhausted"
    assert not result.attempts


def test_parent_from_another_lane_topology_is_not_executed(instance):
    tried = []

    def execute(c):
        tried.append(c)
        return fake_trace(c, len(tried) > 1)

    result = witness.solve(
        instance, failed=False, execute=execute, track=None, parent=Candidate(999, 20)
    )
    assert tried[0].lane_id != 999
    assert all(c.lane_id != 999 for c in tried)
    assert result.attempts[1]["status"] == "outside_common_family"


def test_ordinary_adaptation_requires_labels_without_requiring_a_failure(instance):
    calls = []

    def execute(candidate):
        calls.append("safe")
        return fake_trace(candidate, True)

    def track(value):
        calls.append("tracker")
        return fake_trace(value.execution.candidate, True)

    result = witness.solve(
        instance, failed=False, require_labels=True, execute=execute, track=track
    )
    assert calls == ["safe", "tracker"]
    assert result.qualified
    assert result.status == "qualified_demonstration"


def test_failure_cannot_opt_out_of_tracking(instance):
    result = witness.solve(
        instance,
        failed=True,
        require_labels=False,
        execute=lambda c: fake_trace(c, True),
        track=lambda w: fake_trace(w.execution.candidate, False),
        cap=2,
    )
    assert not result.qualified
