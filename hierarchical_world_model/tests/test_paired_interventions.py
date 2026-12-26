"""Prefix, contact and observation boundaries for paired traffic interventions."""

import numpy as np
import pytest

from hierarchical_world_model.comparison.branches import START, Trace, compare, strata
from hierarchical_world_model.comparison.nominal import assess, cohort


def test_omitted_context_overrides_empty_corridor():
    state = np.zeros((2, 4))
    state[1, 1] = 8.0
    assert list(strata(state, np.array([True, False]), True)) == [
        ("free", "unknown", 0)
    ]


def trace():
    state = np.zeros((150, 2, 4))
    state[:, 1, 0] = 80
    return Trace(
        state,
        np.ones((150, 2), bool),
        np.zeros((149, 1, 2)),
        np.zeros((149, 1), bool),
        np.zeros(149, bool),
        np.zeros((149, 2), bool),
        state,
    )


def test_prefix_boundary_and_far_false_positive():
    a, b = trace(), trace()
    size = np.ones((2, 2))
    b.owned[START:, 0] = True
    (row,) = compare({}, "selective", a, b, size)
    assert (
        row["group"] == "far"
        and row["extra_ownership"] == START
        and row["constraint"] is None
    )
    b.owned[START - 1, 0] = True
    with pytest.raises(ValueError, match="Prefix mismatch"):
        compare({}, "selective", a, b, size)
    b.owned[START - 1, 0] = False
    b.states[START, 0, 0] = 0.001
    with pytest.raises(ValueError, match="Prefix mismatch"):
        compare({}, "selective", a, b, size)


def test_contact_censors_response_but_preserves_exit_flags():
    a, b = trace(), trace()
    b.contact[START + 1] = True
    b.offroad[START, 0] = True
    b.owned[START + 1 :, 0] = True
    b.action[START + 1 :, 0, 0] = 2
    (row,) = compare({}, "selective", a, b, np.ones((2, 2)))
    assert row["exit_by_contact"] and not row["baseline_ego_offroad"]
    assert row["extra_ownership"] is None and row["action"] is None


def test_common_censoring_and_eligibility_do_not_select_on_takeover():
    neutral, scripted = trace(), trace()
    for sample in (neutral, scripted):
        sample.states[:, 1, 0] = -12.0
    scripted.states[START + 1 :, 0, 0] = -2.0
    sizes = np.array([[4.0, 2.0], [4.0, 2.0]])
    labels = cohort(neutral, scripted, sizes)
    assert labels[1]["group"] == "related" and labels[1]["direction"] == -1
    intervention = trace()
    intervention.states[:] = scripted.states
    intervention.action[START + 2, 0, 0] = -2.0
    intervention.states[START + 3 :, 1, 3] = -0.08
    inputs = {
        "key": {"window": "w"},
        "sizes": sizes,
        "cohort": labels,
        "reference": (neutral, scripted),
        "selective": (neutral, intervention),
        "nominal": (neutral, scripted),
    }
    logs = {"w": (neutral.states, neutral.active)}
    actors, _ = assess(inputs, logs)
    assert [r["response"] for r in actors] == ["consistent", "no_action"]
    scripted.contact[START + 2] = True
    actors, _ = assess(inputs, logs)
    assert all(r["response"] == "censored_without_action" for r in actors)
    neutral.active[START, 1] = False
    assert cohort(neutral, scripted, sizes)[1]["group"] == "not_visible"
