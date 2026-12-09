"""Behavior categories follow observed events, not contact geometry or intent."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ads.search.paired_behavior import BehaviorRules, describe, precontact_states


def trace(instance, frames=31):
    values = np.tile(instance.event.initial_states, (frames, 1, 1))
    values[:, :, :2] += np.arange(frames)[:, None, None] * 0.04 * values[:, :, 2:4]
    return values


def test_inward_velocity_alone_does_not_count_as_executed_cut_in(instance):
    states = trace(instance)
    states[:, 1, 1] = 4.0
    states[:, 1, 3] = -0.2
    a = describe(states, instance.event)
    assert "npc_cut_in" not in a["families"]
    states[:, 1, 1] = np.linspace(4, 0, len(states))
    states[:, 1, 3] = -4 / 1.2
    b = describe(states, instance.event)
    assert "npc_cut_in" in b["families"]


def test_front_braking_and_rear_approach_are_distinct(instance):
    states = trace(instance)
    states[:, 1, 4] = -2
    front = describe(states, instance.event)
    assert "lead_vehicle_braking" in front["families"]
    states[:, 1, 0] = states[:, 0, 0] - 15
    states[:, 1, 2] = states[:, 0, 2] + 3
    states[:, 0, 4] = -2
    rear = describe(states, instance.event)
    assert "rear_approach_and_ego_deceleration" in rear["families"]
    assert "lead_vehicle_braking" not in rear["families"]
    assert front["cell"] != rear["cell"]


def test_missing_corridor_context_is_never_silently_empty(instance):
    states = trace(instance)
    a = describe(states, instance.event)
    b = describe(states, instance.event, context_complete=True)
    assert a["cell"] != b["cell"]
    assert any(v == "unknown_or_omitted" for _, v in a["canonical"]["occupancy"])
    assert any(v == "empty" for _, v in b["canonical"]["occupancy"])


def test_source_slot_permutation_preserves_cells(instance):
    states = trace(instance)
    states[:, 1, 4] = -2
    permutation = np.array([0, 2, 1, 3, 4, 5, 6])
    event = replace(
        instance.event,
        valid=instance.event.valid[permutation],
        vehicle_dimensions=instance.event.vehicle_dimensions[permutation],
    )
    assert (
        describe(states, instance.event)["cell"]
        == describe(states[:, permutation], event)["cell"]
    )


def test_contact_and_future_cannot_define_precontact_event(instance):
    states = trace(instance)
    states[11:, 1, 4] = -2
    diagnostics = [{"crashed": np.zeros(7, bool)} for _ in range(30)]
    diagnostics[9]["crashed"][0] = True
    result = SimpleNamespace(
        states=states, diagnostics=diagnostics, record={"collision": True}
    )
    observed = precontact_states(result)
    assert len(observed) == 10
    assert "lead_vehicle_braking" not in describe(observed, instance.event)["families"]
    assert "lead_vehicle_braking" in describe(states, instance.event)["families"]


def test_overflow_is_explicit_and_full_event_list_is_auditable(instance):
    states = trace(instance)
    states[:, 1, 4] = -2
    # Two simultaneous observed constraints, with a one-event canonical limit.
    states[:, 2] = states[:, 1]
    states[:, 2, 1] = 4
    states[:, 2, 0] = states[:, 0, 0] + 5
    valid = instance.event.valid.copy()
    valid[2] = True
    event = replace(instance.event, valid=valid)
    result = describe(states, event, rules=BehaviorRules(maximum_events=1))
    assert result["canonical"]["overflow"]
    assert len(result["events"]) > 1
