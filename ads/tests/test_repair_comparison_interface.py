from dataclasses import replace

import numpy as np

from ads.carl.witness import execute_commands, summarize_commands
from ads.common.expert import Candidate
from ads.common.witness import execute_witness, valid_search_execution
from ads.search.paired_runtime import MeteredCalls
from ads.search.paired_state import ResourceCaps, ResourceLedger


def test_verified_carl_action_labels_replay_through_the_same_actuator(instance, world_factory):
    candidate = Candidate(1, 19.)
    result = execute_commands(instance, world_factory, candidate)
    assert result.success
    labels = [row["target"] for row in result.samples]
    replay = execute_commands(instance, world_factory, candidate, replay=labels)
    assert replay.success
    np.testing.assert_array_equal(result.states, replay.states)
    np.testing.assert_array_equal(result.controls, replay.controls)
    assert summarize_commands(result.samples) == summarize_commands(replay.samples)
    assert [row["frame_id"] for row in result.samples] == list(range(0, 149, 5))


def test_full_window_safety_accepts_verified_stop_and_keeps_legacy_default(instance, world_factory):
    valid = instance.event.valid.copy()
    states = instance.event.initial_states.copy()
    valid[1:] = False
    states[1:] = 0
    event = replace(instance.event, valid=valid, initial_states=states,
                    soft_reference=np.zeros_like(instance.event.soft_reference))
    subject = replace(instance, event=event)
    subject = replace(subject, event=replace(subject.event, event_id=subject.instance_hash))
    candidate = Candidate(event.geometry.nearest_lane(states[0, :2]), 0.)
    assert not execute_witness(subject, world_factory, candidate).success
    trace = execute_witness(subject, world_factory, candidate, allow_stop=True)
    assert trace.success and len(trace.controls) == 149
    assert np.linalg.norm(trace.states[-1, 0, 2:4]) < 2


def test_failure_validity_stops_at_ego_contact(instance):
    states = np.repeat(instance.event.initial_states[None], 3, axis=0)
    clean = {"crashed": np.zeros(7, bool), "offroad": np.zeros(7, bool)}
    terminal = {"crashed": np.ones(7, bool)}
    assert valid_search_execution(instance, states, [clean, terminal], True)
    assert not valid_search_execution(instance, states, [terminal, terminal], True)


def test_formal_generation_spends_shared_physics_cap(tmp_path):
    ledger = ResourceLedger(ResourceCaps(4, 1, 2, 149))
    meter = MeteredCalls(ledger, tmp_path)
    counters = {"simulated": 0}

    def rejected():
        counters["simulated"] += 148

    meter.call("generation", rejected, physics_limit=149,
               generation_counter=lambda: counters["simulated"])
    assert ledger.used["generation_internal_physics_steps"] == ledger.used["physics_steps"] == 148
