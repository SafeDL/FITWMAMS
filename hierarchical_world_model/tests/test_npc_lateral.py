import numpy as np
import torch

from hierarchical_world_model.src.npc_experiments.lateral import (
    distance,
    event_histograms,
    lane_events,
    lateral_protocol,
)
from hierarchical_world_model.src.stochastic_drivers.driver_policy import (
    causal_maneuver_features,
)


def lane_trace():
    t = np.arange(301) * 0.04
    phase = ((t - 1.5) / 7).clip(0, 1)
    y = 4 * (10 * phase**3 - 15 * phase**4 + 6 * phase**5)
    state = np.zeros((len(t), 1, 6), np.float32)
    state[:, 0, 0] = 20 * t
    state[:, 0, 1] = y
    state[:, 0, 2] = 20
    state[:, 0, 3] = np.gradient(y, 0.04)
    state[:, 0, 5] = np.gradient(state[:, 0, 3], 0.04)
    return state


def test_common_event_definition_counts_real_and_simulated_motion_identically():
    import pandas as pd

    states = lane_trace()
    valid = np.ones(states.shape[:2], bool)
    events, completed, curves = lane_events(
        states, valid, [0, 4, 8], np.array([[4.5, 1.8]])
    )
    complete = [row for row in events if row["observed_complete"]]
    assert len(complete) == completed.sum() == 1
    assert complete[0]["direction"] == 1
    assert curves.shape == (1, 2, 101)
    # No-neighbor categories survive; finite gaps supplied only for bin fitting.
    train = pd.DataFrame(complete * 20)
    train["front_gap"] = np.linspace(10, 60, 20)
    train["rear_gap"] = np.linspace(15, 70, 20)
    train["front_relative_speed"] = np.linspace(-3, 3, 20)
    train["rear_relative_speed"] = np.linspace(-2, 2, 20)
    protocol = lateral_protocol(train)
    hist = event_histograms(events, protocol)
    assert hist["start_gap_joint"][-1, -1] == 1
    assert distance(hist["direction"], hist["direction"]) == 0


def test_truncated_observation_is_kept_as_censored_not_a_completed_event():
    states = lane_trace()[:120]
    events, completed, curves = lane_events(
        states, np.ones(states.shape[:2], bool), [0, 4, 8], np.array([[4.5, 1.8]])
    )
    assert any(row["status"] == "end_censored" for row in events)
    assert not completed.any()
    assert not len(curves)


def test_maneuver_anchor_uses_past_motion_and_changes_only_after_settling():
    source = torch.tensor(0.0)
    outputs = []
    for y, vy, centre in [(0, 0, 0), (1, 0.5, 0), (2.5, 0.5, 4), (4, 0, 4)]:
        current = torch.tensor([0.0, float(y), 20.0, float(vy), 0.0, 0.0])
        features, source = causal_maneuver_features(
            current, source, torch.tensor(float(centre)), torch.tensor(4.0)
        )
        outputs.append(features)
    torch.testing.assert_close(outputs[2], torch.tensor([1.0, 0.625, 0.5]))
    torch.testing.assert_close(outputs[3], torch.zeros(3))
    assert source == 4


def test_empty_event_distribution_is_not_silently_a_good_match():
    assert distance([0, 0], [0, 0]) == 0
    assert distance([0, 0], [1, 0]) == 1


def extract(y, valid=None):
    states = np.zeros((len(y), 1, 6))
    states[:, 0, 0] = np.arange(len(y))
    states[:, 0, 1] = y
    valid = np.ones(states.shape[:-1], bool) if valid is None else valid[:, None]
    return lane_events(states, valid, [-3.8, 0.0, 3.8], np.array([[4.8, 1.9]]))[0]


def test_early_motion_uses_lane_before_actual_crossing():
    y = np.r_[np.linspace(-0.45, 3.4, 110), np.full(40, 3.4)]
    events = extract(y)
    assert any(e["completed"] and e["direction"] == 1 for e in events)
    assert not any(e["observed_start"] for e in events)


def test_complete_observation_has_start_and_settling_margin():
    y = np.r_[np.zeros(25), np.linspace(0, 3.8, 90), np.full(35, 3.8)]
    assert any(e["observed_complete"] for e in extract(y))


def test_crossing_without_settling_is_retained_as_censored():
    y = np.linspace(-0.45, 3.4, 150)
    events = extract(y)
    assert any(e["cross_frame"] >= 0 for e in events)
    assert not any(e["completed"] for e in events)
    assert any(e["status"] == "end_censored" for e in events)


def test_multiple_crossings_are_not_completed():
    y = np.r_[np.full(20, -3.8), np.linspace(-3.8, 3.8, 100), np.full(30, 3.8)]
    assert not any(e["completed"] for e in extract(y))


def test_missing_source_tail_is_exit_censored():
    y = np.linspace(0, 3.8, 150)
    valid = np.arange(150) < 90
    events = extract(y, valid)
    assert any(e["status"] == "exit_censored" for e in events)
