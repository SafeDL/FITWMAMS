"""Check the statistical unit and the event-selection contrasts."""

import numpy as np
import pandas as pd

from process_dataset.src.risk_construction import (
    minimum_following_ttc,
    ranked_representatives,
    recording_bootstrap_values,
)


def test_recording_bootstrap_keeps_whole_recordings_and_multiplicity():
    frame = pd.DataFrame({"recording_id": [1, 1, 2], "event_risk": [0.1, 0.2, 0.9]})
    values = recording_bootstrap_values(frame, [2, 1, 1])
    np.testing.assert_array_equal(values, [0.9, 0.1, 0.2, 0.1, 0.2])


def test_ttc_ignores_adjacent_absent_and_nonclosing_actors():
    states = np.zeros((1, 2, 4, 6))
    states[..., 0, 2] = 20
    states[..., 1:, 0] = [14, 5, 8]
    states[..., 1:, 2] = [15, 0, 0]
    states[..., 2, 1] = 4
    valid = np.ones((1, 2, 4), bool)
    valid[..., 3] = False
    dimensions = np.tile([4.0, 2.0], (1, 4, 1))
    np.testing.assert_allclose(minimum_following_ttc(states, valid, dimensions), [2])
    states[..., 1, 2] = 25
    assert np.isinf(minimum_following_ttc(states, valid, dimensions)).all()


def test_ttc_excludes_times_with_missing_ego():
    states = np.zeros((1, 2, 2, 6))
    states[..., 0, 2] = 20
    states[..., 1, 2] = 10
    states[0, :, 1, 0] = [5, 24]
    valid = np.ones((1, 2, 2), bool)
    valid[0, 0, 0] = False
    dimensions = np.tile([4.0, 2.0], (1, 2, 1))
    np.testing.assert_allclose(minimum_following_ttc(states, valid, dimensions), [2])


def test_ranked_methods_cap_interaction_groups_and_distinguish_peak_exposure():
    frame = pd.DataFrame(
        {
            "event_id": ["a", "b", "c", "d"],
            "interaction_group": ["g", "g", "h", "i"],
            "event_risk": [0.6, 0.9, 0.8, 0.1],
            "peak_instant_risk": [0.55, 0.3, 0.4, 0.05],
            "minimum_ttc_s": [3.0, 4.0, 2.0, np.inf],
        }
    )
    assert ranked_representatives(frame, "peak", u=0.5).event_id.tolist() == [
        "a",
        "c",
        "d",
    ]
    assert ranked_representatives(frame, "envelope_evt", u=0.5).event_id.tolist() == [
        "b",
        "c",
    ]
    assert ranked_representatives(frame, "ttc", u=0.5).event_id.tolist() == [
        "c",
        "a",
        "d",
    ]
    for method in ("random", "ttc", "peak", "envelope_evt"):
        result = ranked_representatives(frame, method, u=0.5)
        assert result.interaction_group.is_unique
    left = ranked_representatives(frame, "random", u=0.5)
    right = ranked_representatives(frame.iloc[::-1], "random", u=0.5)
    assert left.event_id.tolist() == right.event_id.tolist()
