"""Whole-traffic comparisons preserve events and account for early termination."""

import numpy as np
import pytest

from ads.comparison.highD.whole_traffic_metrics import (
    METRICS,
    compare_timelines,
    incident_timeline,
)


def test_traffic_events_distinguish_ego_contact_from_background_pairs():
    trace = {
        "states": np.zeros((4, 7, 6)),
        "controls": np.zeros((3, 2)),
        "diagnostic_crashed": np.zeros((3, 7), bool),
        "diagnostic_collision_pairs": np.zeros((3, 7, 7), bool),
        "diagnostic_offroad": np.zeros((3, 7), bool),
    }
    trace["diagnostic_crashed"][0, :2] = True
    trace["diagnostic_collision_pairs"][0, 0, 1] = True
    trace["diagnostic_crashed"][1, 1:3] = True
    trace["diagnostic_collision_pairs"][1, 1, 2] = True
    trace["diagnostic_offroad"][2, 2] = True
    np.testing.assert_array_equal(
        incident_timeline(trace),
        [
            [True, False, False, False, True, False, False],
            [False, False, True, False, True, False, True],
            [False, False, False, True, False, True, False],
        ],
    )
    trace["diagnostic_offroad"] = trace["diagnostic_offroad"][:-1]
    with pytest.raises(ValueError, match="every executed step"):
        incident_timeline(trace)


def test_common_window_does_not_impute_background_events_after_earlier_ego_crash():
    before = np.zeros((2, len(METRICS)), bool)
    after = np.zeros((5, len(METRICS)), bool)
    before[1, [0, 4]] = True
    after[3, [2, 4]] = True
    result = compare_timelines([before], [after], dt=0.04)
    assert result["mean_observed_s_before"] == pytest.approx(0.08)
    assert result["mean_observed_s_after"] == pytest.approx(0.20)
    assert result["mean_common_observed_s"] == pytest.approx(0.08)
    full = result["whole_observed_window"]
    common = result["common_observed_window"]
    assert full["ego_collision"]["before_only"] == 1
    assert full["background_pair_contact"]["after_only"] == 1
    assert full["any_traffic_collision"]["difference_after_minus_before"] == 0
    assert common["background_pair_contact"]["after"] == 0
    assert common["any_traffic_collision"]["before_only"] == 1
    # The observed-window result retains the later incident without inventing
    # a corresponding observation beyond the original policy's termination.
    assert after[3, 2]
