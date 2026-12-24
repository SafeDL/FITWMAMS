"""Checks for paired censoring, clustering, eligibility and recorded-risk support."""

import numpy as np
import pandas as pd

from ads.comparison.intervals import Clusters, paired
from ads.comparison.mechanism_tables import decompose
from process_dataset.shared.contact_time import distance, ttc


def test_box_time_includes_overlap_and_stationary_contact():
    size = np.array([4.0, 2.0])
    ego = np.array([0.0, 0.0, 0.0, 10.0, 0.0])
    other = np.array(
        [[14, 0, 0, 5, 0], [14, 5, 0, 5, 0], [1, 0, 0, 10, 0], [4, 0, 0, 10, 0]]
    )
    np.testing.assert_allclose(ttc(ego, other, size, size), [2, np.inf, 0, 0])
    np.testing.assert_allclose(
        distance(ego, other, size, size), [10, np.sqrt(109), 0, 0]
    )






def test_same_recording_resampled_jointly():
    f = pd.DataFrame({"r": [1, 1, 2, 3], "effective": [True, False, False, False]})
    c = Clusters(f.r, "test")
    a = c.means(f, "r", ["effective"])
    b = c.means(f.iloc[::-1], "r", ["effective"])
    pd.testing.assert_frame_equal(a, b)
    assert np.isclose(a.effective.max(), 0.5)
    np.testing.assert_array_equal(paired(np.zeros(20), "a"), np.zeros((2, 1)))


def test_common_failure_and_exclusive_flip_can_cancel():
    def arm(f, q):
        return pd.DataFrame(
            {
                "violation": f,
                "eligible": f,
                "verified": q,
                "reproduced": q,
                "reason": ["observed"] * 3,
            }
        ).astype({k: bool for k in ("violation", "eligible", "verified", "reproduced")})

    result = decompose(arm([1, 1, 0], [0, 1, 0]), arm([1, 0, 0], [1, 0, 0]), "a")
    assert (
        result["net"] == 0
        and result["common_net"] == 1
        and result["exclusive_net"] == -1
    )
    assert result["q_gained"] == result["q_lost"] == 1


