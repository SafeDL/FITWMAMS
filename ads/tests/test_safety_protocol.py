"""Checks for paired censoring, clustering, eligibility and recorded-risk support."""

import numpy as np
import pandas as pd
import shapely

from ads.comparison.intervals import Clusters, paired
from ads.comparison.mechanism_tables import decompose
from process_dataset.shared.contact_time import distance, ttc
from process_dataset.shared.source_ranking import groups, pet, select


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


def test_pet_support_excludes_simultaneous_and_partial():
    state = np.zeros((2, 150, 5))
    state[:, :, 0] = 50
    state[0, 20:26, 0] = 0
    state[1, 30:35, 0] = 0
    valid = np.ones((2, 150), bool)

    def check():
        return pet(state, valid, np.ones((2, 2)), [shapely.box(-1, -1, 1, 1)])

    assert check()["pet"] == 0.16
    valid[0, 27] = False
    assert check()["pet_missing"] and check()["pet"] is None
    valid[:] = True
    state[1, 25, 0] = 0
    assert check()["simultaneous"] and check()["pet"] is None


def test_source_groups_and_method_overlap():
    df = pd.DataFrame(
        {
            "window": list("abcd"),
            "recording_id": [2, 2, 2, 3],
            "frame": [0, 149, 150, 1],
            "actors": ["3 4 5", "4 5", "3 4", "3 4"],
        }
    )
    df["group"] = groups(df)
    assert df.group.tolist() == [0, 0, 1, 2]
    for k in ("front", "distance", "jiao", "peak", "sei"):
        df[k] = [2, 1, 2, 1]
    roster = pd.concat(select("highD", df))
    assert roster.groupby("method").size().eq(3).all()
    assert not roster.duplicated(["method", "group"]).any()
    assert roster.query("method=='jiao'").window.to_list() == ["b", "d", "c"]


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


