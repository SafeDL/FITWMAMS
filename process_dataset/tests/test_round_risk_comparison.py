import numpy as np
import pandas as pd

from process_dataset.rounD.risk_comparison import compare, exact_close_labels, pair_endpoints


def test_ttc_enforces_longitudinal_following_and_independent_oblique_contact():
    size = np.array([4., 2.])
    ego = np.tile([0., 0., 0., 5., 0.], (3, 1))
    other = np.array([[6., 0., 0., 3., 0.], [3., 0., np.pi / 2, 0., 3.],
                      [6., 0., np.pi, -3., 0.]])
    ttc, _, gap, close, sustained, oblique, _ = pair_endpoints(ego, other, size, size)
    assert ttc == 1.
    assert np.isclose(gap, 0.)
    assert close.all()
    assert sustained == 3
    assert oblique == 1


def test_close_exposure_keeps_disconnected_runs_separate():
    size = np.array([4., 2.])
    ego = np.zeros((5, 5))
    other = ego.copy()
    other[:, 0] = [4., 8., 6., 4., 8.]
    ttc, _, _, close, sustained, oblique, _ = pair_endpoints(ego, other, size, size)
    assert np.isinf(ttc)
    assert close.sum() == 3
    assert sustained == 2
    assert oblique == 0


def test_exact_clearance_refines_diagonal_gaps_and_preserves_continuity():
    size = np.array([2., 2.])
    ego = np.zeros((13, 3))
    other = np.tile([3.5, 3.5, np.pi / 2], (13, 1))
    # Both separating axes give 1.5 m, but the polygon distance exceeds 2 m.
    assert not exact_close_labels(ego, other, size, size).any()

    other[:, :2] = [3.2, 3.2]
    np.testing.assert_array_equal(exact_close_labels(ego, other, size, size),
                                  [[False, False], [False, False], [True, True]])
    other[6, 0] = 4.5
    np.testing.assert_array_equal(exact_close_labels(ego, other, size, size),
                                  [[False, False], [False, False], [True, False]])


def test_matched_budget_and_stable_ties_use_identical_candidates_for_each_ranker():
    events = pd.DataFrame({"event_id": ["c", "b", "a", "d"], "recording_id": [2, 1, 1, 2],
                           "split": ["test", "train", "train", "test"], "maneuver": "entry",
                           "minimum_ttc_s": np.inf, "minimum_center_distance_m": 2.,
                           "envelope_peak": .1, "event_risk": .2, "minimum_rotated_gap_m": 1.,
                           "close_exposure_s": .4, "longest_pair_close_s": .3, "oblique_close_frames": 1})
    _, result, _, selected, recordings = compare(events, .5)
    for scope, expected in [("population", {"a", "b"}), ("heldout", {"c"})]:
        rows = result.query("scope == @scope and maneuver == 'all'")
        assert len(rows) == 5
        assert rows.budget.eq(len(expected)).all()
        for method in set(rows.method) - {"random"}:
            assert set(selected.query("scope == @scope and maneuver == 'all' and method == @method").event_id) == expected
    assert recordings.query("scope == 'heldout' and maneuver == 'all'").selected.eq(1).all()
