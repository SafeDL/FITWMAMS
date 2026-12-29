"""Regression checks for highD fixed-start trajectory and coverage evidence."""

import numpy as np
import pandas as pd

from ads.comparison.highD.conditional_futures import TRACKS, median_draws
from ads.comparison.highD.plot_conditional_futures import load_cases
from ads.comparison.quota_figures import _band_coverage
from ads.comparison.quota_knots import read_draws
from ads.comparison.quota_scale import OUTPUT


def test_representatives_are_observed_lower_medians():
    raw = read_draws("highD")
    rows = raw[raw.origin == 23].set_index("draw")
    assert list(median_draws(rows.iloc[::-1])) == [10, 15, 11]
    tracks = pd.read_csv(TRACKS)
    assert tracks.origin.unique().tolist() == [23]
    assert tracks.draw.unique().tolist() == [10, 15, 11]
    assert len(tracks) == 3 * 5 * 150
    assert tracks.knot_dx_m.notna().sum() == tracks.knot_dy_m.notna().sum() == 3 * 4 * 3
    np.testing.assert_allclose(
        tracks.loc[tracks.time_s.eq(5.96) & tracks.slot.eq(0), "running_score"],
        rows.loc[[10, 15, 11], "risk"],
        atol=1e-6,
        rtol=0,
    )


def test_same_probe_and_opposite_gap_changes():
    cases = load_cases()
    for size, states, score in cases:
        np.testing.assert_array_equal(states[0], cases[0][1][0])
        np.testing.assert_array_equal(states[:, 0], cases[0][1][:, 0])
        assert (np.diff(score) >= 0).all() and score[0] == cases[0][2][0]
        assert (abs(states[1:3, :, 1]) < 2).all()
        assert (states[3:, :, 1] < -2).all()
    lengths = cases[0][0][:, 0]
    final = np.stack([x[1:3, -1, 0] for _, x, _ in cases])
    gaps = final * [1, -1] - (lengths[0] + lengths[1:3]) / 2
    np.testing.assert_allclose(gaps, [[10.7, 10.9], [5.5, 17.2], [4.7, 2.3]], rtol=0, atol=0.05)


def test_frozen_coverage_counts_all_starts_and_draws():
    results = pd.read_csv(OUTPUT / "conditional_knots.csv").set_index(["domain", "method"])
    counts = _band_coverage("highD", results)
    assert (np.diff(counts, axis=1) >= 0).all()
    np.testing.assert_array_equal(counts[:, -1], [58, 47, 32])
    np.testing.assert_array_equal(counts[1, [3, 7, 15, 31]], [29, 39, 45, 47])
    np.testing.assert_array_equal(counts[2, [3, 7, 15, 31]], [10, 18, 25, 32])
