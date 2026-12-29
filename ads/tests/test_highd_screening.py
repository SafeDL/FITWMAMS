"""Check the highD screening and quota evidence against the frozen M1 experiment."""

import numpy as np
import pandas as pd

from ads.comparison.highD.plot_screening import SIZE, exceedance
from ads.comparison.highD.screening import PROFILES, deliveries, limits, read_proposals
from ads.comparison.quota_scale import OUTPUT
from process_dataset.shared.risk_bands import BANDS


def test_all_proposals_are_scored_and_rejection_is_separate_from_support():
    data = read_proposals()
    assert len(data) == 9524 and np.isfinite(data.risk).all()
    counts = pd.crosstab(data.evt, data.admitted).loc[list(BANDS)]
    np.testing.assert_array_equal(counts[False], [1043, 541, 387, 40, 13])
    np.testing.assert_array_equal(counts[True], [3389, 2168, 1537, 259, 147])
    assert data.reason.str.contains("reference_offroad").sum() == 1686
    assert (data.admitted & (data.risk <= limits()[2])).sum() == 7094


def test_exceedance_uses_each_stage_denominator_and_strict_cutpoints():
    np.testing.assert_array_equal(exceedance([0, 1, 1, 2], [0, 1, 2]), [75, 25, 0])
    data = read_proposals()
    passed = data.loc[data.admitted, "risk"]
    np.testing.assert_allclose(
        exceedance(data.risk, limits()[:3]), np.array([5092, 2383, 459]) / 9524 * 100
    )
    np.testing.assert_allclose(
        exceedance(passed, limits()[:3]), np.array([4111, 1943, 406]) / 7500 * 100
    )
    np.testing.assert_allclose(
        [data.risk.mean(), passed.mean()], [0.78183949, 0.79398371], atol=1e-8, rtol=0
    )


def test_deliveries_match_archived_means_bounds_and_site_totals():
    rows = deliveries()
    report = pd.read_csv(
        OUTPUT / "quota_comparison.csv",
        usecols=[
            "domain",
            "method",
            "size",
            "profile",
            "mean_risk",
            "increase",
            "lower_bound",
            "shortfall",
        ],
    )
    ref = report[(report.domain == "highD") & (report["size"] == SIZE) & (report.method == "evt")]
    highd = rows[(rows.domain == "highD") & (rows["size"] == SIZE)]
    means = highd.groupby("profile").risk.mean().reindex(PROFILES)
    assert ref.shortfall.eq(0).all()
    np.testing.assert_allclose(ref.mean_risk, ref.profile.map(means), rtol=0, atol=1e-14)
    np.testing.assert_allclose(ref.increase, ref.profile.map(means.diff()), rtol=0, atol=1e-14)
    bound = (limits()[1] - limits()[0]) / 6
    np.testing.assert_allclose(ref.lower_bound.dropna(), bound, rtol=0, atol=1e-14)
    assert (np.diff(means) >= bound).all()
    for domain, n_sites in [("exiD", 7), ("inD", 5)]:
        multi = rows[rows.domain == domain]
        counts = multi.groupby(["size", "site", "profile"]).size().unstack("profile")
        assert multi.site.nunique() == n_sites
        assert counts.notna().all().all() and counts.nunique(axis=1).eq(1).all()
