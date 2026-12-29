"""Check frozen non-straight road scores, fixed starts and quota denominators."""

import numpy as np
import pandas as pd
import pytest

from ads.comparison.curved_futures import validate
from ads.comparison.plot_curved_screening import evidence
from ads.comparison.quota_figures import _band_coverage
from ads.comparison.quota_scale import OUTPUT
from process_dataset.comparison.plot_evt import population


@pytest.mark.parametrize(
    "domain,windows,tail,passed,two,three",
    [
        ("exiD", 157559, 2005, 868, 34, 15),
        ("rounD", 16861, 1663, 464, 35, 12),
        ("inD", 79989, 2734, 521, 22, 11),
    ],
)
def test_curved_denominators_and_roster(domain, windows, tail, passed, two, three):
    data, model, levels = population(domain)
    assert len(data) == windows
    assert data.event_risk.gt(model.u).sum() == tail
    draws, cuts, pool, deliveries = evidence(domain)
    np.testing.assert_array_equal(cuts[:2], levels)
    assert len(draws) == 2048 and draws.admitted.sum() == passed and len(pool) == 7500
    summary = pd.read_csv(OUTPUT / "conditional_knots.csv").set_index(["domain", "method"])
    np.testing.assert_array_equal(_band_coverage(domain, summary)[1:, -1], [two, three])
    for sample, expected in zip(
        deliveries, ([300, 200, 100], [200, 200, 200], [100, 200, 300]), strict=True
    ):
        np.testing.assert_array_equal(np.bincount(np.searchsorted(levels, sample)), expected)
    assert np.all(np.diff([np.mean(group) for group in deliveries]) >= np.diff(levels)[0] / 6)


@pytest.mark.parametrize("domain", ["exiD", "rounD", "inD"])
def test_consistent_start_across_three_recorded_draws(domain):
    data = pd.read_csv(OUTPUT / f"{domain}_conditional_futures.csv")
    validate(domain, data)
    data.loc[0, "x"] += 0.5
    with pytest.raises(AssertionError):
        validate(domain, data)
