import numpy as np
import pandas as pd
import pytest

from ads.comparison.acceptance_intake import SITES, inventory
from ads.comparison.closed_loop_acceptance_report import paired
from diffusion.comparison.matched_windows import distances


@pytest.mark.parametrize("domain", SITES)
def test_inventory_requires_both_scales_and_every_stratum(domain):
    n = SITES[domain]
    needed = 35 // n
    site = np.repeat(np.arange(n), 8 * needed)
    risk = np.tile(np.repeat([1.0, 2.0, 3.0], np.array([3, 2, 3]) * needed), n)
    data = pd.DataFrame(
        {"topology": site, "risk": risk, "root_id": np.arange(len(site))}
    )
    edges = {name: [0, 1, 2, 3] for name in ("evt", "empirical")}
    counts, lists = inventory(domain, data, edges)
    assert all(x["deliverable"] == 210 and x["shortfall"] == 0 for x in counts)
    x = pd.DataFrame(lists)
    for _, part in x.groupby("method"):
        assert part.groupby("profile").root_id.nunique().eq(210).all()
        assert part.root_id.nunique() == 280
        light, heavy = (
            set(part[part.profile == k].root_id) for k in ("3:2:1", "1:2:3")
        )
        assert len(light - heavy) == len(heavy - light) == 70
    counts, lists = inventory(domain, data.iloc[:-1], edges)
    assert not lists and sum(x["shortfall"] for x in counts) == 2
    counts, lists = inventory(domain, data, {**edges, "empirical": [0, 1, 2, 2.99]})
    assert not lists and sum(x["shortfall"] for x in counts) == 105


def test_incomplete_pairs_use_all_root_bounds():
    base = pd.Series([True, True, True, False, False])
    after = pd.Series([False, False, True, True, False])
    good = pd.Series([True, True, True, True, False])
    row = paired(base, after, good)
    assert row["pairs"] == 4 and row["added"] == 1 and row["eliminated"] == 2
    assert row["difference"] == -0.25 and row["worst"] == 0 and row["best"] == -0.4
    with pytest.raises(ValueError):
        paired(base, after[::-1], good)
    missing = paired(base, after, good & False)
    assert np.isnan(missing["difference"]) and missing["worst"] == 1


def test_visible_endpoint_per_actor_and_best_whole_window():
    mask = np.array([[True, True, False], [False, True, True], [False, False, False]])
    truth = np.zeros((3, 3, 2))
    samples = np.zeros((2, 3, 3, 2))
    samples[0, 0, :, 0] = 4
    samples[1, 1, :, 0] = 6
    samples[:, ~mask] = 100
    ade, fde = distances(samples, truth, mask)
    np.testing.assert_array_equal(ade, [2, 3])
    np.testing.assert_array_equal(fde, [2, 3])
