"""Keep the matched development results distinct from the single-run cohorts."""

import pandas as pd
import pytest

from ads.comparison import plot_search_repeats as plot


def test_repeated_search_preserves_losses_and_scale_dependence():
    means = plot.matched_means()
    for domain in plot.DOMAINS:
        ours = means.loc[domain, "adaptive_default"]
        cem = means.loc[domain, "cem"]
        assert ours.failure_max_share < cem.failure_max_share
        assert (ours[plot.COVER] > cem[plot.COVER]).all()
        assert (
            ours.failure_cover_4m
            < means.loc[(domain, "tail_prior"), "failure_cover_4m"]
        )
    assert means.loc[("exiD", "adaptive_default"), "failure_distinct"] == pytest.approx(
        809 / 3
    )
    assert means.loc[("exiD", "cem"), "failure_distinct"] == pytest.approx(835 / 3)
    assert means.loc[
        ("rounD", "adaptive_default"), "failure_cover_1m"
    ] == pytest.approx(578 / 3)


@pytest.mark.parametrize("key", ["stream", "physical_steps", "overlap", "run", "stage"])
def test_mismatched_search_runs_rejected_before_averaging(tmp_path, key):
    name = "discovery_development_totals.csv"
    data = pd.read_csv(plot.DATA_DIR / name)
    data.loc[0, key] = "supply" if key == "stage" else -1
    data.to_csv(tmp_path / name, index=False)
    with pytest.raises(ValueError, match="Unmatched"):
        plot.matched_means(tmp_path)
