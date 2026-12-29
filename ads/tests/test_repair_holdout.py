"""D3 covers all independent test cohorts and preserves endpoint unions."""

import numpy as np
import pandas as pd
import pytest

from ads.comparison import plot_repair_holdout as plot


def test_two_priors_and_five_matched_planners():
    table = plot.holdout()
    assert table.shape[0] == 30
    total = table.xs("violation", level="endpoint")
    assert total.net.unstack().loc[
        list(plot.GROUPS), list(plot.PRIORS)
    ].values.tolist() == [[-55, -21], [-5, -15], [-85, -57], [-90, -38], [-89, -101]]
    assert total.tango_high99_pp.lt(0).sum() == 7
    assert total[total.primary_pass].index.tolist() == [("carl", "tail")]


def test_increased_and_unchanged_endpoints_are_retained():
    data = plot.holdout()
    assert data.loc[("diffusion_planner", "natural", "offroad"), "net"] == 0
    assert data.loc[("rounD", "tail", "offroad"), "net"] == 42
    assert data.loc[("inD", "tail", "collision"), "net"] == 8
    counts = data.xs(("inD", "tail"), level=("group", "prior")).before
    assert counts.collision + counts.offroad - counts.violation == 3
    assert np.isclose(
        data.loc[("carl", "tail", "violation"), "difference_pp"], -5500 / 4998
    )


def test_reject_wrong_paired_rate(tmp_path):
    df = pd.read_csv(plot.DATA_DIR / "paired_score_statistics.csv")
    df.loc[df.control.eq("Base"), "difference_pp"] *= -1
    path = tmp_path / "inverted.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Inconsistent"):
        plot.holdout(path)


def test_long_tail_breakdown_reconciles_with_all_three_holdout_endpoints():
    from ads.comparison import natural_repair_figures as figures

    sample = figures._effects("acceptance_risk_causal_strata", None)
    changes, net, parts = figures.risk_breakdown(sample)
    target = plot.holdout().xs("tail", level="prior").net.unstack()
    pd.testing.assert_frame_equal(
        net.groupby(level="group").sum().sort_index(axis=1),
        target.sort_index().sort_index(axis=1),
    )
    assert np.allclose(parts.sum(axis=1), changes.violation)
    assert net.loc["rounD", "B1"].tolist() == [0, -35, 35]
    assert net.loc["diffusion_planner", "B3"].tolist() == [0, 2, -2]
    assert changes.loc[("carl", "B1"), "violation"] == pytest.approx(-2000 / 2255)
    assert parts.loc[("rounD", "B1"), "social_game"] == pytest.approx(5900 / 2858)


def test_long_tail_breakdown_checks_joint_collision_counts():
    from ads.comparison import natural_repair_figures as figures

    df = figures._effects("acceptance_risk_causal_strata", None)
    df.loc[df.stratum_type.eq("joint_12") & df.endpoint.eq("collision"), "pairs"] += 1
    with pytest.raises(ValueError, match="配对计数"):
        figures.risk_breakdown(df)
