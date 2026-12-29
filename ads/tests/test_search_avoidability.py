"""Check same-instance replays and the verification denominator in C5."""

import numpy as np
import pandas as pd
import pytest

from ads.comparison.highD import search_avoidability as study
from ads.comparison.highD import search_efficiency, search_lineage


@pytest.fixture(scope="module")
def pair():
    return study.paired_case()


@pytest.fixture(scope="module")
def rows():
    table = study.outcomes()
    pd.testing.assert_frame_equal(
        table, pd.read_csv(study.CSV, index_col=["group", "method"])
    )
    return table


def test_same_c1_collision_and_common_prefix(pair):
    index, handover, _, dims, (failed, safe) = pair
    assert index == 291 and handover == 91
    assert dims.shape == (4, 2)
    np.testing.assert_array_equal(failed.pose[0], safe.pose[0])
    np.testing.assert_array_equal(failed.speed[0], safe.speed[0])
    np.testing.assert_array_equal(failed.speed[:92, -1], safe.speed[:92, -1])
    assert failed.speed[92, -1] != safe.speed[92, -1]
    # Recover the original float32 values from C1's shortest round-trip decimals.
    dtype = dict.fromkeys(
        ["length_m", "width_m", "x_m", "y_m", "vx_mps", "vy_mps"], np.float32
    )
    case = search_lineage.measure(
        pd.read_csv(search_lineage.TRACKS, dtype=dtype), search_lineage.attempts()
    )[index]
    np.testing.assert_array_equal(failed.gap, case["gap"])
    np.testing.assert_array_equal(failed.pose[:, 0], case["pose"][0])
    np.testing.assert_array_equal(failed.pose[:, -1], case["pose"][5])


def test_contact_and_end_of_safe_run_are_different_times(pair):
    _, _, target, _, (failed, safe) = pair
    assert target == pytest.approx(safe.speed[0, 0] - 6)
    assert (failed.time[-1], safe.time[-1]) == (5.36, 5.96)
    np.testing.assert_array_equal(np.flatnonzero(failed.gap < 1e-5), [134])
    assert failed.pose[134, 0, 1] < -2
    assert np.abs(safe.pose[:, 0, 1]).max() < 2
    assert safe.gap[134] == pytest.approx(4.51625, abs=1e-5)
    assert safe.gap.min() == safe.gap[-1] == pytest.approx(2.695076)


def test_verified_seed_counts_exclude_unresolved_and_censored_cases(rows):
    top = rows[["verified_seed_1", "verified_seed_2", "verified_seed_3"]]
    assert (top.sum(axis=1) + rows.verified_other_seeds).equals(rows.Q)
    assert rows.verified_other_seeds.ge(0).all()
    assert top.loc[("carl", "adaptive_default")].tolist() == [112, 93, 87]
    assert top.loc[("diffusion_planner", "cem")].tolist() == [314, 208, 188]


def test_denominators_include_unresolved_and_budget_stops(rows):
    assert len(rows) == 20
    assert rows[["F", "Q", "no_verified_alternative", "censored"]].sum().tolist() == [
        5022,
        4195,
        820,
        7,
    ]
    assert rows.F.eq(rows.Q + rows.no_verified_alternative + rows.censored).all()
    np.testing.assert_allclose(rows.verified_pct, 100 * rows.Q / rows.F)
    assert rows.groupby(level="group").stream.nunique().to_dict() == {
        "carl": 1,
        "diffusion_planner": 1,
        "exiD": 2,
        "rounD": 2,
        "inD": 1,
    }
    assert rows.loc[("rounD", "adaptive_default"), "verified_pct"] == pytest.approx(
        100 * 298 / 349
    )


def test_highd_counts_match_c3(rows):
    trials = pd.read_csv(search_efficiency.CSV)
    for key, part in trials.groupby(["planner", "method"]):
        counts = part.outcome.value_counts().reindex(
            ["verified", "unverified", "censored"], fill_value=0
        )
        assert (
            counts.tolist()
            == rows.loc[key, ["Q", "no_verified_alternative", "censored"]].to_list()
        )


def test_support_partitions_match_all_first_discoveries_and_c4(rows):
    regions = ("observed", "extrapolated", "beyond_fit")
    for outcome in ("F", "Q"):
        totals = rows[[f"{outcome}_{name}" for name in regions]].sum(axis=1)
        pd.testing.assert_series_equal(totals, rows[outcome], check_names=False)
    for name in regions:
        assert rows[f"Q_{name}"].le(rows[f"F_{name}"]).all()
    cells = pd.read_csv(study.search_diversity.CSV).groupby(["group", "method"])
    for column, field in (
        ("extrapolated", "F_extrapolated"),
        ("beyond_support", "F_beyond_fit"),
    ):
        pd.testing.assert_series_equal(
            cells[column].sum(), rows[field].sort_index(), check_names=False
        )
    assert rows.loc[
        ("carl", "adaptive_default"), ["F_observed", "Q_observed"]
    ].tolist() == [242, 242]
    assert rows.loc[("carl", "cem"), ["F_observed", "Q_observed"]].tolist() == [
        222,
        221,
    ]


def test_observed_max_included_and_fit_endpoint_excluded():
    cases = pd.DataFrame(
        {
            "risk": [0.2, 1.3, 1.4, 1.5],
            "risk_band_raw": ["below_B1", "B3", "extrapolation", "OOS"],
            "Q": [True, False, True, False],
        }
    )
    limits = [0.8, 1.1, 1.3, 1.5]
    counts = study.support_counts(cases, limits)
    assert counts == {
        "F_observed": 2,
        "Q_observed": 1,
        "F_extrapolated": 1,
        "Q_extrapolated": 1,
        "F_beyond_fit": 1,
        "Q_beyond_fit": 0,
    }
    cases.loc[3, "risk_band_raw"] = "extrapolation"
    with pytest.raises(ValueError, match="risk tags"):
        study.support_counts(cases, limits)
