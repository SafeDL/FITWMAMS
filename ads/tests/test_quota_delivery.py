import numpy as np
import pandas as pd
import pytest

from ads.failure_search.risk_quota import allocation, completed_by_budget, delivery
from process_dataset.shared.interaction_retention import retention
from process_dataset.shared.risk_bands import classify


def test_observed_support_and_strict_gpd_endpoint():
    cuts = [1, 2, 3, 4]
    values = [0, 1, np.nextafter(1.0, 2.0), 2, 3, np.nextafter(3.0, 4.0), 4, 5]
    assert classify(values, cuts).tolist() == [
        "B1",
        "B1",
        "B2",
        "B2",
        "B3",
        "extrapolation",
        "OOS",
        "OOS",
    ]
    assert classify([5], [1, 2, 3, np.inf]).item() == "extrapolation"
    with pytest.raises(ValueError):
        classify([np.nan], cuts)


def test_common_capacity_and_nested_site_prefixes():
    pool = pd.DataFrame(
        {
            "root_id": range(30),
            "topology": np.repeat([0, 1, 2], [10, 18, 2]),
            "risk": [1] * 3
            + [2] * 2
            + [3] * 3
            + [3.5, 4]
            + [1] * 6
            + [2] * 4
            + [3] * 6
            + [4, 5]
            + [1, 2],
            "sei_retained": False,
        }
    )
    cuts = {"evt": [1, 2, 3, 4], "empirical": [1, 2, 3, 4]}
    cells = list(delivery(pool, cuts, 18, 42))
    assert cells == list(delivery(pool.iloc[::-1], cuts, 18, 42))
    targets = {}
    for cell, ids in cells:
        assert cell["shortfall"] == 0
        assert cell["k_common"] == [1, 2, 0][cell["site"]]
        targets.setdefault((cell["method"], cell["profile"]), []).extend(ids)
    assert len(targets) == 9
    for ids in targets.values():
        assert len(set(ids)) == 18
        assert pool.loc[ids].topology.value_counts().to_dict() == {0: 6, 1: 12}
        assert pool.loc[ids].risk.le(3).all()
    for method in ("empirical", "evt"):
        a, b, c = (set(targets[method, name]) for name in ("3:2:1", "2:2:2", "1:2:3"))
        assert len(a & b) == len(b & c) == 15
        assert pool.loc[list(a - c)].risk.eq(1).all()
        assert pool.loc[list(c - a)].risk.eq(3).all()
    assert allocation({1: 1, 0: 1, 2: 0}, 1) == {0: 1, 1: 0, 2: 0}
    with pytest.raises(ValueError):
        list(delivery(pool, cuts, 24, 42))


def test_one_sided_fisher_and_empty_oos():
    from ads.comparison.quota_report import contrast

    a = pd.DataFrame({"violation": [True] * 4})
    b = pd.DataFrame({"violation": [False] * 4})
    assert contrast(a, b) == {"rr": np.inf, "pp": 100, "p": pytest.approx(1 / 70)}
    assert contrast(b, a, "less")["p"] == pytest.approx(1 / 70)
    assert np.isnan(contrast(a.iloc[:0], b)["p"])


def test_missing_vehicle_and_role_change():
    state = np.zeros((2, 150, 5))
    state[1, :, 0] = 7
    visible = np.ones((2, 150), bool)
    size = np.array([[4.0, 2.0]] * 2)
    result = retention(state, size, visible)
    assert result["target"] == 1 and result["gap_retained"]
    visible[1, 0] = False
    assert not retention(state, size, visible)["sei_retained"]
    visible[1, 0] = True
    state[1, 1:, :2] = [0, 2.1]
    assert not retention(state, size, visible)["gap_retained"]


def test_witness_censor_keeps_failure():
    rows = pd.DataFrame(
        {
            "steps": [10, 20],
            "witness_steps": [30, 0],
            "failure": True,
            "qualified": [True, False],
        }
    )
    r = completed_by_budget(rows, 39)
    assert (
        r["failures"],
        r["qualified"],
        r["verification_censored"],
        r["ads_censored"],
    ) == (1, 0, 1, 1)
    assert completed_by_budget(rows, 40)["qualified"] == 1
