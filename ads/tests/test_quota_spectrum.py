from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import fisher_exact

from ads.comparison import quota_cache
from ads.comparison.frozen_tables import report_table
from ads.comparison.quota_spectrum import (
    classify_full_spectrum,
    cmh_one_sided,
    site_standardized_contrast,
)


@pytest.mark.parametrize("suffix", [".csv", ".csv.gz"])
def test_verify_frozen_table_never_rewrites_it(tmp_path, suffix):
    path = tmp_path / f"table{suffix}"
    table = pd.DataFrame({"instance": ["a", "b"], "steps": [4, 8]})
    table.to_csv(path, index=False)
    payload = path.read_bytes()
    report_table(path, table, verify=True)
    with pytest.raises(ValueError, match="冻结表"):
        report_table(path, table.iloc[::-1], verify=True)
    assert path.read_bytes() == payload


@pytest.mark.parametrize("field", ["instance", "weight", "policy_stream"])
def test_quota_batch_rejects_changed_identity(tmp_path, field):
    group = "carl"
    path, *metadata = next(quota_cache.q.batches(group))
    stamp, values = pd.read_pickle(path)
    values[0][field] = "0" * 64
    copy = tmp_path / path.name
    pd.to_pickle((stamp, values), copy)

    def batches(_):
        yield copy, *metadata

    with pytest.raises(ValueError, match="冻结批次|冻结策略"):
        next(quota_cache.base_batches(group, batches=batches))


def simpson_table():
    """Safe site 1 dominates B3, yet B3 is riskier inside both sites."""
    rows = []
    for site, arm, n, events in [
        (0, "B1", 100, 60),
        (0, "B3", 10, 8),
        (1, "B1", 10, 1),
        (1, "B3", 100, 30),
    ]:
        rows += [{"topology": site, "arm": arm, "event": i < events} for i in range(n)]
    return pd.DataFrame(rows)


def test_site_standardization_resolves_simpson_reversal():
    data = simpson_table()
    pooled = data.groupby("arm").event.mean()
    assert pooled.B3 < pooled.B1
    weights = pd.Series({0: 0.5, 1: 0.5})
    result = site_standardized_contrast(data, "arm", "B3", "B1", "event", weights)
    assert result["rr"] > 1.4 and result["pp"] > 0
    assert result["cmh_p"] < 0.05


def test_single_site_cmh_matches_fisher_direction():
    data = simpson_table().query("topology==0")
    cmh = cmh_one_sided(data, "arm", "B3", "B1", "event")
    exact = fisher_exact([[8, 2], [60, 40]], alternative="greater").pvalue
    assert cmh["z"] > 0 and 0 < cmh["p"] < 0.5 and exact < 0.5
    assert np.isnan(cmh_one_sided(data.query("arm=='B1'"), "arm", "B3", "B1", "event")["p"])


def test_full_spectrum_labels_and_finite_endpoint():
    limits = [1, 2, 3, 4]
    risk = [0.5, 1.0, 1.5, 2.5, 3.5, 4.0, 5.0]
    assert classify_full_spectrum(risk, "tail", 0.8, limits).tolist() == [
        "B0_tail",
        "B1_tail",
        "B2",
        "B3",
        "extrapolation",
        "OOS",
        "OOS",
    ]
    assert classify_full_spectrum([0.8, 0.9], "natural", 0.8, limits).tolist() == [
        "B0_natural",
        "natural_above_u",
    ]
    assert classify_full_spectrum([9], "tail", 0.8, [1, 2, 3, np.inf]).item() == (
        "extrapolation"
    )
    with pytest.raises(ValueError):
        classify_full_spectrum([np.nan], "tail", 0.8, limits)


def test_swapped_seeds_share_site_counts():
    path = Path("results/ads/dataset_comparison/risk_quota/quota_roster.csv")
    if not path.exists():
        pytest.skip("sealed quota roster absent")
    roster = pd.read_csv(path)
    for (_, size, _), cells in roster[roster.method != "free"].groupby(
        ["domain", "size", "method"]
    ):
        sets = {p: c.set_index("root_id").site for p, c in cells.groupby("profile")}
        deep = sets["1:2:3"].drop(sets["3:2:1"].index, errors="ignore")
        light = sets["3:2:1"].drop(sets["1:2:3"].index, errors="ignore")
        assert len(deep) == len(light) == size // 3
        assert deep.value_counts().sort_index().equals(light.value_counts().sort_index())
