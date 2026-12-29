import numpy as np
import pandas as pd
import pytest

from ads.comparison import risk_exposure as exposure
from ads.comparison import submission_audit as audit


def test_stack_counts_cooccurring_events_once():
    table = pd.read_csv(audit.QUOTA / "quota_band_decomposition.csv")
    table = table[table.band.isin(["B1", "B3"])]
    counts = table.pivot(index=["domain", "planner", "band"], columns="outcome", values="events")
    rates = table.pivot(index=["domain", "planner", "band"], columns="outcome", values="pooled_pct")
    n = table[table.outcome.eq("composite")].set_index(["domain", "planner", "band"]).n
    only_hit, only_exit, both = exposure.exclusive_rates(
        rates.composite, rates.collision, rates.offroad
    )
    np.testing.assert_allclose(only_hit + both, rates.collision)
    np.testing.assert_allclose(only_exit + both, rates.offroad)
    np.testing.assert_allclose(only_hit + only_exit + both, rates.composite)
    paired = counts.collision + counts.offroad - counts.composite
    assert paired.sum() == 4
    np.testing.assert_allclose(both * n.loc[rates.index] / 100, paired, atol=1e-10)
    with pytest.raises(ValueError, match="互斥"):
        exposure.exclusive_rates([10], [8], [1])


def test_integrated_spectrum_matches_frozen_endpoints():
    data = pd.read_csv(exposure.SPECTRUM)
    assert data.groupby(["group", "prior"]).n.sum().eq(7500).all()
    displayed = data.loc[data.displayed].set_index(["group", "band"], verify_integrity=True)
    assert set(displayed.index) == {
        (group, band) for group in audit.GROUPS for band in exposure.DISPLAY_BANDS
    }
    assert (displayed.violation <= displayed.collision + displayed.offroad).all()
    archive = pd.read_csv(audit.OUTPUT / "risk_enrichment_across_worlds.csv")
    for row in archive.query("world == 'integrated_handover'").itertuples():
        for band, prefix in (("B0_natural", "b0"), ("B3", "b3")):
            cell = displayed.loc[row.group, band]
            assert cell.n == getattr(row, f"{prefix}_n")
            assert cell[row.endpoint] == getattr(row, f"{prefix}_events")
            assert cell[f"{row.endpoint}_std_pct"] == pytest.approx(
                getattr(row, f"{prefix}_std_pct")
            )


def test_fixed_site_mix_and_full_denominators():
    # 两个站点的入档长尾样本数是 6 和 3。自然基座的站点数相同。
    data = pd.DataFrame(
        {
            "topology": [0, 1] + [0, 0, 1] * 3 + [1, 1, 1],
            "risk": [1, 1] + [2] * 3 + [3] * 3 + [4] * 3 + [1, 5, 6],
            "prior": ["natural"] * 2 + ["tail"] * 12,
        }
    )
    data["world_valid_prefix"] = data.index != 1
    data["truncated"] = data.index == 2
    data["collision"] = data.topology.eq(0)
    data["offroad"] = data.index == 0
    data["violation"] = data.collision | data.offroad
    result = pd.DataFrame(exposure.band_summary(data, 1, [2, 3, 4, 6])).set_index("band")
    base = result.loc["B0_natural"]
    assert base.n == 2 and base.invalid == 1 and base.violation == 1
    assert base.violation_std_pct == pytest.approx(200 / 3)
    assert result.at["B1_tail", "truncated"] == 1
    assert set(result.index[~result.displayed]) == {"B0_tail", "extrapolation", "OOS"}
    with pytest.raises(ValueError, match="站点"):
        list(exposure.band_summary(data.iloc[1:], 1, [2, 3, 4, 6]))


def test_quota_rates_use_common_delivery_and_all_violations():
    rates = exposure.quota_rates()
    assert rates.columns.tolist() == ["3:2:1", "2:2:2", "1:2:3"]
    assert rates.index.tolist() == list(audit.GROUPS.values())
    assert exposure.QUOTA_SIZE == 600
    # exiD 高风险配额有 193 次违规，去除背景无效后才是 192 次有效失效。
    expected = [[9, 9, 12], [15, 16, 23], [171, 179, 193], [246, 285, 321], [269, 290, 302]]
    np.testing.assert_allclose(rates * 600 / 100, expected)


@pytest.mark.parametrize("swapped", [False, True])
def test_common_quota_rejects_missing_rows_even_if_larger_delivery_exists(monkeypatch, swapped):
    rates = exposure.quota_rates()
    path = exposure.SWAPPED if swapped else audit.QUOTA / "quota_comparison.csv"
    table = pd.read_csv(path)
    missing = table.query("domain == 'inD' and method == 'evt' and size == 600").index[0]
    monkeypatch.setattr(audit, "_read", lambda path: table.drop(missing))
    with pytest.raises(ValueError, match="缺少 600 例配额记录"):
        if swapped:
            exposure.quota_replacements(rates)
        else:
            exposure.quota_rates()


def test_quota_rates_reject_incomplete_delivery(monkeypatch):
    table = pd.read_csv(audit.QUOTA / "quota_comparison.csv")
    table.loc[table.domain.eq("exiD") & table.method.eq("evt"), "delivered"] -= 1
    monkeypatch.setattr(audit, "_read", lambda path: table)
    with pytest.raises(ValueError, match="交付量"):
        exposure.quota_rates()


def test_replacements_exclude_shared_scenarios_and_preserve_zero_and_negative_changes():
    rates = exposure.quota_rates()
    swaps = exposure.quota_replacements(rates)
    assert swaps.index.equals(rates.index)
    np.testing.assert_allclose(swaps["pp", "collision"], [0, 4, 6, 38, 7.5])
    np.testing.assert_allclose(swaps["pp", "offroad"], [1.5, 0, 5, -0.5, 9])
    ind = swaps.loc["inD", "vector_planner"]
    for band, counts in (("b1_pct", [46, 32]), ("b3_pct", [61, 50])):
        np.testing.assert_allclose(ind[band][["collision", "offroad"]] * 200 / 100, counts)


def test_replacements_reject_full_delivery_denominator(monkeypatch):
    rates = exposure.quota_rates()
    table = pd.read_csv(exposure.SWAPPED)
    table.loc[table.domain.eq("inD"), "swapped_n"] = exposure.QUOTA_SIZE
    monkeypatch.setattr(audit, "_read", lambda path: table)
    with pytest.raises(ValueError, match="三分之一"):
        exposure.quota_replacements(rates)


def test_discovery_precedes_verification_and_charges_earlier_replays():
    trials = pd.DataFrame(
        {
            "steps": [4, 6, 5, 7],
            "witness_steps": [3, 0, 0, 10],
            "collision": [True, True, False, True],
            "offroad": [False, False, True, True],
            "world_valid_prefix": [True, False, True, True],
            "truncated": [False, False, True, False],
            "failure": [True, False, False, True],
            "qualified": [False, False, False, True],
        }
    )
    # 首例未通过复验，其 3 步仍计费。末例恰好在第 125 步发现，双重违规只计一次。
    events = exposure.failure_timeline(trials, 100, 125)
    assert events.total_steps.tolist() == [104, 125]
    assert events.failures.tolist() == [1, 2]
    assert events.verified_at_step.isna().all()
    assert exposure.failure_timeline(trials, 100, 124).total_steps.tolist() == [104]
    assert exposure.failure_timeline(trials, 100, 135).verified_at_step.dropna().tolist() == [135]


def test_budget_arms_and_failure_times_match_frozen_comparison():
    arms = exposure.budget_arms().sort_index()
    expected = {
        "carl": (24, 30),
        "diffusion_planner": (34, 46),
        "exiD": (181, 179),
        "rounD": (448, 555),
        "inD": (545, 565),
    }
    discoveries = pd.read_csv(exposure.DISCOVERIES)
    for group, (domain, planner) in audit.GROUPS.items():
        pair = arms.loc[domain, planner]
        assert tuple(pair.loc[["free", "evt"], "equal_failures"]) == expected[group]
        assert pair.equal_steps.nunique() == 1
        assert pair["size"].eq(600 if domain == "exiD" else 1200).all()
        if domain == "highD":
            for method, arm in pair.iterrows():
                hits = discoveries[(discoveries.group == group) & (discoveries.method == method)]
                assert hits.failures.tolist() == list(range(1, arm.equal_failures + 1))
                assert hits.verified_at_step.count() == arm.equal_qualified
                assert hits.total_steps.between(arm.background_steps + 1, arm.equal_steps).all()
                assert hits.total_steps.diff().dropna().gt(0).all()
