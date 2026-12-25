"""配对评分区间、冻结统计及只读核验的回归测试。"""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.special import xlogy
from scipy.stats import binomtest, norm

from ads.comparison import submission_audit as audit


@pytest.mark.parametrize("alpha", [0.05, 0.01])
@pytest.mark.parametrize(
    "a,b,c,d",
    [
        (0, 0, 0, 50),
        (50, 0, 0, 0),
        (15, 0, 0, 35),
        (0, 1, 0, 0),
        (0, 7, 13, 0),
        (0, 10, 10, 0),
        (0, 0, 50, 0),
        (0, 50, 0, 0),
        (22, 9, 0, 19),
        (8, 1, 0, 0),
        (20, 2, 12, 16),
        (1, 17, 10, 2),
    ],
)
def test_score_boundaries_and_symmetry(a, b, c, d, alpha):
    n = a + b + c + d
    delta = 100 * (c - b) / n
    for (lo, hi), reverse in (
        (audit.tango_interval(n, c, b, alpha), audit.tango_interval(n, b, c, alpha)),
        (audit.newcombe_interval(a, b, c, d, alpha), audit.newcombe_interval(a, c, b, d, alpha)),
    ):
        assert -100 <= lo <= delta <= hi <= 100
        assert reverse == pytest.approx((-hi, -lo), abs=1e-10)
        if abs(delta) < 100:
            assert lo < delta < hi
        else:
            assert lo < hi
    if b + c == 0:
        z = norm.isf(alpha / 2)
        half = 100 * z**2 / (n + z**2)
        assert audit.tango_interval(n, 0, 0, alpha) == pytest.approx((-half, half))
    if b + c == n:
        # 全分歧时差值为单一二项比例的两倍减一。
        wilson = binomtest(c, n).proportion_ci(1 - alpha, method="wilson")
        assert audit.tango_interval(n, c, b, alpha) == pytest.approx(
            (200 * wilson.low - 100, 200 * wilson.high - 100), abs=1e-10
        )


def test_published_examples():
    # Tango (1998) 第 6.2 节、Newcombe (1998) 表 III，按原文印刷精度。
    assert audit.tango_interval(32, 9, 3) == pytest.approx((-2.7, 39.0), abs=0.05)
    assert audit.newcombe_interval(20, 2, 12, 16) == pytest.approx((5.62, 32.92), abs=0.005)
    assert audit.newcombe_interval(36, 2, 12, 0) == pytest.approx((5.69, 34.04), abs=0.005)


@pytest.mark.parametrize("delta", [-0.72, -0.05, 0, 0.32, 0.93])
def test_fisher_inverse_and_constrained_likelihood(delta):
    n, b, c = 57, 13, 5

    def loss(q):
        return -(xlogy(b, q) + xlogy(c, q + delta) + xlogy(n - b - c, 1 - 2 * q - delta))

    lower, upper = max(0, -delta), (1 - delta) / 2
    optimum = minimize_scalar(
        loss, bounds=(lower, upper), method="bounded", options={"xatol": 1e-14}
    )
    assert optimum.success
    q = optimum.x
    p, r = q + delta, 1 - 2 * q - delta
    # 按三个互斥结局的概率梯度独立构造总 Fisher 信息。
    jacobian = np.array([[0, 1], [1, 1], [-1, -2]])
    info = n * jacobian.T @ np.diag(1 / np.array([q, p, r])) @ jacobian
    variance = audit.tango_variance(n, c, b, delta)
    assert variance == pytest.approx(np.linalg.inv(info)[0, 0], rel=1e-7)
    mle = (n * variance + delta**2 - delta) / 2
    assert lower < mle < upper
    assert b / mle + c / (mle + delta) - 2 * (n - b - c) / (1 - 2 * mle - delta) == pytest.approx(
        0, abs=1e-9
    )


def test_mcnemar_and_paired_wald_limits():
    assert audit.mcnemar_exact(0, 0) == 1
    assert audit.mcnemar_exact(0, 8) == 2 / 2**8
    assert audit.mcnemar_exact(3, 9) == audit.mcnemar_exact(9, 3)
    n, b, c = 1_000_000, 110_000, 80_000
    delta = (c - b) / n
    null = audit.tango_variance(n, c, b, 0)
    assert null == pytest.approx((b + c) / n**2)
    assert delta / np.sqrt(null) == pytest.approx((c - b) / np.sqrt(b + c))
    se = np.sqrt(((b + c) / n - delta**2) / n)
    wald = 100 * (delta + np.array([-1, 1]) * norm.isf(0.005) * se)
    assert audit.tango_interval(n, c, b, 0.01) == pytest.approx(wald, abs=0.0001)
    for x in (-0.66, 0, 0.18):
        assert audit.tango_variance(20, 0, 0, x) == pytest.approx(abs(x) * (1 - abs(x)) / 20)
        assert audit.tango_variance(20, 9, 11, x) == pytest.approx((1 - x**2) / 20)


@pytest.mark.parametrize("counts", [(5, 2, 4, 3, 1), (5, 4, 3, 1, 2), (5, 4, 5, 2, 3)])
def test_inconsistent_counts(counts):
    with pytest.raises(ValueError, match="四格"):
        audit._statistics(*counts)


def test_diagnostics_use_the_same_pairs():
    left = pd.DataFrame(
        {
            "violation": [False, False, True, False],
            "progress_m": [4.0, 12.0, 30.0, 10.0],
            "steps": [10, 20, 25, 50],
            "stall": [True, False, False, False],
            "min_ttc": [1.0, 0.0, np.inf, 5.0],
            "end_risk": [False, False, True, False],
        }
    )
    right = left.assign(
        progress_m=[6.0, 8.0, 15.0, 10.0], steps=[20, 10, 25, 50], min_ttc=[2.0, 3.0, 4.0, 6.0]
    )
    valid = pd.Series([True, True, True, False])
    result = audit._diagnostics(left, right, valid)
    assert result["common_safe_pairs"] == 2
    assert result["safe_speed_before_mps"] == pytest.approx(12.5)
    assert result["safe_speed_after_mps"] == pytest.approx(13.75)
    assert result["min_ttc_finite_pairs"] == 1
    assert result["min_ttc_p10_after_s"] == 2
    assert result["end_risk_mean_before"] == pytest.approx(1 / 3)
    assert result["safe_end_risk_mean_before"] == 0
    result = audit._diagnostics(left, right.assign(min_ttc=-1), valid)
    assert result["min_ttc_finite_pairs"] == 0 and np.isnan(result["min_ttc_median_before_s"])


def test_missing_weights(tmp_path):
    row = audit._parameter_row("M1", "highD", "residual_diffusion", tmp_path / "model.pt", "")
    assert "total_params" not in row and "未找到权重" in row["missing_reason"]


def _disk(name):
    path = audit.OUTPUT / f"{name}.csv"
    if not path.exists():
        pytest.skip(f"尚未生成 {path.name}")
    return pd.read_csv(path, float_precision="round_trip")


@pytest.mark.parametrize("name", list(audit.TABLES))
def test_disk_tables(name):
    frame = _disk(name)
    size, keys = audit.TABLES[name]
    assert len(frame) == size and not frame.duplicated(keys).any()
    assert not np.isinf(frame.select_dtypes("number")).any().any()
    if "journal_core" in frame:
        single = frame[frame.group.isin(audit.GROUPS)]
        assert single.journal_core.eq(single.group.ne("diffusion_planner")).all()
    if name == "efficiency_summary":
        _check_efficiency(frame)
        return
    if name == "risk_enrichment_across_worlds":
        assert frame.paired_across_worlds.eq(15000).all()
        assert (frame.cmh_one_sided_log10_p < 0).all()
        np.testing.assert_allclose(frame.ratio, frame.b3_std_pct / frame.b0_std_pct)
    elif name == "handback_intersection_summary":
        single = frame[frame.scope.eq("single_ads")]
        for row in frame[frame.scope.eq("aggregate_sum")].itertuples():
            subset = single[single.journal_core] if row.journal_core else single
            for k in (
                "occupied_cells",
                "qualified_pool",
                "finite_verified",
                "selected",
                "refine_steps",
            ):
                assert getattr(row, k) == subset[k].sum()
            assert row.finite_pass_rate_pct == pytest.approx(
                100 * row.finite_verified / row.qualified_pool
            )
    else:
        _check_effects(frame)
    if name == "strata_12cell_table":
        assert frame.sparse_n_lt_20.equals(frame.pairs.lt(20))
        assert frame.groupby("group").roots.sum().eq(5000).all()
    if name == "round_b1_social_sensitivity":
        chosen = frame.alt_policy.eq(audit.MAIN) & frame.stratum.eq("Base_social")
        assert frame.bonferroni_120_p.notna().equals(chosen)
        np.testing.assert_allclose(
            frame.bonferroni_120_p[chosen], np.minimum(1, 120 * frame.mcnemar_exact_p[chosen])
        )
        for key in frame.filter(regex="^added_.*median_"):
            assert frame[key].isna().equals(frame.added.eq(0))
            frame.pop(key)
        frame.pop("bonferroni_120_p")
    if name == "paired_score_statistics":
        assert {
            "worst_high99_pp",
            "primary_pass",
            "stall_diff_pp",
            "safe_speed_after_mps",
            "safe_progress_change_m",
            "min_ttc_p10_after_s",
            "safe_end_risk_change",
        } <= set(frame)
        for key in frame.filter(regex="^min_ttc_(median|p10)"):
            assert frame[key].isna().equals(frame.min_ttc_finite_pairs.eq(0))
            frame.pop(key)
        for key in frame.filter(regex="^safe_"):
            assert frame[key].isna().equals(frame.common_safe_pairs.eq(0))
            frame.pop(key)
    assert not frame.isna().any().any()


def _check_effects(frame):
    assert frame.pairs.gt(0).all()
    assert (frame.after - frame.before).equals(frame.net)
    assert (frame.added - frame.eliminated).equals(frame.net)
    assert frame.mcnemar_exact_p.between(0, 1).all()
    assert {"legacy_bonf_cp_low99_pp", "legacy_bonf_cp_high99_pp"} <= set(frame)
    np.testing.assert_allclose(frame.difference_pp, 100 * frame.net / frame.pairs)
    relative = frame.pop("relative_change_pct")
    np.testing.assert_allclose(relative, 100 * frame.net / frame.before.replace(0, np.nan))
    for method in ("tango", "newcombe"):
        for level in (95, 99):
            low = frame[f"{method}_low{level}_pp"]
            high = frame[f"{method}_high{level}_pp"]
            assert low.between(-100, frame.difference_pp).all()
            assert high.between(frame.difference_pp, 100).all()
    if "total" in frame:
        assert frame.total.eq(frame.pairs + frame.excluded).all()
    if "beyond_observed" in frame:
        assert (frame.total + frame.beyond_observed).eq(5000).all()


def _check_efficiency(frame):
    assert frame.source_artifact.notna().all() and frame.runtime_overhead_note.notna().all()
    bench = frame.wallclock_ratio_vs_legacy.notna()
    assert frame.loc[bench, "wallclock_ratio_vs_legacy"].gt(0).all()
    models = frame[~bench]
    missing = models.total_params.isna()
    assert models.loc[missing, "missing_reason"].notna().all()
    assert models.loc[~missing, "total_params"].gt(0).all()
    ads = models[models.stage.eq("M3")]
    assert set(ads.group) == set(audit.GROUPS)
    for key in (
        "train_seconds",
        "train_updates",
        "discovery_physical_steps",
        "refine_physical_steps",
    ):
        assert ads[key].gt(0).all()
    available = ads[ads.total_params.notna()]
    assert available.trainable_params.between(1, available.total_params).all()
    known = available[available.base_total_params.notna()]
    assert known.base_same_architecture.eq(known.extra_tensors_vs_base.eq(0)).all()


def test_verify_is_read_only(monkeypatch):
    paths = [audit.OUTPUT / f"{name}.csv" for name in audit.TABLES]
    if not all(p.exists() for p in paths):
        pytest.skip("尚未生成全部派生表")
    original = [p.stat().st_mtime_ns for p in paths]

    def forbid_write(*args, **kwargs):
        pytest.fail("只读模式调用了写表操作")

    monkeypatch.setattr(pd.DataFrame, "to_csv", forbid_write)
    audit.main(["--verify"])
    assert [p.stat().st_mtime_ns for p in paths] == original


def test_verification_tolerance_and_text(tmp_path):
    path = tmp_path / "comparison.csv"
    expected = pd.DataFrame({"metric": [100.0], "policy": ["Base"]})
    expected.to_csv(path, index=False)
    audit._verify(path, expected.assign(metric=100 + 5e-10))
    for altered in (
        expected.assign(metric=100 + 2e-9),
        expected.assign(policy="other"),
        expected.assign(metric=np.nan),
        expected.rename(columns={"metric": "x"}),
    ):
        with pytest.raises(AssertionError):
            audit._verify(path, altered)
