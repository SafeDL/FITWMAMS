"""仅从封存结果复算投稿配对统计、风险富集、交还交集与计算开销。"""

import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq
from scipy.stats import binomtest, norm

from process_dataset.shared.recording_split import SEED, sha256
from process_dataset.shared.risk_bands import classify

ADS = Path("results/ads")
OUTPUT = ADS / "dataset_comparison/closed_loop"
QUOTA = OUTPUT.parent / "risk_quota"
WORLD = Path("results/hierarchical_world_model")
BENCH = WORLD / "dataset_comparison/handover_deepening"
GROUPS = {
    "carl": ("highD", "carl"),
    "diffusion_planner": ("highD", "diffusion_planner"),
    "exiD": ("exiD", "carl"),
    "rounD": ("rounD", "flow_planner"),
    "inD": ("inD", "vector_planner"),
}
MAIN = "minimal_k_star_natural"
FIXED = "fixed_k1_natural"
KEEP = "Natural-Keep-Only"
CONTROLS = ("Base", KEEP)
WORLDS = ("integrated_m2_final", "litsim_deterministic", "full_autonomous")
ENDPOINTS = ("violation", "collision", "offroad")
PRIORS = ("tail", "natural")
BANDS = ("B1", "B2", "B3")
COUNTS = ("pairs", "before", "after", "eliminated", "added")
ATOL = 1e-9


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read(path, **kwargs):
    ids = ("instance_id", "root_id", "policy_stream", "weight", "outcome_sha256")
    return pd.read_csv(path, dtype=dict.fromkeys(ids, str), float_precision="round_trip", **kwargs)


def _tag(group):
    if group not in GROUPS:
        raise ValueError(f"未登记的规划器 {group}")
    return {"group": group, "journal_core": group != "diffusion_planner"}


def _check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)


def tango_variance(n, added, eliminated, delta):
    """原假设下估计差值的方差，含约束极大似然落在边界的情形。

    记 q=q21、p=q+Δ、r=1-p-q。按 (Δ,q) 排列，单对 Fisher 信息的
    两个对角元为 1/p+1/r、1/q+1/p+4/r，非对角元为 1/p+2/r。
    行列式为 1/(pqr)，故逆阵首元为 (p+q)r+4pq=p+q-Δ²。
    换向令 Δ 非负，方差不变。对 q 的导数 b/q+c/p-2(n-b-c)/r
    清分母得 2nq²-Lq-C=0，取较大根，L<0 时有理化避免消减。
    """
    b, c = (eliminated, added) if delta >= 0 else (added, eliminated)
    x = abs(delta)
    linear = b + c - (2 * n + b - c) * x
    constant = b * x * (1 - x)
    disc = sqrt(linear**2 + 8 * n * constant)
    q = (linear + disc) / (4 * n) if linear >= 0 else 2 * constant / (disc - linear)
    return (2 * q + x * (1 - x)) / n


def tango_interval(n, added, eliminated, alpha=0.05):
    """反演 Tango 配对评分检验，返回百分点区间。"""
    if min(added, eliminated) < 0 or added + eliminated > n or n <= 0 or not 0 < alpha < 1:
        raise ValueError("配对数、分歧数或显著性水平无效")
    z = norm.isf(alpha / 2)
    estimate = (added - eliminated) / n
    if added + eliminated == 0:
        # 此时约束下总分歧概率等于 |Δ|，消去零点后可精确反演。
        half = 100 * z**2 / (n + z**2)
        return -half, half

    def equation(delta):
        if delta == estimate:
            return -z
        variance = tango_variance(n, added, eliminated, delta)
        return abs(estimate - delta) / sqrt(variance) - z if variance else np.inf

    low = -1 if estimate == -1 else brentq(equation, -1, estimate, xtol=1e-14)
    high = 1 if estimate == 1 else brentq(equation, estimate, 1, xtol=1e-14)
    return 100 * low, 100 * high


def newcombe_interval(a, b, c, d, alpha=0.05):
    """Newcombe 配对方法 10，b 为消除、c 为新增，返回百分点区间。"""
    n = a + b + c + d
    if min(a, b, c, d) < 0 or n <= 0 or not 0 < alpha < 1:
        raise ValueError("四格频数或显著性水平无效")
    z = norm.isf(alpha / 2)
    numerator = a * d - b * c
    if numerator > 0:
        numerator = max(0, numerator - n / 2)
    denom = sqrt((a + b) * (c + d) * (a + c) * (b + d))
    phi = numerator / denom if denom else 0

    def distances(k):
        # Wilson 上下界到样本比例的距离。
        shift = z**2 * (0.5 - k / n)
        radius = z * sqrt(k * (n - k) / n + z**2 / 4)
        return (radius - shift) / (n + z**2), (radius + shift) / (n + z**2)

    def width(x, y):
        return sqrt(x**2 + y**2 - 2 * phi * x * y)

    l1, u1 = distances(a + c)
    l2, u2 = distances(a + b)
    delta = (c - b) / n
    return 100 * max(-1, delta - width(l1, u2)), 100 * min(1, delta + width(u1, l2))


def mcnemar_exact(added, eliminated):
    n = added + eliminated
    return binomtest(added, n).pvalue if n else 1.0


def _legacy(n, added, eliminated):
    plus, minus = [
        binomtest(k, n).proportion_ci(0.995, method="exact") for k in (added, eliminated)
    ]
    return 100 * (plus.low - minus.high), 100 * (plus.high - minus.low)


def _statistics(pairs, before, after, eliminated, added):
    a, b, c = before - eliminated, eliminated, added
    d = pairs - a - b - c
    if min(a, b, c, d) < 0 or a + c != after:
        raise ValueError("配对四格计数不相容")
    values = {
        "pairs": pairs,
        "before": before,
        "after": after,
        "eliminated": b,
        "added": c,
        "net": c - b,
        "difference_pp": 100 * (c - b) / pairs if pairs else np.nan,
        "relative_change_pct": 100 * (c - b) / before if before else np.nan,
    }
    for level, alpha in ((95, 0.05), (99, 0.01)):
        intervals = {
            "tango": tango_interval(pairs, c, b, alpha) if pairs else (np.nan, np.nan),
            "newcombe": newcombe_interval(a, b, c, d, alpha) if pairs else (np.nan, np.nan),
        }
        for name, (lo, hi) in intervals.items():
            values[f"{name}_low{level}_pp"] = lo
            values[f"{name}_high{level}_pp"] = hi
    values["mcnemar_exact_p"] = mcnemar_exact(c, b)
    lo, hi = _legacy(pairs, c, b) if pairs else (np.nan, np.nan)
    return dict(values, legacy_bonf_cp_low99_pp=lo, legacy_bonf_cp_high99_pp=hi)


def _compare(values, ref):
    for key in (*COUNTS, "net"):
        assert values[key] == ref[key], key
    for key, source in (
        ("difference_pp", "difference"),
        ("legacy_bonf_cp_low99_pp", "low99"),
        ("legacy_bonf_cp_high99_pp", "high99"),
    ):
        _check(values[key], 100 * ref[source])


def _from_counts(row):
    values = _statistics(*(row[key] for key in COUNTS))
    _compare(values, row)
    return values


def _source(name):
    table = _read(OUTPUT / f"natural_repair_{name}.csv")
    return table[
        table.policy.eq(MAIN) & table.control.isin(CONTROLS) & table.endpoint.isin(ENDPOINTS)
    ]


def _cross_world():
    data = _source("cross_world_paired_effects")
    fields = ("world", "control", "endpoint", "roots", "invalid", "truncated")
    for row in data[data.world.isin(WORLDS)].to_dict("records"):
        assert row["roots"] == 1024
        yield {**_tag(row["group"]), **{k: row[k] for k in fields}, **_from_counts(row)}


def _strata():
    data = _source("acceptance_risk_causal_strata")
    return data[
        data.control.eq("Base")
        & data.anchor_policy.eq("Base")
        & data.endpoint.eq("violation")
        & data.stratum_type.eq("joint_12")
    ]


def _cells(strata):
    for row in strata[strata.prior.eq("tail")].to_dict("records"):
        yield {
            **_tag(row["group"]),
            "risk_band": row["risk_band"],
            "causal_class": row["causal_class"],
            "roots": row["roots"],
            **_from_counts(row),
            "sparse_n_lt_20": row["pairs"] < 20,
        }


def _registry():
    """直接核对准入清单和批次摘要，不加载仿真环境或建立绘图缓存。"""
    parts = []
    design = _json(QUOTA / "natural_design.json")
    for prefix, prior in (("natural", "natural"), ("quota", "tail")):
        spec = _json(QUOTA / f"{prefix}_design.json")
        assert spec["master"] == SEED and spec["purpose"] == "final_test" and not spec["shield"]
        assert spec["scales"] == design["scales"] and spec["weights"] == design["weights"]
        files = {Path(k).name: v for k, v in spec["files"].items()}
        pool, costs = [QUOTA / f"{prefix}_{name}.csv" for name in ("pool", "admission")]
        for path in (pool, costs):
            assert sha256(path) == files[path.name], path
        keys = ["domain", "layer", "batch"]
        part = _read(pool).merge(
            _read(costs)[[*keys, "admitted", "sha256"]],
            how="left",
            on=keys,
            validate="m:1",
        )
        assert part.groupby(keys).instance_id.transform("size").eq(part.admitted).all()
        assert set(part.layer) == {prior, prior + "_extension"}
        parts.append(part.assign(prior=prior))
    return design, pd.concat(parts, ignore_index=True)


def _limits(design, domain):
    return [np.inf if v is None else v for v in design["scales"][domain]["evt"]]


def _check_bands(data, limits):
    bands = classify(data.risk, limits)
    raw = np.where(data.risk < limits[0], "below_B1", bands)
    assert data.risk_band_raw.eq(raw).all()
    assert data.risk_band.eq(np.where(np.isin(bands, BANDS), bands, "B3")).all()


def _model_files(group):
    domain, planner = GROUPS[group]
    root = ADS / domain / planner
    if domain == "highD":
        base = (
            Path("ads")
            / planner
            / "artifacts"
            / ("official.pth" if group == "carl" else "model.pth")
        )
        keep = ADS / domain / "safety/retention" / planner
        return base, keep / "weights.pth", keep / "training.json"
    if domain == "exiD":
        return (
            root / "base_adaptation/base.pth",
            root / "repair" / KEEP / "weights.pth",
            root / "repair/paired_training.json",
        )
    if domain == "rounD":
        return (
            Path("ads/flow_planner/artifacts/model.pth"),
            root / "weights/natural_keep/model.pth",
            root / "repair/observed_routes/joint_sequence_refit/weights.json",
        )
    release = _json(root / "repair/development/release.json")
    assert release["seed"] == SEED
    folder = root / "repair" / str(SEED)
    return (
        root / "base_adaptation/candidate.pth",
        folder / KEEP / f"weights_{release['selected_update']}.pth",
        folder / "protocol.json",
    )


def _shards(group, roster, policy, weight, limits):
    root = ADS.joinpath(*GROUPS[group], "closed_loop")
    world = "M2-Final"
    if policy not in CONTROLS:
        root /= "natural_repair"
        world = "integrated_conformal_counterfactual"
    rows = []
    for (layer, batch), part in roster.groupby(["layer", "batch"], sort=False):
        path = root / "acceptance" / policy / layer / f"{batch:03d}.pkl.gz"
        header, records = pd.read_pickle(path)
        assert header == {
            "group": group,
            "policy": policy,
            "weight": weight,
            "master": SEED,
            "purpose": "final_test",
            "shield": False,
            "world": world,
            "input_sha256": part.sha256.iloc[0],
            "layer": layer,
            "batch": batch,
        }, path
        assert [r["instance_id"] for r in records] == list(part.instance_id), path
        rows.extend(records)
    data = pd.DataFrame.from_records(rows).set_index("instance_id", verify_integrity=True)
    fields = ["root_id", "risk", "layer", "prior"]
    expected = roster.set_index("instance_id", verify_integrity=True)
    pd.testing.assert_frame_equal(data[fields], expected.loc[data.index, fields], check_exact=True)
    assert data.policy.eq(policy).all() and data.weight.eq(weight).all()
    assert data.violation.equals(data.collision | data.offroad) and data.witness_steps.eq(0).all()
    assert data.steps.between(1, 149).all() and np.isfinite(data.progress_m).all()
    assert data.causal_class.isin(
        ["single_hop_counterfactual", "cascade_two_hop", "social_game", "uninteractive_offroad"]
    ).all()
    assert data.policy_stream.nunique() == len(data) and data.root_id.nunique() == len(data)
    assert data.cf_triggers.between(0, data.handover_count).all()
    _check_bands(data, limits)
    return data


def _policies(group, roster, design):
    domain, planner = GROUPS[group]
    limits = _limits(design, domain)
    core = roster[roster.layer.isin(PRIORS)]
    assert core.groupby("prior").size().to_dict() == dict.fromkeys(PRIORS, 5000)
    assert roster.groupby("prior").size().to_dict() == dict.fromkeys(PRIORS, 7500)
    base = _shards(group, roster, "Base", design["weights"][group], limits)
    policies = {"Base": base.loc[core.instance_id]}
    weights = {KEEP: sha256(_model_files(group)[1])}
    for name in (MAIN, FIXED) if group == "rounD" else (MAIN,):
        path = ADS / domain / planner / "closed_loop/natural_repair/training" / name
        receipt = _json(path / "receipt.json")
        assert receipt["candidate"] == name and receipt["group"] == group
        assert receipt["all_finite"] and not receipt["shield"]
        if (path / "weights.pth").exists():
            assert receipt["weight"] == sha256(path / "weights.pth")
        weights[name] = receipt["weight"]
    for name, digest in weights.items():
        rows = _shards(group, core, name, digest, limits).loc[core.instance_id]
        assert rows.policy_stream.equals(policies["Base"].policy_stream)
        policies[name] = rows
    return base, policies


def _standardized(data, weights, endpoint):
    """按共同站点重新归一化，单侧 CMH 在对数域求右尾概率。"""
    contrast = data[data.band.isin(["B0_natural", "B3"])]
    grouped = contrast.groupby(["topology", "band"])[endpoint]
    sizes = grouped.size().unstack().dropna()
    sites = sizes.index.intersection(weights.index)
    sizes = sizes.loc[sites]
    events = grouped.sum().unstack().loc[sites]
    w = weights.loc[sites]
    rates = (events / sizes).mul(w / w.sum(), axis=0).sum() * 100
    n = sizes.sum(axis=1)
    m = events.sum(axis=1)
    excess = (events.B3 - sizes.B3 * m / n).sum()
    variance = (sizes.B3 * sizes.B0_natural * m * (n - m) / (n**2 * (n - 1))).sum()
    assert variance > 0 and rates.B0_natural > 0
    return {
        "b0_std_pct": rates.B0_natural,
        "b3_std_pct": rates.B3,
        "difference_pp": rates.B3 - rates.B0_natural,
        "ratio": rates.B3 / rates.B0_natural,
        "cmh_one_sided_log10_p": norm.logsf(excess / sqrt(variance)) / np.log(10),
    }


def _enrichment(group, base, design, spectrum):
    domain = GROUPS[group][0]
    fields = ["root_id", "policy_stream", "weight", "risk", "layer"]
    cols = ["instance_id", "topology", *fields, "violation", "collision"]
    prior = pd.concat(
        [_read(QUOTA / f"{group}_{p}_execution.csv.gz", usecols=cols) for p in ("natural", "quota")]
    ).set_index("instance_id", verify_integrity=True)
    prior = prior.sort_index()
    base = base.sort_index()
    pd.testing.assert_frame_equal(prior[fields], base[fields], check_exact=True)
    natural = base.prior.eq("natural")
    above = base.risk > design["threshold"][domain]
    tail_band = classify(base.risk, _limits(design, domain))
    tail_band = np.where(tail_band == "B1", "B1_tail", tail_band)
    band = np.where(
        natural,
        np.where(above, "natural_above_u", "B0_natural"),
        np.where(above, tail_band, "B0_tail"),
    )
    weights = prior.topology[np.isin(band, ("B1_tail", "B2", "B3"))].value_counts(normalize=True)
    for world, outcomes in (
        ("empirical_handover", prior),
        ("integrated_handover", base),
    ):
        data = outcomes[["violation", "collision"]].assign(topology=prior.topology, band=band)
        for endpoint, outcome in (
            ("violation", "composite"),
            ("collision", "collision"),
        ):
            row = dict(
                **_tag(group),
                world=world,
                endpoint=endpoint,
                paired_across_worlds=len(data),
            )
            for prefix, key in (("b0", "B0_natural"), ("b3", "B3")):
                part = data.loc[data.band.eq(key), endpoint]
                row.update({f"{prefix}_n": len(part), f"{prefix}_events": part.sum()})
            row.update(_standardized(data, weights, endpoint))
            if world == "empirical_handover":
                _check(row["ratio"], spectrum.at[(group, outcome, "B3"), "std_vs_B0_rr"])
                for prefix, key in (("b0", "B0_natural"), ("b3", "B3")):
                    ref = spectrum.loc[(group, outcome, key)]
                    assert row[f"{prefix}_n"] == ref.n and row[f"{prefix}_events"] == ref.events
            yield row


def _valid(left, right):
    assert left.index.is_unique and left.index.equals(right.index)
    invalid = ~left.world_valid_prefix | ~right.world_valid_prefix
    truncated = left.truncated | right.truncated
    return ~(invalid | truncated), invalid.sum(), truncated.sum()


def _paired(left, right, endpoint, valid):
    before, after = left.loc[valid, endpoint], right.loc[valid, endpoint]
    stats = _statistics(
        len(before),
        int(before.sum()),
        int(after.sum()),
        int((before & ~after).sum()),
        int((~before & after).sum()),
    )
    return dict(total=len(left), excluded=len(left) - len(before), **stats)


def _diagnostics(left, right, valid):
    safe = valid & ~left.violation & ~right.violation
    finite = valid.copy()
    for rows in (left, right):
        finite &= np.isfinite(rows.min_ttc) & rows.min_ttc.gt(0)
        assert rows.loc[safe, "steps"].gt(0).all()
    result = {"common_safe_pairs": safe.sum(), "min_ttc_finite_pairs": finite.sum()}
    for name, rows in (("before", left), ("after", right)):
        safe_rows = rows[safe]
        ttc = rows.loc[finite, "min_ttc"]
        result[f"safe_progress_{name}_m"] = safe_rows.progress_m.mean()
        result[f"safe_speed_{name}_mps"] = (safe_rows.progress_m / (safe_rows.steps * 0.04)).mean()
        result[f"stall_{name}"] = int(rows.loc[valid, "stall"].sum())
        result[f"stall_{name}_pct"] = 100 * rows.loc[valid, "stall"].mean()
        result[f"min_ttc_median_{name}_s"] = ttc.median()
        result[f"min_ttc_p10_{name}_s"] = ttc.quantile(0.1)
        result[f"end_risk_mean_{name}"] = rows.loc[valid, "end_risk"].mean()
        result[f"safe_end_risk_mean_{name}"] = safe_rows.end_risk.mean()
    for metric, unit in (("progress", "m"), ("speed", "mps")):
        key = f"safe_{metric}_"
        result[key + "change_" + unit] = (
            result[key + "after_" + unit] - result[key + "before_" + unit]
        )
    for key in ("end_risk_", "safe_end_risk_"):
        result[key + "change"] = result[key + "mean_after"] - result[key + "mean_before"]
    result["stall_diff_pp"] = result["stall_after_pct"] - result["stall_before_pct"]
    return result


def _core(group, prior, control, left, right, reference):
    domain, planner = GROUPS[group]
    valid, invalid, truncated = _valid(left, right)
    diagnostics = _diagnostics(left, right, valid)
    for endpoint in ENDPOINTS:
        stats = _paired(left, right, endpoint, valid)
        ref = reference.loc[(group, prior, control, endpoint)]
        _compare(stats, ref)
        assert ref.roots == len(left) and ref.missing_pairs == stats["excluded"]
        assert ref.invalid == invalid and ref.truncated == truncated
        assert ref.pair_safe == diagnostics["common_safe_pairs"]
        _check(diagnostics["safe_progress_change_m"], ref.safe_progress_change_m)
        worst = _legacy(len(left), stats["added"] + stats["excluded"], stats["eliminated"])[1]
        _check(worst, 100 * ref.worst_high99)
        passed = (
            prior == "tail"
            and endpoint == "violation"
            and stats["legacy_bonf_cp_high99_pp"] < 0
            and worst < 0
        )
        assert passed == ref.primary_pass
        yield dict(
            **_tag(group),
            domain=domain,
            planner=planner,
            prior=prior,
            control=control,
            endpoint=endpoint,
            invalid=invalid,
            truncated=truncated,
            **stats,
            worst_high99_pp=worst,
            primary_pass=passed,
            **diagnostics,
        )


def _subset(left, right, mask, **tag):
    left, right = left[mask], right[mask]
    valid, _, _ = _valid(left, right)
    for endpoint in ENDPOINTS:
        yield dict(**tag, endpoint=endpoint, **_paired(left, right, endpoint, valid))


def _social(prior, policy, base, alt, strata):
    b1 = base.risk_band.eq("B1")
    x, y = base.causal_class.eq("social_game"), alt.causal_class.eq("social_game")
    masks = {
        "all_B1": b1,
        "Base_social": x,
        "Alt_social": y,
        "Either_social": x | y,
        "Both_social": x & y,
        "Base_social_only": x & ~y,
        "Alt_social_only": y & ~x,
        "Neither_social": ~(x | y),
    }
    for name, mask in masks.items():
        left, right = base[b1 & mask], alt[b1 & mask]
        valid, _, _ = _valid(left, right)
        stats = _paired(left, right, "violation", valid)
        adjusted = np.nan
        if policy == MAIN and name == "Base_social":
            ref = strata.loc[("rounD", prior, "B1", "social_game")]
            _compare(stats, ref)
            assert len(left) == ref.roots
            adjusted = min(1.0, 120 * stats["mcnemar_exact_p"])
        added = valid & ~left.violation & right.violation
        assert added.sum() == stats["added"]
        changed = right[added]
        row = dict(
            prior=prior,
            alt_policy=policy,
            stratum=name,
            endpoint="violation",
            **stats,
            bonferroni_120_p=adjusted,
            added_collision=changed.collision.sum(),
            added_offroad=changed.offroad.sum(),
            added_without_handover=changed.handover_count.eq(0).sum(),
        )
        for prefix, selected in (("", valid), ("added_", added)):
            for side, data in (("base", left), ("alt", right)):
                for field in ("steps", "progress_m"):
                    row[f"{prefix}{side}_median_{field}"] = data.loc[selected, field].median()
        yield row


def _audit_pairs(tables, group, policies, reference, strata):
    for prior in PRIORS:
        mask = policies["Base"].prior.eq(prior)
        part = {k: v.loc[mask] for k, v in policies.items()}
        base, right = part["Base"], part[MAIN]
        for control in CONTROLS:
            left = part[control]
            tables["paired_score_statistics"].extend(
                _core(group, prior, control, left, right, reference)
            )
            if prior == "tail":
                beyond = base.risk_band_raw.isin(["extrapolation", "OOS"])
                tables["observed_support_sensitivity"].extend(
                    _subset(
                        left,
                        right,
                        ~beyond,
                        **_tag(group),
                        control=control,
                        beyond_observed=beyond.sum(),
                    )
                )
            if group == "rounD":
                for band in (*BANDS, "all"):
                    included = (
                        base.risk_band.eq(band) if band != "all" else base.risk_band.isin(BANDS)
                    )
                    tables["round_b1_risk_decomposition"].extend(
                        _subset(
                            left,
                            right,
                            included,
                            prior=prior,
                            control=control,
                            risk_band=band,
                        )
                    )
        if group == "rounD":
            for policy in (MAIN, FIXED, KEEP):
                tables["round_b1_social_sensitivity"].extend(
                    _social(prior, policy, base, part[policy], strata)
                )


def _handback(group, root, limits):
    supply = root / "supply"
    spec = _json(supply / "protocol.json")
    assert spec["master"] == SEED and spec["group"] == group and not spec["shield"]
    assert spec["rounds"] == len(spec["receipts"]) == 3
    columns = [
        "instance_id",
        "root_id",
        "attempt",
        "outcome_sha256",
        "risk",
        "risk_band_raw",
        "risk_band",
        "causal_class",
        "F",
        "Q",
        "physical_steps",
    ]
    failures = []
    steps = 0
    for run, digest in enumerate(spec["receipts"]):
        folder = supply / "discovery" / str(run)
        receipt = folder / "receipt.json"
        assert sha256(receipt) == digest
        path = folder / "attempts.csv.gz"
        assert sha256(path) == _json(receipt)[path.name]
        data = _read(path, usecols=columns)
        assert data.physical_steps.sum() == spec["limit"]
        steps += data.physical_steps.sum()
        failures.append(data[data.F].assign(run=run))
    data = pd.concat(failures, ignore_index=True)
    assert data.instance_id.is_unique and data.outcome_sha256.notna().all()
    assert data.outcome_sha256.nunique() == spec["F"]
    _check_bands(data, limits)
    pool = data[data.Q].drop_duplicates("outcome_sha256").set_index("instance_id")
    assert len(pool) == spec["Q"] == spec["pool_size"]
    path = supply / "choices.csv.gz"
    assert sha256(path) == spec["choices_sha256"]
    choices = _read(path)
    assert choices.found.equals(choices.outcome.eq("qualified"))
    assert choices.supervision.equals(choices.arm.map(spec["supervision"]))
    flags = choices.pivot(index="instance_id", columns="arm", values="found")
    assert flags.index.sort_values().equals(pool.index.sort_values())
    assert set(flags.columns) == set(spec["supervision"]) and flags.notna().all().all()
    finite = flags.minimal
    beyond = finite & ~flags.single & ~flags.fixed
    selection = root / "natural_repair/selection"
    roster = selection / "roster.csv"
    assert sha256(roster) == _json(selection / "protocol.json")["roster_sha256"]
    selected = _read(roster)
    selected = selected[selected.candidate.eq(MAIN)].set_index("instance_id", verify_integrity=True)
    assert selected.arm.eq("minimal").all() and finite.loc[selected.index].all()
    fields = [
        "run",
        "attempt",
        "root_id",
        "outcome_sha256",
        "risk_band",
        "causal_class",
    ]
    picked = pool.loc[selected.index]
    pd.testing.assert_frame_equal(selected[fields], picked[fields], check_exact=True)
    outside = picked.risk_band_raw.eq("OOS")
    return dict(
        **_tag(group),
        scope="single_ads",
        distinct_failures=spec["F"],
        qualified_pool=len(pool),
        fixed_one=flags.single.sum(),
        fixed_four=flags.fixed.sum(),
        full_teacher=flags.full.sum(),
        finite_verified=finite.sum(),
        beyond_one_and_four=beyond.sum(),
        beyond_all_three=(beyond & ~flags.full).sum(),
        full_only_vs_finite=(flags.full & ~finite).sum(),
        neither_full_nor_finite=(~flags.full & ~finite).sum(),
        selected=len(picked),
        selected_seeds=picked.root_id.nunique(),
        occupied_cells=len(picked[["risk_band", "causal_class"]].drop_duplicates()),
        selected_extrapolated=picked.risk_band_raw.eq("extrapolation").sum(),
        selected_outside_fit=outside.sum(),
        outside_fit_unique_roots=picked.root_id[outside].nunique(),
        refine_steps=choices.loc[choices.arm.eq("minimal"), "cost"].sum(),
        discovery_physical_steps=steps,
    )


def _totals(rows):
    data = pd.DataFrame(rows)
    counts = list(data.select_dtypes(include="number"))
    for name, core in (("journal_4_ads", True), ("all_5_ads", False)):
        subset = data[data.journal_core] if core else data
        rows.append(
            dict(
                group=name,
                journal_core=core,
                scope="aggregate_sum",
                **subset[counts].sum().to_dict(),
            )
        )
    for row in rows:
        row["finite_pass_rate_pct"] = 100 * row["finite_verified"] / row["qualified_pool"]


def _state(path):
    # 部分生成模型把 NumPy 标准化数组与权重一起保存，仅放行数组重建及数值类型。
    arrays = [
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        *(type(np.dtype(t)) for t in ("f4", "f8", "i2", "i4", "i8", "?")),
    ]
    with torch.serialization.safe_globals(arrays):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("ema_state_dict", "state_dict", "state", "weights", "model_state"):
        if key in checkpoint:
            checkpoint = checkpoint[key]
            break
    assert checkpoint and all(torch.is_tensor(t) for t in checkpoint.values()), path
    state = {k.removeprefix("module."): v for k, v in checkpoint.items()}
    assert len(state) == len(checkpoint)
    return state


def _sources(*paths):
    return " | ".join(map(str, paths))


def _parameter_row(stage, domain, component, path, note):
    row = {
        "stage": stage,
        "domain": domain,
        "component": component,
        "source_artifact": str(path),
        "runtime_overhead_note": note,
    }
    if not path.is_file():
        return dict(row, missing_reason=f"未找到权重 {path}")
    state = _state(path)
    # 排除掩码、置换、标准化量及扩散时间表。直道残差网络还含可学习时间和车辆嵌入。
    suffixes = ("weight", "bias", "time_embedding", "agent_embedding")
    params = sum(t.numel() for k, t in state.items() if k.endswith(suffixes))
    assert params > 0
    return dict(row, total_params=params)


def _generators(domain):
    flow = Path("results/normalizing_flow") / domain
    diffusion = Path("results/diffusion") / domain
    for prior in PRIORS:
        if domain == "highD":
            folder = flow / "natural" if prior == "natural" else flow
            path = folder / "checkpoints/scenario_flow.pt"
        else:
            path = flow / f"{prior}_staged_flow.pt"
        row = _parameter_row(
            "M1",
            domain,
            f"staged_flow_{prior}",
            path,
            "三阶段合计，仅计网络参数，排除经验分布与固定缓冲量",
        )
        if domain == "highD" and prior == "tail" and path.exists():
            summary = folder / "reports/training_summary.json"
            assert row["total_params"] == _json(summary)["parameter_count"]
            row["source_artifact"] = _sources(path, summary)
        yield row
    file = (
        "checkpoints/best_background_diffusion.pt"
        if domain == "highD"
        else "reference_diffusion.pt"
    )
    yield _parameter_row(
        "M1",
        domain,
        "residual_diffusion",
        diffusion / file,
        "残差扩散网络，排除扩散时间表",
    )


def _world_models(domain):
    folder = WORLD / domain / "handover_deepening"
    selection = BENCH / "upgrades/seam_lambda_selection.csv"
    chosen = _read(selection)
    style = chosen[chosen.selected].set_index("domain", verify_integrity=True).loc[domain]
    predictor = BENCH / "upgrades/dual_scale_convergence.csv"
    models = (
        (
            "heteroscedastic_predictor",
            "dual_scale/predictor.pt",
            predictor,
            _read(predictor).set_index("domain", verify_integrity=True).loc[domain],
        ),
        (
            "variational_style_encoder",
            f"seam_smooth/style_{style.lambda_seam:.2f}.pt",
            selection,
            style,
        ),
    )
    for name, file, source, record in models:
        path = folder / file
        row = _parameter_row("M2", domain, name, path, "最终入选模型，耗时取对应训练曲线末行")
        curve = path.with_name(path.stem + "_curve.csv")
        history = _read(curve)
        assert (
            history.elapsed_s.is_monotonic_increasing and history.cum_steps.iloc[-1] == record.steps
        )
        if path.exists():
            assert row["total_params"] == record.params
        row.update(
            train_updates=record.steps,
            train_seconds=history.elapsed_s.iloc[-1],
            source_artifact=_sources(path, source, curve),
        )
        yield row
    summary = BENCH / "external_npc/training_summary.csv"
    data = _read(summary)
    for name, file in (("BC-NPC", "bc_npc.pt"), ("Diffusion-NPC", "diffusion_npc.pt")):
        path = folder / "external_npc" / file
        row = _parameter_row("M2", domain, name, path, "外部背景交通模型，训练耗时取封存汇总")
        record = (
            data[data.model.str.startswith(name)]
            .set_index("domain", verify_integrity=True)
            .loc[domain]
        )
        if path.exists():
            assert row["total_params"] == record.params
        row.update(
            train_updates=record.steps,
            train_seconds=record.train_seconds,
            source_artifact=_sources(path, summary),
        )
        yield row


def _benchmarks():
    labels = {
        "阶段 8 单跳主链": "单跳移交",
        "M2-A": "单跳全局校准",
        "M2-Final": "定向共形反事实移交",
        "BC-NPC": "BC-NPC",
        "Diffusion-NPC": "Diffusion-NPC",
    }
    for file, field in (
        ("integrated/benchmark_b.csv", "wallclock_ratio_vs_emp"),
        ("external_npc/benchmark_b_bc.csv", "wallclock_ratio_vs_baseline"),
        ("external_npc/benchmark_b_diffusion_probe.csv", "wallclock_ratio_vs_baseline"),
    ):
        path = BENCH / file
        for record in _read(path).to_dict("records"):
            name = labels[record["method"].split("（")[0]]
            if "probe" in file:
                name += "（探测子集）"
            yield dict(
                stage="M2",
                component=name,
                domain=record["domain"],
                **_tag(record["group"]),
                wallclock_ratio_vs_legacy=record[field],
                scenarios=record["scenarios"],
                runtime_overhead_note="闭环墙钟相对冻结经验误差移交基线",
                source_artifact=str(path),
            )


def _ads_efficiency(group, root, counts, base_digest):
    domain, planner = GROUPS[group]
    path = root / "natural_repair/training" / MAIN
    receipt = _json(path / "receipt.json")
    protocol = path.parent / "protocol.json"
    spec = _json(protocol)
    log = path / "updates.csv"
    updates = _read(log)
    assert receipt["protocol"] == sha256(protocol) and receipt["curve_sha256"] == sha256(log)
    assert spec["master"] == SEED and not spec["shield"] and not receipt["shield"]
    assert spec["supply_protocol_sha256"] == sha256(root / "supply/protocol.json")
    assert spec["roster_sha256"] == sha256(root / "natural_repair/selection/roster.csv")
    assert spec["updates"] == len(updates) == receipt["updates"]
    assert updates["update"].tolist() == list(range(1, len(updates) + 1))
    assert updates.seconds.is_monotonic_increasing
    _check(updates.seconds.iloc[-1], receipt["train_seconds"])
    assert (
        counts["selected"] == receipt["selected"]
        and counts["selected_seeds"] == receipt["unique_roots"]
    )
    base, keep, recipe = _model_files(group)
    weights = path / "weights.pth"
    supply = root / "supply"
    sources = _sources(
        weights,
        base,
        keep,
        recipe,
        path / "receipt.json",
        log,
        protocol,
        supply / "choices.csv.gz",
        supply / "protocol.json",
        *sorted(supply.glob("discovery/*/attempts.csv.gz")),
    )
    row = dict(
        stage="M3",
        component=planner,
        domain=domain,
        **_tag(group),
        discovery_physical_steps=counts["discovery_physical_steps"],
        refine_physical_steps=counts["refine_steps"],
        train_updates=len(updates),
        train_seconds=receipt["train_seconds"],
        source_artifact=sources,
    )
    note = "发现为三轮供材合计，精炼为最短指导总成本。shield=False，无外挂护盾开销。"
    if not weights.exists():
        return dict(row, runtime_overhead_note=note, missing_reason=f"未找到权重 {weights}")
    assert sha256(weights) == receipt["weight_sha256"] == receipt["weight"]
    state = _state(weights)
    config = _json(recipe)
    names = config.get("trainable_parameters", config.get("trainable"))
    assert len(set(names)) == len(names)
    row.update(
        total_params=sum(v.numel() for v in state.values()),
        trainable_params=sum(state[k].numel() for k in names),
    )
    note += "可训练量按冻结训练清单逐张量求和。"
    if not base.exists():
        return dict(
            row,
            runtime_overhead_note=note,
            missing_reason=f"无法核验架构，未找到 {base}",
        )
    assert sha256(base) == base_digest
    assert spec["base_sha256"] == (sha256(keep) if group == "rounD" else base_digest)
    original = _state(base)
    retention = _state(keep)
    assert state.keys() == retention.keys() and all(
        state[k].shape == retention[k].shape for k in state
    )
    # 交叉口策略将冻结骨干放到 base 子模块中。只归一化命名，不丢弃新增层。
    shared = {("base." + k if group == "inD" else k): v for k, v in original.items()}
    assert shared.keys() <= state.keys()
    assert all(state[k].shape == v.shape for k, v in shared.items())
    assert all(k in names or torch.equal(state[k], v) for k, v in shared.items())
    extra = state.keys() - shared.keys()
    assert extra <= set(names)
    row.update(
        base_total_params=sum(v.numel() for v in original.values()),
        base_same_architecture=not extra,
        extra_tensors_vs_base=len(extra),
    )
    note += "与保持对照键名及形状一致。"
    if extra:
        modules = "、".join(sorted({k.split(".")[0] for k in extra}))
        note += f"相对 Base 新增 {modules}，不能推断零延迟增量。"
    else:
        note += "与 Base 去除并行前缀后键名及形状一致，无新增推理层。"
    return dict(
        row,
        runtime_overhead_note=note,
        missing_reason="未封存相对 Base 的独立部署延迟实测",
    )


def _efficiency(rows):
    for domain in dict.fromkeys(d for d, _ in GROUPS.values()):
        for row in _generators(domain):
            row.setdefault("missing_reason", "训练记录未列优化更新总数、总秒数及可训练参数清单")
            yield row
        for row in _world_models(domain):
            row.setdefault("missing_reason", "无独立可训练参数清单，权重不记录梯度开关")
            yield row
    yield from _benchmarks()
    yield from rows


def _efficiency_table(rows):
    fields = [
        "stage",
        "component",
        "domain",
        "group",
        "journal_core",
        "total_params",
        "trainable_params",
        "base_total_params",
        "base_same_architecture",
        "extra_tensors_vs_base",
        "discovery_physical_steps",
        "refine_physical_steps",
        "train_updates",
        "train_seconds",
        "scenarios",
        "wallclock_ratio_vs_legacy",
        "runtime_overhead_note",
        "source_artifact",
        "missing_reason",
    ]
    frame = pd.DataFrame(_efficiency(rows), columns=fields)
    for key in (
        "total_params",
        "trainable_params",
        "base_total_params",
        "extra_tensors_vs_base",
        "discovery_physical_steps",
        "refine_physical_steps",
        "train_updates",
        "scenarios",
    ):
        frame[key] = frame[key].astype("Int64")
    return frame


# 只允许写入这九个独立文件。键的顺序同时固定复核比较的维度。
TABLES = {
    "paired_score_statistics": (60, ["group", "prior", "control", "endpoint"]),
    "cross_world_score_statistics": (90, ["group", "world", "control", "endpoint"]),
    "efficiency_summary": (57, ["stage", "component", "domain", "group"]),
    "risk_enrichment_across_worlds": (20, ["group", "world", "endpoint"]),
    "handback_intersection_summary": (7, ["group"]),
    "observed_support_sensitivity": (30, ["group", "control", "endpoint"]),
    "round_b1_risk_decomposition": (48, ["risk_band", "prior", "control", "endpoint"]),
    "round_b1_social_sensitivity": (48, ["prior", "alt_policy", "stratum"]),
    "strata_12cell_table": (60, ["group", "risk_band", "causal_class"]),
}


def build_tables():
    tables = {name: [] for name in TABLES}
    reference = _source("acceptance_paired_effects").set_index(
        TABLES["paired_score_statistics"][1], verify_integrity=True
    )
    strata = _strata()
    joint = strata.set_index(["group", "prior", "risk_band", "causal_class"], verify_integrity=True)
    tables["strata_12cell_table"].extend(_cells(strata))
    tables["cross_world_score_statistics"].extend(_cross_world())
    design, roster = _registry()
    spectrum = _read(QUOTA / "quota_full_spectrum.csv").set_index(
        ["group", "outcome", "band"], verify_integrity=True
    )
    ads_rows = []
    handback = tables["handback_intersection_summary"]
    for group, (domain, planner) in GROUPS.items():
        root = ADS / domain / planner / "closed_loop"
        base, policies = _policies(group, roster[roster.domain.eq(domain)], design)
        _audit_pairs(tables, group, policies, reference, joint)
        tables["risk_enrichment_across_worlds"].extend(_enrichment(group, base, design, spectrum))
        counts = _handback(group, root, _limits(design, domain))
        handback.append(counts)
        ads_rows.append(_ads_efficiency(group, root, counts, design["weights"][group]))
    _totals(handback)
    tables["efficiency_summary"] = ads_rows
    result = {}
    for name, (size, keys) in TABLES.items():
        frame = (
            _efficiency_table(tables[name])
            if name == "efficiency_summary"
            else pd.DataFrame(tables[name])
        )
        if len(frame) != size or frame.duplicated(keys).any():
            raise ValueError(f"{name} 行数或主键异常")
        if np.isinf(frame.select_dtypes(include="number")).any().any():
            raise ValueError(f"{name} 出现无穷值")
        result[name] = frame
    return result


def _verify(path, expected):
    actual = _read(path, keep_default_na=False, na_values=[""])
    for field in expected.select_dtypes("Int64"):
        if expected[field].dtype == "Int64":
            actual[field] = actual[field].astype("Int64")
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=False,
        rtol=0,
        atol=ATOL,
        obj=path.name,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="只读重算并核对九张派生表")
    args = parser.parse_args(argv)
    tables = build_tables()
    for name in TABLES:
        table = tables[name]
        path = OUTPUT / f"{name}.csv"
        if args.verify:
            _verify(path, table)
        else:
            table.to_csv(path, index=False)
        print(f"{'核对通过' if args.verify else '已生成'} {path.name}，{len(table)} 行")


if __name__ == "__main__":
    main()
