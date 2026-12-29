"""核对分档违规率、风险配额下的综合违规率和等预算失效发现过程。"""

import numpy as np
import pandas as pd

from ads.comparison import submission_audit as audit
from ads.comparison.protocol import seed
from ads.comparison.quota_spectrum import SWAPPED, classify_full_spectrum, standardized_rate
from ads.failure_search.risk_quota import completed_by_budget

SPECTRUM = audit.QUOTA / "integrated_risk_spectrum.csv"
DISCOVERIES = audit.QUOTA / "highD_failure_discoveries.csv"
DISPLAY_BANDS = ("B0_natural", "B1_tail", "B2", "B3")
METHODS = ("free", "evt")
QUOTA_PROFILES = ("3:2:1", "2:2:2", "1:2:3")
QUOTA_SIZE = 600  # 四个数据集共同登记的交付规格。


def exclusive_rates(violation, collision, offroad):
    """在同一分母和站点权重下，按并集反推仅碰撞、仅越界和同时违规的发生率。"""
    total, hit, exit_road = np.asarray([violation, collision, offroad], dtype=float)
    parts = np.asarray([total - exit_road, total - hit, hit + exit_road - total])
    if not np.isfinite(parts).all() or (parts < -1e-10).any() or (total > 100).any():
        raise ValueError("三项违规率无法构成同一总体内的互斥分解")
    parts[np.abs(parts) < 1e-10] = 0
    return parts


def band_summary(data, threshold, limits):
    """按执行前风险分档，保留未入图的样本及各档全分母。"""
    data = data.copy()
    for prior, block in data.groupby("prior"):
        data.loc[block.index, "band"] = classify_full_spectrum(block.risk, prior, threshold, limits)
    tail = data.band.isin(DISPLAY_BANDS[1:])
    weights = data.loc[tail, "topology"].value_counts(normalize=True)
    parts = data.groupby("band")
    if not set(DISPLAY_BANDS).issubset(parts.groups):
        raise ValueError("风险档缺失，不能直接比较四档风险")
    for band in (*DISPLAY_BANDS, *sorted(set(parts.groups) - set(DISPLAY_BANDS))):
        part = parts.get_group(band)
        shown = band in DISPLAY_BANDS
        if shown and set(part.topology) != set(weights.index):
            raise ValueError(f"{band} 未覆盖相同的站点，不能直接比较四档风险")
        row = {
            "prior": part.prior.iat[0],
            "band": band,
            "displayed": shown,
            "n": len(part),
            "invalid": int((~part.world_valid_prefix).sum()),
            "truncated": int(part.truncated.sum()),
        }
        for endpoint in audit.ENDPOINTS:
            row[endpoint] = int(part[endpoint].sum())
            row[f"{endpoint}_std_pct"] = (
                standardized_rate(data, "band", band, endpoint, weights) if shown else None
            )
        yield row


def integrated_spectrum():
    design, roster = audit._registry()
    archive = audit._read(audit.QUOTA / "quota_full_spectrum.csv").set_index(
        ["group", "outcome", "band"]
    )
    rows, contrasts = [], []
    for group, (domain, planner) in audit.GROUPS.items():
        samples = roster.loc[roster.domain.eq(domain)]
        limits = audit._limits(design, domain)
        data = audit._shards(group, samples, "Base", design["weights"][group], limits)
        # 同时核对两个交通世界的实例、权重、随机流和封存的端点统计。
        contrasts.extend(audit._enrichment(group, data, design, archive))
        data["topology"] = samples.set_index("instance_id").topology
        for item in band_summary(data, design["threshold"][domain], limits):
            rows.append(dict(group=group, domain=domain, planner=planner, **item))
    reference = audit._read(audit.OUTPUT / "risk_enrichment_across_worlds.csv")
    pd.testing.assert_frame_equal(pd.DataFrame(contrasts), reference, rtol=1e-12, atol=1e-12)
    return pd.DataFrame(rows)


def _quota_rows(path, dimension, levels):
    table = audit._read(path)
    selected = table.method.eq("evt") & table["size"].eq(QUOTA_SIZE)
    rows = table[selected].set_index(["domain", "planner", dimension], verify_integrity=True)
    order = [(*pair, level) for pair in audit.GROUPS.values() for level in levels]
    missing = [key for key in order if key not in rows.index]
    if missing:
        raise ValueError(f"{path.name} 缺少 {QUOTA_SIZE} 例配额记录：{missing}")
    return rows.loc[order]


def quota_rates():
    """同规模三种极值配额的综合违规率，以每组全部交付场景为分母。"""
    rows = _quota_rows(audit.QUOTA / "quota_comparison.csv", "profile", QUOTA_PROFILES)
    complete = rows.n.eq(rows["size"]) & rows.n.eq(rows.delivered) & rows.shortfall.eq(0)
    if not (complete & rows.n.gt(0) & rows.violations.between(0, rows.n)).all():
        raise ValueError("配额交付量与综合违规率的分母不一致")
    pct = 100 * rows.violations / rows.n
    np.testing.assert_allclose(pct, rows.violation_pct, atol=1e-10, rtol=0)
    return pct.unstack("profile").loc[list(audit.GROUPS.values()), list(QUOTA_PROFILES)]


def quota_replacements(rates):
    """核对首末配额互换的三分之一场景，剔除两组共用场景后分别计算发生率。"""
    rows = _quota_rows(SWAPPED, "outcome", ("composite", "collision", "offroad"))
    if not rows.swapped_n.mul(3).eq(rows["size"]).all():
        raise ValueError("首末配额的替换场景数应为各组交付量的三分之一")
    for band in ("b1", "b3"):
        counts = rows[f"{band}_events"]
        if not counts.between(0, rows.swapped_n).all():
            raise ValueError("替换场景的违规计数超出分母")
        np.testing.assert_allclose(100 * counts / rows.swapped_n, rows[f"{band}_pct"])
    np.testing.assert_allclose(rows.b3_pct - rows.b1_pct, rows.pp, atol=1e-10)
    wide = rows[["b1_pct", "b3_pct", "pp"]].unstack("outcome").loc[rates.index]
    # The shared two-thirds cancel in the difference between full deliveries.
    change = rates[QUOTA_PROFILES[-1]] - rates[QUOTA_PROFILES[0]]
    np.testing.assert_allclose(wide["pp", "composite"] / 3, change, atol=1e-10)
    return wide


def budget_arms():
    """表 III 以各域最大交付规格下所有方法共用的物理步数为限。"""
    table = audit._read(audit.QUOTA / "quota_comparison.csv")
    table = table[table["size"].eq(table.groupby("domain")["size"].transform("max"))]
    arms = table[table.method.isin(METHODS) & table.profile.eq("1:2:3")]
    arms = arms.set_index(["domain", "planner", "method"], verify_integrity=True)
    order = [(*pair, method) for pair in audit.GROUPS.values() for method in METHODS]
    arms = arms.loc[order]
    if not arms.groupby(level=["domain", "planner"]).equal_steps.nunique().eq(1).all():
        raise ValueError("同一策略的两种交付方式必须使用相同的物理步数")
    return arms


def failure_timeline(trials, screening, budget):
    """发现时刻取本次 ADS 执行终点，先前所有复验均已计费。"""
    valid = (trials.collision | trials.offroad) & trials.world_valid_prefix & ~trials.truncated
    if not valid.equals(trials.failure):
        raise ValueError("原始闭环结局与冻结的有效失效标记不符")
    end = screening + (trials.steps + trials.witness_steps).cumsum()
    observed = end - trials.witness_steps
    selected = valid & observed.le(budget)
    verified = end.astype("Int64").where(trials.qualified & end.le(budget))
    return pd.DataFrame(
        {
            "total_steps": observed[selected],
            "failures": np.arange(1, selected.sum() + 1),
            "verified_at_step": verified[selected],
        }
    ).reset_index(drop=True)


def highd_discoveries():
    """按冻结的名单与计费顺序复算 highD 两种策略的有效失效曲线。"""
    arms = budget_arms().loc["highD"]
    size = int(arms["size"].unique().item())
    admissions = audit._read(audit.QUOTA / "quota_admission.csv")
    cost = int(admissions.loc[admissions.domain.eq("highD"), "background_steps"].sum())
    roster = audit._read(audit.QUOTA / "quota_roster.csv")
    roster = roster[roster.domain.eq("highD") & roster["size"].eq(size)]
    # quota_report.report 先对该规格下所有方法、配比的根标识并集排序，再取各自子集。
    roots = np.sort(roster.root_id.unique())
    rng = np.random.default_rng(seed("highD", size, "quota_order"))
    order = pd.Series(rng.permutation(len(roots)), index=roots)
    roster = roster.assign(position=roster.root_id.map(order)).sort_values("position")
    rows = []
    for group, (domain, planner) in audit.GROUPS.items():
        if domain != "highD":
            continue
        source = audit._read(audit.QUOTA / f"{group}_quota_execution.csv.gz")
        source = source.set_index("root_id", verify_integrity=True)
        for method in METHODS:
            arm = arms.loc[planner, method]
            subset = roster[roster.method.eq(method) & roster.profile.eq(arm.profile)]
            trials = source.loc[subset.root_id]
            if len(trials) != size or not trials.index.is_unique or cost != arm.background_steps:
                raise ValueError(f"{group} {method} 交付规模或准入成本与封存记录不同")
            totals = completed_by_budget(trials, arm.equal_steps - cost)
            if any(value != arm[f"equal_{key}"] for key, value in totals.items()):
                raise ValueError(f"{group} {method} 等预算复算与表 III 不一致")
            events = failure_timeline(trials, cost, arm.equal_steps)
            if (
                len(events) != arm.equal_failures
                or events.verified_at_step.count() != arm.equal_qualified
            ):
                raise ValueError(f"{group} {method} 有效失效或复验完成时刻计数不符")
            rows.append(events.assign(group=group, method=method))
    return pd.concat(rows, ignore_index=True)[
        ["group", "method", "total_steps", "failures", "verified_at_step"]
    ]


if __name__ == "__main__":
    spectrum = integrated_spectrum()
    discoveries = highd_discoveries()
    spectrum.to_csv(SPECTRUM, index=False)
    discoveries.to_csv(DISCOVERIES, index=False)
    print(SPECTRUM, DISCOVERIES, sep="\n")
