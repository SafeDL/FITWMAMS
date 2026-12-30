"""独立配对安全验收与固定于基准策略的风险、交互归因。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ads.common import counterfactual_world as traffic
from ads.comparison import acceptance_power
from ads.comparison import closed_loop_acceptance as study
from ads.comparison.closed_loop_supply import CANDIDATES, read_csv
from ads.comparison.frozen_tables import report_table
from ads.comparison.protocol import ADS, SEED, sha256
from ads.comparison.quota_scale import OUTPUT

CORE_WORLD = "integrated_conformal_counterfactual"
ENDPOINTS = ("violation", "collision", "offroad")
CONTROLS = ("Base", "Natural-Keep-Only", "matched_keep")
MINIMAL = ("adaptive_minimal_k_star", "offline_submodular_minimal_k_star")


def outcome(data):
    """完整分母下的原始结局计数，另列可用于配对的有效数。"""
    valid = data.world_valid_prefix & ~data.truncated
    return {
        "roots": len(data),
        "valid": valid.sum(),
        "invalid": (~data.world_valid_prefix).sum(),
        "truncated": data.truncated.sum(),
        **{key: data[key].sum() for key in (*ENDPOINTS, "npc_npc_collision")},
        "avg_progress_m": data.progress_m.mean(),
        "wall_share_s": data.batch_share_s.sum(),
    }


def paired(control, candidate, usable):
    """在完整独立种子分母上计算有效配对区间与最坏敏感性界。"""
    if not control.index.is_unique or not all(
        control.index.equals(x.index) for x in (candidate, usable)
    ):
        raise ValueError("Unpaired independent roots")
    n = len(control)
    a = control[usable]
    b = candidate[usable]
    add = int((~a & b).sum())
    remove = int((a & ~b).sum())
    m = n - len(a)
    assert int(b.sum() - a.sum()) == add - remove
    lo, hi = acceptance_power.paired_bounds(add, remove, len(a)) if len(a) else (np.nan, np.nan)
    return {
        "roots": n,
        "pairs": len(a),
        "missing_pairs": m,
        "before": a.sum(),
        "after": b.sum(),
        "added": add,
        "eliminated": remove,
        "difference": b.mean() - a.mean(),
        "low99": lo,
        "high99": hi,
        "best": (add - remove - m) / n,
        "worst": (add - remove + m) / n,
        "worst_high99": acceptance_power.paired_bounds(add + m, remove, n)[1],
    }


def paired_effect(control, candidate, endpoint):
    """两侧背景无效与截尾取并集。共同安全进度始终按综合违规筛选。"""
    invalid = ~control.world_valid_prefix | ~candidate.world_valid_prefix
    truncated = control.truncated | candidate.truncated
    valid = ~(invalid | truncated)
    safe = valid & ~control.violation & ~candidate.violation
    progress = candidate.progress_m - control.progress_m
    if len(control):
        # paired 内部对有效配对和最坏情况分别调用 paired_bounds。
        stats = paired(control[endpoint], candidate[endpoint], valid)
    else:
        # 预设分层可能为空。保留零分母，禁止将未观测效应记为零。
        stats = {
            **dict.fromkeys(
                (
                    "roots",
                    "pairs",
                    "missing_pairs",
                    "before",
                    "after",
                    "added",
                    "eliminated",
                ),
                0,
            ),
            **dict.fromkeys(
                ("difference", "low99", "high99", "best", "worst", "worst_high99"),
                np.nan,
            ),
        }
    return {
        "endpoint": endpoint,
        **stats,
        "net": stats["added"] - stats["eliminated"],
        "invalid": invalid.sum(),
        "truncated": truncated.sum(),
        "pair_safe": safe.sum(),
        "safe_progress_change_m": progress[safe].mean(),
    }


def contrasts(names):
    for candidate, supervision in CANDIDATES.items():
        if candidate not in names:
            continue
        for ref in CONTROLS:
            if ref in names:
                yield "primary", ref, candidate
        if supervision == "minimal":
            for ref in (*CANDIDATES, "DP-B"):
                if ref in names and ref not in MINIMAL:
                    yield "supervision", ref, candidate
    if all(name in names for name in MINIMAL):
        yield "curation", *MINIMAL


def strata(base):
    """两个边际与联合分层共享同一份基准闭环记录，包括无效或截尾的种子。"""
    if not (
        base.risk_band.isin(traffic.RISK_BANDS).all()
        and base.causal_class.isin(traffic.CAUSAL_CLASSES).all()
    ):
        raise ValueError("基准风险区间或交互类别缺失")
    for band, interaction in traffic.CELLS:
        mask = base.risk_band.eq(band) & base.causal_class.eq(interaction)
        yield "joint_12", band, interaction, mask
    for band in traffic.RISK_BANDS:
        yield "m1_marginal", band, "all", base.risk_band.eq(band)
    for interaction in traffic.CAUSAL_CLASSES:
        yield "m2_marginal", "all", interaction, base.causal_class.eq(interaction)


def paired_policies(data):
    """按种子对齐同一套 ADS 的全部策略，并核对实例与公共随机数。"""
    for prior, part in data.groupby("prior"):
        policies = {
            name: rows.set_index("root_id", verify_integrity=True).sort_index()
            for name, rows in part.groupby("policy")
        }
        base = policies["Base"]
        for name, rows in policies.items():
            if not rows.index.equals(base.index):
                raise ValueError(f"{prior} {name} 种子未对齐")
            for key in ("instance_id", "policy_stream"):
                if key in part and not rows[key].equals(base[key]):
                    raise ValueError(f"{prior} {name} 配对身份不符 {key}")
        yield prior, policies


def primary_pass(prior, endpoint, row):
    return (
        prior == "tail"
        and endpoint == "violation"
        and row["high99"] < 0
        and row["worst_high99"] < 0
    )


def effects(data):
    """即便两侧都不是基准，也固定使用基准分层。"""
    totals, cells = [], []
    for prior, policies in paired_policies(data):
        masks = list(strata(policies["Base"]))
        for contrast, ref, name in contrasts(policies):
            tag = {"prior": prior, "contrast": contrast, "control": ref, "policy": name}
            control, candidate = policies[ref], policies[name]
            for endpoint in ENDPOINTS:
                row = paired_effect(control, candidate, endpoint)
                passed = primary_pass(prior, endpoint, row)
                totals.append({**tag, **row, "primary_pass": passed})
            for kind, band, interaction, mask in masks:
                left, right = control[mask], candidate[mask]
                for endpoint in ENDPOINTS:
                    cells.append(
                        {
                            **tag,
                            "stratum_type": kind,
                            "anchor_policy": "Base",
                            "risk_band": band,
                            "causal_class": interaction,
                            **paired_effect(left, right, endpoint),
                        }
                    )
    return pd.DataFrame(totals), pd.DataFrame(cells)


def sealed_registry(domain, n=study.N):
    """从冻结的准入清单核对身份和批次摘要，不读取任何策略结局。"""
    layers = study.panel.layers(n)
    parts = []
    for prefix, prior in (("quota", "tail"), ("natural", "natural")):
        spec = json.loads((OUTPUT / f"{prefix}_design.json").read_text())
        if spec["master"] != SEED or spec["purpose"] != study.PURPOSE or spec["shield"]:
            raise ValueError(f"{prefix} 测试集协议不符")
        files = {Path(k).name: v for k, v in spec["files"].items()}
        pool = OUTPUT / f"{prefix}_pool.csv"
        costs = OUTPUT / f"{prefix}_admission.csv"
        for path in (pool, costs):
            if sha256(path) != files[path.name]:
                raise ValueError(f"准入清单摘要不符 {path}")
        entries = read_csv(pool, float_precision="round_trip")
        charges = pd.read_csv(costs, dtype={"sha256": str})
        keys = ["domain", "layer", "batch"]
        joined = entries.merge(
            charges[[*keys, "admitted", "sha256"]], how="left", on=keys, validate="m:1"
        )
        if (
            not joined.groupby(keys)
            .instance_id.transform("size")
            .eq(joined.admitted)
            .all()
        ):
            raise ValueError(f"{prefix} 准入批次不完整")
        part = joined[joined.domain.eq(domain) & joined.layer.isin(layers)]
        parts.append(part.assign(prior=prior))
    roster = pd.concat(parts, ignore_index=True)
    if (
        not roster.instance_id.is_unique
        or not roster.root_id.is_unique
        or set(roster.layer) != set(layers)
        or roster.groupby("prior").size().to_dict()
        != dict.fromkeys(("tail", "natural"), n)
    ):
        raise ValueError(f"{domain} 冻结名单重复或不完整")
    return roster


def _sealed_rows(group, root, roster, weights, world):
    domain = study.GROUPS[group][0]
    fields = ["instance_id", "root_id", "risk", "layer", "prior"]
    batches = []
    for (layer, index), part in roster.groupby(["layer", "batch"], sort=False):
        source = study.panel.intake.folder(domain) / layer / f"{index:03d}.pkl.gz"
        digest = part.sha256.iloc[0]
        if source.exists() and sha256(source) != digest:
            raise ValueError(f"验收输入摘要不符 {source}")
        batches.append((source, digest, tuple(part[fields].to_dict("records"))))
    for name, weight in weights.items():
        for source, digest, records in batches:
            dest = root / name / source.parent.name / source.name
            job = study.Job(group, name, weight, source, digest, dest, records, world)
            yield from study.read_result(job)


def read(group, out_root=ADS, *, core_weights=None):
    """核心层复用已封存基线，新增策略的结果从指定目录读取。"""
    n = study.N if core_weights is None else study.panel.intake.CORE
    domain, planner = study.GROUPS[group]
    weights = study.weights(group, required=())
    if set(weights) != set(study.names(group)):
        raise ValueError(f"{group} 验收方案不完整")
    roster = sealed_registry(domain, n)
    expected = roster.set_index("instance_id", verify_integrity=True).sort_index()
    baseline = out_root if core_weights is None else ADS
    root = Path(baseline) / domain / planner / "closed_loop"
    data = pd.DataFrame.from_records(
        _sealed_rows(group, root / "acceptance", roster, weights, study.WORLD)
    )
    if core_weights is not None:
        if not core_weights or weights.keys() & core_weights.keys():
            raise ValueError(f"{group} 核心层新增策略缺失或与基线同名")
        extra_root = (
            Path(out_root) / domain / planner / "closed_loop/natural_repair/acceptance"
        )
        extra = _sealed_rows(group, extra_root, roster, core_weights, CORE_WORLD)
        data = pd.concat([data, pd.DataFrame.from_records(extra)], ignore_index=True)
        weights.update(core_weights)
    if (
        len(data) != len(expected) * len(weights)
        or not data.weight.eq(data.policy.map(weights)).all()
        or not data.violation.equals(data.collision | data.offroad)
        or not data.witness_steps.eq(0).all()
        or not data.causal_class.isin(traffic.CAUSAL_CLASSES).all()
        or data.policy_stream.isna().any()
        or data.policy_stream.nunique() != len(expected)
        or not data.groupby("instance_id").policy_stream.nunique().eq(1).all()
    ):
        raise ValueError(f"{group} 权重、配对随机数或结局不符合协议")
    bands = pd.DataFrame(
        [traffic.classify_risk_band(domain, risk) for risk in expected.risk],
        index=expected.index,
    )
    expected[list(bands)] = bands
    fields = ["root_id", "layer", "prior", "risk", *bands]
    for name in weights:
        rows = data[data.policy.eq(name)].set_index(
            "instance_id", verify_integrity=True
        )
        if not rows[fields].sort_index().equals(expected[fields]):
            raise ValueError(f"{group} {name} 记录与密封名单不符")
    return data


def report(out_root=ADS, *, verify=False):
    if acceptance_power.ALPHA != 0.01:
        raise ValueError("验收要求双侧 99% 区间")
    outcomes, pairs, strata_rows = [], [], []
    for group, (domain, planner) in study.GROUPS.items():
        data = read(group, out_root)
        tag = {"group": group, "domain": domain, "planner": planner}
        for (prior, name), rows in data.groupby(["prior", "policy"]):
            outcomes.append({**tag, "prior": prior, "policy": name, **outcome(rows)})
        effects_table, strata_table = effects(data)
        pairs.append(effects_table.assign(**tag))
        strata_rows.append(strata_table.assign(**tag))
    if len(outcomes) != 38 * 2:
        raise ValueError("须完整评测 38 套策略的长尾与自然先验测试集")
    tables = {
        "outcomes": pd.DataFrame(outcomes),
        "paired_effects": pd.concat(pairs, ignore_index=True),
        "risk_causal_strata": pd.concat(strata_rows, ignore_index=True),
    }
    dest = Path(out_root) / "dataset_comparison/closed_loop"
    for name, table in tables.items():
        report_table(dest / f"acceptance_{name}.csv", table, verify=verify)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=ADS)
    parser.add_argument("--verify", action="store_true", help="只读复算并核对封存验收表")
    report(**vars(parser.parse_args()))
