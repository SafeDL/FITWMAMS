"""在已封存供材池上按 ΔF(x)=0 零超参自然终止归集非冗余纠正样本。"""

import argparse
import json
from collections import Counter, defaultdict
from math import fsum, log1p
from pathlib import Path

import pandas as pd

from ads.comparison import closed_loop_supply as supply
from ads.comparison.protocol import ADS, freeze, seed, sha256
from ads.failure_search.submodular_coverage import (
    RADII,
    SubmodularCoverage,
    offline_submodular_select,
)

TARGETS = {
    "carl": (("minimal_k_star_natural", "minimal"),),
    "diffusion_planner": (("minimal_k_star_natural", "minimal"),),
    "exiD": (("minimal_k_star_natural", "minimal"),),
    "rounD": (
        ("minimal_k_star_natural", "minimal"),
        ("fixed_k1_natural", "single"),
    ),
    "inD": (
        ("minimal_k_star_natural", "minimal"),
        ("full_teacher_natural", "full"),
    ),
}
MAIN_CANDIDATE = "minimal_k_star_natural"
# 与各域训练步数及批大小一致，用于核算平均暴露频次（仅诊断，不作配额裁剪）。
EXPOSURE_DRAWS = {
    "carl": 250 * 8,
    "diffusion_planner": 250 * 8,
    "exiD": 250 * 12,
    "rounD": 400 * 8,
    "inD": 250 * 32,
}


def selection_dir(group, out_root=ADS):
    return (
        Path(out_root)
        .joinpath(*supply.GROUPS[group])
        .joinpath("closed_loop/natural_repair/selection")
    )


def _select_one(group, pool, choices, candidate, arm):
    domain, planner = supply.GROUPS[group]
    keep = [
        "run",
        "attempt",
        "instance_id",
        "root_id",
        "outcome_sha256",
        "policy_stream",
        "path",
        "archive",
        "risk_band",
        "causal_class",
        "F",
        "Q",
        "collision",
        "offroad",
        "ads_steps",
        "root_sha256",
        "exogenous_sha256",
    ]
    found = choices[choices.arm.eq(arm) & choices.found.eq(True)]
    eligible = pool[keep].merge(found, on="instance_id", validate="1:1")
    assert len(eligible) > 0 and eligible.instance_id.is_unique

    priority = eligible.instance_id.map(lambda key: seed("closed_loop_supply", key))
    ordered = eligible.assign(priority=priority).sort_values(
        ["priority", "instance_id"]
    )
    items = []
    by_id = {}
    counts = defaultdict(Counter)
    for row in ordered.itertuples():
        cell = (row.risk_band, row.causal_class)
        counts[cell][row.root_id] += 1
        item = {
            "instance_id": row.instance_id,
            "root_id": row.root_id,
            "cell_g": cell,
            "shape": pd.read_pickle(row.path)["shape"],
        }
        items.append(item)
        by_id[row.instance_id] = item

    ranked = offline_submodular_select(items)
    assert len(ranked) == len(items)
    positive = [r for r in ranked if r["marginal_gain"] > 0.0]
    dropped = [r for r in ranked if r["marginal_gain"] <= 0.0]

    coverage = SubmodularCoverage()
    for rec in positive:
        item = by_id[rec["instance_id"]]
        gain = coverage.add(item["root_id"], item["cell_g"], item["shape"])
        assert abs(gain - rec["marginal_gain"]) <= 1e-12
    for rec in dropped:
        item = by_id[rec["instance_id"]]
        rem = coverage.marginal_gain(item["root_id"], item["cell_g"], item["shape"])
        assert rem == 0.0, f"{group} {candidate} 未选样本边际增益非零: {rem}"

    rank_map = {rec["instance_id"]: i for i, rec in enumerate(positive)}
    gain_map = {rec["instance_id"]: rec["marginal_gain"] for rec in positive}
    selected = eligible[eligible.instance_id.isin(rank_map)].copy()
    selected["selection_rank"] = selected.instance_id.map(rank_map)
    selected["marginal_gain"] = selected.instance_id.map(gain_map)
    selected = selected.sort_values("selection_rank").reset_index(drop=True)
    selected["group"] = group
    selected["candidate"] = candidate

    eligible_cells = eligible.groupby(["risk_band", "causal_class"]).ngroups
    covered_cells = coverage.summary()["covered_cells"]
    assert selected.root_id.nunique() == eligible.root_id.nunique()
    assert covered_cells == eligible_cells

    upper = len(RADII) * fsum(
        log1p(fsum(map(log1p, roots.values()))) for roots in counts.values()
    )
    utility = coverage.utility()
    full_utility = fsum(r["marginal_gain"] for r in ranked)
    assert abs(utility - full_utility) <= 1e-12

    capacity = {
        "group": group,
        "domain": domain,
        "planner": planner,
        "candidate": candidate,
        "arm": arm,
        "eligible": int(len(eligible)),
        "eligible_roots": int(eligible.root_id.nunique()),
        "eligible_cells_12": int(eligible_cells),
        "selected": int(len(selected)),
        "unique_roots": int(selected.root_id.nunique()),
        "covered_cells_12": int(covered_cells),
        "dropped_zero_gain": int(len(dropped)),
        "compression_pct": float(100.0 * (1.0 - len(selected) / len(eligible))),
        "max_single_root_share": float(
            selected.root_id.value_counts().max() / len(selected)
        ),
        "mean_exposure": float(EXPOSURE_DRAWS[group] / len(selected)),
        "utility_F": float(utility),
        "full_pool_utility_F": float(full_utility),
        "all_separated_upper_bound": float(upper),
        "ratio_lower_bound": float(min(1.0, utility / upper)) if upper else None,
        "k_eq_1": int(selected["count"].eq(1).sum()),
        "k_gt_1": int(selected["count"].gt(1).sum()),
    }
    return selected, capacity


def _load_sealed_pool(group, supply_root=ADS):
    """历史 Stage-6 matching/reserved.csv.gz 已归档时，按封存供材收据与 SHA-256 校验并读取供材池。"""
    root = supply.folder(group, supply_root)
    spec = json.loads((root / "protocol.json").read_text())
    previous, tables = set(), []
    for run in range(supply.ROUNDS):
        path = root / "discovery" / str(run)
        receipt = path / "receipt.json"
        if sha256(receipt) != spec["receipts"][run]:
            raise ValueError(f"供材收据摘要不符 {receipt}")
        signed = json.loads(receipt.read_text())
        for req in ("attempts.csv.gz", "events.csv.gz", supply.AUDIT):
            if sha256(path / req) != signed[req]:
                raise ValueError(f"供材文件摘要不符 {path / req}")
        recorded = supply.read_csv(path / supply.AUDIT)
        if not recorded.overlap.eq(0).all():
            raise ValueError(f"供材隔离记录存在重叠 {path / supply.AUDIT}")
        data = supply.read_csv(path / "attempts.csv.gz", low_memory=False)
        used = supply.identities(data[data.admitted])
        if not used.isdisjoint(previous):
            raise ValueError(f"供材轮次间身份重叠 {path}")
        previous.update(used)
        failures = data.loc[data.F].copy()
        names = [f"traces/{int(i):06}.pkl.gz" for i in failures.attempt]
        for name in names:
            if sha256(path / name) != signed[name]:
                raise ValueError(f"供材轨迹摘要不符 {path / name}")
        failures["path"] = [str(path / name) for name in names]
        failures["archive"] = [signed[name] for name in names]
        tables.append(failures.assign(run=run, group=group, weight=spec["weight"]))
    all_failures = pd.concat(tables, ignore_index=True)
    assert all_failures.instance_id.is_unique and all_failures.outcome_sha256.notna().all()
    pool, mode = supply._eligible_pool(all_failures)
    assert spec["pool_mode"] == mode and spec["pool_size"] == len(pool)
    return pool, mode


def build_group(group, *, supply_root=ADS, out_root=ADS):
    root = supply.folder(group, supply_root)
    spec = json.loads((root / "protocol.json").read_text())
    choices_path = root / "choices.csv.gz"
    assert spec["choices_sha256"] == sha256(choices_path)
    domain = supply.GROUPS[group][0]
    reserved_path = supply.matching_search.root(domain) / "reserved.csv.gz"
    with supply.typed_inputs():
        if reserved_path.exists():
            pool, mode = supply.population(group, supply_root)
        else:
            pool, mode = _load_sealed_pool(group, supply_root)
        choices = supply.read_csv(choices_path)
    assert spec["pool_mode"] == mode

    rosters, capacities = [], []
    for candidate, arm in TARGETS[group]:
        selected, cap = _select_one(group, pool, choices, candidate, arm)
        rosters.append(selected)
        capacities.append(cap)

    roster = pd.concat(rosters, ignore_index=True)
    capacity = pd.DataFrame(capacities)
    dest = selection_dir(group, out_root)
    dest.mkdir(parents=True, exist_ok=True)
    roster_path = dest / "roster.csv"
    cap_path = dest / "capacity.csv"
    roster.to_csv(roster_path, index=False)
    capacity.to_csv(cap_path, index=False)
    freeze(
        dest / "protocol.json",
        {
            "group": group,
            "rule": "marginal_gain_gt_zero",
            "pool_mode": mode,
            "supply_protocol_sha256": sha256(root / "protocol.json"),
            "choices_sha256": spec["choices_sha256"],
            "roster_sha256": sha256(roster_path),
            "capacity_sha256": sha256(cap_path),
            "targets": [list(pair) for pair in TARGETS[group]],
        },
    )
    return roster, capacity


def build_all(*, supply_root=ADS, out_root=ADS):
    all_caps = []
    for group in supply.GROUPS:
        _, cap = build_group(group, supply_root=supply_root, out_root=out_root)
        all_caps.append(cap)
    summary = pd.concat(all_caps, ignore_index=True)
    dest = Path(out_root) / "dataset_comparison/closed_loop"
    dest.mkdir(parents=True, exist_ok=True)
    summary.to_csv(dest / "natural_repair_capacity.csv", index=False)
    return summary


def load_roster(group, candidate=None, *, out_root=ADS):
    dest = selection_dir(group, out_root)
    spec = json.loads((dest / "protocol.json").read_text())
    roster_path = dest / "roster.csv"
    assert spec["roster_sha256"] == sha256(roster_path)
    with supply.typed_inputs():
        table = supply.read_csv(roster_path)
    if candidate is not None:
        table = table[table.candidate.eq(candidate)].reset_index(drop=True)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=tuple(supply.GROUPS))
    parser.add_argument("--supply-root", type=Path, default=ADS)
    parser.add_argument("--out-root", type=Path, default=ADS)
    args = parser.parse_args()
    if args.group:
        _, table = build_group(
            args.group, supply_root=args.supply_root, out_root=args.out_root
        )
    else:
        table = build_all(supply_root=args.supply_root, out_root=args.out_root)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
