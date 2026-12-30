"""在四域三重零重叠隔离开发集上执行先导门控（严禁接触独立测试集与机制面板）。"""

import argparse
import csv
import json
from contextlib import ExitStack
from functools import lru_cache, partial
from itertools import islice
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

from ads.common import counterfactual_world as traffic
from ads.comparison import closed_loop_acceptance as stage_acceptance
from ads.comparison import closed_loop_supply as supply
from ads.comparison import cross_world_robustness as cross
from ads.comparison import natural_repair_selection as selection
from ads.comparison import natural_repair_training as training
from ads.comparison import route_challenge
from ads.comparison.closed_loop_acceptance_report import sealed_registry
from ads.comparison.highD import natural_keep, safety_stream
from ads.comparison.highD import traffic_modes as high_modes
from ads.comparison.protocol import ADS, SEED, sha256

DEV_AUDIT = "natural_repair_dev_isolation.csv"
DEV_SIZES = {"highD": 2048, "exiD": 448, "rounD": 256, "inD": 320}
BASELINES = ("Base", "Natural-Keep-Only")
WIDTH = 16
FLAGS = ("violation", "collision", "offroad", "world_valid_prefix")


def dev_dir(out_root=ADS):
    return Path(out_root) / "dataset_comparison/closed_loop"


def verify_isolation(domain):
    """硬断言开发面板与 7,500 独立测试集、供材池、1,024 机制面板三重零重叠。"""
    if domain == "highD":
        streams = pd.read_csv(high_modes.DEST / "streams.csv", dtype=str)
        dev = streams[streams.panel.isin(("tail", "natural"))].copy()
        assert len(dev) == DEV_SIZES[domain]
        dev_ids = set(dev["instance"]) | set(dev["root"])
        mech = streams[streams.panel.eq("mechanism")]
    else:
        sel_path = ADS / domain / "challenge/selection.csv"
        dev = pd.read_csv(sel_path, dtype=str)
        assert len(dev) == DEV_SIZES[domain]
        dev_ids = set(dev["instance"]) | set(dev["root"])
        # 只取身份列，不加载机制场景，也不安装其他域的全局资产。
        folder = cross.mechanism.panel.joint.PANELS[supply.GROUPS[domain]]
        mech = pd.read_csv(
            folder / "outcomes.csv.gz", dtype=str, usecols=["instance", "root"]
        ).drop_duplicates()
    assert len(mech) == mech.instance.nunique() == mech.root.nunique() == 1024
    mech_ids = set(mech["instance"]) | set(mech["root"])
    assert dev.instance.nunique() == dev.root.nunique() == len(dev)

    test = sealed_registry(domain)
    test_ids = set(test.instance_id) | set(test.root_id)

    supply_ids = set()
    for grp, (d, _) in supply.GROUPS.items():
        if d != domain:
            continue
        choices = pd.read_csv(
            supply.folder(grp) / "choices.csv.gz",
            dtype=str,
            usecols=lambda c: c in ("instance_id", "root_id", "root", "instance"),
        )
        for col in choices.columns:
            supply_ids.update(choices[col].dropna())
        # choices 只列出实例，按供材实例补齐对应的种子身份。
        for run in range(supply.ROUNDS):
            path = supply.folder(grp) / "discovery" / str(run) / "attempts.csv.gz"
            ids = pd.read_csv(path, dtype=str, usecols=["instance_id", "root_id", "root_sha256"])
            selected = ids[ids.instance_id.isin(choices.instance_id)]
            for col in ("root_id", "root_sha256"):
                supply_ids.update(selected[col].dropna())

    row = {
        "domain": domain,
        "dev_size": len(dev),
        "overlap_test7500": len(dev_ids & test_ids),
        "overlap_supply": len(dev_ids & supply_ids),
        "overlap_mechanism1024": len(dev_ids & mech_ids),
    }
    if row["overlap_test7500"] or row["overlap_supply"] or row["overlap_mechanism1024"]:
        raise ValueError(f"{domain} 开发集与封存评测集重叠: {row}")
    return row


def verify_all_isolation():
    return pd.DataFrame([verify_isolation(d) for d in DEV_SIZES])


def _read_isolation():
    """续跑只核验已签发的隔离结果，不重新打开独立测试集和机制面板。"""
    audit = pd.read_csv(dev_dir() / DEV_AUDIT)
    overlaps = ["overlap_test7500", "overlap_supply", "overlap_mechanism1024"]
    sizes = audit.set_index("domain", verify_integrity=True).dev_size.to_dict()
    if sizes != DEV_SIZES or not audit[overlaps].eq(0).all().all():
        raise ValueError(f"开发集隔离记录不符: {audit}")
    return audit


def _load_dev_items(domain, limit=None):
    if domain == "highD":
        # 按 safety_stream 的写入顺序截取开发段，在机制面板前停止。
        start = safety_stream.SIZES["calibration"]
        with (high_modes.DEST / "streams.csv").open(newline="") as stream:
            dev = pd.DataFrame(islice(csv.DictReader(stream), start, start + DEV_SIZES[domain]))
        assert dev.panel.value_counts().to_dict() == {
            key: safety_stream.SIZES[key] for key in ("natural", "tail")
        }
        assert dev.instance.nunique() == dev.root.nunique() == DEV_SIZES[domain]
        if limit is not None:
            dev = dev.head(limit)
        items = []
        for row in dev.to_dict("records"):
            path = high_modes.CACHE / (row["instance"] + ".npz")
            assert sha256(path) == row["file_sha256"]
            item = high_modes.s.GeneratedInstance.load(path)
            assert item.instance_hash == row["instance"]
            assert item.root_sample_id == row["root"] and item.purpose == "development"
            items.append(item)
        return items
    items = list(islice(route_challenge.entries(domain), DEV_SIZES[domain]))
    roster = pd.read_csv(ADS / domain / "challenge/selection.csv", dtype=str)
    keys = ("instance_id", "root_sha256", "exogenous_sha256")
    if domain == "rounD":
        keys = ("instance_id", "physical_key", "reference_identity")
        for meta, *_ in items:
            meta["policy_random_id"] = meta["instance_id"]
    actual = {tuple(item[0][key] for key in keys) for item in items}
    assert len(items) == len(actual) == len(roster) == DEV_SIZES[domain]
    assert roster.instance.is_unique and roster.root.is_unique
    assert actual == set(zip(roster.instance, roster.root, roster.exogenous, strict=True))
    if limit is not None:
        items = items[:limit]
    return items


def _bind_assets(domain, planner):
    panel = cross.mechanism.panel
    lane = panel.joint.lane
    if domain == "rounD":
        assets = panel.joint.traffic.initial.world_setup()[0]
    else:
        original = lane.original
        world = original.highway_base.WORLD if domain == "exiD" else original.data.WORLD
        assets = original.world_assets(original.data.Observations(domain, world))
    panel.domain, panel.planner, panel.assets = domain, planner, assets
    lane.domain, lane.assets = domain, assets


def _batch_rows(batch, domain, planner, agent, factory):
    panel = cross.mechanism.panel
    if domain != "highD":
        yield from cross._curved(batch, domain, agent)
        return
    for episode in panel.joint.high.evaluate(batch, planner, agent, factory):
        row, _, _ = panel.high_audit.describe(episode, factory.mode)
        yield dict(row, instance_id=row["instance"])


def _validate(table, keys, weight):
    assert table.instance_id.tolist() == keys[:len(table)]
    assert len(table) == len(keys) or len(table) % WIDTH == 0
    assert table.weight_sha256.eq(weight).all() and table.seed.eq(SEED).all()
    assert all(table[key].dtype == bool for key in FLAGS)
    assert table.violation.equals(table.collision | table.offroad)
    assert np.isfinite(table[["progress_m", "seconds"]].to_numpy()).all()
    assert table.seconds.is_monotonic_increasing


def _high_paths(planner):
    # 直接定位已签发的官方权重，避免通过独立评测报告查找路径。
    models = {
        "carl": "ads/carl/artifacts/official.pth",
        "diffusion_planner": "ads/diffusion_planner/artifacts/model.pth",
    }
    return {"official": supply.REPOSITORY / models[planner]}


def _weight(group, name, out_root):
    domain, planner = supply.GROUPS[group]
    if name in BASELINES:
        if domain != "highD":
            return stage_acceptance.baseline_weights(group)[name]
        spec = json.loads((training.train_dir(group) / "protocol.json").read_text())
        assert (spec["group"], spec["domain"], spec["planner"]) == (group, domain, planner)
        assert spec["master"] == SEED and not spec["shield"]
        base = sha256(_high_paths(planner)["official"])
        assert base == spec["base_sha256"]
        if name == "Base":
            return base
        keep = sha256(natural_keep.ROOT / planner / "weights.pth")
        assert keep == stage_acceptance.NATURAL_SHA256[group]
        return keep
    dest = training.train_dir(group, out_root) / name
    receipt = json.loads((dest / "receipt.json").read_text())
    weight = sha256(dest / "weights.pth")
    assert receipt["all_finite"] and receipt["weight_sha256"] == weight
    return weight


@lru_cache(maxsize=1)
def _worker_state(group, name, out_root, weight):
    domain, planner = supply.GROUPS[group]
    assert _weight(group, name, out_root) == weight
    with ExitStack() as loading:
        if domain == "highD":
            loading.enter_context(patch.object(high_modes, "paths", _high_paths))
        if name in BASELINES:
            agent = stage_acceptance.models.policy(group, name)
        else:
            agent = training.load_policy(group, name, out_root=out_root)
    stack = ExitStack()
    Finalize(None, stack.close, exitpriority=10)
    if domain == "rounD":
        stack.enter_context(traffic.flow_decoder_graph(domain, agent))
    factory = stack.enter_context(traffic.integrated_world(domain))
    if domain != "highD":
        _bind_assets(domain, planner)
    return agent, factory


def _evaluate_batch(group, name, out_root, weight, batch):
    domain, planner = supply.GROUPS[group]
    agent, factory = _worker_state(group, name, out_root, weight)
    return list(_batch_rows(batch, domain, planner, agent, factory))


def _write_csv(table, path):
    pending = path.with_suffix(".pending")
    table.to_csv(pending, index=False)
    pending.replace(path)


def _evaluate_batches(group, name, items, path, out_root, workers):
    domain, planner = supply.GROUPS[group]
    keys = [
        item.instance_hash if domain == "highD" else item[0]["instance_id"]
        for item in items
    ]
    weight = _weight(group, name, out_root)
    table = pd.DataFrame()
    elapsed = 0.0
    if path.exists():
        table = pd.read_csv(path, dtype={"instance_id": str, "weight_sha256": str},
                            float_precision="round_trip")
        _validate(table, keys, weight)
        elapsed = table.seconds.iloc[-1]
    print(f"{group} {name} 已完成 {len(table)}/{len(keys)}", flush=True)
    if len(table) == len(keys):
        return table
    pending = [items[i : i + WIDTH] for i in range(len(table), len(items), WIDTH)]
    workers = min(workers, 4) if domain == "rounD" else workers
    evaluate = partial(_evaluate_batch, group, name, out_root, weight)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with get_context("spawn").Pool(
        min(workers, len(pending)), initializer=stage_acceptance.init_worker
    ) as pool:
        # 父进程只提交连续前缀，在同一时钟上累计续跑耗时。
        for rows in pool.imap(evaluate, pending, chunksize=1):
            offset = len(table)
            data = pd.DataFrame(rows, columns=["instance_id", *FLAGS, "progress_m"])
            # highD 按终止时刻返回，按原始批次顺序保存，恢复时不拆分批次。
            order = keys[offset : offset + WIDTH]
            assert len(data) == len(order)
            data = data.set_index("instance_id", verify_integrity=True).loc[order].reset_index()
            data["weight_sha256"] = weight
            data["seed"] = SEED
            data["seconds"] = elapsed + perf_counter() - start
            table = pd.concat([table, data], ignore_index=True)
            _validate(table, keys, weight)
            _write_csv(table, path)
            if len(table) % 64 == 0 or len(table) == len(items):
                print(f"{group} {name} 已完成 {len(table)}/{len(items)}，"
                      f"累计 {table.seconds.iloc[-1]:.1f} 秒", flush=True)
        pool.close()
        pool.join()
    return table


def evaluate_model(group, name, *, limit=None, out_root=ADS, workers=6):
    domain, planner = supply.GROUPS[group]
    _read_isolation()
    items = _load_dev_items(domain, limit=limit)
    path = Path(out_root) / domain / planner / "closed_loop/natural_repair/dev_gate" / f"{name}.csv"
    table = _evaluate_batches(group, name, items, path, out_root, workers)
    assert len(table) == len(items)
    assert np.isfinite(table["progress_m"].to_numpy()).all()
    summary = {
        "group": group,
        "domain": domain,
        "planner": planner,
        "policy": name,
        "scenes": int(len(table)),
        "valid": int(table["world_valid_prefix"].sum()),
        "violation": int(table["violation"].sum()),
        "collision": int(table["collision"].sum()),
        "offroad": int(table["offroad"].sum()),
        "avg_progress_m": float(table["progress_m"].mean()),
        "seconds": float(table.seconds.iloc[-1]),
    }
    print(summary, flush=True)
    return summary, table


def _models_for(group, *, include_controls=True):
    models = list(BASELINES)
    if group == "rounD":
        models.append(training.KEEP_VERIFY)
    for name, _ in selection.TARGETS[group]:
        if include_controls or name == selection.MAIN_CANDIDATE:
            models.append(name)
    return models


def run_gate(groups=None, *, limit=None, out_root=ADS, base_only=False, workers=6):
    if limit is not None or base_only:
        stage_acceptance.require_external(out_root)
    if workers < 1:
        raise ValueError("工作进程数必须为正")
    stage_acceptance.init_worker()
    iso = _read_isolation()
    dest = dev_dir(out_root)
    dest.mkdir(parents=True, exist_ok=True)
    if dest.resolve() != dev_dir().resolve():
        _write_csv(iso, dest / DEV_AUDIT)

    summaries = []
    for group in groups or selection.TARGETS:
        by_name = {}
        for name in (["Base"] if base_only else _models_for(group)):
            weights_file = training.train_dir(group, out_root) / name / "weights.pth"
            if name not in BASELINES and not weights_file.exists():
                raise FileNotFoundError(f"缺少待门控权重: {weights_file}")
            summary, _ = evaluate_model(
                group, name, limit=limit, out_root=out_root, workers=workers
            )
            by_name[name] = summary
            summaries.append(summary)
        base = by_name["Base"]
        if base_only:
            continue
        keep = by_name["Natural-Keep-Only"]
        for name, row in by_name.items():
            row["diff_violation_vs_base"] = row["violation"] - base["violation"]
            row["diff_collision_vs_base"] = row["collision"] - base["collision"]
            row["diff_offroad_vs_base"] = row["offroad"] - base["offroad"]
            row["diff_offroad_vs_keep"] = row["offroad"] - keep["offroad"]
            if group == "rounD" and name == training.KEEP_VERIFY:
                row["gate_pass"] = row["offroad"] <= keep["offroad"]
            elif name == selection.MAIN_CANDIDATE:
                row["gate_pass"] = (
                    row["violation"] < base["violation"]
                    and row["offroad"] <= base["offroad"]
                    and row["violation"] <= keep["violation"]
                )
            else:
                row["gate_pass"] = True
    result = pd.DataFrame(summaries)
    _write_csv(result, dest / "natural_repair_dev_gate.csv")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=tuple(supply.GROUPS))
    parser.add_argument("--workers", type=int, default=6, help="并行进程数，rounD 上限为 4")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--base-only", action="store_true", help="仅在仓库外冒烟验证 Base")
    parser.add_argument("--check-isolation-only", action="store_true")
    parser.add_argument("--out-root", type=Path, default=ADS)
    args = parser.parse_args()
    if args.check_isolation_only:
        print(verify_all_isolation().to_string(index=False))
        return
    table = run_gate(
        [args.group] if args.group else None, limit=args.limit, out_root=args.out_root,
        base_only=args.base_only, workers=args.workers,
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
