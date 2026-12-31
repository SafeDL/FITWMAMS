"""P1-2 同源开发搜索的全池交还与有序覆盖归集。仅 run-shard 初始化策略。"""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ads.common import handback, handback_lqr
from ads.common.counterfactual_world import CELLS
from ads.common.randomness import PolicyRandomContext
from ads.comparison import closed_loop_discovery as discovery
from ads.comparison import closed_loop_discovery_report as report
from ads.comparison import closed_loop_supply as supply
from ads.comparison import natural_repair_selection as selection
from ads.comparison.curved_intake import lane, search
from ads.comparison.protocol import ADS, SEED, sha256
from ads.failure_search import trajectory_diversity as geometry
from ads.failure_search.submodular_coverage import RADII

OUT = ADS / "dataset_comparison/closed_loop/search_to_handback_conversion"
METHODS = ("cem", "adaptive_default")
SHARDS = {"exiD": 10, "rounD": 14}
EXPECTED = {"exiD": 1307, "rounD": 1761, "total": 3068, "shared": 103}
# 每轮首次通过原生复验的行为签名数，顺序与 METHODS 一致。
ROUND_Q = {
    "exiD": ((265, 228), (181, 207), (235, 212)),
    "rounD": ((345, 310), (248, 297), (328, 315)),
}
REFINE_STEP_CAP = handback.CAP
SEARCH_STEPS = 450_000
FIELDS = (
    "instance_id",
    "root_id",
    "root_sha256",
    "exogenous_sha256",
    "reference_sha256",
    "policy_stream",
    "outcome_sha256",
    "risk_band",
    "causal_class",
    "ads_steps",
    "collision",
    "offroad",
    "F",
    "Q",
)


def _atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _json(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, sort_keys=True
    ).encode()


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _finite(name, values, shape=None):
    array = np.asarray(values)
    if shape is not None:
        _require(array.shape == shape, f"{name} 形状 {array.shape} != {shape}")
    _require(
        array.dtype.kind in "biuf" and np.isfinite(array).all(), f"{name} 缺失或非有限"
    )


def _check_row(row):
    for key in (*FIELDS, "group", "path", "archive", "weight"):
        value = row.get(key)
        if key in ("F", "Q", "offroad", "collision"):
            valid = type(value) is bool
        elif key == "ads_steps":
            valid = type(value) is int and 0 < value <= handback.HORIZON
        else:
            valid = isinstance(value, str) and value.strip().lower() not in (
                "",
                "nan",
                "none",
                "null",
            )
        _require(valid, f"{row.get('instance_id')} 必需字段 {key} 无效: {value!r}")
    _require(
        row["F"] and row["Q"] and (row["collision"] or row["offroad"]), "非合格失效"
    )
    _require((row["risk_band"], row["causal_class"]) in CELLS, "风险交互格无效")
    _require(row["group"] in SHARDS, "非目标域")


def _adapt(row, folder):
    """保留源收据，仅向临时 trace 补入开发流未序列化的两个键。"""
    _check_row(row)
    path = Path(row["path"])
    _require(sha256(path) == row["archive"], f"trace 摘要不符 {path}")
    trace = pd.read_pickle(path)
    for key in ("Q", "outcome_sha256"):
        _require(trace.setdefault(key, row[key]) == row[key], f"{path} 冲突字段 {key}")
    _require(bool(trace["original"]), f"{path} 缺原生复验")
    meta, scene, reference = trace["entry"]
    student = trace["student"]
    n, steps = len(reference), row["ads_steps"]
    _finite("reference", reference, (n, 150, 6))
    _require(
        hashlib.sha256(reference.tobytes()).hexdigest() == row["reference_sha256"],
        f"{path} 标称参考不符",
    )
    _finite("states", student["states"], (steps + 1, n, 6))
    _finite("visible", student["visible"], (steps + 1, n))
    _finite("commands", student["commands"], (steps, n, 2))
    _require(
        student["visible"].dtype == bool and student["visible"][:, 0].all(),
        f"{path} 自车可见性无效",
    )
    _require(
        sum(r["steps"] for r in trace["runs"] if r["stage"] == "ads") == steps,
        f"{path} ADS 物理步不符",
    )
    if row["group"] == "exiD":
        for key in ("topology", "anchors", "activity", "classes", "size", "c0", "k"):
            _finite(key, scene[key])
        context = PolicyRandomContext("carl", SEED, "development", row["instance_id"])
        sig = hashlib.sha256(student["states"].round(5).tobytes()).hexdigest()
    else:
        for key, value in zip(
            ("anchors", "physical", "activity"), scene[1:], strict=True
        ):
            _finite(key, value)
        context = handback_lqr.context(meta, True)
        # outcome_key 只读取已封存的学生前缀、可见性和终点标签。
        sig = supply.ring.traffic.initial.outcome_key(
            SimpleNamespace(
                valid_trace=lambda: student["states"],
                present=student["visible"],
                frame=steps,
                summary=lambda: row,
            )
        )
    _require(context.identity == row["policy_stream"], f"{path} 策略随机流不符")
    _require(sig == row["outcome_sha256"], f"{path} 行为签名不符")
    stop = steps + int(row["group"] == "exiD" and not row["collision"])
    shape = geometry.representation(
        student["states"][:stop], student["visible"][:stop].any(0)
    )
    for key, expected in shape.items():
        _require(
            np.array_equal(trace["shape"][key], expected), f"{path} shape.{key} 不符"
        )
    adapted = Path(folder) / "adapted.pkl"
    pd.to_pickle(trace, adapted)
    return dict(row, path=str(adapted), archive=sha256(adapted))


def load_item(row, obs):
    """CPU 入口与 solve 共用同一适配器及原生解码和身份断言。"""
    with TemporaryDirectory() as tmp:
        return supply.load_item(_adapt(row, tmp), obs)


def _layout(tasks):
    shards = []
    for domain, count in SHARDS.items():
        ids = sorted(k for k, task in tasks.items() if task["group"] == domain)
        for i in range(count):
            start, stop = i * len(ids) // count, (i + 1) * len(ids) // count
            shards.append(
                {
                    "shard_id": f"p1_2_{domain}_{i:02d}",
                    "domain": domain,
                    "start": start,
                    "stop": stop,
                    "q_count": stop - start,
                    "refine_step_cap": REFINE_STEP_CAP,
                    "instance_ids": ids[start:stop],
                }
            )
    return shards


def _anchors(tasks, *, verbose=False):
    counts = Counter()
    by_run = Counter()
    shared = Counter()
    for key, row in tasks.items():
        _check_row(row)
        domain = row["group"]
        _require(key == row["instance_id"], f"任务身份不符 {key}")
        counts[domain] += 1
        methods = set()
        for owner in row["owners"]:
            run, method = owner["run"], owner["method"]
            _require(
                owner["domain"] == domain
                and run in range(3)
                and method in METHODS
                and method not in methods,
                f"{key} 重复或非法归属 {owner}",
            )
            methods.add(method)
            by_run[domain, run, method] += 1
        _require(methods, f"{key} 无归属")
        shared[domain] += int(len(methods) > 1)
    actual = dict(counts, total=len(tasks), shared=sum(shared.values()))
    errors = []
    for k, expected in EXPECTED.items():
        line = f"{k} 实际={actual.get(k, 0)} 锚点={expected}"
        if verbose:
            print(line, "通过" if actual.get(k) == expected else "不符")
        if actual.get(k) != expected:
            errors.append(line)
    for domain, runs in ROUND_Q.items():
        for run, pair in enumerate(runs):
            for method, expected in zip(METHODS, pair, strict=True):
                actual_q = by_run[domain, run, method]
                if actual_q != expected:
                    errors.append(
                        f"{domain}/{run}/{method} Q={actual_q} 应为 {expected}"
                    )
    if errors:
        raise ValueError(
            f"去重锚点不符 {errors}，各轮归属={by_run}，跨方法交集={shared}"
        )
    return actual


def build_index(out_dir):
    tasks, receipts, fingerprints = {}, {}, {}
    obs = search.Observations("exiD", lane.search.WORLD)
    for domain in SHARDS:
        for run in range(3):
            for method in METHODS:
                path = discovery.folder(ADS, domain, "development", run, method)
                spec, data, _ = report._read_run(path)
                _require(
                    (
                        spec["domain"],
                        spec["stage"],
                        spec["run"],
                        spec["method"],
                        spec["limit"],
                    )
                    == (domain, "development", run, method, SEARCH_STEPS),
                    f"协议不符 {path}",
                )
                receipts[str(path)] = sha256(path / "receipt.json")
                signed = json.loads((path / "receipt.json").read_text())
                qualified = data[data.Q].sort_values(["q_at", "attempt"])
                distinct = qualified.drop_duplicates(report.SIGNATURE)
                print(
                    f"{domain}/{run}/{method} Q原始={len(qualified)} 行为去重={len(distinct)}"
                )
                for record in distinct.to_dict("records"):
                    attempt = record["attempt"]
                    name = f"traces/{attempt:06}.pkl.gz"
                    row = {k: record[k] for k in FIELDS}
                    row.update(
                        group=domain,
                        weight=spec["weight"],
                        path=str(path / name),
                        archive=signed[name],
                        run=run,
                        attempt=attempt,
                    )
                    try:
                        _, student = load_item(row, obs if domain == "exiD" else None)
                    except (KeyError, ValueError, AssertionError, TypeError) as exc:
                        raise ValueError(f"{path / name} 适配失败: {exc}") from exc
                    key = row["instance_id"]
                    fingerprint = handback_lqr.digest(
                        {k: student[k] for k in ("states", "visible", "commands")}
                    )
                    if key in tasks:
                        diff = [
                            k
                            for k in (*FIELDS, "group", "weight")
                            if tasks[key][k] != row[k]
                        ]
                        _require(
                            not diff and fingerprints[key] == fingerprint,
                            f"{key} 共享资格冲突 {diff} 或学生轨迹不一致 {path / name}",
                        )
                    else:
                        fingerprints[key] = fingerprint
                        tasks[key] = dict(row, owners=[])
                    tasks[key]["owners"].append(
                        {
                            "domain": domain,
                            "run": run,
                            "method": method,
                            "attempt": attempt,
                            "archive": signed[name],
                        }
                    )
    index = {
        "anchors": _anchors(tasks, verbose=True),
        "tasks": tasks,
        "receipts": receipts,
        "shards": _layout(tasks),
        "master_seed": SEED,
        "shield": False,
    }
    index["index_sha256"] = hashlib.sha256(_json(index)).hexdigest()
    _atomic(Path(out_dir) / "shard_index.json", _json(index))
    return index


def _read_index(path):
    index = json.loads(Path(path).read_bytes())
    digest = index.pop("index_sha256")
    _require(hashlib.sha256(_json(index)).hexdigest() == digest, "索引内容摘要不符")
    tasks = index["tasks"]
    _require(
        index["anchors"] == _anchors(tasks) and index["shards"] == _layout(tasks),
        "索引锚点、分片或顺序发生变化",
    )
    _require(
        index["master_seed"] == SEED
        and index["shield"] is False
        and REFINE_STEP_CAP == 16688,
        "运行协议不符",
    )
    return index, digest


def _case_result(row, case, wall_s):
    """从原生复验明细复算完成记录，断点和归集也执行同一检查。"""
    choices = supply.read_csv(
        case / "choices.csv", float_precision="round_trip"
    ).set_index("arm", verify_integrity=True)
    trials = supply.read_csv(case / "attempts.csv.gz", float_precision="round_trip")
    key = row["instance_id"]
    winner = choices.loc["minimal"]
    steps = int(row["ads_steps"] + trials.steps.sum() + trials.replay_steps.sum())
    _require(
        set(choices.index) == set(handback.ARMS)
        and choices.instance_id.eq(key).all()
        and choices.cost.eq(steps).all()
        and steps == trials.cumulative.iloc[-1]
        and 0 < steps <= REFINE_STEP_CAP,
        f"{key} 精炼计费或身份不符",
    )
    nonfinite = int((~np.isfinite(trials.select_dtypes("number"))).sum().sum())
    _require(
        choices.found.dtype == bool
        and trials.qualified.dtype == bool
        and choices.censored.dtype == bool
        and not nonfinite,
        f"{key} 复验字段无效或 nonfinite_count={nonfinite}",
    )
    found = bool(winner.found)
    eligible = trials[trials.qualified & trials["count"].gt(0)]
    _require(found == (not eligible.empty), f"{key} 交还结果与复验冲突")
    result = {
        "instance_id": key,
        "physical_steps": steps,
        "found_H": found,
        "anchor_mode": "terminal_gap",
        "k_star": None,
        "mode": None,
        "censored": bool(winner.censored),
        "outcome": winner.outcome,
        "wall_s": wall_s,
        "attempts_sha256": sha256(case / "attempts.csv.gz"),
        "choices_sha256": sha256(case / "choices.csv"),
    }
    if found:
        best = min(
            eligible.itertuples(),
            key=lambda r: (
                r.count,
                r.energy,
                r.start,
                handback.MODES.index(r.mode),
                r.strength,
            ),
        )
        _require(
            best.reason == "safe"
            and 0 < best.returned < best.steps == best.replay_steps
            and best.energy > 0
            and best.count <= max(handback.COUNTS)
            and all(
                winner[k] == getattr(best, k)
                for k in (
                    "count",
                    "mode",
                    "start",
                    "strength",
                    "digest",
                    "returned",
                    "frame",
                    "energy",
                )
            ),
            f"{key} 最短交还复验不符",
        )
        target = case / "minimal.npz"
        _require(sha256(target) == winner.trace_sha256, f"{key} 指导摘要不符")
        with np.load(target) as data:
            for field in ("trace", "commands", "present", "actions"):
                nonfinite += int((~np.isfinite(data[field])).sum())
        result.update(
            k_star=int(best.count),
            mode=best.mode,
            start=int(best.start),
            frame=int(best.frame),
            returned=int(best.returned),
            strength=float(best.strength),
            trace_sha256=winner.trace_sha256,
        )
    _require(
        math.isfinite(wall_s) and wall_s >= 0 and not nonfinite,
        f"{key} 耗时无效或 nonfinite_count={nonfinite}",
    )
    return dict(result, nonfinite_count=nonfinite)


def _refine(row, case, digest):
    # 整例原子提交。若进程在分片清单更新前退出，可直接恢复这次计费。
    if case.exists():
        saved = json.loads((case / "result.json").read_bytes())
        _require(saved["index_sha256"] == digest, f"逐例索引不符 {case}")
        expected = _case_result(row, case, saved["result"]["wall_s"])
        _require(expected == saved["result"], f"逐例结果不符 {case}")
        return expected
    start = perf_counter()
    case.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=case.parent, suffix=".tmp") as tmp:
        adapted = _adapt(row, tmp)
        supply.solve(adapted, out_root=Path(tmp))
        source = supply.folder(row["group"], Path(tmp)) / "cases" / row["instance_id"]
        result = _case_result(row, source, perf_counter() - start)
        staged = Path(tmp) / "case.tmp"
        staged.mkdir()
        for name in ("choices.csv", "attempts.csv.gz", "minimal.npz"):
            if (source / name).exists():
                os.replace(source / name, staged / name)
        (staged / "result.json").write_bytes(
            _json({"index_sha256": digest, "result": result})
        )
        os.replace(staged, case)
        return result


def _checkpoint(path, index, digest, shard, *, complete):
    saved = json.loads(path.read_bytes())
    ids = shard["instance_ids"]
    rows = saved["results"]
    _require(
        saved["index_sha256"] == digest
        and saved["shard_id"] == shard["shard_id"]
        and [r["instance_id"] for r in rows] == ids[: len(rows)]
        and (not complete or len(rows) == len(ids)),
        f"分片缺失、重复或索引不符 {path}",
    )
    for r in rows:
        key = r["instance_id"]
        case = path.parent / path.stem / key
        expected = _case_result(index["tasks"][key], case, r["wall_s"])
        _require(expected == r, f"断点结果与逐例明细不符 {path} {key}")
    return rows


def run_shard(index_path, shard_id, out_dir):
    index, digest = _read_index(index_path)
    shards = {s["shard_id"]: s for s in index["shards"]}
    _require(shard_id in shards, f"未知分片 {shard_id}")
    shard = shards[shard_id]
    path = Path(out_dir) / f"{shard_id}.json"
    rows = (
        _checkpoint(path, index, digest, shard, complete=False) if path.exists() else []
    )
    for key in shard["instance_ids"][len(rows) :]:
        rows.append(_refine(index["tasks"][key], path.parent / shard_id / key, digest))
        _atomic(
            path, _json({"index_sha256": digest, "shard_id": shard_id, "results": rows})
        )
        print(
            shard_id,
            len(rows),
            "/",
            shard["q_count"],
            key,
            rows[-1]["physical_steps"],
            flush=True,
        )
    return rows


def _collect(root, index, digest):
    paths = {}
    for path in Path(root).rglob("p1_2_*.json"):
        if path.stem.endswith(".done"):
            continue
        _require(path.stem not in paths, f"重复分片 {path}")
        paths[path.stem] = path
    expected = {s["shard_id"] for s in index["shards"]}
    _require(
        set(paths) == expected,
        f"分片缺失 {sorted(expected - paths.keys())} 多余 {sorted(paths.keys() - expected)}",
    )
    results, guidance = {}, {}
    for shard in index["shards"]:
        path = paths[shard["shard_id"]]
        for r in _checkpoint(path, index, digest, shard, complete=True):
            key = r["instance_id"]
            results[key] = r
            if r["found_H"]:
                with np.load(path.parent / path.stem / key / "minimal.npz") as data:
                    # 动作窗口 [frame, returned) 的轨迹包含交还边界状态。
                    window = slice(r["frame"], r["returned"] + 1)
                    guidance[key] = geometry.representation(
                        data["trace"][window], data["present"][window].any(0)
                    )
    _require(results.keys() == index["tasks"].keys(), "未覆盖全池")
    return results, guidance


def _owners(tasks, results):
    rows = []
    for key, task in tasks.items():
        for owner in task["owners"]:
            path = discovery.folder(
                ADS, owner["domain"], "development", owner["run"], owner["method"]
            )
            path = path / "traces" / f"{owner['attempt']:06}.pkl.gz"
            _require(sha256(path) == owner["archive"], f"归属轨迹已变化 {path}")
            rows.append(
                {
                    **{k: task[k] for k in FIELDS},
                    **owner,
                    **results[key],
                    "path": str(path),
                }
            )
    return pd.DataFrame(rows)


def _cover(pool, shapes, label):
    # 三轮 attempt 会重复，使用全局实例身份作轨迹索引。
    radii = geometry.coverage(pool.assign(attempt=pool.instance_id), shapes)
    return {
        f"{label}_cover_{radius:g}m": int((radii > radius).sum()) for radius in RADII
    }


def _summarize_pool(pool, guidance):
    domain = pool.domain.iloc[0]
    success = pool[pool.found_H]
    if len(success):
        choices = (
            pool[["instance_id", "found_H", "k_star"]]
            .rename(columns={"found_H": "found", "k_star": "count"})
            .assign(arm="minimal")
        )
        selected, cap = selection._select_one(
            domain, pool, choices, selection.MAIN_CANDIDATE, "minimal"
        )
        utility = cap["utility_F"]
    else:
        selected = pd.DataFrame(
            columns=["instance_id", "selection_rank", "marginal_gain"]
        )
        utility = 0.0
    roster = selected[["instance_id", "selection_rank", "marginal_gain"]]
    keep = pool[pool.instance_id.isin(roster.instance_id)]
    search_steps = SEARCH_STEPS * pool.run.nunique()
    refine_steps = int(pool.physical_steps.sum())
    total = search_steps + refine_steps
    h = len(success)
    stats = {
        "Q": len(pool),
        "H": h,
        "K_d_star": len(keep),
        "H_per_Q": h / len(pool),
        "search_steps": search_steps,
        "refine_steps": refine_steps,
        "total_steps": total,
        "H_per_search_step": h / search_steps,
        "H_per_refine_step": h / refine_steps,
        "H_per_total_step": h / total,
        "K_per_total_step": len(keep) / total,
        "censored": int(pool.censored.sum()),
        "utility_F": utility,
    }
    shapes = {r.instance_id: pd.read_pickle(r.path)["shape"] for r in pool.itertuples()}
    cells = [{"risk_band": b, "causal_class": c} for b, c in CELLS]
    for name, stage in (("Q", pool), ("H", success), ("K_d_star", keep)):
        counts = Counter(zip(stage.risk_band, stage.causal_class))
        for cell, row in zip(CELLS, cells, strict=True):
            row[name] = counts[cell]
        stats[name + "_cells_12"] = len(counts)
        stats[name + "_roots"] = stage.root_id.nunique()
        stats.update(_cover(stage, shapes, name))
        if name != "Q":
            stats.update(_cover(stage, guidance, name + "_guidance"))
    return stats, cells, roster


def summarize(index_path, shards_dir, out_dir):
    index, digest = _read_index(index_path)
    results, guidance = _collect(shards_dir, index, digest)
    owners = _owners(index["tasks"], results)
    summary, cells, rosters = [], [], []
    for (domain, method), pool in owners.groupby(["domain", "method"]):
        for run, part in [("pooled", pool), *pool.groupby("run")]:
            tag = {"domain": domain, "method": method, "scope_run": run}
            stats, breakdown, roster = _summarize_pool(part, guidance)
            summary.append({**tag, **stats})
            cells.extend({**tag, **c} for c in breakdown)
            rosters.append(roster.assign(**tag))
    unique = pd.DataFrame(results.values())
    billing = {
        "unique_Q": len(unique),
        "unique_H": len(guidance),
        "owners": len(owners),
        "physical_steps": int(unique.physical_steps.sum()),
        "wall_s_sum": float(unique.wall_s.sum()),
        "shared_steps_saved": int(
            owners.physical_steps.sum() - unique.physical_steps.sum()
        ),
    }
    tables = {
        "conversion_summary": pd.DataFrame(summary),
        "coverage_12cells": pd.DataFrame(cells),
        "selection_roster": pd.concat(rosters, ignore_index=True),
        "owner_results": owners,
        "unique_billing": pd.DataFrame([billing]),
    }
    for name, table in tables.items():
        _atomic(Path(out_dir) / f"{name}.csv", table.to_csv(index=False).encode())
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build-index", "run-shard", "summarize"):
        sub = commands.add_parser(name)
        sub.add_argument("--out-dir", type=Path, default=OUT)
        if name != "build-index":
            sub.add_argument("--index", type=Path, required=True)
        if name == "run-shard":
            sub.add_argument("--shard-id", required=True)
        if name == "summarize":
            sub.add_argument("--shards-dir", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("原生身份和复验断言要求开启 Python 断言")
    if args.command == "build-index":
        build_index(args.out_dir)
    elif args.command == "run-shard":
        run_shard(args.index, args.shard_id, args.out_dir)
    else:
        tables = summarize(args.index, args.shards_dir or args.out_dir, args.out_dir)
        print(tables["unique_billing"].to_string(index=False))


if __name__ == "__main__":
    main()
