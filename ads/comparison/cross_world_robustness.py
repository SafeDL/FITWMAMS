"""冻结策略在同一机制面板的四种交通世界中分别闭环执行与配对。"""

import argparse
import json
import os
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ads.common import counterfactual_world
from ads.common.randomness import PolicyRandomContext
from ads.comparison import closed_loop_acceptance as acceptance
from ads.comparison import closed_loop_acceptance_report as report
from ads.comparison import paired_mechanism as mechanism
from ads.comparison.closed_loop_supply import typed_inputs
from ads.comparison.frozen_tables import report_table
from ads.comparison.highD import safety_stream
from ads.comparison.protocol import ADS, SEED, sha256
from hierarchical_world_model.comparison.path_control import MODES

PANEL_SIZE = 1024
FINAL = "integrated_m2_final"
LEGACY = "legacy_empirical_16pair"
WORLDS = {
    FINAL: "定向共形反事实移交交通世界",
    "litsim_deterministic": "类 LitSim 确定性冲突触发移交",
    "full_autonomous": "全程自主背景交通",
    LEGACY: "冻结 16 对经验误差移交基线",
}
FORMAL_WORLDS = tuple(key for key in WORLDS if key != LEGACY)
# 仅在物理仿真器入口使用原生模式标识。
_, AUTONOMOUS, _, LITSIM, EMPIRICAL, _ = MODES
MODES_BY_WORLD = {
    "litsim_deterministic": LITSIM,
    "full_autonomous": AUTONOMOUS,
    LEGACY: EMPIRICAL,
}
CONTROLS = ("Base", "Natural-Keep-Only")
MEMORY = ("allocated_mib", "reserved_mib", "peak_allocated_mib", "peak_reserved_mib")


def names(group):
    policies = (*CONTROLS, *report.MINIMAL)
    if group == "diffusion_planner":
        return (*policies, "DP-B")
    if group in ("rounD", "inD"):
        return (*policies, "matched_keep")
    return policies


@lru_cache(maxsize=1)
def _panel(group):
    # inputs 同时安装本域的资产和已校准的冲突阈值，每个进程只驻留一套。
    with typed_inputs():
        cases, roster = mechanism.inputs(group, include_outcomes=False)
    folder = mechanism.panel.joint.PANELS[acceptance.GROUPS[group]]
    return cases, roster.root.to_dict(), sha256(folder / "execution.json")


def panel_ids(group):
    """汇总只需机制场景身份。highD 两套策略共用同一份封存名单。"""
    domain, planner = acceptance.GROUPS[group]
    if domain != "highD":
        cases, roots, digest = _panel(group)
        return tuple(cases), roots, digest

    folder = mechanism.panel.joint.PANELS[domain, planner]
    execution = folder / "execution.json"
    spec = json.loads(execution.read_text())
    seal = safety_stream.DEST / "seal.json"
    streams = safety_stream.DEST / "streams.csv"
    if sha256(seal) != spec["seal"] or sha256(streams) != json.loads(seal.read_text())["streams"]:
        raise ValueError(f"{group} 机制场景名单摘要不符")
    data = pd.read_csv(streams, dtype=str, usecols=["panel", "instance", "root"])
    panel = data[data.panel.eq("mechanism")]
    if not len(panel) == panel.instance.nunique() == panel.root.nunique() == PANEL_SIZE:
        raise ValueError(f"{group} 机制场景名单不完整")
    return tuple(panel.instance), dict(zip(panel.instance, panel.root, strict=True)), sha256(execution)


def _world(domain, world):
    if world == FINAL:
        return counterfactual_world.integrated_world(domain)
    panel = mechanism.panel
    mode = MODES_BY_WORLD[world]
    if domain == "highD":
        return nullcontext(panel.joint.high.Factory(mode, panel.threshold))
    if domain == "rounD":
        return panel.monitor(mode, panel.threshold)
    lane = panel.joint.lane
    return lane.lane_mode(
        mode, panel.threshold, lane.native, lane.hw, lane.lw, lane.vector
    )


def _straight(items, planner, agent, factory):
    panel = mechanism.panel
    for episode in panel.joint.high.evaluate(items, planner, agent, factory):
        row, _, _ = panel.high_audit.describe(episode, factory.mode)
        key = row["instance"]
        if row["policy_stream"] != panel.streams[key]:
            raise ValueError(f"{key} 直道策略随机源与机制面板不符")
        yield {
            "instance_id": key,
            **{
                k: row[k]
                for k in (
                    *report.ENDPOINTS,
                    "world_valid_prefix",
                    "progress_m",
                    "policy_stream",
                    "steps",
                    "handovers",
                )
            },
            "truncated": False,  # describe 已校验无违规时必须完成全部物理步。
            "npc_npc_collision": any(
                step["collision_pairs"][1:, 1:].any()
                for step in episode.environment.physics_diagnostics
            ),
        }


def _curved(items, domain, agent):
    panel = mechanism.panel
    lane, ring = panel.joint.lane, panel.joint.traffic
    for item in items:
        meta = item[0]
        key = meta["instance_id"]
        if domain == "rounD":
            # 解码图固定批宽 1，由 worker_policy 管理整个进程生命周期。
            world = ring.initial.run_ads([item], agent)[0]
            row = ring.evaluate(item, world, False)
            stream = PolicyRandomContext(
                "diffusion_planner",
                meta["policy_seed"],
                meta["policy_mode"],
                meta["policy_random_id"],
            )
            exited = world.exited[0]
        else:
            world = lane.execute(domain, item, panel.assets, agent)
            row = lane.original.assess_final_world(meta, world, domain)
            stream = PolicyRandomContext(agent.algorithm, SEED, "development", key)
            exited = world.exit_frames[0] >= 0
        if stream.seed != SEED or stream.mode != "development":
            raise ValueError(f"{key} 策略随机源与机制面板不符")
        yield {
            "instance_id": key,
            "policy_stream": stream.identity,
            **{
                k: row[k]
                for k in (*report.ENDPOINTS, "world_valid_prefix", "progress_m")
            },
            "steps": world.frame,
            "truncated": world.frame < 149 and not exited and not row["violation"],
            "handovers": int(world.switched[1:].sum()),
            "npc_npc_collision": any(i > 0 and j > 0 for i, j in world.collision_pairs),
        }


@dataclass(frozen=True)
class Batch:
    group: str
    policy: str
    weight: str
    world: str
    start: int
    keys: tuple
    roots: tuple
    out_root: Path
    panel_sha256: str

    @property
    def path(self):
        return self.out_root.joinpath(
            *acceptance.GROUPS[self.group],
            "closed_loop/cross_world",
            self.policy,
            self.world,
            f"{self.start:04d}.pkl.gz",
        )

    @property
    def protocol(self):
        return {
            "group": self.group,
            "policy": self.policy,
            "weight": self.weight,
            "world": self.world,
            "panel_sha256": self.panel_sha256,
            "seed": SEED,
            "purpose": "development",
            "shield": False,
        }


def _check(job, records, *, path=None):
    if (
        tuple(row["instance_id"] for row in records) != job.keys
        or tuple(row["root_id"] for row in records) != job.roots
        or any(
            row["violation"] != (row["collision"] or row["offroad"])
            or row["witness_steps"] != 0
            or any(row[k] != v for k, v in job.protocol.items())
            for row in records
        )
    ):
        raise ValueError(f"跨世界批次与冻结身份或物理结局不符 {path or job.path}")
    return records


def run_batch(job):
    cases, roots, digest = _panel(job.group)
    if digest != job.panel_sha256 or tuple(roots[k] for k in job.keys) != job.roots:
        raise ValueError(f"{job.group} 机制面板已变更")
    domain, planner = acceptance.GROUPS[job.group]
    if acceptance.worker_weights(job.group)[job.policy] != job.weight:
        raise ValueError(f"{job.group} 回测策略权重与任务不符")
    agent = acceptance.worker_policy(job.group, job.policy)
    items = [mechanism.load(domain, cases[key], roots[key]) for key in job.keys]
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with (
        threadpool_limits(limits=1, user_api="blas"),
        _world(domain, job.world) as factory,
    ):
        rows = list(
            _straight(items, planner, agent, factory)
            if domain == "highD"
            else _curved(items, domain, agent)
        )
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    sizes = (
        torch.cuda.memory_allocated(),
        torch.cuda.memory_reserved(),
        torch.cuda.max_memory_allocated(),
        torch.cuda.max_memory_reserved(),
    )
    metrics = {key: size / 2**20 for key, size in zip(MEMORY, sizes, strict=True)}
    order = {key: i for i, key in enumerate(job.keys)}
    rows.sort(key=lambda row: order[row["instance_id"]])
    for row in rows:
        row.update(
            **job.protocol,
            **metrics,
            root_id=roots[row["instance_id"]],
            witness_steps=0,
            batch_share_s=elapsed / len(rows),
        )
    _check(job, rows)
    job.path.parent.mkdir(parents=True, exist_ok=True)
    pending = job.path.with_suffix(".pending.gz")
    pd.to_pickle(rows, pending, compression={"method": "gzip", "compresslevel": 1})
    pending.replace(job.path)
    return rows


def _execute(group, policy, weight, limit, workers, out_root, *, verify=False):
    keys, roots, digest = panel_ids(group)
    keys = keys[:limit]
    width = 8 if group == "rounD" else 16
    pending, records = [], []
    for start in range(0, limit, width):
        batch = keys[start : start + width]
        ids = tuple(roots[k] for k in batch)
        for world in WORLDS:
            job = Batch(
                group, policy, weight, world, start, batch, ids, out_root, digest
            )
            if job.path.exists():
                records.extend(_check(job, pd.read_pickle(job.path)))
            elif verify:
                raise FileNotFoundError(f"缺少跨世界封存批次 {job.path}")
            else:
                pending.append(job)
    if pending:
        # 不跨策略复用进程池，以免多份策略及其解码图同时占用显存。
        with get_context("spawn").Pool(
            min(workers, len(pending)), initializer=acceptance.init_worker
        ) as pool:
            for rows in pool.imap_unordered(run_batch, pending):
                records.extend(rows)
    return records


def summarize(data, *, formal_only=False):
    """仅在同一世界内配对。三种正式世界中允许持平，任一正负反转即不一致。"""
    outcomes, effects = [], []
    worlds = FORMAL_WORLDS if formal_only else tuple(WORLDS)
    for group, records in data.groupby("group", sort=not formal_only):
        domain, planner = acceptance.GROUPS[group]
        identities = records[
            ["root_id", "instance_id", "policy_stream"]
        ].drop_duplicates()
        if (
            identities.isna().any().any()
            or not identities.nunique().eq(len(identities)).all()
            or set(records.world) != set(worlds)
            or records.duplicated(["world", "policy", "instance_id"]).any()
            or len(records) != len(identities) * len(worlds) * records.policy.nunique()
            or not records.groupby("policy").weight.nunique().eq(1).all()
        ):
            raise ValueError(f"{group} 跨世界场景、权重或策略随机源未对齐")
        for world, frame in records.groupby("world"):
            labels = {
                "group": group,
                "domain": domain,
                "planner": planner,
                "world": world,
                "world_name": WORLDS[world],
            }
            policies = {
                key: rows.set_index("root_id", verify_integrity=True).sort_index()
                for key, rows in frame.groupby("policy")
            }
            for name, candidate in policies.items():
                tag = {**labels, "policy": name}
                outcomes.append(
                    {
                        **tag,
                        "weight": candidate.weight.iloc[0],
                        **report.outcome(candidate),
                        "handovers": candidate.handovers.sum(),
                        **{field: candidate[field].max() for field in MEMORY},
                    }
                )
                if name == "Base" or (formal_only and name in CONTROLS):
                    continue
                for ref in CONTROLS:
                    if ref not in policies or name == ref:
                        continue
                    for endpoint in report.ENDPOINTS:
                        stats = report.paired_effect(policies[ref], candidate, endpoint)
                        effects.append({**tag, "control": ref, **stats})
    pairs = pd.DataFrame(effects)
    keys = ["group", "policy", "control", "endpoint"]
    formal = pairs[pairs.world.isin(FORMAL_WORLDS)]
    ranges = formal.groupby(keys).difference.agg(["min", "max", "count"])
    complete = ranges["count"].eq(len(FORMAL_WORLDS))
    ranges["consistent_formal_worlds"] = complete & (
        ranges["max"].le(0) | ranges["min"].ge(0)
    )
    ranges["benefit_formal_worlds"] = complete & ranges["max"].lt(0)
    flags = ranges[["consistent_formal_worlds", "benefit_formal_worlds"]]
    return pd.DataFrame(outcomes), pairs.join(flags, on=keys, validate="m:1")


def run(*, limit=None, out_root=ADS, group=None, policies=None, workers=None, verify=False):
    if limit is not None or policies or group:
        acceptance.require_external(out_root)
    if workers is None:
        workers = 1 if limit is not None else 12
    if limit is not None and not policies:
        policies = ("Base", acceptance.OFFLINE)
    limit = PANEL_SIZE if limit is None else limit
    if workers < 1 or not 1 <= limit <= PANEL_SIZE:
        raise ValueError("进程数须为正，场景数必须在 1 至 1024 之间")
    os.environ["OMP_NUM_THREADS"] = "1"
    out_root = Path(out_root)
    records = []
    for key in [group] if group else acceptance.GROUPS:
        selected = policies or names(key)
        if not (
            "Base" in selected
            and 2 <= len(selected) == len(set(selected))
            and set(selected) <= set(names(key))
        ):
            raise ValueError(f"{key} 须选基准与至少一套可用对比策略")
        weights = acceptance.weights(key, required=() if verify else selected)
        for name in selected:
            rows = _execute(key, name, weights[name], limit, workers, out_root, verify=verify)
            if len(rows) != len(WORLDS) * limit:
                raise ValueError(f"{key} {name} 机制面板不完整")
            records.extend(rows)
            print(key, name, len(rows), "批次已核对" if verify else "场景执行完成", flush=True)
    outcomes, effects = summarize(pd.DataFrame(records))
    dest = out_root / "dataset_comparison/closed_loop"
    report_table(dest / "cross_world_outcomes.csv", outcomes, verify=verify)
    report_table(dest / "cross_world_paired_effects.csv", effects, verify=verify)
    return outcomes, effects


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=acceptance.GROUPS)
    parser.add_argument("--policies", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--out-root", type=Path, default=ADS)
    parser.add_argument("--verify", action="store_true", help="只读复算，缺少封存批次时停止")
    run(**vars(parser.parse_args()))
