"""复用已封存基线分片，在 5,000+5,000 核心层评测 7 套新权重及 1,024×3 正式世界回测 5 套主权重。"""

import argparse
import json
import os
from functools import lru_cache, partial
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ads.common import counterfactual_world as traffic
from ads.comparison import acceptance as panel
from ads.comparison import closed_loop_acceptance as stage_acceptance
from ads.comparison import closed_loop_acceptance_report as stage_report
from ads.comparison import closed_loop_supply as supply
from ads.comparison import cross_world_robustness as cross
from ads.comparison import natural_repair_selection as selection
from ads.comparison import natural_repair_training as training
from ads.comparison.frozen_tables import report_table
from ads.comparison.protocol import ADS, SEED, sha256

CORE_N = panel.intake.CORE


def new_weights(group, out_root=ADS, *, include_controls=True):
    result = {}
    root = training.train_dir(group, out_root)
    for name, _ in selection.TARGETS[group]:
        if not include_controls and name != selection.MAIN_CANDIDATE:
            continue
        receipt_path = root / name / "receipt.json"
        if not receipt_path.exists():
            raise FileNotFoundError(f"缺少已签发训练回执: {receipt_path}")
        receipt = json.loads(receipt_path.read_text())
        weight_path = root / name / "weights.pth"
        assert receipt["weight"] == sha256(weight_path)
        assert receipt["all_finite"] is True
        result[name] = receipt["weight"]
    return result


@lru_cache(None)
def _core_registry(domain):
    with supply.typed_inputs():
        data = panel.inputs(domain, CORE_N)
    paired = data.loc[data.paired].reset_index(drop=True)
    assert paired.groupby("prior").size().to_dict() == {
        "tail": CORE_N,
        "natural": CORE_N,
    }
    assert paired.instance_id.is_unique and paired.root_id.is_unique
    return paired


@lru_cache(None)
def _worker_new_policy(group, name, out_root):
    with supply.typed_inputs():
        agent = training.load_policy(group, name, out_root=out_root)
    if group == "rounD":
        graph = traffic.flow_decoder_graph(group, agent)
        graph.__enter__()
        Finalize(None, graph.__exit__, args=(None, None, None), exitpriority=10)
    return agent


def core_tasks(group, out_root=ADS, *, include_controls=True):
    domain, planner = supply.GROUPS[group]
    root = Path(out_root) / domain / planner / "closed_loop/natural_repair/acceptance"
    sealed = new_weights(group, out_root, include_controls=include_controls)
    batches = list(stage_acceptance.input_batches(domain, _core_registry(domain)))
    for name, weight in sealed.items():
        for source, digest, records in batches:
            dest = root / name / source.parent.name / source.name
            yield stage_acceptance.Job(
                group,
                name,
                weight,
                source,
                digest,
                dest,
                records,
                stage_report.CORE_WORLD,
            )


def _eval_core_job(job, out_root=ADS):
    if job.dest.exists():
        stage_acceptance.read_batch(job)
        return
    assert sha256(job.source) == job.digest
    domain = supply.GROUPS[job.group][0]
    with supply.typed_inputs(), traffic.integrated_world(domain) as factory:
        executor = stage_acceptance.Executor.__new__(stage_acceptance.Executor)
        executor.domain = domain
        executor.agents = {
            job.name: _worker_new_policy(job.group, job.name, str(out_root))
        }
        executor.obs = executor.assets = None
        if domain in ("exiD", "inD"):
            original = panel.power.original
            world = (
                original.highway_base.WORLD if domain == "exiD" else original.data.WORLD
            )
            executor.obs = original.data.Observations(domain, world)
            executor.assets = original.world_assets(executor.obs)
        executor.factory = factory
        items = pd.read_pickle(job.source)[1]
        ids = [
            it.instance_hash if domain == "highD" else it[0]["instance_id"]
            for it in items
        ]
        assert ids == [r["instance_id"] for r in job.records]
        rows = stage_acceptance._run(job, executor, items)
    job.dest.parent.mkdir(parents=True, exist_ok=True)
    pending = job.dest.with_suffix(".pending.gz")
    pd.to_pickle((job.header(), rows), pending)
    pending.replace(job.dest)


def _extra_contrasts(names):
    for ref, cand in (
        ("fixed_k1_natural", "minimal_k_star_natural"),
        ("full_teacher_natural", "minimal_k_star_natural"),
    ):
        if ref in names and cand in names:
            yield "natural_single_factor", ref, cand
    for cand in (
        "minimal_k_star_natural",
        "fixed_k1_natural",
        "full_teacher_natural",
    ):
        if cand not in names:
            continue
        for ref in (
            *stage_report.CONTROLS,
            "DP-B",
            "adaptive_full_teacher",
            "adaptive_fixed_k1",
            "adaptive_fixed_k4",
            "adaptive_minimal_k_star",
            "offline_submodular_minimal_k_star",
        ):
            if ref in names and ref != cand:
                kind = (
                    "natural_primary" if ref in stage_report.CONTROLS else "vs_stage10"
                )
                yield kind, ref, cand


def summarize_acceptance(out_root=ADS, *, verify=False):
    outcomes, pair_tables, strata_tables = [], [], []
    for group, (domain, planner) in supply.GROUPS.items():
        data = stage_report.read(
            group, out_root, core_weights=new_weights(group, out_root)
        )
        tag = {"group": group, "domain": domain, "planner": planner}
        for (prior, name), rows in data.groupby(["prior", "policy"]):
            outcomes.append(
                {**tag, "prior": prior, "policy": name, **stage_report.outcome(rows)}
            )

        for prior, policies in stage_report.paired_policies(data):
            masks = list(stage_report.strata(policies["Base"]))
            for contrast, ref, cand in _extra_contrasts(policies):
                ctag = {
                    "prior": prior,
                    "contrast": contrast,
                    "control": ref,
                    "policy": cand,
                    **tag,
                }
                left, right = policies[ref], policies[cand]
                for endpoint in stage_report.ENDPOINTS:
                    row = stage_report.paired_effect(left, right, endpoint)
                    passed = stage_report.primary_pass(prior, endpoint, row)
                    pair_tables.append({**ctag, **row, "primary_pass": passed})
                if cand == selection.MAIN_CANDIDATE and ref == "Base":
                    for kind, band, interaction, mask in masks:
                        for endpoint in stage_report.ENDPOINTS:
                            strata_tables.append(
                                {
                                    **ctag,
                                    "stratum_type": kind,
                                    "anchor_policy": "Base",
                                    "risk_band": band,
                                    "causal_class": interaction,
                                    **stage_report.paired_effect(
                                        left[mask], right[mask], endpoint
                                    ),
                                }
                            )

    dest = Path(out_root) / "dataset_comparison/closed_loop"
    tables = {
        "outcomes": pd.DataFrame(outcomes),
        "paired_effects": pd.DataFrame(pair_tables),
        "risk_causal_strata": pd.DataFrame(strata_tables),
    }
    for name, table in tables.items():
        report_table(dest / f"natural_repair_acceptance_{name}.csv", table, verify=verify)
    return tables


def run_acceptance(groups=None, *, workers=12, out_root=ADS):
    os.environ["OMP_NUM_THREADS"] = "1"
    for group in groups or tuple(supply.GROUPS):
        todo = [
            job
            for job in core_tasks(group, out_root, include_controls=True)
            if not job.dest.exists()
        ]
        if todo:
            with get_context("spawn").Pool(
                min(workers, len(todo)), initializer=stage_acceptance.init_worker
            ) as pool:
                pool.map(partial(_eval_core_job, out_root=out_root), todo, chunksize=1)
    if groups is None:
        return summarize_acceptance(out_root)
    return None


def _cw_path(out_root, group, policy, world, start):
    return (
        Path(out_root)
        .joinpath(*supply.GROUPS[group])
        .joinpath(
            "closed_loop/natural_repair/cross_world",
            policy,
            world,
            f"{start:04d}.pkl.gz",
        )
    )


def _run_cw_batch(args):
    group, policy, weight, world, start, keys, roots, out_root, digest = args
    dest = _cw_path(out_root, group, policy, world, start)
    protocol = {
        "group": group,
        "policy": policy,
        "weight": weight,
        "world": world,
        "panel_sha256": digest,
        "seed": SEED,
        "purpose": "development",
        "shield": False,
    }
    if dest.exists():
        rows = pd.read_pickle(dest)
        assert tuple(r["instance_id"] for r in rows) == keys
        return rows
    cases, root_map, panel_sha = cross._panel(group)
    assert panel_sha == digest and tuple(root_map[k] for k in keys) == roots
    domain, planner = supply.GROUPS[group]
    agent = _worker_new_policy(group, policy, str(out_root))
    items = [cross.mechanism.load(domain, cases[k], root_map[k]) for k in keys]
    torch.cuda.reset_peak_memory_stats()
    begin = perf_counter()
    with (
        threadpool_limits(limits=1, user_api="blas"),
        cross._world(domain, world) as factory,
    ):
        rows = list(
            cross._straight(items, planner, agent, factory)
            if domain == "highD"
            else cross._curved(items, domain, agent)
        )
    torch.cuda.synchronize()
    elapsed = perf_counter() - begin
    sizes = (
        torch.cuda.memory_allocated(),
        torch.cuda.memory_reserved(),
        torch.cuda.max_memory_allocated(),
        torch.cuda.max_memory_reserved(),
    )
    memory = dict(zip(cross.MEMORY, (s / 2**20 for s in sizes), strict=True))
    order = {k: i for i, k in enumerate(keys)}
    rows.sort(key=lambda r: order[r["instance_id"]])
    for row in rows:
        row.update(
            **protocol,
            **memory,
            root_id=root_map[row["instance_id"]],
            witness_steps=0,
            batch_share_s=elapsed / len(rows),
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_suffix(".pending.gz")
    pd.to_pickle(rows, pending, compression={"method": "gzip", "compresslevel": 1})
    pending.replace(dest)
    return rows


def read_cross_world(out_root=ADS, *, include_controls=False, limit=cross.PANEL_SIZE):
    """核对冻结权重与场景身份，保留三种正式环境的逐例结果。"""
    rows = []
    for group in supply.GROUPS:
        keys, roots, digest = cross.panel_ids(group)
        keys = keys[:limit]
        width = 8 if group == "rounD" else 16
        stage_weights = stage_acceptance.baseline_weights(group)
        weights = {k: stage_weights[k] for k in cross.CONTROLS}
        weights.update(new_weights(group, out_root, include_controls=include_controls))
        for start in range(0, limit, width):
            batch = keys[start : start + width]
            ids = tuple(roots[k] for k in batch)
            for world in cross.FORMAL_WORLDS:
                for name, weight in weights.items():
                    job = cross.Batch(
                        group, name, weight, world, start, batch, ids, ADS, digest
                    )
                    path = (
                        job.path
                        if name in cross.CONTROLS
                        else _cw_path(out_root, group, name, world, start)
                    )
                    rows.extend(cross._check(job, pd.read_pickle(path), path=path))
    return pd.DataFrame(rows)


def summarize_cross_world(
    out_root=ADS, *, include_controls=False, limit=cross.PANEL_SIZE, verify=False
):
    rows = read_cross_world(out_root, include_controls=include_controls, limit=limit)
    out_df, eff_df = cross.summarize(rows, formal_only=True)
    dest = Path(out_root) / "dataset_comparison/closed_loop"
    report_table(dest / "natural_repair_cross_world_outcomes.csv", out_df, verify=verify)
    report_table(dest / "natural_repair_cross_world_paired_effects.csv", eff_df, verify=verify)
    return out_df, eff_df


def run_cross_world(
    groups=None,
    *,
    include_controls=False,
    limit=cross.PANEL_SIZE,
    workers=12,
    out_root=ADS,
):
    os.environ["OMP_NUM_THREADS"] = "1"
    for group in groups or tuple(supply.GROUPS):
        cases, roots, digest = cross._panel(group)
        keys = tuple(cases)[:limit]
        width = 8 if group == "rounD" else 16
        weights = new_weights(group, out_root, include_controls=include_controls)
        pending = []
        for name, weight in weights.items():
            for start in range(0, limit, width):
                batch = keys[start : start + width]
                ids = tuple(roots[k] for k in batch)
                for world in cross.FORMAL_WORLDS:
                    dest = _cw_path(out_root, group, name, world, start)
                    if not dest.exists():
                        pending.append(
                            (
                                group,
                                name,
                                weight,
                                world,
                                start,
                                batch,
                                ids,
                                str(out_root),
                                digest,
                            )
                        )
        if pending:
            with get_context("spawn").Pool(
                min(workers, len(pending)), initializer=stage_acceptance.init_worker
            ) as pool:
                pool.map(_run_cw_batch, pending, chunksize=1)
    if groups is None:
        return summarize_cross_world(
            out_root, include_controls=include_controls, limit=limit
        )
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    acc = sub.add_parser("acceptance", help="核心层 5,000+5,000 评测 7 套新权重")
    acc.add_argument("--group", choices=tuple(supply.GROUPS))
    acc.add_argument("--workers", type=int, default=12)
    acc.add_argument("--out-root", type=Path, default=ADS)

    cw = sub.add_parser("cross_world", help="1,024×3 正式交通世界回测 5 套主权重")
    cw.add_argument("--group", choices=tuple(supply.GROUPS))
    cw.add_argument("--include-controls", action="store_true")
    cw.add_argument("--limit", type=int, default=cross.PANEL_SIZE)
    cw.add_argument("--workers", type=int, default=12)
    cw.add_argument("--out-root", type=Path, default=ADS)
    for command in (acc, cw):
        mode = command.add_mutually_exclusive_group()
        mode.add_argument("--summarize-only", action="store_true")
        mode.add_argument("--verify", action="store_true", help="只读复算并核对封存表，跳过仿真")

    args = parser.parse_args()
    if args.command == "acceptance":
        if args.summarize_only or args.verify:
            summarize_acceptance(args.out_root, verify=args.verify)
        else:
            run_acceptance(
                [args.group] if args.group else None,
                workers=args.workers,
                out_root=args.out_root,
            )
    else:
        if args.summarize_only or args.verify:
            summarize_cross_world(
                args.out_root, include_controls=args.include_controls, limit=args.limit, verify=args.verify
            )
        else:
            run_cross_world(
                [args.group] if args.group else None,
                include_controls=args.include_controls,
                limit=args.limit,
                workers=args.workers,
                out_root=args.out_root,
            )


if __name__ == "__main__":
    main()
