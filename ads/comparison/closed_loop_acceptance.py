"""在冻结独立测试集上以逐步耦合反事实移交重跑无护盾配对验收。"""

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache, partial
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ads.common import counterfactual_world as traffic
from ads.comparison import acceptance as panel
from ads.comparison import acceptance_execution as native
from ads.comparison import closed_loop_supply as supply
from ads.comparison import closed_loop_training as training
from ads.comparison import handback_models as models
from ads.comparison.protocol import ADS, DOMAINS, SEED, TABLES, sha256

GROUPS = training.GROUPS
N = 7500
OFFLINE = "offline_submodular_minimal_k_star"
WORLD = "M2-Final"
PURPOSE = "final_test"
# 既有保持对照与限幅制动方案的独立核对值。基准由各域训练协议给出。
NATURAL_SHA256 = {
    "carl": "004e959d816a6e49f5107539abde4cbc49b64aaa85fecd719d25f5cd4ebe8524",
    "diffusion_planner": "fb3119236d4dbf58c3b249078ff69febe33144e275633bdaa7abbb58da970a90",
    "exiD": "d296890cf2e6fd8850d8d44e3d2040071b6acc9d78d32a717d1875ce2d538df9",
    "inD": "255145dc730cd8d0df0cbb249609d8161a041f963c644f73be505d2b1912545d",
    "rounD": "c2fc82df949418fcbb4542b272c21e208bd9f267c05dde02a111134c54fcd5ac",
}
BRAKING_SHA256 = "5f7fc9c8f48bd88b921b53349fc43386b587266253fca4927b92b6885db0385c"


def require_external(out_root):
    if out_root is None or Path(out_root).resolve().is_relative_to(supply.REPOSITORY):
        raise ValueError("冒烟验证必须指定仓库外的输出目录")


def names(group):
    extra = ()
    if group == "diffusion_planner":
        extra = (models.B,)
    elif group in training.MATCHED_GROUPS:
        extra = (training.MATCHED,)
    return (*models.CONTROLS, *training.CANDIDATES, *extra)


def baseline_weights(group):
    domain, planner = GROUPS[group]
    root = training.training(group)
    spec = json.loads((root / "protocol.json").read_text())
    assert (spec["domain"], spec["planner"], spec["group"]) == (domain, planner, group)
    assert spec["master"] == SEED and spec["world"] == WORLD and not spec["shield"]
    released = native.weights(domain, planner)
    result = {name: released[name] for name in models.CONTROLS}
    assert result["Base"] == spec["base_sha256"]
    assert result["Natural-Keep-Only"] == NATURAL_SHA256[group]
    if group == "diffusion_planner":
        result[models.B] = released[native.ARMS[-1]]
        assert result[models.B] == BRAKING_SHA256
    return result


def weights(group, *, required=None):
    """默认校验全部模型文件。仅复算分片时传空元组，执行时指定所需策略。"""
    if required is None:
        required = names(group)
    result = baseline_weights(group)
    domain, _ = GROUPS[group]
    root = training.training(group)
    summary = pd.read_csv(
        TABLES / "closed_loop/training_summary.csv",
        dtype={"group": str, "candidate": str, "weight_sha256": str},
    )
    expected = summary[summary.group.eq(group)].set_index(
        "candidate", verify_integrity=True
    )
    assert set(expected.index) == set(training.CANDIDATES)
    for name in names(group):
        if name in result:
            continue
        dest = root / name
        receipt = json.loads((dest / "receipt.json").read_text())
        path = dest / "weights.pth"
        if name not in required and name in training.CANDIDATES and not path.exists():
            if (
                path.is_symlink()
                or receipt["shield"]
                or receipt["protocol"] != sha256(root / "protocol.json")
                or receipt["selected"] != 32
                or expected.at[name, "selected"] != 32
                or receipt["weight"] != expected.at[name, "weight_sha256"]
            ):
                raise ValueError(f"固定 32 例对照的训练回执与冻结记录不符: {dest}")
        elif not training.fit.complete(dest):
            raise ValueError(f"缺少完整权重回执: {dest}")
        assert receipt["group"] == group and receipt["candidate"] == name
        assert receipt["updates"] == training.UPDATES[domain] and receipt["all_finite"]
        digest = receipt["weight_sha256"]
        assert receipt["weight"] == digest
        if name == training.MATCHED:
            assert receipt["correction_samples"] == receipt["selected"] == 0
            assert digest not in {*summary.weight_sha256, result["Base"]}
        else:
            assert expected.at[name, "weight_sha256"] == digest
        result[name] = digest
    return result


def policy(group, name):
    if name not in weights(group, required=(name,)):
        raise ValueError(f"未登记策略 {group} {name}")
    if name in (*models.CONTROLS, models.B):
        return models.policy(group, name)
    domain, planner = GROUPS[group]
    path = training.training(group) / name / "weights.pth"
    if domain == "highD":
        return training.high.policy(planner, path)
    if domain == "exiD":
        return training.exid.search.CaRLLanelet("cuda", checkpoint=path)
    return training.TRAINERS[domain].policy(path)


def init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    threadpool_limits(limits=1, user_api="blas")


@lru_cache(None)
def worker_weights(group):
    """核对父进程任务中的摘要。权重与解码图均在该进程内保持不变。"""
    return weights(group, required=())


@lru_cache(None)
def worker_policy(group, name):
    with supply.typed_inputs():
        agent = policy(group, name)
    if group == "rounD":
        graph = traffic.flow_decoder_graph(group, agent)
        graph.__enter__()
        Finalize(None, graph.__exit__, args=(None, None, None), exitpriority=10)
    return agent


@lru_cache(None)
def registry(domain):
    with supply.typed_inputs():
        data = panel.inputs(domain, N)
    paired = data.loc[data.paired].reset_index(drop=True)
    assert paired.groupby("prior").size().to_dict() == {"tail": N, "natural": N}
    assert paired.instance_id.is_unique and paired.root_id.is_unique
    return paired


def _attempts(folder):
    path = folder / "attempts.csv.gz"
    receipt = json.loads((folder / "receipt.json").read_text())
    assert sha256(path) == receipt[path.name]
    # 拒绝准入的尝试也纳入排查，保留当时已有的全部身份。
    fields = (*supply.IDENTITIES, "reference_sha256", "policy_random_id")
    return supply.read_csv(path, usecols=lambda k: k in fields)


def _sources(domain):
    study = supply.discovery
    if domain in study.DOMAINS:
        for run in range(study.ROUNDS):
            for method in study.METHODS:
                folder = study.folder(ADS, domain, "development", run, method)
                yield "development", domain, run, method, _attempts(folder)
    if domain == "exiD":
        dev = supply.read_csv(ADS / "exiD/challenge/selection.csv")
        assert len(dev) == dev.instance.nunique() == 448
        yield "pilot_development", domain, 0, "selection", dev
        cases = supply.read_csv(
            ADS / "exiD/carl/closed_loop/handback/choices.csv.gz",
            usecols=lambda k: k in supply.IDENTITIES,
        ).drop_duplicates()
        assert len(cases) == cases.instance_id.nunique() == 4477
        yield "pilot_failures", domain, 0, "handback", cases
    for group, (d, planner) in GROUPS.items():
        if d != domain:
            continue
        for run in range(supply.ROUNDS):
            path = supply.folder(group) / "discovery" / str(run)
            yield "supply", group, run, "adaptive_default", _attempts(path)
        with supply.typed_inputs():
            if domain == "highD":
                _, ids, files = training._high_retention(planner)
            else:
                reader = {
                    "exiD": training._exid_retention,
                    "inD": training._urban_retention,
                    "rounD": training._ring_retention,
                }[domain]
                _, ids, files = reader()
        protocol = training.training(group) / "protocol.json"
        frozen = json.loads(protocol.read_text())["retention_source"]
        assert frozen["files"] == {str(f): sha256(f) for f in files}
        assert (
            frozen["identity_sha256"]
            == hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
        )
        yield (
            "retention",
            group,
            0,
            "natural_keep",
            pd.DataFrame({"instance_id": sorted(ids)}),
        )


def _identities(data):
    ids = supply.identities(data)
    for field in ("reference_sha256", "policy_random_id"):
        if field in data:
            ids.update(data[field].dropna())
    return ids


def isolation(out_root):
    rows = []
    for domain in DOMAINS:
        panel_data = registry(domain)
        held = {p: _identities(x) for p, x in panel_data.groupby("prior")}
        assert held["tail"].isdisjoint(held["natural"])
        for source, group, run, method, data in _sources(domain):
            ids = _identities(data)
            assert ids
            for prior, reserved in held.items():
                rows.append(
                    {
                        "domain": domain,
                        "group": group,
                        "prior": prior,
                        "source": source,
                        "run": run,
                        "method": method,
                        "records": len(data),
                        "identities": len(ids),
                        "test_seeds": N,
                        "overlap": len(ids & reserved),
                    }
                )
    table = pd.DataFrame(rows)
    assert table.source.value_counts().to_dict() == {
        "development": 84,
        "supply": 30,
        "retention": 10,
        "pilot_development": 2,
        "pilot_failures": 2,
    }
    dest = Path(out_root) / "dataset_comparison/closed_loop/acceptance_isolation.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest, index=False)
    if table.overlap.any():
        raise ValueError(f"独立验收与开发或训练流重叠，见 {dest}")
    return table


@dataclass(frozen=True)
class Job:
    group: str
    name: str
    weight: str
    source: Path
    digest: str
    dest: Path
    records: tuple
    world: str = WORLD

    def header(self):
        return {
            "group": self.group,
            "policy": self.name,
            "weight": self.weight,
            "master": SEED,
            "purpose": PURPOSE,
            "shield": False,
            "world": self.world,
            "input_sha256": self.digest,
            "layer": self.source.parent.name,
            "batch": int(self.source.name.split(".")[0]),
        }


def input_batches(domain, roster):
    for layer, part in roster.groupby("layer", sort=False):
        folder = panel.intake.folder(domain) / layer
        costs = pd.read_csv(folder / "cost.csv", dtype={"sha256": str}).set_index(
            "batch", verify_integrity=True
        )
        for index, x in part.groupby("batch", sort=False):
            source = folder / f"{index:03d}.pkl.gz"
            assert len(x) == costs.at[index, "admitted"]
            fields = ("instance_id", "root_id", "risk", "layer", "prior")
            yield source, costs.at[index, "sha256"], tuple(x[list(fields)].to_dict("records"))


def tasks(group, out_root, selected=None):
    domain, planner = GROUPS[group]
    root = Path(out_root) / domain / planner / "closed_loop/acceptance"
    sealed = weights(group, required=selected or names(group))
    batches = list(input_batches(domain, registry(domain)))
    for name in selected or names(group):
        for source, digest, records in batches:
            dest = root / name / source.parent.name / source.name
            yield Job(group, name, sealed[name], source, digest, dest, records)


def _validate(job, rows):
    for record, row in zip(job.records, rows, strict=True):
        assert all(key in row for key in (*METRICS, "batch_share_s", "risk_band_raw"))
        assert all(row[key] == value for key, value in record.items())
        assert row["weight"] == job.weight and row["policy"] == job.name
        assert row["violation"] == (row["collision"] or row["offroad"])
        assert 0 < row["steps"] <= 149 and np.isfinite(row["progress_m"])
        assert row["witness_steps"] == 0 and row["policy_stream"]
        assert (row["risk_band"], row["causal_class"]) in traffic.CELLS
        assert 0 <= row["cf_triggers"] <= row["handover_count"]
        assert np.isfinite(row["batch_share_s"]) and row["batch_share_s"] >= 0


def read_batch(job):
    if sha256(job.source) != job.digest:
        raise AssertionError(f"验收输入摘要不符 {job.source}")
    return read_result(job)


def read_result(job):
    header, rows = pd.read_pickle(job.dest)
    if header != job.header():
        raise ValueError(f"批次世界、输入或策略身份不符 {job.dest}")
    _validate(job, rows)
    return rows


def _signals(domain, row, controller, commands):
    values = traffic.extract_causal_signals(
        domain,
        {"commands": commands},
        controller,
        terminal_frame=row["steps"],
        collision=row["collision"],
        offroad=row["offroad"],
    )
    del values["events"]
    if domain == "highD":
        assert row["handovers"] == values["handover_count"]
    row.update(values)
    return row


class Executor(native.Executor):
    def __init__(self, group, name):
        self.domain = GROUPS[group][0]
        self.agents = {name: worker_policy(group, name)}
        self.obs = self.assets = None
        if self.domain in ("exiD", "inD"):
            original = panel.power.original
            world = (
                original.highway_base.WORLD
                if self.domain == "exiD"
                else original.data.WORLD
            )
            self.obs = original.data.Observations(self.domain, world)
            self.assets = original.world_assets(self.obs)

    def capture(self, batch, name):
        """只在原生结局计算时读取同次仿真的前缀，绝不发起在线复验。"""
        if self.domain == "highD":
            original = native.straight

            def observe(ep, factory, verify):
                row = original(ep, factory, verify)
                env = ep.environment
                return _signals(
                    self.domain, row, env.world.controller, env.physics_controls
                )

            hook = patch.object(native, "straight", observe)
        else:
            original = native.curve

            def observe(domain, item, world, agent, assets, verify):
                row = original(domain, item, world, agent, assets, verify)
                return _signals(domain, row, world, world.commands[: world.frame])

            hook = patch.object(native, "curve", observe)
        with hook:
            return list(self.rollouts(batch, name, quota=set()))


@lru_cache(None)
def engine(group, name):
    return Executor(group, name)


METRICS = (
    "policy_stream",
    "world_valid_prefix",
    "truncated",
    "violation",
    "collision",
    "offroad",
    "stall",
    "clear",
    "missing",
    "end_risk",
    "progress_m",
    "steps",
    "min_ttc",
    "handover_count",
    "cf_triggers",
    "t_breach",
    "max_hop",
    "has_cascade",
    "max_e_soc",
    "has_social_evidence",
    "causal_class",
    "npc_npc_collision",
    "witness_steps",
)


def _run(job, executor, items):
    domain = executor.domain
    width = 1 if domain == "rounD" else panel.WIDTH
    rows = []
    for offset in range(0, len(items), width):
        records = job.records[offset : offset + width]
        batch = [
            panel.intake.controls.decode(domain, it, executor.obs)
            for it in items[offset : offset + width]
        ]
        start = perf_counter()
        observed = executor.capture(batch, job.name)
        elapsed = perf_counter() - start
        by_id = {r["instance"]: r for r in observed}
        assert len(by_id) == len(records) == len(observed)
        for record in records:
            result = by_id[record["instance_id"]]
            rows.append(
                {
                    **record,
                    "policy": job.name,
                    "weight": job.weight,
                    **traffic.classify_risk_band(domain, record["risk"]),
                    **{key: result[key] for key in METRICS},
                    "batch_share_s": elapsed / len(records),
                }
            )
    _validate(job, rows)
    return rows


def evaluate(job, *, replay=False):
    if job.dest.exists():
        read_batch(job)
        return
    assert sha256(job.source) == job.digest
    assert native.MODE == PURPOSE and job.weight == worker_weights(job.group)[job.name]
    domain = GROUPS[job.group][0]
    with supply.typed_inputs(), traffic.integrated_world(domain) as factory:
        executor = engine(job.group, job.name)
        executor.factory = factory
        items = pd.read_pickle(job.source)[1]
        ids = [
            it.instance_hash if domain == "highD" else it[0]["instance_id"]
            for it in items
        ]
        assert ids == [r["instance_id"] for r in job.records]
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        rows = _run(job, executor, items)
        duration = perf_counter() - start
        allocated = torch.cuda.memory_allocated()
        if replay:
            repeated = _run(job, executor, pd.read_pickle(job.source)[1])
            for left, right in zip(rows, repeated, strict=True):
                assert all(left[k] == right[k] for k in METRICS), left["instance_id"]
            assert sum(r["handover_count"] for r in rows) > 0
    job.dest.parent.mkdir(parents=True, exist_ok=True)
    pending = job.dest.with_suffix(".pending.gz")
    pd.to_pickle((job.header(), rows), pending)
    pending.replace(job.dest)
    print(
        {
            "group": job.group,
            "policy": job.name,
            "layer": job.source.parent.name,
            "batch": job.source.name,
            "scenes": len(rows),
            "seconds": duration,
            "pid": os.getpid(),
            "handovers": sum(r["handover_count"] for r in rows),
            "replay": replay,
            "allocated_mib": allocated / 2**20,
            "final_mib": torch.cuda.memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        },
        flush=True,
    )


def run(groups, out_root, workers, smoke):
    if smoke:
        require_external(out_root)
    if workers < 1:
        raise ValueError("工作进程数必须为正")
    os.environ["OMP_NUM_THREADS"] = "1"
    isolation(out_root)
    assert sum(len(names(g)) for g in GROUPS) == 38
    for group in groups:
        selected = ("Base", OFFLINE) if smoke else names(group)
        jobs = list(tasks(group, out_root, selected))
        # 进程池仅持有一种策略，限制环岛解码图和权重的显存占用。
        for name in selected:
            todo = []
            for job in jobs:
                if job.name != name or (
                    smoke
                    and (
                        job.source.parent.name != "tail"
                        or job.source.name != "000.pkl.gz"
                    )
                ):
                    continue
                if job.dest.exists():
                    read_batch(job)
                else:
                    todo.append(job)
            if todo:
                with get_context("spawn").Pool(
                    min(workers, len(todo)), initializer=init_worker
                ) as pool:
                    pool.map(partial(evaluate, replay=smoke), todo, chunksize=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "formal"), default="formal")
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out-root", type=Path, default=ADS)
    args = parser.parse_args()
    run(
        [args.group] if args.group else GROUPS,
        args.out_root,
        args.workers,
        args.stage == "smoke",
    )


if __name__ == "__main__":
    main()
