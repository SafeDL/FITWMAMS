"""逐步耦合反事实交通世界中的独立供材、交还复验与离线选材。"""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from functools import lru_cache, partial
from math import fsum, log1p
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ads.common import counterfactual_world as traffic
from ads.common import evaluation, handback, handback_lqr
from ads.common.randomness import PolicyRandomContext
from ads.comparison import (
    acceptance,
    handback_supply,
    matching_policy,
    matching_search,
    quota_scale,
)
from ads.comparison import closed_loop_discovery as discovery
from ads.comparison import closed_loop_discovery_report as report
from ads.comparison import discovery_trial as trial
from ads.comparison.closed_loop_discovery import identities
from ads.comparison.curved_intake import lane, ring
from ads.comparison.protocol import ADS, SEED, freeze, seed, sha256
from ads.failure_search import submodular_coverage
from ads.failure_search.submodular_coverage import (
    RADII,
    SubmodularCoverage,
    offline_submodular_select,
)

GROUPS = matching_search.GROUPS
ROUNDS = 3
REPOSITORY = Path(__file__).resolve().parents[2]
AUDIT = "supply_isolation.csv"
IDENTITIES = (
    *trial.KEYS,
    "instance",
    "root",
    "exogenous",
    "physical",
    "policy_stream_id",
)
TYPES = {
    **matching_search.IDENTITY_TYPES,
    **dict.fromkeys(IDENTITIES, str),
    "digest": str,
    "trace_sha256": str,
    "instance_id": str,
    "root_id": str,
    "outcome_sha256": str,
    "root_sha256": str,
    "exogenous_sha256": str,
    "policy_stream": str,
    "archive": str,
    "identity": str,
    "weight": str,
    "witness_sha256": str,
    "targets_sha256": str,
}
SMOKE_INITIAL = {"highD": 8, "exiD": 7, "inD": 5, "rounD": 8}


def read_csv(path, **kwargs):
    return pd.read_csv(path, dtype=TYPES, **kwargs)


@contextmanager
def typed_inputs():
    """冻结的准入与身份读取函数也必须在解析首行前指定字符串列。"""
    reader = pd.read_csv

    def checked(*args, **kwargs):
        types = kwargs.get("dtype")
        if types is None or isinstance(types, dict):
            kwargs["dtype"] = {**(types or {}), **TYPES}
        elif types is str:
            kwargs["dtype"] = defaultdict(lambda: str, TYPES)
        return reader(*args, **kwargs)

    with patch.object(pd, "read_csv", checked):
        yield


def folder(group, out_root=ADS):
    return Path(out_root).joinpath(*GROUPS[group], "closed_loop/supply")


def _keys(path, domain, *, admitted=False):
    columns = (*IDENTITIES, "domain", "admitted")
    data = read_csv(path, usecols=lambda k: k in columns, low_memory=False)
    if "domain" in data:
        data = data[data.domain == domain]
    return identities(data[data.admitted] if admitted else data)


@lru_cache(None)
def reservations(domain):
    """历史只读身份。开发流只计已准入身份，不打开任何旧失效或交还轨迹。"""
    base = matching_search.root(domain)
    registry = base / "reserved.csv.gz"
    assert (
        sha256(registry) == json.loads((base / "protocol.json").read_text())["reserved"]
    )
    history = set(read_csv(registry).identity)
    for path in base.parents[1].rglob("attempts.csv.gz"):
        history.update(_keys(path, domain))
    for path in base.parent.rglob("progress.pkl"):
        if not (path.parent / "attempts.csv.gz").exists():
            history.update(identities(pd.DataFrame(discovery.read_progress(path)["rows"])))
    with typed_inputs():
        panel = acceptance.inputs(domain, 7500)
    sources = {"history": history}
    for prior in ("tail", "natural"):
        part = panel[panel.paired & panel.prior.eq(prior)]
        assert part.root_id.nunique() == len(part) == 7500
        sources["held_out_" + prior] = identities(part)
    quota = identities(panel)
    root = quota_scale.OUTPUT
    for name in ("quota_roster.csv", "quota_pool.csv", "natural_pool.csv"):
        quota.update(_keys(root / name, domain))
    knots = list((root / f"{domain}_conditional_knots").glob("*.csv"))
    assert knots
    for path in knots:
        quota.update(_keys(path, domain))
    sources["quota"] = quota
    if domain == "exiD":
        dev = read_csv(ADS / "exiD/challenge/selection.csv")
        assert dev.instance.nunique() == len(dev) == 448
        sources["development_448"] = identities(dev)
        sources["pilot_failures"] = _keys(
            ADS / "exiD/carl/handback/failures.csv", domain
        )
    development = set()
    for directory in (ADS / domain).glob("*/closed_loop/discovery/development"):
        for path in directory.rglob("attempts.csv.gz"):
            development.update(_keys(path, domain, admitted=True))
        for path in directory.rglob("progress.pkl"):
            if not (path.parent / "attempts.csv.gz").exists():
                rows = pd.DataFrame(discovery.read_progress(path)["rows"])
                development.update(identities(rows[rows.admitted]))
    sources["development"] = development
    return sources


class Evaluator(trial.run.Evaluator):
    """沿用原生复验与计费，仅从学生第一次执行捕获因果信号。"""

    def execute(self, item, meter, row, trace):
        student = []
        if self.domain == "highD":
            assert self.policy.purpose == item.purpose == "repair"
            annotate = evaluation.annotate_dependencies

            def capture(result, controller, **kwargs):
                student.append(controller)
                controller.overlaps = [
                    bool(d["collision_pairs"][1:, 1:].any()) for d in result.diagnostics
                ]
                return annotate(result, controller, **kwargs)

            # 原生交还实验的随机数按实例固定。执行用途仍为 repair。
            context = PolicyRandomContext(
                self.planner, SEED, "development", item.instance_hash
            )
            hook = patch.object(evaluation, "annotate_dependencies", capture)
            stream = patch.object(
                evaluation, "PolicyRandomContext", return_value=context
            )
        else:
            module = ring if self.domain == "rounD" else lane
            snapshot = module.snapshot

            def capture(world):
                if not student:
                    student.append(world)
                return snapshot(world)

            hook = patch.object(module, "snapshot", capture)
            stream = nullcontext()
        try:
            with hook, stream:
                super().execute(item, meter, row, trace)
        finally:
            # 复验阶段可能已截尾，已完成的学生失效仍须保留。
            if student and row["eligible"]:
                controller = student[0]
                native = next(
                    k
                    for k, v in trace.items()
                    if isinstance(v, dict) and "commands" in v
                )
                data = trace["student"] = trace.pop(native)
                if self.domain == "highD":
                    data["visible"] = np.broadcast_to(
                        item.event.valid, data["states"].shape[:2]
                    )
                    contact = any(controller.overlaps)
                else:
                    contact = any(
                        i > 0 and j > 0 for i, j in controller.collision_pairs
                    )
                signals = traffic.extract_causal_signals(
                    self.domain,
                    data,
                    controller,
                    terminal_frame=meter.paid["ads"],
                    collision=row["collision"],
                    offroad=row["offroad"],
                )
                trace["events"] = signals.pop("events")
                # 无移交时也可能发生背景碰撞。
                signals["npc_npc_collision"] = contact
                row.update(signals, background_invalid=not row["world_valid_prefix"])
                row.update(traffic.classify_risk_band(self.domain, row["risk"]))
                if row["F"]:
                    assert trace["shape"] is not None
                    key = row["outcome_sha256"]
                    row["new_failure"] = key not in self.failures
                    self.failures.add(key)
                    trace.update(
                        {
                            k: row[k]
                            for k in (
                                *signals,
                                "risk_band_raw",
                                "risk_band",
                                "background_invalid",
                                "Q",
                                "outcome_sha256",
                            )
                        }
                    )


def _stream(domain, run):
    return seed("physical", domain, "closed_loop/supply", run)


def _prior_runs(path, run, stage):
    previous = set()
    for index in range(run):
        directory = path / str(index)
        if stage == "smoke" and not directory.exists():
            continue
        receipt = directory / "receipt.json"
        if not receipt.exists():
            raise ValueError(f"请先封存同一策略第 {index} 轮，以排除已准入身份")
        signed = json.loads(receipt.read_text())
        file = directory / "attempts.csv.gz"
        protocol = directory / "protocol.json"
        assert sha256(file) == signed[file.name]
        assert sha256(protocol) == signed[protocol.name]
        spec = json.loads(protocol.read_text())
        assert spec["stage"] == stage and spec["run"] == index
        table = read_csv(file, low_memory=False)
        previous.update(identities(table[table.admitted]))
    return previous


class Campaign(trial.Trial):
    def __init__(self, group, run, limit=None, stage="supply", out_root=None):
        start = perf_counter()
        if stage not in ("supply", "smoke") or run not in range(ROUNDS):
            raise ValueError("未知阶段或轮次")
        smoke = stage == "smoke"
        if smoke and (
            out_root is None or Path(out_root).resolve().is_relative_to(REPOSITORY)
        ):
            raise ValueError("冒烟结果须指定仓库外的输出目录")
        self.limit = (trial.PILOT if smoke else trial.LIMIT) if limit is None else limit
        if self.limit <= 0 or (not smoke and self.limit != trial.LIMIT):
            raise ValueError("正式供材固定为每场 450000 物理步")
        domain, planner = GROUPS[group]
        self.domain, self.arm = domain, "adaptive_default"
        self.path = folder(group, out_root or ADS) / "discovery" / str(run)
        if smoke and self.path.resolve().is_relative_to(REPOSITORY):
            raise ValueError("冒烟目标目录不得链接到仓库内")
        self.checkpoint = self.path / "progress.pkl"
        self.sources = dict(reservations(domain))
        self.sources["previous_runs"] = _prior_runs(self.path.parent, run, stage)
        common = _stream(domain, run)
        stream = seed(common, "tail")
        with typed_inputs():
            self.agent = Evaluator(domain, planner)
            if domain == "highD":
                self.src = trial.run.high.source(stream, "tail", purpose="repair")[0]
                self.agent.policy.purpose = "repair"
            else:
                self.src = discovery.native_source(domain, "tail", stream)
                denied = self.src.denied
                self.sources["native_history"] = (
                    set.union(*denied.values()) if domain == "rounD" else denied
                )
        self.forbidden = set.union(*self.sources.values())
        self.endpoint = quota_scale.scales(domain)["evt"][-1]
        modules = (
            trial,
            trial.controls,
            trial.run,
            trial.run.high,
            trial.run.run,
            trial.controls.curves,
            trial.allocation,
            matching_policy,
            discovery,
            traffic,
            traffic.fin,
            traffic.cascade,
            traffic.policy,
        )
        self.spec = {
            "master": SEED,
            "group": group,
            "domain": domain,
            "planner": planner,
            "stage": stage,
            "run": run,
            "method": self.arm,
            "world": "M2-Final",
            "purpose": "repair",
            "policy_randomness": "native_per_instance_or_ring_seed",
            "shield": False,
            "weight": self.agent.weight,
            "frequency_hz": 25,
            "blas_threads": 1,
            "limit": self.limit,
            "prior": "tail",
            "stream": common,
            "prior_stream": stream,
            "initial": (SMOKE_INITIAL if smoke else trial.allocation.INITIAL)[domain],
            "device": torch.cuda.get_device_name(),
            "isolation": hashlib.sha256(
                "\n".join(sorted(self.forbidden)).encode()
            ).hexdigest(),
            "source": {
                str(p): sha256(p)
                for p in (Path(__file__), *(Path(m.__file__) for m in modules))
            },
        }
        freeze(self.path / "protocol.json", self.spec)
        self.rows, self.events, self.owners, self.seen = [], [], {}, set()
        self.used = self.batch = 0
        self.elapsed = self.setup_s = 0.0
        if self.checkpoint.exists():
            state = discovery.read_progress(self.checkpoint)
            if state.pop("spec") != self.spec:
                raise ValueError("续跑协议变化")
            generator = state.pop("generator")
            vars(self).update(state)
            if domain == "highD":
                self.src.index = generator
                self.src.draw_indices.update(
                    {r["root_id"]: r["draw"] for r in self.rows if "draw" in r}
                )
            else:
                self.src.draws, self.src.rng.bit_generator.state = generator
        else:
            self.allocation = matching_policy.Allocation(
                domain, planner, stream, "full"
            )
            self.allocation.initial = self.spec["initial"]
        self.agent.failures = {r["outcome_sha256"] for r in self.rows if r["F"]}
        self.setup_s += perf_counter() - start

    def admit(self, ranked):
        row, latent, item = super().admit(ranked)
        row.update(
            new_failure=False,
            handover_count=0,
            background_invalid=False,
            npc_npc_collision=False,
            t_breach=-1,
        )
        return row, latent, item

    def run(self):
        with (
            threadpool_limits(limits=1, user_api="blas"),
            typed_inputs(),
            traffic.flow_decoder_graph(self.domain, self.agent.policy),
            traffic.integrated_world(self.domain) as factory,
        ):
            if self.domain == "highD":
                self.agent.policy.world_factory = factory
            super().run()
        data = read_csv(self.path / "attempts.csv.gz", low_memory=False)
        report._ledger(
            data.assign(Q_hb=False), read_csv(self.path / "events.csv.gz"), self.spec
        )
        audit = discovery.audit(
            data,
            self.sources,
            **{k: self.spec[k] for k in ("group", "domain", "planner", "run")},
        )
        assert audit.overlap.eq(0).all()
        audit_file = self.path / AUDIT
        if (self.path / "receipt.json").exists():
            pd.testing.assert_frame_equal(read_csv(audit_file), audit)
        else:
            _write_bytes(audit_file, audit.to_csv(index=False).encode())
        files = _files(data)
        freeze(
            self.path / "receipt.json",
            {name: sha256(self.path / name) for name in files},
        )
        return data


def _files(data):
    return [
        "protocol.json",
        "attempts.csv.gz",
        "events.csv.gz",
        "progress.pkl",
        AUDIT,
        *(f"traces/{i:06}.pkl.gz" for i in data.loc[data.F, "attempt"]),
    ]


def discover(**kwargs):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    job = Campaign(**kwargs)
    data = job.run()
    print(
        json.dumps(
            {
                "group": job.spec["group"],
                "physical_steps": job.used,
                "overlap": 0,
                "handovers": int(data.handover_count.sum()),
                "F": int(data.new_failure.sum()),
                "Q": data[data.Q].outcome_sha256.nunique(),
                "seconds": job.elapsed,
                "setup_seconds": job.setup_s,
                "steps_per_second": job.used / job.elapsed,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            }
        ),
        flush=True,
    )


SUPERVISION = {
    "full": "full_teacher",
    "single": "fixed_k1",
    "fixed": "fixed_k4",
    "minimal": "minimal_k_star",
}


def _eligible_pool(failures):
    witnessed = failures[failures.Q].drop_duplicates("outcome_sha256")
    if len(witnessed) >= 64:
        return witnessed.reset_index(drop=True), "witnessed_Q"
    # 同一行为若后来才完成原生复验，保留首次合格的物理实例。
    expanded = pd.concat([witnessed, failures]).drop_duplicates("outcome_sha256")
    return expanded.sort_values(["run", "attempt"], ignore_index=True), "expanded_F"


def _read_run(group, run, root, previous):
    path = root / "discovery" / str(run)
    receipt = path / "receipt.json"
    signed = json.loads(receipt.read_text())
    spec = json.loads((path / "protocol.json").read_text())
    domain, planner = GROUPS[group]
    common = _stream(domain, run)
    expected = {
        "group": group,
        "domain": domain,
        "planner": planner,
        "world": "M2-Final",
        "purpose": "repair",
        "stage": "supply",
        "prior": "tail",
        "method": "adaptive_default",
        "shield": False,
        "master": SEED,
        "frequency_hz": 25,
        "run": run,
        "limit": trial.LIMIT,
        "stream": common,
        "prior_stream": seed(common, "tail"),
        "initial": trial.allocation.INITIAL[domain],
    }
    if any(spec[k] != v for k, v in expected.items()):
        raise ValueError(f"供材协议不符 {path}")
    data = read_csv(path / "attempts.csv.gz", low_memory=False)
    assert set(signed) == set(_files(data))
    for name, digest in signed.items():
        if sha256(path / name) != digest:
            raise ValueError(f"供材归档摘要不符 {path / name}")
    events = read_csv(path / "events.csv.gz")
    report._ledger(data.assign(Q_hb=False), events, spec)
    assert data.loc[data.F, "admitted"].all()
    sources = reservations(domain)
    recorded = read_csv(path / AUDIT).set_index("source", verify_integrity=True)
    assert recorded.overlap.eq(0).all()
    required = set(sources) | {"previous_runs"}
    if domain != "highD":
        required.add("native_history")
    assert set(recorded.index) == required
    assert recorded.at["previous_runs", "excluded"] == len(previous)
    for key in ("group", "domain", "planner", "run"):
        assert recorded[key].eq(spec[key]).all()
    used = identities(data[data.admitted])
    assert recorded.identities.eq(len(used)).all()
    for key, excluded in sources.items():
        assert recorded.at[key, "excluded"] == len(excluded) and used.isdisjoint(
            excluded
        )
    assert used.isdisjoint(previous)
    previous.update(used)
    failures = data.loc[data.F].copy()
    names = [f"traces/{i:06}.pkl.gz" for i in failures.attempt]
    failures["path"] = [str(path / name) for name in names]
    failures["archive"] = [signed[name] for name in names]
    return (
        failures.assign(run=run, group=group, weight=spec["weight"]),
        spec,
        sha256(receipt),
    )


def population(group, out_root=ADS, *, refresh=False):
    """核对三轮完整账本、原生复验、跨轮隔离和归档后才开放供材池。"""
    root = folder(group, out_root)
    module = str(Path(__file__))
    previous, receipts, tables = set(), [], []
    for run in range(ROUNDS):
        data, spec, receipt = _read_run(group, run, root, previous)
        if run == 0:
            weight, source = spec["weight"], spec["source"]
            for name, value in source.items():
                if name != module and sha256(Path(name)) != value:
                    raise ValueError(f"供材发现依赖摘要不符 {name}")
        assert weight == spec["weight"] and source == spec["source"]
        tables.append(data)
        receipts.append(receipt)
    failures = pd.concat(tables, ignore_index=True)
    assert failures.instance_id.is_unique and failures.outcome_sha256.notna().all()
    pool, mode = _eligible_pool(failures)
    domain, planner = GROUPS[group]
    config = {
        "master": SEED,
        "group": group,
        "domain": domain,
        "planner": planner,
        "world": "M2-Final",
        "shield": False,
        "purpose": "repair",
        "method": "adaptive_default",
        "weight": weight,
        "receipts": receipts,
        "rounds": ROUNDS,
        "limit": trial.LIMIT,
        "isolation": "within_group_across_runs",
        "pool_mode": mode,
        "pool_size": len(pool),
        "witness_threshold": 64,
        "F": failures.outcome_sha256.nunique(),
        "Q": failures[failures.Q].outcome_sha256.nunique(),
        "handback": "unanchored",
        "gaps": list(handback.GAPS),
        "cap": handback.CAP,
        "supervision": SUPERVISION,
        "verification": "两次同构安全复验，有限纠正须在窗末前交还",
        "discovery_supply_source_sha256": source[module],
        "supply_source_sha256": sha256(Path(__file__)),
        "sources": {
            str(p): sha256(p)
            for p in (
                Path(__file__),
                *(
                    Path(m.__file__)
                    for m in (
                        handback,
                        handback_lqr,
                        handback_supply.carl,
                        handback_supply.straight,
                        traffic,
                        submodular_coverage,
                    )
                ),
            )
        },
    }
    protocol = root / "protocol.json"
    if protocol.exists():
        locked = json.loads(protocol.read_text())
        # 旧协议只记录了发现时的本模块摘要。精炼可读取旧协议，只有选材可刷新。
        snapshot = locked["sources"][module]
        if "supply_source_sha256" not in locked:
            if snapshot != source[module]:
                raise ValueError(f"供材发现源码快照不符 {root}")
            locked["discovery_supply_source_sha256"] = snapshot
        elif locked["supply_source_sha256"] != snapshot:
            raise ValueError(f"供材源码摘要不一致 {root}")
        elif not refresh and snapshot != config["supply_source_sha256"]:
            raise ValueError(f"供材源码变化，请重新选材 {root}")
        locked["sources"][module] = config["supply_source_sha256"]
        locked["supply_source_sha256"] = config["supply_source_sha256"]
        if any(locked.get(k) != v for k, v in config.items()):
            raise ValueError(f"交还精炼协议变化 {root}")
        if refresh:
            _write_protocol(protocol, locked)
    else:
        freeze(protocol, config)
    return pool, mode


def load_item(row, obs):
    """只从本轮归档解码，训练和交还共用同一物理实例。"""
    path = Path(row["path"])
    assert sha256(path) == row["archive"]
    trace = pd.read_pickle(path)
    domain = GROUPS[row["group"]][0]
    item = trial.controls.decode(domain, trace["entry"], obs)
    if domain == "highD":
        assert item.purpose == "repair" and item.instance_hash == row["instance_id"]
        assert item.root_sample_id == row["root_id"]
        assert trial.run.high.physical(item) == row["root_sha256"]
        assert (
            trial.run.high.array_hash(item.event.exogenous_state.as_dict(), {})
            == row["exogenous_sha256"]
        )
    else:
        meta = item[0]
        assert meta["instance_id"] == row["instance_id"]
        if domain == "rounD":
            assert meta["root_id"] == row["root_id"]
            assert meta["physical_key"] == row["root_sha256"]
            assert meta["reference_identity"] == row["exogenous_sha256"]
        else:
            assert meta["root_sha256"] == row["root_sha256"]
            assert meta["exogenous_sha256"] == row["exogenous_sha256"]
    assert trace["outcome_sha256"] == row["outcome_sha256"] and trace["Q"] == row["Q"]
    return item, trace["student"]


@lru_cache(maxsize=1)
def initialize(group):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    domain, planner = GROUPS[group]
    with typed_inputs():
        evaluator = Evaluator(domain, planner)
    if domain == "highD":
        assets = None  # 直道工厂由 integrated_world 提供。
    elif domain == "rounD":
        assets = ring.traffic.initial.world_setup()[0]
        # 解码图与进程内缓存的评估器同寿命，释放评估器或退出进程时还原解码器。
        graph = traffic.flow_decoder_graph(domain, evaluator.policy)
        graph.__enter__()
        Finalize(evaluator, graph.__exit__, args=(None, None, None), exitpriority=10)
    else:
        assets = evaluator.assets
    return evaluator, assets


def replay_student(row, evaluator, assets, factory):
    domain, planner = GROUPS[row["group"]]
    assert (evaluator.domain, evaluator.planner) == (domain, planner)
    item, trace = load_item(row, evaluator.obs)
    terminal = int(row["ads_steps"])
    if domain == "highD":
        native = handback_supply.straight
        experiment = native.Experiment(item, factory, evaluator.policy.model)
        assert experiment.base.steps == terminal
        states = experiment.base.trace["trace"]
        visible = np.broadcast_to(item.event.valid, states.shape[:2])
        commands = experiment.base.trace["commands"]
        signature = trial.run.high.physical_hash(item, states, commands)
    else:
        native = handback_supply.carl if domain == "exiD" else handback_lqr
        experiment = native.Experiment(item, assets, evaluator.policy)
        base = experiment.base
        assert base.frame == base.first_violation == terminal
        states = base.trace[: terminal + 1]
        visible = base.present[: terminal + 1]
        commands = base.commands[:terminal]
        if domain == "rounD":
            signature = ring.traffic.initial.outcome_key(base)
        else:
            prefix = np.ascontiguousarray(states.round(5))
            signature = hashlib.sha256(prefix.tobytes()).hexdigest()
    context = (
        PolicyRandomContext(planner, SEED, "development", row["instance_id"])
        if domain == "exiD"
        else experiment.context
    )
    assert context.identity == row["policy_stream"]
    np.testing.assert_array_equal(states, trace["states"])
    np.testing.assert_array_equal(commands, trace["commands"])
    np.testing.assert_array_equal(visible, trace["visible"])
    assert signature == row["outcome_sha256"]
    if domain == "rounD":
        # 环岛 step 仅报告是否违规。复用同一学生执行，严格在第 149 步停步。
        experiment = discovery.RingReplay(item, evaluator.policy, experiment.base)
    digest = handback_lqr.digest(
        {"trace": states, "present": visible, "commands": commands}
    )
    return experiment, native.FRAMES, digest


def solve(row, out_root=ADS):
    group = row["group"]
    key = row["instance_id"]
    dest = folder(group, out_root) / "cases" / key
    finished = dest / "choices.csv"
    if finished.exists():
        return
    domain = GROUPS[group][0]
    evaluator, assets = initialize(group)
    if "weight" in row:
        assert row["weight"] == evaluator.weight
    with (
        threadpool_limits(limits=1, user_api="blas"),
        typed_inputs(),
        traffic.integrated_world(domain) as factory,
    ):
        experiment, frames, digest = replay_student(row, evaluator, assets, factory)
        terminal = int(row["ads_steps"])
        assert row["collision"] or row["offroad"]
        reason = "collision" if row["collision"] else "offroad"

        def execute(spec):
            # 撤回首步后若已到达或越过首次失效帧，整个前缀均为基准执行。
            if not spec.full and frames[spec.start] >= terminal:
                return handback.Result(terminal, reason, -1, 0.0, digest, None)
            return experiment.execute(spec)

        grid = handback.Study(frames, terminal, execute).run()
    dest.mkdir(exist_ok=True, parents=True)
    trials = pd.DataFrame(grid.records.values())
    assert (
        grid.cost == row["ads_steps"] + trials.steps.sum() + trials.replay_steps.sum()
    )
    assert grid.cost <= handback.CAP
    trials.to_csv(dest / "attempts.csv.gz", index=False)
    choices = []
    for arm in handback.ARMS:
        record = {
            "instance_id": key,
            "arm": arm,
            "supervision": SUPERVISION[arm],
            "cost": grid.cost,
            "censored": grid.censored,
            "found": arm in grid.winners,
            "outcome": grid.reason(arm),
            "count": None,
            "returned": None,
            "digest": None,
            "trace_sha256": None,
        }
        if arm in grid.winners:
            _, spec, data = grid.winners[arm]
            record.update(grid.records[spec])
            assert record["qualified"] and record["steps"] == record["replay_steps"]
            assert spec.full or 0 < record["returned"] < record["steps"]
            if arm == "minimal":
                record.update({"safe_without_" + k: v for k, v in grid.audit.items()})
            target = dest / (arm + ".npz")
            np.savez_compressed(target, **data)
            record["trace_sha256"] = sha256(target)
        choices.append(record)
    _write_bytes(finished, pd.DataFrame(choices).to_csv(index=False).encode())


def refine(group, workers=8, out_root=ADS):
    if workers < 1:
        raise ValueError("并行进程数必须为正")
    cases, mode = population(group, out_root)
    root = folder(group, out_root) / "cases"
    todo = [
        row
        for row in cases.to_dict("records")
        if not (root / row["instance_id"] / "choices.csv").exists()
    ]
    print(group, mode, "总实例", len(cases), "待精炼", len(todo), flush=True)
    if todo:
        task = partial(solve, out_root=out_root)
        with get_context("spawn").Pool(min(workers, len(todo))) as pool:
            for done, _ in enumerate(pool.imap_unordered(task, todo), 1):
                if done % 25 == 0 or done == len(todo):
                    print(group, "交还复验", done, len(todo), flush=True)
            # 正常退出时让工作进程执行清理回调，避免 Pool.__exit__ 直接终止进程。
            pool.close()
            pool.join()


CANDIDATES = {
    "adaptive_full_teacher": "full",
    "adaptive_fixed_k1": "single",
    "adaptive_fixed_k4": "fixed",
    "adaptive_minimal_k_star": "minimal",
    "offline_submodular_minimal_k_star": "minimal",
}


def _write_bytes(path, payload):
    with TemporaryDirectory(dir=path.parent) as folder:
        draft = Path(folder) / path.name
        draft.write_bytes(payload)
        draft.replace(path)


def _write_protocol(path, spec):
    text = json.dumps(spec, ensure_ascii=False, allow_nan=False, indent=2)
    _write_bytes(path, (text + "\n").encode())


def _extend_protocol(path, fields):
    spec = json.loads(path.read_text())
    for key, value in fields.items():
        if key in spec and spec[key] != value:
            raise ValueError(f"供材冻结字段不一致 {path} {key}")
    if fields.keys() - spec.keys():
        spec.update(fields)
        _write_protocol(path, spec)


def _rank_supply(pool):
    """两种排序均只接受发现流字段。离线算法平局按预设的默认顺序打破。"""
    assert pool.instance_id.is_unique and pool.outcome_sha256.is_unique
    priority = pool.instance_id.map(lambda key: seed("closed_loop_supply", key))
    ordered = pool.assign(priority=priority).sort_values(["priority", "instance_id"])
    cases = {}
    counts = defaultdict(Counter)
    for row in ordered.itertuples():
        cell = row.risk_band, row.causal_class
        counts[cell][row.root_id] += 1
        cases[row.instance_id] = {
            "instance_id": row.instance_id,
            "root_id": row.root_id,
            "cell_g": cell,
            "shape": pd.read_pickle(row.path)["shape"],
        }
    greedy = offline_submodular_select(list(cases.values()))
    assert len(greedy) == len(cases) and {r["instance_id"] for r in greedy} == set(
        cases
    )
    # 同一分层和种子下假设所有轨迹在各尺度均分离，得到与顺序无关的上界。
    bound = len(RADII) * fsum(
        log1p(fsum(map(log1p, roots.values()))) for roots in counts.values()
    )
    utility = fsum(r["marginal_gain"] for r in greedy)
    return cases, {
        "offline_ranking": [
            {"instance_id": r["instance_id"], "marginal_gain": r["marginal_gain"]}
            for r in greedy
        ],
        "full_pool_utility": utility,
        "all_separated_upper_bound": bound,
        "full_pool_ratio_lower_bound": min(1.0, utility / bound) if bound else None,
    }


def _case_digest(root, cases):
    digest = hashlib.sha256()
    for key in sorted(cases):
        value = sha256(root / "cases" / key / "choices.csv")
        digest.update(f"{key} {value}\n".encode())
    return digest.hexdigest()


def _load_choices(root, cases):
    tables = []
    for key in cases:
        path = root / "cases" / key / "choices.csv"
        rows = read_csv(path)
        if (
            len(rows) != len(handback.ARMS)
            or set(rows.arm) != set(handback.ARMS)
            or not rows.instance_id.eq(key).all()
            or rows.cost.nunique() != 1
            or not rows.cost.between(1, handback.CAP).all()
            or rows.found.dtype != bool
        ):
            raise ValueError(f"交还结果表不完整或计费错误 {path}")
        tables.append(rows)
    if not tables:
        return pd.DataFrame(
            columns=["instance_id", "arm", "found", "cost", "count", "returned"]
        )
    choices = pd.concat(tables, ignore_index=True)
    success = choices[choices.found]
    finite = success[success.arm.ne("full")]
    if len(finite) and not (
        finite.returned.gt(0).all()
        and finite.returned.lt(finite.steps).all()
        and finite["count"].gt(0).all()
    ):
        raise ValueError("有限纠正缺少真实交还")
    _verify_traces(root, success)
    return choices


def _verify_traces(root, success):
    for row in success.itertuples():
        path = root / "cases" / row.instance_id / (row.arm + ".npz")
        if row.trace_sha256 != sha256(path):
            raise ValueError(f"交还轨迹与摘要不一致 {path}")


def _select_roster(group, pool, mode, quota, cases, ranking, choices):
    domain, planner = GROUPS[group]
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
    valid = pool[keep].merge(
        choices[choices.found.eq(True)], on="instance_id", validate="1:m"
    )
    steps = choices.drop_duplicates("instance_id").cost.sum()
    roster, capacities = {}, []
    for candidate, arm in CANDIDATES.items():
        order = cases
        if candidate.startswith("offline_submodular_"):
            order = [r["instance_id"] for r in ranking["offline_ranking"]]
        ranks = {key: i for i, key in enumerate(order)}
        eligible = valid[valid.arm.eq(arm)].copy()
        eligible["selection_rank"] = eligible.instance_id.map(ranks)
        assert eligible.selection_rank.notna().all()
        selected = eligible.sort_values("selection_rank").head(quota)
        roster[candidate] = selected.assign(group=group, candidate=candidate)
        coverage = SubmodularCoverage()
        for key in selected.instance_id:
            case = cases[key]
            coverage.add(case["root_id"], case["cell_g"], case["shape"])
        capacities.append(
            {
                "group": group,
                "domain": domain,
                "planner": planner,
                "candidate": candidate,
                "pool_mode": mode,
                "pool_size": len(pool),
                "pool_roots": pool.root_id.nunique(),
                "eligible": len(eligible),
                "eligible_roots": eligible.root_id.nunique(),
                "selected": len(selected),
                "unique_roots": selected.root_id.nunique(),
                "max_single_root_share": (
                    selected.root_id.value_counts().max() / len(selected)
                    if len(selected)
                    else 0.0
                ),
                "shortfall": quota - len(selected),
                "covered_cells_12": coverage.summary()["covered_cells"],
                "utility_F": coverage.utility(),
                "full_pool_ratio_lower_bound": ranking["full_pool_ratio_lower_bound"],
                "k_eq_1": selected["count"].eq(1).sum(),
                "k_gt_1": selected["count"].gt(1).sum(),
                "total_refine_steps": steps,
            }
        )
    reference = roster["adaptive_minimal_k_star"]
    for row in capacities:
        selected = roster[row["candidate"]]
        row["overlap_roots_vs_adaptive_min"] = len(
            set(selected.root_id) & set(reference.root_id)
        )
        row["overlap_instances_vs_adaptive_min"] = len(
            set(selected.instance_id) & set(reference.instance_id)
        )
    return pd.concat(roster.values(), ignore_index=True), pd.DataFrame(capacities)


def select(group, quota=32, out_root=ADS):
    if quota < 1:
        raise ValueError("选材配额须为正")
    root = folder(group, out_root)
    pool, mode = population(group, out_root, refresh=True)
    cases, ranking = _rank_supply(pool)
    protocol = root / "protocol.json"
    # 先封存完整排序，后读取任一监督是否通过复验。
    _extend_protocol(protocol, {"pool_mode": mode, "quota": quota, **ranking})
    cases_sha256 = _case_digest(root, cases)
    choices = _load_choices(root, cases)
    roster, capacity = _select_roster(group, pool, mode, quota, cases, ranking, choices)
    outputs = {
        "choices.csv.gz": gzip.compress(choices.to_csv(index=False).encode(), mtime=0),
        "roster.csv": roster.to_csv(index=False).encode(),
        "capacity.csv": capacity.to_csv(index=False).encode(),
    }
    # 选材变化只允许改变名单与诊断，已有的精炼结果摘要必须逐次相符。
    _extend_protocol(
        protocol,
        {
            "cases_sha256": cases_sha256,
            "choices_sha256": hashlib.sha256(outputs["choices.csv.gz"]).hexdigest(),
        },
    )
    spec = json.loads(protocol.read_text())
    spec.update(
        candidates=CANDIDATES,
        selection=(
            "默认序按 seed('closed_loop_supply', instance_id)、instance_id 升序。"
            "离线贪心在完整供材池按默认序打破平局。各候选按各自冻结顺序"
            "独立取前 quota 个合格实例，不按种子去重。"
        ),
        roster_sha256=hashlib.sha256(outputs["roster.csv"]).hexdigest(),
        capacity_sha256=hashlib.sha256(outputs["capacity.csv"]).hexdigest(),
    )
    for name, data in outputs.items():
        _write_bytes(root / name, data)
    _write_protocol(protocol, spec)
    return roster, capacity


def consolidate(out_root=ADS):
    audits, capacities = [], []
    for group, (domain, planner) in GROUPS.items():
        root = folder(group, out_root)
        pool, mode = population(group, out_root)
        for run in range(ROUNDS):
            path = root / "discovery" / str(run) / "supply_isolation.csv"
            rows = read_csv(path)
            assert len(rows) and rows.source.is_unique and rows.run.eq(run).all()
            assert rows.group.eq(group).all() and rows.overlap.eq(0).all()
            assert rows.domain.eq(domain).all() and rows.planner.eq(planner).all()
            audits.append(rows)
        protocol = json.loads((root / "protocol.json").read_text())
        assert protocol["candidates"] == CANDIDATES
        assert protocol["cases_sha256"] == _case_digest(root, pool.instance_id)
        for name in ("choices.csv.gz", "roster.csv", "capacity.csv"):
            assert protocol[name.split(".")[0] + "_sha256"] == sha256(root / name)
        choices = read_csv(root / "choices.csv.gz")
        _verify_traces(root, choices[choices.found.eq(True)])
        rows = read_csv(root / "capacity.csv")
        assert len(rows) == len(CANDIDATES) and set(rows.candidate) == set(CANDIDATES)
        assert rows.group.eq(group).all() and rows.pool_mode.eq(mode).all()
        assert rows.domain.eq(domain).all() and rows.planner.eq(planner).all()
        assert rows.pool_size.eq(len(pool)).all()
        capacities.append(rows)
    isolation = pd.concat(audits, ignore_index=True)
    capacity = pd.concat(capacities, ignore_index=True)
    output = Path(out_root) / "dataset_comparison/closed_loop"
    output.mkdir(exist_ok=True, parents=True)
    isolation.to_csv(output / "supply_isolation.csv", index=False)
    capacity.to_csv(output / "supply_capacity.csv", index=False)
    return isolation, capacity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("discover")
    p.add_argument("group", choices=GROUPS)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--stage", choices=("supply", "smoke"), default="supply")
    p.add_argument("--out-root", type=Path)
    p.set_defaults(func=discover)
    for action in (refine, select, consolidate):
        sub = commands.add_parser(action.__name__)
        if action != consolidate:
            sub.add_argument("group", choices=GROUPS)
        if action == refine:
            sub.add_argument("--workers", type=int, default=8)
        if action == select:
            sub.add_argument("--quota", type=int, default=32)
        sub.add_argument("--out-root", type=Path, default=ADS)
        sub.set_defaults(func=action)
    args = vars(parser.parse_args())
    args.pop("func")(**args)


if __name__ == "__main__":
    main()
