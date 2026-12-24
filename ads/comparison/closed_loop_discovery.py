"""在逐步耦合反事实交通世界中按相同物理步预算发现失效。"""

import argparse
import hashlib
import json
import pickle
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import handback as carl
from ads.common import anchored_handback, counterfactual_world, handback_lqr
from ads.common.randomness import PolicyRandomContext
from ads.comparison import acceptance, matching_policy, matching_search, quota_scale
from ads.comparison import discovery_trial as trial
from ads.comparison.curved_intake import lane, ring, search
from ads.comparison.protocol import ADS, SEED, freeze, seed, sha256
from ads.failure_search import submodular_coverage

DOMAINS = ("exiD", "rounD")
ROUNDS = 3
METHODS = {
    "natural_clearance": "常规先验首帧最小车框净距优先",
    "tail_prior": "长尾独立先验采样",
    "adaptive_default": "原成本感知自适应",
    "adaptive_handback": "原成本感知自适应与快速交还门控",
    "discrete_constrained": "离散匹配硬约束搜索",
    "submodular_handback": "交还门控嵌套凹子模搜索",
    "cem": "同预算交叉熵搜索",
}
FAST = ("adaptive_handback", "submodular_handback")
NATIVE = {
    "natural_clearance": "natural_gap",
    "tail_prior": "fresh",
    "adaptive_default": "full",
    "adaptive_handback": "full",
    "discrete_constrained": "constrained",
    "submodular_handback": "constrained",
    "cem": "cem",
}
SMOKE_INITIAL = {"exiD": 7, "rounD": 8}
AUDIT = "discovery_development_isolation.csv"


def folder(out_root, domain, stage, run, method):
    planner = trial.run.GROUPS[domain][1]
    return (
        Path(out_root)
        / domain
        / planner
        / "closed_loop/discovery"
        / stage
        / str(run)
        / method
    )


def output_root(stage, out_root):
    if stage == "smoke" and (
        out_root is None or Path(out_root).resolve().is_relative_to(Path.cwd())
    ):
        raise ValueError("冒烟结果须指定仓库外的输出目录")
    return Path(out_root or ADS)


class _ProgressReader(pickle.Unpickler):
    """仅在读取已封存的搜索断点时解析当时写入的 Python 类名。"""

    def find_class(self, module, name):
        if module.startswith("ads.search."):
            module = module.replace("ads.search.", "ads.failure_search.", 1)
        elif module == "__main__" and name in {"AlignmentAllocation", "StraightElite"}:
            module = "ads.comparison.discovery_alignment"
        return super().find_class(module, name)


def read_progress(path):
    with path.open("rb") as stream:
        return _ProgressReader(stream).load()


def identities(table):
    values = matching_search.identities(table)
    for field in ("instance", "root", "exogenous", "physical", "policy_stream_id"):
        if field in table:
            values.update(table[field].dropna().astype(str))
    return values


def _read_keys(path, domain):
    fields = (
        *trial.KEYS,
        "instance",
        "root",
        "exogenous",
        "physical",
        "policy_stream_id",
        "domain",
    )
    table = pd.read_csv(path, dtype=str, usecols=lambda name: name in fields)
    if "domain" in table:
        table = table[table.domain == domain]
    return identities(table)


@lru_cache(None)
def reservations(domain):
    """仅访问历史身份与准入名单，冻结开发流之外的排除集。"""
    root = matching_search.root(domain)
    registry = root / "reserved.csv.gz"
    assert (
        sha256(registry) == json.loads((root / "protocol.json").read_text())["reserved"]
    )
    history = set(pd.read_csv(registry, dtype=str).identity)
    for path in root.parents[1].rglob("attempts.csv.gz"):
        history.update(_read_keys(path, domain))
    for path in root.parent.rglob("progress.pkl"):
        if not (path.parent / "attempts.csv.gz").exists():
            data = read_progress(path)
            history.update(identities(pd.DataFrame(data["rows"])))
    panel = acceptance.inputs(domain, 7500)
    sources = {"history": history}
    for prior in ("tail", "natural"):
        selected = panel[panel.paired & panel.prior.eq(prior)]
        assert selected.root_id.nunique() == 7500
        sources["held_out_" + prior] = identities(selected)
    quota = identities(panel)
    for name in ("quota_roster.csv", "quota_pool.csv", "natural_pool.csv"):
        quota.update(_read_keys(quota_scale.OUTPUT / name, domain))
    for path in (quota_scale.OUTPUT / f"{domain}_conditional_knots").glob("*.csv"):
        quota.update(_read_keys(path, domain))
    sources["quota"] = quota
    if domain == "exiD":
        dev = pd.read_csv(ADS / "exiD/challenge/selection.csv", dtype=str)
        assert dev.instance.nunique() == 448
        sources["development_448"] = identities(dev)
        sources["pilot_failures"] = _read_keys(
            ADS / "exiD/carl/handback/failures.csv", domain
        )
    return sources


def audit(table, sources, **tag):
    used = identities(table[table.admitted])
    return pd.DataFrame(
        [
            dict(
                **tag,
                source=k,
                identities=len(used),
                excluded=len(v),
                overlap=len(used & v),
            )
            for k, v in sources.items()
        ]
    )


class LaneReplay(carl.Experiment):
    """直接复用已计费的学生执行及原生决策。"""

    def __init__(self, item, assets, policy, world, actions):
        self.item, self.assets, self.student = item, assets, policy
        self.base, self.actions = world, actions
        assert [a["frame"] for a in actions] == [
            f for f in carl.FRAMES if f < world.frame
        ]
        self.prior = np.asarray([a["action"] for a in actions])


class RingReplay(handback_lqr.Experiment):
    def __init__(self, item, policy, world):
        self.item, self.assets, self.policy = item, world.assets, policy
        self.base, self.ring = world, True
        self.context = handback_lqr.context(item[0], True)

    def world(self):
        # 环岛 step 的布尔值只表示未违规。与原生学生 rollout 一样在窗末停步。
        world = super().world()
        advance = world.step

        def within_window(*args, **kwargs):
            return advance(*args, **kwargs) and world.frame < anchored_handback.HORIZON

        world.step = within_window
        return world


class Evaluator(trial.run.Evaluator):
    def __init__(self, domain, planner, method):
        super().__init__(domain, planner)
        self.fast = method in FAST
        self.failures = set()

    def annotate(self, row, trace, world):
        signals = counterfactual_world.extract_causal_signals(
            self.domain,
            trace["student"],
            world,
            terminal_frame=world.frame,
            collision=row["collision"],
            offroad=row["offroad"],
        )
        trace["events"] = signals.pop("events")
        row.update(signals, background_invalid=not row["world_valid_prefix"])
        row.update(counterfactual_world.classify_risk_band(self.domain, row["risk"]))
        if row["F"]:
            key = row["outcome_sha256"]
            row["new_failure"] = key not in self.failures
            self.failures.add(key)

    def execute(self, item, meter, row, trace):
        if self.fast:
            self.handback(item, meter, row, trace)
            return
        # 保持原生复验库、签名和截尾行为。只在第一次快照时捕获学生世界。
        module = lane if self.domain == "exiD" else ring
        snapshot = module.snapshot
        student = []

        def capture(world):
            if not student:
                student.append(world)
            return snapshot(world)

        try:
            with patch.object(module, "snapshot", capture):
                super().execute(item, meter, row, trace)
        finally:
            if student:
                trace["student"] = trace.pop("Emp")
                self.annotate(row, trace, student[0])

    def lane_student(self, item, row):
        row["policy_stream"] = PolicyRandomContext(
            self.policy.algorithm, SEED, "development", item[0]["instance_id"]
        ).identity
        world, actions = lane.search.execute(item, self.assets, self.policy)
        assert not any(action["fallback"] for action in actions)
        row.update(search.features(item[0], world))
        valid = search.safe_background(world)
        assert valid == row["world_valid_prefix"]
        risk = search.exposure(world) if valid else 0.0
        row["score"] = row["exposure_score"] = min(0.98, risk / max(1.0, risk + 0.1))
        if valid and world.first_violation is not None:
            prefix = world.trace[: world.frame + 1]
            row["outcome_sha256"] = hashlib.sha256(
                np.ascontiguousarray(prefix.round(5)).tobytes()
            ).hexdigest()
        return world, actions

    def ring_student(self, item, row):
        initial = ring.traffic.initial
        (world,) = initial.run_ads([item], self.policy)
        out = initial.outcome(item[0], world)
        summary = world.summary()
        row.update(
            out,
            violation=out["terminal"] is not None,
            world_valid_prefix=out["background_valid"],
            progress_m=summary["progress_m"],
            collision=summary["collision"],
            offroad=summary["offroad"],
        )
        if out["background_valid"] and out["terminal"] is not None:
            row["outcome_sha256"] = out["outcome_hash"]
            row["collision_family"], _ = ring.base.failure_geometry(
                item[1], world.trace, world.present, world.frame, row["collision"]
            )
        return world

    def handback(self, item, meter, row, trace):
        is_lane = self.domain == "exiD"
        meter.stage = "ads"
        with meter.monitor(lane.CurvedWorld if is_lane else ring.World):
            if is_lane:
                world, actions = self.lane_student(item, row)
            else:
                world = self.ring_student(item, row)
            assert meter.paid["ads"] == world.frame
            trace["student"] = (lane if is_lane else ring).snapshot(world)
            row.update(eligible=True, reason="executed", F=bool(row["outcome_sha256"]))
            self.annotate(row, trace, world)
            if not row["F"]:
                return
            row["f_at"] = row["before"] + world.frame
            stop = world.frame + int(is_lane and not row["collision"])
            trace["shape"] = search.representation(
                world.trace[:stop], world.present[:stop].any(0)
            )
            if not row["new_failure"]:
                return
            meter.stage = "witness"
            replay = (
                LaneReplay(item, self.assets, self.policy, world, actions)
                if is_lane
                else RingReplay(item, self.policy, world)
            )
            result = anchored_handback.online_handback_gate(
                carl.FRAMES if is_lane else handback_lqr.FRAMES,
                world.frame,
                replay.execute,
                t_breach=row["t_breach"],
                cap=min(meter.remaining, anchored_handback.ONLINE_HANDBACK_CAP),
            )
            assert result.steps_spent == meter.paid["witness"]
            trace.update(trials=result.trials, winner_spec=result.winner_spec)
            row.update(
                Q=result.qualified_hb,
                Q_hb=result.qualified_hb,
                anchor_mode=result.anchor_mode,
                witness_trials=len(result.trials),
            )
            if result.qualified_hb:
                trace["original"] = result.winner_record
                row.update(q_at=row["f_at"] + result.steps_spent, score=1.0)


class CoveragePolicy(matching_policy.Allocation):
    """共享条件扰动与种子流，将父代排序和动作概率交给同一覆盖目标。"""

    def __init__(self, domain, planner, stream):
        super().__init__(domain, planner, stream, "constrained")
        self.reward = submodular_coverage.SubmodularAllocator()

    def propose(self, source, row):
        if not self.shared:
            state = self.state
            records = state.cases if self.domain == "rounD" else state.rows
            self.reward.select_parent(state.pool, records.__getitem__)
        return super().propose(source, row)

    def register(self, row, latent, item, trace):
        row["marginal_gain"] = self.reward.observe(row, trace.get("shape"))
        trial.allocation.Allocation.register(self, row, latent, item, trace)


def native_source(domain, prior, stream):
    # 原生历史扫描范围覆盖整个数据集。排除正在配对的同一批输出，
    # 避免执行次序或中途续跑改变独立采样序列。
    scan = Path.rglob

    def historical(path, pattern):
        return (
            file
            for file in scan(path, pattern)
            if "closed_loop" not in file.parts and "handback" not in file.parts
        )

    with patch.object(Path, "rglob", historical):
        return trial.controls.curves.source(domain, prior, stream)


class Campaign(trial.Trial):
    def __init__(
        self, domain, method, run=0, *, stage="development", limit=None, out_root=None
    ):
        started = perf_counter()
        if domain not in DOMAINS or method not in METHODS or run not in range(ROUNDS):
            raise ValueError("未登记的数据集、方法或轮次")
        if stage not in ("development", "smoke"):
            raise ValueError("未知阶段")
        self.limit = (
            limit
            if limit is not None
            else (trial.PILOT if stage == "smoke" else trial.LIMIT)
        )
        if self.limit <= 0 or (stage == "development" and self.limit != trial.LIMIT):
            raise ValueError("开发预算固定为每场 450000 步")
        self.domain, self.method = domain, method
        self.arm = NATIVE[method] if method == "natural_clearance" else method
        self.path = folder(output_root(stage, out_root), domain, stage, run, method)
        self.checkpoint = self.path / "progress.pkl"
        planner = trial.run.GROUPS[domain][1]
        prior = "natural" if method == "natural_clearance" else "tail"
        common = seed("physical", domain, "closed_loop/discovery", stage, run)
        stream = seed(common, prior)
        self.sources = dict(reservations(domain))
        self.agent = Evaluator(domain, planner, method)
        self.src = native_source(domain, prior, stream)
        denied = self.src.denied
        self.sources["native_history"] = (
            set.union(*denied.values()) if domain == "rounD" else denied
        )
        self.forbidden = set.union(*self.sources.values())
        self.endpoint = quota_scale.scales(domain)["evt"][-1]
        initial = (SMOKE_INITIAL if stage == "smoke" else trial.allocation.INITIAL)[
            domain
        ]
        modules = (
            trial,
            trial.allocation,
            trial.controls,
            trial.controls.curves,
            trial.run,
            trial.run.run,
            matching_policy,
            matching_policy.elite,
            matching_search.matching_allocation,
            carl,
            handback_lqr,
            anchored_handback,
            submodular_coverage,
            counterfactual_world,
            counterfactual_world.fin,
            counterfactual_world.cascade,
            counterfactual_world.policy,
        )
        self.spec = {
            "master": SEED,
            "domain": domain,
            "planner": planner,
            "stage": stage,
            "run": run,
            "method": method,
            "name": METHODS[method],
            "world": "M2-Final",
            "shield": False,
            "weight": self.agent.weight,
            "limit": self.limit,
            "frequency_hz": 25,
            "prior": prior,
            "stream": common,
            "prior_stream": stream,
            "initial": initial if prior == "tail" else 0,
            "width": trial.controls.WIDTH,
            "slots": trial.controls.SLOTS,
            "handback_cap": anchored_handback.ONLINE_HANDBACK_CAP,
            "device": torch.cuda.get_device_name(),
            "isolation": hashlib.sha256(
                "\n".join(sorted(self.forbidden)).encode()
            ).hexdigest(),
            "source": {
                p.name: sha256(p)
                for p in [Path(__file__), *(Path(m.__file__) for m in modules)]
            },
        }
        freeze(self.path / "protocol.json", self.spec)
        self.rows, self.events, self.owners, self.seen = [], [], {}, set()
        self.used = self.batch = 0
        self.elapsed = self.setup_s = 0.0
        if self.checkpoint.exists():
            state = read_progress(self.checkpoint)
            if state.pop("spec") != self.spec:
                raise ValueError("续跑协议与既有记录不一致")
            self.src.draws, self.src.rng.bit_generator.state = state.pop("generator")
            vars(self).update(state)
            self.agent.failures = {
                row["outcome_sha256"] for row in self.rows if row["F"]
            }
        else:
            self.allocation = (
                CoveragePolicy(domain, planner, stream)
                if method == "submodular_handback"
                else matching_policy.Allocation(domain, planner, stream, NATIVE[method])
            )
            self.allocation.initial = self.spec["initial"]
        self.setup_s += perf_counter() - started

    def admit(self, ranked):
        row, latent, item = super().admit(ranked)
        row.update(
            Q_hb=False,
            new_failure=False,
            background_invalid=False,
            handover_count=0,
            t_breach=-1,
        )
        return row, latent, item

    def run(self):
        with (
            counterfactual_world.flow_decoder_graph(self.domain, self.agent.policy),
            counterfactual_world.integrated_world(self.domain),
        ):
            super().run()
        table = pd.DataFrame(self.rows)
        assert self.used == self.limit == table.physical_steps.sum()
        assert not (table.Q_hb & ~table.new_failure).any()
        assert table.new_failure.sum() == table[table.F].outcome_sha256.nunique()
        isolation = audit(
            table,
            self.sources,
            domain=self.domain,
            run=self.spec["run"],
            method=self.method,
        )
        isolation.to_csv(self.path / AUDIT, index=False)
        assert isolation.overlap.eq(0).all()
        files = [
            "protocol.json",
            "progress.pkl",
            "attempts.csv.gz",
            "events.csv.gz",
            AUDIT,
            *(f"traces/{i:06}.pkl.gz" for i in table.loc[table.F, "attempt"]),
        ]
        freeze(self.path / "receipt.json", {f: sha256(self.path / f) for f in files})
        return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--run", type=int, default=0)
    parser.add_argument(
        "--stage", choices=("development", "smoke"), default="development"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out-root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    job = Campaign(**vars(args))
    data = job.run()
    breaches = data.loc[data.t_breach.ge(0), "t_breach"]
    pool = submodular_coverage.SubmodularCoverage()
    for row in data[data.Q].drop_duplicates("outcome_sha256").itertuples():
        shape = pd.read_pickle(job.path / "traces" / f"{row.attempt:06}.pkl.gz")[
            "shape"
        ]
        pool.add(row.root_id, (row.risk_band, row.causal_class), shape)
    if args.method == "submodular_handback":
        assert np.isclose(pool.utility(), job.allocation.reward.coverage.utility())
    print(
        json.dumps(
            {
                "domain": args.domain,
                "method": args.method,
                "physical_steps": job.used,
                "overlap": 0,
                "handovers": int(data.handover_count.sum()),
                "t_breach": int(breaches.min()) if len(breaches) else -1,
                "breaches": len(breaches),
                "F": int(data.new_failure.sum()),
                "Q": int(data[data.Q].outcome_sha256.nunique()),
                "Q_hb": int(data.Q_hb.sum()),
                "utility": pool.utility(),
                "witness_steps": int(data.witness_steps.sum()),
                "seconds": job.elapsed,
                "setup_seconds": job.setup_s,
                "steps_per_second": job.used / job.elapsed,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    # 保证断点中自定义分配器的模块名在命令行和导入调用时一致。
    from ads.comparison.closed_loop_discovery import main as run_campaign

    run_campaign()
