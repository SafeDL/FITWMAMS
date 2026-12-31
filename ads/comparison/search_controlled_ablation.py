"""P0-6 复杂路网同步受控搜索。每个进程只执行一个独立分片。"""

import argparse
import json
import math
import os
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

if __name__ == "__main__":
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ads.carl.exiD import highway_witness
from ads.common import counterfactual_world as world
from ads.comparison import closed_loop_discovery as discovery
from ads.comparison import closed_loop_discovery_report as report
from ads.comparison import discovery_trial as trial
from ads.comparison import frozen_exclusions, matching_policy, quota_scale
from ads.comparison.protocol import SEED, freeze, seed, sha256
from ads.failure_search import matching_allocation, terminal_operator_allocation
from ads.failure_search import trajectory_diversity as geometry
from ads.failure_search.submodular_coverage import RADII, SubmodularCoverage
from ads.flow_planner.rounD import observed_witness

DOMAINS = discovery.DOMAINS
RUNS = range(3)
METHODS = (
    "adaptive_default",
    "cem",
    "no_cost",
    "plain_Q",
    "plain_F",
    "cem_novelty_matched",
    "uniform_op",
)
PRIMARY = "cover_1m"
HZ = 25
FILES = ("protocol.json", "attempts.csv.gz", "events.csv.gz")
NAMESPACE = "p0_6_controlled_ablation"


class UniformOperator(terminal_operator_allocation.OperatorAllocation):
    def _table(self, phase):
        return {"joint": 0.2, **dict.fromkeys(self.blocks, 0.8 / len(self.blocks))}


class Allocation(matching_policy.Allocation):
    """只改变原生算子的反馈或精英更新输入，不改变父代账本。"""

    def __init__(self, domain, planner, stream, method):
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        arm = "cem" if method in ("cem", "cem_novelty_matched") else "full"
        # SearchState 先读旧面板再被 elite.Search 覆盖。实际准入由冻结入口负责。
        with patch.object(discovery.ring.base, "forbidden_identities", dict):
            super().__init__(domain, planner, stream, arm)
        if method == "uniform_op":
            name = "allocator" if domain == "rounD" else "alloc"
            setattr(self.state, name, UniformOperator.from_state(self.operator.state()))

    @property
    def operator(self):
        return self.state.allocator if self.domain == "rounD" else self.state.alloc

    def novelty(self, row, trace):
        if not row["Q"] or row["outcome_sha256"] in self.reward.witnessed:
            return 0.0
        archive = (
            self.state.archives[row["failure_type"]]
            if self.domain == "rounD"
            else self.state.shapes
        )
        nearest = min(
            (geometry.distance(trace["shape"], x) for x in archive), default=math.inf
        )
        return 0.5 + 1.5 * float(np.mean(np.asarray(geometry.RADII_M) < nearest))

    def register(self, row, latent, item, trace):
        register = super().register
        if self.arm == "cem":
            if self.method == "cem" or self.shared:
                return register(row, latent, item, trace)
            # 原生 register 会插入当前 Q。仅精英排序使用插入前的距离。
            score = self.novelty(row, trace) if row["eligible"] else None
            row["elite_score"] = score
            elite = self.state.elite if self.domain == "rounD" else self.elite
            observe = elite.observe

            def matched(number, original, innovations):
                return observe(number, score, innovations)

            with patch.object(elite, "observe", matched):
                return register(row, latent, item, trace)

        if row["parent"] is None:
            return register(row, latent, item, trace)
        signature = row["outcome_sha256"]
        new_f = row["F"] and signature not in self.reward.failures
        new_q = row["Q"] and signature not in self.reward.witnessed
        record = self.operator.record

        def feedback(phase, operator, *, utility, complete_cost_s):
            if self.method == "no_cost":
                complete_cost_s = 149 * (1 + row["witness_trials"]) / HZ
            elif self.method == "plain_Q":
                utility = float(new_q)
            elif self.method == "plain_F":
                utility = float(new_f)
            row.update(
                operator_credit=utility, operator_cost_steps=round(complete_cost_s * HZ)
            )
            record(phase, operator, utility=utility, complete_cost_s=complete_cost_s)

        with patch.object(self.operator, "record", feedback):
            return register(row, latent, item, trace)


class Evaluator(discovery.Evaluator):
    def execute(self, item, meter, row, trace):
        # 截尾时原生求解器没有返回 trials，按实际开始且付费的替代动作计数。
        attempts = 0
        if self.domain == "exiD":
            execute = highway_witness.execute_response
            previous = None

            def counted(entry, assets, prefix, response):
                nonlocal attempts, previous
                if meter.remaining and previous != (len(prefix), id(response)):
                    attempts += 1
                previous = (len(prefix), id(response))
                return execute(entry, assets, prefix, response)

            monitor = patch.object(highway_witness, "execute_response", counted)
        else:
            execute = observed_witness.execute

            def counted(*args, capture=False):
                nonlocal attempts
                if meter.remaining and not capture:
                    attempts += 1
                return execute(*args, capture=capture)

            monitor = patch.object(observed_witness, "execute", counted)
        try:
            with monitor:
                super().execute(item, meter, row, trace)
        except trial.Exhausted:
            row["witness_trials"] = attempts
            raise
        assert row["witness_trials"] == attempts


def check_isolation(rows, frozen):
    count = sum(
        frozen_exclusions.overlaps(row, frozen) for row in rows if row["admitted"]
    )
    if count:
        raise AssertionError(f"准入身份与冻结排除集重叠 {count} 次")
    return count


def metrics(table, shapes):
    failures = table[table.F].drop_duplicates(report.SIGNATURE)
    qualified = table[table.Q].drop_duplicates(report.SIGNATURE)
    result = {"Q_over_F": len(qualified) / len(failures) if len(failures) else None}
    for flag, cases in (("F", failures), ("Q", qualified)):
        counts = cases.root_id.value_counts()
        result[flag] = len(cases)
        result[f"unique_seeds_{flag}"] = len(counts)
        result[f"max_seed_share_{flag}"] = (
            int(counts.max()) / len(cases) if len(cases) else None
        )
        bands = cases.risk_band_raw
        result[f"{flag}_observed"] = int(
            bands.isin(("below_B1", "B1", "B2", "B3")).sum()
        )
        result[f"{flag}_extrapolated"] = int(bands.eq("extrapolation").sum())
        result[f"{flag}_beyond_fit"] = int(bands.eq("OOS").sum())
        assert sum(
            result[f"{flag}_{part}"]
            for part in ("observed", "extrapolated", "beyond_fit")
        ) == len(cases)
    radii = geometry.coverage(qualified, shapes)
    result.update({f"cover_{r:g}m": int((radii > r).sum()) for r in RADII})
    coverage = SubmodularCoverage()
    for row in qualified.itertuples():
        coverage.add(
            row.root_id, (row.risk_band, row.causal_class), shapes[row.attempt]
        )
    result["utility_F_sigma_Q"] = coverage.utility()
    return result


def sources():
    modules = (
        discovery,
        report,
        trial,
        trial.allocation,
        trial.controls.curves,
        trial.run,
        trial.run.run,
        matching_policy,
        matching_policy.elite,
        matching_allocation,
        terminal_operator_allocation,
        discovery.search,
        discovery.ring.base,
        highway_witness,
        observed_witness,
        frozen_exclusions,
        world,
        world.fin,
        world.cascade,
        world.policy,
        geometry,
        discovery.submodular_coverage,
    )
    return {
        p.name: sha256(p)
        for p in [Path(__file__), *(Path(m.__file__) for m in modules)]
    }


class Campaign(discovery.Campaign):
    def __init__(self, domain, run, method, budget, out_dir, frozen):
        started = perf_counter()
        self.domain, self.arm, self.limit = domain, method, budget
        self.path = Path(out_dir)
        self.checkpoint = self.path / "progress.pkl"
        stream = seed(NAMESPACE, domain, run)
        planner = trial.run.GROUPS[domain][1]
        self.agent = Evaluator(domain, planner, method)
        self.src = discovery.native_source(domain, "tail", stream)
        self.forbidden = frozen.all_ids
        self.endpoint = quota_scale.scales(domain)["evt"][-1]
        initial = (
            discovery.SMOKE_INITIAL
            if budget <= trial.PILOT
            else trial.allocation.INITIAL
        )
        self.spec = {
            "master_seed": SEED,
            "domain": domain,
            "planner": planner,
            "run": run,
            "method": method,
            "stream": stream,
            "namespace": NAMESPACE,
            "limit": budget,
            "primary": PRIMARY,
            "frequency_hz": HZ,
            "shield": False,
            "world": "M2-Final",
            "prior": "tail",
            "initial": initial[domain],
            "weight": self.agent.weight,
            "source": sources(),
            "exclusions_sha256": frozen.manifest["domains"][domain]["sha256"],
            "device": torch.cuda.get_device_name(),
            "methods": list(METHODS),
            "no_cost": "149*(1+witness_trials) operator steps only. Count alternative attempts, including paid partial attempts. Replay is billed but not a new attempt.",
            "cem_novelty_matched": "First Q only, 0.5 + 1.5 * mean(radius < pre-insertion nearest distance). Native global exiD or failure-type rounD archive.",
            "online_radii_m": list(geometry.RADII_M),
            "reporting_radii_m": list(RADII),
        }
        freeze(self.path / "protocol.json", self.spec)
        self.rows, self.events, self.owners, self.seen = [], [], {}, set()
        self.used = self.batch = 0
        self.elapsed = self.setup_s = 0.0
        if self.checkpoint.exists():
            discovery.ring.register_cost_balancer()
            saved = discovery.read_progress(self.checkpoint)
            if saved.pop("spec") != self.spec:
                raise ValueError("断点协议不一致")
            self.src.draws, self.src.rng.bit_generator.state = saved.pop("generator")
            vars(self).update(saved)
            self.agent.failures = self.allocation.reward.failures.copy()
        else:
            self.allocation = Allocation(domain, planner, stream, method)
            self.allocation.initial = initial[domain]
        self.setup_s += perf_counter() - started

    def admit(self, ranked):
        row, latent, item = super().admit(ranked)
        row["witness_trials"] = 0
        if row.get("visible_npc") == 0 and row["gap"] == math.inf:
            row["gap"] = None
        return row, latent, item

    def execute(self, row, item):
        trace = super().execute(row, item)
        if "student" in trace:
            for key in ("states", "commands"):
                if not np.isfinite(trace["student"][key]).all():
                    raise ValueError(f"非有限轨迹 {row['attempt']} {key}")
        return trace

    def run(self):
        with (
            world.flow_decoder_graph(self.domain, self.agent.policy),
            world.integrated_world(self.domain),
        ):
            previous = perf_counter()
            while self.used < self.limit:
                self.advance()
                if self.batch >= 10000 and self.rows[-10000]["intake_at"] == self.used:
                    raise RuntimeError("连续 10000 次提议未推进物理步")
                if self.batch % 50 == 0 or self.used == self.limit:
                    self.elapsed += perf_counter() - previous
                    previous = perf_counter()
                    self.save()
                    print(self.domain, self.arm, self.batch, self.used, flush=True)
        assert self.used == self.limit == self.allocation.state.cost
        table = pd.DataFrame(self.rows).drop(columns="latent", errors="ignore")
        for col in ("instance_id", "risk_band_raw"):
            if col not in table:
                table[col] = None
        events = pd.DataFrame(
            self.events, columns=["attempt", "phase", "start", "paid", "end"]
        )
        report._ledger(table, events, self.spec)
        shapes, _, _ = report._candidates(self.path, table, False)
        nonfinite = sum(
            not math.isfinite(x)
            for row in self.rows
            for x in row.values()
            if isinstance(x, (float, np.floating))
        )
        if nonfinite:
            raise ValueError(f"逐尝试记录中存在 {nonfinite} 个非有限值")
        for frame, name in ((table, FILES[1]), (events, FILES[2])):
            tmp = self.path / (name + ".pending")
            frame.to_csv(tmp, index=False, compression={"method": "gzip", "mtime": 0})
            tmp.replace(self.path / name)
        return dict(
            **metrics(table, shapes),
            nonfinite_count=nonfinite,
            physical_steps=self.used,
            search_seconds=self.elapsed,
            setup_seconds=self.setup_s,
            **{k: int(table[k].sum()) for k in report.COSTS},
        )


def read_summary(path):
    data = json.loads((path / "summary.json").read_text())
    if data["files"] != {name: sha256(path / name) for name in FILES}:
        raise ValueError(f"分片文件校验失败 {path}")
    spec = json.loads((path / "protocol.json").read_text())
    for key in (
        "domain",
        "run",
        "method",
        "stream",
        "master_seed",
        "shield",
        "primary",
    ):
        if data[key] != spec[key]:
            raise ValueError(f"分片协议不一致 {path} {key}")
    if (
        spec["namespace"] != NAMESPACE
        or spec["master_seed"] != SEED
        or spec["shield"] is not False
        or spec["primary"] != PRIMARY
        or spec["stream"] != seed(NAMESPACE, spec["domain"], spec["run"])
        or data["overlap_count"]
        or data["nonfinite_count"]
        or not 0
        < data["physical_steps"]
        == data["budget_physical_steps"]
        == spec["limit"]
        <= trial.LIMIT
        or sum(data[k] for k in report.COSTS) != spec["limit"]
    ):
        raise ValueError(f"分片验收失败 {path}")
    return data, spec


def run_one(domain, run, method, budget, out_dir):
    started = perf_counter()
    if (
        domain not in DOMAINS
        or run not in RUNS
        or method not in METHODS
        or not 0 < budget <= trial.LIMIT
    ):
        raise ValueError("未登记的分片或预算")
    path = Path(out_dir)
    if (path / "summary.json").exists():
        data, spec = read_summary(path)
        if (domain, run, method, budget, sources()) != (
            spec["domain"],
            spec["run"],
            spec["method"],
            spec["limit"],
            spec["source"],
        ):
            raise ValueError("已有分片与请求不一致")
        return data
    if path.exists() and any(path.iterdir()) and not (path / "protocol.json").exists():
        raise FileExistsError(f"分片必须写入独立目录 {path}")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    with (
        threadpool_limits(limits=1, user_api="blas"),
        frozen_exclusions.use_frozen_exclusions(domain) as frozen,
    ):
        job = Campaign(domain, run, method, budget, path, frozen)
        totals = job.run()
        overlap = check_isolation(job.rows, frozen)
    summary = dict(
        domain=domain,
        run=run,
        method=method,
        stream=job.spec["stream"],
        master_seed=SEED,
        shield=False,
        primary=PRIMARY,
        budget_physical_steps=budget,
        overlap_count=overlap,
        **totals,
        seconds=perf_counter() - started,
        files={name: sha256(path / name) for name in FILES},
    )
    tmp = path / "summary.pending"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(path / "summary.json")
    return summary


def summarize(in_dir, out_dir):
    expected = set(product(DOMAINS, RUNS, METHODS))
    records, protocols = {}, {}
    source = None
    for path in sorted(Path(in_dir).rglob("summary.json")):
        data, spec = read_summary(path.parent)
        key = data["domain"], data["run"], data["method"]
        if key not in expected or key in records:
            raise ValueError(f"重复或未登记的分片 {key}")
        if source is not None and source != spec["source"]:
            raise ValueError("不可混合不同代码版本")
        source = spec["source"]
        common = {k: v for k, v in spec.items() if k not in ("run", "method", "stream")}
        if common != protocols.setdefault(key[0], common):
            raise ValueError(f"同域分片协议不一致 {key}")
        data.pop("files")
        records[key] = data
    missing = sorted(expected - records.keys())
    if not records:
        raise ValueError("缺少全部 42 场分片")
    if len({r["budget_physical_steps"] for r in records.values()}) != 1:
        raise ValueError("不可混合不同预算")
    table = pd.DataFrame([records[k] for k in sorted(records)])
    columns = [
        k
        for k in table
        if k
        not in ("domain", "method", "stream", "run", "primary", "shield", "master_seed")
    ]
    rows = []
    for (domain, method), group in table.groupby(["domain", "method"]):
        if len(group) == len(RUNS):
            values = group[columns].astype(float)
            rows.append(
                dict(
                    domain=domain,
                    method=method,
                    primary=PRIMARY,
                    rounds=len(RUNS),
                    **values.mean(skipna=False).to_dict(),
                )
            )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_run.csv", index=False)
    pd.DataFrame(
        rows, columns=["domain", "method", "primary", "rounds", *columns]
    ).to_csv(out / "mean_3runs.csv", index=False)
    return {"primary": PRIMARY, "completed": len(records), "missing": missing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    one = commands.add_parser("run-one")
    one.add_argument("--domain", choices=DOMAINS, required=True)
    one.add_argument("--run", type=int, choices=RUNS, required=True)
    one.add_argument("--method", choices=METHODS, required=True)
    one.add_argument("--budget", type=int, required=True)
    one.add_argument("--out-dir", type=Path, required=True)
    summary = commands.add_parser("summarize")
    summary.add_argument("--in-dir", type=Path, required=True)
    summary.add_argument("--out-dir", type=Path, required=True)
    args = vars(parser.parse_args())
    action = run_one if args.pop("action") == "run-one" else summarize
    print(json.dumps(action(**args), allow_nan=False), flush=True)


if __name__ == "__main__":
    from ads.comparison.search_controlled_ablation import main as run_cli

    run_cli()
