"""补齐 highD 两套 ADS 与 inD 的首轮（run 0）发现对比基线并生成分离口径汇总表。"""

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ads.common import counterfactual_world as traffic
from ads.comparison import closed_loop_discovery as discovery
from ads.comparison import closed_loop_discovery_report as discovery_report
from ads.comparison import closed_loop_supply as supply
from ads.comparison import discovery_trial as trial
from ads.comparison import matching_policy, quota_scale
from ads.comparison.frozen_tables import report_table
from ads.comparison.protocol import ADS, SEED, freeze, seed, sha256
from ads.failure_search.submodular_coverage import RADII, SubmodularCoverage

GROUPS = ("carl", "diffusion_planner", "inD")
METHODS = ("natural_clearance", "tail_prior", "cem")
ALL_METHODS = ("natural_clearance", "tail_prior", "cem", "adaptive_default")
NATIVE = {
    "natural_clearance": "natural_gap",
    "tail_prior": "fresh",
    "cem": "cem",
}
AUDIT = "discovery_alignment_isolation.csv"
RUN = 0

elite = matching_policy.elite
policy_alloc = matching_policy.policy


class StraightElite:
    """对 highD 外生随机块施加与 exiD/rounD 一致的交叉熵创新分布更新。"""

    def __init__(self, beta=0.2):
        self.beta = float(beta)
        self.distribution = {}
        self.samples = []
        self.history = []
        self.seconds = 0.0

    def transform(self, omega, parent, blocks):
        values = omega.as_dict()
        parent_values = parent.as_dict()
        observation = {}
        for key in blocks:
            raw = values[key]
            if key == "scenario_uniform":
                item = raw.astype(np.float64, copy=True)
                if key in self.distribution:
                    edges = np.r_[0.0, np.cumsum(self.distribution[key])]
                    item = np.interp(
                        item, edges, np.linspace(0.0, 1.0, elite.BINS + 1)
                    ).astype(np.float64)
                    values[key] = item
                observation[key] = item
            else:
                center = np.sqrt(1.0 - self.beta**2) * parent_values[key]
                noise = (raw - center) / self.beta
                if key in self.distribution:
                    mean, var = self.distribution[key]
                    noise = mean + np.sqrt(var) * noise
                    values[key] = (center + self.beta * noise).astype(raw.dtype)
                observation[key] = noise.astype(np.float32)
        updated = omega.replace_arrays(values)
        updated.validate()
        return updated, observation

    def observe(self, number, score, obs):
        self.samples.append((number, score, obs))
        if len(self.samples) < elite.BATCH:
            return
        start = perf_counter()
        top = sorted(
            (s for s in self.samples if s[1] is not None), key=lambda s: (-s[1], s[0])
        )[: int(elite.BATCH * elite.FRACTION)]
        for key in policy_alloc.WORLD_RANDOM_BLOCKS:
            values = np.asarray([s[2][key] for s in top if key in s[2]])
            changed = len(values) >= 3
            if key == "scenario_uniform":
                p = self.distribution.get(key, np.full(elite.BINS, 1.0 / elite.BINS))
                if changed:
                    counts = np.histogram(
                        values.ravel(), bins=elite.BINS, range=(0, 1)
                    )[0]
                    q = elite.MIN_MASS + (1.0 - elite.BINS * elite.MIN_MASS) * counts / max(
                        1, values.size
                    )
                    p = self.distribution[key] = (
                        1.0 - elite.SMOOTH
                    ) * p + elite.SMOOTH * q
                entropy = float(-np.sum(p * np.log(p)))
            else:
                mean, var = self.distribution.get(key, (0.0, 1.0))
                if changed:
                    mean = (1.0 - elite.SMOOTH) * mean + elite.SMOOTH * values.mean(0)
                    var = np.maximum(
                        elite.MIN_VAR,
                        (1.0 - elite.SMOOTH) * var + elite.SMOOTH * values.var(0),
                    )
                    self.distribution[key] = (mean, var)
                entropy = float(np.mean(0.5 * np.log(2.0 * np.pi * np.e * var)))
            self.history.append(
                {
                    "end": number,
                    "block": key,
                    "elite": len(values),
                    "updated": changed,
                    "entropy": entropy,
                    "rejected": sum(s[1] is None for s in self.samples),
                }
            )
        self.seconds += perf_counter() - start
        self.samples = []


class AlignmentAllocation(policy_alloc.Allocation):
    """独立扩展 highD 与 inD 的 CEM 分配器，不改动已封存供材哈希依赖的 matching_policy.py。"""

    def __init__(self, domain, planner, stream, arm):
        if arm != "cem" or domain not in ("highD", "inD"):
            self._delegate = matching_policy.Allocation(domain, planner, stream, arm)
            self.domain, self.stream, self.arm = domain, stream, arm
            return
        self._delegate = None
        super().__init__(domain, planner, stream, False)
        self.arm = arm
        self.innovations = {}
        rng = np.random.default_rng(seed(stream, "operators"))
        if domain == "inD":
            self.state = policy_alloc.urban.EffectiveSearch("uniform", rng)
            self.elite = elite.Elite()
        else:
            self.state = policy_alloc.Straight(planner, rng)
            self.elite = StraightElite(beta=0.2)

    @property
    def shared(self):
        return self._delegate.shared if self._delegate else super().shared

    @property
    def initial(self):
        return self._delegate.initial if self._delegate else self._initial

    @initial.setter
    def initial(self, value):
        if self._delegate:
            self._delegate.initial = value
        else:
            self._initial = value

    def propose(self, source, row):
        if self._delegate:
            return self._delegate.propose(source, row)
        if self.shared:
            self.innovations = {}
            return super().propose(source, row)
        s = self.state
        row.update(phase="progress", parent=None)
        if self.domain == "highD":
            self.innovations = {}
            if s.fresh < math.ceil((s.executed + 1) * 0.2):
                row.update(parent=None, operator="fresh")
                return {}
            s.pool.start(s.scores, s.rng)
            parent = s.pool.parent()
            if parent is None:
                row.update(parent=None, operator="fresh")
                return {}
            item = s.parents[parent]
            phase = (
                "terminal"
                if min(s.pool.threshold, s.scores[parent]) == 1
                else "progress"
            )
            block_prob = 0.8 / len(policy_alloc.WORLD_RANDOM_BLOCKS)
            probs = {
                "joint": 0.2,
                **dict.fromkeys(policy_alloc.WORLD_RANDOM_BLOCKS, block_prob),
            }
            omega, move = policy_alloc.propose_allocated(
                item.event.exogenous_state, probs, beta=self.elite.beta, rng=s.rng
            )
            op = move["allocation_operator"]
            blocks = policy_alloc.WORLD_RANDOM_BLOCKS if op == "joint" else (op,)
            omega, self.innovations = self.elite.transform(
                omega, item.event.exogenous_state, blocks
            )
            row.update(
                parent=parent,
                parent_attempt=parent,
                phase=phase,
                operator=op,
                root_id=item.root_sample_id,
            )
            return {"parent": item, "omega": omega, "operator": op}

        latent, root, parent, op, phase = s.next(source.rng, source.flow.count)
        row.update(
            operator=op, root_id=root, parent=parent, parent_attempt=parent, phase=phase
        )
        self.innovations = {}
        if parent is None:
            source.draws += 1
            return latent
        parent_latent = s.latents[parent][1]
        if op in ("structure", "joint"):
            fields = {}
            for name, attr in (("structure", "structure"), ("size", "dimensions")):
                raw = getattr(latent, attr)
                if name in self.elite.distribution:
                    edges = np.r_[0.0, np.cumsum(self.elite.distribution[name])]
                    raw = np.interp(
                        raw, edges, np.linspace(0.0, 1.0, elite.BINS + 1)
                    ).astype(raw.dtype)
                self.innovations[name] = raw
                fields[attr] = raw
            latent = replace(latent, **fields)
        for name in ("initial", "knots"):
            if op in (name, "joint"):
                record = latent.body()
                self.innovations.update(
                    self.elite.transform(
                        {"operator": name, "latent": record}, parent_latent.body()
                    )
                )
                latent = replace(
                    latent,
                    **{name: np.array(record[name], dtype=getattr(latent, name).dtype)},
                )
        return latent

    def register(self, row, latent, item, trace):
        if self._delegate:
            return self._delegate.register(row, latent, item, trace)
        initial = self.shared
        if self.domain == "highD":
            if initial and row["eligible"]:
                self.counts[row.get("topology", 0)] += 1
            s = self.state
            idx, parent = row["attempt"], row["parent"]
            s.executed += int(row["eligible"])
            s.fresh += int(row["eligible"] and parent is None)
            usable = (
                row["eligible"]
                and row["world_valid_prefix"]
                and (not row["violation"] or row["Q"])
            )
            if usable:
                s.parents[idx] = item
                s.scores[idx] = row["score"]
                if isinstance(s.pool, policy_alloc.TerminalSetPopulation):
                    s.pool.register_context(idx, row["root_id"], row["score"])
                    if row["Q"]:
                        sig = row["outcome_sha256"]
                        s.signatures.add(sig)
                        s.pool.register(idx, sig)
                elif row["Q"]:
                    s.signatures.add(row["outcome_sha256"])
            s.pool.observe(
                idx if usable else None,
                chain=parent is not None,
                scores=s.scores,
                rng=s.rng,
            )
        else:
            super().register(row, latent, item, trace)
        if not initial:
            score = row["score"] if row["eligible"] else None
            self.elite.observe(row["attempt"], score, self.innovations)


def folder(out_root, group, stage, method, run=RUN):
    domain, planner = supply.GROUPS[group]
    return (
        Path(out_root)
        / domain
        / planner
        / "closed_loop/discovery"
        / stage
        / str(run)
        / method
    )


def _output_root(stage, out_root):
    if stage == "smoke" and (
        out_root is None or Path(out_root).resolve().is_relative_to(supply.REPOSITORY)
    ):
        raise ValueError("冒烟验证须指定仓库外的输出目录")
    return Path(out_root or ADS)


class Campaign(trial.Trial):
    """对齐 supply/discovery/0 的外生种子流与排除集，仅在独立 alignment 目录落盘。"""

    def __init__(self, group, method, *, stage="alignment", limit=None, out_root=None):
        started = perf_counter()
        if group not in GROUPS or method not in METHODS:
            raise ValueError("仅支持 highD 两套 ADS 与 inD 的三类发现对比基线")
        if stage not in ("alignment", "smoke"):
            raise ValueError("未知运行阶段")
        smoke = stage == "smoke"
        self.limit = (trial.PILOT if smoke else trial.LIMIT) if limit is None else limit
        if self.limit <= 0 or (not smoke and self.limit != trial.LIMIT):
            raise ValueError("对齐发现预算固定为每场 450000 物理步")
        domain, planner = supply.GROUPS[group]
        self.domain, self.method = domain, method
        self.arm = NATIVE[method]
        self.path = folder(_output_root(stage, out_root), group, stage, method, RUN)
        self.checkpoint = self.path / "progress.pkl"
        prior = "natural" if method == "natural_clearance" else "tail"
        common = supply._stream(domain, RUN)
        stream = seed(common, prior)
        self.sources = dict(supply.reservations(domain))
        with supply.typed_inputs():
            self.agent = supply.Evaluator(domain, planner)
            if domain == "highD":
                self.src = trial.run.high.source(stream, prior, purpose="repair")[0]
                self.agent.policy.purpose = "repair"
            else:
                self.src = discovery.native_source(domain, prior, stream)
                denied = self.src.denied
                self.sources["native_history"] = denied
        self.forbidden = set.union(*self.sources.values())
        self.endpoint = quota_scale.scales(domain)["evt"][-1]
        initial = (supply.SMOKE_INITIAL if smoke else trial.allocation.INITIAL)[domain]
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
            supply,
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
            "run": RUN,
            "method": method,
            "name": discovery.METHODS[method],
            "world": "M2-Final",
            "purpose": "repair",
            "policy_randomness": "native_per_instance_or_ring_seed",
            "shield": False,
            "weight": self.agent.weight,
            "frequency_hz": 25,
            "blas_threads": 1,
            "limit": self.limit,
            "prior": prior,
            "stream": common,
            "prior_stream": stream,
            "initial": initial if prior == "tail" else 0,
            "width": trial.controls.WIDTH,
            "slots": trial.controls.SLOTS,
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
                raise ValueError("续跑协议与既有记录不一致")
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
            self.allocation = AlignmentAllocation(
                domain, planner, stream, self.arm
            )
            self.allocation.initial = self.spec["initial"]
        self.agent.failures = {r["outcome_sha256"] for r in self.rows if r["F"]}
        self.setup_s += perf_counter() - started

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
            supply.typed_inputs(),
            traffic.integrated_world(self.domain) as factory,
        ):
            if self.domain == "highD":
                self.agent.policy.world_factory = factory
            super().run()
        data = supply.read_csv(self.path / "attempts.csv.gz", low_memory=False)
        discovery_report._ledger(
            data.assign(Q_hb=False), supply.read_csv(self.path / "events.csv.gz"), self.spec
        )
        isolation = discovery.audit(
            data,
            self.sources,
            group=self.spec["group"],
            domain=self.domain,
            planner=self.spec["planner"],
            run=RUN,
            method=self.method,
        )
        assert isolation.overlap.eq(0).all()
        audit_file = self.path / AUDIT
        isolation.to_csv(audit_file, index=False)
        files = [
            "protocol.json",
            "attempts.csv.gz",
            "events.csv.gz",
            "progress.pkl",
            AUDIT,
            *(f"traces/{i:06}.pkl.gz" for i in data.loc[data.F, "attempt"]),
        ]
        freeze(
            self.path / "receipt.json",
            {name: sha256(self.path / name) for name in files},
        )
        return data


def _metrics(path, group, method, source_stage):
    spec = json.loads((path / "protocol.json").read_text())
    receipt = json.loads((path / "receipt.json").read_text())
    attempts = supply.read_csv(path / "attempts.csv.gz", low_memory=False)
    for name, digest in receipt.items():
        if sha256(path / name) != digest:
            raise ValueError(f"发现归档摘要不符 {path / name}")
    audit_name = AUDIT if (path / AUDIT).exists() else (
        supply.AUDIT if (path / supply.AUDIT).exists() else discovery.AUDIT
    )
    audit = supply.read_csv(path / audit_name)
    assert audit.overlap.eq(0).all()
    failures = attempts[attempts.F].drop_duplicates("outcome_sha256")
    witnessed = failures[failures.Q]
    coverage = SubmodularCoverage()
    for row in failures.itertuples():
        shape = pd.read_pickle(path / "traces" / f"{row.attempt:06}.pkl.gz")["shape"]
        coverage.add(row.root_id, (row.risk_band, row.causal_class), shape)
    summary = coverage.summary()
    root_counts = failures.root_id.value_counts()
    max_share = float(root_counts.max() / len(failures)) if len(failures) else 0.0
    scale_counts = {
        f"covered_{r:g}m": int(summary["per_radius_counts"][r]) for r in RADII
    }
    domain, planner = supply.GROUPS[group]
    return {
        "group": group,
        "domain": domain,
        "planner": planner,
        "run": int(spec["run"]),
        "method": method,
        "source_stage": source_stage,
        "physical_steps": int(attempts.physical_steps.sum()),
        "overlap": int(audit.overlap.sum()),
        "F": int(len(failures)),
        "Q": int(len(witnessed)),
        "unique_roots": int(failures.root_id.nunique()),
        "covered_cells_12": int(summary["covered_cells"]),
        "max_single_root_share": max_share,
        "utility_F": float(coverage.utility()),
        **scale_counts,
        "stream": spec["stream"],
    }


def summarize(out_root=ADS, *, verify=False):
    """严格分离五套 ADS 首轮 run 0 同口径主表与 exiD/rounD 三轮均值佐证表。"""
    out_root = Path(out_root)
    run0_rows = []
    for group, (domain, _) in supply.GROUPS.items():
        for method in ALL_METHODS:
            if method == "adaptive_default":
                path = supply.folder(group, out_root) / "discovery/0"
                stage = "supply"
            elif group in ("exiD", "rounD"):
                path = discovery.folder(out_root, domain, "development", 0, method)
                stage = "development"
            else:
                path = folder(out_root, group, "alignment", method, 0)
                stage = "alignment"
            if not (path / "receipt.json").exists():
                raise FileNotFoundError(f"缺少首轮封存记录: {path}")
            run0_rows.append(_metrics(path, group, method, stage))
    run0_table = pd.DataFrame(run0_rows)
    assert len(run0_table) == len(supply.GROUPS) * len(ALL_METHODS)

    dest = out_root / "dataset_comparison/closed_loop"
    report_table(dest / "discovery_alignment_run0_summary.csv", run0_table, verify=verify)

    # exiD 与 rounD 既有 3 轮均值独立另表保存，绝不与 n=1 主表混列直比。
    dev_path = dest / "discovery_development_summary.csv"
    if verify or dev_path.exists():
        dev = pd.read_csv(dev_path)
        keep = dev[dev.method.isin(ALL_METHODS)].copy()
        report_table(dest / "discovery_exid_round_3round_summary.csv", keep, verify=verify)
    return run0_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run", help="运行单场对齐发现基线（run 0）")
    run_cmd.add_argument("group", choices=GROUPS)
    run_cmd.add_argument("method", choices=METHODS)
    run_cmd.add_argument("--stage", choices=("alignment", "smoke"), default="alignment")
    run_cmd.add_argument("--limit", type=int)
    run_cmd.add_argument("--out-root", type=Path)

    sum_cmd = sub.add_parser("summarize", help="汇总分离口径的 run 0 主表与 3 轮佐证表")
    sum_cmd.add_argument("--out-root", type=Path, default=ADS)
    sum_cmd.add_argument("--verify", action="store_true", help="只读复算并核对两张封存发现表")

    args = parser.parse_args()
    if args.command == "summarize":
        table = summarize(args.out_root, verify=args.verify)
        print(table.to_string(index=False))
        return
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    job = Campaign(
        args.group,
        args.method,
        stage=args.stage,
        limit=args.limit,
        out_root=args.out_root,
    )
    data = job.run()
    print(
        json.dumps(
            {
                "group": args.group,
                "method": args.method,
                "physical_steps": job.used,
                "overlap": 0,
                "F": int(data.new_failure.sum()),
                "Q": int(data[data.Q].outcome_sha256.nunique()),
                "seconds": job.elapsed,
                "setup_seconds": job.setup_s,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
