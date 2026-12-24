"""Paired discovery trials. Charge intake before any ranking or policy call."""

import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.comparison import discovery
from ads.comparison import discovery_allocation as allocation
from ads.comparison import discovery_decision as rules
from ads.comparison import prior_controls as controls
from ads.comparison import prior_evaluation as run
from ads.comparison.highD import retention_pool
from ads.comparison.physical_budget import Exhausted
from ads.comparison.protocol import SEED, TABLES, freeze, seed, sha256
from ads.comparison.risk_challenge import levels

PILOT = 15000
LIMIT = 450000
RANK = {"natural_gap": "gap", "highest_risk": "risk"}
KEYS = (
    "root_id",
    "root_sha256",
    "exogenous_sha256",
    "instance_id",
    "physical_key",
    "reference_identity",
    "policy_stream",
)


def previous(domain, stage):
    root = controls.location(domain, "tail").parent.parent
    sources = list(root.glob("controls/*/admission.csv"))
    if domain == "highD":
        sources.extend(
            [run.high.modes.DEST / "streams.csv", retention_pool.ROOT / "roots.csv"]
        )
    else:
        sources.extend(
            p
            for p in root.parent.rglob("attempts.csv.gz")
            if not {"pilot_steps", "formal", "transfer"}.intersection(p.parts)
        )
    if stage != "transfer":
        sources.extend(root.glob("transfer/*/*/*/attempts.csv.gz"))
    if stage == "formal":
        sources.extend(root.glob("pilot_steps/*/*/*/attempts.csv.gz"))
    denied = retention_pool.historical() if domain == "highD" else set()
    if domain == "inD":
        for part in allocation.urban.reservations()[0]:
            denied.update(part)
    for p in sources:
        data = pd.read_csv(
            p,
            usecols=lambda c: c in (*KEYS, "root", "physical", "instance", "exogenous"),
            low_memory=False,
        )
        for col in data:
            denied.update(data[col].dropna())
    return denied


def ordered(batch, rank):
    x = pd.DataFrame(batch)
    if not x.admitted.any():
        return []
    indices = controls.select(x)[rank]
    return [batch[i] for i in indices]


class Trial:
    def __init__(self, group, stage, index, arm, share):
        start = perf_counter()
        domain, planner = run.GROUPS[group]
        prior = "natural" if arm == "natural_gap" else "tail"
        self.limit = PILOT if stage == "pilot_steps" else LIMIT
        self.domain = domain
        self.arm = arm
        self.agent = run.Evaluator(domain, planner)
        common = seed("physical", domain, stage, index)
        stream = seed(common, prior)
        self.src = (
            run.high.source(stream, prior)[0]
            if domain == "highD"
            else controls.curves.source(domain, prior, stream)
        )
        self.forbidden = previous(domain, stage)
        model, _ = levels(domain)
        self.endpoint = model.u - model.beta / model.xi if model.xi < 0 else np.inf
        self.path = (
            controls.location(domain, prior).parent.parent
            / stage
            / planner
            / str(index)
            / arm
        )
        initial = (
            allocation.INITIAL[domain]
            if stage != "pilot_steps"
            else {"highD": 8, "exiD": 7, "inD": 5, "rounD": 8}[domain]
        )
        self.spec = {
            "master": SEED,
            "stream": common,
            "prior_stream": stream,
            "domain": domain,
            "planner": planner,
            "stage": stage,
            "run": index,
            "arm": arm,
            "limit": self.limit,
            "share": share,
            "prior": prior,
            "width": controls.WIDTH,
            "slots": controls.SLOTS,
            "weight": self.agent.weight,
            "shield": False,
            "initial": initial if prior == "tail" else 0,
            "device": torch.cuda.get_device_name(),
            "source": {
                p.name: sha256(p)
                for p in [
                    Path(__file__),
                    *(
                        Path(m.__file__)
                        for m in (
                            allocation,
                            controls,
                            controls.curves,
                            run,
                            run.run,
                            run.high,
                            rules,
                        )
                    ),
                ]
            },
        }
        freeze(self.path / "protocol.json", self.spec)
        self.allocation = allocation.Allocation(
            domain, planner, stream, arm == "full", share
        )
        self.allocation.initial = self.spec["initial"]
        self.rows = []
        self.events = []
        self.owners = {}
        self.seen = set()
        self.used = 0
        self.batch = 0
        self.checkpoint = self.path / "progress.pkl"
        if self.checkpoint.exists():
            saved = pd.read_pickle(self.checkpoint)
            if saved.pop("spec") != self.spec:
                raise ValueError("Campaign specification changed")
            rng = saved.pop("generator")
            if domain == "highD":
                self.src.index = rng
            else:
                self.src.draws, self.src.rng.bit_generator.state = rng
            vars(self).update(saved)
        self.setup_s = getattr(self, "setup_s", 0.0) + perf_counter() - start
        self.elapsed = getattr(self, "elapsed", 0.0)

    def save(self):
        state = {
            k: vars(self)[k]
            for k in (
                "spec",
                "rows",
                "events",
                "owners",
                "seen",
                "used",
                "batch",
                "allocation",
            )
        }
        state["elapsed"] = self.elapsed
        state["setup_s"] = self.setup_s
        state["generator"] = (
            self.src.index
            if self.domain == "highD"
            else (self.src.draws, self.src.rng.bit_generator.state)
        )
        tmp = self.checkpoint.with_suffix(".pending")
        with tmp.open("wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(self.checkpoint)

    def pay(self, row, meter):
        paid = sum(meter.paid.values())
        assert self.used + paid + meter.remaining == self.limit
        assert paid == sum(r["steps"] for r in meter.runs)
        for phase in ("background", "ads", "witness"):
            steps = meter.paid[phase]
            if steps:
                # The native outcome may also report this stage. The meter owns the ledger.
                row[phase + "_steps"] = steps
                self.events.append(
                    (row["attempt"], phase, self.used, steps, self.used + steps)
                )
                self.used += steps
        row["physical_steps"] = (
            row["background_steps"] + row["ads_steps"] + row["witness_steps"]
        )

    def admit(self, ranked):
        start = perf_counter()
        row = {
            "attempt": len(self.rows),
            "batch": self.batch,
            "reason": "projection",
            "admitted": False,
            "outcome_sha256": None,
            "f_at": None,
            "q_at": None,
            "collision": False,
            "offroad": False,
            "maneuver": None,
            "selected": False,
            "eligible": False,
            "score": 0.0,
            "F": False,
            "Q": False,
            "background_steps": 0,
            "ads_steps": 0,
            "witness_steps": 0,
            "physical_steps": 0,
            "intake_at": self.used,
            "sort_s": 0.0,
            "execute_s": 0.0,
        }
        if ranked:
            row.update(parent=None, phase="progress", operator="ranked")
            if self.domain == "highD":
                latent = {}
            else:
                latent, row["root_id"] = self.src.sample()
        else:
            latent = self.allocation.propose(self.src, row)
        meter = self.agent.meter(self.limit - self.used)
        item = None
        try:
            if self.domain == "highD":
                item = run.high.draw(self.src, meter, row, **latent)
            else:
                item = self.src.prepare(latent, row, meter)
        except Exhausted:
            assert not meter.remaining
            row.update(reason="budget_censored", censored_stage="background")
        self.pay(row, meter)
        if item is not None:
            root = row["root_id"]
            keys = [row[k] for k in KEYS if k in row]
            if (
                self.forbidden.intersection(keys)
                or any(self.owners.get(v, root) != root for v in keys)
                or row["instance_id"] in self.seen
            ):
                row["reason"] = "identity_overlap"
                item = None
            else:
                self.owners.update(dict.fromkeys(keys, root))
                self.seen.add(row["instance_id"])
                row.update(
                    admitted=True,
                    reason="unselected",
                    outside_support=row["risk"] >= self.endpoint,
                )
        row["intake_s"] = perf_counter() - start
        self.rows.append(row)
        return row, latent, item

    def execute(self, row, item):
        start = perf_counter()
        row.update(selected=True, before=self.used)
        trace = {}
        meter = self.agent.meter(self.limit - self.used)
        try:
            self.agent.execute(item, meter, row, trace)
        except Exhausted:
            assert not meter.remaining
            row.update(reason="budget_censored", censored_stage=meter.stage)
        self.pay(row, meter)
        if row["eligible"]:
            assert row["violation"] == (row["collision"] or row["offroad"])
            assert row["F"] == (row["violation"] and row["world_valid_prefix"])
        if row["F"]:
            assert row["f_at"] == row["before"] + row["ads_steps"]
            trace.update(runs=meter.runs, entry=controls.encode(self.domain, item))
            path = self.path / "traces" / f"{row['attempt']:06}.pkl.gz"
            path.parent.mkdir(exist_ok=True)
            pd.to_pickle(
                trace,
                path,
                compression={"method": "gzip", "compresslevel": 1, "mtime": 0},
            )
        if row["Q"]:
            assert row["F"] and row["q_at"] == self.used and "original" in trace
        row.update(execute_s=perf_counter() - start, after=self.used)
        return trace

    def advance(self):
        rank = RANK.get(self.arm)
        if rank and (self.arm == "natural_gap" or not self.allocation.shared):
            batch = []
            items = {}
            for _ in range(controls.WIDTH):
                row, _, item = self.admit(True)
                batch.append(row)
                items[row["attempt"]] = item
                if self.used == self.limit:
                    return
            start = perf_counter()
            selected = ordered(batch, rank)
            batch[-1]["sort_s"] = perf_counter() - start
            for i, row in enumerate(selected):
                row["rank"] = i + 1
                if self.used < self.limit:
                    self.execute(row, items[row["attempt"]])
                else:
                    row.update(
                        reason="budget_censored", censored_stage="ads", selected=True
                    )
        else:
            row, latent, item = self.admit(False)
            trace = self.execute(row, item) if item is not None else {}
            self.allocation.register(row, latent, item, trace)
        self.batch += 1

    def run(self):
        if (self.path / "attempts.csv.gz").exists():
            assert self.used == self.limit
            return
        start = perf_counter()
        previous = start
        while self.used < self.limit:
            self.advance()
            if len(self.rows) >= 10000 and self.rows[-10000]["intake_at"] == self.used:
                raise RuntimeError("10,000 proposals without a physical step")
            if self.batch % 50 == 0 or self.used == self.limit:
                self.elapsed += perf_counter() - previous
                previous = perf_counter()
                self.save()
                print(
                    self.domain,
                    self.arm,
                    len(self.rows),
                    self.used,
                    perf_counter() - start,
                    flush=True,
                )
        table = pd.DataFrame(self.rows)
        table["setup_s"] = self.setup_s
        table["wall_s"] = self.elapsed
        events = pd.DataFrame(
            self.events, columns=["attempt", "phase", "start", "paid", "end"]
        )
        assert table.physical_steps.sum() == events.paid.sum() == self.limit
        assert np.array_equal(events.start, events.end.shift(fill_value=0))
        assert not (table.Q & ~table.F).any()
        events.to_csv(self.path / "events.csv.gz", index=False)
        table.drop(columns="latent", errors="ignore").to_csv(
            self.path / "attempts.csv.gz", index=False, mode="x"
        )


def choice():
    data = pd.read_csv(TABLES / "discovery_cost.csv")
    selected, checks = rules.screen(data[data.stage == "screen"])
    saved = pd.read_csv(TABLES / "discovery_selection.csv")
    assert saved.selected.eq(selected).all()
    pd.testing.assert_frame_equal(
        saved.drop(columns="selected"), checks, check_dtype=False
    )
    return selected


def transfer(group):
    trial = Trial(group, "transfer", 0, "full", None)
    trial.run()
    budget = allocation.DiscoveryBudget()
    for row in trial.rows:
        action = (
            "shared"
            if row["operator"] == "shared"
            else "fresh"
            if row["parent"] is None
            else "local"
        )
        trajectory = None
        if row["Q"]:
            trajectory = pd.read_pickle(
                trial.path / "traces" / f"{row['attempt']:06}.pkl.gz"
            )["shape"]
        budget.observe(
            action,
            row["physical_steps"],
            row["root_id"],
            failed=row["F"],
            witnessed=row["outcome_sha256"] if row["Q"] else None,
            shape=trajectory,
        )
    freeze(
        trial.path / "fit.json",
        {
            "source": sha256(trial.path / "attempts.csv.gz"),
            "steps": budget.steps,
            "share": budget.fit(),
        },
    )


def allocation_share(group, arm, version):
    if arm != "full" or version == "adaptive":
        return None
    if version == "half":
        return 0.5
    d, planner = run.GROUPS[group]
    if d in discovery.DOMAINS:
        return discovery.fit(d)["fresh_share"]
    path = controls.location(d, "tail").parent.parent / "transfer" / planner / "0/full"
    lock = json.loads((path / "fit.json").read_text())
    assert lock["source"] == sha256(path / "attempts.csv.gz")
    return lock["share"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=tuple(run.GROUPS))
    p.add_argument("arm", choices=rules.FORMAL)
    p.add_argument("stage", choices=("pilot_steps", "transfer", "formal"))
    p.add_argument("index", type=int, nargs="?", default=0)
    torch.set_num_threads(1)
    args = p.parse_args()
    selected = choice()
    if args.stage == "transfer":
        assert (
            selected == "fitted"
            and args.group not in discovery.DOMAINS
            and args.arm == "full"
            and not args.index
        )
        transfer(args.group)
    else:
        if args.stage == "formal":
            spec = json.loads((TABLES / "discovery_design.json").read_text())
            assert spec["selected"] == selected and spec["source"] == sha256(
                Path(__file__)
            )
            assert spec["steps"] == LIMIT and 0 <= args.index < spec["rounds"]
        else:
            assert args.index == 0
        Trial(
            args.group,
            args.stage,
            args.index,
            args.arm,
            allocation_share(args.group, args.arm, selected),
        ).run()
