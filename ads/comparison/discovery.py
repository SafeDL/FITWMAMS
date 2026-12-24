"""Single-response, physically metered development searches for exiD and rounD."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from ads.carl.exiD import diagnostic_search as lane
from ads.common.cross_domain_search import mutate
from ads.comparison.protocol import freeze, sha256
from ads.failure_search import discovery_budget
from ads.failure_search.discovery_budget import DiscoveryBudget
from ads.flow_planner.rounD import diagnostic_search as ring

DOMAINS = {"exiD": lane, "rounD": ring}
ARMS = ("adaptive", "fresh", "half", "fitted")
LIMIT = 450_000
SIGNATURE = {"exiD": "outcome_sha256", "rounD": "outcome_hash"}


def observe_budget(budget, domain, dest, row):
    action = (
        "shared"
        if row["operator"] == "shared"
        else ("fresh" if row["parent"] is None else "local")
    )
    shape = None
    if row["Q"]:
        path = dest / "traces" / f"{row['attempt']:06}.pkl.gz"
        shape = pd.read_pickle(path)["shape"]
    budget.observe(
        action,
        row["physical_steps"],
        row["root_id"],
        failed=row["F"],
        witnessed=row[SIGNATURE[domain]] if row["Q"] else None,
        shape=shape,
    )


def folder(domain, stage, run):
    return DOMAINS[domain].ROOT / "discovery" / stage / str(run)


def fit(domain):
    source = folder(domain, "fit", 0) / "arms/adaptive"
    spec, values = pd.read_pickle(source / "progress.pkl")
    assert spec["purpose"] == "discovery/fit" and values["state"].cost == LIMIT
    records = values["rows"] if domain == "rounD" else values["state"].rows
    budget = DiscoveryBudget()
    for row in records:
        observe_budget(budget, domain, source, row)
    try:
        share = budget.fit()
    except ValueError:
        share = None
    return {
        "stream": spec["stream"],
        "fresh_share": share,
        "steps": budget.steps,
        "gains": {k: v.tolist() for k, v in budget.gains.items()},
        "attempts": sha256(source / "attempts.csv.gz"),
    }


class Development:
    def __init__(self, domain, stage, run, arm):
        module = DOMAINS[domain]
        assert module.LIMIT == LIMIT
        self.domain = domain
        self.budget = DiscoveryBudget()
        version = fit(domain) if stage == "screen" else None
        if arm == "fitted" and version["fresh_share"] is None:
            raise ValueError("Insufficient fitting support. Keep adaptive.")
        self.share = {
            "adaptive": None,
            "fresh": 1.0,
            "half": 0.5,
            "fitted": version["fresh_share"] if version else None,
        }[arm]
        # Use the same native allocator, generator and initialization for all arms.
        super().__init__(f"discovery/{stage}", run, "adaptive")
        self.arm = arm
        self.dest = folder(domain, stage, run) / "arms" / arm
        self.path = self.dest / "progress.pkl"
        (self.dest / "traces").mkdir(parents=True, exist_ok=True)
        if version:
            assert version["stream"] != self.spec["stream"]
            prior = pd.read_csv(
                folder(domain, "fit", 0) / "arms/adaptive/attempts.csv.gz",
                low_memory=False,
            )
            if domain == "exiD":
                for key in (
                    "root_id",
                    "root_sha256",
                    "exogenous_sha256",
                    "instance_id",
                ):
                    self.denied.update(prior[key].dropna())
            else:
                for k, col in ring.fresh_search.FIELDS.items():
                    self.denied[k].update(prior[col].dropna())
        self.spec = dict(
            self.spec,
            arm=arm,
            share=self.share,
            fit=version,
            stages=["background", "ads", "witness"],
            joint_cap=0,
            device=torch.cuda.get_device_name(),
            driver=sha256(Path(__file__)),
            allocator=sha256(Path(discovery_budget.__file__)),
        )
        freeze(self.dest / "protocol.json", self.spec)
        if self.path.exists():
            spec, values = pd.read_pickle(self.path)
            if spec != self.spec:
                raise ValueError("Execution changed during a sealed campaign")
            vars(self).update(values)
            for row in self.records:
                observe_budget(self.budget, domain, self.dest, row)

    @property
    def records(self):
        return self.rows if self.domain == "rounD" else self.state.rows

    def observe(self, *args):
        row, meter, trace = args[-3:]
        # The legacy campaign uses hits exclusively to schedule dual-response audits.
        # Disable that branch for this attempt without changing qualification or credit.
        root = row["root_id"]
        first = root not in self.hits
        self.hits.add(root)
        try:
            super().observe(*args)
        finally:
            if first and not row["F"]:
                self.hits.remove(root)
            row["first_failure"] = first and row["F"]
        if self.domain == "exiD" and row["Q"] and not row["qualified"]:
            assert row["outcome_sha256"] in self.state.outcomes
            row.update(score=self.exposure_score, duplicate_outcome=True)

    def propose(self):
        if not self.started or self.share is None:
            return super().propose()
        parent = self.state.pool.parent()
        action = self.budget.next_action(self.share, has_parent=parent is not None)
        if action == "fresh":
            return self.fresh()
        phase = "terminal" if self.state.pool.terminal else "progress"
        return self.local(parent, phase)

    def attempt(self):
        super().attempt()
        row = self.records[-1]
        assert not (row["replay_steps"] or row["det_steps"] or row["joint_steps"])
        assert not row["Q"] or row["F"]
        observe_budget(self.budget, self.domain, self.dest, row)


class Exid(Development, lane.Campaign):
    def policy_run(self, entry, mode):
        world, calls = super().policy_run(entry, mode)
        assert mode == "Emp"
        if world.first_violation is not None:
            risk = (
                lane.search.exposure(world)
                if lane.search.safe_background(world)
                else 0.0
            )
            self.exposure_score = min(0.98, risk / max(1.0, risk + 0.1))
        return world, calls

    def fresh(self):
        z = lane.search.draw_prior(self.prior.integers(self.flow.count), self.prior)
        return z, lane.search.content_digest(z.body()), None, "fresh", "progress"

    def local(self, parent, phase):
        s = self.state
        p = s.alloc.probabilities(phase)
        op = s.rng.choice(list(p), p=list(p.values())).item()
        root, old = s.latents[parent]
        return mutate(old, op, s.rng), root, parent, op, phase


class Roundabout(Development, ring.Campaign):
    def fresh(self):
        z = ring.base.draw_latents(self.prior).to_record()
        root = ring.base.json_hash([self.stream, z])
        ref = f"joint-{self.stream}-prior-{self.draw}"
        self.draw += 1
        return dict(
            operator="fresh",
            parent=None,
            phase="progress",
            latent=z,
            root_id=root,
            reference_identity=ref,
            policy_random_id=root,
        )

    def local(self, parent, phase):
        s = self.state
        p = s.allocator.probabilities(phase)
        op = s.random.choice(list(p), p=list(p.values())).item()
        src = s.cases[parent]
        z = ring.base.mutate(ring.base.Latents.from_record(src["latent"]), op, s.random)
        ref = src["reference_identity"]
        if op in ("reference", "joint"):
            ref = f"joint-{self.stream}-{self.arm}-{len(self.rows)}"
        return dict(
            operator=op,
            parent=parent,
            phase=phase,
            latent=z.to_record(),
            root_id=src["root_id"],
            reference_identity=ref,
            policy_random_id=src["policy_random_id"],
        )


def execute(domain, stage, run, arm):
    if stage == "fit" and (arm != "adaptive" or run != 0):
        raise ValueError("Only the first adaptive stream is used to fit the split")
    start = perf_counter()
    campaign = (Exid if domain == "exiD" else Roundabout)(domain, stage, run, arm)
    if (campaign.dest / "attempts.csv.gz").exists():
        assert campaign.state.cost == LIMIT
        return
    campaign.run()
    assert campaign.state.cost == LIMIT
    print(domain, stage, run, arm, perf_counter() - start, campaign.budget.steps)
    if stage == "fit":
        print(fit(domain))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("stage", choices=("fit", "screen"))
    parser.add_argument("run", type=int, choices=range(3), nargs="?", default=0)
    parser.add_argument("arm", choices=ARMS, nargs="?", default="adaptive")
    torch.set_num_threads(1)
    execute(**vars(parser.parse_args()))
