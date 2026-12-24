"""Paired development, formal and repair streams under the original step meter."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

from ads.comparison import acceptance, matching_policy
from ads.comparison import discovery_trial as trial
from ads.comparison.protocol import DOMAINS, SEED, TABLES, freeze, seed, sha256
from ads.failure_search import matching, matching_allocation

GROUPS = trial.run.GROUPS
DESIGN = TABLES / "matching_design.json"
FORMAL = ("natural_gap", "fresh", "highest_risk", "full", *matching_allocation.METHODS)
ARMS = {
    "development": (*FORMAL, "cem"),
    "formal": FORMAL,
    "supply": ("fresh", "full", "constrained"),
}
ROUNDS = {"development": 3, "formal": 14, "supply": 3}
STAGES = tuple(ROUNDS)
IDENTITY_TYPES = dict.fromkeys(
    (
        *trial.KEYS,
        "proposal",
        "reference_sha256",
        "reference_seed",
        "outcome_sha256",
        "outcome_hash",
        "tested_root",
        "policy_random_id",
    ),
    str,
)
PURPOSE = {"development": "development", "formal": "search", "supply": "repair"}


def groups(stage):
    return ("exiD", "rounD") if stage == "development" else tuple(GROUPS)


def root(domain):
    return trial.controls.location(domain, "tail").parents[1] / "matching"


def path(group, stage, index, arm):
    domain, planner = GROUPS[group]
    return root(domain) / stage / planner / str(index) / arm


def jobs(stage):
    for i in range(ROUNDS[stage]):
        for group in groups(stage):
            for arm in ARMS[stage]:
                yield group, stage, i, arm


def identities(table):
    values = set()
    for column in trial.KEYS:
        if column in table:
            values.update(table[column].dropna().astype(str))
    return values


def keys(file):
    return identities(
        pd.read_csv(
            file,
            dtype=IDENTITY_TYPES,
            low_memory=False,
            usecols=lambda k: k in trial.KEYS,
        )
    )


def held_out(domain):
    panel = acceptance.inputs(domain, 7500)
    reserved = identities(panel)
    quota = pd.read_csv(TABLES / "quota_roster.csv", dtype=IDENTITY_TYPES)
    reserved.update(identities(quota[quota.domain == domain]))
    for f in (TABLES / f"{domain}_conditional_knots").glob("*.csv"):
        reserved.update(keys(f))
    if domain == "exiD":
        reserved.update(keys(Path("results/ads/exiD/carl/handback/failures.csv")))
        old_dev = pd.read_csv("results/ads/exiD/challenge/selection.csv", dtype=str)
        for field in ("instance", "root", "exogenous"):
            reserved.update(old_dev[field].dropna())
    return reserved


def historical(domain):
    seen = trial.previous(domain, "formal")
    for p in root(domain).parent.glob("formal/*/*/*/attempts.csv.gz"):
        seen.update(keys(p))
    for p in root(domain).parent.glob("formal/*/*/*/progress.pkl"):
        if not (p.parent / "attempts.csv.gz").exists():
            saved = pd.read_pickle(p)
            seen.update(identities(pd.DataFrame(saved["rows"])))
    seen.update(held_out(domain))
    return seen


def register():
    legacy = TABLES / "discovery_design.json"
    previous = json.loads(legacy.read_text())
    assert (
        previous["rounds"] == ROUNDS["formal"]
        and previous["steps"] == trial.LIMIT == 450000
    )
    assert previous["primary"] == "failure_distinct" and previous["master"] == SEED
    assert previous["selected"] == "adaptive" and previous["alpha"] == trial.rules.ALPHA
    for name, module in (
        ("source", trial),
        ("allocation", trial.allocation),
        ("decision", trial.rules),
    ):
        assert previous[name] == sha256(Path(module.__file__))
    pilot = Path("results/ads/exiD/carl/handback/student_resolution.csv")
    validation = Path(
        "results/hierarchical_world_model/dataset_comparison/paired_validation.csv"
    )
    gate = pd.read_csv(validation).query("panel=='Val' and arm=='Paired-Emp'")
    assert set(gate.domain) == set(DOMAINS) and gate.promote.eq(False).all()
    assert pd.read_csv(pilot).groupby("panel").arm.nunique().to_dict() == {
        "development": 6,
        "training": 6,
    }
    modules = (
        trial,
        trial.run,
        trial.controls,
        trial.allocation,
        trial.rules,
        matching,
        matching_allocation,
        matching_policy,
        matching_policy.elite,
        trial.run.high,
        trial.run.run,
        trial.controls.curves,
        trial.allocation.search,
    )
    files = [
        Path(__file__),
        Path(__file__).with_name("matching_report.py"),
        Path(__file__).with_name("discovery_tables.py"),
        validation,
        legacy,
        acceptance.SIZE,
        pilot,
        *[Path(m.__file__) for m in modules],
    ]
    files.extend(
        sorted(validation.parents[1].glob("*/paired_feasibility/validation.csv"))
    )
    common = {
        seed("physical", GROUPS[g][0], f"matching/{stage}", i)
        for stage in STAGES
        for g, _, i, _ in jobs(stage)
    }
    assert len(common) == sum(
        ROUNDS[s] * len({GROUPS[g][0] for g in groups(s)}) for s in STAGES
    )
    freeze(
        DESIGN,
        {
            "master": SEED,
            "arms": {k: list(v) for k, v in ARMS.items()},
            "rounds": ROUNDS,
            "generation_roles": PURPOSE,
            "policy_randomness": "per-instance development CRN within disjoint stage streams",
            "steps": trial.LIMIT,
            "primary": previous["primary"],
            "alpha": previous["alpha"],
            "traffic": "Emp",
            "shield": False,
            "formal_steps": len(list(jobs("formal"))) * trial.LIMIT,
            "classes": {k: list(v) for k, v in matching.MANEUVERS.items()},
            "forms": [list(x) for x in matching.FORMS],
            "period_steps": [25, 50],
            "time": "(ads_steps - 1) // period",
            "coverage_m": [0.25, 0.5, 1.0, 2.0, 4.0],
            "matching": "one edge per distinct witnessed behaviour, first completion, alternating paths",
            "window": matching_allocation.WINDOW,
            "prior_attempts": 1,
            "prior_steps": matching_allocation.PRIOR_STEPS,
            "prior_failure": matching_allocation.PRIOR_FAILURE,
            "prior_qualified": matching_allocation.PRIOR_QUALIFIED,
            "update": "every proposal, uniform residual exploration until all actions sampled within phase",
            "exploration": "preserve original fresh floor, joint and uniform mutation mass",
            "comparisons": "14 round sign test vs each other arm, ties count against wins, max p <= 0.01",
            "screen": "retain all fixed arms regardless of development ranking; no retuning",
            "claim": "require preserved F, improved coverage, independent advantage over default and offline matching",
            "coverage_gate": "positive paired total difference vs full at both match periods and 1 m witnessed coverage; report all five radii",
            "downstream_gate": "D_minimal both valid and worst 99% upper limits below zero vs Base, Natural-Keep-Only, B_minimal, C_minimal",
            "sources": {str(f): sha256(f) for f in files},
        },
    )
    for d in DOMAINS:
        file = root(d) / "reserved.csv.gz"
        if not file.exists():
            file.parent.mkdir(exist_ok=True, parents=True)
            values = sorted(map(str, historical(d)))
            pd.DataFrame({"identity": values}).to_csv(
                file, index=False, compression={"method": "gzip", "mtime": 0}
            )
        freeze(
            root(d) / "protocol.json",
            {"design": sha256(DESIGN), "reserved": sha256(file)},
        )


def verify(domain):
    protocol = json.loads((root(domain) / "protocol.json").read_text())
    assert protocol["design"] == sha256(DESIGN)
    spec = json.loads(DESIGN.read_text())
    assert all(sha256(Path(k)) == v for k, v in spec["sources"].items())
    reserved = root(domain) / "reserved.csv.gz"
    assert sha256(reserved) == protocol["reserved"]
    return set(pd.read_csv(reserved, dtype=str).identity)


def exclusions(domain, stage):
    reserved = verify(domain)
    for earlier in STAGES[: STAGES.index(stage)]:
        for job in jobs(earlier):
            if GROUPS[job[0]][0] == domain:
                reserved.update(keys(path(*job) / "attempts.csv.gz"))
    return reserved


class Campaign(trial.Trial):
    def __init__(self, group, stage, index, arm):
        if (
            group not in groups(stage)
            or not 0 <= index < ROUNDS[stage]
            or arm not in ARMS[stage]
        ):
            raise ValueError("Unregistered arm or repetition")
        domain, planner = GROUPS[group]
        reserved = exclusions(domain, stage)
        generator = partial(trial.run.high.source, purpose=PURPOSE[stage])
        with (
            patch.object(trial, "previous", return_value=reserved),
            patch.object(trial.run.high, "source", generator),
        ):
            super().__init__(group, f"matching/{stage}", index, arm, None)
        if domain == "highD":
            assert self.src.purpose == PURPOSE[stage]
            self.src.draw_indices.update(
                {r["root_id"]: r["draw"] for r in self.rows if "draw" in r}
            )
        assert self.path == path(group, stage, index, arm)
        if not self.checkpoint.exists():
            self.allocation = matching_policy.Allocation(
                domain, planner, self.spec["prior_stream"], arm
            )
            self.allocation.initial = self.spec["initial"]
        assert self.allocation.arm == arm
        seal = {
            "design": sha256(DESIGN),
            "trial": sha256(self.path / "protocol.json"),
            "exclusions": hashlib.sha256(
                "\n".join(sorted(reserved)).encode()
            ).hexdigest(),
        }
        freeze(self.path / "isolation.json", seal)

    def run(self):
        super().run()
        assert self.used == trial.LIMIT
        admitted = [r for r in self.rows if r["admitted"]]
        assert not identities(pd.DataFrame(admitted)).intersection(self.forbidden)
        if self.arm == "constrained":
            assert all(
                r["expected_f"] >= r["baseline_f"] - 1e-12
                for r in self.rows
                if r.get("cold") is False
            )
        assert (
            len(matching.offline(self.rows).left)
            == len(self.allocation.reward.graph.left)
            or self.arm in trial.RANK
        )
        freeze(
            self.path / "receipt.json",
            {
                f: sha256(self.path / f)
                for f in (
                    "protocol.json",
                    "isolation.json",
                    "attempts.csv.gz",
                    "events.csv.gz",
                    "progress.pkl",
                )
            },
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "register"))
    parser.add_argument("group", nargs="?", choices=GROUPS)
    parser.add_argument("index", nargs="?", type=int)
    parser.add_argument("arm", nargs="?", choices=ARMS["development"])
    args = parser.parse_args()
    if args.stage == "register":
        register()
    else:
        Campaign(**vars(args)).run()
