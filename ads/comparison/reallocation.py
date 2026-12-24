"""Estimate the value of returning to an unhit root on a disjoint development run."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.comparison.protocol import freeze, sha256

SMOOTH_STEPS = 1500
EXPLORE = 0.1
MAX_VISITS = 3
ACTIONS = ("structure", "initial", "knots", "reference", "joint")


def scenario(r):
    return str(
        r.get("prefix_turn", r.get("maneuver", r.get("topology", "unknown")))
    ), "high" if r["score"] >= 0.5 else "low"


def observations(rows, *, ring):
    hits = set()
    parents = []
    visits = Counter()
    for idx, r in enumerate(rows):
        key = r["root_id"]
        if r["parent"] is not None:
            parent = parents[r["parent"]]
            assert parent["root_id"] == key
            group = scenario(parent)
            action = r["operator"]
            valid = (
                key not in hits
                and visits[key] < MAX_VISITS
                and parent["world_valid_prefix"]
            )
            visits[key] += 1
        else:
            action = "fresh"
            group = ("unobserved", "new")
            valid = r["operator"] != "shared"
        if not ring or r["eligible"]:
            parents.append(r)
        if valid:
            yield {
                "attempt": idx,
                "action": action,
                "maneuver": group[0],
                "state": group[1],
                "cost": r["physical_steps"],
                "gain": int(r["D"]),
            }
        if r["F"]:
            hits.add(key)


def estimate(examples):
    frame = pd.DataFrame(examples)
    totals = frame.groupby("action")[["cost", "gain"]].sum()
    prior = totals.gain / totals.cost
    stats = []
    for (op, maneuver, state), x in frame.groupby(["action", "maneuver", "state"]):
        cost = int(x.cost.sum())
        if not cost:
            continue
        rate = (x.gain.sum() + SMOOTH_STEPS * prior.at[op]) / (cost + SMOOTH_STEPS)
        stats.append(
            {
                "action": op,
                "maneuver": maneuver,
                "state": state,
                "attempts": len(x),
                "cost": cost,
                "gain": int(x.gain.sum()),
                "prior": float(prior.at[op]),
                "rate": float(rate),
            }
        )
    return stats


def register(root, dest, ring):
    paths = [root / "development/0" / arm for arm in ("adaptive", "fresh")]
    controls = []
    for path in paths:
        totals = pd.read_csv(path / "attempts.csv.gz", low_memory=False)
        assert totals.physical_steps.sum() == 450000
        controls.append(totals.groupby("root_id")[["F", "D"]].any().sum())
    adaptive, fresh = controls
    if adaptive.F >= fresh.F or adaptive.D > fresh.D:
        raise ValueError("No development trigger for changing allocation")
    spec, values = pd.read_pickle(paths[0] / "progress.pkl")
    rows = values["rows"] if ring else values["state"].rows
    if ring:
        for r in rows:
            if r["eligible"]:
                snapshot = pd.read_pickle(
                    paths[0] / "traces" / f"{r['attempt']:06}.pkl.gz"
                )["Emp"]
                r["maneuver"] = turn(snapshot["states"])
    fit = estimate(list(observations(rows, ring=ring)))
    frozen = {
        "source": sha256(Path(__file__)),
        "fit_stream": spec["stream"],
        "sealed": [sha256(p / "attempts.csv.gz") for p in paths],
        "smooth_steps": SMOOTH_STEPS,
        "random_exploration": EXPLORE,
        "max_visits": MAX_VISITS,
        "high_score": 0.5,
        "updates": "fixed from development/0; completed prefix only for eligibility",
        "cells": fit,
    }
    path = dest / "allocation.json"
    if path.exists():
        # The fit was sealed before the first proposal. Compare all fitted values.
        frozen["source"] = json.loads(path.read_text())["source"]
    freeze(path, frozen)
    return {(x["action"], x["maneuver"], x["state"]): x["rate"] for x in fit}


def choose(rows, ring, rates, rng):
    # Only the best already observed clean, non-failing state per root is eligible.
    fresh = rates["fresh", "unobserved", "new"]
    visits = Counter()
    unhit = {}
    hits = set()
    for r in rows:
        root = r["root_id"]
        if r["parent"] is not None:
            visits[root] += 1
        if r["F"]:
            hits.add(root)
    parents = [r for r in rows if r["eligible"]] if ring else rows
    for i, r in enumerate(parents):
        key = r["root_id"]
        if (
            key in hits
            or visits[key] >= MAX_VISITS
            or not r["eligible"]
            or not r["world_valid_prefix"]
        ):
            continue
        if key not in unhit or r["score"] > parents[unhit[key]]["score"]:
            unhit[key] = i
    options = []
    for i in unhit.values():
        r = parents[i]
        for op in ACTIONS:
            u = rates.get((op, *scenario(r)))
            if u is not None:
                options.append((u, r["score"], -visits[r["root_id"]], i, op))
    if not options:
        return None
    if rng.random() < EXPLORE:
        return options[rng.integers(len(options))][-2:]
    best = max(options)
    if best[0] <= fresh:
        return None
    return best[-2:]


def turn(states):
    heading = states[min(5, len(states) - 1), 0, 2] - states[0, 0, 2]
    diff = np.arctan2(np.sin(heading), np.cos(heading))
    return "left" if diff > 0.01 else "right" if diff < -0.01 else "through"


def exid(arm, rates):
    from ads.carl.exiD import diagnostic_search as d
    from ads.common.cross_domain_search import mutate

    class Development(d.Campaign):
        def policy_run(self, entry, mode):
            world, calls = super().policy_run(entry, mode)
            if (
                mode == "Emp"
                and self.arm == "adaptive"
                and world.first_violation is not None
            ):
                risk = (
                    d.search.exposure(world) if d.search.safe_background(world) else 0.0
                )
                self.exposure_score = min(0.98, risk / max(1.0, risk + 0.1))
            return world, calls

        def observe(self, latent, row, meter, trace):
            super().observe(latent, row, meter, trace)
            if self.arm == "adaptive" and row["Q"] and not row["qualified"]:
                # A repeated outcome earns Q on its own evidence, but is not a new elite.
                assert row["outcome_sha256"] in self.state.outcomes
                row.update(score=self.exposure_score, duplicate_outcome=True)

        def propose(self):
            if not self.started or self.arm != "reallocated":
                return super().propose()
            s = self.state
            selection = choose(s.rows, False, rates, s.rng)
            phase = "terminal" if s.pool.terminal else "progress"
            if selection is None:
                z = d.search.draw_prior(
                    self.prior.integers(self.flow.count), self.prior
                )
                return z, d.search.content_digest(z.body()), None, "fresh", phase
            parent, op = selection
            s.alloc.probabilities(phase)
            root, z = s.latents[parent]
            assert root not in self.hits
            return mutate(z, op, s.rng), root, parent, op, phase

    c = Development("allocation", 0, arm)
    if arm == "reallocated" and not c.state.rows:
        c.state = d.search.Search("adaptive", c.state.rng, d.LIMIT)
    return c


def roundabout(arm, rates):
    from ads.flow_planner.rounD import diagnostic_search as d

    class Development(d.Campaign):
        def observe(self, row, meter, trace):
            super().observe(row, meter, trace)
            if row["eligible"]:
                row["prefix_turn"] = turn(trace["Emp"]["states"])

        def propose(self):
            if not self.started or self.arm != "reallocated":
                return super().propose()
            state = self.state
            selection = choose(self.rows, True, rates, state.random)
            if selection is None:
                latent = d.base.draw_latents(self.prior).to_record()
                root = d.base.json_hash([self.stream, latent])
                ref = f"joint-{self.stream}-prior-{self.draw}"
                self.draw += 1
                return {
                    "operator": "fresh",
                    "parent": None,
                    "phase": "progress",
                    "root_id": root,
                    "policy_random_id": root,
                    "reference_identity": ref,
                    "latent": latent,
                }
            parent, op = selection
            state.allocator.probabilities(
                "terminal" if state.pool.terminal else "progress"
            )
            src = state.cases[parent]
            root = src["root_id"]
            assert root not in self.hits
            latent = d.base.mutate(
                d.base.Latents.from_record(src["latent"]), op, state.random
            )
            ref = src["reference_identity"]
            if op in ("reference", "joint"):
                ref = f"joint-{self.stream}-{self.arm}-{len(self.rows)}"
            return {
                "operator": op,
                "parent": parent,
                "phase": "terminal" if state.pool.terminal else "progress",
                "root_id": root,
                "policy_random_id": root,
                "reference_identity": ref,
                "latent": latent.to_record(),
            }

    return Development("allocation", 0, arm)


def run(domain, arm):
    from ads.comparison.search_support import ROOTS

    root = ROOTS[domain]
    rates = register(root, root / "allocation/0", domain == "rounD")
    campaign = (exid if domain == "exiD" else roundabout)(arm, rates)
    if (
        arm in ("adaptive", "reallocated")
        and not (campaign.dest / "execution.json").exists()
    ):
        freeze(
            campaign.dest / "execution.json",
            {
                "allocator": sha256(Path(__file__)),
                "allocation": sha256(campaign.dest.parent / "allocation.json"),
                "source": sha256(
                    Path(sys.modules[campaign.__class__.__mro__[1].__module__].__file__)
                ),
            },
        )
    campaign.run()


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(*sys.argv[1:])
