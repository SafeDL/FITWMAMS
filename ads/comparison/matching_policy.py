"""Share native subset populations, innovation kernels and fresh streams."""

import math
from dataclasses import replace

import numpy as np

from ads.comparison import discovery_allocation as policy
from ads.comparison.protocol import seed
from ads.failure_search.matching_allocation import METHODS, Rewards, normalize

elite = policy.ring.elite_search


class Allocation(policy.Allocation):
    def __init__(self, domain, planner, stream, arm):
        super().__init__(domain, planner, stream, arm in METHODS or arm == "full")
        self.arm = arm
        self.reward = Rewards(domain, arm)
        self.innovations = None
        if arm == "cem":
            if domain == "rounD":
                self.state = elite.Search(
                    "cem",
                    stream,
                    {"cases": []},
                    {"initial_credit_per_arm": 0, "rows": []},
                    {},
                )
            elif domain == "exiD":
                self.state = policy.search.Search(
                    "uniform_subset",
                    np.random.default_rng(seed(stream, "operators")),
                    450000,
                )
                self.elite = elite.Elite()
            else:
                raise ValueError("CEM belongs only to the two development domains")

    def prior(self, source, row):
        row.update(parent=None, operator="fresh")
        if self.domain == "highD":
            return {}
        value, row["root_id"] = source.sample()
        if self.domain == "rounD":
            row["latent"] = value[0].to_record()
        return value

    def propose(self, source, row):
        if self.shared or self.arm not in METHODS:
            if not self.shared and self.arm == "cem":
                return self.cem(source, row)
            return super().propose(source, row)
        s = self.state
        high = self.domain == "highD"
        ring = self.domain == "rounD"
        rng = s.random if ring else s.rng
        row.update(phase="progress", parent=None)
        if high:
            if s.fresh < math.ceil((s.executed + 1) * 0.2):
                return self.prior(source, row)
            s.pool.start(s.scores, rng)
        parent = s.pool.parent()
        if parent is None:
            return self.prior(source, row)
        if high:
            root = s.parents[parent].root_sample_id
            terminal = min(s.pool.threshold, s.scores[parent]) == 1
        else:
            terminal = s.pool.terminal
            root = s.cases[parent]["root_id"] if ring else s.latents[parent][0]
        phase = "terminal" if terminal else "progress"
        row["phase"] = phase
        weights = (s.allocator if ring else s.alloc).probabilities(phase)
        probs = self.reward.probabilities(
            phase, root, weights, 0.0 if high else 0.25, row
        )
        if rng.random() < probs.pop("fresh"):
            return self.prior(source, row)
        p = normalize(np.array(list(probs.values())))
        row.update(parent=parent, parent_attempt=parent, root_id=root)
        if high:
            item = s.parents[parent]
            omega, move = policy.propose_allocated(
                item.event.exogenous_state,
                dict(zip(probs, p, strict=True)),
                beta=0.2,
                rng=rng,
            )
            row["operator"] = move["allocation_operator"]
            return {"parent": item, "omega": omega, "operator": row["operator"]}
        op = rng.choice(list(probs), p=p).item()
        row["operator"] = op
        if ring:
            src = s.cases[parent]
            latent = policy.ring.base.mutate(
                policy.ring.base.Latents.from_record(src["latent"]), op, rng
            )
            row.update(parent_attempt=src["attempt"], latent=latent.to_record())
            ref = (
                f"local-{self.stream}-{row['attempt']}"
                if op in ("joint", "reference")
                else src["reference_identity"]
            )
            return latent, ref
        return policy.search.mutate(s.latents[parent][1], op, rng)

    def cem(self, source, row):
        s = self.state
        row.update(phase="progress", parent=None)
        if self.domain == "rounD":
            call = s.draw(1)[0]
            row["number"] = call["number"]
            parent = call["parent"]
            if parent is None:
                return self.prior(source, row)
            row.update(call, parent_attempt=s.cases[parent]["attempt"])
            ref = (
                f"local-{self.stream}-{row['attempt']}"
                if call["operator"] in ("reference", "joint")
                else call["reference_identity"]
            )
            return policy.ring.base.Latents.from_record(call["latent"]), ref
        latent, root, parent, op, phase = s.next(source.rng, source.flow.count)
        row.update(
            operator=op, root_id=root, parent=parent, parent_attempt=parent, phase=phase
        )
        self.innovations = {}
        if parent is None:
            source.draws += 1
            return latent
        # Apply the same Gaussian innovation update to exiD's pCN blocks.
        # Structure and size are vectors of categorical uniforms on exiD.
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
        initial = self.shared
        self.reward.observe(row)
        if self.arm == "cem" and self.domain == "rounD":
            s = self.state
            # Uniform subset CEM has no adaptive operator credit. Its native
            # feedback updates the innovation distribution for all proposals.
            if initial and row["eligible"]:
                self.counts[0] += 1
            s.cost += row["physical_steps"]
            row.update(
                qualification_steps=row["background_steps"],
                qualified_failure=row["Q"] and row["outcome_hash"] not in s.dedup,
                result="executed" if row["eligible"] else row["reason"],
            )
            if row["eligible"]:
                with policy.patch.object(
                    policy.ring.base, "geometry_row", lambda _: trace["shape"]
                ):
                    s.add(row, row["parent"])
            else:
                s.reject(row, row["reason"], max(0.04, row["physical_steps"] * 0.04))
            if initial and not self.shared:
                s.pool.start(s.scores, s.random)
            if not initial:
                s.feedback([row])
            return
        super().register(row, latent, item, trace)
        if self.arm == "cem" and not initial:
            score = row["score"] if row["eligible"] else None
            self.elite.observe(row["attempt"], score, self.innovations)
