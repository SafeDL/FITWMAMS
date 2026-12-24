"""Keep native pools and operators, with a separate random stream for fresh roots."""

import math
from collections import Counter
from unittest.mock import patch

import numpy as np

from ads.comparison.curved_intake import lane, ring, search
from ads.comparison.protocol import seed
from ads.failure_search.discovery_budget import DiscoveryBudget
from ads.failure_search.paired_subset import RiskSubsetPopulation, TerminalSetPopulation
from ads.failure_search.terminal_operator_allocation import (
    WORLD_RANDOM_BLOCKS,
    OperatorAllocation,
    propose_allocated,
)
from ads.vector_planner.inD import effective_search as urban

INITIAL = {
    "exiD": lane.SHARED,
    "inD": urban.search.INITIAL_ROOTS,
    "rounD": ring.SHARED,
    "highD": 64,
}


class Straight:
    """The highD risk subset with physical costs and the common Emp witness library."""

    def __init__(self, planner, rng):
        self.rng = rng
        self.pool = (
            TerminalSetPopulation(0.25, exploration_slots=4)
            if planner == "carl"
            else RiskSubsetPopulation(0.25)
        )
        self.alloc = OperatorAllocation(
            WORLD_RANDOM_BLOCKS, reference_cost_s=149 * 0.04
        )
        self.parents = {}
        self.scores = {}
        self.signatures = set()
        self.executed = self.fresh = 0

    def propose(self, row, budget, share):
        if budget is None and self.fresh < math.ceil((self.executed + 1) * 0.2):
            return None
        self.pool.start(self.scores, self.rng)
        idx = self.pool.parent()
        if idx is None or (
            budget is not None and budget.next_action(share, has_parent=True) == "fresh"
        ):
            return None
        phase = (
            "terminal"
            if min(self.pool.threshold, self.scores[idx]) == 1
            else "progress"
        )
        parent = self.parents[idx]
        omega, proposal = propose_allocated(
            parent.event.exogenous_state,
            self.alloc.probabilities(phase),
            beta=0.2,
            rng=self.rng,
        )
        op = proposal["allocation_operator"]
        row.update(
            parent=idx,
            parent_attempt=idx,
            phase=phase,
            operator=op,
            root_id=parent.root_sample_id,
        )
        return {"parent": parent, "omega": omega, "operator": op}

    def register(self, row, item):
        idx, parent = row["attempt"], row["parent"]
        self.executed += int(row["eligible"])
        self.fresh += int(row["eligible"] and parent is None)
        credit = 0.0
        usable = (
            row["eligible"]
            and row["world_valid_prefix"]
            and (not row["violation"] or row["Q"])
        )
        if usable:
            self.parents[idx] = item
            self.scores[idx] = row["score"]
            terminal = isinstance(self.pool, TerminalSetPopulation)
            if terminal:
                self.pool.register_context(idx, row["root_id"], row["score"])
            if row["Q"]:
                signature = row["outcome_sha256"]
                credit = float(signature not in self.signatures)
                self.signatures.add(signature)
                if terminal:
                    self.pool.register(idx, signature)
            elif parent is not None and row["score"] >= self.pool.threshold:
                credit = 0.1 * max(0, row["score"] - self.scores[parent])
        self.pool.observe(
            idx if usable else None,
            chain=parent is not None,
            scores=self.scores,
            rng=self.rng,
        )
        if parent is not None:
            self.alloc.record(
                row["phase"],
                row["operator"],
                utility=credit,
                complete_cost_s=max(0.04, row["physical_steps"] * 0.04),
            )


class Allocation:
    def __init__(self, domain, planner, stream, full, share=None):
        self.domain, self.stream = domain, stream
        self.initial = INITIAL[domain]
        self.counts = Counter()
        self.turn = 0
        self.share = share
        self.budget = DiscoveryBudget() if share is not None else None
        self.state = None
        if not full:
            return
        rng = np.random.default_rng(seed(stream, "operators"))
        ring.register_cost_balancer()
        if domain == "highD":
            self.state = Straight(planner, rng)
        elif domain == "rounD":
            self.state = ring.elite_search.Search(
                "equal_cost_adaptive",
                stream,
                {"cases": []},
                {"initial_credit_per_arm": 0, "rows": []},
                {},
            )
        elif domain == "inD":
            self.state = urban.EffectiveSearch("adaptive", rng)
        else:
            self.state = search.Search("adaptive", rng, 450000)

    @property
    def shared(self):
        return self.counts.total() < self.initial

    def topology(self, count):
        q, r = divmod(self.initial, count)
        for _ in range(count):
            k = self.turn % count
            self.turn += 1
            if self.counts[k] < q + int(k < r):
                return k
        raise ValueError("Initial topology quotas exhausted")

    def propose(self, source, row):
        s = self.state
        row.update(
            operator="shared" if self.shared else "fresh", phase="progress", parent=None
        )
        if self.domain == "highD":
            return (
                {}
                if self.shared or s is None
                else s.propose(row, self.budget, self.share) or {}
            )
        if not self.shared and s is not None:
            if self.budget is not None:
                parent = s.pool.parent()
                if (
                    self.budget.next_action(self.share, has_parent=parent is not None)
                    == "local"
                ):
                    return self.local(s, parent, row)
            elif self.domain == "rounD":
                call = s.draw(1)[0]
                parent = call["parent"]
                if parent is not None:
                    row.update(call, parent_attempt=s.cases[parent]["attempt"])
                    ref = call["reference_identity"]
                    if call["operator"] in ("reference", "joint"):
                        ref = f"local-{self.stream}-{row['attempt']}"
                    return ring.base.Latents.from_record(call["latent"]), ref
            else:
                latent, root, parent, op, phase = s.next(source.rng, source.flow.count)
                row.update(
                    operator=op,
                    root_id=root,
                    parent=parent,
                    parent_attempt=parent,
                    phase=phase,
                )
                if parent is None:
                    source.draws += 1
                return latent
        if self.domain == "rounD":
            latent, root = source.sample()
            row["latent"] = latent[0].to_record()
        else:
            latent, root = source.sample(
                self.topology(source.flow.count) if self.shared else None
            )
        row["root_id"] = root
        return latent

    def local(self, s, parent, row):
        phase = "terminal" if s.pool.terminal else "progress"
        row.update(parent=parent, phase=phase)
        if self.domain == "rounD":
            src = s.cases[parent]
            weights = s.allocator.probabilities(phase)
            op = s.random.choice(list(weights), p=list(weights.values())).item()
            z = ring.base.mutate(
                ring.base.Latents.from_record(src["latent"]), op, s.random
            )
            row.update(
                operator=op,
                parent_attempt=src["attempt"],
                root_id=src["root_id"],
                latent=z.to_record(),
            )
            ref = (
                f"local-{self.stream}-{row['attempt']}"
                if op in ("joint", "reference")
                else src["reference_identity"]
            )
            return z, ref
        p = s.weights(phase) if self.domain == "inD" else s.alloc.probabilities(phase)
        op = s.rng.choice(list(p), p=list(p.values())).item()
        root, old = s.latents[parent]
        row.update(operator=op, root_id=root, parent_attempt=parent)
        return search.mutate(old, op, s.rng)

    def register(self, row, latent, item, trace):
        s = self.state
        initial = self.shared
        if initial and row["eligible"]:
            self.counts[row.get("topology", 0)] += 1
        if s is None:
            return
        if self.budget is not None:
            action = (
                "shared" if initial else ("fresh" if row["parent"] is None else "local")
            )
            self.budget.observe(
                action,
                row["physical_steps"],
                row["root_id"],
                failed=row["F"],
                witnessed=row["outcome_sha256"] if row["Q"] else None,
                shape=trace.get("shape"),
            )
        if self.domain == "highD":
            s.register(row, item)
            return
        cost = row["physical_steps"]
        s.cost += cost
        if self.domain == "rounD":
            row.update(
                qualification_steps=row["background_steps"],
                qualified_failure=row["Q"] and row["outcome_hash"] not in s.dedup,
            )
            if row["eligible"]:
                with patch.object(ring.base, "geometry_row", lambda _: trace["shape"]):
                    credit = s.add(row, row["parent"])
                if row["parent"] is not None:
                    s.allocator.record(
                        row["phase"],
                        row["operator"],
                        utility=credit,
                        complete_cost_s=max(0.04, cost * 0.04),
                    )
            else:
                s.reject(row, row["reason"], max(0.04, cost * 0.04))
            if initial and not self.shared:
                s.pool.start(s.scores, s.random)
        else:
            row["qualified"] = row["Q"] and row["outcome_sha256"] not in s.outcomes
            if row["Q"] and not row["qualified"]:
                row["score"] = row["exposure_score"]
            s.register(
                latent,
                row,
                trace.get("shape"),
                parent=row["parent"],
                phase=row["phase"],
            )
            if initial and not self.shared:
                s.pool.start(s.scores, s.rng)
