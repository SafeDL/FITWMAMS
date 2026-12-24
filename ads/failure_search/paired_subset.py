"""Risk-subset comparator with finite witness qualification as a shared gate.

Elites seed short conditional pCN chains; rejected/unsolved proposals retain the
previous qualified state. This is a discovery comparator, not an unbiased rare
event probability estimator: the bounded, cached witness solver is history based.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class RiskSubsetPopulation:
    elite_fraction: float = 0.1

    def __post_init__(self):
        if not 0 < self.elite_fraction < 1:
            raise ValueError("subset elite fraction must lie in (0,1)")
        self.initial = []
        self.population = []
        self.current = []
        self.next_population = []
        self.threshold = 0.0
        self.level = 0
        self.cursor = 0
        self.target_size = 0

    def start(self, scores, rng):
        if self.current:
            return
        if not self.initial:
            return
        self.population = list(self.initial)
        self.target_size = len(self.population)
        self._level(scores, rng)

    def _level(self, scores, rng):
        values = [scores[i] for i in self.population]
        self.threshold = max(
            self.threshold, float(np.quantile(values, 1 - self.elite_fraction))
        )
        eligible = [i for i in self.population if scores[i] >= self.threshold]
        number = min(
            len(eligible), max(1, math.ceil(self.target_size * self.elite_fraction))
        )
        # Random tie handling avoids an identity-based preference among failures.
        indices = rng.choice(len(eligible), size=number, replace=False)
        self.current = [eligible[int(j)] for j in indices]
        self.next_population = list(self.current)
        self.cursor = 0
        self.level += 1

    def parent(self):
        return self.current[self.cursor % len(self.current)] if self.current else None

    def observe(self, proposed, *, chain, scores, rng):
        if not self.current:
            if proposed is not None:
                self.initial.append(proposed)
            return
        if chain:
            index = self.cursor % len(self.current)
            if proposed is not None and scores[proposed] >= self.threshold:
                self.current[index] = proposed
            if self.target_size == 1:
                self.population = list(self.current)
                self._level(scores, rng)
                return
            self.next_population.append(self.current[index])
            self.cursor += 1
            if len(self.next_population) >= self.target_size:
                self.population = self.next_population[: self.target_size]
                self._level(scores, rng)
        elif proposed is not None and scores[proposed] >= self.threshold:
            # The common independent-prior floor also refreshes a qualified
            # conditional state. Below-threshold roots remain metric records.
            self.current[int(rng.integers(len(self.current)))] = proposed

    def state(self):
        return {
            k: getattr(self, k)
            for k in (
                "elite_fraction",
                "initial",
                "population",
                "current",
                "next_population",
                "threshold",
                "level",
                "cursor",
                "target_size",
            )
        }


class TerminalSetPopulation(RiskSubsetPopulation):
    """At saturation, give each frozen, distinct parent one attempt per round."""

    def __init__(self, elite_fraction=0.1, *, exploration_slots=0):
        if not 0 <= exploration_slots < 16:
            raise ValueError("exploration slots must leave terminal parents")
        self.exploration_slots = exploration_slots
        super().__init__(elite_fraction)

    def __post_init__(self):
        super().__post_init__()
        self.failure_hashes = {}
        self.failure_order = []
        self.pending = []
        self.terminal = False
        self.terminal_rounds = 0
        self.contexts = {}
        self.context_order = []
        self.parent_visits = {}

    def register_context(self, identity, root, score):
        if identity not in self.contexts:
            self.context_order.append(identity)
        self.contexts[identity] = [root, float(score)]

    def _exploratory_round(self, rng):
        # Terminal parents and nonterminal probes have separate capacities.
        # A collision cannot evict a high-risk root from its short-chain slot.
        failures = self._distinct(self.failure_order)
        by_root = {}
        for identity in failures:
            root = self.contexts[identity][0]
            by_root.setdefault(root, []).append(identity)
        candidates = []
        roots = list(by_root)
        round_visits = {}
        while roots and len(candidates) < 16 - self.exploration_slots:
            least = min(self.parent_visits.get(r, 0) + round_visits.get(r, 0) for r in roots)
            choices = [r for r in roots if self.parent_visits.get(r, 0) + round_visits.get(r, 0) == least]
            root = choices[int(rng.integers(len(choices)))]
            choices = by_root[root]
            identity = choices.pop(int(rng.integers(len(choices))))
            candidates.append(identity)
            round_visits[root] = round_visits.get(root, 0) + 1
            if not choices:
                roots.remove(root)
        failed_roots = {self.contexts[i][0] for i in self.failure_order}
        nonterminal = [i for i in self.context_order
                       if self.contexts[i][1] < 1 and self.contexts[i][0] not in failed_roots]
        if nonterminal:
            probes = {}
            for identity in nonterminal:
                root, score = self.contexts[identity]
                if root not in probes or score >= self.contexts[probes[root]][1]:
                    probes[root] = identity
            # Each independent root contributes once to the risk quantile.
            # Repeated variants must not raise the entry threshold for new roots.
            cutoff = min(.5, float(np.quantile([self.contexts[i][1] for i in probes.values()], .75)))
            probes = {root: identity for root, identity in probes.items()
                      if self.contexts[identity][1] >= cutoff}
            roots = sorted(probes, key=lambda r: (self.parent_visits.get(r, 0), r))
            candidates.extend(probes[r] for r in roots[:self.exploration_slots])
        self.population = list(candidates)
        self.current = [candidates[int(i)] for i in rng.permutation(len(candidates))]
        self.next_population, self.pending = [], []
        self.cursor = 0
        self.level += 1
        self.terminal_rounds += 1

    def register(self, identity, failure_hash):
        # Registration occurs only after this execution has full V/F/S/L.
        if identity not in self.failure_hashes:
            self.failure_hashes[identity] = failure_hash
            self.failure_order.append(identity)

    def restore_chronology(self, identities):
        order = list(dict.fromkeys(identities))
        if set(order) != set(self.failure_hashes):
            raise ValueError("qualification chronology does not cover the saved registry")
        self.failure_order = order

    def _distinct(self, identities):
        earliest = {}
        for identity in self.failure_order:
            earliest.setdefault(self.failure_hashes[identity], identity)
        hashes = dict.fromkeys(self.failure_hashes[i] for i in identities)
        return [earliest[h] for h in hashes]

    def _round(self, identities, rng):
        if self.exploration_slots:
            return self._exploratory_round(rng)
        candidates = self._distinct(identities)
        if len(candidates) > self.target_size:
            indices = rng.choice(len(candidates), size=self.target_size, replace=False)
            candidates = [candidates[int(i)] for i in indices]
        self.population = list(candidates)
        self.current = [candidates[int(i)] for i in rng.permutation(len(candidates))]
        self.next_population = []
        self.pending = []
        self.cursor = 0
        self.level += 1
        self.terminal_rounds += 1

    def _level(self, scores, rng):
        threshold = max(self.threshold, float(np.quantile(
            [scores[i] for i in self.population], 1 - self.elite_fraction
        )))
        if threshold < 1:
            return super()._level(scores, rng)
        self.threshold, self.terminal = 1.0, True
        eligible = [i for i in self.population if scores[i] == 1]
        self._round(eligible, rng)

    def observe(self, proposed, *, chain, scores, rng):
        if not self.terminal:
            return super().observe(proposed, chain=chain, scores=scores, rng=rng)
        if proposed is not None and scores[proposed] == 1:
            if proposed not in self.failure_hashes:
                raise ValueError("terminal parents require full executed qualification")
            self.pending.append(proposed)
        if chain:
            if self.exploration_slots:
                parent = self.parent()
                root = self.contexts[parent][0]
                self.parent_visits[root] = self.parent_visits.get(root, 0) + 1
                if proposed is not None and scores[parent] < 1 and scores[proposed] >= scores[parent]:
                    self.current[self.cursor % len(self.current)] = proposed
            self.cursor += 1
            if self.cursor >= len(self.current):
                self._round(self.population + self.pending, rng)

    def state(self):
        return {**super().state(), **{key: getattr(self, key) for key in (
            "failure_hashes", "failure_order", "pending", "terminal", "terminal_rounds"
        )}, **{key: getattr(self, key) for key in (
            "exploration_slots", "contexts", "context_order", "parent_visits"
        )}}
