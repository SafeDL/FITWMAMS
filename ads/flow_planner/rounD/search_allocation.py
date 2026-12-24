"""Use completed physical costs to allocate terminal proposals across roots."""

import math
from collections import Counter, defaultdict, deque

import numpy as np

from ads.failure_search.paired_subset import TerminalSetPopulation


class RootBalancedPopulation(TerminalSetPopulation):
    """Compute the moving risk threshold from per-root maxima."""

    def _level(self, scores, random):
        unique = {}
        for identity in self.population:
            root = self.contexts[identity][0]
            if root not in unique or scores[identity] > scores[unique[root]]:
                unique[root] = identity
        roots = list(unique.values())
        threshold = max(self.threshold, float(np.quantile([scores[i] for i in roots], 1 - self.elite_fraction)))
        self.threshold = threshold
        if threshold >= 1.:
            self.terminal = True
            self._round([i for i in roots if scores[i] == 1.], random)
            return
        eligible = [i for i in roots if scores[i] >= threshold]
        count = min(len(eligible), max(1, math.ceil(self.target_size * self.elite_fraction)))
        self.current = [int(i) for i in random.choice(eligible, size=count, replace=False)]
        self.next_population, self.cursor = list(self.current), 0
        self.level += 1


class CostBalancedRoots(RootBalancedPopulation):
    """Revisit productive roots with an explicit concentration budget."""

    def __init__(self):
        super().__init__(.20, exploration_slots=3)
        self.recent = defaultdict(lambda: deque(maxlen=12))
        self.successes = Counter()
        self.safe_status = set()

    def account(self, root, steps, success):
        if steps:
            self.recent[root].append((int(success), steps))
        if success:
            self.successes[root] += 1

    def rate(self, root):
        evidence = self.recent[root]
        return (1.2 + sum(s for s, _ in evidence)) / (3. + sum(cost / 650. for _, cost in evidence))

    def _exploratory_round(self, rng):
        by_root = defaultdict(list)
        for index in self._distinct(self.failure_order):
            by_root[self.contexts[index][0]].append(index)
        total = sum(self.successes.values())
        chosen, round_counts = [], Counter()
        while len(chosen) < 16 - self.exploration_slots:
            roots = [root for root, values in by_root.items() if values and round_counts[root] < 4
                     and self.successes[root] + round_counts[root] < max(7, int(.22 * total))]
            if not roots:
                break
            posterior = [self.rate(root)**3 / (1 + np.log1p(round_counts[root])) for root in roots]
            weights = np.asarray(posterior) / sum(posterior)
            root = roots[int(rng.choice(len(roots), p=weights))]
            parents = by_root[root]
            # Favor recent successes, with a positive floor for every
            # distinct qualified parent in the same root.
            recency = np.linspace(.5, 1., len(parents))
            selected = int(rng.choice(len(parents), p=recency / recency.sum()))
            chosen.append(parents.pop(selected))
            round_counts[root] += 1
        # A new-root probe requires an executed, still-safe case. An
        # observed collision without a verified response is excluded.
        safe = {}
        for index in self.context_order:
            root, score = self.contexts[index]
            if index in self.safe_status and root not in by_root and (
                    root not in safe or score > self.contexts[safe[root]][1]):
                safe[root] = index
        if safe:
            cutoff = np.quantile([self.contexts[index][1] for index in safe.values()], .65)
            eligible = [root for root, index in safe.items() if self.contexts[index][1] >= cutoff]
            eligible.sort(key=lambda root: (self.parent_visits.get(root, 0), -self.contexts[safe[root]][1], root))
            chosen.extend(safe[root] for root in eligible[:self.exploration_slots])
        if not chosen:
            chosen = self._distinct(self.failure_order)[:1]
        self.population = chosen
        self.current = [chosen[int(index)] for index in rng.permutation(len(chosen))]
        self.next_population, self.pending = [], []
        self.cursor = 0
        self.level += 1
        self.terminal_rounds += 1

    def state(self):
        return {**super().state(), "recent": {root: list(rows) for root, rows in self.recent.items()},
                "successes": dict(self.successes),
                "safe_status": sorted(self.safe_status)}

    def load_costs(self):
        self.recent = defaultdict(lambda: deque(maxlen=12),
                                  {root: deque(rows, maxlen=12) for root, rows in self.recent.items()})
        self.successes = Counter(self.successes)
        self.safe_status = set(self.safe_status)
