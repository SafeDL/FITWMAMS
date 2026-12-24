"""Physical input strata and cost-aware subset search state.

Strata describe modeled actors before ADS execution. Executed behavior is
classified separately and never inferred from a Flow slot or reference plan.
"""

import math
from collections import deque

import numpy as np


def input_semantics(states, valid, dimensions, geometry):
    states, valid, dimensions = map(np.asarray, (states, valid, dimensions))
    if not np.isfinite(states[valid]).all() or not valid[0]:
        return {"stratum": "unknown", "roles": [], "alongside": False}
    # This search uses the frozen straight-road generator. A curved road needs
    # longitudinal projections rather than world-x role assignment.
    if any(np.ptp(np.asarray(line)[:, 1]) > 1e-5 for line in geometry.centerlines):
        return {"stratum": "unknown", "roles": [], "alongside": False}
    ego_lane = geometry.nearest_lane(states[0, :2])
    adjacent = {geometry.adjacent_lane(ego_lane, side) for side in (-1, 1)} - {None}
    front, rear, neighbor = False, False, False
    roles = []
    for slot in np.flatnonzero(valid[1:]) + 1:
        lane = geometry.nearest_lane(states[slot, :2])
        dx = float(states[slot, 0] - states[0, 0])
        length = float((dimensions[slot, 0] + dimensions[0, 0]) / 2)
        relation = "front" if dx > length else "rear" if dx < -length else "alongside"
        side = (
            "same" if lane == ego_lane else "adjacent" if lane in adjacent else "other"
        )
        front |= side == "same" and relation == "front"
        rear |= side == "same" and relation == "rear"
        neighbor |= side == "adjacent"
        roles.append(
            {
                "slot": int(slot),
                "lane": int(lane),
                "side": side,
                "relation": relation,
                "bumper_gap_m": abs(dx) - length,
                "relative_speed_mps": float(states[slot, 2] - states[0, 2]),
            }
        )
    return {
        "stratum": f"F{int(front)}R{int(rear)}A{int(neighbor)}",
        "roles": roles,
        "alongside": any(r["relation"] == "alongside" for r in roles),
        "context_scope": "modeled_actors_only_real_omissions_unknown",
    }


def instance_semantics(instance):
    event = instance.event
    return input_semantics(
        event.initial_states, event.valid, event.vehicle_dimensions, event.geometry
    )


class StratumPopulation:
    def __init__(self, *, capacity=16, minimum=4, batch=8, elite_fraction=0.25):
        self.capacity, self.minimum, self.batch = capacity, minimum, batch
        self.elite_fraction = elite_fraction
        self.members, self.chain = [], []
        self.threshold, self.level, self.executions = 0.0, 0, 0
        self.cursor = 0

    def parent(self):
        return self.chain[self.cursor % len(self.chain)] if self.chain else None

    def observe(self, identity, *, score, parent, executed, scores, rng):
        accepted = identity is not None and score >= self.threshold
        if accepted:
            if parent is not None:
                self.chain[self.cursor % len(self.chain)] = identity
            if identity not in self.members:
                self.members.append(identity)
            if len(self.members) > self.capacity:
                # Remove a random minimum-score member, avoiding lexical ties.
                minimum = min(scores[i] for i in self.members)
                tied = [i for i in self.members if scores[i] == minimum]
                self.members.remove(tied[int(rng.integers(len(tied)))])
        if parent is not None:
            self.cursor += 1
        self.executions += int(executed)
        if (
            executed
            and self.executions % self.batch == 0
            and len(self.members) >= self.minimum
        ):
            self.threshold = max(
                self.threshold,
                float(
                    np.quantile(
                        [scores[i] for i in self.members], 1 - self.elite_fraction
                    )
                ),
            )
            self.members = [i for i in self.members if scores[i] >= self.threshold]
            self.chain = [
                self.members[int(j)]
                for j in rng.integers(len(self.members), size=self.capacity)
            ]
            self.level += 1
            self.cursor = 0
        return accepted

    def state(self):
        return dict(vars(self))


class StratumScheduler:
    def __init__(self, strata, *, adaptive, window=32, epsilon=0.15):
        self.strata = tuple(sorted(set(strata)))
        self.adaptive, self.window, self.epsilon = adaptive, window, epsilon
        self.history = {h: deque(maxlen=window) for h in self.strata}
        self.attempts = 0
        self.reference_cost = None

    def choose(self, rng):
        unseen = [h for h in self.strata if not self.history[h]]
        if unseen:
            return unseen[int(rng.integers(len(unseen)))]
        if not self.adaptive or rng.random() < self.epsilon:
            return self.strata[int(rng.integers(len(self.strata)))]
        indices = {h: self.index(h) for h in self.strata}
        best = max(indices.values())
        tied = [h for h in self.strata if indices[h] == best]
        return tied[int(rng.integers(len(tied)))]

    def index(self, stratum):
        history = self.history[stratum]
        n = len(history)
        return (
            sum(r for r, _ in history) + math.sqrt(2 * n * math.log1p(self.attempts))
        ) / (sum(c for _, c in history) + self.reference_cost)

    def record(self, stratum, reward, cost):
        if (
            not math.isfinite(reward)
            or reward < 0
            or not math.isfinite(cost)
            or cost <= 0
        ):
            raise ValueError("invalid stratum reward or complete cost")
        self.history[stratum].append((float(reward), float(cost)))
        self.attempts += 1

    def state(self):
        return {
            "strata": list(self.strata),
            "adaptive": self.adaptive,
            "window": self.window,
            "epsilon": self.epsilon,
            "reference_cost": self.reference_cost,
            "attempts": self.attempts,
            "history": {h: list(v) for h, v in self.history.items()},
        }
