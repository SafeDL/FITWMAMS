"""Cost-normalized qualified-output credit for whole-block proposal allocation.

Recent qualified-output credit is shared across semantic strata, with separate
nonterminal/terminal histories. Mixture weights are independent of coordinates
within a chosen risk layer and frozen for eight completed mutation attempts.
This component alone establishes no search advantage or stationary MCMC law.
"""

import math
from collections import deque

import numpy as np

from hierarchical_world_model.src.randomness import WORLD_RANDOM_BLOCKS


PHASES = ("progress", "terminal")
CHOICES = ("joint", *WORLD_RANDOM_BLOCKS)


class OperatorAllocation:
    def __init__(
        self, blocks, *, reference_cost_s, window=32, epsilon=0.15,
        batch_size=8, joint_fraction=0.2,
    ):
        self.blocks = tuple(blocks)
        if (
            not self.blocks
            or not all(isinstance(name, str) and name for name in self.blocks)
            or len(set(self.blocks)) != len(self.blocks)
            or "joint" in self.blocks
        ):
            raise ValueError("distinct single-block names are required")
        if not math.isfinite(reference_cost_s) or reference_cost_s <= 0:
            raise ValueError("reference cost must be finite and positive")
        if (
            type(window) is not int or type(batch_size) is not int
            or window < 1 or batch_size < 1
            or not 0 < epsilon < 1 or not 0 < joint_fraction < 1
        ):
            raise ValueError("invalid allocation configuration")
        self.reference_cost_s = float(reference_cost_s)
        self.window, self.epsilon = int(window), float(epsilon)
        self.batch_size, self.joint_fraction = int(batch_size), float(joint_fraction)
        self.history = {
            phase: {name: deque(maxlen=self.window) for name in self.blocks}
            for phase in PHASES
        }
        self.completed_mutations = 0
        self.frozen_batch = -1
        self.frozen_probabilities = None

    def _table(self, phase):
        rates = {
            name: (1 + sum(u for u, _ in values))
            / (self.reference_cost_s + sum(c for _, c in values))
            for name in self.blocks
            for values in (self.history[phase][name],)
        }
        total = sum(rates.values())
        probabilities = {"joint": self.joint_fraction}
        probabilities.update({
            name: (1 - self.joint_fraction) * (
                self.epsilon / len(self.blocks) + (1 - self.epsilon) * rate / total
            )
            for name, rate in rates.items()
        })
        return probabilities

    def probabilities(self, phase):
        if phase not in PHASES:
            raise ValueError("unknown risk phase")
        batch = self.completed_mutations // self.batch_size
        if batch != self.frozen_batch:
            self.frozen_probabilities = {p: self._table(p) for p in PHASES}
            self.frozen_batch = batch
        return dict(self.frozen_probabilities[phase])

    def record(self, phase, operator, *, utility, complete_cost_s):
        if phase not in PHASES or operator not in (*self.blocks, "joint"):
            raise ValueError("unknown phase or operator")
        if self.frozen_probabilities is None:
            raise ValueError("select a frozen proposal mixture before recording credit")
        if not math.isfinite(utility) or not 0 <= utility <= 2:
            raise ValueError("qualified discovery credit must lie in [0, 2]")
        if not math.isfinite(complete_cost_s) or complete_cost_s <= 0:
            raise ValueError("complete mutation cost must be finite and positive")
        if operator != "joint":
            self.history[phase][operator].append((float(utility), float(complete_cost_s)))
        # Joint proposals keep their fixed share but participate in batch time.
        self.completed_mutations += 1

    def state(self):
        return {
            "schema": "qualified_operator_allocation_v1",
            "blocks": list(self.blocks),
            "reference_cost_s": self.reference_cost_s,
            "window": self.window,
            "epsilon": self.epsilon,
            "batch_size": self.batch_size,
            "joint_fraction": self.joint_fraction,
            "completed_mutations": self.completed_mutations,
            "frozen_batch": self.frozen_batch,
            "frozen_probabilities": (
                {phase: dict(q) for phase, q in self.frozen_probabilities.items()}
                if self.frozen_probabilities is not None else None
            ),
            "history": {
                phase: {name: [list(pair) for pair in rows] for name, rows in values.items()}
                for phase, values in self.history.items()
            },
        }

    @classmethod
    def from_state(cls, state):
        if state["schema"] != "qualified_operator_allocation_v1":
            raise ValueError("unknown allocation state schema")
        allocation = cls(**{
            name: state[name] for name in (
                "blocks", "reference_cost_s", "window", "epsilon", "batch_size", "joint_fraction"
            )
        })
        completed, batch = state["completed_mutations"], state["frozen_batch"]
        if (
            type(completed) is not int or completed < 0
            or type(batch) is not int or not -1 <= batch <= completed // allocation.batch_size
        ):
            raise ValueError("invalid saved allocation counters")
        history = state["history"]
        if set(history) != set(PHASES):
            raise ValueError("invalid saved risk phases")
        for values in history.values():
            if set(values) != set(allocation.blocks):
                raise ValueError("invalid saved operator names")
            for rows in values.values():
                if len(rows) > allocation.window or any(
                    len(row) != 2 or not math.isfinite(row[0]) or not 0 <= row[0] <= 2
                    or not math.isfinite(row[1]) or row[1] <= 0 for row in rows
                ):
                    raise ValueError("invalid saved operator feedback")
        tables = state["frozen_probabilities"]
        if (tables is None) != (batch == -1):
            raise ValueError("saved proposal mixture is inconsistent with its batch")
        if tables is not None:
            if set(tables) != set(PHASES):
                raise ValueError("invalid saved proposal phases")
            floor = (1 - allocation.joint_fraction) * allocation.epsilon / len(allocation.blocks)
            for table in tables.values():
                if (
                    set(table) != {*allocation.blocks, "joint"}
                    or any(not math.isfinite(q) or q <= 0 for q in table.values())
                    or not math.isclose(sum(table.values()), 1, abs_tol=1e-12)
                    or not math.isclose(table["joint"], allocation.joint_fraction, abs_tol=1e-12)
                    or any(table[name] < floor - 1e-12 for name in allocation.blocks)
                ):
                    raise ValueError("invalid saved proposal probabilities")
        allocation.completed_mutations = state["completed_mutations"]
        allocation.frozen_batch = state["frozen_batch"]
        allocation.frozen_probabilities = (
            {phase: dict(q) for phase, q in tables.items()} if tables is not None else None
        )
        allocation.history = {
            phase: {
                name: deque(history[phase][name], maxlen=allocation.window)
                for name in allocation.blocks
            }
            for phase in PHASES
        }
        return allocation


def propose_allocated(omega, probabilities, *, beta, rng):
    if set(probabilities) != set(CHOICES):
        raise ValueError("the allocation must retain every original block and joint kernel")
    weights = np.asarray([probabilities[name] for name in CHOICES], dtype=float)
    if (
        not np.isfinite(weights).all() or np.any(weights <= 0)
        or not math.isclose(float(weights.sum()), 1, rel_tol=0, abs_tol=1e-12)
        or not 0 < beta <= 1
    ):
        raise ValueError("invalid proposal probabilities or pCN scale")
    uniform = float(rng.random())
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0
    operator = CHOICES[int(np.searchsorted(cumulative, uniform, side="right"))]
    blocks = WORLD_RANDOM_BLOCKS if operator == "joint" else (operator,)
    proposal, selected, seeds = omega, {}, {}
    for name in blocks:
        seed = int(rng.integers(0, 2**63 - 1))
        proposal = proposal.mutate(
            "scenario" if name == "scenario_uniform" else name,
            beta=beta,
            seed=seed,
        )
        selected[name] = np.arange(np.asarray(getattr(omega, name)).size).tolist()
        seeds[name] = seed
    return proposal, {
        "operator": "qualified_credit_allocation",
        "kernel_kind": "joint" if operator == "joint" else "block",
        "beta": beta,
        "joint_fraction": float(probabilities["joint"]),
        "allocation_operator": operator,
        "probabilities": {name: float(probabilities[name]) for name in CHOICES},
        "selection_uniform": uniform,
        "selected_probability": float(probabilities[operator]),
        "selected_coordinates": selected,
        "mutation_seeds": seeds,
    }


class DualFeedback:
    """Paired reward ledgers on the actual path; neither ledger creates new trials."""

    def __init__(self):
        self.allocators = {}
        self.physical = set()
        self.cells = set()
        self.different = False
        self.max_probability_difference = 0.0

    def tables(self, reference_cost):
        if not self.allocators:
            self.allocators = {kind: OperatorAllocation(
                WORLD_RANDOM_BLOCKS, reference_cost_s=reference_cost
            ) for kind in ("qualified", "collision")}
        tables = {kind: {p: a.probabilities(p) for p in PHASES}
                  for kind, a in self.allocators.items()}
        delta = max(abs(tables["qualified"][p][j] - tables["collision"][p][j])
                    for p in PHASES for j in tables["qualified"][p])
        self.max_probability_difference = max(self.max_probability_difference, delta)
        self.different |= delta > 1e-12
        return tables, delta

    def collision_reward(self, digest, cell, known):
        new = digest not in self.physical
        reward = float(new) * (1 + int(known and cell not in self.cells))
        if new:
            self.physical.add(digest)
            if known:
                self.cells.add(cell)
        return reward

    def record(self, phase, operator, qualified, collision, cost):
        for kind, utility in (("qualified", qualified), ("collision", collision)):
            self.allocators[kind].record(
                phase, operator, utility=utility, complete_cost_s=cost
            )
        self.tables(self.allocators["qualified"].reference_cost_s)

    def state(self):
        return dict(allocators={k: a.state() for k, a in self.allocators.items()},
                    physical=sorted(self.physical), cells=sorted(self.cells),
                    different=self.different,
                    max_probability_difference=self.max_probability_difference)

    @classmethod
    def from_state(cls, state):
        result = cls()
        result.allocators = {k: OperatorAllocation.from_state(a)
                             for k, a in state["allocators"].items()}
        result.physical, result.cells = set(state["physical"]), set(state["cells"])
        result.different = state["different"]
        result.max_probability_difference = state["max_probability_difference"]
        return result
