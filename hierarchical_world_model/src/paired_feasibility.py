"""Finite-control feasibility under paired whole-path errors.

Controls are constant offsets to a common, integrated tracking sequence.
Units are fractions of the longitudinal and lateral actuator ranges. A
candidate outside an actuator bound is infeasible, never clipped into a
lower-norm candidate. A vote covers the entire forecast, not one tick.
"""

from dataclasses import dataclass
from math import hypot, inf

import numpy as np


@dataclass(frozen=True)
class Rule:
    votes: int = 16
    delta: float = 0.05
    baseline: str = "nominal"
    branch: str = "paired"
    empirical: bool = True

    def __post_init__(self):
        if not isinstance(self.votes, int) or not 1 <= self.votes <= 16:
            raise ValueError("Require 1 to 16 complete paths")
        if not 0 <= self.delta <= 0.1 or self.branch not in ("paired", "single"):
            raise ValueError("Invalid control threshold or branch")
        if self.baseline not in ("nominal", "previous"):
            raise ValueError("Unknown causal baseline")


CONTROLS = tuple(
    sorted(
        (
            (a, s)
            for a in (0.0, -0.05, 0.05, -0.1, 0.1)
            for s in (0.0, -0.025, 0.025)
            if hypot(a, s) <= 0.1
        ),
        key=lambda u: hypot(*u),
    )
)


@dataclass(frozen=True)
class Decision:
    trigger: bool
    preexisting: bool
    infeasible_both: bool
    controls: int
    votes: int


def decide(rule, check, *, audit=False, diagnose=False):
    """check(branch, offset, slice) returns a boolean per whole error pair.

    Only diagnose both infinities when requested. Failure inside the delta
    ball alone cannot certify infeasibility over the full candidate set.
    """
    controls = votes = 0

    def passed(branch, offset, first, end):
        nonlocal votes
        ok = np.asarray(check(branch, offset, slice(first, end)))
        if ok.shape != (end - first,) or ok.dtype != np.bool_:
            raise ValueError("One boolean per complete error pair required")
        votes += len(ok)
        return int(ok.sum())

    def minimum(branch, lower, upper):
        nonlocal controls
        for offset in CONTROLS:
            norm = hypot(*offset)
            if not lower < norm <= upper:
                continue
            controls += 1
            hits = 0
            for start in range(0, 16, 4):
                hits += passed(branch, offset, start, start + 4)
                if hits >= rule.votes:
                    return norm
                if hits + 16 - (start + 4) < rule.votes:
                    break
        return inf

    updated = minimum(1, -1, rule.delta)
    failed = updated == inf
    paired = rule.branch == "paired"
    old_failed = paired and failed and minimum(0, -1, rule.delta) == inf
    both = bool(
        diagnose
        and old_failed
        and minimum(1, rule.delta, inf) == inf
        and minimum(0, rule.delta, inf) == inf
    )
    decision = Decision(failed and not old_failed, old_failed, both, controls, votes)
    if audit:
        distance = [
            min(
                (hypot(*u) for u in CONTROLS if passed(b, u, 0, 16) >= rule.votes),
                default=inf,
            )
            for b in (0, 1)
        ]
        reference = distance[1] > rule.delta and (
            not paired or distance[0] <= rule.delta
        )
        assert decision.trigger == reference
        assert decision.preexisting == (paired and min(distance) > rule.delta)
        assert decision.infeasible_both == (
            diagnose and paired and min(distance) == inf
        )
    return decision
