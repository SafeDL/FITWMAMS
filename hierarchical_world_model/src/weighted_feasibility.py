"""Whole-trajectory safety certificates. All mass comparisons use integer counts."""

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit

ARMS = (
    "Emp",
    "Single-Fixed",
    "Paired-Emp",
    "Paired-Emp-GateOnly",
    "Compliant-Paired-Emp",
    "Paired-Nom",
)
# W normalizes longitudinal acceleration by 1 m/s². Candidates are gentle
# along-route speed changes, identical on straight and curved roads.
OFFSETS = (
    (0.0, 0.0),
    (-0.5, 0.0),
    (0.5, 0.0),
    (-1.0, 0.0),
    (1.0, 0.0),
    (-1.5, 0.0),
    (1.5, 0.0),
)
INT64_LIMIT = np.iinfo(np.int64).max // 100


@dataclass(frozen=True)
class Rule:
    arm: str
    alpha_pct: int
    delta: float

    def __post_init__(self):
        if (
            self.arm not in ARMS[1:]
            or self.delta not in (0.0, 0.5, 1.0)
            or self.alpha_pct not in (1, 5, 10)
        ):
            raise ValueError("Outside calibration grid")

    @property
    def limit(self):
        if self.arm in (ARMS[1], ARMS[2], ARMS[5]) or self.delta == 0.0:
            return 1
        return 3 if self.delta == 0.5 else 5

    @property
    def compliant(self):
        return self.arm == ARMS[4]


@dataclass(frozen=True)
class Decision:
    trigger: bool
    preexisting: bool
    infeasible_both: bool
    adjustment: int
    deadlock: bool
    controls: int
    executed: bool = False


@lru_cache(None)
def library(domain, nominal, m=None):
    if nominal:
        return np.zeros((8, 1, 37, 3)), np.ones((8, 1), np.int64)
    key = "" if m is None else f"_{m}"
    with np.load(
        Path("results/hierarchical_world_model") / domain / "paired_handover/paired_error_bank.npz"
    ) as data:
        paths, counts = data["paths" + key].astype(float), data["counts" + key]
    if domain != "highD":
        from hierarchical_world_model.exid_ind.paired_control import interpolate

        paths = interpolate(paths, np.arange(1, 38) * 0.04)
    return paths, counts


@lru_cache(None)
def weights(a, b):
    joint = np.outer(a, b).ravel()
    order = (-joint).argsort(kind="stable")
    total = sum(map(int, a)) * sum(map(int, b))
    assert total <= INT64_LIMIT, "joint mass would overflow int64 comparisons"
    return order, joint[order], total


@njit(cache=True)
def intersects(a, b, u, v):
    x, y = b[0] - a[0], b[1] - a[1]
    c, s = abs(np.cos(a[2] - b[2])), abs(np.sin(a[2] - b[2]))
    for p, l, r in ((a, u, v), (b, v, u)):
        ca, sa = np.cos(p[2]), np.sin(p[2])
        if (
            2 * abs(x * ca + y * sa) > l[0] + c * r[0] + s * r[1]
            or 2 * abs(y * ca - x * sa) > l[1] + c * r[1] + s * r[0]
        ):
            return False
    return True


@njit(cache=True)
def support(x, y, u, v, order, mass, total, alpha, forbidden, full):
    """Center-distance screen, then descending mass SAT with earlySound bounds."""
    r2 = (0.5 * (np.hypot(u[0], u[1]) + np.hypot(v[0], v[1])) + 1e-9) ** 2
    pending = np.empty(len(order), np.int64)
    n = 0
    failed = np.int64(0)
    unseen = np.int64(0)
    for k, idx in enumerate(order):
        i, j = idx // len(y), idx % len(y)
        if forbidden.size and forbidden[i, j]:
            failed += mass[k]
            continue
        possible = full
        if not full:
            for t in range(x.shape[1]):
                dx, dy = x[i, t, 0] - y[j, t, 0], x[i, t, 1] - y[j, t, 1]
                possible |= dx * dx + dy * dy <= r2
        if possible:
            pending[n] = k
            n += 1
            unseen += mass[k]
    for z in range(n):
        if not full and (failed + unseen) * 100 <= alpha * total:
            return True
        if not full and failed * 100 > alpha * total:
            return False
        k = pending[z]
        i, j = order[k] // len(y), order[k] % len(y)
        unseen -= mass[k]
        for t in range(x.shape[1]):
            if intersects(x[i, t], y[j, t], u, v):
                failed += mass[k]
                break
    return failed * 100 <= alpha * total


@njit(cache=True)
def coupled_support(x1, y1, x0, y0, u, v, order, mass, total, alpha, forbidden, full):
    """Mass of error pairs that newly overlap at some step, against alpha.

    A pair fails only if branch 1 overlaps at a step where branch 0 does not.
    Branch-1 center distance is therefore an exact screen.
    """
    r2 = (0.5 * (np.hypot(u[0], u[1]) + np.hypot(v[0], v[1])) + 1e-9) ** 2
    pending = np.empty(len(order), np.int64)
    n = 0
    failed = np.int64(0)
    unseen = np.int64(0)
    for k, idx in enumerate(order):
        i, j = idx // len(y1), idx % len(y1)
        if forbidden.size and forbidden[i, j]:
            failed += mass[k]
            continue
        possible = full
        if not full:
            for t in range(x1.shape[1]):
                dx, dy = x1[i, t, 0] - y1[j, t, 0], x1[i, t, 1] - y1[j, t, 1]
                possible |= dx * dx + dy * dy <= r2
        if possible:
            pending[n] = k
            n += 1
            unseen += mass[k]
    for z in range(n):
        if not full and (failed + unseen) * 100 <= alpha * total:
            return True
        if not full and failed * 100 > alpha * total:
            return False
        k = pending[z]
        i, j = order[k] // len(y1), order[k] % len(y1)
        unseen -= mass[k]
        for t in range(x1.shape[1]):
            if intersects(x1[i, t], y1[j, t], u, v) and not intersects(
                x0[i, t], y0[j, t], u, v
            ):
                failed += mass[k]
                break
    return failed * 100 <= alpha * total


EMPTY = np.empty((0, 0), bool)


class Forecast:
    def __init__(self, path, size, errors, counts, local=False):
        self.path = path
        self.size = size
        self.errors = errors
        self.counts = tuple(counts)
        self.radius = (
            0.5 * np.linalg.norm(size) + np.hypot(errors[..., 0], errors[..., 1]).max()
        )
        self.local = local
        self.samples = None

    def poses(self):
        if self.samples is None:
            if self.local:
                from hierarchical_world_model.rounD.world import perturb

                self.samples = perturb(self.path, self.errors)
            else:
                self.samples = self.path[None] + self.errors
        return self.samples

    def _far(self, other):
        delta = self.path[:, :2] - other.path[:, :2]
        return (
            np.min(np.einsum("ij,ij->i", delta, delta))
            > (self.radius + other.radius + 1e-8) ** 2
        )

    def safe(self, other, alpha, full, order=None):
        if not full and order is None and self._far(other):
            return True
        x, y = self.poses(), other.poses()
        bad = EMPTY if order is None else order(x, y)
        return support(
            x,
            y,
            self.size,
            other.size,
            *weights(self.counts, other.counts),
            alpha,
            bad,
            full,
        )

    def coupled_safe(self, ego1, base0, ego0, alpha, full, order=None):
        """Newly induced overlap mass with the actual ego, relative to nominal ego."""
        if not full and order is None and self._far(ego1):
            return True
        x1, y1 = self.poses(), ego1.poses()
        x0, y0 = base0.poses(), ego0.poses()
        bad = EMPTY if order is None else order(x1, y1, x0, y0)
        return coupled_support(
            x1,
            y1,
            x0,
            y0,
            self.size,
            ego1.size,
            *weights(self.counts, ego1.counts),
            alpha,
            bad,
            full,
        )

    def coupled_safe_other(self, base0, other, alpha, full):
        """A changed control must not create overlap the original control lacked."""
        if self is base0:
            return True
        if not full and self._far(other):
            return True
        x1, y1 = self.poses(), other.poses()
        return coupled_support(
            x1,
            y1,
            base0.poses(),
            y1,
            self.size,
            other.size,
            *weights(self.counts, other.counts),
            alpha,
            EMPTY,
            full,
        )


def solve(rule, rollout, ego, others, order=None, *, audit=False, diagnose=False):
    """Smallest feasible control change; `others` may be a zero-argument callable."""
    cache = {}
    base0 = rollout(0)
    assert base0 is not None, "the original control is always evaluated"
    cache[0] = base0
    single = rule.arm == ARMS[1]
    alpha = rule.alpha_pct
    visible = []

    def neighbours():
        if not visible:
            visible.append(others() if callable(others) else others)
        return visible[0]

    def single_order(x, y):
        return order(x, y, x, y, single=True)

    def run(full):
        checked = 0

        def feasible(k):
            nonlocal checked
            checked += 1
            if k not in cache:
                cache[k] = rollout(k)
            cand = cache[k]
            if cand is None:
                return False
            if single:
                ok = cand.safe(
                    ego[1], alpha, full, None if order is None else single_order
                )
            else:
                ok = cand.coupled_safe(ego[1], base0, ego[0], alpha, full, order)
            if not ok or k == 0:
                return ok
            if single:
                return all(cand.safe(o, alpha, full) for o in neighbours())
            return all(
                cand.coupled_safe_other(base0, o, alpha, full) for o in neighbours()
            )

        if full:
            row = [feasible(k) for k in range(len(OFFSETS))]
            chosen = next((k for k, v in enumerate(row) if v), len(OFFSETS))
        else:
            chosen = next((k for k in range(rule.limit) if feasible(k)), len(OFFSETS))
        nominal = bool(diagnose and not base0.safe(ego[0], alpha, full))
        return Decision(
            chosen >= rule.limit,
            nominal,
            False,
            chosen if chosen < rule.limit else 0,
            False,
            checked,
        )

    result = run(False)
    if audit:
        assert result == replace(run(True), controls=result.controls)
    return result, cache
