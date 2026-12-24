"""Convert action rates into expected step shares with a failure-yield floor."""

from collections import deque

import numpy as np
from scipy.optimize import minimize

from ads.failure_search.matching import Matching, category, vocabulary

WINDOW = 32
PRIOR_STEPS = 149
PRIOR_FAILURE = 0.5
PRIOR_QUALIFIED = 0.25
METHODS = ("category", "matching", "constrained")


def normalize(x):
    return x / x.sum()


def nearest(vertices, base):
    if len(vertices) == 1:
        return vertices[0]
    # Unique Euclidean projection in step-share space. Barycentric
    # coordinates on a non-simplicial face need not themselves be unique.
    matrix = vertices - base
    gram = matrix @ matrix.T
    n = len(vertices)
    result = minimize(
        lambda x: 0.5 * x @ gram @ x,
        np.full(n, 1 / n),
        jac=lambda x: gram @ x,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints={
            "type": "eq",
            "fun": lambda x: x.sum() - 1,
            "jac": lambda x: np.ones(n),
        },
        options={"ftol": 1e-14, "maxiter": 500},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return normalize(np.maximum(result.x, 0)) @ vertices


def allocate(base, reserve, cost, rate, yield_rate, *, floor):
    """Enumerate the clipped simplex, including mixtures on its cutting plane.

    The mandatory exploration shares are in attempts. Multiplication by cost
    and renormalization maps their simplex to another simplex in step space.
    """
    base, reserve, cost, rate, yield_rate = (
        np.asarray(x, dtype=float) for x in (base, reserve, cost, rate, yield_rate)
    )
    if (
        np.any(cost <= 0)
        or np.any(reserve < 0)
        or np.any(base < reserve - 1e-12)
        or not np.isclose(base.sum(), 1, atol=1e-12, rtol=0)
        or not np.isfinite([base, reserve, cost, rate, yield_rate]).all()
    ):
        raise ValueError("Invalid exploration quota or action rates")
    w0 = normalize(base * cost)
    steps = (reserve + np.eye(len(base)) * (1 - reserve.sum())) * cost
    vertices = steps / steps.sum(axis=1, keepdims=True)
    limit = w0 @ yield_rate
    if floor:
        delta = vertices @ yield_rate - limit
        feasible = list(vertices[delta >= -1e-15])
        for i in np.flatnonzero(delta > 1e-15):
            for j in np.flatnonzero(delta < -1e-15):
                alpha = delta[i] / (delta[i] - delta[j])
                feasible.append((1 - alpha) * vertices[i] + alpha * vertices[j])
        vertices = np.asarray(feasible)
    objective = vertices @ rate
    best = objective.max()
    if best - w0 @ rate <= 1e-15:
        return base.copy()
    w = nearest(vertices[objective >= best - 1e-15], w0)
    p = normalize(w / cost)
    assert (p >= reserve - 1e-10).all() and abs(w @ rate - best) < 1e-12
    assert not floor or w @ yield_rate >= limit - 1e-12
    return p


class Rewards:
    def __init__(self, domain, method):
        self.method = method
        self.groups = vocabulary(domain)
        self.graph = Matching()
        self.failures = set()
        self.witnessed = set()
        self.history = {}

    def observe(self, row):
        signature = row["outcome_sha256"]
        new = bool(row["F"] and signature not in self.failures)
        if new:
            assert signature
            self.failures.add(signature)
        group = None
        if row["Q"] and signature not in self.witnessed:
            self.witnessed.add(signature)
            group = category(row)
            assert group in self.groups
            self.graph.add(row["root_id"], group, row["attempt"])
        action = "fresh" if row["parent"] is None else row["operator"]
        phase = "prior" if action == "fresh" else row["phase"]
        self.history.setdefault((phase, action), deque(maxlen=WINDOW)).append(
            (row["physical_steps"], new, group)
        )
        row.update(
            matches=len(self.graph.left),
            classes=len(self.graph.inverse),
            distinct_f=len(self.failures),
            distinct_q=len(self.witnessed),
        )

    def estimates(self, phase, root, actions):
        rows = []
        prior = sum(
            (
                g not in self.graph.inverse
                if self.method == "category"
                else self.graph.gain(None, g)
            )
            for g in self.groups
        ) / len(self.groups)
        for name in actions:
            fresh = name == "fresh"
            values = self.history.get(("prior" if fresh else phase, name), ())
            eligible = (
                fresh or root not in self.graph.left or root in self.graph.open_roots
            )
            steps = PRIOR_STEPS + sum(v[0] for v in values)
            failures = PRIOR_FAILURE + sum(v[1] for v in values)
            hits = (
                PRIOR_QUALIFIED * prior
                if eligible or self.method == "category"
                else 0.0
            )
            for _, _, group in values:
                if group is not None:
                    hits += (
                        group not in self.graph.inverse
                        if self.method == "category"
                        else self.graph.gain(None if fresh else root, group)
                    )
            rows.append(
                (len(values), steps / (len(values) + 1), failures / steps, hits / steps)
            )
        return np.array(rows).T

    def probabilities(self, phase, root, weights, fresh, row):
        actions = ["fresh", *weights]
        base = np.array([fresh, *[(1 - fresh) * v for v in weights.values()]])
        fixed = [
            weights["joint"] if k == "joint" else 0.8 * 0.15 / (len(weights) - 1)
            for k in weights
        ]
        reserve = np.array([fresh, *[(1 - fresh) * v for v in fixed]])
        n, c, f, rho = self.estimates(phase, root, actions)
        if (n == 0).any():
            p = reserve + (1 - reserve.sum()) / len(actions)
            row["cold"] = True
        else:
            p = allocate(base, reserve, c, rho, f, floor=self.method == "constrained")
            row["cold"] = False
        w, w0 = normalize(p * c), normalize(base * c)
        row.update(
            expected_f=w @ f,
            baseline_f=w0 @ f,
            expected_gain=w @ rho,
            baseline_gain=w0 @ rho,
            fresh_probability=p[0],
            tested_root=root,
        )
        return dict(zip(actions, p, strict=True))
