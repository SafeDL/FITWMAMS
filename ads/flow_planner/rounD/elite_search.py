"""Cross-entropy adaptation of the actual pCN innovations in the risk-subset search."""

from time import perf_counter

import numpy as np

from ads.comparison.protocol import seed
from ads.flow_planner.rounD import budgeted_search as base
from ads.flow_planner.rounD.search_focused import FocusedSearch

BINS = 8
BATCH = 64
FRACTION = 0.25
SMOOTH = 0.4
MIN_VAR = 0.25
MIN_MASS = 0.02
BETA = 0.35
BLOCKS = {
    "structure": ("structure", "size"),
    "initial": ("initial",),
    "knots": ("knots",),
    "joint": ("structure", "size", "initial", "knots"),
}


class Elite:
    def __init__(self):
        self.distribution = {}
        self.samples = []
        self.history = []
        self.seconds = 0.0

    def transform(self, row, parent):
        observation = {}
        for key in BLOCKS.get(row["operator"], ()):
            raw = row["latent"][key]
            if key in ("structure", "size"):
                if key in self.distribution:
                    edges = np.r_[0.0, np.cumsum(self.distribution[key])]
                    raw = float(np.interp(raw, edges, np.linspace(0.0, 1.0, BINS + 1)))
                    row["latent"][key] = raw
                observation[key] = raw
            else:
                center = np.sqrt(1 - BETA**2) * np.array(parent[key])
                noise = (np.array(raw) - center) / BETA
                if key in self.distribution:
                    mean, var = self.distribution[key]
                    noise = mean + np.sqrt(var) * noise
                    row["latent"][key] = (center + BETA * noise).astype("f").tolist()
                observation[key] = noise
        return observation

    def observe(self, number, score, obs):
        self.samples.append((number, score, obs))
        if len(self.samples) < BATCH:
            return
        start = perf_counter()
        elite = sorted(
            (s for s in self.samples if s[1] is not None), key=lambda s: (-s[1], s[0])
        )[: int(BATCH * FRACTION)]
        for k in BLOCKS["joint"]:
            x = np.array([s[2][k] for s in elite if k in s[2]])
            changed = len(x) >= 3
            if k in ("structure", "size"):
                p = self.distribution.get(k, np.full(BINS, 1 / BINS))
                if changed:
                    counts = np.histogram(x, bins=BINS, range=(0, 1))[0]
                    q = MIN_MASS + (1 - BINS * MIN_MASS) * counts / len(x)
                    p = self.distribution[k] = (1 - SMOOTH) * p + SMOOTH * q
                entropy = -np.sum(p * np.log(p))
            else:
                mean, var = self.distribution.get(k, (0.0, 1.0))
                if changed:
                    mean = (1 - SMOOTH) * mean + SMOOTH * x.mean(0)
                    var = np.maximum(MIN_VAR, (1 - SMOOTH) * var + SMOOTH * x.var(0))
                    self.distribution[k] = (mean, var)
                entropy = np.mean(0.5 * np.log(2 * np.pi * np.e * var))
            self.history.append(
                dict(
                    end=number,
                    block=k,
                    elite=len(x),
                    updated=changed,
                    entropy=entropy,
                    rejected=sum(s[1] is None for s in self.samples),
                )
            )
        self.seconds += perf_counter() - start
        self.samples = []


class Search(FocusedSearch):
    def __init__(self, method, repetition, roots, common, denied):
        super().__init__(
            "uniform_subset" if method == "cem" else method, repetition, roots, common
        )
        self.denied = denied
        self.elite = Elite() if method == "cem" else None
        self.pending = {}

    def draw(self, limit):
        rows = super().draw(limit)
        if self.elite:
            for r in rows:
                parent = (
                    self.cases[r["parent"]]["latent"]
                    if r["parent"] is not None
                    else None
                )
                self.pending[r["number"]] = self.elite.transform(r, parent)
        return rows

    def feedback(self, rows):
        if self.elite:
            for r in sorted(rows, key=lambda x: x["number"]):
                n = r["number"]
                self.elite.observe(
                    n,
                    base.score(r) if r["result"] == "executed" else None,
                    self.pending.pop(n),
                )


def control():
    start = perf_counter()
    rng = np.random.default_rng(seed("rounD", "cem", "development"))
    elite = Elite()
    parent = base.draw_latents(rng)
    for i in range(10 * BATCH):
        sample = base.mutate(parent, "joint", rng).to_record()
        before = base.json_hash(sample)
        obs = elite.transform(dict(operator="joint", latent=sample), parent.to_record())
        if i < BATCH and base.json_hash(sample) != before:
            raise ValueError("first batch changed")
        elite.observe(i, float(obs["initial"][0] + obs["structure"]), obs)
    mean = elite.distribution["initial"][0][0]
    if mean <= 0 or not np.isfinite(mean):
        raise ValueError("synthetic objective")
    return dict(
        batch=BATCH,
        fraction=FRACTION,
        min_elite=3,
        smoothing=SMOOTH,
        bins=BINS,
        min_mass=MIN_MASS,
        min_variance=MIN_VAR,
        ties="proposal order",
        objective_mean=float(mean),
        synthetic_draws=10 * BATCH,
        tuning_physics_steps=0,
        seconds=perf_counter() - start,
    )
