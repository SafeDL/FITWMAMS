"""Development-only split of the post-initial budget between new roots and descendants."""

import numpy as np

from ads.failure_search.trajectory_diversity import distance


def fresh_share(fresh, local):
    """Maximize the minimum retained yield relative to the better action per output."""
    rates = np.array([fresh, local], dtype=float)
    if rates.shape != (2, 3) or not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("Expected two nonnegative rates for each of three outputs")
    best = rates.max(axis=0)
    if not best.all():
        raise ValueError("Missing development support for a discovery output")
    # One normalized loss per objective is zero. Balance the two worst losses.
    a, b = ((best - rates) / best).max(axis=1)
    return float(b / (a + b)) if a + b > 0 else 1.0


class DiscoveryBudget:
    """Fit on completed attempts only. Keep the existing parent and mutation choices."""

    def __init__(self):
        self.roots = set()
        self.outcomes = set()
        self.representatives = []
        self.steps = {"fresh": 0, "local": 0}
        self.gains = {k: np.zeros(3, dtype=int) for k in self.steps}

    def observe(self, action, steps, root, *, failed, witnessed=None, shape=None):
        if action not in ("shared", "fresh", "local") or steps < 0:
            raise ValueError("Invalid discovery action or paid cost")
        if witnessed is not None and (not failed or shape is None):
            raise ValueError("A witnessed case needs a valid failure and trajectory")
        first = failed and root not in self.roots
        case = witnessed is not None and witnessed not in self.outcomes
        novel = case and all(distance(shape, old) > 1.0 for old in self.representatives)
        if failed:
            self.roots.add(root)
        if case:
            self.outcomes.add(witnessed)
        if novel:
            self.representatives.append(shape)
        # Shared initialization seeds both archives, but neither action earned it.
        if action != "shared":
            self.steps[action] += steps
            self.gains[action] += (first, case, novel)

    def fit(self):
        if not all(self.steps.values()):
            raise ValueError("Both actions need paid development trials")
        return fresh_share(*(self.gains[k] / self.steps[k] for k in ("fresh", "local")))

    def next_action(self, share, *, has_parent):
        """Track a frozen share in physical steps, never in proposal counts."""
        if not 0 <= share <= 1:
            raise ValueError("Invalid fresh budget fraction")
        if not has_parent or share == 1:
            return "fresh"
        if share == 0:
            return "local"
        return (
            "fresh"
            if self.steps["fresh"] <= share * sum(self.steps.values())
            else "local"
        )
