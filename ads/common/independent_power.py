"""Power for the exact paired interval used by independent safety evaluation."""

from functools import lru_cache

import numpy as np
from scipy.stats import beta, binom


@lru_cache(maxsize=32)
def rejection_boundary(n, alpha=.05, *, upper_only=False):
    """Largest allowed added count at each total discordance count (or -1)."""
    if n < 1 or not 0 < alpha < 1:
        raise ValueError("Expected positive sample size and alpha in (0,1)")
    tail = alpha / (2 if upper_only else 4)
    events = np.arange(n + 1)
    lower = np.r_[0., beta.ppf(tail, events[1:], n - events[1:] + 1)]
    upper = np.r_[beta.isf(tail, events[:-1] + 1, n - events[:-1]), 1.]
    lo, hi = np.full(n + 1, -1), events + 1
    while np.any(hi - lo > 1):
        active = hi - lo > 1
        trial = np.where(active, (lo + hi) // 2, 0)
        accepts = upper[trial] < lower[events - trial]
        lo = np.where(active & accepts, trial, lo)
        hi = np.where(active & ~accepts, trial, hi)
    lo.flags.writeable = False
    return lo


def exact_paired_power(before, after, n, *, shrinkage=.70, alpha=.05, upper_only=False):
    """Integrate over discordance, then over the added count conditional on it."""
    before, after = np.asarray(before), np.asarray(after)
    if (before.ndim != 1 or before.shape != after.shape or len(before) == 0
            or not np.isin(before, (0, 1)).all() or not np.isin(after, (0, 1)).all()
            or not 0 < shrinkage <= 1):
        raise ValueError("Expected matching nonempty binary panels and shrinkage in (0,1]")
    delta = after.astype(int) - before.astype(int)
    added, eliminated = int((delta == 1).sum()), int((delta == -1).sum())
    discordance = (added + eliminated) / len(delta)
    reduction = (eliminated - added) / len(delta)
    discounted = reduction * shrinkage
    if discordance:
        d = np.arange(n + 1)
        probability_added = (discordance - discounted) / (2 * discordance)
        thresholds = rejection_boundary(n, alpha, upper_only=upper_only)
        power = float(binom.pmf(d, n, discordance) @ binom.cdf(thresholds, d, probability_added))
    else:
        power = 0.
    return {
        "method": "exact_multinomial_power_for_paired_discordance_bonferroni_upper",
        "development_pairs": len(delta), "development_eliminated": eliminated,
        "development_added": added, "development_discordant_rate": discordance,
        "development_reduction": reduction, "shrinkage_factor": shrinkage,
        "discounted_reduction": discounted, "target_pairs": n, "alpha": alpha,
        "interval": "one_sided" if upper_only else "two_sided", "power": power,
    }


def choose_sample_size(panels, candidate_sizes, *, required=.85, shrinkage=.70, alpha=.05):
    """Use the stricter two-sided interval for all named superiority endpoints."""
    if not panels or not 0 < required < 1:
        raise ValueError("Expected paired endpoints and target power in (0,1)")
    candidates = []
    for n in sorted(set(candidate_sizes)):
        endpoints = {name: exact_paired_power(before, after, n, shrinkage=shrinkage, alpha=alpha)
                     for name, (before, after) in panels.items()}
        candidates.append({"n": n, "endpoints": endpoints})
        if all(endpoint["power"] >= required and endpoint["discounted_reduction"] > 0.
               for endpoint in endpoints.values()):
            return {"selected_pairs_per_layer": n, "required_power": required, "candidates": candidates}
    return {"selected_pairs_per_layer": None, "required_power": required, "candidates": candidates}
