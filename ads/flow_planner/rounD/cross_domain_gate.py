"""Plan independent paired-safety power from development discordances."""

import math
from statistics import NormalDist

SHRINKAGE_FACTOR = 0.70


def paired_power(before_binary, after_binary, cohort_size, *, shrinkage=SHRINKAGE_FACTOR, alpha=0.025):
    delta = after_binary.astype(int) - before_binary.astype(int)
    n_dev = len(delta)
    eliminated = int((delta < 0).sum())
    added = int((delta > 0).sum())
    p_elim, p_add = eliminated / n_dev, added / n_dev
    effect = p_elim - p_add
    discordant = p_elim + p_add
    discounted = effect * shrinkage
    if discounted <= 0.0 or discordant <= 0.0:
        power = 0.0
    else:
        variance = max(discordant - discounted * discounted, 1e-12)
        se = math.sqrt(variance / cohort_size)
        z_crit = NormalDist().inv_cdf(1.0 - alpha)
        power = float(NormalDist().cdf(discounted / se - z_crit))
    return {
        "dev_pairs": n_dev,
        "dev_eliminated": eliminated,
        "dev_added": added,
        "dev_discordant_rate": discordant,
        "dev_reduction": effect,
        "shrinkage_factor": shrinkage,
        "discounted_reduction": discounted,
        "one_sided_alpha": alpha,
        "target_cohort_size": int(cohort_size),
        "estimated_power": power,
    }
