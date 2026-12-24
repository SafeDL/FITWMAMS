"""Paired evaluation uncertainty, separate from optimizer/search repetition."""

import itertools

import numpy as np
from scipy.stats import binomtest

from ads.common.reporting import paired_rows


def binary_interval(delta, *, alpha=0.05, upper_only=False):
    """Conservative exact discordance bounds for IID generated instance pairs.

    Added and repaired events each have binomial marginals; independence between
    them is unnecessary. For two sides, split alpha over both marginal CIs. For
    an upper bound, only upper(added) and lower(repaired) are needed, each with
    tail error alpha/2. Zero observed discordance retains nonzero uncertainty.
    """
    delta = np.asarray(delta)
    if delta.ndim != 1 or not len(delta) or not np.isin(delta, (-1, 0, 1)).all():
        raise ValueError("expected nonempty paired binary changes")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0,1)")
    confidence = 1 - alpha if upper_only else 1 - alpha / 2
    positive, negative = [
        binomtest(int((delta == sign).sum()), len(delta)).proportion_ci(
            confidence_level=confidence, method="exact"
        )
        for sign in (1, -1)
    ]
    upper = float(positive.high - negative.low)
    return upper if upper_only else [float(positive.low - negative.high), upper]


def binary_summary(before, after, *, alpha=0.05):
    before, after = np.asarray(before), np.asarray(after)
    if before.ndim != 1 or before.shape != after.shape or not len(before):
        raise ValueError("paired binary arrays differ or are empty")
    if not np.isin(before, (0, 1)).all() or not np.isin(after, (0, 1)).all():
        raise ValueError("binary outcomes are missing or invalid")
    before, after = before.astype(bool), after.astype(bool)
    delta = after.astype(int) - before.astype(int)
    added, repaired = int((delta == 1).sum()), int((delta == -1).sum())
    return {
        "n_instances": len(delta),
        "before": int(before.sum()),
        "after": int(after.sum()),
        "before_rate": float(before.mean()),
        "after_rate": float(after.mean()),
        "added": added,
        "repaired": repaired,
        "difference_after_minus_before": float(delta.mean()),
        "confidence_interval": binary_interval(delta, alpha=alpha),
        "one_sided_upper": binary_interval(delta, alpha=alpha, upper_only=True),
        "alpha": alpha,
        "method": "paired_discordance_exact_binomial_bonferroni",
        "mcnemar_exact_two_sided_p": float(binomtest(added, added + repaired).pvalue)
        if added + repaired
        else 1.0,
    }


def mean_bootstrap(delta, *, alpha=0.05, replicates=10000, seed=20260926):
    delta = np.asarray(delta, float)
    if delta.ndim != 1 or not len(delta) or not np.isfinite(delta).all():
        raise ValueError("expected finite nonempty paired differences")
    if not 0 < alpha < 1 or replicates < 100:
        raise ValueError("invalid bootstrap confidence or repetition count")
    rng, means = np.random.default_rng(seed), np.empty(replicates)
    for start in range(0, replicates, 128):
        count = min(128, replicates - start)
        indices = rng.integers(len(delta), size=(count, len(delta)))
        means[start : start + count] = delta[indices].mean(axis=1)
    low, high = np.quantile(means, (alpha / 2, 1 - alpha / 2)).tolist()
    return {
        "n_instances": len(delta),
        "difference_after_minus_before": float(delta.mean()),
        "confidence_interval": [low, high],
        "one_sided_lower": float(np.quantile(means, alpha)),
        "one_sided_upper": float(np.quantile(means, 1 - alpha)),
        "alpha": alpha,
        "method": "paired_instance_percentile_bootstrap",
        "bootstrap_replicates": replicates,
        "seed": seed,
        "degenerate": low == high,
    }


def summarize_pairs(before, after, *, alpha=0.05, bootstrap_replicates=10000):
    old, new = paired_rows(before, after)
    if "source_kind" in old and (
        old.source_kind.nunique() != 1
        or new.source_kind.nunique() != 1
        or old.source_kind.iloc[0] != new.source_kind.iloc[0]
    ):
        raise ValueError("generated populations must be paired and reported separately")
    if "source_kind" in old and (old.source_kind == "empirical_natural").any():
        raise ValueError(
            "this evaluation requires IID generated instances, not empirical recording clusters"
        )
    if old.instance_hash.duplicated().any() or old.root_sample_id.duplicated().any():
        raise ValueError(
            "grouped variants require root-cluster analysis, not IID intervals"
        )
    binary = {
        name: binary_summary(old[name], new[name], alpha=alpha)
        for name in ("collision", "offroad", "stalled")
    }
    binary["collision_or_offroad"] = binary_summary(
        old.collision | old.offroad, new.collision | new.offroad, alpha=alpha
    )
    if "avoidable_stop" in old and "avoidable_stop" in new:
        binary["avoidable_stop"] = binary_summary(
            old.avoidable_stop, new.avoidable_stop, alpha=alpha
        )
    progress = mean_bootstrap(
        new.progress_m.to_numpy(float) - old.progress_m.to_numpy(float),
        alpha=alpha,
        replicates=bootstrap_replicates,
    )
    progress.update(
        before_mean_m=float(old.progress_m.mean()),
        after_mean_m=float(new.progress_m.mean()),
    )
    return {
        "independent_unit": "generated_instance",
        "n_instances": len(old),
        "binary": binary,
        "progress_m": progress,
        "interval_scope": "conditional on these fixed policies, world and generator",
    }


def retention_check(summary, margins):
    """Conjunction of prespecified one-sided criteria, not nonsignificance."""
    required = {"collision_or_offroad", "stalled", "progress_loss_m"}
    if set(margins) != required or any(
        not np.isfinite(v) or v < 0 for v in margins.values()
    ):
        raise ValueError("retention requires predeclared safety/stall/progress margins")
    checks = {
        "collision_or_offroad": summary["binary"]["collision_or_offroad"][
            "one_sided_upper"
        ]
        < margins["collision_or_offroad"],
        "stalled": summary["binary"]["stalled"]["one_sided_upper"] < margins["stalled"],
        "progress": summary["progress_m"]["one_sided_lower"]
        > -margins["progress_loss_m"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "margins": margins,
        "rule": "intersection_of_one_sided_noninferiority_criteria",
        "is_deployment_safety_certification": False,
    }


def summarize_training_seeds(before, after, *, alpha=0.05, bootstrap_replicates=10000):
    """Finite fixed checkpoint mean and separate between-seed dispersion.

    Simultaneous per-seed intervals bound their average without pretending the
    N shared evaluation inputs became N*seeds independent physical events.
    This does not estimate a population confidence interval over training seeds.
    """
    seeds = sorted(before)
    if not seeds or set(seeds) != set(after):
        raise ValueError("paired optimizer seed sets differ")
    reports = {}
    identities = None
    for seed in seeds:
        old, _ = paired_rows(before[seed], after[seed])
        current = sorted(zip(old.instance_hash, old.assets_hash, old.policy_stream_id))
        if identities is not None and identities != current:
            raise ValueError("training seeds were evaluated on different paired inputs")
        identities = current
        reports[seed] = summarize_pairs(
            before[seed],
            after[seed],
            alpha=alpha / len(seeds),
            bootstrap_replicates=bootstrap_replicates,
        )
    aggregate = {}
    for endpoint in reports[seeds[0]]["binary"]:
        parts = [reports[s]["binary"][endpoint] for s in seeds]
        values = [p["difference_after_minus_before"] for p in parts]
        aggregate[endpoint] = {
            "mean_difference": float(np.mean(values)),
            "between_training_seed_sd": float(np.std(values, ddof=1))
            if len(seeds) > 1
            else None,
            "fixed_checkpoint_mean_confidence_interval": np.mean(
                [p["confidence_interval"] for p in parts], axis=0
            ).tolist(),
            "mean_one_sided_upper": float(
                np.mean([p["one_sided_upper"] for p in parts])
            ),
        }
    progress = [reports[s]["progress_m"] for s in seeds]
    progress_values = [p["difference_after_minus_before"] for p in progress]
    aggregate["progress_m"] = {
        "mean_difference": float(np.mean(progress_values)),
        "between_training_seed_sd": float(np.std(progress_values, ddof=1))
        if len(seeds) > 1
        else None,
        "fixed_checkpoint_mean_confidence_interval": np.mean(
            [p["confidence_interval"] for p in progress], axis=0
        ).tolist(),
        "mean_one_sided_lower": float(
            np.mean([p["one_sided_lower"] for p in progress])
        ),
    }
    return {
        "n_instances": len(identities),
        "n_training_seeds": len(seeds),
        "independent_unit": "generated_instance",
        "per_seed": reports,
        "fixed_checkpoint_mean": aggregate,
        "family_alpha": alpha,
        "training_population_confidence_interval_claimed": False,
    }


def matched_repetition_difference(before, after):
    """Show all search repeats; exact sign flips are explicitly exploratory."""
    if set(before) != set(after) or not before:
        raise ValueError("matched acquisition repetition IDs differ")
    ids = sorted(before)
    differences = np.array([after[i] - before[i] for i in ids], float)
    if not np.isfinite(differences).all() or len(ids) > 20:
        raise ValueError("invalid or too many exhaustive sign-flip repetitions")
    observed = abs(float(differences.mean()))
    values = [
        abs(float((differences * signs).mean()))
        for signs in itertools.product((-1, 1), repeat=len(ids))
    ]
    return {
        "n_independent_search_repetitions": len(ids),
        "repetition_ids": ids,
        "paired_differences": differences.tolist(),
        "mean_difference": float(differences.mean()),
        "sd_difference": float(np.std(differences, ddof=1)) if len(ids) > 1 else None,
        "exploratory_sign_flip_two_sided_p": float(
            np.mean(np.asarray(values) >= observed - 1e-12)
        ),
        "minimum_possible_nonzero_two_sided_p": min(1.0, 2 / 2 ** len(ids)),
        "assumption": "paired difference signs exchangeable under the null",
        "large_sample_or_population_precision_claimed": False,
    }
