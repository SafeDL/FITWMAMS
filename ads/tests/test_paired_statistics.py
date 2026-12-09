"""Exact rare-event uncertainty and no pseudoreplication across training seeds."""

import numpy as np
import pytest
from scipy.stats import multinomial

from ads.search.paired_statistics import (
    binary_interval,
    binary_summary,
    matched_repetition_difference,
    retention_check,
    summarize_pairs,
    summarize_training_seeds,
)


def records(failures, *, progress=100):
    return [
        {
            "event_id": str(i),
            "instance_hash": str(i),
            "root_sample_id": str(i),
            "assets_hash": "world",
            "policy_stream_id": str(i),
            "source_kind": "natural_generated",
            "collision": failure,
            "offroad": False,
            "stalled": False,
            "safety_failure": failure,
            "progress_m": progress,
        }
        for i, failure in enumerate(failures)
    ]


def test_binary_intervals_reverse_and_retain_unobserved_event_uncertainty():
    delta = np.array([1, 1, -1, 0, 0, 0])
    low, high = binary_interval(delta)
    assert binary_interval(-delta) == pytest.approx([-high, -low])
    assert binary_interval(np.zeros(5000), upper_only=True) > 0
    assert (
        binary_interval(np.zeros(5000), upper_only=True)
        < binary_interval(np.zeros(5000))[1]
    )
    with pytest.raises(ValueError, match="missing or invalid"):
        binary_summary([False, np.nan], [False, False])


@pytest.mark.parametrize(
    "positive,negative", [(0, 0), (0.01, 0.01), (0.2, 0.05), (0.05, 0.2), (0.4, 0.4)]
)
def test_one_sided_bound_has_exact_multinomial_coverage(positive, negative):
    n, coverage = 8, 0.0
    for added in range(n + 1):
        for repaired in range(n - added + 1):
            delta = [1] * added + [-1] * repaired + [0] * (n - added - repaired)
            upper = binary_interval(delta, upper_only=True)
            if positive - negative <= upper:
                coverage += multinomial.pmf(
                    [added, repaired, n - added - repaired],
                    n,
                    [positive, negative, 1 - positive - negative],
                )
    assert coverage >= 0.95 - 1e-12


def test_safety_union_counts_a_collision_offroad_once_and_reports_new_events():
    old, new = (
        records([True, False, False, False]),
        records([False, True, True, False], progress=99),
    )
    old[0]["offroad"], new[1]["offroad"] = True, True
    summary = summarize_pairs(old, new, bootstrap_replicates=100)
    union = summary["binary"]["collision_or_offroad"]
    assert (union["before"], union["after"], union["repaired"], union["added"]) == (
        1,
        2,
        1,
        2,
    )
    assert summary["progress_m"]["difference_after_minus_before"] == -1


def test_noninferiority_requires_precision_even_when_mcnemar_is_one():
    summary = summarize_pairs(
        records([False] * 10), records([False] * 10), bootstrap_replicates=100
    )
    assert summary["binary"]["collision"]["mcnemar_exact_two_sided_p"] == 1
    result = retention_check(
        summary, {"collision_or_offroad": 0.001, "stalled": 0.005, "progress_loss_m": 2}
    )
    assert not result["passed"]


def test_training_seeds_do_not_multiply_the_physical_sample_size():
    before = {str(seed): records([False] * 40) for seed in range(3)}
    after = {str(seed): records([False] * 40) for seed in range(3)}
    result = summarize_training_seeds(before, after, bootstrap_replicates=100)
    assert result["n_instances"] == 40 and result["n_training_seeds"] == 3
    mean = result["fixed_checkpoint_mean"]["collision"]
    assert mean["between_training_seed_sd"] == 0
    assert mean["fixed_checkpoint_mean_confidence_interval"][1] > 0
    assert not result["training_population_confidence_interval_claimed"]
    after["1"][0]["policy_stream_id"] = "another-random-trajectory"
    with pytest.raises(ValueError, match="policy_stream_id"):
        summarize_training_seeds(before, after, bootstrap_replicates=100)


def test_grouped_variants_are_not_an_iid_final_cohort():
    old, new = records([False] * 4), records([False] * 4)
    old[1]["root_sample_id"] = new[1]["root_sample_id"] = old[0]["root_sample_id"]
    with pytest.raises(ValueError, match="root-cluster"):
        summarize_pairs(old, new, bootstrap_replicates=100)


def test_three_search_repetitions_are_not_thousands_of_independent_failures():
    result = matched_repetition_difference({0: 0, 1: 0, 2: 0}, {0: 1, 1: 2, 2: 3})
    assert result["n_independent_search_repetitions"] == 3
    assert result["exploratory_sign_flip_two_sided_p"] == 0.25
    assert result["minimum_possible_nonzero_two_sided_p"] == 0.25
