import math

import numpy as np
import pytest
from scipy.stats import multinomial

from ads.common.reporting import (
    paired_binary_difference_ci,
    paired_summary,
)


def rows(failures):
    return [
        {
            "event_id": str(i),
            "instance_hash": str(i),
            "assets_hash": "world",
            "policy_stream_id": str(i),
            "source_kind": "tail_generated",
            "root_sample_id": str(i),
            "safety_failure": failure,
            "progress_m": 100,
            "collision": failure,
            "offroad": False,
            "stalled": False,
        }
        for i, failure in enumerate(failures)
    ]


def test_safety_pair_and_content_identity():
    before, after = rows([True, False, True]), rows([False, True, False])
    result = paired_summary(before, after, bootstrap_replicates=50)
    assert result["repaired"] == 2
    assert result["regressed"] == 1
    after[0]["assets_hash"] = "changed"
    with pytest.raises(ValueError, match="assets_hash"):
        paired_summary(before, after, bootstrap_replicates=50)


def test_policy_stream_mismatch_and_recording_cluster():
    before, after = rows([True, False, True, False]), rows([False, True, False, False])
    for group in (before, after):
        for index, row in enumerate(group):
            row.update(source_kind="empirical_natural", recording_id=index // 2)
    result = paired_summary(before, after, bootstrap_replicates=50)
    assert (
        result["bootstrap_unit"] == "recording_id" and result["independent_units"] == 2
    )
    after[0]["policy_stream_id"] = "changed"
    with pytest.raises(ValueError, match="policy_stream_id"):
        paired_summary(before, after, bootstrap_replicates=50)


def test_zero_discordance_has_nonzero_iid_uncertainty():
    before = rows([False] * 2000)
    after = rows([False] * 2000)
    result = paired_summary(before, after, bootstrap_replicates=50)
    expected = -math.expm1(math.log(0.0125) / 2000)
    assert result["collision_rate_difference_ci95"] == pytest.approx(
        [-expected, expected]
    )
    assert result["collision_rate_difference_bootstrap_ci95"] == [0, 0]
    assert result["collision_discordant_instances"] == 0
    assert not result["collision_ci_is_degenerate"]


def test_paired_interval_reverses_sign_and_ignores_concordant_outcome_value():
    delta = np.array([-1] * 7 + [1] * 2 + [0] * 31)
    low, high = paired_binary_difference_ci(delta)
    assert paired_binary_difference_ci(-delta) == pytest.approx([-high, -low])
    both_safe = paired_summary(
        rows([False] * 40), rows([False] * 40), bootstrap_replicates=50
    )
    both_collide = paired_summary(
        rows([True] * 40), rows([True] * 40), bootstrap_replicates=50
    )
    assert (
        both_safe["collision_rate_difference_ci95"]
        == both_collide["collision_rate_difference_ci95"]
    )


@pytest.mark.parametrize(
    "positive,negative",
    [
        (0, 0),
        (0.001, 0.001),
        (0.2, 0.01),
        (0.01, 0.2),
        (0.4, 0.4),
        (0.95, 0.01),
        (1, 0),
    ],
)
def test_paired_interval_exact_multinomial_coverage(positive, negative):
    n, coverage = 12, 0.0
    for added in range(n + 1):
        for removed in range(n - added + 1):
            delta = np.array([1] * added + [-1] * removed + [0] * (n - added - removed))
            low, high = paired_binary_difference_ci(delta)
            if low <= positive - negative <= high:
                coverage += multinomial.pmf(
                    [added, removed, n - added - removed],
                    n,
                    [positive, negative, 1 - positive - negative],
                )
    assert coverage >= 0.95 - 1e-12


def test_cluster_bootstrap_retains_recording_unit_and_marks_no_variation():
    before, after = rows([False] * 12), rows([False] * 12)
    for group in (before, after):
        for index, row in enumerate(group):
            row.update(source_kind="empirical_natural", recording_id=index // 4)
    result = paired_summary(before, after, bootstrap_replicates=50)
    assert result["bootstrap_unit"] == "recording_id"
    assert result["independent_units"] == 3
    assert result["collision_ci_method"] == "cluster_percentile_bootstrap"
    assert result["collision_ci_is_degenerate"]
    assert result["collision_rate_difference_ci95"] == [0, 0]
    archive = paired_summary(
        rows([False] * 12), rows([False] * 12), diagnostic=True, bootstrap_replicates=50
    )
    assert archive["bootstrap_unit"] == "root_sample_id"
    assert archive["collision_ci_is_degenerate"]
