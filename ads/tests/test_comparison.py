"""ADS comparison and reporting tests."""


import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multinomial

from ads.common import native_policy_evaluation as evaluation
from ads.common.independent_power import exact_paired_power, rejection_boundary
from ads.common.reporting import paired_binary_difference_ci, paired_summary
from ads.comparison.highD.whole_traffic_metrics import (
    METRICS,
    compare_timelines,
    incident_timeline,
)
from ads.search.paired_statistics import binary_interval
from process_dataset.shared.recording_split import sha256


def test_completed_panel_binds_csv_rows_to_reserved_physical_inputs(tmp_path, monkeypatch):
    monkeypatch.setitem(evaluation.DEVELOPMENT_COUNT, "exiD", 1)
    monkeypatch.setattr(evaluation, "domain_run", lambda dataset, run: tmp_path / run)
    panel = tmp_path / "policy_repair_native_tracker/repair/development.json"
    panel.parent.mkdir(parents=True)
    cohort = [dict(source=source, instance_id=source, root_sha256=source, exogenous_sha256=source)
              for source in ("natural", "tail")]
    panel.write_text(json.dumps({"identities": cohort}))
    protocol = dict(arm="Base", purpose="development", input_receipt=sha256(panel))
    table = pd.DataFrame(cohort).assign(protocol=evaluation.content_digest(protocol))
    csv = tmp_path / "Base.csv"
    receipt = tmp_path / "paired_results.json"

    def publish():
        table.to_csv(csv, index=False)
        receipt.write_text(json.dumps({"counts": {"tail": 1, "natural": 1}, "tables": {"Base": sha256(csv)}}))

    publish()
    assert evaluation.sealed_development_table("exiD", tmp_path, "Base", protocol).equals(table)
    table.loc[0, "exogenous_sha256"] = "another stream"
    publish()
    with pytest.raises(ValueError, match="physical inputs"):
        evaluation.sealed_development_table("exiD", tmp_path, "Base", protocol)


# --- test_discovery_comparison.py: Generated traffic metrics preserve source meaning and active participants. ---

def test_generated_distribution_uses_displacements_and_ignores_inactive_slots(
    instance, tmp_path
):
    from dataclasses import replace

    import numpy as np

    from ads.comparison.highD.generated_distribution import accepted_conditions

    metadata = {**instance.source_metadata, "road_projection_delta": [0.0] * 26}
    value = replace(instance, purpose="development", source_metadata=metadata)
    path = tmp_path / "input.npz"
    value.save(path)
    sample, report, motion = accepted_conditions([path], instance.assets)
    assert report["c0_roundtrip_max_absolute_error"] < 1e-5
    np.testing.assert_allclose(sample.c0[0, :2], [20, 0])
    np.testing.assert_allclose(sample.c0[0, 4:6], [-1, 0])
    np.testing.assert_allclose(
        sample.trajectory_constraint[0, 0, ::2],
        np.array([2.0, 4.0, 5.96]) * 19,
        atol=1e-5,
    )
    assert not sample.trajectory_constraint[0, 1:].any()
    assert not sample.trajectory_constraint_valid[0, 1:].any()
    np.testing.assert_allclose(motion[0, 0, 0], 19, atol=1e-4)
    assert not motion[0, 1:].any()


def test_accepted_knot_metrics_keep_unequal_source_and_generated_populations():
    import numpy as np

    from ads.comparison.highD.generated_distribution import accepted_knot_metrics
    from normalizing_flow.highD.scenario import ScenarioBatch

    real = np.broadcast_to(np.arange(8)[:, None, None], (8, 6, 6)).copy()
    generated = np.broadcast_to(np.arange(10)[:, None, None], (10, 6, 6)).copy()
    arrays = {
        "trajectory_constraint": real,
        "trajectory_constraint_valid": np.ones_like(real, bool),
    }
    sample = ScenarioBatch(
        c0=np.zeros((10, 26)),
        slot_mask=np.ones((10, 6), bool),
        trajectory_constraint=generated,
        trajectory_constraint_valid=np.ones_like(generated, bool),
        vehicle_dimensions=np.ones((10, 7, 2)),
    )
    metrics = accepted_knot_metrics(arrays, np.arange(8), sample)
    assert len(metrics["per_feature"]) == 36
    np.testing.assert_allclose(metrics["mean_ks"], 0.2)
    np.testing.assert_allclose(metrics["mean_wasserstein"], 1.0)


def test_dense_motion_summaries_match_constant_velocity_and_ignore_padding():
    import numpy as np

    from ads.comparison.highD.generated_distribution import dense_motion_features

    origin = np.zeros((1, 6, 2))
    time = np.arange(1, 150)[None, :, None] * 0.04
    positions = np.zeros((1, 149, 6, 2))
    positions[..., 0] = time * 20
    positions[..., 1] = time
    active = np.zeros((1, 6), bool)
    active[0, 0] = True
    features = dense_motion_features(origin, positions, active, window=21)
    np.testing.assert_allclose(
        features[0, 0], [np.sqrt(401), 0, 0, 0, 5.96, 5.96], atol=1e-4
    )
    assert not features[0, 1:].any()


def test_source_motion_maps_flow_rows_to_the_matching_canonical_sequences():
    from types import SimpleNamespace

    import numpy as np

    from ads.comparison.highD.generated_distribution import source_motion

    states = np.zeros((2, 174, 7, 6), np.float32)
    valid = np.zeros((2, 174, 7), bool)
    for sequence, speed in enumerate((10, 20)):
        states[sequence, 24:, 1, 0] = np.arange(150) * 0.04 * speed
        states[sequence, 24:, 1, 2] = speed
        valid[sequence, 24:, 1] = True
    bundle = SimpleNamespace(
        arrays={
            "agent_states": states,
            "agent_valid": valid,
            "sequence_id": np.array(["flow1", "flow0"]),
        },
        flow_row_for_sequence=np.array([1, 0]),
        flow_arrays={
            "slot_mask": np.array([[True, False, False, False, False, False]] * 2)
        },
    )
    filtered, raw, active, digest = source_motion(bundle, np.array([0, 1]), window=21)
    np.testing.assert_allclose(filtered[:, 0, 0], [20, 10], atol=1e-4)
    np.testing.assert_allclose(raw[:, 0, 0], [20, 10], atol=1e-4)
    assert active[:, 0].all() and not active[:, 1:].any()
    assert len(digest) == 64


# --- test_independent_power.py ---

@pytest.mark.parametrize("upper_only", [False, True])
def test_power_boundary_agrees_with_terminal_interval(upper_only):
    n = 45
    boundary = rejection_boundary(n, upper_only=upper_only)
    for discordant in range(n + 1):
        for added in {max(0, boundary[discordant]), min(discordant, boundary[discordant] + 1)}:
            delta = np.r_[np.ones(added), -np.ones(discordant - added), np.zeros(n - discordant)]
            interval = binary_interval(delta, upper_only=upper_only)
            upper = interval if upper_only else interval[1]
            assert (upper < 0) == (added <= boundary[discordant])


def test_power_respects_shrinkage_and_uses_discordance_direction():
    before = np.r_[np.ones(40), np.zeros(216)]
    after = np.r_[np.zeros(40), np.ones(16), np.zeros(200)]
    forward = exact_paired_power(before, after, 2000)
    reverse = exact_paired_power(after, before, 2000)
    full = exact_paired_power(before, after, 2000, shrinkage=1.)
    assert reverse["power"] < forward["power"] < full["power"]


# --- test_reporting.py ---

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


# --- test_whole_traffic_outcomes.py: Whole-traffic comparisons preserve events and account for early termination. ---

def test_traffic_events_distinguish_ego_contact_from_background_pairs():
    trace = {
        "states": np.zeros((4, 7, 6)),
        "controls": np.zeros((3, 2)),
        "diagnostic_crashed": np.zeros((3, 7), bool),
        "diagnostic_collision_pairs": np.zeros((3, 7, 7), bool),
        "diagnostic_offroad": np.zeros((3, 7), bool),
    }
    trace["diagnostic_crashed"][0, :2] = True
    trace["diagnostic_collision_pairs"][0, 0, 1] = True
    trace["diagnostic_crashed"][1, 1:3] = True
    trace["diagnostic_collision_pairs"][1, 1, 2] = True
    trace["diagnostic_offroad"][2, 2] = True
    np.testing.assert_array_equal(
        incident_timeline(trace),
        [
            [True, False, False, False, True, False, False],
            [False, False, True, False, True, False, True],
            [False, False, False, True, False, True, False],
        ],
    )
    trace["diagnostic_offroad"] = trace["diagnostic_offroad"][:-1]
    with pytest.raises(ValueError, match="every executed step"):
        incident_timeline(trace)


def test_common_window_does_not_impute_background_events_after_earlier_ego_crash():
    before = np.zeros((2, len(METRICS)), bool)
    after = np.zeros((5, len(METRICS)), bool)
    before[1, [0, 4]] = True
    after[3, [2, 4]] = True
    result = compare_timelines([before], [after], dt=0.04)
    assert result["mean_observed_s_before"] == pytest.approx(0.08)
    assert result["mean_observed_s_after"] == pytest.approx(0.20)
    assert result["mean_common_observed_s"] == pytest.approx(0.08)
    full = result["whole_observed_window"]
    common = result["common_observed_window"]
    assert full["ego_collision"]["before_only"] == 1
    assert full["background_pair_contact"]["after_only"] == 1
    assert full["any_traffic_collision"]["difference_after_minus_before"] == 0
    assert common["background_pair_contact"]["after"] == 0
    assert common["any_traffic_collision"]["before_only"] == 1
    # The observed-window result retains the later incident without inventing
    # a corresponding observation beyond the original policy's termination.
    assert after[3, 2]
