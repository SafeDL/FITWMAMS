"""ADS comparison and reporting tests."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multinomial

from ads.carl.exiD import highway_panel as evaluation
from ads.common.independent_power import exact_paired_power, rejection_boundary
from ads.common.reporting import paired_binary_difference_ci, paired_summary
from ads.comparison import risk_challenge
from ads.comparison.highD import challenge
from ads.failure_search import control_margin
from ads.failure_search.paired_statistics import binary_interval
from process_dataset.shared.recording_split import sha256


def test_witnesses_require_one_shared_intervention_frame(tmp_path):
    from ads.common.native_base_search import save_case

    for witnesses in ({}, {"yield": (5, None, []), "clear": (10, None, [])}):
        with pytest.raises(ValueError, match="one intervention frame"):
            save_case(tmp_path, None, None, [], witnesses)
    assert not list(tmp_path.iterdir())


def test_sealed_highway_panel_preserves_execution_identity():
    directory = evaluation.PANEL.parent / "development"
    for arm in evaluation.ARMS:
        path = directory / "windows" / arm / "protocol.json"
        if not path.exists():
            pytest.skip("Local exiD execution receipts are required")
        protocol = json.loads(path.read_bytes())
        assert len(evaluation.result_table(directory, arm, protocol)) == 896
        for key in ("world_sha256", "input_receipt", "weight_sha256", "evaluator_sha256"):
            with pytest.raises(ValueError):
                evaluation.result_table(directory, arm, {**protocol, key: "0" * 64})


def test_completed_panel_binds_csv_rows_to_reserved_physical_inputs(tmp_path, monkeypatch):
    monkeypatch.setitem(evaluation.DEVELOPMENT_COUNT, "exiD", 1)
    panel = tmp_path / "repair/development_cohort.json"
    monkeypatch.setattr(evaluation, "PANEL", panel)
    panel.parent.mkdir(parents=True)
    cohort = [{"source": source, "instance_id": source, "root_sha256": source, "exogenous_sha256": source}
              for source in ("natural", "tail")]
    panel.write_text(json.dumps({"identities": cohort}))
    protocol = {"arm": "Base", "purpose": "development", "input_receipt": sha256(panel)}
    table = pd.DataFrame(cohort).assign(protocol=evaluation.content_digest(protocol), collision=False,
                                        offroad=False, violation=False, official_fallbacks=0)
    csv = tmp_path / "Base.csv"
    receipt = tmp_path / "paired_results.json"

    def publish():
        table.to_csv(csv, index=False)
        receipt.write_text(json.dumps({"counts": {"tail": 1, "natural": 1}, "tables": {"Base": sha256(csv)}}))

    publish()
    assert evaluation.result_table(tmp_path, "Base", protocol).equals(table.set_index("instance_id"))
    table.loc[0, "exogenous_sha256"] = "another stream"
    publish()
    with pytest.raises(ValueError, match="Invalid development table"):
        evaluation.result_table(tmp_path, "Base", protocol)


# --- test_discovery_comparison.py: Generated traffic metrics preserve source meaning and active participants. ---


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


def test_tail_mixtures_hold_site_share_fixed_and_require_support():
    rows = [
        (site, band, level, site == 1 and level == 3)
        for site, n in [(1, 2), (2, 20)]
        for level, band in enumerate(risk_challenge.BANDS, 1)
        for _ in range(n)
    ]
    data = pd.DataFrame(rows, columns=["site", "band", "risk", "violation"])
    low, even, high = risk_challenge.profile_effects(data)
    assert low["violation_pct"] == pytest.approx(100 / 12)
    assert even["mean_risk"] == pytest.approx(2)
    assert high["violation_pct"] == pytest.approx(25)
    assert high["difference_pp"] == pytest.approx(100 / 6)
    assert low["lower_pp"] == low["upper_pp"] == 0
    with pytest.raises(ValueError, match="Unsupported target cells"):
        risk_challenge.profile_effects(data.iloc[2:])


def test_tail_mixtures_reuse_identical_resamples_for_differences():
    rows = [(1, b, i, flag) for i, b in enumerate(risk_challenge.BANDS) for flag in [True, False]]
    data = pd.DataFrame(rows, columns=["site", "band", "risk", "violation"])
    low, even, high = risk_challenge.profile_effects(data)
    assert low["violation_pct"] == pytest.approx(high["violation_pct"])
    assert even["lower_pp"] < 0 < even["upper_pp"]
    for field in ("lower_pp", "upper_pp"):
        assert high[field] == pytest.approx(2 * even[field])


def test_identical_conditional_rates_leave_only_a_change_in_exposure():
    data = pd.DataFrame({
        "panel": ["natural"] * 150 + ["tail"] * 150,
        "risk": [1.0] * 100 + [2.0] * 50 + [1.0] * 50 + [2.0] * 100,
    })
    result = risk_challenge.split_enrichment(data.assign(violation=data.risk.gt(1)), 1.0)
    assert result["within_pp"] == 0
    assert result["net_pp"] == pytest.approx(100 / 3)
    assert result["share_pp"] == pytest.approx(result["net_pp"])
    assert result["natural_above_n"] == 50


def test_highd_margin_selection_rejects_no_escape_and_ignores_outcomes():
    data = pd.DataFrame(
        {"block": 0, "instance": np.arange(32), "risk": [.9, 1.4, 1.2, .1] + [.2] * 28,
         "draw": np.arange(32), "lost_margin": [.2, .9, .6, .7] + [0.] * 28,
         "blocked": [2, 10, 7, 6] + [0] * 28, "violation": False}
    )
    selected = challenge.select(data, .7, replicate=True)
    assert selected.instance.tolist() == [0, 1, 2]
    assert not selected.fallback.any()
    pd.testing.assert_frame_equal(selected, challenge.select(data.assign(violation=True), .7, replicate=True))
    fallback = challenge.select(data.assign(blocked=10), .7, replicate=True)
    assert fallback.iloc[-1].fallback and fallback.iloc[-1].instance == 1
    with pytest.raises(ValueError, match="Incomplete block"):
        challenge.select(data.iloc[:-1], .7, replicate=True)


def test_control_margin_censors_exhausted_paths_and_counts_first_contact_once():
    hit = np.zeros((10, 4), bool)
    support = np.ones_like(hit)
    hit[6, 1:] = True
    support[0, -1] = False
    hit[0, -1] = True
    blocked, first, lost, free = control_margin.margin(hit, support)
    assert (blocked, first, free) == (1, 0.08, 8)
    assert lost == pytest.approx(0.75 / (1 / (1 + abs(control_margin.ACTIONS))).sum())
    hit[6, 2:] = False
    assert control_margin.margin(hit, support)[2] == lost


def test_control_margin_curved_paths_ignore_inactive_npcs_and_rigid_motion():
    scene = SimpleNamespace(activity=np.array([[0, 149], [30, 149]]), size=np.array([[4.0, 2.0], [4.0, 2.0]]))
    plan = np.zeros((2, 150, 4))
    plan[0, :, 0] = np.arange(150) * 0.4
    plan[0, :, 3] = 10.0
    plan[1, :30, :3] = np.nan
    plan[1, 30:, 0] = 34.1
    result = control_margin.route_margin(scene, plan)
    assert 0 < result[0] < 10 and result[3] > 0 and result[1] > 2.0
    rotated = plan.copy()
    rotated[:, :, :2] = plan[:, :, :2] @ np.array([[0.0, 1.0], [-1.0, 0.0]]) + [34.0, 15.0]
    rotated[:, :, 2] += np.pi / 2
    np.testing.assert_allclose(result, control_margin.route_margin(scene, rotated))
    scene.activity[1] = [0, 149]
    with pytest.raises(ValueError, match="Invalid live"):
        control_margin.route_margin(scene, plan)


def test_control_margin_probe_does_not_reverse_or_accelerate_forever():
    distance = control_margin.travel(4.0, 149)
    np.testing.assert_allclose(distance[:, 9], 1.6)
    assert np.all(np.diff(distance, axis=1) >= -1e-12)
    assert distance[0, -1] == pytest.approx(1.6 + 16 / 12)
    assert distance[-1, -1] == pytest.approx(1.6 + 8 + 6 + 10 * (5.96 - 2.4))


@pytest.mark.parametrize("domain,extra_count", [("exiD", 4), ("inD", 7)])
def test_cutoff_execution_preserves_the_other_batch(tmp_path, domain, extra_count):
    from ads.comparison import route_execution

    folder = route_execution.ADS / domain / "challenge"
    selection = tmp_path / "selection.csv"
    selection.write_bytes((folder / selection.name).read_bytes())
    pool = pd.read_csv(selection, float_precision="round_trip")
    current, previous = route_execution.cutoff_panels(domain, pool)
    path = tmp_path / "execution.csv"
    expected = (folder / path.name).read_bytes()
    table = pd.read_csv(folder / path.name, float_precision="round_trip")
    selected = table[table.instance.isin(current.instance)]
    extra = table[~table.instance.isin(current.instance)]
    assert set(extra.instance) == set(previous.instance) - set(current.instance)
    assert len(extra) == extra_count
    save = route_execution.save_execution
    save(path, extra, selected.instance, previous_cutoff=True)
    save(path, selected, extra.instance, previous_cutoff=False)
    save(path, extra, selected.instance, previous_cutoff=True)
    assert path.read_bytes() == expected
    with pytest.raises(ValueError, match="Different policy"):
        save(path, extra.assign(policy="changed"), selected.instance, previous_cutoff=True)
    with pytest.raises(ValueError, match="Unexpected challenge roster"):
        save(path, extra, selected.instance.iloc[1:], previous_cutoff=True)
    assert path.read_bytes() == expected


