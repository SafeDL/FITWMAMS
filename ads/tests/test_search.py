"""Search accounting and failure-discovery engine tests."""


import copy
import itertools
import json
import math
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.stats import multinomial

from ads.carl.witness import execute_commands, summarize_commands
from ads.common import witness
from ads.common.evaluation import WorldEvaluator
from ads.common.expert import Candidate, TeacherExecution
from ads.common.instances import GeneratedSource, file_hash
from ads.common.nuplan.teacher import demonstration
from ads.common.reporting import write_json
from ads.common.witness import execute_tracking, execute_witness, valid_search_execution
from ads.failure_search.paired_audit import audit
from ads.failure_search.paired_behavior import (
    BehaviorRules,
    describe,
    precontact_states,
)
from ads.failure_search.paired_engine import (
    PairedConfig,
    PairedSearch,
    nearest_cached_candidates,
)
from ads.failure_search.paired_materials import (
    SCHEMA,
    InsufficientMaterial,
    TensorSamples,
    _matching,
    available_anchors,
    check_purpose,
    entry_from_attempt,
    independent_sequences,
    match_banks,
    match_reference,
    material_counts,
)
from ads.failure_search.paired_mutation import (
    dependency_maps,
    propose,
    propose_standard,
)
from ads.failure_search.paired_runtime import MeteredCalls, save_trace
from ads.failure_search.paired_state import (
    AttemptScheduler,
    BudgetExceeded,
    GainConfig,
    PairedFrontier,
    PairedSeed,
    Qualification,
    QualifiedArchive,
    ResourceCaps,
    ResourceLedger,
)
from ads.failure_search.paired_statistics import (
    binary_interval,
    binary_summary,
    matched_repetition_difference,
    retention_check,
    summarize_pairs,
    summarize_training_seeds,
)
from ads.failure_search.paired_subset import RiskSubsetPopulation, TerminalSetPopulation
from ads.failure_search.paired_supervision import (
    SupervisionRules,
    anchor_keys,
    observed_conditions,
    save_tensors,
    summarize,
)
from ads.failure_search.semantic_strata import (
    StratumPopulation,
    StratumScheduler,
    input_semantics,
)
from ads.failure_search.terminal_operator_allocation import (
    CHOICES,
    DualFeedback,
    OperatorAllocation,
    propose_allocated,
)
from ads.failure_search.trajectory_diversity import (
    cover_order,
    distance,
    representation,
)
from ads.tests.conftest import AcceleratingPlan, ConstantPlan
from hierarchical_world_model.src.randomness import (
    WORLD_RANDOM_BLOCKS,
    WorldExogenousState,
)

# --- test_search_accounting ---

def seed(identity="a", *, failed=True, labels=True, safe=True, root="root-a", **kw):
    return PairedSeed(
        identity,
        root,
        "physical-" + identity,
        "cut-in/front",
        True,
        1.0,
        (0.0, 0.0),
        Qualification(True, failed, safe, labels),
        "same-supervision",
        "same-exact",
        frozenset({"front/brake"}),
        **kw,
    )


def test_qualification_truth_table_has_no_unverified_parent_or_output():
    for valid, failed, safe, labels in itertools.product(
        (False, True), (False, True), (False, True), (None, False, True)
    ):
        q = Qualification(valid, failed, safe, labels)
        assert q.frontier == (valid and safe and (not failed or labels is True))
        assert q.output == (valid and failed and safe and labels is True)
    assert Qualification(True, True, True, None).status == "tracking_pending"


def test_failure_hash_cannot_transfer_witness_and_pending_cannot_be_parent():
    archive, frontier = QualifiedArchive(), PairedFrontier()
    good = seed()
    assert archive.insert(good) > 0
    for q in (
        Qualification(True, True, False),
        Qualification(True, True, True, None),
        Qualification(True, True, True, False),
    ):
        other_instance = replace(
            good, instance_id="different-exogenous", qualification=q
        )
        assert archive.insert(other_instance) == 0
        assert not frontier.insert(other_instance)
    assert len(archive.outputs) == 1


def test_two_slots_prefer_risk_then_other_root_not_maximum_distance():
    f = PairedFrontier()
    first = seed("a")
    distant_same_root = replace(seed("b"), summary=(100.0, 100.0))
    near_other_root = replace(seed("c", root="root-c"), summary=(0.1, 0.1))
    for s in (first, distant_same_root, near_other_root):
        f.insert(s)
    assert [s.instance_id for s in f.cells[first.cell]] == ["a", "c"]
    # A nonfailed stepping stone may be a parent, but cannot displace a failure
    # in the primary risk slot or obtain failure reward.
    stepping = replace(seed("d", failed=False, labels=None), risk=1e5, root_id="root-d")
    f.insert(stepping)
    assert f.cells[first.cell][0].instance_id == "a"
    assert QualifiedArchive().insert(stepping) == 0


def test_repeated_supervision_stops_quantity_and_q_gain_but_outputs_remain():
    a = QualifiedArchive(GainConfig(saturation=2))
    gains = [a.insert(seed(str(i))) for i in range(5)]
    assert len(a.outputs) == 5
    assert len(a.exact_supervision) == len(a.groups) == len(a.conditions) == 1
    assert gains[0] == pytest.approx(2 + math.log(2))
    assert gains[2] == pytest.approx(math.log(4 / 3))
    assert sum(gains) == pytest.approx(a.objective)
    assert a.insert(seed("0")) == 0


def test_unknown_behavior_has_no_behavior_reward_but_can_add_supervision():
    a = QualifiedArchive()
    assert a.insert(replace(seed(), known_behavior=False, cell="unknown")) == 2
    assert not a.cells


def test_submodularity_for_overlapping_supervision_and_contexts():
    universe = [
        replace(
            seed(str(i)),
            supervision_group=str(i % 2),
            cell=str(i % 3),
            known_behavior=i != 4,
            conditions=frozenset({str(i % 2), str(i % 3)}),
        )
        for i in range(5)
    ]

    def marginal(indices, x):
        a = QualifiedArchive()
        for i in sorted(indices):
            a.insert(universe[i])
        before = a.objective
        gain = a.insert(universe[x])
        assert gain == pytest.approx(a.objective - before)
        return gain

    for x in range(5):
        others = set(range(5)) - {x}
        for states in itertools.product(range(3), repeat=4):
            a = {i for i, s in zip(sorted(others), states) if s == 2}
            b = {i for i, s in zip(sorted(others), states) if s >= 1}
            assert marginal(a, x) >= marginal(b, x) - 1e-12


def test_scheduler_full_failed_attempt_cost_changes_selection_and_keeps_rewards():
    s = AttemptScheduler(window=2, epsilon=0, root_fraction=0.01)
    assert s.choose(["a", "b"]) == "new_root"
    assert s.choose(["a", "b"]) == "a"
    s.record("a", 2, 1)
    assert s.choose(["a", "b"]) == "b"
    s.record("b", 1, 1)
    assert s.choose(["a", "b"]) == "a"
    s.record("a", 0, 100)  # 100 spent on an unsolved witness, not omitted.
    assert s.choose(["a", "b"]) == "b"
    assert s.state()["history"]["a"][0] == (2.0, 1.0)
    s.record("a", 0, 1)
    assert s.index("a") == 0


def test_scheduler_guarantees_new_root_floor_and_determinism():
    a, b = AttemptScheduler(), AttemptScheduler()
    for i in range(100):
        x, y = a.choose(["a", "b"]), b.choose(["b", "a"])
        assert x == y
        a.record(x, i % 3, i + 1)
        b.record(y, i % 3, i + 1)
        assert a.roots >= math.ceil(a.selected * a.root_fraction)


def test_resource_reservation_prevents_physics_overrun_and_interrupted_reexecution():
    ledger = ResourceLedger(ResourceCaps(1, 1, 2, 150))
    t = ledger.reserve("ads", physics_limit=149, instance_id="full-instance")
    with pytest.raises(RuntimeError, match="unresolved"):
        ledger.reserve("witness", physics_limit=1)
    with pytest.raises(ValueError, match="exceeded"):
        ledger.settle(t, physics_steps=150, wall_s=1, cpu_s=1)
    ledger.settle(t, physics_steps=10, wall_s=1, cpu_s=0.1)
    with pytest.raises(BudgetExceeded, match="physics_steps"):
        ledger.reserve("witness", physics_limit=149)
    with pytest.raises(BudgetExceeded, match="ads_executions"):
        ledger.reserve("ads", physics_limit=1)
    t = ledger.reserve("generation")
    ledger.settle(t, physics_steps=0, wall_s=0.1, cpu_s=0.1, status="rejected")
    assert ledger.used["generation_attempts"] == 1
    assert ledger.used["physics_steps"] == 10
    assert ledger.calls[-1]["status"] == "rejected"


# --- test_paired_behavior.py: Behavior categories follow observed events, not contact geometry or intent. ---

def trace(instance, frames=31):
    values = np.tile(instance.event.initial_states, (frames, 1, 1))
    values[:, :, :2] += np.arange(frames)[:, None, None] * 0.04 * values[:, :, 2:4]
    return values


def test_inward_velocity_alone_does_not_count_as_executed_cut_in(instance):
    states = trace(instance)
    states[:, 1, 1] = 4.0
    states[:, 1, 3] = -0.2
    a = describe(states, instance.event)
    assert "npc_cut_in" not in a["families"]
    states[:, 1, 1] = np.linspace(4, 0, len(states))
    states[:, 1, 3] = -4 / 1.2
    b = describe(states, instance.event)
    assert "npc_cut_in" in b["families"]


def test_front_braking_and_rear_approach_are_distinct(instance):
    states = trace(instance)
    states[:, 1, 4] = -2
    front = describe(states, instance.event)
    assert "lead_vehicle_braking" in front["families"]
    states[:, 1, 0] = states[:, 0, 0] - 15
    states[:, 1, 2] = states[:, 0, 2] + 3
    states[:, 0, 4] = -2
    rear = describe(states, instance.event)
    assert "rear_approach_and_ego_deceleration" in rear["families"]
    assert "lead_vehicle_braking" not in rear["families"]
    assert front["cell"] != rear["cell"]


def test_missing_corridor_context_is_never_silently_empty(instance):
    states = trace(instance)
    a = describe(states, instance.event)
    b = describe(states, instance.event, context_complete=True)
    assert a["cell"] != b["cell"]
    assert any(v == "unknown_or_omitted" for _, v in a["canonical"]["occupancy"])
    assert any(v == "empty" for _, v in b["canonical"]["occupancy"])


def test_source_slot_permutation_preserves_cells(instance):
    states = trace(instance)
    states[:, 1, 4] = -2
    permutation = np.array([0, 2, 1, 3, 4, 5, 6])
    event = replace(
        instance.event,
        valid=instance.event.valid[permutation],
        vehicle_dimensions=instance.event.vehicle_dimensions[permutation],
    )
    assert (
        describe(states, instance.event)["cell"]
        == describe(states[:, permutation], event)["cell"]
    )


def test_contact_and_future_cannot_define_precontact_event(instance):
    states = trace(instance)
    states[11:, 1, 4] = -2
    diagnostics = [{"crashed": np.zeros(7, bool)} for _ in range(30)]
    diagnostics[9]["crashed"][0] = True
    result = SimpleNamespace(
        states=states, diagnostics=diagnostics, record={"collision": True}
    )
    observed = precontact_states(result)
    assert len(observed) == 10
    assert "lead_vehicle_braking" not in describe(observed, instance.event)["families"]
    assert "lead_vehicle_braking" in describe(states, instance.event)["families"]


def test_overflow_is_explicit_and_full_event_list_is_auditable(instance):
    states = trace(instance)
    states[:, 1, 4] = -2
    # Two simultaneous observed constraints, with a one-event canonical limit.
    states[:, 2] = states[:, 1]
    states[:, 2, 1] = 4
    states[:, 2, 0] = states[:, 0, 0] + 5
    valid = instance.event.valid.copy()
    valid[2] = True
    event = replace(instance.event, valid=valid)
    result = describe(states, event, rules=BehaviorRules(maximum_events=1))
    assert result["canonical"]["overflow"]
    assert len(result["events"]) > 1


# --- test_paired_materials.py: Equal material means equal distinct demonstrations and actual tensor anchors. ---

def material(identity, safe, sequence, anchors):
    return {
        "material_id": identity,
        "safe_physical_hash": safe,
        "sequence_exact": sequence,
        "anchor_exact": anchors,
    }


def test_matching_uses_augmenting_paths_instead_of_greedy_under_count():
    result = _matching({"left-a": ["right-a", "right-b"], "left-b": ["right-a"]})
    assert result == {"left-a": "right-b", "left-b": "right-a"}


def test_equal_safe_sequences_and_globally_unique_anchors():
    a = [
        material("a1", "s1", "w1", ["k1", "k2", "k3"]),
        material("a2", "s2", "w2", ["k2", "k4"]),
        material("a3", "s1", "w3", ["k5"]),
    ]
    b = [
        material("b1", "t1", "v1", ["j1", "j2"]),
        material("b2", "t2", "v2", ["j2", "j3"]),
    ]
    banks = {"a": {"entries": a}, "b": {"entries": b}}
    matched = match_banks(banks)
    for bank in matched.values():
        assert len(bank["entries"]) == 2
        assert len({e["safe_physical_hash"] for e in bank["entries"]}) == 2
        assert len({e["sequence_exact"] for e in bank["entries"]}) == 2
        anchors = [
            e["anchor_exact"][i] for e in bank["entries"] for i in e["anchor_indices"]
        ]
        assert all(e["anchor_indices"] for e in bank["entries"])
        assert len(anchors) == len(set(anchors)) == 3
    assert match_banks(banks) == matched


def test_reordered_duplicate_anchors_cannot_create_empty_training_sequences():
    entries = [material("a", "s1", "w1", ["same"]), material("b", "s2", "w2", ["same"])]
    assert len(independent_sequences(entries, 1)) == 1


def test_fixed_budget_reference_is_never_truncated_to_fit_an_ordinary_pool():
    reference = {
        "entries": [
            material("r1", "s1", "w1", ["a", "b", "c"]),
            material("r2", "s2", "w2", ["d", "e", "f"]),
        ]
    }
    candidate = {"entries": [material("c1", "t1", "v1", ["x", "y", "z"])]}
    with pytest.raises(InsufficientMaterial) as caught:
        match_reference(reference, candidate)
    assert caught.value.required == {"safe_trajectories": 2, "anchors": 6}
    assert len(reference["entries"]) == 2


def test_reference_counts_only_demonstrations_contributing_actual_unique_anchors():
    reference = {
        "entries": [
            material("r1", "s1", "w", ["a", "b"]),
            material("r2", "unobserved-traffic-change", "w", ["a", "b"]),
        ]
    }
    assert material_counts(reference)["unique_safe_trajectories"] == 1
    assert material_counts(reference)["available_safe_trajectories"] == 2
    candidate = {"entries": [material("c1", "t1", "v1", ["x", "y", "z"])]}
    result = match_reference(reference, candidate)
    assert material_counts(result)["unique_safe_trajectories"] == 1
    assert material_counts(result)["unique_anchors"] == 2
    assert (
        len(reference["entries"]) == 2 and not result["matching"]["reference_truncated"]
    )


@pytest.mark.parametrize("indices", [[-1], [0, 0], [1, 0], [20]])
def test_anchor_selection_cannot_silently_wrap_repeat_or_reorder(indices):
    entry = {**material("a", "s", "w", ["k1", "k2"]), "anchor_indices": indices}
    with pytest.raises(ValueError, match="unique, ordered and in range"):
        available_anchors(entry)


@pytest.mark.parametrize("purpose", ["development", "final_test"])
def test_training_purpose_cannot_be_overridden_by_tensor_metadata(instance, purpose):
    with pytest.raises(ValueError, match="cannot train"):
        check_purpose(replace(instance, purpose=purpose))


def test_actual_saved_tensors_are_used_and_checked(instance, world_factory, tmp_path):
    from ads.common.expert import Candidate

    instance.save(tmp_path / "instance.npz")
    witness = execute_witness(instance, world_factory, Candidate(1, 20))
    tracking = execute_tracking(instance, world_factory, witness)
    assert witness.success and tracking.success
    save_trace(tmp_path, "witness_000", witness)
    save_trace(tmp_path, "tracking_000", tracking)
    samples = demonstration(instance, witness.states, "diffusion_planner")
    summary = summarize(samples)
    write_json(tmp_path / "supervision.json", summary)
    tensors = save_tensors(tmp_path / "supervision.npz", samples)
    row = {
        "instance_id": instance.instance_hash,
        "calls": {"witness": 1, "tracking": 1},
        "supervision_tensors": tensors,
        "original": {"critical_frame": 75},
    }
    config = {
        "assets": instance.assets,
        "supervision_rules": asdict(SupervisionRules()),
    }
    entry = entry_from_attempt(tmp_path, row, config)
    # Two failure files referring to one set of tensors do not double its weight.
    bank = {"schema": SCHEMA, "entries": [entry, entry], **config}
    stored = TensorSamples(bank)
    assert len(stored) == len(set(summary["anchor_exact"]))
    np.testing.assert_array_equal(stored[0]["target"], samples[0]["target"])
    assert "ego_agent_past" not in stored[0]["features"]
    assert stored[0]["scene_id"] == instance.root_sample_id
    changed = {**entry, "tensors": {**tensors, "sha256": "wrong"}}
    with pytest.raises(ValueError, match="bytes changed"):
        TensorSamples({**bank, "entries": [changed]})
    assert tensors["sha256"] == file_hash(tensors["path"])


# --- test_paired_supervision.py: Different failure files do not multiply identical model supervision. ---

def samples(instance):
    states = np.tile(instance.event.initial_states, (150, 1, 1))
    states[:, :, :2] += np.arange(150)[:, None, None] * 0.04 * states[:, :, 2:4]
    return demonstration(instance, states, "diffusion_planner")


def test_equivalence_uses_features_targets_and_masks_ignores_file_identity(instance):
    a = samples(instance)
    b = copy.deepcopy(a)
    for s in b:
        s["instance_id"] = "another-failure-file"
        s["purpose"] = "repair"
    assert summarize(a) == summarize(b)
    b[0]["features"]["lanes"][0, 0, 0] += 1
    assert summarize(a)["sequence_exact"] != summarize(b)["sequence_exact"]
    # Identical executed paths with another mapped feature are different data.
    b = copy.deepcopy(a)
    b[0]["future_valid"][0, 1] = False
    b[0]["target"][0, 1] = 0
    assert summarize(a)["sequence_exact"] != summarize(b)["sequence_exact"]


def test_near_groups_differ_from_exact_and_preserve_mask_changes(instance):
    a = samples(instance)[0]
    b = copy.deepcopy(a)
    # Use a padded zero tensor to make the quantization boundary unambiguous.
    b["features"]["static_objects"][0, 0] = 0.001
    exact_a, near_a = anchor_keys(a, SupervisionRules())
    exact_b, near_b = anchor_keys(b, SupervisionRules())
    assert exact_a != exact_b and near_a == near_b
    b["future_valid"][0, 1] = False
    assert anchor_keys(b, SupervisionRules())[1] != near_a


def test_history_removed_by_model_inputs_does_not_count_as_new_supervision(instance):
    a = samples(instance)[0]
    b = copy.deepcopy(a)
    b["features"]["ego_agent_past"] += 10
    assert anchor_keys(a, SupervisionRules()) == anchor_keys(b, SupervisionRules())


def test_conditions_ignore_hidden_ids_and_keep_missing_context_explicit(instance):
    s = samples(instance)[0]
    q = observed_conditions(s, SupervisionRules())
    s["instance_id"] = "not-observable-random-array-address"
    s["accident_outcome"] = "different"
    assert observed_conditions(s, SupervisionRules()) == q
    assert observed_conditions(s, SupervisionRules(), context_complete=True) != q


def test_no_fabricated_unobserved_labels_or_nan_tensors(instance):
    a = samples(instance)
    last = a[-1]
    assert last["future_valid"][0].sum() == 1
    assert observed_conditions(last, SupervisionRules())
    last["target"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid training tensor"):
        summarize(a)


def test_partial_and_empty_ego_labels_are_not_interchangeable(instance):
    a = samples(instance)[0]
    a["future_valid"][0] = False
    with pytest.raises(ValueError, match="no valid ego"):
        anchor_keys(a, SupervisionRules())


# --- test_paired_statistics.py: Exact rare-event uncertainty and no pseudoreplication across training seeds. ---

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


# --- test_trajectory_diversity.py: Coordinate, participant and pre-contact metric invariants. ---

def test_translation_and_npc_permutation_do_not_create_diversity():
    states = np.zeros((21, 4, 6))
    states[:, :, 0] = np.arange(21)[:, None] + [0, 10, -20, 30]
    states[:, :, 1] = [0, 3.6, 0, -3.6]
    valid = np.ones(4, bool)
    shifted = states[:, [0, 3, 1, 2]].copy()
    shifted[..., :2] += [100, -40]
    assert distance(representation(states, valid), representation(shifted, valid)) < 1e-12
    changed = shifted.copy()
    changed[:, 1, 0] += 5
    assert distance(representation(states, valid), representation(changed, valid)) > 1


def test_lengths_and_actor_counts_remain_visible():
    states = np.zeros((21, 2, 6))
    states[:, 0, 0] = np.linspace(0, 10, 21)
    states[:, 1, 0] = states[:, 0, 0] + 10
    a = representation(states, [True, True])
    long = np.repeat(states, 2, axis=0)
    b = representation(long, [True, True])
    assert distance(a, b) >= 2 * abs(a['duration_s'] - b['duration_s'])
    assert np.isinf(distance(a, representation(states, [True, False])))


def test_cover_is_radius_cover_and_separated_representatives():
    x = np.array([0, .1, 1, 3, 8])
    matrix = abs(x[:, None] - x[None, :])
    order, radii = cover_order(matrix, list('abcde'))
    for radius in (.25, 1., 4.):
        chosen = [i for i, r in zip(order, radii) if r > radius]
        assert (matrix[chosen].min(0) <= radius).all()
        if len(chosen) > 1:
            pairwise = matrix[np.ix_(chosen, chosen)]
            assert (pairwise[np.triu_indices(len(chosen), 1)] > radius).all()


# --- test_witness_solver.py: The first trackable safe candidate, not the first safe flag, stops search. ---

def fake_trace(candidate, safe):
    return SimpleNamespace(
        success=safe,
        execution=TeacherExecution(candidate, safe, 0, 0, [], []),
    )


def test_parent_reexecuted_and_failed_labels_continue_to_next_candidate(instance):
    coarse = witness.coarse_candidates(instance.event)
    calls = []

    def execute(c):
        calls.append(("witness", c))
        return fake_trace(c, True)

    def track(w):
        calls.append(("tracking", w.execution.candidate))
        return fake_trace(w.execution.candidate, len(calls) == 4)

    result = witness.solve(
        instance, failed=True, execute=execute, track=track, parent=coarse[0]
    )
    assert result.qualified
    assert len(calls) == 4
    assert calls[0][0] == "witness" and calls[0][1].speed == 20
    assert result.attempts[0]["origin"] == "nominal"
    assert calls[2] == ("witness", coarse[0])
    assert result.attempts[0]["status"] == "labels_failed"
    assert result.attempts[1]["origin"] == "parent"


@pytest.mark.parametrize("cap,expected", [(1, 1), (2, 2), (3, 3), (4, 4)])
def test_every_failed_tracker_is_charged_to_same_cap(instance, cap, expected):
    calls = []

    def execute(c):
        calls.append("witness")
        return fake_trace(c, True)

    def track(w):
        calls.append("tracking")
        return fake_trace(w.execution.candidate, False)

    result = witness.solve(instance, failed=True, execute=execute, track=track, cap=cap)
    assert len(calls) == expected
    assert not result.qualified
    assert result.witness is None
    assert result.status == "instance_budget_exhausted"


def test_safe_stepping_stone_does_not_run_tracker_or_claim_label_qualification(
    instance,
):
    calls = []

    def execute(c):
        calls.append(c)
        return fake_trace(c, True)

    result = witness.solve(
        instance,
        failed=False,
        execute=execute,
        track=lambda _: pytest.fail("tracker ran"),
    )
    assert result.witness.success
    assert result.tracking is None
    assert not result.qualified
    assert len(calls) == 1


def test_global_resource_failure_does_not_get_counted_as_executed_candidate(instance):
    def execute(c):
        raise BudgetExceeded("physics_steps")

    result = witness.solve(instance, failed=True, execute=execute, track=None)
    assert result.status == "global_budget_exhausted"
    assert not result.attempts


def test_parent_from_another_lane_topology_is_not_executed(instance):
    tried = []

    def execute(c):
        tried.append(c)
        return fake_trace(c, len(tried) > 1)

    result = witness.solve(
        instance, failed=False, execute=execute, track=None, parent=Candidate(999, 20)
    )
    assert tried[0].lane_id != 999
    assert all(c.lane_id != 999 for c in tried)
    assert result.attempts[1]["status"] == "outside_common_family"


def test_ordinary_adaptation_requires_labels_without_requiring_a_failure(instance):
    calls = []

    def execute(candidate):
        calls.append("safe")
        return fake_trace(candidate, True)

    def track(value):
        calls.append("tracker")
        return fake_trace(value.execution.candidate, True)

    result = witness.solve(
        instance, failed=False, require_labels=True, execute=execute, track=track
    )
    assert calls == ["safe", "tracker"]
    assert result.qualified
    assert result.status == "qualified_demonstration"


def test_failure_cannot_opt_out_of_tracking(instance):
    result = witness.solve(
        instance,
        failed=True,
        require_labels=False,
        execute=lambda c: fake_trace(c, True),
        track=lambda w: fake_trace(w.execution.candidate, False),
        cap=2,
    )
    assert not result.qualified


# --- test_repair_comparison_interface.py ---

def test_verified_carl_action_labels_replay_through_the_same_actuator(instance, world_factory):
    candidate = Candidate(1, 19.)
    result = execute_commands(instance, world_factory, candidate)
    assert result.success
    labels = [row["target"] for row in result.samples]
    replay = execute_commands(instance, world_factory, candidate, replay=labels)
    assert replay.success
    np.testing.assert_array_equal(result.states, replay.states)
    np.testing.assert_array_equal(result.controls, replay.controls)
    assert summarize_commands(result.samples) == summarize_commands(replay.samples)
    assert [row["frame_id"] for row in result.samples] == list(range(0, 149, 5))


def test_full_window_safety_accepts_verified_stop_and_keeps_legacy_default(instance, world_factory):
    valid = instance.event.valid.copy()
    states = instance.event.initial_states.copy()
    valid[1:] = False
    states[1:] = 0
    event = replace(instance.event, valid=valid, initial_states=states,
                    soft_reference=np.zeros_like(instance.event.soft_reference))
    subject = replace(instance, event=event)
    subject = replace(subject, event=replace(subject.event, event_id=subject.instance_hash))
    candidate = Candidate(event.geometry.nearest_lane(states[0, :2]), 0.)
    assert not execute_witness(subject, world_factory, candidate).success
    trace = execute_witness(subject, world_factory, candidate, allow_stop=True)
    assert trace.success and len(trace.controls) == 149
    assert np.linalg.norm(trace.states[-1, 0, 2:4]) < 2


def test_failure_validity_stops_at_ego_contact(instance):
    states = np.repeat(instance.event.initial_states[None], 3, axis=0)
    clean = {"crashed": np.zeros(7, bool), "offroad": np.zeros(7, bool)}
    terminal = {"crashed": np.ones(7, bool)}
    assert valid_search_execution(instance, states, [clean, terminal], True)
    assert not valid_search_execution(instance, states, [terminal, terminal], True)


def test_formal_generation_spends_shared_physics_cap(tmp_path):
    ledger = ResourceLedger(ResourceCaps(4, 1, 2, 149))
    meter = MeteredCalls(ledger, tmp_path)
    counters = {"simulated": 0}

    def rejected():
        counters["simulated"] += 148

    meter.call("generation", rejected, physics_limit=149,
               generation_counter=lambda: counters["simulated"])
    assert ledger.used["generation_internal_physics_steps"] == ledger.used["physics_steps"] == 148


# --- test_search_engine ---

def test_common_candidate_library_order_is_context_based_and_deduplicated():
    from ads.common.expert import Candidate

    a, b, c = Candidate(1, 20), Candidate(1, 15), Candidate(1, 25)
    cache = [
        (np.zeros(24), a, "second"),
        (np.ones(24), b, "third"),
        (np.zeros(24), a, "first"),
        (np.full(24, 2), c, "fourth"),
    ]
    assert nearest_cached_candidates(cache, np.zeros(24), 2) == [a, b]
    assert nearest_cached_candidates(cache, np.full(24, 2), 1) == [c]
    assert nearest_cached_candidates(cache, np.zeros(24), 0) == []


def test_complete_calls_are_journaled_and_only_safe_instances_enter_frontier(
    source, world_factory, evt, tmp_path
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    search = PairedSearch(
        source,
        evaluator,
        world_factory,
        tmp_path / "run",
        ResourceCaps(20, 3, 6, 149 * 9),
        config=PairedConfig(initial_samples=1, solver_cap=2),
    )
    archive = search.run()
    assert search.resources.used["ads_executions"] == 3
    assert search.resources.used["verification_executions"] == 3
    assert not archive.outputs  # Safe behavior is a stepping stone, not a failure.
    assert sum(len(v) for v in search.frontier.cells.values()) >= 1
    rows = [
        json.loads(s) for s in (tmp_path / "run/calls.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2 * len(search.resources.calls)
    for reserved, settled in zip(rows[::2], rows[1::2]):
        assert reserved["event"] == "reserved"
        assert settled["event"] == "settled"
        assert reserved["index"] == settled["index"]
    assert any(row["parent"] is not None for row in search.attempts)
    assert all(
        s.qualification.frontier for v in search.frontier.cells.values() for s in v
    )
    verified = audit(tmp_path / "run")
    assert verified["strict_explicit_provenance"]
    assert verified["resource_calls"] == len(search.resources.calls)
    journal = tmp_path / "run/attempts.jsonl"
    attempts = [json.loads(line) for line in journal.read_text().splitlines()]
    attempts[0]["reward"] = 1.0
    journal.write_text("\n".join(json.dumps(row) for row in attempts) + "\n")
    with pytest.raises(ValueError, match="marginal reward"):
        audit(tmp_path / "run")


def test_no_physics_reservation_means_no_unrecorded_ads_execution(
    source, world_factory, evt, tmp_path
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    search = PairedSearch(
        source,
        evaluator,
        world_factory,
        tmp_path / "run",
        ResourceCaps(20, 3, 6, 0),
        config=PairedConfig(initial_samples=1),
    )
    search.run()
    assert search.resources.used["generation_attempts"] == 1
    assert search.resources.used["ads_executions"] == 0
    assert not search.frontier.cells
    assert search.attempts[0]["status"] == "global_budget_exhausted_before_ads"


def test_incomplete_source_directory_is_never_silently_restarted(
    source, world_factory, evt, tmp_path
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    destination = tmp_path / "run"
    destination.mkdir()
    (destination / "state.json").write_text('{"status":"running"}')
    with pytest.raises(ValueError, match="explicit resume"):
        PairedSearch(
            source, evaluator, world_factory, destination, ResourceCaps(1, 1, 1, 149)
        )


def test_repeated_identity_keeps_first_archived_pair_for_training(
    source, instance, collision_factory, evt, tmp_path
):
    from ads.failure_search.paired_materials import TensorSamples, collect_search_runs

    evaluator = WorldEvaluator(
        AcceleratingPlan(),
        "diffusion_planner",
        collision_factory,
        evt,
        dependency_scope="full",
    )
    search = PairedSearch(
        source,
        evaluator,
        collision_factory,
        tmp_path / "run",
        ResourceCaps(2, 2, 4, 149 * 6),
        config=PairedConfig(method="iid", initial_samples=1, solver_cap=2),
    )
    search._root = lambda: instance
    archive = search.run()
    assert len(archive.outputs) == 1
    key = next(iter(archive.outputs))
    assert search.output_paths[key].endswith("000000")
    assert search.parents[instance.instance_hash]["path"].endswith("000001")
    bank = collect_search_runs([tmp_path / "run"])
    assert len(bank["entries"]) == 1
    assert bank["entries"][0]["source_attempt"].endswith("000000")
    assert len(TensorSamples(bank)) > 0
    resumed = PairedSearch(
        source,
        evaluator,
        collision_factory,
        tmp_path / "run",
        ResourceCaps(2, 2, 4, 149 * 6),
        config=PairedConfig(method="iid", initial_samples=1, solver_cap=2),
        resume=True,
    )
    assert resumed.output_paths == search.output_paths
    assert resumed.resources.used == search.resources.used


@pytest.mark.parametrize("method", ["paired", "risk_subset", "semantic_qd"])
def test_committed_boundary_resume_preserves_rng_frontier_cache_and_cost(
    source, world_factory, evt, tmp_path, method
):
    from ads.common.instances import GeneratedSource

    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    caps = ResourceCaps(20, 4, 8, 149 * 12)
    config = PairedConfig(method=method, initial_samples=1, solver_cap=2)
    search = PairedSearch(
        source, evaluator, world_factory, tmp_path / "run", caps, config=config
    )
    search.step()
    search.step()
    previous_calls = len(search.resources.calls)
    fresh_source = GeneratedSource(
        source.sampler,
        source.assets,
        master_seed=source.master_seed,
        purpose=source.purpose,
        stream=source.stream,
    )
    resumed = PairedSearch(
        fresh_source,
        evaluator,
        world_factory,
        tmp_path / "run",
        caps,
        config=config,
        resume=True,
    )
    assert resumed.resources.used == search.resources.used
    assert len(resumed.resources.calls) == previous_calls  # restoring does not execute
    assert resumed.scheduler.state() == search.scheduler.state()
    assert resumed.rng.bit_generator.state == search.rng.bit_generator.state
    assert resumed.risk_subset.state() == search.risk_subset.state()
    assert resumed.frontier.cells == search.frontier.cells
    checkpoint = json.loads((tmp_path / "run/state.json").read_text())
    assert resumed.active_runtime()["wall_s"] >= checkpoint["active_runtime"]["wall_s"]
    assert len(resumed.cache) == len(search.cache)
    resumed.run()
    assert resumed.resources.used["ads_executions"] == 4
    assert audit(tmp_path / "run")["status"] == "passed"
    elapsed = [row["active_search_wall_s"] for row in resumed.attempts]
    assert elapsed == sorted(elapsed)
    with pytest.raises(ValueError, match="configuration, policy, source stream"):
        PairedSearch(
            fresh_source,
            evaluator,
            world_factory,
            tmp_path / "run",
            caps,
            config=PairedConfig(method=method, initial_samples=1, solver_cap=3),
            resume=True,
        )


def test_mid_call_interruption_cannot_roll_back_or_reexecute_for_free(
    source, world_factory, evt, tmp_path
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    caps = ResourceCaps(20, 4, 8, 149 * 12)
    config = PairedConfig(initial_samples=1, solver_cap=2)
    search = PairedSearch(
        source, evaluator, world_factory, tmp_path / "run", caps, config=config
    )
    search.step()

    def interrupted():
        raise ArithmeticError("simulated interruption after reservation")

    with pytest.raises(ArithmeticError):
        search.calls.call("witness", interrupted, physics_limit=149)
    journal = (tmp_path / "run/calls.jsonl").read_bytes()
    resources = (tmp_path / "run/resources.json").read_bytes()
    assert search.resources.pending is not None
    with pytest.raises(ValueError, match="fully committed audited attempt boundary"):
        PairedSearch(
            source,
            evaluator,
            world_factory,
            tmp_path / "run",
            caps,
            config=config,
            resume=True,
        )
    assert (tmp_path / "run/calls.jsonl").read_bytes() == journal
    assert (tmp_path / "run/resources.json").read_bytes() == resources


# --- test_adaptive_subset.py: Terminal sets and dual ledgers: invariants, real execution and recovery. ---

def test_terminal_set_retains_distinct_frozen_parents_and_defers_children():
    rng = np.random.default_rng(7)
    pop = TerminalSetPopulation(0.25)
    scores = dict(a=1, duplicate=1, b=1, c=1, d=1, new=1, root=1)
    for identity in ('a', 'duplicate', 'b', 'c'):
        pop.register(identity, 'a' if identity == 'duplicate' else identity)
        pop.observe(identity, chain=False, scores=scores, rng=rng)
    pop.start(scores, rng)
    assert len(pop.current) == 3
    frozen = list(pop.current)
    pop.register('new', 'new')
    pop.observe('new', chain=True, scores=scores, rng=rng)
    assert pop.current == frozen
    pop.register('root', 'root')
    pop.observe('root', chain=False, scores=scores, rng=rng)
    assert pop.current == frozen
    pop.observe(None, chain=True, scores=scores, rng=rng)
    pop.observe(None, chain=True, scores=scores, rng=rng)
    assert len(pop.current) == 4
    assert len({pop.failure_hashes[i] for i in pop.current}) == 4
    assert pop.terminal_rounds == 2
    # Saved round state includes pending children and traversal cursor.
    resumed = TerminalSetPopulation(0.25)
    for k, v in json.loads(json.dumps(pop.state())).items():
        setattr(resumed, k, v)
    r2 = np.random.default_rng()
    r2.bit_generator.state = rng.bit_generator.state
    for _ in range(10):
        assert pop.parent() == resumed.parent()
        pop.observe(None, chain=True, scores=scores, rng=rng)
        resumed.observe(None, chain=True, scores=scores, rng=r2)
    assert pop.state() == resumed.state()


def test_terminal_pre_saturation_is_identical_to_standard_population():
    a, t = RiskSubsetPopulation(0.25), TerminalSetPopulation(0.25)
    r1, r2 = np.random.default_rng(42), np.random.default_rng(42)
    scores = {str(i): (i + 1) / 20 for i in range(10)}
    for i in range(8):
        for p, r in ((a, r1), (t, r2)):
            p.observe(str(i), chain=False, scores=scores, rng=r)
    for p, r in ((a, r1), (t, r2)):
        p.start(scores, r)
    for i in range(40):
        for p, r in ((a, r1), (t, r2)):
            p.observe(str(i % 10), chain=True, scores=scores, rng=r)
        assert a.state() == {k: t.state()[k] for k in a.state()}
        assert r1.bit_generator.state == r2.bit_generator.state


def test_shadow_detects_only_distribution_difference_and_resumes():
    dual = DualFeedback()
    dual.tables(1.0)
    for _ in range(8):
        dual.record('terminal', 'scenario_uniform', 0, 1, 0.5)
    assert dual.different
    assert dual.max_probability_difference > 1e-12
    restored = DualFeedback.from_state(dual.state())
    assert restored.state() == dual.state()
    assert dual.collision_reward('x', 'known', True) == 2
    assert dual.collision_reward('x', 'known', True) == 0


@pytest.mark.parametrize('expansion,allocated,kind', [
    (False, False, 'qualified'), (False, True, 'qualified'),
    (True, True, 'qualified'), (True, True, 'collision'),
])
def test_dual_execution_audit_restore(source, world_factory, evt, tmp_path, expansion, allocated, kind):
    from ads.common.evaluation import WorldEvaluator
    from ads.common.instances import GeneratedSource
    from ads.failure_search.paired_audit import audit
    from ads.failure_search.paired_engine import PairedConfig, PairedSearch
    from ads.failure_search.paired_state import ResourceCaps

    evaluator = WorldEvaluator(ConstantPlan(), 'diffusion_planner', world_factory,
                               evt, dependency_scope='full')
    config = PairedConfig(method='risk_subset', initial_samples=4, solver_cap=2,
                          semantic_trial=True, elite_fraction=0.25,
                          terminal_expansion=expansion, dual_feedback=True,
                          operator_feedback=allocated, feedback_kind=kind)
    caps = ResourceCaps(120, 24, 96, 149 * 120)
    search = PairedSearch(source, evaluator, world_factory, tmp_path, caps, config=config)
    search.run(stop_ads=16)
    audit(tmp_path)
    fresh = GeneratedSource(source.sampler, source.assets, master_seed=source.master_seed,
                            purpose=source.purpose, stream=source.stream)
    resumed = PairedSearch(fresh, evaluator, world_factory, tmp_path, caps,
                           config=config, resume=True)
    assert resumed.dual_feedback.state() == search.dual_feedback.state()
    resumed.run()
    audit(tmp_path)
    path = tmp_path / 'attempts.jsonl'
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    next(r for r in rows if r.get('dual_feedback'))['dual_feedback']['collision_utility'] += 1
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(ValueError):
        audit(tmp_path)


@pytest.mark.parametrize('kind', ['qualified', 'collision'])
def test_terminal_set_uses_real_safe_labels_and_dual_audit(
    source, collision_factory, evt, tmp_path, kind
):
    _run_terminal_credit_audit(
        source, collision_factory, evt, tmp_path, 'risk_subset',
        terminal_expansion=True, dual_feedback=True, feedback_kind=kind,
    )


def test_sorted_json_preserves_first_qualified_identity_and_pending_round():
    pop = TerminalSetPopulation(0.25)
    scores = {i: 1.0 for i in ("z_first", "a_later", "b", "c", "child")}
    rng = np.random.default_rng(31)
    for identity, digest in (("z_first", "duplicate"), ("a_later", "duplicate"), ("b", "b"), ("c", "c")):
        pop.register(identity, digest)
        pop.observe(identity, chain=False, scores=scores, rng=rng)
    pop.start(scores, rng)
    pop.register("child", "child")
    pop.observe("child", chain=True, scores=scores, rng=rng)
    saved = json.loads(json.dumps(pop.state(), sort_keys=True))
    resumed = TerminalSetPopulation(0.25)
    for key, value in saved.items():
        setattr(resumed, key, value)
    r2 = np.random.default_rng()
    r2.bit_generator.state = rng.bit_generator.state
    assert resumed._distinct(["a_later"]) == ["z_first"]
    for _ in range(15):
        assert pop.parent() == resumed.parent()
        pop.observe(None, chain=True, scores=scores, rng=rng)
        resumed.observe(None, chain=True, scores=scores, rng=r2)
        assert pop.state() == resumed.state()


def test_legacy_chronology_is_reconstructed_only_from_qualified_journal_order():
    pop=TerminalSetPopulation(.25)
    pop.failure_hashes={'a_later':'same','b':'other','z_first':'same'}
    pop.restore_chronology(['z_first','a_later','z_first','b'])
    assert pop._distinct(['a_later','b'])==['z_first','b']
    with pytest.raises(ValueError):
        pop.restore_chronology(['z_first','a_later'])


def test_terminal_exploration_keeps_high_risk_noncollision_roots_evolvable():
    pop = TerminalSetPopulation(.25, exploration_slots=4)
    rng = np.random.default_rng(4)
    scores = {'collision': 1., 'probe': .7, 'child': .8, 'old_root_safe': .9}
    pop.register_context('collision', 'old_root', 1.)
    pop.register('collision', 'physical_collision')
    pop.observe('collision', chain=False, scores=scores, rng=rng)
    pop.register_context('probe', 'new_root', .7)
    pop.observe('probe', chain=False, scores=scores, rng=rng)
    pop.register_context('old_root_safe', 'old_root', .9)
    pop.observe('old_root_safe', chain=False, scores=scores, rng=rng)
    # Saturation has already been reached by preceding collision descendants.
    pop.threshold = 1.
    pop.start(scores, rng)
    assert pop.threshold == 1.
    assert 'probe' in pop.current
    assert 'old_root_safe' not in pop.current
    while pop.parent() != 'probe':
        pop.observe(None, chain=True, scores=scores, rng=rng)
    pop.register_context('child', 'new_root', .8)
    pop.observe('child', chain=True, scores=scores, rng=rng)
    assert 'child' in pop.current or 'child' in pop.population
    assert pop.parent_visits['new_root'] == 1


def test_root_cell_decay_reduces_same_root_reward_without_hiding_outputs():
    from ads.failure_search.paired_state import (
        GainConfig,
        PairedSeed,
        Qualification,
        QualifiedArchive,
    )
    archive = QualifiedArchive(GainConfig(saturation=32, quantity=1., behavior=1.,
                                          supervision=.5, root_cell_decay=True))
    def add(identity, root):
        return archive.insert(PairedSeed(identity, root, identity, 'cell', True, 2., (0.,),
                                        Qualification(True, True, True, True), 'group', identity))
    first, repeat, fresh = add('a', 'root'), add('b', 'root'), add('c', 'fresh')
    assert repeat < first
    assert fresh > repeat
    assert len(archive.outputs) == 3
    assert archive.objective == sum(archive.realized_gains)


def test_probe_risk_quantile_is_invariant_to_same_root_replication():
    def select(copies):
        pop=TerminalSetPopulation(.25,exploration_slots=4)
        pop.target_size=64
        pop.register_context('failure','failed_root',1.)
        pop.register('failure','physical_failure')
        for i in range(copies):
            pop.register_context(f'crowded_{i}','crowded',.8)
        pop.parent_visits['crowded']=100
        for i,score in enumerate((.1,.2,.3,.35,.4,.45,.46,.47)):
            pop.register_context(f'fresh_{i}',f'root_{i}',score)
        pop._exploratory_round(np.random.default_rng(17))
        return {pop.contexts[i][0] for i in pop.current}
    expected={'failed_root','crowded','root_6','root_7'}
    assert select(1)==select(100)==expected


# --- test_operator_feedback_engine.py: The revised proposal mixture must survive execution, audit and resume. ---

class GapConditionedPlan:
    network=torch.nn.Identity()

    def reset(self, context):
        self.speed=None

    def predict(self, observation, deterministic=True):
        states=observation['scene'].states
        if self.speed is None:
            self.speed=45. if states[1,0]-states[0,0]<35. else float(np.linalg.norm(states[0,2:4]))
        return np.column_stack((np.arange(1,81)*.1*self.speed,np.zeros((80,2)))).astype(np.float32),None


@pytest.mark.parametrize("method", ["risk_subset", "stratified_adaptive"])
def test_allocated_execution_replays_credit_kernels_and_resume(
    source, world_factory, evt, tmp_path, method
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    config = PairedConfig(
        method=method, initial_samples=4, solver_cap=2, semantic_trial=True,
        supported_strata=("F1R0A0",), elite_fraction=0.25, operator_feedback=True,
    )
    caps = ResourceCaps(120, 24, 96, 149 * 120)
    search = PairedSearch(source, evaluator, world_factory, tmp_path, caps, config=config)
    for _ in range(18):
        search.step()
    assert search.operator_allocation.completed_mutations >= 8
    assert audit(tmp_path)["operator_feedback"]["status"] == "passed"
    before, saved = len(search.resources.calls), search.operator_allocation.state()
    fresh = GeneratedSource(
        source.sampler, source.assets, master_seed=source.master_seed,
        purpose=source.purpose, stream=source.stream,
    )
    resumed = PairedSearch(
        fresh, evaluator, world_factory, tmp_path, caps, config=config, resume=True
    )
    assert len(resumed.resources.calls) == before
    assert resumed.operator_allocation.state() == saved
    resumed.run()
    result = audit(tmp_path)
    assert result["operator_feedback"]["completed_mutations"] >= 8
    assert resumed.global_root_ads >= np.ceil(
        resumed.resources.used["ads_executions"] * 0.2
    )

    # Altering historical selection, kernel replay or credited utility must fail.
    path = tmp_path / "attempts.jsonl"
    original = path.read_text()
    for alteration in ("probabilities", "seed", "utility", "phase"):
        rows = [json.loads(line) for line in original.splitlines()]
        row = next(r for r in rows if r.get("operator_feedback") and r["instance_id"])
        if alteration == "probabilities":
            row["proposal"]["probabilities"]["joint"] += 0.01
        elif alteration == "seed":
            seeds = row["proposal"]["mutation_seeds"]
            seeds[next(iter(seeds))] += 1
        elif alteration == "utility":
            row["operator_feedback"]["utility"] += 0.5
        else:
            row["operator_feedback"]["phase"] = "terminal" if (
                row["operator_feedback"]["phase"] == "progress"
            ) else "progress"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        try:
            with pytest.raises(ValueError):
                audit(tmp_path)
        finally:
            path.write_text(original)


def _run_terminal_credit_audit(
    source, collision_factory, evt, tmp_path, method, **extra_config
):
    evaluator = WorldEvaluator(
        AcceleratingPlan(), "diffusion_planner", collision_factory, evt,
        dependency_scope="full",
    )
    search = PairedSearch(
        source, evaluator, collision_factory, tmp_path,
        ResourceCaps(120, 18, 72, 149 * 90),
        config=PairedConfig(
            method=method, initial_samples=4, solver_cap=2, semantic_trial=True,
            supported_strata=("F1R0A0",), elite_fraction=0.25, operator_feedback=True,
            **extra_config,
        ),
    )
    search.run()
    terminal = [row for row in search.attempts if (
        row.get("operator_feedback", {}).get("phase") == "terminal"
    )]
    assert len(terminal) >= 2
    assert search.archive.outputs
    assert all(row["operator_feedback"]["threshold_before"] == 1 for row in terminal)
    assert all(0 <= row["operator_feedback"]["utility"] <= 2 for row in terminal)
    assert audit(tmp_path)["operator_feedback"]["status"] == "passed"


@pytest.mark.parametrize("method", ["risk_subset", "stratified_adaptive"])
def test_terminal_credit_is_audited_with_executed_safe_labels(
    source, collision_factory, evt, tmp_path, method
):
    _run_terminal_credit_audit(source, collision_factory, evt, tmp_path, method)


def test_terminal_nonfailed_probes_use_parent_threshold_and_progress_history(
    source,collision_factory,evt,tmp_path,
):
    evaluator=WorldEvaluator(GapConditionedPlan(),'diffusion_planner',collision_factory,evt,
                             dependency_scope='full')
    config=PairedConfig(method='risk_subset',initial_samples=8,solver_cap=2,
                        semantic_trial=True,elite_fraction=.25,operator_feedback=True,
                        terminal_expansion=True,root_exploration_slots=4,
                        probe_parent_feedback=True,seed=71)
    caps=ResourceCaps(160,24,96,149*140)
    search=PairedSearch(source,evaluator,collision_factory,tmp_path,caps,config=config)
    search.run()
    probes=[r for r in search.attempts if r.get('operator_feedback',{}).get('probe_parent')]
    assert probes
    assert all(r['operator_feedback']['population_threshold_before']==1.
               and r['operator_feedback']['threshold_before']<1.
               and r['operator_feedback']['phase']=='progress' for r in probes)
    assert audit(tmp_path)['operator_feedback']['status']=='passed'
    fresh=GeneratedSource(source.sampler,source.assets,master_seed=source.master_seed,
                          purpose=source.purpose,stream=source.stream)
    resumed=PairedSearch(fresh,evaluator,collision_factory,tmp_path,caps,config=config,resume=True)
    assert resumed.operator_allocation.state()==search.operator_allocation.state()
    path=tmp_path/'attempts.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    next(r for r in rows if r.get('operator_feedback',{}).get('probe_parent'))['operator_feedback']['probe_parent']=False
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(ValueError,match='probe feedback'):
        audit(tmp_path)


# --- test_semantic_search.py: Physical roles, conditional costs and independent layer state invariants. ---

def test_physical_roles_ignore_slot_names_and_preserve_alongside(instance):
    event = instance.event
    states = event.initial_states.copy()
    valid = event.valid.copy()
    valid[:4] = True
    states[1, :2] = [-20, 0]  # A nominal front slot physically lies behind.
    states[2, :2] = [1, 4]  # Adjacent and longitudinally alongside.
    states[3, :2] = [2, 0]  # Same-lane alongside is neither front nor rear.
    result = input_semantics(states, valid, event.vehicle_dimensions, event.geometry)
    assert result["stratum"] == "F0R1A1"
    assert result["alongside"]
    assert result["roles"][0]["relation"] == "rear"


def test_population_qualifications_threshold_and_rejected_chain_hold():
    population = StratumPopulation(capacity=4, minimum=4, batch=4)
    rng = np.random.default_rng(3)
    scores = {str(i): i / 10 for i in range(4)}
    for i, val in scores.items():
        population.observe(
            i, score=val, parent=None, executed=True, scores=scores, rng=rng
        )
    assert population.threshold == pytest.approx(0.225)
    assert population.parent() == "3"
    before = list(population.chain)
    assert not population.observe(
        None, score=0, parent="3", executed=True, scores=scores, rng=rng
    )
    assert population.chain == before
    assert population.threshold == pytest.approx(0.225)


def test_scheduler_random_ties_and_complete_cost():
    scheduler = StratumScheduler(["a", "b", "c"], adaptive=True, epsilon=0)
    scheduler.reference_cost = 2
    for h in scheduler.strata:
        scheduler.record(h, 0, 1)
    rng = np.random.default_rng(10)
    assert set(scheduler.choose(rng) for _ in range(30)) == {"a", "b", "c"}
    scheduler.history["a"].clear()
    scheduler.record("a", 0, 100)
    assert scheduler.index("a") < scheduler.index("b")


@pytest.mark.parametrize("method", ["risk_subset", "semantic_qd"])
def test_trial_baselines_do_not_add_a_second_root_refresh_schedule(
    source, world_factory, evt, tmp_path, method
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    search = PairedSearch(
        source,
        evaluator,
        world_factory,
        tmp_path,
        ResourceCaps(100, 100, 100, 149 * 200),
        config=PairedConfig(
            method=method, initial_samples=1, solver_cap=2, semantic_trial=True
        ),
    )
    search.step()
    # The completed root already satisfies the cumulative floor for the next
    # proposal. Repeated selection must not secretly apply another root coin.
    assert all(search._select()[0] != "new_root" for _ in range(100))


@pytest.mark.parametrize(
    "method",
    ["stratified_uniform", "stratified_adaptive", "risk_subset", "semantic_qd", "iid"],
)
def test_trial_executes_requalifies_and_resumes_without_new_calls(
    source, world_factory, evt, tmp_path, method
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    config = PairedConfig(
        method=method,
        initial_samples=4,
        solver_cap=2,
        semantic_trial=True,
        supported_strata=("F1R0A0",),
        elite_fraction=0.25,
    )
    caps = ResourceCaps(40, 12, 24, 149 * 36)
    search = PairedSearch(
        source, evaluator, world_factory, tmp_path, caps, config=config
    )
    for _ in range(9):
        search.step()
    before = len(search.resources.calls)
    fresh_source = GeneratedSource(
        source.sampler,
        source.assets,
        master_seed=source.master_seed,
        purpose=source.purpose,
        stream=source.stream,
    )
    resumed = PairedSearch(
        fresh_source,
        evaluator,
        world_factory,
        tmp_path,
        caps,
        config=config,
        resume=True,
    )
    assert len(resumed.resources.calls) == before
    assert resumed.stratum_scheduler.state() == search.stratum_scheduler.state()
    assert {h: p.state() for h, p in resumed.strata.items()} == {
        h: p.state() for h, p in search.strata.items()
    }
    resumed.run()
    assert resumed.resources.used["ads_executions"] == 12
    assert resumed.global_root_ads >= np.ceil(12 * 0.2)
    assert not any(
        a["origin"] == "parent"
        for row in resumed.attempts
        for a in row.get("solver_attempts", [])
    )
    assert audit(tmp_path)["status"] == "passed"


def test_conditional_misses_charge_every_draw_and_never_execute_other_strata(
    source, world_factory, evt, tmp_path
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    search = PairedSearch(
        source,
        evaluator,
        world_factory,
        tmp_path,
        ResourceCaps(7, 3, 6, 149 * 9),
        config=PairedConfig(
            method="stratified_uniform",
            initial_samples=1,
            solver_cap=2,
            semantic_trial=True,
            supported_strata=("F0R0A0",),
        ),
    )
    search.run()
    assert search.resources.used["generation_attempts"] == 7
    assert search.resources.used["ads_executions"] == 1
    assert not search.strata["F0R0A0"].members
    missed = search.attempts[-1]
    assert missed["status"] == "conditional_root_missed"
    assert len(missed["conditional_root_draws"]) == 6
    assert missed["scheduling_reward"] == 0
    assert audit(tmp_path)["status"] == "passed"
    assert (
        json.loads((tmp_path / "state.json").read_text())["status"] == "budget_complete"
    )


# --- test_paired_subset.py: Risk chains retain qualified states when feasibility/threshold checks reject. ---

def test_subset_levels_use_empirical_elites_and_qualified_rejection_states():
    rng = np.random.default_rng(12)
    pop = RiskSubsetPopulation(elite_fraction=0.5)
    scores = {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4, "below": 0.01, "higher": 0.9}
    for key in ("a", "b", "c", "d"):
        pop.observe(key, chain=False, scores=scores, rng=rng)
    pop.start(scores, rng)
    assert pop.threshold == pytest.approx(0.25)
    assert set(pop.current) == {"c", "d"}
    parent = pop.parent()
    pop.observe(None, chain=True, scores=scores, rng=rng)
    assert pop.next_population[-1] == parent
    parent = pop.parent()
    pop.observe("below", chain=True, scores=scores, rng=rng)
    assert pop.threshold >= 0.25
    assert "below" not in pop.current
    pop.observe("higher", chain=True, scores=scores, rng=rng)
    assert "higher" in pop.current
    assert set(pop.population) <= set(scores) - {"below"}


def test_single_particle_chain_keeps_accepted_new_state():
    rng = np.random.default_rng(12)
    pop = RiskSubsetPopulation()
    scores = {"a": 0.1, "b": 1.0}
    pop.observe("a", chain=False, scores=scores, rng=rng)
    pop.start(scores, rng)
    pop.observe("b", chain=True, scores=scores, rng=rng)
    assert pop.parent() == "b"
    assert pop.threshold == 1.0


def test_fresh_below_threshold_root_does_not_become_conditional_seed():
    rng = np.random.default_rng(12)
    pop = RiskSubsetPopulation()
    scores = {"a": 0.8, "low": 0.1, "fresh": 0.9}
    pop.observe("a", chain=False, scores=scores, rng=rng)
    pop.start(scores, rng)
    pop.observe("low", chain=False, scores=scores, rng=rng)
    assert pop.parent() == "a"
    pop.observe("fresh", chain=False, scores=scores, rng=rng)
    assert pop.parent() == "fresh"


# --- test_paired_mutation.py: Sparse response mutation and fallback use full instance address identities. ---

def record(indices, *, scope="full", missing=()):
    return {
        "dependency_scope": scope,
        "input_dependencies": {"policy_response_innovations": list(indices)},
        "maneuver_unobserved_frames": list(missing),
    }


def test_paired_proposal_changes_only_unprotected_selected_addresses():
    omega = WorldExogenousState.sample(1, seed=13)
    maps = dependency_maps(omega, record([1, 2, 3]), record([2]), record([3]))
    assert maps["contrast_available"]
    proposed, audit = propose(
        omega, "contrast", maps, beta=0.2, rng=np.random.default_rng(17)
    )
    for name, original in omega.as_dict().items():
        changed = np.flatnonzero(original != proposed.as_dict()[name]).tolist()
        assert changed == ([1] if name == "policy_response_innovations" else [])
    assert audit["selected_coordinates"] == {"policy_response_innovations": [1]}


@pytest.mark.parametrize(
    "w", [record([1]), record([], scope="critical"), record([], missing=[3])]
)
def test_empty_or_incompletely_observed_contrast_is_unavailable(w):
    omega = WorldExogenousState.sample(1, seed=13)
    maps = dependency_maps(omega, record([1]), w)
    assert not maps["contrast_available"]
    with pytest.raises(ValueError, match="unavailable"):
        propose(omega, "contrast", maps, beta=0.2, rng=np.random.default_rng(1))
    # Independent static/joint proposals remain possible even without a contrast.
    assert propose(omega, "general", maps, beta=0.2, rng=np.random.default_rng(1))[0]
    assert propose(omega, "joint", maps, beta=0.2, rng=np.random.default_rng(1))[0]


def test_single_execution_control_has_same_pcn_scale_but_different_feedback():
    omega = WorldExogenousState.sample(1, seed=13)
    maps = dependency_maps(omega, record([1, 2, 3]), record([2, 3]))
    _, paired = propose(omega, "contrast", maps, beta=0.2, rng=np.random.default_rng(1))
    _, single = propose(
        omega,
        "contrast",
        maps,
        beta=0.2,
        rng=np.random.default_rng(1),
        single_execution=True,
    )
    assert paired["beta"] == single["beta"] == 0.2
    assert paired["selected_coordinates"]["policy_response_innovations"] == [1]
    assert single["selected_coordinates"]["policy_response_innovations"] == [1, 2, 3]


def test_out_of_instance_dependency_addresses_fail_instead_of_wrapping():
    omega = WorldExogenousState.sample(1, seed=13)
    with pytest.raises(ValueError, match="outside"):
        dependency_maps(omega, record([-1]), record([]))


def test_standard_baseline_has_local_and_joint_prior_kernels():
    omega = WorldExogenousState.sample(1, seed=13)
    kinds, preserved_scenario = set(), False
    for seed in range(50):
        child, audit = propose_standard(
            omega, beta=0.2, rng=np.random.default_rng(seed)
        )
        kinds.add(audit["kernel_kind"])
        if audit["kernel_kind"] == "block":
            assert len(audit["selected_coordinates"]) == 1
            if "scenario_uniform" not in audit["selected_coordinates"]:
                assert np.array_equal(child.scenario_uniform, omega.scenario_uniform)
                preserved_scenario = True
    assert kinds == {"block", "joint"}
    assert preserved_scenario


# --- test_terminal_operator_allocation.py ---

def test_probability_floor_and_fixed_joint_share():
    allocation = OperatorAllocation(("initial", "response"), reference_cost_s=2)
    for phase in ("progress", "terminal"):
        q = allocation.probabilities(phase)
        assert q == {"joint": 0.2, "initial": 0.4, "response": 0.4}
        assert sum(q.values()) == pytest.approx(1)


def test_zero_credit_is_deprioritized_and_phase_histories_are_separate():
    allocation = OperatorAllocation(("initial", "response"), reference_cost_s=2, batch_size=1)
    for _ in range(10):
        allocation.probabilities("terminal")
        allocation.record("terminal", "initial", utility=2, complete_cost_s=2)
        allocation.probabilities("terminal")
        allocation.record("terminal", "response", utility=0, complete_cost_s=2)
    q = allocation.probabilities("terminal")
    assert q["initial"] > q["response"] >= 0.8 * 0.15 / 2
    assert q["joint"] == 0.2
    assert allocation.probabilities("progress")["initial"] == 0.4


def test_batch_freezing_survives_json_restore():
    allocation = OperatorAllocation(("initial", "response"), reference_cost_s=2)
    initial = allocation.probabilities("terminal")
    for _ in range(7):
        allocation.record("terminal", "initial", utility=2, complete_cost_s=2)
        assert allocation.probabilities("terminal") == initial
    restored = OperatorAllocation.from_state(json.loads(json.dumps(allocation.state())))
    assert restored.probabilities("terminal") == initial
    for item in (allocation, restored):
        item.record("terminal", "initial", utility=2, complete_cost_s=2)
    assert restored.probabilities("terminal") == allocation.probabilities("terminal")
    assert restored.probabilities("terminal")["initial"] > initial["initial"]


def test_cost_units_do_not_change_selection_probabilities():
    allocations = [OperatorAllocation(("a", "b"), reference_cost_s=3 * scale, batch_size=1)
                   for scale in (1, 1000)]
    for scale, allocation in zip((1, 1000), allocations):
        for name, utility, cost in (("a", 2, 4), ("b", 0, 7), ("a", 1, 3)):
            allocation.probabilities("terminal")
            allocation.record("terminal", name, utility=utility, complete_cost_s=cost * scale)
    assert allocations[0].probabilities("terminal") == pytest.approx(allocations[1].probabilities("terminal"))


@pytest.mark.parametrize("utility,cost", [(float("nan"), 1), (-1, 1), (3, 1), (1, 0), (1, float("inf"))])
def test_invalid_feedback_is_rejected(utility, cost):
    allocation = OperatorAllocation(("a",), reference_cost_s=2)
    allocation.probabilities("terminal")
    with pytest.raises(ValueError):
        allocation.record("terminal", "a", utility=utility, complete_cost_s=cost)


def test_window_forgets_old_credit():
    allocation = OperatorAllocation(("a", "b"), reference_cost_s=2, window=2, batch_size=1)
    for credit in (2, 0, 0):
        allocation.probabilities("terminal")
        allocation.record("terminal", "a", utility=credit, complete_cost_s=2)
    q = allocation.probabilities("terminal")
    assert q["a"] < q["b"]
    assert len(allocation.history["terminal"]["a"]) == 2


@pytest.mark.parametrize("fault", ["counter", "probability", "history"])
def test_invalid_saved_state_is_rejected(fault):
    allocation = OperatorAllocation(("a", "b"), reference_cost_s=2)
    allocation.probabilities("terminal")
    state = allocation.state()
    if fault == "counter":
        state["frozen_batch"] = 20
    elif fault == "probability":
        state["frozen_probabilities"]["terminal"]["joint"] = 0.3
    else:
        state["history"]["terminal"]["a"] = [(1, -2)]
    with pytest.raises(ValueError):
        OperatorAllocation.from_state(state)


class SelectedKernel:
    def __init__(self, selected):
        self.selected = selected
        self.generator = np.random.default_rng(123)

    def random(self):
        index = CHOICES.index(self.selected)
        return 0.1 if index == 0 else 0.2 + (index - 0.5) * 0.1

    def integers(self, *args):
        return self.generator.integers(*args)


@pytest.mark.parametrize("operator", CHOICES)
def test_every_original_kernel_retains_full_support_and_replays(operator):
    parent = WorldExogenousState.sample(1, seed=19, response_steps=3)
    q = {"joint": 0.2, **{name: 0.1 for name in WORLD_RANDOM_BLOCKS}}
    child, record = propose_allocated(parent, q, beta=0.2, rng=SelectedKernel(operator))
    child.validate()
    assert record["allocation_operator"] == operator
    assert record["selected_probability"] == q[operator]
    blocks = WORLD_RANDOM_BLOCKS if operator == "joint" else (operator,)
    assert set(record["selected_coordinates"]) == set(blocks)
    replay = parent
    for name in blocks:
        assert record["selected_coordinates"][name] == list(range(getattr(parent, name).size))
        replay = replay.mutate(
            "scenario" if name == "scenario_uniform" else name,
            beta=0.2, seed=record["mutation_seeds"][name],
        )
    for name in WORLD_RANDOM_BLOCKS:
        assert np.array_equal(getattr(child, name), getattr(replay, name))
        if name not in blocks:
            assert np.array_equal(getattr(child, name), getattr(parent, name))


def test_selection_uniform_encodes_the_frozen_nonuniform_table():
    parent = WorldExogenousState.sample(1, seed=19, response_steps=3)
    q = {"joint": 0.2, **{name: 0.05 for name in WORLD_RANDOM_BLOCKS}}
    q["c0_base_latent"] += 0.4
    _, record = propose_allocated(parent, q, beta=0.2, rng=np.random.default_rng(90))
    cumulative = np.cumsum([q[name] for name in CHOICES])
    index = np.searchsorted(cumulative, record["selection_uniform"], side="right")
    assert record["allocation_operator"] == CHOICES[index]
    assert record["probabilities"] == q


def test_missing_or_zero_probability_kernel_is_rejected():
    parent = WorldExogenousState.sample(1, seed=19, response_steps=3)
    q = {"joint": 0.2, **{name: 0.1 for name in WORLD_RANDOM_BLOCKS}}
    for broken in ({k: v for k, v in q.items() if k != "driver_latent"}, {**q, "driver_latent": 0}):
        with pytest.raises(ValueError):
            propose_allocated(parent, broken, beta=0.2, rng=np.random.default_rng(90))
