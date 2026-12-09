"""Equal material means equal distinct demonstrations and actual tensor anchors."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from ads.common.witness import execute_tracking, execute_witness
from ads.common.nuplan.teacher import demonstration
from ads.search.paired_materials import (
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
from ads.search.paired_runtime import save_trace
from ads.search.paired_supervision import SupervisionRules, save_tensors, summarize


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
