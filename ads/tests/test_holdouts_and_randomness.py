import csv
from dataclasses import replace

import numpy as np
import pytest
import torch

from ads.common.instances import GeneratedInstance, UsageLedger, array_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.nuplan.features import sample_history


def test_real_history_survives_hash_and_serialization(instance, tmp_path):
    history = np.tile(instance.event.initial_states, (25, 1, 1))
    history[:, :, :2] -= (
        np.arange(24, -1, -1)[:, None, None] * 0.04 * history[:, :, 2:4]
    )
    valid = np.tile(instance.event.valid, (25, 1))
    event = replace(
        instance.event,
        initial_history=history,
        initial_history_valid=valid,
        source_event_id="natural_source",
    )
    empirical = replace(
        instance,
        event=event,
        source_kind="empirical_natural",
        source_metadata={"recording_id": 1},
    )
    empirical = replace(
        empirical, event=replace(event, event_id=empirical.instance_hash)
    )
    path = tmp_path / "empirical.npz"
    empirical.save(path)
    restored = GeneratedInstance.load(path)
    np.testing.assert_array_equal(restored.event.initial_history, history)
    np.testing.assert_array_equal(restored.event.initial_history_valid, valid)
    past, mask = sample_history(
        history[-1:], 0, initial_history=history, initial_history_valid=valid
    )
    assert mask[:, 0].sum() == 10  # .96 seconds actual past, never fabricated 2 s.
    np.testing.assert_allclose(past[-1], history[-1])
    restored.event.initial_history_valid[0, 0] = False
    with pytest.raises(ValueError, match="hash mismatch"):
        restored.validate()


def test_policy_streams_do_not_depend_on_scenario_during_search():
    one = PolicyRandomContext("diffusion_planner", instance_hash="a")
    two = PolicyRandomContext("diffusion_planner", instance_hash="b")
    assert one.identity == two.identity
    with one.step(7, use="flow_noise"):
        expected = (torch.randn(4), np.random.randn(4))
    with two.step(7, use="flow_noise"):
        actual = (torch.randn(4), np.random.randn(4))
    torch.testing.assert_close(expected[0], actual[0], rtol=0, atol=0)
    np.testing.assert_array_equal(expected[1], actual[1])
    assert one.seed_for(7, "flow_noise") != one.seed_for(7, "other_use")
    assert one.seed_for(7) != one.seed_for(8)
    final = PolicyRandomContext(
        "diffusion_planner", mode="final_test", instance_hash="a"
    )
    other = replace(final, instance_hash="b")
    train = replace(one, mode="training")
    assert len({one.identity, final.identity, other.identity, train.identity}) == 4


def test_final_lineage_is_rejected_even_if_child_changes_its_purpose(
    instance, tmp_path
):
    ledger = UsageLedger(tmp_path / "usage.sqlite")
    final = replace(instance, purpose="final_test")
    ledger.register(final, "final_test")
    child = replace(instance, purpose="repair", parent_id=instance.instance_hash)
    with pytest.raises(ValueError, match="leakage"):
        ledger.register(child, "repair")


def test_natural_flow_statistics_exclude_test_without_fitting():
    import json
    from pathlib import Path

    from normalizing_flow.src.train import _mask_log_prob, natural_fit_population

    # Small synthetic copies of the existing schema, with extreme held-out values.
    schema = json.loads(
        Path(
            "natural_dataset/highD/prepared/scenario_conditions/dataset_schema.json"
        ).read_text()
    )
    with np.load(
        "natural_dataset/highD/prepared/scenario_conditions/dataset.npz"
    ) as source:
        arrays = {
            key: source[key][:6].copy()
            for key in (
                "features",
                "feature_valid",
                "trajectory_constraint",
                "trajectory_constraint_valid",
                "mask_pattern",
                "vehicle_dimensions",
                "slot_mask",
            )
        }
    arrays.update(
        split_index=np.array([0, 0, 1, 1, 2, 2]),
        segment_id=np.array([f"synthetic_{i}" for i in range(6)]),
    )
    original_schema = __import__("copy").deepcopy(schema)
    _, first, rows = natural_fit_population(arrays, schema)
    changed = {key: value.copy() for key, value in arrays.items()}
    changed["features"][4:] = 100000
    changed["trajectory_constraint"][4:] = 100000
    changed["mask_pattern"][4:] = 63
    changed["vehicle_dimensions"][4:] = 99
    _, second, _ = natural_fit_population(changed, schema)
    assert first["normalization"] == second["normalization"]
    assert (
        first["long_horizon_constraint"]["normalization"]
        == second["long_horizon_constraint"]["normalization"]
    )
    torch.testing.assert_close(
        _mask_log_prob(arrays, rows), _mask_log_prob(changed, rows), rtol=0, atol=0
    )
    assert schema == original_schema
    assert first["fit_event_ids"] == [
        "synthetic_0",
        "synthetic_1",
        "synthetic_2",
        "synthetic_3",
    ]


def test_modified_descendant_root_does_not_bypass_final_parent(instance, tmp_path):
    ledger = UsageLedger(tmp_path / "usage.sqlite")
    ledger.register(replace(instance, purpose="final_test"), "final_test")
    # A new content identity and root still point at a known final-test parent.
    event = replace(instance.event, initial_states=instance.event.initial_states + 0.01)
    child = replace(
        instance,
        event=event,
        root_sample_id="changed_root",
        parent_id=instance.instance_hash,
    )
    child = replace(child, event=replace(event, event_id=child.instance_hash))
    with pytest.raises(ValueError, match="leakage"):
        ledger.register(child, "repair")


def test_generated_pools_exclude_previously_evaluated_draws(tmp_path, monkeypatch, source):
    from ads.diffusion_planner import capability_materials

    monkeypatch.setattr(capability_materials, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(capability_materials, "load_world",
                        lambda *args, **kwargs: (source.sampler, None, None, source.assets))
    register = tmp_path / "results/ads/highD/training_inputs/used_holdouts.csv"
    register.parent.mkdir(parents=True)
    fields = ("instance_id", "root", "exogenous_sha256")
    register.write_text(",".join(fields) + "\n")
    settings = {"master_seed": 42, "run_kind": "test", "runtime": {"generation_batch_size": 1}}

    def generate(directory):
        return capability_materials.generate_pool(settings, directory, name="tail", kind="tail_generated",
                                                  purpose="final_test", count=1)

    paths, _ = generate(tmp_path / "existing")
    case = GeneratedInstance.load(paths[0])
    with register.open("a", newline="") as stream:
        csv.writer(stream).writerow(("different_instance", "different_root",
                                     array_hash(case.event.exogenous_state.as_dict(), {})))
    for directory in ("new", "existing"):
        with pytest.raises(ValueError, match="Previously evaluated holdout"):
            generate(tmp_path / directory)
    assert not list((tmp_path / "new").rglob("*.npz"))
