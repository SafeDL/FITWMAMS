"""Different failure files do not multiply identical model supervision."""

import copy

import numpy as np
import pytest

from ads.common.nuplan.teacher import demonstration
from ads.search.paired_supervision import (
    SupervisionRules,
    anchor_keys,
    observed_conditions,
    summarize,
)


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
