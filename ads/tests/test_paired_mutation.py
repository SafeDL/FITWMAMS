"""Sparse response mutation and fallback use full instance address identities."""

import numpy as np
import pytest

from ads.search.paired_mutation import dependency_maps, propose, propose_standard
from hierarchical_world_model.src.randomness import WorldExogenousState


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
