"""Complementary pCN proposals over explicit, replayable world random arrays."""

import numpy as np

from hierarchical_world_model.src.randomness import WORLD_RANDOM_BLOCKS

STATIC_BLOCKS = (
    "scenario_uniform",
    "c0_base_latent",
    "k_base_latent",
    "diffusion_noise",
)


def _coordinates(record, omega):
    values = omega.as_dict()
    result = {}
    for name, coordinates in record.get("input_dependencies", {}).items():
        if name not in values or name in STATIC_BLOCKS:
            raise ValueError(
                "dependency record contains an unknown/dynamic block mismatch"
            )
        indices = np.asarray(coordinates, dtype=np.int64)
        if indices.ndim != 1 or np.any((indices < 0) | (indices >= values[name].size)):
            raise ValueError("dependency address lies outside this complete instance")
        result[name] = set(map(int, indices))
    return result


def dependency_maps(omega, original, witness, tracking=None):
    """An incomplete path disables contrast, rather than inventing directions."""
    records = [r for r in (original, witness, tracking) if r is not None]
    available = len(records) >= 2 and all(
        r.get("dependency_scope") == "full"
        and "input_dependencies" in r
        and not r.get("maneuver_unobserved_frames")
        and not r.get("maneuver_unobserved_admissions")
        for r in records
    )
    f = _coordinates(original, omega)
    w = _coordinates(witness, omega) if witness is not None else {}
    l = _coordinates(tracking, omega) if tracking is not None else {}
    contrast, shared = {}, {}
    for name in WORLD_RANDOM_BLOCKS:
        if name in STATIC_BLOCKS:
            continue
        protected = w.get(name, set()) | l.get(name, set())
        contrast[name] = sorted(f.get(name, set()) - protected) if available else []
        shared[name] = sorted(f.get(name, set()) & protected)
    return {
        "contrast_available": available and any(contrast.values()),
        "records_observed": available,
        "contrast": contrast,
        "shared": shared,
        "single": {k: sorted(v) for k, v in f.items()},
        "is_complete_noninterference_certificate": False,
    }


def propose(omega, operator, maps, *, beta, rng, single_execution=False):
    if operator not in ("contrast", "general", "joint"):
        raise ValueError("unknown paired mutation operator")
    values = omega.as_dict()
    masks = {}
    if operator == "joint":
        masks = {name: np.ones_like(value, bool) for name, value in values.items()}
    elif operator == "general":
        masks = {name: np.ones_like(values[name], bool) for name in STATIC_BLOCKS}
        for name, indices in maps["single" if single_execution else "shared"].items():
            if indices:
                mask = np.zeros_like(values[name], bool)
                mask.reshape(-1)[indices] = True
                masks[name] = mask
    else:
        key = "single" if single_execution else "contrast"
        if not single_execution and not maps["contrast_available"]:
            raise ValueError("contrast branch is unavailable")
        for name, indices in maps[key].items():
            if indices:
                mask = np.zeros_like(values[name], bool)
                mask.reshape(-1)[indices] = True
                masks[name] = mask
        if not masks:
            raise ValueError("response branch has no observed coordinates")
    names = sorted(masks)
    if operator != "joint":
        names = [names[int(rng.integers(len(names)))]]
    proposal = omega
    selected = {}
    for name in names:
        seed = int(rng.integers(0, 2**63 - 1))
        if name == "scenario_uniform":
            proposal = proposal.mutate("scenario", beta=beta, seed=seed)
        else:
            proposal = proposal.mutate(
                name, beta=beta, seed=seed, coordinate_mask=masks[name]
            )
        selected[name] = np.flatnonzero(masks[name]).tolist()
    return proposal, {
        "operator": operator,
        "single_execution": single_execution,
        "beta": beta,
        "selected_coordinates": selected,
    }


def propose_standard(omega, *, beta, rng, joint_fraction=0.2):
    """State-independent prior-reversible block/joint mixture for baselines."""
    if not 0 <= joint_fraction <= 1:
        raise ValueError("invalid standard joint-kernel probability")
    joint = rng.random() < joint_fraction
    names = (
        list(WORLD_RANDOM_BLOCKS)
        if joint
        else [WORLD_RANDOM_BLOCKS[int(rng.integers(len(WORLD_RANDOM_BLOCKS)))]]
    )
    proposal, selected = omega, {}
    for name in names:
        seed = int(rng.integers(0, 2**63 - 1))
        proposal = proposal.mutate(
            "scenario" if name == "scenario_uniform" else name, beta=beta, seed=seed
        )
        selected[name] = np.arange(np.asarray(getattr(omega, name)).size).tolist()
    return proposal, {
        "operator": "standard",
        "kernel_kind": "joint" if joint else "block",
        "beta": beta,
        "joint_fraction": joint_fraction,
        "selected_coordinates": selected,
    }
