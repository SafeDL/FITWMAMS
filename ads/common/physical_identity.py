"""Physical trajectory identity independent of padding slots and actor names."""

import numpy as np

from ads.common.instances import array_hash

SCHEMA = "ego_first_npc_initial_state_order_v1"


def canonical_arrays(instance, states, controls):
    states, controls = np.asarray(states), np.asarray(controls)
    event = instance.event
    active = list(map(int, np.flatnonzero(event.valid[1:]) + 1))
    active.sort(
        key=lambda slot: (
            *states[0, slot].tolist(),
            *event.vehicle_dimensions[slot].tolist(),
            array_hash({"trajectory": states[:, slot]}, {}),
        )
    )
    order = [0, *active]
    arrays = {
        "states": states[:, order].copy(),
        "controls": controls.copy(),
        "dimensions": event.vehicle_dimensions[order].copy(),
    }
    for value in arrays.values():
        value[value == 0] = 0  # -0 and +0 have the same physical meaning.
    return arrays


def physical_hash(instance, states, controls):
    return array_hash(canonical_arrays(instance, states, controls), {"schema": SCHEMA})


def near_physical_hash(instance, states, controls, *, position_step_m=0.25):
    """Fixed-grid sensitivity key, translated to the initial ego position.

    It is a declared quantization equivalence, not a claim about all trajectories
    within a metric radius. Continuous-time warping is deliberately not applied.
    """
    if not np.isfinite(position_step_m) or position_step_m <= 0:
        raise ValueError("near-duplicate position step must be finite and positive")
    arrays = canonical_arrays(instance, states, controls)
    states = arrays["states"].astype(np.float64)
    states[..., :2] -= states[0, 0, :2].copy()
    arrays["states"] = np.rint(
        states / [position_step_m, position_step_m, 0.25, 0.25, 0.25, 0.25]
    ).astype(np.int64)
    arrays["controls"] = np.rint(arrays["controls"] / [0.1, 0.01]).astype(np.int64)
    arrays["dimensions"] = np.rint(arrays["dimensions"] / 0.01).astype(np.int64)
    return array_hash(arrays, {"schema": SCHEMA, "position_step_m": position_step_m})
