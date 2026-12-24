"""Geometric diversity of saved, pre-contact closed-loop failure trajectories.

This reads the original common-cost output lists, never reruns a policy, and
does not alter historical identities, classification rules or acceptance gates.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

RADII_M = (0.25, 0.5, 1.0, 2.0, 4.0)
CONTRACT = {
    "schema": "precontact_assignment_rms_v1",
    "dt_s": 0.04,
    "phase_samples": 31,
    "coordinates": "road axes, initial ego origin; NPC positions relative to ego",
    "participant_matching": "minimum total squared trajectory RMS, no actor IDs",
    "different_actor_counts": "separate strata, infinite cross-stratum distance",
    "horizon": "strictly before first ego contact, including initial state",
    "different_lengths": "linear interpolation on normalized observed phase [0,1]",
    "duration_scale_m_per_s": 2.0,
    "distance_m": "max(ego displacement RMS, assigned NPC relative-position RMS, 2*abs(duration difference))",
    "radii_m": list(RADII_M),
    "cover": "deterministic farthest-first maximal radius-separated representatives; approximate cover, not exact clustering",
    "interpretation": "geometric pre-contact shape and duration; context classes and root counts reported separately",
}


def representation(states, valid, *, dt_s=0.04, samples=31):
    states = np.asarray(states, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if not len(states) or not np.isfinite(states).all() or not valid[0]:
        raise ValueError("finite observed prefix with a valid ego is required")
    phase = np.linspace(0, 1, len(states))
    query = np.linspace(0, 1, samples)
    ego = states[:, 0, :2] - states[0, 0, :2]
    npc = states[:, np.flatnonzero(valid[1:]) + 1, :2] - states[:, :1, :2]

    def resample(values):
        flat = values.reshape(len(states), -1)
        result = np.stack([np.interp(query, phase, col) for col in flat.T], -1)
        return result.reshape((samples, *values.shape[1:]))

    return {
        "ego": resample(ego),
        "npc": resample(npc) if npc.shape[1] else np.empty((samples, 0, 2)),
        "duration_s": (len(states) - 1) * dt_s,
    }


def distance(a, b):
    if a["npc"].shape[1] != b["npc"].shape[1]:
        return float("inf")
    ego = np.sqrt(np.mean(np.sum((a["ego"] - b["ego"]) ** 2, -1)))
    n = a["npc"].shape[1]
    npc = 0.0
    if n:
        squared = np.mean(
            np.sum((a["npc"][:, :, None] - b["npc"][:, None, :]) ** 2, -1),
            axis=0,
        )
        left, right = linear_sum_assignment(squared)
        npc = np.sqrt(squared[left, right].mean())
    return float(max(ego, npc, 2 * abs(a["duration_s"] - b["duration_s"])))


def cover_order(distances, keys):
    """One nested, outcome-independent farthest-first order for all radii."""
    if not len(keys):
        return [], []
    selected, radii = [], []
    nearest = np.full(len(keys), np.inf)
    pending = set(range(len(keys)))
    while pending:
        index = min(pending, key=lambda i: (-nearest[i], keys[i]))
        selected.append(index)
        radii.append(float(nearest[index]))
        nearest = np.minimum(nearest, distances[index])
        pending.remove(index)
    return selected, radii


def precontact_states(result):
    """Collision labels select the truncation boundary, never the event class."""
    for tick, row in enumerate(result.diagnostics):
        pairs = np.asarray(row.get("collision_pairs", np.zeros((7, 7), bool)))
        crashed = np.asarray(row.get("crashed", np.zeros(7, bool)))
        if pairs[0].any() or crashed[0]:
            return result.states[: tick + 1]
    return (
        result.states[:-1] if result.record.get("collision", False) else result.states
    )


def coverage(events, shapes):
    indices = events.attempt.to_list()
    dist = np.zeros((len(indices), len(indices)))
    for i, key in enumerate(indices):
        for j in range(i):
            dist[i, j] = dist[j, i] = distance(shapes[key], shapes[indices[j]])
    order, radii = cover_order(dist, events.instance_id.to_list())
    assert len(order) == len(indices)
    return pd.Series(
        dict(zip([indices[i] for i in order], radii, strict=True)), dtype=float
    )


def counts(data, signature, shapes, steps):
    failures = data[data.F & data.f_at.le(steps)]
    cases = data[data.Q & data.q_at.le(steps)]
    assert set(cases.attempt) <= set(failures.attempt)
    result = {"budget": steps}
    for name, events in (("failure", failures), ("witnessed", cases)):
        distinct = events.drop_duplicates(signature)
        per_root = distinct.root_id.value_counts()
        result.update(
            {
                name + "_raw": len(events),
                name + "_roots": events.root_id.nunique(),
                name + "_distinct": len(distinct),
                name + "_collision": int(distinct.collision.sum()),
                name + "_offroad": int(distinct.offroad.sum()),
                name + "_max_share": per_root.max() / len(distinct)
                if len(distinct)
                else np.nan,
            }
        )
        radii = coverage(distinct, shapes)
        for radius in RADII_M:
            result[f"{name}_cover_{radius:g}m"] = int((radii > radius).sum())
    return result


