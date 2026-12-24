"""Geometric diversity of saved, pre-contact closed-loop failure trajectories.

This reads the original common-cost output lists, never reruns a policy, and
does not alter historical identities, classification rules or acceptance gates.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from ads.common.instances import GeneratedInstance, file_hash
from ads.common.physical_identity import physical_hash
from ads.failure_search.paired_audit import checked_trace
from ads.failure_search.paired_behavior import precontact_states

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


def load_output(row):
    directory = Path(row.source_attempt)
    instance = GeneratedInstance.load(directory / "instance.npz")
    metadata, states, controls, diagnostics = checked_trace(directory, "original", instance)
    if physical_hash(instance, states, controls) != row.physical_hash:
        raise ValueError("common-cost output no longer matches its original trace")
    prefix = precontact_states(SimpleNamespace(
        states=states, diagnostics=diagnostics, record=metadata["record"]
    ))
    return representation(prefix, instance.event.valid), {
        "instance_sha256": file_hash(directory / "instance.npz"),
        "trace_sha256": metadata["sha256"],
        "observed_frames": len(prefix),
    }


def analyze(stage, table_path, methods, output):
    frame = pd.read_csv(table_path)
    frame = frame[frame.method.isin(methods)].copy()
    summaries, comparisons, provenance = [], [], []
    for repetition in range(3):
        group = frame[frame.repetition == repetition].reset_index(drop=True)
        if group.duplicated(["method", "physical_hash"]).any():
            raise ValueError("output table duplicates physical executions")
        values = []
        for row in group.itertuples():
            value, identity = load_output(row)
            values.append(value)
            provenance.append({"stage": stage, "repetition": repetition,
                               "method": row.method, "physical_hash": row.physical_hash,
                               "source_attempt": row.source_attempt, **identity})
        matrix = np.zeros((len(values), len(values)), dtype=np.float64)
        for i, a in enumerate(values):
            for j in range(i):
                matrix[i, j] = matrix[j, i] = distance(a, values[j])
        np.savez_compressed(output / f"{stage}_repeat_{repetition}_distances.npz",
                            distance_m=matrix, method=group.method.to_numpy(dtype=str),
                            physical_hash=group.physical_hash.to_numpy(dtype=str))
        indices = {}
        for method in methods:
            idx = np.flatnonzero(group.method.eq(method))
            indices[method] = idx
            within = matrix[np.ix_(idx, idx)].copy()
            np.fill_diagonal(within, np.inf)
            nearest = within.min(1) if len(idx) else np.empty(0)
            _, radii = cover_order(matrix[np.ix_(idx, idx)], group.iloc[idx].physical_hash.tolist())
            finite = nearest[np.isfinite(nearest)]
            for radius in RADII_M:
                summaries.append({
                    "stage": stage, "repetition": repetition, "method": method,
                    "radius_m": radius, "outputs": len(idx),
                    "cover_representatives": sum(r > radius for r in radii),
                    "has_neighbor_within_radius": int((nearest <= radius).sum()),
                    "near_fraction": float((nearest <= radius).mean()) if len(idx) else None,
                    "median_nearest_m": float(np.median(finite)) if len(finite) else None,
                    "no_same_actor_count_neighbor": int(np.isinf(nearest).sum()),
                    "roots": int(group.iloc[idx].root_id.nunique()),
                })
        candidate = methods[0]
        for baseline in methods[1:]:
            cross = matrix[np.ix_(indices[candidate], indices[baseline])]
            for radius in RADII_M:
                comparisons.append({
                    "stage": stage, "repetition": repetition, "baseline": baseline,
                    "candidate": candidate, "radius_m": radius,
                    "baseline_covered_by_candidate": int((cross.min(0, initial=np.inf) <= radius).sum()),
                    "baseline_outputs": cross.shape[1],
                    "candidate_covered_by_baseline": int((cross.min(1, initial=np.inf) <= radius).sum()),
                    "candidate_outputs": cross.shape[0],
                })
        print(f"{stage} repeat {repetition}: {len(values)} saved outputs analyzed", flush=True)
    return summaries, comparisons, provenance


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


