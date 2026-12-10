"""Measure the conditions and motion of qualified generated traffic."""

import hashlib

import numpy as np

from ads.common.instances import GeneratedInstance
from diffusion.highD.data import (
    ANCHOR_INDEX,
    extract_trajectory_constraint,
    trajectory_reference_positions,
    trajectory_residual_target,
)
from hierarchical_world_model.src.tracking import tracking_reference
from normalizing_flow.highD.constraints import KNOT_FEATURE_NAMES, KNOT_INDICES
from normalizing_flow.highD.evaluation import _marginals
from normalizing_flow.highD.features import SLOT_NAMES, initial_states_from_c0
from normalizing_flow.highD.scenario import ScenarioBatch


def dense_motion_features(origin, positions, active, *, window):
    """Measure speed, acceleration, yaw and lateral displacement per actor."""
    reference = tracking_reference(origin, positions, dt=0.04, window=window)
    values = np.stack(
        (
            reference[..., 2].mean(axis=1),
            reference[..., 2].std(axis=1),
            np.sqrt(np.square(reference[..., 4]).mean(axis=1)),
            np.quantile(np.abs(reference[..., 5]), 0.95, axis=1),
            np.ptp(reference[..., 1], axis=1),
            reference[:, -1, :, 1] - reference[:, 0, :, 1],
        ),
        axis=-1,
    )
    return np.where(np.asarray(active)[..., None], values, 0)


def source_motion(bundle, rows, *, window):
    inverse = np.empty(len(bundle.flow_row_for_sequence), dtype=int)
    inverse[bundle.flow_row_for_sequence] = np.arange(len(inverse))
    sequence_rows = inverse[rows]
    filtered, raw, masks = [], [], []
    digest = hashlib.sha256()
    for start in range(0, len(rows), 256):
        selected = sequence_rows[start : start + 256]
        states = np.asarray(bundle.arrays["agent_states"][selected, ANCHOR_INDEX:, 1:])
        valid = np.asarray(bundle.arrays["agent_valid"][selected, ANCHOR_INDEX:, 1:])
        active = valid[:, 0]
        if not np.array_equal(
            valid, np.broadcast_to(active[:, None], valid.shape)
        ) or not np.array_equal(
            active, bundle.flow_arrays["slot_mask"][rows[start : start + 256]]
        ):
            raise ValueError("Source motion has inconsistent fixed background slots")
        digest.update(
            np.ascontiguousarray(bundle.arrays["sequence_id"][selected]).tobytes()
        )
        digest.update(np.ascontiguousarray(states).tobytes())
        digest.update(np.ascontiguousarray(valid).tobytes())
        initial, positions = states[:, 0], states[:, 1:, :, :2]
        base = trajectory_reference_positions(
            initial, extract_trajectory_constraint(states)
        )
        target = base + trajectory_residual_target(positions, base)
        raw.append(
            dense_motion_features(initial[..., :2], positions, active, window=window)
        )
        filtered.append(
            dense_motion_features(initial[..., :2], target, active, window=window)
        )
        masks.append(active)
    return (
        np.concatenate(filtered),
        np.concatenate(raw),
        np.concatenate(masks),
        digest.hexdigest(),
    )


def accepted_knot_metrics(arrays, rows, sample):
    """Keep all accepted draws when the source population has a different size."""
    return _marginals(
        arrays["trajectory_constraint"][rows].reshape(-1, 36),
        sample.trajectory_constraint.reshape(-1, 36),
        arrays["trajectory_constraint_valid"][rows].reshape(-1, 36),
        sample.trajectory_constraint_valid.reshape(-1, 36),
        [f"{slot}_{feature}" for slot in SLOT_NAMES for feature in KNOT_FEATURE_NAMES],
    )


def accepted_conditions(paths, expected_assets, *, window=21):
    initial, masks, knots, dimensions, projection, clearance, separation, envelopes = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    roundtrip_error = 0.0
    identities = []
    motion = []
    for path in paths:
        instance = GeneratedInstance.load(path)
        qualification = instance.source_metadata["qualification"]
        envelope = qualification["nominal_tracking_min_collision_envelope_separation_m"]
        if (
            instance.assets != expected_assets
            or instance.purpose != "development"
            or not qualification["qualified"]
            or (envelope is not None and envelope <= 0)
        ):
            raise ValueError("Distribution audit requires frozen qualified IID cohorts")
        event = instance.event
        slots = event.valid[1:]
        c0 = np.concatenate(
            (
                event.initial_states[0, 2:4],
                np.column_stack(
                    (
                        event.initial_states[1:, :2] - event.initial_states[0, :2],
                        event.initial_states[1:, 2:4] - event.initial_states[0, 2:4],
                    )
                ).reshape(-1),
            )
        )
        c0[2:] = (c0[2:].reshape(6, 4) * slots[:, None]).reshape(-1)
        restored = initial_states_from_c0(c0[None], slots[None])[0]
        roundtrip_error = max(
            roundtrip_error,
            float(
                np.abs(
                    restored[event.valid, :4] - event.initial_states[event.valid, :4]
                ).max()
            ),
        )
        if np.abs(event.initial_states[0, :2]).max() != 0:
            raise ValueError("Generated C0 must use the canonical ego origin")
        positions = event.soft_reference[np.asarray(KNOT_INDICES) - 1]
        k = (
            (positions - event.initial_states[None, 1:, :2])
            .transpose(1, 0, 2)
            .reshape(6, 6)
        )
        k[~slots] = 0
        initial.append(c0)
        masks.append(slots)
        knots.append(k)
        dimensions.append(event.vehicle_dimensions)
        delta = np.asarray(instance.source_metadata["road_projection_delta"])[
            2:
        ].reshape(6, 4)
        projection.append(np.abs(delta[slots, :2]).max(initial=0))
        if qualification["nominal_tracking_min_clearance_m"] is not None:
            clearance.append(qualification["nominal_tracking_min_clearance_m"])
        if qualification["nominal_tracking_min_pair_separation_m"] is not None:
            separation.append(qualification["nominal_tracking_min_pair_separation_m"])
        if envelope is not None:
            envelopes.append(envelope)
        identities.append(instance.instance_hash)
        motion.append(
            dense_motion_features(
                event.initial_states[None, 1:, :2],
                event.soft_reference[None],
                slots[None],
                window=window,
            )[0]
        )
    if len(set(identities)) != len(paths):
        raise ValueError("IID distribution cohort contains duplicate concrete inputs")
    mask, k = np.asarray(masks), np.asarray(knots)
    sample = ScenarioBatch(
        c0=np.asarray(initial),
        slot_mask=mask,
        trajectory_constraint=k,
        trajectory_constraint_valid=np.broadcast_to(mask[..., None], k.shape).copy(),
        vehicle_dimensions=np.asarray(dimensions),
    )
    admission = {
        "instances": len(paths),
        "c0_roundtrip_max_absolute_error": roundtrip_error,
        "road_projection_fraction_over_1mm": float(
            (np.asarray(projection) > 0.001).mean()
        ),
        "road_projection_max_position_change_m": float(np.max(projection)),
        "nominal_tracking_clearance_quantiles_m": (
            dict(
                zip(
                    ("minimum", "p01", "median", "p99"),
                    np.quantile(clearance, [0, 0.01, 0.5, 0.99]).tolist(),
                )
            )
            if clearance
            else None
        ),
        "nominal_background_pair_separation_quantiles_m": (
            dict(
                zip(
                    ("minimum", "p01", "median", "p99"),
                    np.quantile(separation, [0, 0.01, 0.5, 0.99]).tolist(),
                )
            )
            if separation
            else None
        ),
        "nominal_collision_envelope_separation_quantiles_m": (
            dict(
                zip(
                    ("minimum", "p01", "median", "p99"),
                    np.quantile(envelopes, [0, 0.01, 0.5, 0.99]).tolist(),
                )
            )
            if envelopes
            else None
        ),
    }
    return sample, admission, np.asarray(motion)
