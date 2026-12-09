"""Deduplicate actual training tensors; record observable safe-action coverage."""

import hashlib
import json
import math
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from ads.common.instances import array_hash, file_hash, json_hash

TENSOR_SCHEMA = "native_collated_inputs_without_ego_past_v2"


def sequence_key(keys):
    return hashlib.sha256(
        json.dumps(list(keys), separators=(",", ":")).encode()
    ).hexdigest()


def training_features(features):
    # DiffusionPlannerPolicy.inputs explicitly removes this field. History
    # useful for diagnostics must not manufacture distinct training inputs.
    return {k: np.asarray(v) for k, v in features.items() if k != "ego_agent_past"}


@dataclass(frozen=True)
class SupervisionRules:
    """Development quantization; freeze the serialized rules before comparison."""

    feature_step: float = 0.05
    target_position_m: float = 0.1
    target_angle_rad: float = 0.02
    gap_edges_m: tuple = (0.0, 5.0, 15.0, 30.0, 60.0)
    closing_edges_mps: tuple = (-5.0, -1.0, 1.0, 5.0)
    acceleration_edges_mps2: tuple = (-3.0, -1.5, -0.2, 0.2, 1.5)
    lateral_displacement_m: float = 0.5
    feature_steps: dict = field(default_factory=dict)

    def __post_init__(self):
        steps = (
            self.feature_step,
            self.target_position_m,
            self.target_angle_rad,
            self.lateral_displacement_m,
            *self.feature_steps.values(),
        )
        if any(not math.isfinite(v) or v <= 0 for v in steps):
            raise ValueError("quantization steps must be finite and positive")
        for edges in (
            self.gap_edges_m,
            self.closing_edges_mps,
            self.acceleration_edges_mps2,
        ):
            if not np.isfinite(edges).all() or any(a >= b for a, b in pairwise(edges)):
                raise ValueError(
                    "coverage bin edges must be finite and strictly ordered"
                )


def _tensors(sample):
    arrays = {"X/" + k: v for k, v in training_features(sample["features"]).items()}
    arrays["Y"] = np.asarray(sample["target"])
    arrays["mask"] = np.asarray(sample["future_valid"], bool)
    if arrays["Y"].ndim != 3 or arrays["Y"].shape[-1] != 3:
        raise ValueError("expected native (agent,future,xy-heading) targets")
    if arrays["mask"].shape != arrays["Y"].shape[:-1] or not arrays["mask"][0].any():
        raise ValueError("supervision has no valid ego future")
    for name, value in arrays.items():
        if value.dtype.kind not in "bifu" or not np.isfinite(value).all():
            raise ValueError(f"invalid training tensor {name}")
    return arrays


def anchor_keys(sample, rules):
    arrays = _tensors(sample)
    exact = array_hash(arrays, {})
    quantized = {}
    for name, value in arrays.items():
        if value.dtype.kind in "biu":
            quantized[name] = value
            continue
        if name == "Y":
            step = np.array(
                (
                    rules.target_position_m,
                    rules.target_position_m,
                    rules.target_angle_rad,
                )
            )
        else:
            step = rules.feature_steps.get(name.removeprefix("X/"), rules.feature_step)
        scaled = np.rint(value.astype(np.float64) / step)
        if (np.abs(scaled) >= 2**63).any():
            raise ValueError("quantized tensor overflows int64")
        quantized[name] = scaled.astype(np.int64)
    return exact, array_hash(quantized, {})


def observed_conditions(sample, rules, *, context_complete=False):
    """Only current scene observations and already executed future labels.

    Missing neighbors never establish an empty corridor without an explicit
    completeness assertion from the scenario contract.
    """
    _tensors(sample)
    scene = sample["observation"]["scene"]
    state, valid = np.asarray(scene.states), np.asarray(scene.valid, bool)
    ego = state[0]
    lane = scene.geometry.nearest_lane(ego[:2])
    target, mask = (
        np.asarray(sample["target"])[0],
        np.asarray(sample["future_valid"])[0],
    )
    indices = np.flatnonzero(mask)
    last = int(indices[min(len(indices) - 1, 9)])  # at most 1 s of executed labels
    t0, t1 = (indices[0] + 1) * 0.1, (last + 1) * 0.1
    speed = float(np.linalg.norm(ego[2:4]))
    acceleration = 2 * (float(target[last, 0]) - speed * t1) / (t1 * t1)
    acceleration_bin = int(
        np.searchsorted(rules.acceleration_edges_mps2, acceleration, side="right")
    )
    lateral = (
        "left"
        if target[last, 1] > rules.lateral_displacement_m
        else "right"
        if target[last, 1] < -rules.lateral_displacement_m
        else "hold"
    )
    action = {
        "longitudinal": acceleration_bin,
        "lateral": lateral,
        "label_horizon_bin": "short" if t1 - t0 < 0.2 else "at_least_0.2s",
    }
    occupancy = []
    contacts = []
    for direction in (-1, 0, 1):
        other_lane = (
            lane if direction == 0 else scene.geometry.adjacent_lane(lane, direction)
        )
        roles = set()
        if other_lane is None:
            occupancy.append([direction, "road_boundary"])
            continue
        for slot in np.flatnonzero(valid[1:]) + 1:
            other = state[slot]
            if scene.geometry.nearest_lane(other[:2]) != other_lane:
                continue
            dx = float(other[0] - ego[0])
            length = float((scene.dimensions[0, 0] + scene.dimensions[slot, 0]) / 2)
            role = "front" if dx > length else "rear" if dx < -length else "alongside"
            roles.add(role)
            gap = abs(dx) - length
            closing = float(ego[2] - other[2]) * (1 if dx >= 0 else -1)
            contacts.append(
                {
                    "lane": direction,
                    "role": role,
                    "gap": int(np.searchsorted(rules.gap_edges_m, gap, side="right")),
                    "closing": int(
                        np.searchsorted(rules.closing_edges_mps, closing, side="right")
                    ),
                }
            )
        occupancy.append(
            [
                direction,
                sorted(roles)
                if roles
                else ("empty" if context_complete else "unknown_or_omitted"),
            ]
        )
    common = {"occupancy": occupancy, "safe_action": action}
    conditions = {json_hash({**common, "contact": contact}) for contact in contacts}
    if not conditions:
        conditions = {json_hash({**common, "contact": "none_observed"})}
    return frozenset(conditions)


def summarize(samples, rules=None, *, context_complete=False):
    rules = SupervisionRules() if rules is None else rules
    if not samples:
        raise ValueError("a qualified failure needs actual supervised anchors")
    exact, near, conditions = [], [], set()
    for sample in samples:
        e, n = anchor_keys(sample, rules)
        exact.append(e)
        near.append(n)
        conditions.update(
            observed_conditions(sample, rules, context_complete=context_complete)
        )

    return {
        "tensor_schema": TENSOR_SCHEMA,
        "sequence_exact": sequence_key(exact),
        "sequence_near": sequence_key(near),
        "anchor_exact": exact,
        "anchor_near": near,
        "unique_exact_anchors": len(set(exact)),
        "unique_near_anchors": len(set(near)),
        "conditions": sorted(conditions),
        "context_complete": context_complete,
    }


def save_tensors(path, samples):
    """Persist the actual training inputs, labels and masks without pickle."""
    arrays = {
        "X/" + key: np.stack([s["features"][key] for s in samples])
        for key in training_features(samples[0]["features"])
    }
    arrays.update(
        Y=np.stack([s["target"] for s in samples]),
        mask=np.stack([s["future_valid"] for s in samples]),
        frame_id=np.asarray([s["frame_id"] for s in samples], np.int64),
    )
    np.savez_compressed(path, **arrays)
    return {
        "path": str(path.resolve()),
        "sha256": file_hash(path),
        "anchors": len(samples),
    }
