"""Offline nominal intervention qualification using real, complete road context.

Future logs are used only for qualification, never as autonomous-policy inputs.
The prescribed ego is integrated with the actual unicycle implementation.
"""

import numpy as np
import torch

from ..data import ego_controls
from ..highway import UnicycleDynamicsVehicleMixin, _highway_classes
from ..scene_geometry import paired_rectangle_separation

DT = 0.04
ONSET = 25
PROTOCOL = {
    "version": "nominal_response_opportunity_v1",
    "dt_s": DT,
    "onset_frame": ONSET,
    "acceleration_addition_mps2": 4.0,
    "stimulus_duration_frames": 50,
    "lateral_duration_s": 2.0,
    "headway_range_s": [0.5, 1.2],
    "speed_difference_max_mps": 2.0,
    "source_lateral_range_max_m": 0.5,
    "body_clearance_margin_m": 0.2,
    "camera_body_margin_m": 20.0,
    "minimum_post_opportunity_s": 1.0,
    "acceleration_gap_growth_m": 2.0,
    "remaining_front_headway_min_s": 1.5,
    "remaining_front_gap_min_m": 20.0,
    "sight_requirement_when_no_leader_m": 120.0,
    "critical_relation_range_m": 120.0,
    "critical_relations": "Physical leaders plus nearest front/rear in current and both adjacent lanes of ego and target over the source window; nearby prescribed-path bodies. All must be represented and continuously observed.",
    "post_release_front_space": "At least 1 s of nominal remaining front gap >= max(20m,1.5*speed), or no leader with sufficient sight.",
    "geometry": "Full source-road actors, rotated SAT bodies, endpoint/midpoint swept bounds; all policy outcomes excluded from qualification.",
    "selection": "All qualified source scene/follower pairs; when two release lanes qualify, lowest canonical adjacent center. All candidate reasons retained.",
}


def scripted_controls(logged_ego, kind, *, target_y=None, source_y=None):
    states = np.asarray(logged_ego, np.float32).copy()
    controls = ego_controls(states[:-1], states[1:], DT)
    if kind == "acceleration":
        controls[ONSET : ONSET + 50, 0] += 4.0
    elif kind == "corridor_release":
        phase = np.clip((np.arange(len(states)) * DT - ONSET * DT) / 2.0, 0, 1)
        derivative = (30 * phase**2 - 60 * phase**3 + 30 * phase**4) / 2.0
        states[:, 3] += (float(target_y) - float(source_y)) * derivative
        controls = ego_controls(states[:-1], states[1:], DT)
    elif kind != "null":
        raise ValueError(kind)
    controls[:, 0] = np.clip(controls[:, 0], -8, 4)
    controls[:, 1] = np.clip(controls[:, 1], -0.6, 0.6)
    return controls


def integrate_prescribed_ego(initial, controls, dimensions):
    """Same mixin as Road.step, without collisions or other actors changing ego."""
    *_, Vehicle = _highway_classes()
    cls = type("NominalPrescribedEgo", (UnicycleDynamicsVehicleMixin, Vehicle), {})
    state = np.asarray(initial, np.float64)
    vehicle = cls(
        None,
        state[:2].copy(),
        heading=float(np.arctan2(state[3], state[2])),
        speed=float(np.linalg.norm(state[2:4])),
    )
    vehicle.LENGTH, vehicle.WIDTH = map(float, dimensions)
    vehicle.MAX_SPEED = 100.0
    result = [state.astype(np.float32)]
    for acceleration, yaw in controls:
        vehicle._external_control = np.array([acceleration, yaw], np.float32)
        vehicle.step(DT)
        a, w = vehicle._external_control
        h, v = vehicle.heading, vehicle.speed
        result.append(
            np.array(
                [
                    *vehicle.position,
                    v * np.cos(h),
                    v * np.sin(h),
                    a * np.cos(h) - v * w * np.sin(h),
                    a * np.sin(h) + v * w * np.cos(h),
                ],
                np.float32,
            )
        )
    return np.stack(result)


def first_sustained(mask, count=3, start=ONSET):
    mask = np.asarray(mask, bool)
    if len(mask) - start < count:
        return None
    hits = np.flatnonzero(
        np.lib.stride_tricks.sliding_window_view(mask[start:], count).all(-1)
    )
    return int(hits[0] + start) if len(hits) else None


def critical_lane_neighbors(states, valid, ids, centers, observers, range_m=120.0):
    """Nearest current/adjacent-lane actors in the supplied physical geometry."""
    states, valid = np.asarray(states), np.asarray(valid, bool)
    ids, centers = np.asarray(ids), np.asarray(centers)
    lane = abs(states[..., 1, None] - centers).argmin(-1)
    critical = set()
    for actor in observers:
        dx = states[..., 0] - states[:, actor : actor + 1, 0]
        for offset in (-1, 0, 1):
            eligible = valid & (lane == lane[:, actor : actor + 1] + offset)
            eligible[:, actor] = False
            for sign in (-1, 1):
                distance = np.where(eligible & (dx * sign > 0), dx * sign, np.inf)
                nearest = distance.argmin(-1)
                exists = distance.min(-1) <= range_m
                critical.update(map(int, ids[nearest[exists]]))
    return critical


def corridor_clearance(observer, other, observer_dimensions, other_dimensions):
    h = np.arctan2(observer[..., 3], observer[..., 2])
    j = np.arctan2(other[..., 3], other[..., 2])
    d = other[..., :2] - observer[..., :2]
    along = d[..., 0] * np.cos(h) + d[..., 1] * np.sin(h)
    lateral = -d[..., 0] * np.sin(h) + d[..., 1] * np.cos(h)
    relative = j - h
    li, wi = np.asarray(observer_dimensions) * 0.5
    lj, wj = np.asarray(other_dimensions) * 0.5
    clearance = (
        abs(lateral) - wi - lj * abs(np.sin(relative)) - wj * abs(np.cos(relative))
    )
    gap = along - li - lj * abs(np.cos(relative)) - wj * abs(np.sin(relative))
    return clearance, gap


def swept_body_clearance(ego, others, other_valid, ego_dimensions, dimensions):
    """Conservative full-step gap, not an endpoint-only intersection check.

    Positions/headings interpolate between actual integration snapshots. The
    maximum relative translation plus corner rotation between a grid point and
    its nearest endpoint/midpoint bounds unobserved motion (one quarter step).
    """
    ego, others = np.asarray(ego, float), np.asarray(others, float)
    he = np.unwrap(np.arctan2(ego[:, 3], ego[:, 2]))
    ho = np.unwrap(np.arctan2(others[..., 3], others[..., 2]), axis=0)
    delta = others[..., :2] - ego[:, None, :2]
    radius_e = np.linalg.norm(ego_dimensions) * 0.5
    radius_o = np.linalg.norm(dimensions, axis=-1) * 0.5
    bound = 0.25 * (
        np.linalg.norm(np.diff(delta, axis=0), axis=-1)
        + radius_e * abs(np.diff(he))[:, None]
        + radius_o[None] * abs(np.diff(ho, axis=0))
    )
    bound = np.where(other_valid[:-1] & other_valid[1:], bound, 0.0)
    shape = (2 * len(ego) - 1, others.shape[1])
    pe = np.empty((shape[0], 2))
    po = np.empty((*shape, 2))
    ae = np.empty(shape[0])
    ao = np.empty(shape)
    pe[::2], po[::2], ae[::2], ao[::2] = ego[:, :2], others[..., :2], he, ho
    pe[1::2], po[1::2] = (ego[:-1, :2] + ego[1:, :2]) / 2, (
        others[:-1, ..., :2] + others[1:, ..., :2]
    ) / 2
    ae[1::2], ao[1::2] = (he[:-1] + he[1:]) / 2, (ho[:-1] + ho[1:]) / 2
    valid = np.zeros(shape, bool)
    valid[::2] = other_valid
    valid[1::2] = other_valid[:-1] & other_valid[1:]
    padding = np.zeros(shape)
    padding[1::2] = bound
    padding[:-1:2] = np.maximum(padding[:-1:2], bound)
    padding[2::2] = np.maximum(padding[2::2], bound)
    gap = paired_rectangle_separation(
        torch.from_numpy(pe[:, None]),
        torch.from_numpy(ae[:, None]),
        torch.as_tensor(ego_dimensions),
        torch.from_numpy(po),
        torch.from_numpy(ao),
        torch.as_tensor(dimensions),
    ).numpy()
    effective = gap - padding
    effective[~valid] = np.inf
    return float(effective.min()), effective
