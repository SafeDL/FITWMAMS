"""Dynamic safety-envelope intrusion in the ego heading frame.

Pairwise safety distances define a dynamic safety ellipse.  Positive ellipse
intrusion is kept as raw severity, and a trajectory score combines peak
severity with linear exposure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

SEI_COMPONENT_NAMES = (
    "sei_instant",
    "sei_ellipse_intrusion",
    "sei_longitudinal_deficit",
    "sei_lateral_deficit",
    "sei_bbox_overlap",
)


@dataclass(frozen=True)
class SafetyEnvelopeRiskOptions:
    prediction_horizon_seconds: float = 1.5
    prediction_dt_seconds: float = 0.2
    prediction_use_acceleration: bool = False
    acceleration_clip_mps2: float = 3.0
    longitudinal_mode: str = "calibrated_headway"
    longitudinal_time_gap_seconds: float = 0.7
    longitudinal_min_margin_m: float = 1.0
    longitudinal_brake_mps2: float = 4.0
    rss_response_time_seconds: float = 0.75
    rss_accel_max_mps2: float = 2.0
    rss_brake_min_mps2: float = 4.0
    rss_brake_max_mps2: float = 8.0
    lateral_min_margin_m: float = 0.20
    lateral_response_time_seconds: float = 1.0
    lateral_brake_mps2: float = 0.8
    pair_smooth_beta: float = 8.0
    horizon_smooth_beta: float = 8.0
    horizon_time_discount: float = 0.10
    exposure_weight: float = 0.15

    @classmethod
    def from_config(
        cls,
        risk_config: dict[str, Any],
    ) -> SafetyEnvelopeRiskOptions:
        cfg = risk_config["safety_envelope"]
        return cls(
            prediction_horizon_seconds=float(cfg["prediction_horizon_seconds"]),
            prediction_dt_seconds=float(cfg["prediction_dt_seconds"]),
            prediction_use_acceleration=bool(cfg["prediction_use_acceleration"]),
            acceleration_clip_mps2=float(cfg["acceleration_clip_mps2"]),
            longitudinal_mode=str(cfg["longitudinal_mode"]).strip().lower(),
            longitudinal_time_gap_seconds=float(cfg["longitudinal_time_gap_seconds"]),
            longitudinal_min_margin_m=float(cfg["longitudinal_min_margin_m"]),
            longitudinal_brake_mps2=float(cfg["longitudinal_brake_mps2"]),
            rss_response_time_seconds=float(cfg["rss_response_time_seconds"]),
            rss_accel_max_mps2=float(cfg["rss_accel_max_mps2"]),
            rss_brake_min_mps2=float(cfg["rss_brake_min_mps2"]),
            rss_brake_max_mps2=float(cfg["rss_brake_max_mps2"]),
            lateral_min_margin_m=float(cfg["lateral_min_margin_m"]),
            lateral_response_time_seconds=float(cfg["lateral_response_time_seconds"]),
            lateral_brake_mps2=float(cfg["lateral_brake_mps2"]),
            pair_smooth_beta=float(cfg["pair_smooth_beta"]),
            horizon_smooth_beta=float(cfg["horizon_smooth_beta"]),
            horizon_time_discount=float(cfg["horizon_time_discount"]),
            exposure_weight=float(cfg["exposure_weight"]),
        )


def _positive(value: float, floor: float = 1.0e-6) -> float:
    return max(float(value), float(floor))


def _prediction_offsets(options: SafetyEnvelopeRiskOptions) -> np.ndarray:
    horizon = max(float(options.prediction_horizon_seconds), 0.0)
    step = _positive(options.prediction_dt_seconds)
    count = max(1, int(np.floor(horizon / step)) + 1)
    offsets = np.arange(count, dtype=np.float32) * float(step)
    if offsets[-1] < horizon - 1.0e-6:
        offsets = np.append(offsets, np.float32(horizon))
    return offsets


def smoothmax_axis(
    values: np.ndarray,
    beta: float,
    *,
    axis: int,
    empty_value: float = 0.0,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    count = np.sum(finite, axis=axis)
    if arr.size == 0:
        shape = list(arr.shape)
        del shape[axis]
        return np.full(shape, float(empty_value), dtype=np.float32)
    beta_value = _positive(beta)
    scaled = np.where(finite, beta_value * arr, -np.inf)
    max_scaled = np.max(scaled, axis=axis, keepdims=True)
    safe_max_scaled = np.where(np.isfinite(max_scaled), max_scaled, 0.0)
    stable = np.where(finite, scaled - safe_max_scaled, -np.inf)
    total = np.sum(np.where(finite, np.exp(stable), 0.0), axis=axis)
    max_flat = np.squeeze(max_scaled, axis=axis)
    out = (
        max_flat + np.log(np.maximum(total, 1.0e-300)) - np.log(np.maximum(count, 1))
    ) / beta_value
    out = np.where(count > 0, out, float(empty_value))
    return out.astype(np.float32)


def _rss_braking_clearance(
    *,
    follower_speed: np.ndarray,
    leader_speed: np.ndarray,
    options: SafetyEnvelopeRiskOptions,
) -> np.ndarray:
    rho = max(float(options.rss_response_time_seconds), 0.0)
    accel = max(float(options.rss_accel_max_mps2), 0.0)
    brake_min = _positive(options.rss_brake_min_mps2)
    brake_max = _positive(options.rss_brake_max_mps2)
    follower = np.maximum(np.asarray(follower_speed, dtype=np.float64), 0.0)
    leader = np.maximum(np.asarray(leader_speed, dtype=np.float64), 0.0)
    follower_after_response = follower + accel * rho
    follower_distance = (
        follower * rho
        + 0.5 * accel * rho * rho
        + np.square(follower_after_response) / (2.0 * brake_min)
    )
    leader_brake_distance = np.square(leader) / (2.0 * brake_max)
    return np.maximum(follower_distance - leader_brake_distance, 0.0)


def _longitudinal_safe_clearance(
    *,
    dx_pred: np.ndarray,
    ego_vx_pred: np.ndarray,
    other_vx_pred: np.ndarray,
    rel_vx_pred: np.ndarray,
    options: SafetyEnvelopeRiskOptions,
) -> np.ndarray:
    other_in_front = dx_pred >= 0.0
    follower_speed = np.where(other_in_front, ego_vx_pred, other_vx_pred)
    leader_speed = np.where(other_in_front, other_vx_pred, ego_vx_pred)
    follower_speed = np.maximum(follower_speed, 0.0)
    leader_speed = np.maximum(leader_speed, 0.0)
    sign_dx = np.where(dx_pred >= 0.0, 1.0, -1.0)
    closing = np.maximum(-sign_dx * rel_vx_pred, 0.0)
    mode = str(options.longitudinal_mode).strip().lower()
    if mode in {"rss", "rss_braking", "braking"}:
        dynamic = _rss_braking_clearance(
            follower_speed=follower_speed,
            leader_speed=leader_speed,
            options=options,
        )
    elif mode in {"approach", "relative"}:
        brake = _positive(options.longitudinal_brake_mps2)
        dynamic = max(
            float(options.rss_response_time_seconds), 0.0
        ) * closing + np.square(closing) / (2.0 * brake)
    elif mode in {"calibrated_headway", "headway", "rss_headway"}:
        brake = _positive(options.longitudinal_brake_mps2)
        dynamic = max(
            float(options.longitudinal_time_gap_seconds), 0.0
        ) * follower_speed + np.square(closing) / (2.0 * brake)
    else:
        raise ValueError(f"unknown safety_envelope.longitudinal_mode: {mode!r}")
    return dynamic + max(float(options.longitudinal_min_margin_m), 0.0)


def _lateral_safe_clearance(
    *,
    dy_pred: np.ndarray,
    rel_vy_pred: np.ndarray,
    options: SafetyEnvelopeRiskOptions,
) -> np.ndarray:
    sign_dy = np.where(dy_pred >= 0.0, 1.0, -1.0)
    lateral_closing = np.maximum(-sign_dy * rel_vy_pred, 0.0)
    brake = _positive(options.lateral_brake_mps2)
    dynamic = max(
        float(options.lateral_response_time_seconds), 0.0
    ) * lateral_closing + np.square(lateral_closing) / (2.0 * brake)
    return dynamic + max(float(options.lateral_min_margin_m), 0.0)


def _to_heading_frame(x, y, cosine, sine):
    return cosine * x + sine * y, -sine * x + cosine * y


def oriented_box_gap(pose_a, size_a, pose_b, size_b, *, displacement=None):
    """Signed separation on the four rectangle axes, in metres.

    Poses end in (x, y, yaw in radians) and sizes in (length, width).
    A positive value means the footprints are disjoint. The optional
    displacement can include an extra forecast dimension.
    """
    pose_a, pose_b = np.asarray(pose_a), np.asarray(pose_b)
    size_a, size_b = np.asarray(size_a) * .5, np.asarray(size_b) * .5
    angle = pose_b[..., 2] - pose_a[..., 2]
    c, s = np.abs(np.cos(angle)), np.abs(np.sin(angle))
    a_long, a_lat = np.moveaxis(size_a, -1, 0)
    b_long, b_lat = np.moveaxis(size_b, -1, 0)
    if displacement is None:
        displacement = pose_b[..., :2] - pose_a[..., :2]
    x, y = np.moveaxis(displacement, -1, 0)
    ax, ay = _to_heading_frame(x, y, np.cos(pose_a[..., 2]), np.sin(pose_a[..., 2]))
    bx, by = _to_heading_frame(x, y, np.cos(pose_b[..., 2]), np.sin(pose_b[..., 2]))
    gap_a = np.maximum(np.abs(ax) - a_long - c * b_long - s * b_lat,
                       np.abs(ay) - a_lat - s * b_long - c * b_lat)
    gap_b = np.maximum(np.abs(bx) - b_long - c * a_long - s * a_lat,
                       np.abs(by) - b_lat - s * a_long - c * a_lat)
    return np.maximum(gap_a, gap_b)


def pairwise_safety_envelope_intrusion(
    *,
    ego_x: np.ndarray,
    ego_y: np.ndarray,
    ego_vx: np.ndarray,
    ego_vy: np.ndarray,
    ego_ax: np.ndarray,
    ego_ay: np.ndarray,
    other_x: np.ndarray,
    other_y: np.ndarray,
    other_vx: np.ndarray,
    other_vy: np.ndarray,
    other_ax: np.ndarray,
    other_ay: np.ndarray,
    ego_length: float | np.ndarray,
    ego_width: float | np.ndarray,
    other_length: float | np.ndarray,
    other_width: float | np.ndarray,
    valid: np.ndarray,
    options: SafetyEnvelopeRiskOptions,
    ego_yaw: np.ndarray | None = None,
    other_yaw: np.ndarray | None = None,
    diagnostics: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Score current observations over a fixed-velocity or acceleration forecast.

    Without supplied headings the coordinates are already in the parallel-road
    frame. The rotated case uses the same safety ellipse, with the neighbor's
    support radii projected onto the ego axes and contact checked by SAT.
    """
    n = int(np.asarray(valid).size)
    pair_score = np.zeros(n, dtype=np.float32)
    components = np.zeros((n, len(SEI_COMPONENT_NAMES) if diagnostics else 0), dtype=np.float32)
    valid_mask = np.asarray(valid, dtype=bool)
    if n == 0 or not np.any(valid_mask):
        return pair_score, components

    if (ego_yaw is None) != (other_yaw is None):
        raise ValueError("supply both observed headings or neither")
    tau = _prediction_offsets(options).astype(np.float64)
    dx = np.asarray(other_x, dtype=np.float64) - np.asarray(ego_x, dtype=np.float64)
    dy = np.asarray(other_y, dtype=np.float64) - np.asarray(ego_y, dtype=np.float64)
    ego_vx, ego_vy = np.asarray(ego_vx, dtype=np.float64), np.asarray(ego_vy, dtype=np.float64)
    other_vx, other_vy = np.asarray(other_vx, dtype=np.float64), np.asarray(other_vy, dtype=np.float64)
    if ego_yaw is not None:
        ego_yaw = np.broadcast_to(np.asarray(ego_yaw, dtype=np.float64), (n,))
        other_yaw = np.broadcast_to(np.asarray(other_yaw, dtype=np.float64), (n,))
        cosine, sine = np.cos(ego_yaw), np.sin(ego_yaw)
        dx, dy = _to_heading_frame(dx, dy, cosine, sine)
        ego_vx, ego_vy = _to_heading_frame(ego_vx, ego_vy, cosine, sine)
        other_vx, other_vy = _to_heading_frame(other_vx, other_vy, cosine, sine)
    rel_vx, rel_vy = other_vx - ego_vx, other_vy - ego_vy

    if bool(options.prediction_use_acceleration):
        clip = _positive(options.acceleration_clip_mps2)
        ego_ax, ego_ay, other_ax, other_ay = (
            np.asarray(value, dtype=np.float64) for value in (ego_ax, ego_ay, other_ax, other_ay)
        )
        if ego_yaw is not None:
            ego_ax, ego_ay = _to_heading_frame(ego_ax, ego_ay, cosine, sine)
            other_ax, other_ay = _to_heading_frame(other_ax, other_ay, cosine, sine)
        ego_ax_arr, ego_ay_arr, other_ax_arr, other_ay_arr = (
            np.clip(value, -clip, clip) for value in (ego_ax, ego_ay, other_ax, other_ay)
        )
        rel_ax = other_ax_arr - ego_ax_arr
        rel_ay = other_ay_arr - ego_ay_arr
    else:
        ego_ax_arr = np.zeros(n, dtype=np.float64)
        ego_ay_arr = np.zeros(n, dtype=np.float64)
        other_ax_arr = np.zeros(n, dtype=np.float64)
        other_ay_arr = np.zeros(n, dtype=np.float64)
        rel_ax = np.zeros(n, dtype=np.float64)
        rel_ay = np.zeros(n, dtype=np.float64)

    tau_2d = tau.reshape(1, -1)
    dx_pred = (
        dx.reshape(-1, 1)
        + rel_vx.reshape(-1, 1) * tau_2d
        + 0.5 * rel_ax.reshape(-1, 1) * tau_2d * tau_2d
    )
    dy_pred = (
        dy.reshape(-1, 1)
        + rel_vy.reshape(-1, 1) * tau_2d
        + 0.5 * rel_ay.reshape(-1, 1) * tau_2d * tau_2d
    )
    rel_vx_pred = rel_vx.reshape(-1, 1) + rel_ax.reshape(-1, 1) * tau_2d
    rel_vy_pred = rel_vy.reshape(-1, 1) + rel_ay.reshape(-1, 1) * tau_2d
    ego_vx_pred = (
        np.asarray(ego_vx, dtype=np.float64).reshape(-1, 1)
        + ego_ax_arr.reshape(-1, 1) * tau_2d
    )
    other_vx_pred = (
        np.asarray(other_vx, dtype=np.float64).reshape(-1, 1)
        + other_ax_arr.reshape(-1, 1) * tau_2d
    )

    lengths_a, widths_a, lengths_b, widths_b = (
        np.broadcast_to(np.asarray(value, np.float64), (n,))
        for value in (ego_length, ego_width, other_length, other_width)
    )
    if ego_yaw is None:
        half_length = 0.5 * (lengths_a + lengths_b)
        half_width = 0.5 * (widths_a + widths_b)
    else:
        relative_yaw = other_yaw - ego_yaw
        c, s = np.abs(np.cos(relative_yaw)), np.abs(np.sin(relative_yaw))
        half_length = 0.5 * (lengths_a + c * lengths_b + s * widths_b)
        half_width = 0.5 * (widths_a + s * lengths_b + c * widths_b)
    if (
        not np.isfinite(half_length).all()
        or not np.isfinite(half_width).all()
        or np.any(half_length <= 0.0)
        or np.any(half_width <= 0.0)
    ):
        raise ValueError("vehicle dimensions must be finite and positive")
    half_length = half_length[:, None]
    half_width = half_width[:, None]
    long_safe = _longitudinal_safe_clearance(
        dx_pred=dx_pred,
        ego_vx_pred=ego_vx_pred,
        other_vx_pred=other_vx_pred,
        rel_vx_pred=rel_vx_pred,
        options=options,
    )
    lat_safe = _lateral_safe_clearance(
        dy_pred=dy_pred,
        rel_vy_pred=rel_vy_pred,
        options=options,
    )
    axis_x = np.maximum(half_length + long_safe, 1.0e-3)
    axis_y = np.maximum(half_width + lat_safe, 1.0e-3)
    ellipse_margin = np.square(dx_pred / axis_x) + np.square(dy_pred / axis_y) - 1.0
    raw_margin = -ellipse_margin - float(options.horizon_time_discount) * tau_2d
    raw_margin[~valid_mask, :] = -np.inf

    raw_pair = smoothmax_axis(
        raw_margin,
        float(options.horizon_smooth_beta),
        axis=1,
        empty_value=-np.inf,
    ).astype(np.float64)
    score = np.maximum(raw_pair, 0.0).astype(np.float32)
    score[~valid_mask] = 0.0
    pair_score[:] = score
    if not diagnostics:
        return pair_score, components

    long_clearance = np.abs(dx_pred) - half_length
    lat_clearance = np.abs(dy_pred) - half_width
    long_deficit = np.maximum(long_safe - np.maximum(long_clearance, 0.0), 0.0)
    lat_deficit = np.maximum(lat_safe - np.maximum(lat_clearance, 0.0), 0.0)
    long_norm = long_deficit / np.maximum(long_safe + 1.0, 1.0)
    lat_norm = lat_deficit / np.maximum(lat_safe + 0.25, 0.25)
    overlap = np.maximum(-long_clearance, 0.0) * np.maximum(-lat_clearance, 0.0)
    if ego_yaw is not None:
        cosine, sine = np.cos(relative_yaw), np.sin(relative_yaw)
        bx, by = _to_heading_frame(dx_pred, dy_pred, cosine[:, None], sine[:, None])
        b_long = 0.5 * (lengths_b + c * lengths_a + s * widths_a)
        b_lat = 0.5 * (widths_b + s * lengths_a + c * widths_a)
        overlap = np.where((np.abs(bx) < b_long[:, None]) & (np.abs(by) < b_lat[:, None]), overlap, 0.0)
    long_norm[~valid_mask, :] = -np.inf
    lat_norm[~valid_mask, :] = -np.inf
    overlap[~valid_mask, :] = -np.inf

    components[:, 0] = pair_score
    components[:, 1] = np.maximum(raw_pair, 0.0).astype(np.float32)
    components[:, 2] = smoothmax_axis(
        long_norm,
        float(options.horizon_smooth_beta),
        axis=1,
        empty_value=0.0,
    )
    components[:, 3] = smoothmax_axis(
        lat_norm,
        float(options.horizon_smooth_beta),
        axis=1,
        empty_value=0.0,
    )
    components[:, 4] = smoothmax_axis(
        overlap,
        float(options.horizon_smooth_beta),
        axis=1,
        empty_value=0.0,
    )
    components[~valid_mask, :] = 0.0
    return pair_score, components


def oriented_pair_intrusion(ego, ego_size, other, other_size, *, options=None):
    if options is None:
        options = SafetyEnvelopeRiskOptions()
    """Vectorized SEI for co-observed (x, y, yaw, vx, vy) states and fixed sizes."""
    ego, other = np.asarray(ego), np.asarray(other)
    valid = np.ones(len(ego), dtype=bool)
    if options.prediction_use_acceleration:
        ego_ax, ego_ay = ego[:, 5:7].T
        other_ax, other_ay = other[:, 5:7].T
    else:
        ego_ax = ego_ay = other_ax = other_ay = None
    score, _ = pairwise_safety_envelope_intrusion(
        ego_x=ego[:, 0], ego_y=ego[:, 1], ego_yaw=ego[:, 2], ego_vx=ego[:, 3], ego_vy=ego[:, 4],
        ego_ax=ego_ax, ego_ay=ego_ay, other_x=other[:, 0], other_y=other[:, 1], other_yaw=other[:, 2],
        other_vx=other[:, 3], other_vy=other[:, 4], other_ax=other_ax, other_ay=other_ay,
        ego_length=ego_size[0], ego_width=ego_size[1], other_length=other_size[0], other_width=other_size[1],
        valid=valid, options=options, diagnostics=False,
    )
    return score


def trajectory_safety_envelope_risk_trace(
    instant_risk: np.ndarray,
    *,
    options: SafetyEnvelopeRiskOptions,
    dt_seconds: float,
) -> np.ndarray:
    instant = np.maximum(np.asarray(instant_risk, dtype=np.float64), 0.0)
    if instant.size == 0:
        return np.zeros(0, dtype=np.float32)
    prefix_peak = np.maximum.accumulate(instant)
    exposure = (
        float(options.exposure_weight)
        * max(float(dt_seconds), 0.0)
        * np.cumsum(instant)
    )
    trace = prefix_peak + exposure
    trace = np.maximum.accumulate(np.maximum(trace, 0.0))
    return trace.astype(np.float32)
