"""Shared physical traffic features and distribution distances."""

import numpy as np
from scipy.signal import savgol_filter

DT = 0.04
FEATURE_EDGES = {
    "speed": np.r_[-np.inf, np.linspace(0, 65, 53), np.inf],
    "acceleration": np.r_[-np.inf, np.linspace(-8, 4, 49), np.inf],
    "gap": np.r_[-np.inf, np.linspace(0, 150, 51), np.inf],
    "headway": np.r_[-np.inf, np.linspace(0, 10, 41), np.inf],
    "ttc": np.r_[-np.inf, [0, 1, 3, 5, 10, 20], np.inf],
}
JOINT_EDGES = (
    np.r_[-np.inf, np.linspace(0, 150, 26), np.inf],
    np.r_[-np.inf, np.linspace(-20, 20, 26), np.inf],
)


def hellinger(left, right):
    """Compare probability masses, retaining underflow and overflow bins."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    p = left / left.sum(axis=-1, keepdims=True)
    q = right / right.sum(axis=-1, keepdims=True)
    return np.sqrt(0.5 * np.square(np.sqrt(p) - np.sqrt(q)).sum(axis=-1))


def diagnostic_states(states, window):
    """Same retrospective position-to-motion operator for real, plan and execution."""
    values = np.asarray(states, np.float32).copy()
    for derivative, columns in ((1, slice(2, 4)), (2, slice(4, 6))):
        values[..., columns] = savgol_filter(
            values[..., :2],
            window,
            3,
            deriv=derivative,
            delta=DT,
            axis=1,
            mode="interp",
        )
    return values


# Heading-aligned corridor limits for the nearest-leader extractor.
CORRIDOR = {"highD": (0.35, 0.5), "other": (0.60, 1.0)}
MAX_LOOKAHEAD_M = 150.0


def leader_arrays(states, valid, size, domain):
    """Per vehicle-frame net gap, time headway and finite TTC to the nearest leader.

    states: (T, N, >=4) x, y, yaw, speed. valid: (T, N). size: (N, 2) length, width.
    Slot 0 is the ego and acts only as a possible leader. Missing values are NaN.
    """
    s = np.asarray(states, float)
    ok = np.asarray(valid, bool)
    length, width = np.asarray(size, float)[:, 0], np.asarray(size, float)[:, 1]
    x, y, yaw, v = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    max_yaw, pad = CORRIDOR["highD" if domain == "highD" else "other"]
    dx, dy = x[:, None, :] - x[:, :, None], y[:, None, :] - y[:, :, None]
    c, sn = np.cos(yaw)[:, :, None], np.sin(yaw)[:, :, None]
    along, lateral = dx * c + dy * sn, dy * c - dx * sn
    dyaw = np.angle(np.exp(1j * (yaw[:, None, :] - yaw[:, :, None])))
    gap = along - 0.5 * (
        length[None, :, None]
        + length[None, None, :] * np.abs(np.cos(dyaw))
        + width[None, None, :] * np.abs(np.sin(dyaw))
    )
    n = s.shape[1]
    eligible = (
        ok[:, :, None]
        & ok[:, None, :]
        & ~np.eye(n, dtype=bool)[None]
        & (np.abs(dyaw) < max_yaw)
        & (np.abs(lateral) < 0.5 * (width[None, :, None] + width[None, None, :]) + pad)
        & (along > 0)
        & (along <= MAX_LOOKAHEAD_M)
        & (gap > 0)
    )
    eligible[:, 0] = False
    masked = np.where(eligible, gap, np.inf)
    lead = masked.argmin(2)
    best = np.take_along_axis(masked, lead[..., None], 2)[..., 0]
    found = np.isfinite(best)
    speed = np.where(ok, v, np.nan)
    lead_v = np.take_along_axis(v[:, None, :].repeat(n, 1), lead[..., None], 2)[..., 0]
    lead_cos = np.take_along_axis(np.cos(dyaw), lead[..., None], 2)[..., 0]
    closing = v - lead_v * lead_cos
    gap_out = np.where(found, best, np.nan)
    headway = np.where(found & (v > 0.5), best / np.maximum(v, 0.5), np.nan)
    ttc = np.where(found & (closing > 0.1), best / np.maximum(closing, 0.1), np.nan)
    return dict(speed=speed, gap=gap_out, headway=headway, ttc=ttc)


def feature_values(states, valid, size, domain):
    """Flat samples of the five marginal features over background vehicle-frames."""
    s = np.asarray(states, float)
    ok = np.asarray(valid, bool)
    arrays = leader_arrays(s, ok, size, domain)
    pair = ok[:-1, 1:] & ok[1:, 1:]
    out = {"acceleration": ((s[1:, 1:, 3] - s[:-1, 1:, 3]) / DT)[pair]}
    for name, values in arrays.items():
        part = values[:, 1:]
        out[name] = part[np.isfinite(part) & ok[:, 1:]]
    return out


def feature_counts(values):
    """Integer histograms on FEATURE_EDGES, retaining underflow and overflow bins."""
    return {
        name: np.histogram(values[name], bins=FEATURE_EDGES[name])[0].astype(np.int64)
        for name in FEATURE_EDGES
    }


def jsd_nats(p, q):
    """Jensen-Shannon divergence in nats between two count vectors; NaN if empty."""
    from scipy.spatial.distance import jensenshannon

    p, q = np.asarray(p, float), np.asarray(q, float)
    if p.sum() == 0 or q.sum() == 0:
        return float("nan")
    return float(jensenshannon(p, q) ** 2)
