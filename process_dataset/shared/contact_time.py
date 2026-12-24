"""Continuous constant-velocity box contact, inclusive of existing overlap."""

import numpy as np

from process_dataset.shared.safety_envelope_risk import oriented_box_gap


def axes(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), -2)


def ttc(a, b, sa, sb):
    """States end in x,y,yaw,vx,vy. Compute entry and exit on all four separating axes."""
    u, v = axes(a[..., 2]), axes(b[..., 2])
    directions = np.concatenate(np.broadcast_arrays(u, v), axis=-2)
    radius = (np.abs(directions @ u.swapaxes(-1, -2)) * sa[..., None, :]).sum(-1) / 2
    radius += (np.abs(directions @ v.swapaxes(-1, -2)) * sb[..., None, :]).sum(-1) / 2
    offset = (directions * (b[..., :2] - a[..., :2])[..., None, :]).sum(-1)
    velocity = (directions * (b[..., 3:5] - a[..., 3:5])[..., None, :]).sum(-1)
    moving = np.abs(velocity) > 1e-10
    speed = np.where(moving, velocity, 1.0)
    low = (-offset - radius) / speed
    high = (-offset + radius) / speed
    entry = np.maximum(0.0, np.where(moving, np.minimum(low, high), -np.inf).max(-1))
    exit_time = np.where(moving, np.maximum(low, high), np.inf).min(-1)
    misses = (~moving & (np.abs(offset) > radius + 1e-10)).any(-1)
    return np.where(misses | (entry > exit_time + 1e-10), np.inf, entry)


def distance(a, b, sa, sb):
    """Euclidean boundary distance for disjoint rectangles, zero for intersecting ones."""

    def edges(p, q, h, k):
        corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * h[..., None, :] / 2
        rel = corners @ axes(p[..., 2]) + (p[..., :2] - q[..., :2])[..., None, :]
        local = rel @ axes(q[..., 2]).swapaxes(-1, -2)
        return np.linalg.norm(
            np.maximum(0.0, abs(local) - k[..., None, :] / 2), axis=-1
        ).min(-1)

    return np.where(
        oriented_box_gap(a, sa, b, sb) <= 0,
        0.0,
        np.minimum(edges(a, b, sa, sb), edges(b, a, sb, sa)),
    )


def projected_gap(state, size):
    """Minimum Euclidean body clearance over the 16-point deterministic forecast."""
    t = np.arange(16) * 0.1
    pose = np.broadcast_to(
        state[..., :3][..., None, :], (*state.shape[:-1], 16, 3)
    ).copy()
    pose[..., :2] += (
        state[..., 3:4, None] * axes(state[..., 2])[..., 0, None, :] * t[:, None]
    )
    return distance(
        pose[..., :1, :, :],
        pose[..., 1:, :, :],
        size[..., :1, None, :],
        size[..., 1:, None, :],
    ).min(-1)
