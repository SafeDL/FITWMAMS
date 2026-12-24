"""Rank admitted traffic roots before any policy call using lost longitudinal control margin."""

import numpy as np
import torch

from hierarchical_world_model.src.scene_geometry import paired_rectangle_separation

ACTIONS = np.arange(-6, 4, dtype=float)
DELAY = 0.4
DT = 0.04


def travel(speed, steps, *, pulse=True):
    """Distance after coasting, an acceleration pulse, and a nonnegative terminal speed."""
    t = np.arange(1, steps + 1) * DT
    a = ACTIONS[:, None]
    u = np.maximum(t - DELAY, 0.0)
    duration = np.minimum(
        np.minimum(u, 2.0) if pulse else u,
        np.divide(speed, -a, out=np.full_like(a, np.inf), where=a < 0),
    )
    distance = speed * (np.minimum(t, DELAY) + duration) + a * duration**2 / 2
    return distance + (speed + a * duration).clip(min=0) * (u - duration)


def margin(hits, supported):
    """Unknown route suffixes contribute neither fictitious contacts nor escape certificates."""
    if hits.shape != supported.shape or hits.shape[0] != len(ACTIONS):
        raise ValueError("Expected a contact and route mask for each probe")
    hits = hits & supported
    neutral = hits[ACTIONS == 0][0]
    first = (np.argmax(neutral) + 1) * DT if neutral.any() else np.inf
    weights = 1 / (1 + np.abs(ACTIONS))
    lost = float((weights @ np.logical_or.accumulate(hits, axis=1)).mean() / weights.sum())
    free = int((supported.all(1) & ~hits.any(1)).sum())
    return int(hits.any(1).sum()), first, lost, free


def route_margin(scene, reference):
    """Apply the same probes along the generated path. The ADS never observes this calculation."""
    path = np.asarray(reference[0, :, :4], dtype=float)
    steps = len(path) - 1
    if tuple(scene.activity[0]) != (0, steps) or not np.isfinite(path).all():
        raise ValueError("A complete ego plan is required")
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
    s = travel(max(path[0, 3], 0.0), steps)
    keep = np.r_[True, np.diff(length) > 0]
    x, y, heading = (
        np.interp(s, length[keep], values[keep]) for values in (path[:, 0], path[:, 1], np.unwrap(path[:, 2]))
    )
    t = np.arange(1, steps + 1)[:, None]
    active = (scene.activity[1:, 0] <= t) & (t <= scene.activity[1:, 1])
    poses = reference[1:, 1:, :3].transpose(1, 0, 2)
    if not np.isfinite(poses[active]).all() or not np.isfinite(scene.size).all() or (scene.size <= 0).any():
        raise ValueError("Invalid live NPC state or vehicle dimensions")
    if not active.any():
        return margin(np.zeros_like(s, dtype=bool), s <= length[-1])
    npc = torch.as_tensor(np.where(active[..., None], poses, 0.0), dtype=torch.float64)
    size = torch.as_tensor(scene.size, dtype=torch.float64)
    gap = paired_rectangle_separation(
        torch.from_numpy(np.stack((x, y), axis=-1))[:, :, None, :],
        torch.from_numpy(heading)[:, :, None],
        size[0],
        npc[:, :, :2],
        npc[:, :, 2],
        size[1:],
    )
    hit = ((gap.numpy() <= 0) & active).any(-1)
    return margin(hit, s <= length[-1])


def winner(group):
    """Use the risk leader only when no supported, exposed candidate is available."""
    valid = group[(group.risk > group.risk_cutoff) & (group.free > 0) & (group.lost_margin > 0)]
    if valid.empty:
        return group.risk.idxmax(), True
    return valid.sort_values(["lost_margin", "risk", "draw"], ascending=[False, False, True]).index[0], False
