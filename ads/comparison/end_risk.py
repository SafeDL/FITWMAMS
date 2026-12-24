"""Shared window-end sensitivity and usability accounting for new paired panels."""

import numpy as np
import shapely

from process_dataset.shared.contact_time import axes, distance, ttc
from process_dataset.shared.geometry import corners


def convert(states, straight=False):
    if straight:
        return np.concatenate(
            [
                states[..., :2],
                np.arctan2(states[..., 3:4], states[..., 2:3]),
                states[..., 2:4],
            ],
            axis=-1,
        )
    return np.concatenate(
        [states[..., :3], states[..., 3:4] * axes(states[..., 2])[..., 0, :]], axis=-1
    )


def leaders(pose, size, visible):
    relative = pose[:, 1:, :2] - pose[:, :1, :2]
    local = relative @ axes(pose[:, 0, 2]).swapaxes(1, 2)
    dx, dy = local.transpose(2, 0, 1)
    width = (size[0, 1] + size[1:, 1]) / 2 + 0.5
    clear = dx - (size[0, 0] + size[1:, 0]) / 2
    ahead = (dx > 0) & (abs(dy) < width) & visible[:, 1:]
    g = np.where(ahead, clear, np.inf)
    front = g.min(axis=1, initial=np.inf)
    slots = g.argmin(1) + 1 if g.shape[1] else np.zeros(len(g), int)
    slots[~np.isfinite(front)] = 0
    dv = pose[:, 0, 3:] - pose[np.arange(len(pose)), slots, 3:]
    closing = np.sum(dv * axes(pose[:, 0, 2])[:, 0, :], axis=1)
    return front, slots, closing


def diagnostic(
    pose,
    visible,
    size,
    contacts,
    collision,
    violation,
    edge,
    *,
    scene=None,
    legal_exit=False,
    unknown=False,
):
    k = len(pose) - 1
    straight = scene is None
    speed = np.linalg.norm(pose[..., 3:], axis=2)
    end = pose[-1]
    sector = "unknown" if collision else "none"
    rear = False
    rear_braking = False
    if contacts:
        d = (end[contacts, :2] - end[0, :2]) @ axes(end[0, 2]).T
        rear_mask = d[:, 0] < -abs(d[:, 1])
        sector = (
            "multi"
            if len(contacts) > 1
            else "rear"
            if rear_mask[0]
            else "side"
            if abs(d[0, 1]) > abs(d[0, 0])
            else "front"
        )
        indices = np.asarray(contacts)[rear_mask]
        rear = bool(visible[max(0, k - 5), indices].any())
        rear_braking = bool(
            (speed[-1, indices] < speed[max(0, k - 5), indices] - 0.04).any()
        )
    rear_pos = (end[1:, :2] - end[0, :2]) @ axes(end[0, 2]).T
    rear_now = (rear_pos[:, 0] < 0) & (abs(rear_pos[:, 1]) < 3.5) & visible[-1, 1:]
    rear_slot = (
        int(np.argmax(np.where(rear_now, rear_pos[:, 0], -np.inf))) + 1
        if rear_now.any()
        else 0
    )
    status = dict(
        steps=k,
        sector=sector,
        partners="|".join(map(str, contacts)),
        rear_contact_visible=rear,
        rear_contact_brake=rear_braking,
        rear_slot=rear_slot,
        rear_braking=bool(
            rear_slot
            and visible[max(0, k - 5), rear_slot]
            and speed[-1, rear_slot] < speed[max(0, k - 5), rear_slot] - 0.04
        ),
        legal_exit=legal_exit,
        truncated=k < 149 and not legal_exit and not violation,
    )
    slots = np.flatnonzero(visible[-1, 1:]) + 1
    start = max(0, k - 5)
    gaps = distance(end[0], end[slots], size[0], size[slots])
    times = ttc(end[0], end[slots], size[0], size[slots])
    earlier = pose[start]
    prev = distance(earlier[0], earlier[slots], size[0], size[slots])
    rates = np.where(
        visible[start, slots], (prev - gaps) / max(0.04, 0.04 * (k - start)), np.nan
    )
    outward = (edge[0] - edge[-1]) / max(0.04, 0.04 * (k - start))
    hazard = (gaps <= 2) & (rates > 0) | (times <= 1.5)
    risk = hazard.any() or (edge[-1] <= 0.25 and outward > 0 and not legal_exit)
    missing = not violation and (
        status["truncated"]
        or k < 5
        or not visible[-1, 0]
        or not np.isfinite(edge).all()
        or ((gaps <= 2) & np.isnan(rates)).any()
    )
    i = int(np.argmin(gaps)) if len(slots) else None
    status.update(
        end_risk=bool(risk and not violation),
        missing=bool(missing),
        nearest=slots[i] if i is not None else None,
        gap=gaps.min(initial=np.inf),
        closing=rates[i] if i is not None else None,
        ttc=times.min(initial=np.inf),
        ttc_slot=slots[times.argmin()] if len(slots) else None,
        edge=edge[-1],
        outward=outward,
        neighbors="|".join(
            f"{s},{g:.6g},{r:.6g},{t:.6g}"
            for s, g, r, t in zip(slots, gaps, rates, times, strict=True)
        ),
    )
    front, _, _ = leaders(pose[-50:], size, visible[-50:])
    opportunity = (front > 30).mean()
    low = k >= 50 and (speed[-50:, 0] < 2).mean() >= 0.9
    context = "clear"
    if straight:
        progress = pose[-1, 0, 0] - pose[max(0, k - 50), 0, 0]
    else:
        path = scene.paths[0]
        longitudinal = path.to_frenet(pose[-min(k + 1, 51) :, 0, :3])[:, 0]
        progress = longitudinal[-1] - longitudinal[0]
        conflict = scene.graph.conflict_area
        near = shapely.dwithin(conflict, shapely.points(pose[-50:, 0, :2]), 10).any()
        if unknown:
            context = "unknown"
        elif path.s[-1] - longitudinal[-1] < 10 or legal_exit:
            context = "route_end"
        elif near:
            context = "priority_zone"
        elif (
            visible[-50:, 1:]
            & (np.linalg.norm(pose[-50:, 1:, :2] - pose[-50:, :1, :2], axis=-1) < 30)
            & (abs(np.sin(pose[-50:, 1:, 2] - pose[-50:, :1, 2])) > 0.25)
        ).any():
            context = "crossing"
    if opportunity < 0.8:
        context = "queue" if (front < 10).mean() > 0.5 else "leader"
    if violation or k < 50:
        context = "censored"
    return dict(
        **status,
        context=context,
        low=low,
        opportunity=opportunity,
        clear=context == "clear",
        stall=context == "clear" and low and progress < 2,
    )


def curve(w, row, meta):
    k = w.frame
    pose = convert(w.trace[: k + 1])
    boxes = shapely.polygons(corners(pose[[max(k - 5, 0), k], 0, :3], w.size[0]))
    margins = shapely.distance(boxes, w.scene.graph.drivable.boundary)
    contacts = sorted(j for i, j in w.collision_pairs if not i)
    return diagnostic(
        pose,
        w.present[: k + 1],
        w.size,
        contacts,
        row["collision"],
        row["violation"],
        margins,
        scene=w.scene,
        legal_exit=bool(w.exited[0])
        if hasattr(w, "exited")
        else bool(w.exit_frames[0] >= 0),
        unknown=bool(meta.get("vru_omitted_context") or meta.get("omitted_count")),
    )
