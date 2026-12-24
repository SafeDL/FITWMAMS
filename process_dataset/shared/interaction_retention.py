"""Input-only pair attribution on the frozen reference trajectories."""

import numpy as np

from process_dataset.shared.contact_time import axes, distance, ttc
from process_dataset.shared.multi_topology_evt import OPTIONS, envelope_score
from process_dataset.shared.safety_envelope_risk import (
    oriented_pair_intrusion,
    pairwise_safety_envelope_intrusion,
)


def endpoint(model):
    return model.u - model.beta / model.xi if model.xi < 0 else np.inf


def relative_role(a, b):
    x, y = axes(a[2]) @ (b[:2] - a[:2])
    return "lateral" if abs(y) > 2 else "front" if x >= 0 else "rear"


def initial_pair(pose, size, visible):
    """Preassign the nearest visible vehicle in C0, with stable slot tie breaking."""
    slots = np.flatnonzero(visible[1:, 0]) + 1
    if not len(slots):
        return 0, "absent"
    a = pose[0, 0]
    gaps = distance(a, pose[slots, 0], size[0], size[slots])
    slot = int(slots[gaps.argmin()])
    return slot, relative_role(a, pose[slot, 0])


def straight_intrusion(a, b, sa, sb):
    return pairwise_safety_envelope_intrusion(
        ego_x=a[:, 0],
        ego_y=a[:, 1],
        ego_vx=a[:, 3],
        ego_vy=a[:, 4],
        ego_ax=None,
        ego_ay=None,
        other_x=b[:, 0],
        other_y=b[:, 1],
        other_vx=b[:, 3],
        other_vy=b[:, 4],
        other_ax=None,
        other_ay=None,
        ego_length=sa[0],
        ego_width=sa[1],
        other_length=sb[0],
        other_width=sb[1],
        valid=np.ones(len(a), bool),
        options=OPTIONS,
        diagnostics=False,
    )[0]


def retention(pose, size, visible, straight=False, target=None):
    """Actor-major layout. The target must retain its role at the metric extremum."""
    slot, role = initial_pair(pose, size, visible) if target is None else target
    result = dict(target=slot, role=role)
    scores = []
    best = dict(sei=(0.0, 0, 0), ttc=(np.inf, 0, 0), gap=(np.inf, 0, 0))
    for j in range(1, len(pose)):
        ticks = np.flatnonzero(visible[0] & visible[j])
        if not len(ticks):
            continue
        a, b = pose[0, ticks], pose[j, ticks]
        sa, sb = size[0], size[j]
        values = (
            straight_intrusion(a, b, sa, sb)
            if straight
            else oriented_pair_intrusion(a, sa, b, sb)
        )
        trace = np.zeros(pose.shape[1], np.float32)
        trace[ticks] = values
        scores.append(trace)
        for key, metric in (
            ("sei", -values),
            ("ttc", ttc(a, b, sa, sb)),
            ("gap", distance(a, b, sa, sb)),
        ):
            i = metric.argmin()
            if metric[i] < best[key][0]:
                best[key] = float(metric[i]), j, int(ticks[i])
    result["risk"] = envelope_score(np.stack(scores)) if scores else 0.0
    for key, (value, j, t) in best.items():
        result[key] = -value if key == "sei" else value
        result[key + "_slot"] = j
        result[key + "_frame"] = t
        result[key + "_retained"] = bool(
            j and slot == j and relative_role(pose[0, t], pose[j, t]) == role
        )
    return result
