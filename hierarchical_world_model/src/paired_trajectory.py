"""Evaluate complete trajectory pairs for one pending reference follower."""

import numpy as np

from hierarchical_world_model.src.paired_feasibility import decide
from process_dataset.shared.safety_envelope_risk import oriented_box_gap


def clear(path, size, other, other_size):
    radius = (np.linalg.norm(size) + np.linalg.norm(other_size)) / 2
    close = np.sum((path[..., :2] - other[..., :2]) ** 2, axis=-1) <= radius**2
    collision = np.zeros_like(close)
    if close.any():
        collision[close] = (
            oriented_box_gap(path[close], size, other[close], other_size) <= 0
        )
    return ~collision.any(-1)


def evaluate(
    rule,
    size,
    slot,
    ego,
    others,
    rollout,
    on_road,
    order,
    *,
    audit=False,
    diagnose=False
):
    """Roll out each control once, independently of the two ego forecasts."""
    cache = {}

    def check(branch, offset, part):
        if offset not in cache:
            cache[offset] = rollout(offset)
        candidate = cache[offset]
        if candidate is None:
            return np.zeros(part.stop - part.start, bool)
        path = candidate[part]
        opponent = ego[branch][part]
        good = clear(path, size[slot], opponent, size[0])
        if good.any():
            good &= on_road(path)
        for j, trajectory in others.items():
            if not good.any():
                break
            good &= clear(path, size[slot], trajectory[part], size[j])
        if order is not None and good.any():
            good &= order(opponent, path)
        return good

    return decide(rule, check, audit=audit, diagnose=diagnose)
