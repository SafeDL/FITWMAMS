"""Causal rear-closing corridor check shared by curved-world witness modules."""

import numpy as np

from hierarchical_world_model.exid_ind.curved_world import tangent
from process_dataset.shared.geometry import wrap


def rear_closing(world, frame):
    """Visible overlapping longitudinal corridor and positive rear closing speed."""
    state = world.trace[frame]
    forward = tangent(state[0, 2])
    normal = np.array([-forward[1], forward[0]])
    rows = []
    for i in np.flatnonzero(world.present[frame, 1:]) + 1:
        delta = state[i, :2] - state[0, :2]
        rear_distance = -float(delta @ forward)
        closing = float(state[i, 3] * np.cos(state[i, 2] - state[0, 2]) - state[0, 3])
        if (0 < rear_distance <= world.assets.interaction_distance and closing > 0
                and abs(wrap(state[i, 2] - state[0, 2])) < np.pi / 6
                and abs(delta @ normal) <= (world.size[i, 1] + world.size[0, 1]) / 2):
            rows.append({"slot": int(i), "distance_m": rear_distance, "closing_mps": closing})
    return rows
