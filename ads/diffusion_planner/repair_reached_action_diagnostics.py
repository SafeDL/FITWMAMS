"""Causal same-lane front-vehicle context used by protective braking retention."""

import numpy as np


def front_context(event, state):
    slots = np.flatnonzero(event.valid[1:]) + 1
    difference = state[slots] - state[0]
    sizes = (event.vehicle_dimensions[slots] + event.vehicle_dimensions[0]) / 2
    gap = difference[:, 0] - sizes[:, 0]
    in_front = np.flatnonzero((gap > 0.) & (abs(difference[:, 1]) < sizes[:, 1]))
    if not len(in_front):
        return dict(gap_m=None, closing_mps=None, ttc_s=None)
    near = in_front[gap[in_front].argmin()]
    closing = -float(difference[near, 2])
    return dict(gap_m=float(gap[near]), closing_mps=closing,
                ttc_s=float(gap[near]) / closing if closing > .05 else None)
