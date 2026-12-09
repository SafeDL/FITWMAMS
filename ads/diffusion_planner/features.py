"""Features shared by the native and closed-loop Diffusion Planner adapters."""

import numpy as np


def speed_condition(speed, stats):
    """Encode measured speed and its availability as separate inputs."""
    if speed is None or not np.isfinite(speed):
        return np.zeros(2, dtype=np.float32)
    return np.array([(float(speed) - stats["mean"]) / stats["std"], 1.0], dtype=np.float32)
