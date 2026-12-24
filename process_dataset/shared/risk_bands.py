"""Observed-support bands for a frozen population model."""

import numpy as np

from process_dataset.shared.interaction_retention import endpoint

BANDS = ("B1", "B2", "B3", "extrapolation", "OOS")


def boundaries(model, cuts):
    maximum = float(np.max(model.calibration_values))
    upper = float(endpoint(model))
    result = {}
    for method, values in cuts.items():
        limits = [values[0], values[-1], maximum, upper]
        if not all(a < b for a, b in zip(limits, limits[1:])):
            raise ValueError("Invalid population support")
        result[method] = limits
    return result


def classify(risk, limits):
    values = np.asarray(risk, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite reference risk")
    index = np.searchsorted(limits[:3], values, side="left")
    return np.asarray(BANDS)[np.where(values >= limits[3], 4, index)]
