"""Compute incident timelines and paired statistics from full traffic traces."""

import numpy as np

from ads.common.reporting import paired_binary_difference_ci

METRICS = (
    "ego_collision",
    "ego_offroad",
    "background_pair_contact",
    "background_offroad",
    "any_traffic_collision",
    "any_traffic_offroad",
    "background_crash_with_ego_uncrashed",
)


def incident_timeline(trace):
    required = {
        "states",
        "controls",
        "diagnostic_crashed",
        "diagnostic_collision_pairs",
        "diagnostic_offroad",
    }
    if required - set(trace):
        raise ValueError(
            "Final traffic audit requires full states, controls and backend diagnostics"
        )
    states, controls = trace["states"], trace["controls"]
    steps = len(controls)
    if not steps or len(states) != steps + 1:
        raise ValueError("Final trace has an incomplete state/control sequence")
    if not np.isfinite(states).all() or not np.isfinite(controls).all():
        raise ValueError("Final trace contains nonfinite physical values")
    crashed = np.asarray(trace["diagnostic_crashed"], bool)
    pairs = np.asarray(trace["diagnostic_collision_pairs"], bool)
    offroad = np.asarray(trace["diagnostic_offroad"], bool)
    if (
        crashed.shape != (steps, 7)
        or offroad.shape != (steps, 7)
        or pairs.shape != (steps, 7, 7)
    ):
        raise ValueError("Final backend diagnostics do not cover every executed step")
    return np.column_stack(
        (
            crashed[:, 0],
            offroad[:, 0],
            pairs[:, 1:, 1:].any(axis=(1, 2)),
            offroad[:, 1:].any(axis=1),
            crashed.any(axis=1),
            offroad.any(axis=1),
            crashed[:, 1:].any(axis=1) & ~crashed[:, 0],
        )
    )


def binary_comparison(before, after):
    before, after = np.asarray(before, bool), np.asarray(after, bool)
    delta = after.astype(int) - before.astype(int)
    return {
        "before": int(before.sum()),
        "after": int(after.sum()),
        "rate_before": float(before.mean()),
        "rate_after": float(after.mean()),
        "difference_after_minus_before": float(delta.mean()),
        "difference_ci95": paired_binary_difference_ci(delta),
        "before_only": int((before & ~after).sum()),
        "after_only": int((~before & after).sum()),
    }


def compare_timelines(before, after, *, dt):
    if not before or len(before) != len(after):
        raise ValueError("Whole-traffic audit requires nonempty paired timelines")
    if any(
        values.ndim != 2 or values.shape[1] != len(METRICS) or not len(values)
        for values in (*before, *after)
    ):
        raise ValueError(
            "Whole-traffic timelines have missing incident channels or steps"
        )
    common_steps = np.asarray([min(len(a), len(b)) for a, b in zip(before, after)])
    old_full = np.asarray([row.any(axis=0) for row in before])
    new_full = np.asarray([row.any(axis=0) for row in after])
    old_common = np.asarray(
        [row[:n].any(axis=0) for row, n in zip(before, common_steps)]
    )
    new_common = np.asarray(
        [row[:n].any(axis=0) for row, n in zip(after, common_steps)]
    )
    return {
        "instances": len(before),
        "mean_observed_s_before": float(np.mean([len(row) for row in before]) * dt),
        "mean_observed_s_after": float(np.mean([len(row) for row in after]) * dt),
        "mean_common_observed_s": float(common_steps.mean() * dt),
        "whole_observed_window": {
            name: binary_comparison(old_full[:, i], new_full[:, i])
            for i, name in enumerate(METRICS)
        },
        "common_observed_window": {
            name: binary_comparison(old_common[:, i], new_common[:, i])
            for i, name in enumerate(METRICS)
        },
    }
