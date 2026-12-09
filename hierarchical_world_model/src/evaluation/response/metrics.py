"""Scoring and recording-cluster summaries for measured traffic responses."""

import numpy as np
import pandas as pd

from ...scene_geometry import SceneGeometry, rectangle_lateral_span


def crps(samples, truth):
    """Empirical CRPS; sorted expression includes all ordered sample pairs."""
    x = np.asarray(samples, float)
    n = len(x)
    weights = (2 * np.arange(n) - n + 1).reshape((n,) + (1,) * (x.ndim - 1)) / n**2
    return np.abs(x - np.asarray(truth)).mean(0) - (np.sort(x, axis=0) * weights).sum(0)


def score(samples, truth):
    quantiles = np.quantile(samples, [0.05, 0.25, 0.75, 0.95], axis=0)
    return {
        "mse": float(np.square(samples.mean(0) - truth).mean()),
        "crps": float(crps(samples, truth).mean()),
        "coverage50": float(((truth >= quantiles[1]) & (truth <= quantiles[2])).mean()),
        "coverage90": float(((truth >= quantiles[0]) & (truth <= quantiles[3])).mean()),
        "width50": float((quantiles[2] - quantiles[1]).mean()),
        "width90": float((quantiles[3] - quantiles[0]).mean()),
    }


def road_geometry_scores(source, states):
    """Formal project road-edge metric, independent of nearest-lane membership."""
    geometry = SceneGeometry.from_map_polylines(
        source["map_polylines"], source["map_polyline_valid"]
    )
    heading = np.arctan2(states[..., 3], states[..., 2])
    span = rectangle_lateral_span(heading, source["dimensions"][1])
    return geometry.offroad(
        states[..., :2], vehicle_width_m=span
    ), geometry.boundary_clearance(states[..., :2], vehicle_width_m=span)


def clustered_summary(frame, keys, metrics, *, paired=False):
    rows = []
    for values, group in frame.groupby(keys, dropna=False, sort=True):
        base = dict(zip(keys, values if isinstance(values, tuple) else (values,)))
        for metric in metrics:
            x = group.groupby(["recording", "event_id"])[metric].mean().dropna()
            recs = x.index.get_level_values(0).unique()
            lo = hi = None
            center = float(x.mean()) if len(x) else None
            if len(recs) >= 3:
                blocks = [x.xs(r, level=0).to_numpy() for r in recs]
                rng = np.random.default_rng(20261113)
                means = np.asarray(
                    [
                        np.concatenate([blocks[k] for k in ids]).mean()
                        for ids in rng.integers(len(recs), size=(2000, len(recs)))
                    ]
                )
                lo, hi = np.quantile(means, [0.025, 0.975]).tolist()
            if metric == "mse" and not paired and center is not None:
                center = np.sqrt(center)
                lo, hi = (None, None) if lo is None else (np.sqrt(lo), np.sqrt(hi))
            rows.append(
                {
                    **base,
                    "metric": "rmse" if metric == "mse" and not paired else metric,
                    "mean": center,
                    "ci_low": lo,
                    "ci_high": hi,
                    "events": len(x),
                    "recordings": len(recs),
                    "total_events": group.event_id.nunique(),
                }
            )
    return pd.DataFrame(rows)
