"""Route-aware initial-state coordinates with an exact inverse for spline sampling."""

import numpy as np


def base_progress(scene, focal):
    """Reference each starting slot to the focal state at that slot's entry."""
    paths = scene.paths
    interval = scene.ranges()
    s_ego = interval[0, 0] + focal[0] * (interval[0, 1] - interval[0, 0])
    expected_ego = paths[0].from_frenet(s_ego + scene.activity[:, 0] * .04 * focal[3], focal[1], focal[2])
    return np.asarray([path.to_frenet(ego)[0] for path, ego in zip(paths, expected_ego, strict=True)])


def encode_start(scene, initial):
    out = initial.copy()
    spans = scene.ranges()
    base = base_progress(scene, initial[0])
    progress = spans[:, 0] + initial[:, 0] * np.diff(spans, axis=1)[:, 0]
    out[1:, 0] = np.arcsinh((progress[1:] - base[1:]) / 12.)
    out[1:, 3] -= out[0, 3]
    return out


def decode_start(scene, continuous):
    out = continuous.copy()
    spans = scene.ranges()
    base = base_progress(scene, continuous[0])
    delta = 12. * np.sinh(np.clip(continuous[1:, 0], -8., 8.))
    out[1:, 0] = (base[1:] + delta - spans[1:, 0]) / np.diff(spans[1:], axis=1)[:, 0]
    out[1:, 3] += out[0, 3]
    return out
