"""Describe paired safety by the common reference maneuver and receiving-lane context."""

import numpy as np

from hierarchical_world_model.exid_ind.curved_world import tangent
from process_dataset.exid_ind.curved_slots import decode_route
from process_dataset.shared.geometry import wrap


def maneuver(scene, ref, context, route_label):
    path = scene.paths[0]
    _, changes = decode_route(scene.route_keys[0])
    first, last = np.searchsorted(path.lane_end, ref[0, [0, -1], 4], side="right").clip(
        0, len(path.lane_end) - 1
    )
    change = route_label in ("merge", "exit") or any(v >= 0 for v in changes[first:last])
    if change:
        return "ego_merge_exit_or_lane_change", None
    if len(scene.size) == 1:
        return ("unknown_or_omitted" if context == "unknown_or_omitted" else "free_flow"), None
    frame = np.arange(ref.shape[1])
    active = (frame >= scene.activity[1:, 0, None]) & (frame <= scene.activity[1:, 1, None])
    delta = ref[1:, :, :2] - ref[0, :, :2]
    along = (delta * tangent(ref[0, :, 2])).sum(axis=-1)
    lateral = np.abs((delta * tangent(ref[0, :, 2] + np.pi / 2)).sum(axis=-1))
    aligned = np.abs(wrap(ref[1:, :, 2] - ref[0, :, 2])) < 0.35
    near = (along > 0.0) & (along < 2.2 * ref[0, :, 3] + 6.0) & aligned
    band = (scene.size[0, 1] + scene.size[1:, 1, None]) / 2 + 0.75
    lead = active & near & (lateral < band)
    outside = active & near & (lateral >= band)
    # Five visible frames on both sides of a change distinguish lateral movement
    # from a neighbor entering/leaving the scene or simply opening a larger headway.
    five = np.lib.stride_tricks.sliding_window_view
    sustained = five(lead, 5, axis=1).all(axis=-1)
    clear = five(outside, 5, axis=1).all(axis=-1)
    onset = np.any(clear[:, :-5] & sustained[:, 5:], axis=0)
    release = np.any(sustained[:, :-5] & clear[:, 5:], axis=0)
    detected = np.flatnonzero(onset | release)
    if len(detected):
        k = detected[0]
        return ("neighbor_cut_in" if onset[k] else "corridor_release"), int(k + 5)
    if sustained.any():
        return "following", int(np.nonzero(sustained)[1].min())
    if context == "unknown_or_omitted" or not active[:, 0].all():
        return "unknown_or_omitted", None
    return "free_flow", None
