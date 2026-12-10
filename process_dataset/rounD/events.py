"""Create the recording audit and natural interaction population."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import shapely

from ads.common.reporting import write_json
from hierarchical_world_model.src.core.utils import file_sha256
from process_dataset.rounD.config import EVT, HISTORY, SEED, STRIDE, WORK, K, N
from process_dataset.rounD.road import MAP, RAW, RoundaboutRoadGraph, fit_corridor
from process_dataset.shared.geometry import wrap
from process_dataset.shared.multi_topology_evt import envelope_score, fit_and_calibrate
from process_dataset.shared.risk_construction import fit_evaluation_evt
from process_dataset.shared.safety_envelope_risk import (
    oriented_box_gap,
    oriented_pair_intrusion,
)

VEHICLES = frozenset(("car", "van", "truck", "bus", "trailer"))
STATE = ["xCenter", "yCenter", "heading", "xVelocity", "yVelocity", "lonAcceleration"]


def split_recordings():
    metadata = [pd.read_csv(path).iloc[0] for path in sorted((RAW / "data").glob("*_recordingMeta.csv"))]
    records = [m for m in metadata if int(m.locationId) == 0]
    assert len(records) == 22 and all(m.frameRate == 25 for m in records)
    assert len({(m.xUtmOrigin, m.yUtmOrigin) for m in records}) == 1
    shuffled = np.random.default_rng(SEED).permutation([int(m.recordingId) for m in records])
    return {key: sorted(map(int, values)) for key, values in
            zip(("train", "val", "test"), np.split(shuffled, (15, 18)))}


def continuation_route(graph, route_ids, observed, steps_before, steps_after):
    """Follow connected lanes with the smallest heading change at the boundary."""
    sequence = list(route_ids)
    for before, steps, edge in ((True, steps_before, observed[0]), (False, steps_after, observed[-1])):
        need = np.linalg.norm(edge[3:5]) * steps / 25
        for _ in range(6):
            route = graph.route(tuple(sequence))
            s = route.to_frenet(edge[:3])[0]
            remaining = s if before else route.s[-1] - s
            if remaining + .05 >= need:
                break
            lane_id = sequence[0 if before else -1]
            eligible = graph.graph.predecessors(lane_id) if before else graph.graph.successors(lane_id)
            adjacent = [i for i in eligible if i not in sequence]
            if not adjacent:
                break
            current = graph.route((lane_id,))
            yaw = current.heading[0 if before else -1]
            chosen = min(adjacent, key=lambda i: (
                abs(wrap(graph.route((i,)).heading[-1 if before else 0] - yaw)), i))
            if before:
                sequence.insert(0, chosen)
            else:
                sequence.append(chosen)
    return tuple(sequence)


def enclosing_slice(valid, pivot):
    """Contiguous support that contains the measured conflict sample."""
    if not valid[pivot]:
        return None
    before = np.flatnonzero(~valid[:pivot])
    after = np.flatnonzero(~valid[pivot:])
    return slice(int(before[-1]) + 1 if len(before) else 0, pivot + int(after[0]) if len(after) else len(valid))


def continue_slot(graph, begin, track, size, route_ids, anchor, critical):
    """Extend conflict coverage, returning the first failure reason if it fails."""
    first_offset, stop_offset = anchor - HISTORY - begin, anchor + N - begin
    first, stop = max(0, first_offset), min(len(track), stop_offset)
    observed = track[first:stop]
    if len(observed) < 10:
        return None, "insufficient_active_frames"
    pivot = critical - begin - first
    matched_at_pivot = False
    for match in (route_ids, None):
        match = match or graph.map_match(observed[:, :3])
        if match is None:
            continue
        path = graph.route(match)
        along = path.to_frenet(observed[:, :3])
        error = np.linalg.norm(path.from_frenet(*along.T)[:, :2] - observed[:, :2], axis=-1)
        supported = enclosing_slice((error <= 1.9) & (np.abs(along[:, 2]) <= .82), pivot)
        matched_at_pivot |= supported is not None
        if supported is not None and supported.stop - supported.start >= 10:
            break
    else:
        return None, "insufficient_active_frames" if matched_at_pivot else "route_unreachable"
    first += supported.start
    stop -= len(observed) - supported.stop
    observed = observed[supported]
    left, right = first - first_offset, stop_offset - stop
    route_ids = continuation_route(graph, match, observed, left, right)
    route = graph.route(route_ids)
    coord = route.to_frenet(observed[:, :3])
    output = np.empty((HISTORY + N, len(STATE)), dtype=float)
    output[left:HISTORY + N - right] = observed
    mask = np.zeros(HISTORY + N, dtype=bool)
    mask[left:HISTORY + N - right] = True
    legal = np.ones(HISTORY + N, dtype=bool)
    for offsets, boundary, physical in ((np.arange(-left, 0), coord[0], observed[0]),
                                       (np.arange(1, right + 1), coord[-1], observed[-1])):
        if not len(offsets):
            continue
        speed = float(np.linalg.norm(physical[3:5]))
        seconds = offsets / 25
        progress = boundary[0] + speed * seconds
        # Taper the observed lateral and heading offsets without jumping at the join.
        blend = np.exp(-np.square(seconds / .9))
        poses = route.from_frenet(progress, boundary[1] * blend, boundary[2] * blend)
        velocity = speed * np.stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])), axis=-1)
        indices = offsets + (left if offsets[0] < 0 else HISTORY + N - right - 1)
        output[indices] = np.column_stack((poses, velocity, np.zeros(len(poses))))
        legal[indices] = graph.on_road(poses, size) & (progress >= 0.) & (progress <= route.s[-1])
    segment = enclosing_slice(legal, critical - anchor + HISTORY)
    start, end = max(HISTORY, segment.start), segment.stop - 1
    if end - start < 9:
        return None, "insufficient_active_frames"
    frenet = route.to_frenet(output[:, :3])
    boundary = np.array([start, end])
    initial = frenet[boundary]
    yaw = route.from_frenet(*initial.T)[:, 2]
    pose, lateral = fit_corridor(graph, route, initial[:, 0], initial[:, 1], yaw, size)
    if not graph.on_road(pose, size).all() or (np.linalg.norm(pose[:, :2] - output[boundary, :2], axis=1) > 1.1).any():
        return None, "map_boundary"
    frenet[boundary, 1] = lateral
    frenet[boundary, 2] = wrap(pose[:, 2] - route.from_frenet(initial[:, 0])[:, 2])
    mask[:segment.start] = mask[segment.stop:] = False
    return (output, frenet, route_ids, mask, pose[0], (start - HISTORY, end - HISTORY)), None


def process_recording(recording, split, *, window_audit=None):
    graph = RoundaboutRoadGraph()
    meta_path = RAW / f"data/{recording:02d}_tracksMeta.csv"
    tracks_path = RAW / f"data/{recording:02d}_tracks.csv"
    metadata = pd.read_csv(meta_path).set_index("trackId")
    metadata = metadata[metadata["class"].isin(VEHICLES) & (metadata["width"] > 0) & (metadata["length"] > 0)]
    frames = pd.read_csv(tracks_path, usecols=[*STATE, "trackId", "frame"])
    frames = frames[frames.trackId.isin(metadata.index)]
    state_by_track = {}
    bounds, ids, times = [], [], []
    n_valid, n_foot, n_box, n_matched = 0, 0, 0, 0
    observations = []
    for track, frame in frames.groupby("trackId", sort=False):
        frame = frame.sort_values("frame")
        steps = frame.frame.to_numpy()
        state = frame[STATE].to_numpy()
        state[:, 2] = np.deg2rad(state[:, 2])
        if np.any(np.diff(steps) != 1) or not np.isfinite(state).all():
            continue
        dimensions = metadata.loc[track, ["length", "width"]].to_numpy(float)
        center_ok = shapely.intersects_xy(graph.drivable, state[:, 0], state[:, 1])
        box_ok = graph.on_road(state[:, :3], dimensions)
        near = shapely.intersects_xy(graph.conflict_area, state[:, 0], state[:, 1])
        n_foot += int(center_ok.sum())
        n_box += int(box_ok.sum())
        n_valid += len(state)
        match = graph.map_match(state[:, :3]) if len(state) > 25 else None
        n_matched += match is not None
        state_by_track[track] = (int(steps[0]), state, dimensions, match, box_ok, near)
        ids.append(track)
        times.append((steps[0], steps[-1] + 1))
        bounds.append(np.r_[state[:, :2].min(axis=0), state[:, :2].max(axis=0)])
        if window_audit is None and split == "train" and match is not None:
            ss = slice(0, None, 5)
            coord = graph.route(match).to_frenet(state[ss, :3])
            observations.append(np.column_stack((np.full(len(coord), track), steps[ss],
                                                  state[ss], coord, graph.route(match).lane(coord[:, 0]),
                                                  box_ok[ss], near[ss])))
    times, bounds = np.asarray(times), np.asarray(bounds)
    rows, scenes, coords, sizes, routes, masks, intervals = [], [], [], [], [], [], []
    for ego_index, ego in enumerate(ids):
        start, a, size_a, route_a, valid_a, near = state_by_track[ego]
        if not near.any() or len(a) < HISTORY + N:
            continue
        for offset in range(HISTORY, len(a) - N + 1, STRIDE):
            span = slice(offset, offset + N)
            if not near[span].any() or not valid_a[span].all():
                continue
            anchor = start + offset
            history = slice(offset - HISTORY, offset + N)
            local = a[history]
            low, high = a[span, :2].min(axis=0) - 25, a[span, :2].max(axis=0) + 25
            nearby = ((times[:, 0] < anchor + N) & (times[:, 1] > anchor)
                      & np.all(bounds[:, 2:] >= low, axis=1) & np.all(bounds[:, :2] <= high, axis=1))
            nearby[ego_index] = False
            candidates, traces, legacy = [], [], []
            for j in np.flatnonzero(nearby):
                other = ids[j]
                begin, b, size_b, _, valid_b, _ = state_by_track[other]
                left, right = max(begin, anchor), min(begin + len(b), anchor + N)
                overlap = a[left - start:right - start]
                neighbor = b[left - begin:right - begin]
                distance = np.linalg.norm(neighbor[:, :2] - overlap[:, :2], axis=1)
                if distance.min() > 25:
                    continue
                trace = np.zeros(N)
                trace[left - anchor:right - anchor] = oriented_pair_intrusion(overlap, size_a, neighbor, size_b)
                trace_index = len(traces)
                traces.append(trace)
                critical = left + (int(distance.argmin()) if trace.max() == 0 else int(trace[left - anchor:right - anchor].argmax()))
                candidates.append((float(trace.max()), -float(distance.min()), int(other), trace_index, critical))
                k = anchor - begin
                if k >= HISTORY and k + N <= len(b) and valid_b[k:k + N].all():
                    legacy.append((float(trace.max()), -float(distance.min()), int(other), trace_index))
            if not traces:
                continue
            route_a_window = route_a or graph.map_match(local[:, :3])
            if route_a_window is None:
                continue
            ego_route = graph.route(route_a_window)
            ego_coord = ego_route.to_frenet(local[:, :3])
            pose = ego_route.from_frenet(*ego_coord[HISTORY])
            if not graph.on_road(pose, size_a):
                continue
            anchor_lane = int(ego_route.lane(ego_coord[HISTORY, 0]))
            lane_set = [graph.classify(int(i)) for i in ego_route.lane(ego_coord[HISTORY:, 0])]
            if not any(lane_set):
                continue
            topology = graph.classify(anchor_lane) or next(i for i in lane_set if i)

            state = np.zeros((K + 1, HISTORY + N, len(STATE)), np.float32)
            frenet = np.zeros((K + 1, HISTORY + N, 3), np.float32)
            size = np.zeros((K + 1, 2), np.float32)
            mask = np.zeros((K + 1, HISTORY + N), dtype=bool)
            activity = np.zeros((K + 1, 2), dtype=np.int16)
            state[0], frenet[0], size[0], mask[0] = local, ego_coord, size_a, True
            activity[0] = (0, N - 1)
            selected_routes, selected_ids, selected_poses = [route_a_window], [int(ego)], [pose]
            represented = np.zeros_like(traces)
            ranked = sorted(candidates, reverse=True)
            omitted = {}
            for rank, (_, _, other, trace_index, critical) in enumerate(ranked):
                begin, b, dimension, matched, _, _ = state_by_track[other]
                if min(anchor + N, begin + len(b)) - max(anchor, begin) < 10:
                    omitted[trace_index] = "insufficient_active_frames"
                    continue
                entry, reason = continue_slot(graph, begin, b, dimension, matched, anchor, critical)
                if entry is None:
                    omitted[trace_index] = reason
                    continue
                values, positions, matched, present, pose, interval = entry
                k = len(selected_ids)
                simultaneous = activity[:k, 0] == interval[0]
                if (oriented_box_gap(pose, dimension, np.asarray(selected_poses)[simultaneous], size[:k][simultaneous]) <= .02).any():
                    omitted[trace_index] = "spawn_overlap"
                    continue
                state[k], frenet[k], size[k], mask[k] = values, positions, dimension, present
                activity[k] = interval
                selected_routes.append(matched)
                selected_ids.append(other)
                selected_poses.append(pose)
                represented[trace_index] = traces[trace_index] * present[HISTORY:]
                if k == K:
                    omitted.update((candidate[3], "slot_capacity") for candidate in ranked[rank + 1:])
                    break
            baseline = np.zeros_like(traces)
            for _, _, _, trace_index in sorted(legacy, reverse=True)[:K]:
                baseline[trace_index] = traces[trace_index]
            count = len(selected_ids)
            speed = np.linalg.norm(state[0, HISTORY:, 3:5], axis=1)
            row = {"event_id": f"r{recording:02d}-v{ego}-f{anchor}", "recording_id": recording,
                         "split": split, "ego_id": int(ego), "frame": anchor, "topology": topology,
                         "slots": count - 1, "track_ids": " ".join(map(str, selected_ids)),
                         "event_risk": envelope_score(np.asarray(traces)), "slot_risk": envelope_score(represented),
                         "legacy_slot_risk": envelope_score(baseline), "visible_neighbors": len(traces),
                         "omitted_context": len(traces) - count + 1,
                         "continued_slots": int((~mask[1:count].all(axis=1)).sum()),
                         "boundary_slots": int(((activity[1:count, 0] > 0) | (activity[1:count, 1] < N - 1)).sum()),
                         "continued_exec_frames": int((~mask[1:count, HISTORY:]).sum()),
                         "speed_median_mps": float(np.median(speed)),
                         "initial_speed_mps": float(speed[0])}
            rows.append(row)
            if window_audit is not None:
                pairs = [(candidate[2], candidate[4], *state_by_track[candidate[2]][:3],
                          state_by_track[candidate[2]][4]) for candidate in candidates]
                window_audit(row, local[HISTORY:], size_a, pairs, traces, represented, omitted)
                continue
            scenes.append(state)
            coords.append(frenet)
            sizes.append(size)
            masks.append(mask)
            intervals.append(activity)
            routes.append([" ".join(map(str, route)) for route in selected_routes] + [""] * (1 + K - count))
    if not rows:
        raise ValueError(f"No eligible windows for recording {recording}")
    if window_audit is not None:
        return
    stage = WORK / "recordings"
    stage.mkdir(parents=True, exist_ok=True)
    target = stage / f"{recording:02d}.npz"
    np.savez_compressed(target.with_suffix(".tmp.npz"), states=scenes, frenet=coords, size=sizes,
                        routes=np.asarray(routes), observed=masks, activity=intervals,
                        observations=np.concatenate(observations) if observations else np.empty((0, 13)))
    target.with_suffix(".tmp.npz").replace(target)
    pd.DataFrame(rows).to_csv(stage / f"{recording:02d}.csv", index=False)
    return {"recording_id": recording, "split": split, "motor_tracks_with_rotated_boxes": len(ids),
            "matched_full_tracks": n_matched, "track_frames": n_valid, "center_on_road_frames": n_foot,
            "whole_box_on_road_frames": n_box, "windows": len(rows), "motor_classes": " ".join(sorted(VEHICLES))}


def run(workers):
    EVT.mkdir(exist_ok=True, parents=True)
    split = split_recordings()
    graph = RoundaboutRoadGraph()
    write_json(EVT / "recording_split.json", {
        "seed": SEED, "splits": split, "frame_rate": 25, "site_id": 0, "window_samples": N,
        "elapsed_seconds": (N - 1) / 25, "history_samples": HISTORY, "stride_frames": STRIDE,
        "eligible_window": "center through Lanelet2 yield-line neighborhood within 7 m, ego whole box on road for 150 frames, at least one co-observed motor vehicle within 25 m",
        "risk_context": "all co-observed motor tracks near the ego in the window; zero-padded for non-observed samples; smooth pair aggregation",
        "slots": "prioritize measured conflict samples; continue at measured boundary speed along connected routes to the valid map boundary; use open entry/exit outside the mapped corridor; retain observation and activity masks",
        "topology": {"1": "entry", "2": "circulating", "3": "exit"},
        "lanelet_map_sha256": file_sha256(MAP), "circulating_lanelets": sorted(graph.circulating),
        "audited_connector_edges": [[3814, 3818], [3832, 3818]],
    })
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, group in split.items():
            for row in pool.map(partial(process_recording, split=key), group):
                rows.append(row)
                print(row, flush=True)
    audit = pd.DataFrame(rows)
    audit.to_csv(EVT / "map_alignment.csv", index=False)
    parts = [pd.read_csv(WORK / "recordings" / f"{row['recording_id']:02d}.csv") for row in rows]
    events = pd.concat(parts, ignore_index=True)
    events["recording_index"] = events.groupby("recording_id").cumcount()
    if not events.event_id.is_unique:
        raise ValueError("Event IDs overlap")
    all_evt = fit_evaluation_evt(events.event_risk)
    events["tail"] = events.event_risk > all_evt.u
    events.to_csv(EVT / "events.csv", index=False)
    all_evt.to_json(EVT / "evt_population.json")
    _, calibration = fit_and_calibrate(events, EVT)
    write_json(EVT / "data_assets.json", {
        "seed": SEED,
        "center_alignment_rate": float(audit.center_on_road_frames.sum() / audit.track_frames.sum()),
        "whole_box_alignment_rate": float(audit.whole_box_on_road_frames.sum() / audit.track_frames.sum()),
        "events_total": len(events), "events_tail": int(events["tail"].sum()),
        "events_executable": int(events.slots.gt(0).sum()),
        "source_tail_retained": int((events["tail"] & events.slot_risk.gt(all_evt.u)).sum()),
        "events_omitted_context": int((events.omitted_context > 0).sum()),
        "test_calibration_mean_absolute_error": float(calibration.absolute_error.mean()),
    })
    audit_coverage()


def audit_coverage():
    """Audit retained observed risk and observation coverage by recording and road segment."""
    events = pd.read_csv(EVT / "events.csv")
    threshold = json.loads((EVT / "evt_population.json").read_text())["u"]
    source_tail = events.event_risk.gt(threshold)
    if not events["tail"].equals(source_tail) or events.slot_risk.gt(events.event_risk + 1e-8).any():
        raise ValueError("A slot risk or tail flag exceeds the corresponding observed source evidence")
    if not events.slots.add(events.omitted_context).eq(events.visible_neighbors).all():
        raise ValueError("Observed context and actor slots disagree")
    eligible = events.assign(
        source_tail=source_tail, retained_tail=events.slot_risk.gt(threshold),
        legacy_tail=events.legacy_slot_risk.gt(threshold), executable=events.slots.gt(0),
        continued=events.continued_slots.gt(0), tail_continued=source_tail & events.continued_slots.gt(0),
    )
    summary = (eligible.groupby(["recording_id", "split", "topology"], sort=True)
               .agg(windows=("event_id", "size"), executable_windows=("executable", "sum"),
                    source_tail=("source_tail", "sum"), legacy_tail=("legacy_tail", "sum"),
                    retained_tail=("retained_tail", "sum"), continued_windows=("continued", "sum"),
                    continued_tail_windows=("tail_continued", "sum"), continued_slots=("continued_slots", "sum"),
                    continued_exec_frames=("continued_exec_frames", "sum")))
    summary.reset_index().to_csv(EVT / "context_coverage.csv", index=False)
    totals = summary.sum()
    print(f"Retained observed source tail: {totals.retained_tail}/{totals.source_tail} "
          f"({totals.retained_tail / totals.source_tail:.2%}); same-score full-window baseline: {totals.legacy_tail}",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--coverage-only", action="store_true")
    args = parser.parse_args()
    if args.coverage_only:
        audit_coverage()
    else:
        run(args.workers)
