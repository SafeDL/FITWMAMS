"""Extract frozen EVT windows into directed route slots with explicit activity."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from process_dataset.exid_ind.lanelet_graph import load_graph, recording_map
from process_dataset.shared.geometry import wrap
from process_dataset.shared.multi_topology_evt import (
    OPTIONS,
    STATE_COLUMNS,
    envelope_score,
)
from process_dataset.shared.recording_split import sha256
from process_dataset.shared.safety_envelope_risk import oriented_pair_intrusion
from tools.artifact_paths import PROJECT_ROOT, relocated_source_digest
from tools.dataset_paths import MAPPED_EXIT_WORLD, evt_directory, world_directory

FRAMES = 150
SLOTS = 9
STATE = (*STATE_COLUMNS, "lonAcceleration")
CLASSES = {"exiD": ("car", "van", "truck"), "inD": ("car", "truck_bus")}
EXPECTED = {"exiD": (157559, 2005), "inD": (79989, 2734)}
CONTEXT = ("none", "front_only", "rear_only", "both", "unknown_or_omitted")


@dataclass
class Track:
    begin: int
    state: np.ndarray
    size: np.ndarray
    kind: str
    hints: np.ndarray | None
    carriageway: np.ndarray | None
    match: tuple | None = None

    @property
    def end(self):
        return self.begin + len(self.state)

    def between(self, begin, end):
        return self.state[begin - self.begin:end - self.begin]


def read_tracks(dataset, graph, root, recording):
    index = pd.read_csv(root / f"{recording:02d}_tracksMeta.csv").set_index("trackId")
    columns = ["trackId", "frame", *STATE, *(['laneletId'] if dataset == "exiD" else [])]
    rows = pd.read_csv(root / f"{recording:02d}_tracks.csv", usecols=columns,
                       dtype={"laneletId": "string"} if dataset == "exiD" else None)
    if dataset == "exiD":
        from process_dataset.exid_ind.carriageways import carriageways
        groups = {str(identifier): group for identifier, group in carriageways(graph.spec.site).items()}
    tracks, reasons = {}, {}
    for identifier, group in rows.groupby("trackId", sort=False):
        group = group.sort_values("frame", kind="stable")
        kind = index.at[identifier, "class"]
        if kind not in (*CLASSES[dataset], "pedestrian", "bicycle"):
            reasons[identifier] = "excluded_vehicle_type"
            continue
        state = group[list(STATE)].to_numpy()
        state[:, 2] = np.deg2rad(state[:, 2])
        dims = index.loc[identifier, ["length", "width"]].to_numpy(float)
        if np.any(np.diff(group.frame) != 1) or not np.isfinite(state[:, :2]).all():
            reasons[identifier] = "invalid_track"
            continue
        hints = group.laneletId.fillna("").to_numpy(str) if "laneletId" in group else None
        roadway = np.asarray([groups.get(code, -1) for code in hints]) if hints is not None else None
        motor = kind in CLASSES[dataset]
        if motor and (not np.isfinite(state).all() or (dims <= 0).any()):
            reasons[identifier] = "invalid_motor_state_or_size"
            continue
        if motor and dataset == "inD" and np.linalg.norm(state[:, 3:5], axis=1).max() < .5:
            reasons[identifier] = "static_parked"
            motor = False
        record = Track(int(group.frame.iloc[0]), state, dims, kind, hints, roadway)
        if motor:
            record.match = graph.match(state[:, :3], hints)
        tracks[identifier] = record
    return tracks, reasons


def directed_route(graph, track, lo, hi):
    state = track.between(lo, hi)
    start = lo - track.begin
    def local_match():
        yield graph.match(state[:, :3], track.hints[start:start + len(state)] if track.hints is not None else None)

    for key in chain((track.match,), local_match()):
        if key is None:
            continue
        try:
            route = graph.route(*key)
        except ValueError:
            continue
        coords = route.to_frenet(state[:, :3])
        fits = (np.linalg.norm(route.from_frenet(*coords.T)[:, :2] - state[:, :2], axis=1) < 1.0
                ) & (np.abs(coords[:, 1]) <= 3.8) & (np.abs(coords[:, 2]) < .95
                ) & (coords[:, 0] >= -1.) & (coords[:, 0] <= route.s[-1] + 1.)
        if fits.mean() >= .97:
            return key, coords, fits
    return None, None, None


def pair_data(ego, tracks, candidates, radius, dataset, reasons):
    """Compute pair traces once per focal track, using the frozen envelope."""
    pairs = []
    for identifier in candidates:
        other = tracks[identifier]
        lo, hi = max(ego.begin, other.begin), min(ego.end, other.end)
        if lo >= hi:
            continue
        own, rival = ego.between(lo, hi), other.between(lo, hi)
        d2 = np.square(own[:, :2] - rival[:, :2]).sum(axis=1)
        if dataset == "exiD" and other.carriageway is not None:
            a = ego.carriageway[lo - ego.begin:hi - ego.begin]
            b = other.carriageway[lo - other.begin:hi - other.begin]
            divided = (a >= 0) & (b >= 0) & (a != b) & (np.cos(own[:, 2] - rival[:, 2]) < -.5)
            d2[divided] = np.inf
        if (d2 > radius**2).all():
            continue
        risk = np.zeros(hi - lo) if identifier in reasons else oriented_pair_intrusion(
            own[:, :5], ego.size, rival[:, :5], other.size, options=OPTIONS)
        risk[~np.isfinite(d2)] = 0.
        pairs.append((identifier, lo, hi, d2, risk))
    return pairs


def in_context(ego, lane, ids, dataset, omitted):
    if omitted:
        return "unknown_or_omitted"
    forward = np.array([np.cos(ego[2]), np.sin(ego[2])])
    normal = np.array([-forward[1], forward[0]])
    near = []
    for identifier, actor, route, active in ids:
        if not active:
            continue
        delta = actor[:2] - ego[:2]
        if (abs(delta @ normal) < 2.35 and abs(wrap(actor[2] - ego[2])) < .45
                and (dataset != "exiD" or lane in route[0])):
            near.append(delta @ forward)
    return CONTEXT[int(any(x > 0. for x in near)) + 2 * int(any(x <= 0. for x in near))]


def vru_context(graph, ego, vru_tracks, begin, end, radius):
    if ego is None or begin < ego.begin or end > ego.end:
        return False
    own = ego.between(begin, end)
    in_conflict = shapely.intersects_xy(graph.conflict_area, own[:, 0], own[:, 1])
    for other in vru_tracks:
        lo, hi = max(begin, other.begin), min(end, other.end)
        if hi <= lo:
            continue
        xy = other.between(lo, hi)[:, :2]
        close = np.square(own[lo - begin:hi - begin, :2] - xy).sum(axis=1) <= radius ** 2
        simultaneous = in_conflict[lo - begin:hi - begin]
        if close.any() or (simultaneous.any() and shapely.intersects_xy(
                graph.conflict_area, xy[simultaneous, 0], xy[simultaneous, 1]).any()):
            return True
    return False


def route_string(key):
    lanes, changes = key
    return " ".join(map(str, lanes)) + ":" + " ".join(map(str, changes))


def decode_route(route):
    lanes, change = route.split(":")
    return tuple(map(int, lanes.split())), tuple(map(int, change.split()))


def extract(dataset, root, source, output, assignment, number, *, threshold, radius, revised_geometry):
    item = assignment[str(number)]
    graph = load_graph(recording_map(dataset, item["site"], number, raw=root, revised_geometry=revised_geometry))
    windows = pd.read_csv(source / f"{number:02d}.csv")
    if not (windows.recording_id.eq(number).all() and windows.site_id.eq(item["site"]).all()):
        raise ValueError(f"Wrong source window population for recording {number}")
    path = output / "recordings" / f"{number:02d}.npz"
    audit_path = output / "recordings" / f"{number:02d}.csv"
    if path.is_file() and audit_path.is_file():
        return number, len(windows), "cached"
    tracks, rejected = read_tracks(dataset, graph, root / "data", number)
    vru_tracks = [track for track in tracks.values() if track.kind in {"pedestrian", "bicycle"}]
    keys = np.array([identifier for identifier, track in tracks.items() if track.kind in CLASSES[dataset]])
    intervals = np.array([(tracks[i].begin, tracks[i].end) for i in keys])
    lower = np.array([tracks[i].state[:, :2].min(axis=0) for i in keys])
    upper = np.array([tracks[i].state[:, :2].max(axis=0) for i in keys])
    vehicle_class = {kind: idx for idx, kind in enumerate(CLASSES[dataset])}
    data_rows, states, coordinates, dimensions, activity, classes, routes, actors = ([] for _ in range(8))
    for identifier, group in windows.groupby("ego_id", sort=False):
        ego = tracks.get(identifier)
        if ego is not None and identifier not in rejected:
            eligible = ((keys != identifier) & (intervals[:, 0] < ego.end) & (intervals[:, 1] > ego.begin)
                        & np.all(lower <= ego.state[:, :2].max(axis=0) + radius, axis=1)
                        & np.all(upper >= ego.state[:, :2].min(axis=0) - radius, axis=1))
            pairs = pair_data(ego, tracks, keys[eligible], radius, dataset, rejected)
        else:
            pairs = []
        for row in group.itertuples(index=False):
            begin, end = int(row.frame), int(row.frame) + FRAMES
            audit = row._asdict()
            audit.update(split=item["split"], variant=item["variant"], tail=bool(row.event_risk > threshold),
                         slot_index=-1, slot_count=0, retained_peak=False, slot_risk=0.,
                         slot_reason="", peak_reason="", vru_omitted_context=dataset == "inD" and
                         vru_context(graph, ego, vru_tracks, begin, end, radius),
                         neighbor_context="unknown_or_omitted", omitted_count=0)
            data_rows.append(audit)
            if ego is None or identifier in rejected:
                audit["slot_reason"] = rejected.get(identifier, "missing_focal_track")
                continue
            if begin < ego.begin or end > ego.end:
                audit["slot_reason"] = "focal_track_does_not_cover_window"
                continue
            route, coord, _ = directed_route(graph, ego, begin, end)
            if route is None:
                audit["slot_reason"] = "focal_route_unreachable"
                continue
            chosen = [(identifier, begin, end, route, coord)]
            ranked = []
            for other_id, lo, hi, d2, risk in pairs:
                first, stop = max(begin, lo), min(end, hi)
                if first >= stop:
                    continue
                ix = slice(first - lo, stop - lo)
                if d2[ix].min() > radius**2:
                    continue
                hits = risk[ix]
                pivot = first + int(np.lexsort((-d2[ix], hits))[-1])
                if other_id == row.peak_neighbor_id:
                    pivot = row.peak_frame
                ranked.append((other_id != row.peak_neighbor_id, -hits.max(), d2[ix].min(),
                               other_id, first, stop, pivot, hits))
            traces = []
            rank = sorted(ranked, key=lambda pair: pair[:4])
            for _, _, _, other_id, first, stop, pivot, hits in rank:
                other = tracks[other_id]
                reason = rejected.get(other_id, "")
                if not reason and not first <= pivot < stop:
                    reason = "peak_outside_active_support"
                if not reason and dataset == "exiD":
                    a = ego.between(pivot, pivot + 1)[0, 2]
                    b = other.between(pivot, pivot + 1)[0, 2]
                    if abs(wrap(a - b)) > np.pi / 2:
                        reason = "opposing_heading"
                if not reason and len(chosen) >= SLOTS:
                    reason = "slot_capacity"
                if not reason and stop - first < 10:
                    reason = "insufficient_active_frames"
                if not reason:
                    key, coordinates_i, valid = directed_route(graph, other, first, stop)
                    if key is None or not valid[pivot - first]:
                        reason = "neighbor_route_unreachable"
                if reason:
                    audit["omitted_count"] += 1
                    if other_id == row.peak_neighbor_id:
                        audit["peak_reason"] = reason
                    continue
                chosen.append((other_id, first, stop, key, coordinates_i))
                trace = np.zeros(FRAMES, np.float32)
                trace[first - begin:stop - begin] = hits
                traces.append(trace)
            represented = {slot[0] for slot in chosen[1:]}
            audit["retained_peak"] = row.peak_neighbor_id in represented
            if not audit["retained_peak"] and not audit["peak_reason"]:
                audit["peak_reason"] = rejected.get(row.peak_neighbor_id, "peak_outside_directed_context")
                audit["omitted_count"] += 1
            audit["slot_risk"] = envelope_score(np.stack(traces)) if traces else 0.
            audit["slot_count"] = len(chosen)
            audit["slot_index"] = len(states)
            audit["slot_reason"] = "retained" if audit["retained_peak"] else "peak_omitted"
            observations = [(i, tracks[i].between(lo, lo + 1)[0], key, lo == begin)
                            for i, lo, hi, key, _ in chosen[1:]]
            lane = graph.route(*route).lane(coord[0, 0])
            audit["neighbor_context"] = in_context(ego.between(begin, begin + 1)[0], lane, observations, dataset,
                                                      audit["omitted_count"] > 0 or not all(x[-1] for x in observations)
                                                      or audit["vru_omitted_context"])
            rect = np.zeros((SLOTS, FRAMES, len(STATE)), np.float32)
            frenet = np.zeros((SLOTS, FRAMES, 3), np.float32)
            dims = np.zeros((SLOTS, 2), np.float32)
            occupancy = np.full((SLOTS, 2), -1, np.int16)
            kind = np.full(SLOTS, -1, np.int8)
            track_ids = np.full(SLOTS, -1, np.int32)
            keys_for_scene = []
            for k, (i, lo, hi, key, coord_i) in enumerate(chosen):
                other = tracks[i]
                rect[k, lo - begin:hi - begin] = other.between(lo, hi)
                frenet[k, lo - begin:hi - begin] = coord_i
                dims[k], occupancy[k], kind[k], track_ids[k] = other.size, (lo - begin, hi - begin - 1), vehicle_class[other.kind], i
                keys_for_scene.append(route_string(key))
            states.append(rect)
            coordinates.append(frenet)
            dimensions.append(dims)
            activity.append(occupancy)
            classes.append(kind)
            routes.append(keys_for_scene + [""] * (SLOTS - len(keys_for_scene)))
            actors.append(track_ids)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, state=np.asarray(states), frenet=np.asarray(coordinates), size=np.asarray(dimensions),
                        activity=np.asarray(activity), classes=np.asarray(classes), routes=np.asarray(routes), actors=np.asarray(actors))
    tmp.replace(path)
    pd.DataFrame(data_rows).to_csv(audit_path.with_suffix(".part.csv"), index=False)
    audit_path.with_suffix(".part.csv").replace(audit_path)
    return number, len(windows), "extracted"


def run(dataset, run_name, workers, limit=None):
    root = PROJECT_ROOT / "natural_dataset" / dataset
    results = evt_directory(dataset)
    run = world_directory(dataset, run_name)
    split = run / "recording_split.json"
    split_protocol = json.loads(split.read_text())
    assignment = split_protocol["recordings"]
    evt = results / "evt_population.json"
    threshold = json.loads(evt.read_text())["u"]
    source = results / "execution"
    output = run / "slots"
    (output / "recordings").mkdir(parents=True, exist_ok=True)
    protocol = {
        "recording_split_sha256": sha256(split), "population_evt_sha256": sha256(evt),
        "slot_code_sha256": sha256(Path(__file__)),
        "lanelet_graph_code_sha256": sha256(Path(__file__).with_name("lanelet_graph.py")),
        "threshold": threshold, "slots": SLOTS, "samples_per_window": FRAMES,
        "risk_window_sha256": {n: sha256(source / f"{int(n):02d}.csv") for n in assignment},
    }
    manifest = output / "inputs.json"
    jobs = list(sorted(map(int, assignment)))
    if limit is not None:
        jobs = jobs[:limit]
    if manifest.is_file():
        frozen = json.loads(manifest.read_bytes())
        source_keys = ("slot_code_sha256", "lanelet_graph_code_sha256")
        inputs = {key: value for key, value in frozen.items() if key not in source_keys}
        if inputs != {key: value for key, value in protocol.items() if key not in source_keys}:
            raise ValueError(f"Existing slot cache has different recording or EVT inputs: {output}")
        source_paths = (Path(__file__), Path(__file__).with_name("lanelet_graph.py"))
        code_matches = all(
            relocated_source_digest(path, frozen[key]) == protocol[key]
            for key, path in zip(source_keys, source_paths, strict=True)
        )
        if not code_matches:
            complete = (output / "windows.csv").is_file() and (output / "coverage.json").is_file()
            complete &= all(
                (output / "recordings" / f"{int(number):02d}{suffix}").is_file()
                for number in assignment for suffix in (".csv", ".npz")
            )
            if not complete:
                raise ValueError(f"Incomplete cache needs its original slot and map code: {output}")
            print((output / "coverage.json").read_text(), end="")
            return
    else:
        manifest.write_text(json.dumps(protocol, indent=2) + "\n")
    task = partial(extract, dataset, root, source, output, assignment, threshold=threshold,
                   radius=60. if dataset == "exiD" else 30.,
                   revised_geometry=split_protocol.get("revised_geometry", False))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(task, jobs):
            print(*result, flush=True)
    rows = pd.concat([pd.read_csv(output / "recordings" / f"{n:02d}.csv") for n in jobs], ignore_index=True)
    if limit is not None:
        return
    tail = rows.loc[rows["tail"]]
    if (len(rows), len(tail)) != EXPECTED[dataset]:
        raise ValueError(f"Unexpected frozen population counts {(len(rows), len(tail))}")
    represented = tail["retained_peak"] & tail.slot_risk.gt(threshold)
    report = {
        "source_windows": len(rows), "source_tail_windows": len(tail),
        "tail_peak_retained": int(tail["retained_peak"].sum()),
        "tail_risk_and_peak_retained": int(represented.sum()),
        "tail_retention_rate": float(represented.mean()),
        "tail_focal_slot_reason": dict(Counter(tail.slot_reason)),
        "tail_peak_omission_reason": dict(Counter(tail.loc[~tail.retained_peak, "peak_reason"].fillna("focal_omitted"))),
        "tail_vru_context_windows": int(tail.vru_omitted_context.sum()),
        "vru_context_windows": int(rows.vru_omitted_context.sum()),
        "test_recordings": len(rows.loc[rows.split.eq("test"), "recording_id"].unique()),
    }
    rows.to_csv(output / "windows.csv", index=False)
    (output / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main(dataset=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if dataset is None:
        parser.add_argument("dataset", choices=("exiD", "inD"))
    parser.add_argument("--run", default=MAPPED_EXIT_WORLD)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    dataset = dataset or args.dataset
    if Path(args.run).name != args.run or args.run in {".", ".."}:
        parser.error("--run must be a single experiment directory name")
    run(dataset, args.run, args.workers, args.limit)


if __name__ == "__main__":
    main()
