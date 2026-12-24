"""Source-only physical-event census for the frozen short-horizon evaluation."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from process_dataset.highD.lane_utils import parse_lane_markings
from process_dataset.highD.preprocess import prepare_recording
from process_dataset.shared.io_utils import load_config, resolve_data_path
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT as ROOT
from tools.artifact_paths import resolve_artifact_path

from ...stochastic_drivers.raw_data import canonical_lateral, recording_splits

OUT = ROOT / "results/hierarchical_world_model/highD/evidence/interaction/behavior_validation"
SEED, DT, STEPS = 20261113, .04, 149
CLASSES = ("free", "following_deceleration", "following_acceleration",
           "neighbor_cut_in", "own_lane_change", "corridor_release")
RULES = {
    "history_frames": 25, "minimum_future_frames": 26,
    "leader_acceleration_threshold_mps2": .3,
    "leader_acceleration_sustain_frames": 3,
    "lateral_speed_threshold_mps": .15,
    "own_departure_m": .25, "own_history_displacement_m": .1,
    "free_front_visibility_m": 120, "dynamic_episode_separation_frames": 75,
    "selection": "dynamic classes first; seeded cross-class priority; urgency round-robin; one vehicle per cohort",
    "action_label": "highD supplied Cartesian acceleration projected at current velocity; no added smoothing",
    "valid_speed_mps": [5, 60], "horizons_s": [1, 3, 5.96],
    "neighbors": "all same-direction vehicles observed anywhere in the event window; no seven-actor cap",
}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def identity_rank(*parts):
    return int(hashlib.sha256(": ".join(map(str, (SEED, *parts))).encode()).hexdigest()[:15], 16)


def load_arrays(path):
    with np.load(resolve_artifact_path(path), allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def load_recording(recording_id):
    path = ROOT / "process_dataset/highD/config.yaml"
    cfg = load_config(path)
    raw = resolve_data_path(cfg["paths"]["raw_dir"], path)
    rec = prepare_recording(raw, recording_id, cfg)
    geometry = parse_lane_markings(rec.recording_meta)
    canonical_lateral(rec, geometry)
    return rec, geometry, raw


def state_array(track):
    return track[["x", "y", "xVelocity", "yVelocity", "xAcceleration", "yAcceleration"]].to_numpy(np.float32)


def episode_first(mask):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return indices
    return indices[np.r_[True, np.diff(indices) > RULES["dynamic_episode_separation_frames"]]]


def census_recording(job):
    split, rid = job
    rec, geometry, raw = load_recording(rid)
    tracks = {int(v): rec.get_vehicle_track(v) for v in rec.vehicle_ids()}
    rows, excluded = [], []
    for vid, track in tracks.items():
        frames = track.index.to_numpy(int)
        n = len(frames)
        meta = rec.tracks_meta.loc[vid]
        if n < 51:
            excluded.append({"split": split, "recording": rid, "vehicle": vid, "reason": "less_than_1s_prefix_and_1s_future"})
            continue
        states = state_array(track)
        speed = np.linalg.norm(states[:, 2:4], axis=-1)
        valid = ~track._abnormal.to_numpy() & (speed > 5) & (speed < 60)
        # A full contiguous prefix and at least one second of source future are
        # source-quality criteria, independent of every model realization.
        eligible = np.zeros(n, bool)
        for k in range(24, n - 25):
            eligible[k] = valid[k-24:k+27].all() and (np.diff(frames[k-24:k+27]) == 1).all()
        lead = track.precedingId.to_numpy(int)
        leader_a = np.full(n, np.nan)
        gap, closing = np.full(n, np.nan), np.full(n, np.nan)
        for leader in np.unique(lead[lead > 0]):
            other = tracks[leader].reindex(frames)
            s = state_array(other)
            mask = lead == leader
            ov = np.linalg.norm(s[:, 2:4], axis=-1)
            leader_a[mask] = np.sum(s[mask, 2:4] * s[mask, 4:6], -1) / np.maximum(ov[mask], .5)
            gap[mask] = s[mask, 0] - states[mask, 0] - .5 * (float(meta.width) + float(rec.tracks_meta.loc[leader, "width"]))
            closing[mask] = speed[mask] - ov[mask]
        candidates = {c: [] for c in CLASSES}
        # The anchor is the first frame at which a sustained leader stimulus is
        # observable. No condition on the follower's response is imposed.
        for cls, sign in ((CLASSES[1], -1), (CLASSES[2], 1)):
            condition = sign * leader_a >= .3
            sustained = np.zeros(n, bool)
            sustained[2:] = condition[2:] & condition[1:-1] & condition[:-2]
            candidates[cls] = episode_first(sustained & eligible & (lead == np.roll(lead, 2)) & (lead > 0))
        vy, y = states[:, 3], states[:, 1]
        direction = int(meta.drivingDirection)
        centers = np.sort([geometry["lanes"][i]["center"] for i in geometry[f"direction_{direction}_lanes"]])
        own = np.zeros(n, bool)
        for k in np.flatnonzero(eligible):
            sign = np.sign(vy[k])
            source = centers[np.argmin(abs(centers-y[k-24]))]
            own[k] = (sign != 0 and (vy[k-4:k+1] * sign > .15).all()
                      and (y[k]-y[k-24])*sign > .1
                      and .25 < (y[k]-source)*sign < 4.5)
        candidates[CLASSES[4]] = episode_first(own)
        for k in np.flatnonzero(eligible & (lead != np.roll(lead, 1))):
            for cls, other_id, entering in ((CLASSES[3], lead[k], True), (CLASSES[5], lead[k-1], False)):
                if other_id <= 0:
                    continue
                other = tracks[other_id]
                # Both frames must be visible: disappearance at the camera edge
                # does not constitute a physical release or cut-in.
                if frames[k] not in other.index or frames[k-1] not in other.index:
                    continue
                now = other.loc[frames[k]]
                lateral = float(now.y - y[k])
                moving_toward = lateral * float(now.yVelocity - vy[k]) < 0
                if abs(float(now.yVelocity)) > .15 and moving_toward == entering:
                    candidates[cls].append(int(k))
        # Fixed source anchor; free-flow selection never searches for a good
        # model result or shifts a window to complete a maneuver.
        k = 24
        if eligible[k] and (lead[k] == 0 or gap[k] >= 120) and track.frontSightDistance.iloc[k] >= 120 and abs(vy[k]) < .15:
            candidates[CLASSES[0]] = [k]
        for cls, indices in candidates.items():
            for k in indices:
                frame = int(frames[k])
                future = 1
                while k+future < n and future <= STEPS and valid[k+future] and frames[k+future] == frame+future:
                    future += 1
                rows.append({"event_id": f"real_{rid:02d}_{vid:06d}_{frame:06d}_{cls}",
                             "split": split, "recording": rid, "vehicle": vid,
                             "frame": frame, "class": cls, "direction": direction,
                             "history_frames": 25, "future_steps": min(future-1, STEPS),
                             "speed_mps": float(speed[k]), "gap_m": float(gap[k]) if np.isfinite(gap[k]) else None,
                             "closing_mps": float(closing[k]) if np.isfinite(closing[k]) else None,
                             "headway_s": float(gap[k]/speed[k]) if np.isfinite(gap[k]) else None,
                             "rank": identity_rank(rid, vid, frame, cls),
                             "source_leader": int(lead[k]), "vehicle_class": str(meta["class"])})
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {str((raw / f"{rid:02d}_{suffix}.csv").relative_to(ROOT)): sha256(raw / f"{rid:02d}_{suffix}.csv")
              for suffix in ("tracks", "tracksMeta", "recordingMeta")}
    return rows, excluded, hashes


def pack_event(rec, geometry, event):
    first, last = int(event.frame)-24, int(event.frame)+int(event.future_steps)
    frames = np.arange(first, last+1)
    ids = []
    for vid in rec.vehicle_ids():
        meta = rec.tracks_meta.loc[vid]
        if int(meta.drivingDirection) == event.direction and int(meta.initialFrame) <= last and int(meta.finalFrame) >= first:
            ids.append(int(vid))
    ids = [int(event.vehicle)] + [v for v in ids if v != event.vehicle]
    states = np.zeros((len(frames), len(ids)+1, 6), np.float32)
    valid = np.zeros(states.shape[:-1], bool)
    dims = np.ones((len(ids)+1, 2), np.float32)
    for j, vid in enumerate(ids, 1):
        t = rec.get_vehicle_track(vid).reindex(frames)
        s = state_array(t)
        good = np.isfinite(s).all(-1) & t._abnormal.eq(False).to_numpy()
        states[good, j] = s[good]
        valid[:, j] = good
        dims[j] = rec.tracks_meta.loc[vid, ["width", "height"]].to_numpy(float)
    lanes = [geometry["lanes"][i] for i in geometry[f"direction_{event.direction}_lanes"]]
    lanes.sort(key=lambda x: x["center"])
    maps = np.zeros((len(lanes), 2, 6), np.float32)
    maps[..., 0] = [-10000, 10000]
    maps[..., 1] = np.array([x["center"] for x in lanes])[:, None]
    maps[..., 2] = 1
    maps[..., 4] = np.array([x["width"] for x in lanes])[:, None]
    # Relative x avoids loss of precision while retaining every physical actor.
    origin = states[24, 1, 0]
    states[..., 0] -= origin
    states[~valid] = 0
    return dict(states=states, valid=valid, dimensions=dims, frames=frames,
                vehicle_ids=np.r_[-1, ids], map_polylines=maps,
                map_polyline_valid=np.ones(maps.shape[:-1], bool))


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    splits = recording_splits()
    jobs = [(s, r) for s in ("val", "test") for r in splits[s]]
    rows, exclusions, hashes = [], [], {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for job, result in zip(jobs, pool.map(census_recording, jobs), strict=True):
            events, excluded, sources = result
            rows.extend(events)
            exclusions.extend(excluded)
            hashes.update(sources)
            print("census", job, len(events), flush=True)
    candidates = pd.DataFrame(rows)
    # Training-derived urgency cutpoints use the existing screened source cache.
    thw, closure = [], []
    for rid in splits["train"]:
        path = ROOT / f"natural_dataset/highD/prepared/driver_behavior/interaction_response/recordings/{rid:02d}.npz"
        with np.load(path) as z:
            g, v, lv = z["gap"], z["speed"], z["leader_speed"]
            mask = (g > 0) & (g < 150)
            thw.extend((g[mask] / v[mask]).tolist())
            closure.extend((v[mask] - lv[mask]).tolist())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    cut = np.quantile(thw, [1/3, 2/3]).tolist()
    closing_cut = np.quantile(closure, [1/3, 2/3]).tolist()
    candidates["urgency"] = ["free" if pd.isna(x) else ("short", "middle", "long")[int(np.searchsorted(cut, x))] for x in candidates.headway_s]
    candidates["closing_stratum"] = ["none" if pd.isna(x) else str(int(np.searchsorted(closing_cut, x))) for x in candidates.closing_mps]
    selected = []
    for split in ("val", "test"):
        used = set()
        classes = sorted(CLASSES[1:], key=lambda c: identity_rank(split, c)) + [CLASSES[0]]
        for rid in splits[split]:
            for cls in classes:
                group = candidates[(candidates.split == split) & (candidates.recording == rid) & (candidates["class"] == cls)]
                queues = [g.sort_values("rank").to_dict("records") for _, g in group.groupby(["urgency", "closing_stratum"], sort=True)]
                count = 0
                while any(queues) and count < 5:
                    for q in queues:
                        if not q or count == 5:
                            continue
                        r = q.pop(0)
                        key = (rid, r["vehicle"])
                        if key not in used:
                            used.add(key)
                            selected.append(r)
                            count += 1
        if split == "val":
            v = pd.DataFrame([r for r in selected if r["split"] == "val"])
            # Two per class, with recording diversity, only for interface QA.
            keep = []
            for cls in CLASSES:
                g = v[v["class"] == cls].sort_values("rank")
                firsts = g.drop_duplicates("recording").head(2)
                keep.extend(firsts.event_id)
            selected = [r for r in selected if r["split"] != "val" or r["event_id"] in keep]
    cohort = pd.DataFrame(selected).sort_values(["split", "recording", "class", "rank"])
    candidates["selected"] = candidates.event_id.isin(cohort.event_id)
    candidates["selection_status"] = np.where(candidates.selected, "selected", "quota_or_vehicle_conflict")
    candidates.to_csv(OUT / "candidate_events.csv", index=False)
    pd.DataFrame(exclusions).to_csv(OUT / "source_exclusions.csv", index=False)
    for rid, events in cohort.groupby("recording"):
        rec, geom, _ = load_recording(int(rid))
        for event in events.itertuples(index=False):
            path = OUT / "sources" / (event.event_id + ".npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **pack_event(rec, geom, event))
        print("packed", rid, len(events), flush=True)
    cohort.to_csv(OUT / "cohort.csv", index=False)
    candidates.groupby(["split", "recording", "class"]).agg(candidates=("event_id", "size"), vehicles=("vehicle", "nunique"), selected=("selected", "sum")).reset_index().to_csv(OUT / "coverage.csv", index=False)
    save_json(OUT / "source_identity.json", hashes)
    save_json(OUT / "selection_protocol.json", {"seed": SEED, "rules": RULES, "splits": splits,
              "train_thw_terciles_s": cut, "train_closing_terciles_mps": closing_cut,
              "cohort_sha256": sha256(OUT / "cohort.csv"), "source_future_is_labels_only": True})
