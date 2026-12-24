"""Trace recorded-group allocation, history availability and pre-interaction support."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ads.comparison.protocol import TABLES
from normalizing_flow.rounD.conditions import HISTORY, recording
from process_dataset.shared.contact_time import distance, ttc
from process_dataset.shared.source_ranking import folder, groups, measure

WORLD = Path("results/hierarchical_world_model")
DOMAINS = ("exiD", "rounD")
FEATURES = ("speed", "acceleration", "gap", "time_to_contact", "heading_rate")


def context(states, active, sizes):
    """Fixed 0.2 s visible prefix. Layout is time, actor, (x, y, yaw, vx, vy)."""
    assert len(states) == 6 and active[:, 0].all()
    ego = states[:, 0]
    v = np.linalg.norm(ego[:, 3:5], axis=-1)
    rate = (
        np.arctan2(np.sin(ego[-1, 2] - ego[0, 2]), np.cos(ego[-1, 2] - ego[0, 2])) / 0.2
    )
    row = dict(
        speed=v[0],
        acceleration=(v[-1] - v[0]) / 0.2,
        heading_rate=rate,
        maneuver="left" if rate > 0.05 else "right" if rate < -0.05 else "through",
    )
    idx = np.flatnonzero(active[0, 1:]) + 1
    if not len(idx):
        return dict(row, gap=np.nan, time_to_contact=np.nan, role="no_visible")
    other = states[0, idx]
    d = distance(ego[0], other, sizes[0], sizes[idx])
    times = ttc(ego[0], other, sizes[0], sizes[idx])
    nearest = other[np.argmin(d)]
    offset = nearest[:2] - ego[0, :2]
    c, s = np.cos(ego[0, 2]), np.sin(ego[0, 2])
    x, y = offset @ np.array([[c, -s], [s, c]])
    role = "lateral" if abs(y) > 2 else "front" if x >= 0 else "rear"
    return dict(row, gap=d.min(), time_to_contact=times.min(), role=role)


def samples(domain, rid, part):
    if domain == "rounD":
        states, _, dims, _, visible, _ = recording(rid)
    else:
        with np.load(WORLD / domain / "slots/recordings" / f"{rid:02d}.npz") as z:
            states, dims, activity, actors = (
                z[k] for k in ("state", "size", "activity", "actors")
            )
    for r in part.itertuples():
        if domain == "rounD":
            k, n = r.recording_index, r.slots + 1
            state = states[k, :n, HISTORY : HISTORY + 150, :5]
            mask = visible[k, :n, HISTORY : HISTORY + 150].astype(bool)
            ids = list(map(int, r.track_ids.split()))
            key = r.event_id
            kind = str(r.topology)
        else:
            k, n = r.slot_index, r.slot_count
            state = states[k, :n, :, :5]
            lo, hi = activity[k, :n].T
            mask = (lo[:, None] <= np.arange(150)) & (np.arange(150) <= hi[:, None])
            ids = actors[k, :n].tolist()
            key = f"{rid}-{r.ego_id}-{r.frame}"
            kind = r.interaction
        assert ids[0] == r.ego_id and len(ids) == n
        yield r, key, ids, kind, state, mask, dims[k, :n]


def extract(job):
    domain, rid, part = job
    start = perf_counter()
    meta = pd.read_csv(
        Path("natural_dataset") / domain / "data" / f"{rid:02d}_tracksMeta.csv"
    ).set_index("trackId")
    assert (meta.finalFrame - meta.initialFrame + 1 == meta.numFrames).all()
    begin = meta.initialFrame.to_dict()
    end = meta.finalFrame.to_dict()
    rows = []
    for r, key, ids, kind, state, mask, dims in samples(domain, rid, part):
        history = [begin[j] <= r.frame - 25 and r.frame <= end[j] for j in ids]
        row = dict(
            recording_id=rid,
            window=key,
            frame=r.frame,
            split=r.split,
            tail=r.tail,
            actors=" ".join(map(str, ids)),
            source_maneuver=kind,
            pair=history[0] and any(history[1:]),
            all_actors=all(history),
            risk=r.event_risk,
        )
        if r.split != "test":
            row.update(context(state[:, :6].transpose(1, 0, 2), mask[:, :6].T, dims))
        if r.split == "val":
            z = measure(state, mask, dims)
            row.update(
                distance=z["distance"], jiao=z["jiao"], overlap=z["current_overlap"]
            )
        rows.append(row)
    return rows, perf_counter() - start


def source(domain):
    if domain == "rounD":
        return pd.read_csv("results/evt/rounD/events.csv").query("slots>0")
    return pd.read_csv(WORLD / domain / "slots/windows.csv").query(
        "slot_index>=0 and slot_count>1"
    )


def verify(domain, rows):
    path = (
        Path("results/diffusion/exiD/assets.json")
        if domain == "exiD"
        else WORLD / domain / "world_assets/reference_diffusion.json"
    )
    fit = json.loads(path.read_text())
    for s in ("train", "val"):
        x = rows[rows.split == s]
        assert (
            set(x.recording_id) == set(fit[s + "_recordings"])
            and len(x) == fit[s + "_windows"]
        )
    assert rows.groupby("recording_id").split.nunique().eq(1).all()
    raw = {
        int(p.name.split("_")[0]): int(pd.read_csv(p).locationId.item())
        for p in (Path("natural_dataset") / domain / "data").glob("*_recordingMeta.csv")
    }
    extra = set(raw) - set(rows.recording_id)
    assert not extra or (
        domain == "rounD"
        and {raw[r] for r in extra}.isdisjoint({raw[r] for r in rows.recording_id})
    )
    return extra


def inventory(domain, rows, seconds):
    test = rows[rows.split == "test"].set_index("window")
    roster = pd.read_csv(folder(domain) / "candidates.csv").set_index("window")
    assert set(test.index) == set(roster.index)
    joined = test.join(roster.group.rename("old"))
    assert (
        joined.groupby("old").group.nunique().max()
        == joined.groupby("group").old.nunique().max()
        == 1
    )
    result = []
    for (s, rid), x in rows.groupby(["split", "recording_id"]):
        tail = x[x["tail"]]
        result.append(
            dict(
                domain=domain,
                split=s,
                recording_id=rid,
                windows=len(x),
                groups=x.group.nunique(),
                pair_windows=x.pair.sum(),
                pair_groups=x[x.pair].group.nunique(),
                tail_windows=len(tail),
                tail_groups=tail.group.nunique(),
                tail_pair_windows=tail.pair.sum(),
                tail_pair_groups=tail[tail.pair].group.nunique(),
                tail_all_groups=tail[tail.all_actors].group.nunique(),
                excluded={
                    "train": "reference_fit",
                    "val": "reference_selection",
                    "test": "fixed_regression",
                }[s],
                independent_groups=0,
                worker_s=seconds[rid],
            )
        )
    return pd.DataFrame(result)


def main():
    all_rows = []
    for domain in DOMAINS:
        t = source(domain)
        extra = verify(domain, t)
        tasks = [(domain, int(k), v) for k, v in t.groupby("recording_id")]
        data = []
        seconds = {}
        with ProcessPoolExecutor(6) as pool:
            for (d, rid, _), (rows, elapsed) in zip(
                tasks, pool.map(extract, tasks), strict=True
            ):
                data.extend(rows)
                seconds[rid] = elapsed
                if rid % 10 == 0:
                    print(d, rid, len(data), flush=True)
        frame = pd.DataFrame(data)
        assert frame.window.is_unique and len(t) == len(frame)
        frame["group"] = groups(frame)
        counts = inventory(domain, frame, seconds)
        print(
            domain, extra, counts.groupby("split").sum(numeric_only=True).T, flush=True
        )
        for rid in sorted(extra):
            counts.loc[len(counts)] = dict(
                domain=domain,
                recording_id=rid,
                split="out_of_map",
                excluded="different_site",
                independent_groups=0,
            )
        all_rows.append(counts)
        frame.to_csv(folder(domain) / "history.csv.gz", index=False)
    pd.concat(all_rows).to_csv(TABLES / "recorded_support.csv", index=False)


if __name__ == "__main__":
    main()
