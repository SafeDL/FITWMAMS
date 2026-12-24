"""Common-window Test rankings. No ADS outcomes enter the group or representative selection."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from functools import lru_cache
import numpy as np
import pandas as pd
import shapely

from ads.comparison.protocol import seed, sha256
from ads.common.new_ads_cases import freeze
from process_dataset.shared.contact_time import axes, distance, ttc
from process_dataset.shared.geometry import corners
from process_dataset.shared.safety_envelope_risk import (
    oriented_pair_intrusion,
    smoothmax_axis,
)
from process_dataset.shared.multi_topology_evt import OPTIONS, envelope_score

ROOT = Path("results/evt")
ORDER = {
    "random": True,
    "front": True,
    "distance": True,
    "jiao": True,
    "peak": False,
    "sei": False,
}


def folder(d):
    return ROOT / d / "source_ranking"


def groups(df):
    # Same fixed-seed overlap rule as highD.event_bank; allow all represented curved slots.
    ids = {}
    num = 0
    for _, part in df.groupby("recording_id"):
        active = []
        for row in part.sort_values(["frame", "window"]).itertuples():
            start = row.frame
            actors = set(map(int, row.actors.split()))
            active = [item for item in active if item[0] + 150 > start]
            matches = []
            for _, other, key in active:
                shared = len(actors & other)
                ratio = shared / min(len(other), len(actors))
                if shared >= 2 and ratio >= 0.5:
                    matches.append((ratio, shared, -key))
            if matches:
                key = -max(matches)[2]
            else:
                key = num
                num += 1
                active.append((start, actors, key))
            ids[row.window] = key
    return df.window.map(ids)


@lru_cache(None)
def zones(graph):
    parts = [p for p in shapely.get_parts(graph.conflict_area) if not p.is_empty]
    if not parts and hasattr(graph, "lanes"):
        # Map-only fallback for ramp merges: common segment at the start of a multi-inlet lane.
        for key in graph.lanes:
            if graph.graph.in_degree(key) > 1:
                lane = graph.lanes[key]
                parts.append(
                    lane.polygon.intersection(
                        shapely.Point(lane.path.points[0]).buffer(7)
                    )
                )
        # Parallel ramp tapers have a lateral connection, no multi-inlet node.
        # Clip a 7 m radius at the terminal merge / initial diverge to the through lane.
        for a, b in graph.lateral.edges:
            ramp, through = graph.lanes[a], graph.lanes[b]
            if through.role != "through" or ramp.role not in ("onramp", "offramp"):
                continue
            tip = ramp.center[-1 if ramp.role == "onramp" else 0]
            parts.append(through.polygon.intersection(shapely.Point(tip).buffer(7)))
    return tuple(p for p in parts if not p.is_empty)


def pet(state, valid, size, areas):
    common = False
    simultaneous = False
    truncated = False
    missing = False
    best = np.inf
    for area in areas:
        x, y = state[:, :, :2].transpose(2, 0, 1)
        a, b, c, d = area.bounds
        radius = np.hypot(*size.T)[:, None] / 2
        test = (
            valid
            & (x >= a - radius)
            & (x <= c + radius)
            & (y >= b - radius)
            & (y <= d + radius)
        )
        if not test[0].any() or not test[1:].any():
            continue
        i, t = np.where(test)
        hits = np.zeros_like(test)
        hits[i, t] = shapely.intersects(
            area, shapely.polygons(corners(state[i, t, :3], size[i]))
        )
        for j in np.flatnonzero(hits[1:].any(1)) + 1:
            if not hits[0].any():
                continue
            common = True
            one, two = hits[[0, j]]
            if (one & two).any():
                simultaneous = True
                continue
            frames = np.flatnonzero(one | two)
            left, right = frames[0], frames[-1]
            if left == 0 or right == 149:
                truncated = True
                continue
            if not valid[[0, j], left - 1 : right + 2].all():
                missing = True
                continue
            exits = frames[:-1][one[frames[:-1]] != one[frames[1:]]]
            entrances = frames[1:][one[frames[:-1]] != one[frames[1:]]]
            best = min(best, (entrances - exits - 1).min() * 0.04)
    return dict(
        pet=best if np.isfinite(best) else None,
        no_zone=not common,
        simultaneous=simultaneous,
        pet_truncated=truncated,
        pet_missing=missing,
    )


def measure(state, valid, size, areas=None, omitted=0):
    mask = valid[1:] & valid[0]
    idx, f = np.where(mask)
    idx += 1
    a = state[0, f]
    b = state[idx, f]
    sa = size[0]
    sb = size[idx]
    assert np.isfinite(a).all() and np.isfinite(b).all()
    local = axes(a[:, 2])
    delta = b[:, :2] - a[:, :2]
    dx, dy = np.einsum("bij,bj->bi", local, delta).T
    closing = ((a[:, 3:5] - b[:, 3:5]) * local[:, 0]).sum(1)
    gap = dx - (sa[0] + sb[:, 0]) / 2
    forward = (abs(dy) < (sa[1] + sb[:, 1]) / 2) & (closing > 0.05) & (gap > 0)
    d = distance(a, b, sa, sb)
    times = ttc(a, b, sa, sb)
    overlap = d <= 0
    times[overlap] = 0.0
    result = dict(
        observed=len(f),
        missing=mask.size - len(f),
        current_overlap=overlap.sum(),
        no_intersection=np.isinf(times).sum(),
        no_closure=(closing <= 0.05).sum(),
        front=(gap[forward] / closing[forward]).min(initial=np.inf),
        distance=d.min(initial=np.inf),
        jiao=times.min(initial=np.inf),
    )
    if areas is not None:
        traces = np.zeros(mask.shape)
        for j, select in enumerate(mask):
            if select.any():
                traces[j, select] = oriented_pair_intrusion(
                    state[0, select, :5], size[0], state[j + 1, select, :5], size[j + 1]
                )
        if omitted:
            # rounD events retain zero rows for omitted slots in the smooth maximum.
            traces = np.pad(traces, ((0, omitted), (0, 0)))
        result.update(
            peak=smoothmax_axis(traces, OPTIONS.pair_smooth_beta, axis=0).max(
                initial=0
            ),
            sei=envelope_score(traces) if len(traces) else 0.0,
            **pet(state, valid, size, areas),
        )
    return result


def curves(task):
    domain, record, part = task
    if domain == "rounD":
        from normalizing_flow.rounD.conditions import recording, HISTORY
        from diffusion.rounD.ablation import graph

        states, _, dims, _, visible, _ = recording(record)
        areas = zones(graph())
    else:
        from diffusion.comparison.case_evidence import Observations, evidence_world

        obs = Observations(domain, evidence_world(domain))
        areas = zones(obs.graph(record))
        with np.load(obs.run / "slots/recordings" / f"{record:02d}.npz") as z:
            states, dims, act, actors = [
                z[k] for k in ("state", "size", "activity", "actors")
            ]
    rows = []
    for r in part.itertuples():
        if domain == "rounD":
            k = r.recording_index
            n = r.slots + 1
            a = states[k, :n, HISTORY : HISTORY + 150, :5]
            mask = visible[k, :n, HISTORY : HISTORY + 150].astype(bool)
            key = r.event_id
            ids = r.track_ids
            kind = str(r.topology)
        else:
            k = r.slot_index
            n = r.slot_count
            a = states[k, :n, :, :5]
            first, last = act[k, :n].T
            mask = (first[:, None] <= np.arange(150)) & (
                last[:, None] >= np.arange(150)
            )
            key = f"{record}-{r.ego_id}-{r.frame}"
            ids = " ".join(map(str, actors[k, :n]))
            kind = r.interaction
        rows.append(
            dict(
                window=key,
                recording_id=record,
                frame=r.frame,
                actors=ids,
                maneuver=kind,
                source_risk=r.event_risk,
                slot_risk=r.slot_risk,
                index=k,
                zones=len(areas),
                **measure(
                    a,
                    mask,
                    dims[k, :n],
                    areas,
                    int(r.omitted_context) if domain == "rounD" else 0,
                ),
            )
        )
    print(domain, record, len(rows), flush=True)
    return rows


def straight():
    from process_dataset.highD.run_risk_construction import load_sources

    bundle, events = load_sources()
    a = bundle.arrays
    tags = pd.read_csv(ROOT / "highD/natural_segments.csv").set_index("segment_id")
    for r in events.itertuples():
        i = r.sequence_row
        v = a["agent_valid"][i, 24:174]
        slots = np.flatnonzero(v.any(0))
        if len(slots) < 2:
            continue
        raw = a["agent_states"][i, 24:174][:, slots]
        p = np.concatenate(
            [raw[:, :, :2], np.arctan2(raw[:, :, 3:4], raw[:, :, 2:3]), raw[:, :, 2:4]],
            axis=-1,
        )
        tag = tags.loc[r.event_id]
        yield dict(
            window=r.event_id,
            recording_id=r.recording_id,
            frame=r.window_start_frame,
            actors=r.actor_ids,
            group=r.interaction_group,
            maneuver="cut_in"
            if tag.num_strict_cutins
            else "lane_change"
            if tag.num_lane_changes
            else "longitudinal",
            source_risk=r.event_risk,
            sei=r.event_risk,
            peak=r.peak_instant_risk,
            index=i,
            **measure(
                p.transpose(1, 0, 2), v[:, slots].T, a["vehicle_dimensions"][i, slots]
            ),
        )


def select(domain, df):
    for pool in ["main"] if domain == "highD" else ["main", "pet"]:
        data = df if pool == "main" else df[df.pet.notna()]
        for mode, ascending in (
            ORDER if pool == "main" else {**ORDER, "pet": True}
        ).items():
            if mode == "random":
                rng = np.random.default_rng(seed(domain, pool, "ranking"))
                ids = rng.permutation(sorted(data.group.unique()))[:200]
                parts = data.groupby("group").indices
                top = data.iloc[[rng.choice(parts[x]) for x in ids]]
            else:
                top = (
                    data.sort_values([mode, "window"], ascending=[ascending, True])
                    .drop_duplicates("group")
                    .head(200)
                )
            yield top.assign(pool=pool, method=mode, rank=np.arange(1, len(top) + 1))


def run(d):
    out = folder(d)
    out.mkdir(exist_ok=True)
    if d == "highD":
        df = pd.DataFrame(straight())
    else:
        if d == "rounD":
            source = pd.read_csv(ROOT / d / "events.csv").query(
                "split=='test' and slots>0"
            )
        else:
            source = pd.read_csv(
                Path("results/hierarchical_world_model") / d / "slots/windows.csv"
            ).query("split=='test' and slot_index>=0 and slot_count>1")
        with ProcessPoolExecutor(4) as pool:
            data = pool.map(
                curves,
                [(d, int(r), part) for r, part in source.groupby("recording_id")],
            )
            df = pd.DataFrame([row for rows in data for row in rows])
        df["group"] = groups(df)
    assert df.window.is_unique and df.observed.gt(0).all()
    df.to_csv(out / "candidates.csv", index=False)
    selection = pd.concat(select(d, df))
    assert not selection.duplicated(["pool", "method", "group"]).any()
    selection.to_csv(out / "selected.csv", index=False)
    freeze(
        out / "ranking.json",
        dict(
            source=sha256(Path(__file__)),
            windows=len(df),
            groups=df.group.nunique(),
            roster=sha256(out / "selected.csv"),
            candidate=sha256(out / "candidates.csv"),
            draws=1,
            replace_rejected=False,
        ),
    )
    print(d, len(selection), selection.window.nunique(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
