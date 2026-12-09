"""Frozen highD traffic evaluation; no training, selection, publication or figures."""

import argparse
import gzip
import hashlib
import importlib.metadata
import inspect
import json
import platform
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import jensenshannon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hierarchical_world_model.highD.evaluate_bridge_interventions import (
    controls_for_case,
)
from hierarchical_world_model.src.core.utils import load_yaml
from hierarchical_world_model.src.evaluation import bridge
from hierarchical_world_model.src.evaluation import traffic as prior
from hierarchical_world_model.src.evaluation.frozen_assets import verify_frozen_assets
from hierarchical_world_model.src.evaluation.traffic import intervention_record
from hierarchical_world_model.src.npc_experiments.frozen_road import (
    simulate_frozen_road,
)
from hierarchical_world_model.src.npc_experiments.lateral import lane_events
from hierarchical_world_model.src.npc_experiments.metrics import FEATURE_EDGES
from hierarchical_world_model.src.npc_experiments.road import traffic_statistics
from hierarchical_world_model.src.randomness import WorldExogenousState
from hierarchical_world_model.src.shared_evaluation import (
    highway_rollout,
    load_shared_components,
    scene_randomness,
)
from hierarchical_world_model.src.tracking import TrackingConfig
from tools.artifact_paths import resolve_artifact_path

OUT = ROOT / "results/hierarchical_world_model/highD/evidence/reference"
BRIDGE = ROOT / "results/hierarchical_world_model/highD/bridge"
DATA = ROOT / "natural_dataset/highD/prepared"
SEEDS = bridge.SEEDS
TEST_RECORDINGS = (4, 8, 10, 11, 17, 21, 22, 42, 49)
SLOTS = (
    "same_front_id",
    "same_rear_id",
    "left_front_id",
    "left_rear_id",
    "right_front_id",
    "right_rear_id",
)
ARMS = ("tracker", "takeover", "autonomous")
BOOTSTRAPS = 2000


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    pending.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_assets():
    frozen = json.loads((OUT / "frozen_assets.json").read_text())
    verify_frozen_assets(frozen)
    inputs = OUT / "frozen_inputs.json"
    data = json.loads(inputs.read_text()) if inputs.exists() else {}
    changed_inputs = [
        name for name, value in data.items()
        if sha(resolve_artifact_path(name, base=ROOT)) != value
    ]
    if changed_inputs:
        raise RuntimeError(f"Frozen evaluation inputs changed: {changed_inputs}")
    return {"assets": len(frozen), "evaluation_inputs": len(data), "unchanged": True}


def guard_stage(stage):
    """Resume only numerical runs whose actual execution dependencies match."""
    functions = (
        (long_job, trajectory_statistics)
        if stage == "long"
        else (
            short_job,
            run_intervention_extension,
            prior.make_controller,
            controls_for_case,
        )
    )
    src = ROOT / "hierarchical_world_model/src"
    paths = [
        path
        for folder in (src, src / "stochastic_drivers", src / "core")
        for path in folder.glob("*.py")
    ]
    paths.extend(
        src / "evaluation" / name
        for name in ("bridge.py", "traffic.py", "diagnostics.py", "opportunities.py")
    )
    if stage == "long":
        paths += [
            ROOT / "hierarchical_world_model/src/npc_experiments" / name
            for name in ("frozen_road.py", "road.py", "lateral.py", "metrics.py")
        ]
    identity = dict(
        assets=json.loads((OUT / "frozen_assets.json").read_text()),
        source_hashes={str(p.relative_to(ROOT)): sha(p) for p in paths},
        functions={
            f.__name__: hashlib.sha256(inspect.getsource(f).encode()).hexdigest()
            for f in (*functions, prior.AlwaysAutonomous)
        },
    )
    path = OUT / (stage + "_execution_protocol.json")
    if path.exists() and json.loads(path.read_text()) != identity:
        raise RuntimeError(f"Changed execution dependencies; cannot resume {stage}")
    save(path, identity)


@lru_cache(maxsize=1)
def experiment_data():
    torch.set_num_threads(1)
    config = load_yaml(ROOT / "hierarchical_world_model/config.yaml")
    bridge.initialize_worker(config, "test")
    return bridge._DATA


def inventory():
    path = OUT / "lane_cohort.json"
    if path.exists():
        return json.loads(path.read_text())
    _, arrays, rows, _, _, _ = experiment_data()
    source = pd.read_csv(ROOT / "results/evt/highD/natural_segments.csv").set_index(
        "segment_id"
    )
    raw = pd.read_csv(DATA / "driver_behavior/test_events.csv")
    chosen, candidates = {}, 0
    for row in rows:
        states = np.asarray(arrays["agent_states"][row, 24:174])
        valid = np.asarray(arrays["agent_valid"][row, 24:174])
        maps = arrays["map_polylines"][row]
        centers = np.sort(
            maps[np.asarray(arrays["map_polyline_valid"][row]).any(-1), 0, 1]
        )
        lane = abs(states[[0, -1], :, 1, None] - centers).argmin(-1)
        if not ((lane[0, 1:] != lane[1, 1:]) & valid[:, 1:].all(0)).any():
            continue
        sequence_id = str(arrays["sequence_id"][row])
        s = source.loc[sequence_id]
        ids = np.array([s.ego_id, *[s[n] for n in SLOTS]], int)
        events, _, _ = lane_events(
            states,
            valid,
            centers,
            arrays["vehicle_dimensions"][row],
            recording=int(s.recording_id),
            vehicle_ids=ids,
            frame_origin=int(s.window_start_frame),
        )
        for event in events:
            if event["vehicle"] == s.ego_id or event["cross_frame"] < 0:
                continue
            matches = raw[
                (raw.recording_id == event["recording"])
                & (raw.vehicle_id == event["vehicle"])
                & (raw.start_frame <= event["cross_frame"])
                & (raw.end_frame >= event["cross_frame"])
            ]
            if len(matches) != 1:
                continue
            candidates += 1
            truth = matches.iloc[0]
            coverage = (
                min(int(s.window_end_frame), int(truth.end_frame))
                - max(int(s.window_start_frame), int(truth.start_frame))
                + 1
            )
            rank = (bool(event["observed_complete"]), coverage, -int(row))
            event.update(
                event_id=str(truth.event_id),
                row=int(row),
                sequence_id=sequence_id,
                actor=int(np.flatnonzero(ids == event["vehicle"])[0]),
                raw_start_frame=int(truth.start_frame),
                raw_end_frame=int(truth.end_frame),
                raw_cross_frame=int(truth.cross_frame),
                window_start_frame=int(s.window_start_frame),
                window_end_frame=int(s.window_end_frame),
                visible_maneuver_frames=coverage,
                represented_ids=ids.tolist(),
                driving_direction=int(s.ego_driving_direction),
            )
            key = event["event_id"]
            if key not in chosen or rank > chosen[key][0]:
                chosen[key] = (rank, event)
    events = sorted((v[1] for v in chosen.values()), key=lambda e: e["event_id"])
    for rec in TEST_RECORDINGS:
        group = [e for e in events if e["recording"] == rec]
        frames = {e[k] for e in group for k in ("start_frame", "raw_end_frame")}
        parts = []
        for chunk in pd.read_csv(
            ROOT / f"natural_dataset/highD/data/{rec:02d}_tracks.csv",
            usecols=["frame", "id", "x", "width", "laneId"],
            chunksize=200000,
        ):
            parts.append(chunk[chunk.frame.isin(frames)])
        tracks = pd.concat(parts, ignore_index=True)
        for event in group:
            own_end = tracks[
                (tracks.frame == event["raw_end_frame"])
                & (tracks.id == event["vehicle"])
            ]
            own = tracks[
                (tracks.frame == event["start_frame"]) & (tracks.id == event["vehicle"])
            ]
            if len(own) != 1 or len(own_end) != 1:
                raise ValueError(f"Missing raw topology anchor: {event['event_id']}")
            target_lane = int(own_end.iloc[0].laneId)
            neighbors = tracks[
                (tracks.frame == event["start_frame"])
                & (tracks.laneId == target_lane)
                & (tracks.id != event["vehicle"])
            ].copy()
            sign = -1 if event["driving_direction"] == 1 else 1
            own_x = float(own.iloc[0].x + own.iloc[0].width / 2)
            neighbors["dx"] = sign * (neighbors.x + neighbors.width / 2 - own_x)
            partners = {}
            for side, eligible in (
                ("front", neighbors.dx > 0),
                ("rear", neighbors.dx <= 0),
            ):
                subset = neighbors[eligible]
                partners[side] = (
                    int(subset.loc[subset.dx.abs().idxmin(), "id"])
                    if len(subset)
                    else -1
                )
            index = event["start_frame"] - event["window_start_frame"] + 24
            represented = {
                int(actor)
                for actor, present in zip(
                    event["represented_ids"], arrays["agent_valid"][event["row"], index]
                )
                if present
            }
            event["missing_neighbor_ids"] = [
                actor
                for actor in partners.values()
                if actor >= 0 and actor not in represented
            ]
            event["topology_complete"] = not event["missing_neighbor_ids"]
            event["raw_target_front_id"], event["raw_target_rear_id"] = (
                partners["front"],
                partners["rear"],
            )
            event["topology"] = (
                "+".join(side for side in ("front", "rear") if partners[side] >= 0)
                or "none"
            )
    # JSON has explicit nulls for absent measured gaps, never NaN.
    for event in events:
        for name, value in list(event.items()):
            if isinstance(value, float) and not np.isfinite(value):
                event[name] = None
    result = dict(
        events=events,
        matched_windows=candidates,
        independent_events=len(events),
        unique_scenes=len({e["row"] for e in events}),
        strict_complete_events=sum(e["observed_complete"] for e in events),
        topology_complete_events=sum(e["topology_complete"] for e in events),
        selection="Observed complete first, then maximum visible maneuver frames, then lowest canonical scene row; no model outcomes.",
    )
    assert len(events) == 175, result["independent_events"]
    save(path, result)
    pd.DataFrame(events).to_csv(OUT / "lane_cohort.csv", index=False)
    return result


@lru_cache(maxsize=2)
def road_cohort(key):
    with np.load(DATA / "driver_behavior/road_cohorts.npz") as saved:
        return {
            name.split("__")[1]: saved[name]
            for name in saved.files
            if name.startswith(key + "__")
        }


def trajectory_statistics(states, valid, cohort):
    inside = (states[..., 0] >= cohort["bounds"][0]) & (
        states[..., 0] <= cohort["bounds"][1]
    )
    events, complete, _ = lane_events(
        states,
        valid & inside,
        cohort["lane_centers"],
        cohort["dimensions"],
        recording=int(cohort["recording_id"]),
        vehicle_ids=cohort["vehicle_ids"],
    )
    histograms, exposure = traffic_statistics(
        states, valid, cohort, window_s=10, completed_changes=complete[None]
    )
    return histograms, exposure, events


@lru_cache(maxsize=2)
def real_road_statistics(key):
    c = road_cohort(key)
    return trajectory_statistics(c["states"], c["valid"], c)


def long_job(key, repeat):
    torch.set_num_threads(1)
    directory = OUT / "long_runs"
    destination = directory / f"{key}_{repeat:02d}.json"
    if destination.exists():
        return str(destination), "reused"
    c = road_cohort(key)
    population, fit = load_shared_components()
    trace, draws, metadata = simulate_frozen_road(c, population, fit["mobil"], repeat)
    histograms, exposure, events = trajectory_statistics(
        trace["states"], trace["valid"], c
    )
    real_histograms, real_exposure, real_events = real_road_statistics(key)
    numeric = {
        **{"model_" + k: v for k, v in histograms.items()},
        **{"real_" + k: v for k, v in real_histograms.items()},
        "model_exposure": exposure,
        "real_exposure": real_exposure,
    }
    np.savez_compressed(destination.with_suffix(".npz"), **numeric)
    np.savez_compressed(
        directory / f"{key}_{repeat:02d}_trace.npz",
        **trace,
        **{"random_" + k: v for k, v in draws.items()},
    )
    metadata.update(
        cohort=key,
        recording=int(c["recording_id"]),
        direction=int(c["direction"]),
        model_lane_events=events,
        real_lane_events=real_events,
        vehicle_s=float(exposure[..., 0].sum()),
        vehicle_km=float(exposure[..., 1].sum()),
        completed_changes=int(exposure[..., 2].sum()),
        contact_vehicle_s=float(exposure[..., 3].sum()),
        offroad_vehicle_s=float(exposure[..., 4].sum()),
        real_vehicle_s=float(real_exposure[..., 0].sum()),
        real_vehicle_km=float(real_exposure[..., 1].sum()),
        real_completed_changes=int(real_exposure[..., 2].sum()),
    )
    # Raw event lists contain NaN for absent neighbors; pandas handles them in the CSV export.
    metadata.pop("model_lane_events")
    metadata.pop("real_lane_events")
    pd.DataFrame(events).to_csv(
        directory / f"{key}_{repeat:02d}_lane_events.csv", index=False
    )
    save(destination, metadata)
    return str(destination), metadata["elapsed_seconds"]


def run_long():
    guard_stage("long")
    (OUT / "long_runs").mkdir(exist_ok=True)
    jobs = [
        (f"{rec:02d}_{direction}", repeat)
        for rec in TEST_RECORDINGS
        for direction in (1, 2)
        for repeat in range(16)
    ]
    with ProcessPoolExecutor(max_workers=16, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(long_job, key, repeat) for key, repeat in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            print("long", i, "/", len(jobs), result, flush=True)


def short_job(rows, arm, seed, batch):
    torch.set_num_threads(1)
    directory = OUT / "lane_runs"
    destination = directory / f"{batch:02d}_{arm}_{seed}.npz"
    if destination.exists():
        return str(destination), "reused"
    config, arrays, test_rows, plans, population, fit = experiment_data()
    selected = np.searchsorted(test_rows, rows)
    assert np.array_equal(test_rows[selected], rows)
    draws = scene_randomness(arrays["sequence_id"][rows], seed=seed)
    draws.save(directory / f"{batch:02d}_randomness_{seed}.npz")
    trace = highway_rollout(
        arrays,
        rows,
        plans[selected],
        draws,
        controller=prior.make_controller(arm, config, draws, population, fit),
        tracking_config=TrackingConfig(**config["tracking"]),
    )
    np.savez_compressed(destination, rows=rows, **trace)
    return str(destination), len(rows)


def run_short():
    guard_stage("short")
    cohort = inventory()
    rows = np.array(sorted({e["row"] for e in cohort["events"]}))
    (OUT / "lane_runs").mkdir(exist_ok=True)
    jobs = [
        (rows[start : start + 32], arm, seed, start // 32)
        for start in range(0, len(rows), 32)
        for arm in ARMS
        for seed in (SEEDS[:1] if arm == "tracker" else SEEDS)
    ]
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(short_job, *job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            print("lane", i, "/", len(jobs), future.result(), flush=True)
    run_intervention_extension()


def run_intervention_extension():
    config, arrays, test_rows, plans, population, fit = experiment_data()
    specs = [
        s
        for s in json.loads((BRIDGE / "intervention_cases.json").read_text())["cases"]
        if s["kind"] in ("acceleration", "corridor_release")
    ]
    for s in specs:
        s["cohort"] = "existing"
    save(OUT / "intervention_extension.json", specs)
    rows = np.array([s["row"] for s in specs])
    selected = np.searchsorted(test_rows, rows)
    controls = np.stack([controls_for_case(s, arrays) for s in specs])
    for seed in SEEDS:
        destination = OUT / f"intervention_autonomous_{seed}.npz"
        if destination.exists():
            continue
        draws = scene_randomness(arrays["sequence_id"][rows], seed=seed)
        draws.save(OUT / f"intervention_randomness_{seed}.npz")
        trace = highway_rollout(
            arrays,
            rows,
            plans[selected],
            draws,
            ads_controls=controls,
            controller=prior.make_controller(
                "autonomous", config, draws, population, fit
            ),
            tracking_config=TrackingConfig(**config["tracking"]),
        )
        np.savez_compressed(destination, **trace)
        print("intervention autonomous", seed, len(rows), flush=True)


def cluster_mean(values, recordings):
    values, recordings = np.asarray(values, float), np.asarray(recordings)
    good = np.isfinite(values)
    values, recordings = values[good], recordings[good]
    unique = np.unique(recordings)
    if not len(values):
        return dict(mean=None, CI95=None, observations=0, recordings=0)
    sums = np.array([values[recordings == r].sum() for r in unique])
    counts = np.array([(recordings == r).sum() for r in unique])
    draw = np.random.default_rng(20261002).integers(
        len(unique), size=(BOOTSTRAPS, len(unique))
    )
    boot = sums[draw].sum(1) / counts[draw].sum(1)
    return dict(
        mean=float(values.mean()),
        CI95=np.quantile(boot, [0.025, 0.975]).tolist(),
        observations=len(values),
        recordings=len(unique),
    )


def analyze_long():
    rows, runs = [], []
    for path in sorted((OUT / "long_runs").glob("*.json")):
        meta = json.loads(path.read_text())
        runs.append(meta)
        with np.load(path.with_suffix(".npz")) as data:
            for name in FEATURE_EDGES:
                model, real = data["model_" + name][0], data["real_" + name][0]
                for window in [-1, *range(len(model))]:
                    p, q = (
                        (model.sum(0), real.sum(0))
                        if window == -1
                        else (model[window], real[window])
                    )
                    distance = (
                        float(jensenshannon(p, q) ** 2)
                        if p.sum() and q.sum()
                        else np.nan
                    )
                    rows.append(
                        dict(
                            recording=meta["recording"],
                            direction=meta["direction"],
                            repeat=meta["repeat"],
                            feature=name,
                            window_start_s=window * 10,
                            JSD_nats=distance,
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "long_distribution_runs.csv", index=False)
    run_df = pd.DataFrame(runs)
    run_df.to_csv(OUT / "long_execution_runs.csv", index=False)
    summary, curves = {}, []
    for (feature, time), group in df.groupby(["feature", "window_start_s"]):
        rec = (
            group.groupby(["recording", "direction"])
            .JSD_nats.mean()
            .groupby("recording")
            .mean()
        )
        item = cluster_mean(rec.values, rec.index.values)
        item.update(feature=feature, window_start_s=int(time))
        curves.append(item)
        if time == -10:
            summary[feature] = item
    pd.DataFrame(curves).to_csv(OUT / "long_distribution_summary.csv", index=False)
    drift = {}
    for feature, group in df[df.window_start_s >= 0].groupby("feature"):
        g = group.groupby(["recording", "window_start_s"]).JSD_nats.mean().unstack()
        values = g[[90, 100, 110]].mean(1) - g[[0, 10, 20]].mean(1)
        drift[feature] = cluster_mean(values, values.index)
    for name in (
        "vehicle_s",
        "vehicle_km",
        "contact_vehicle_s",
        "offroad_vehicle_s",
        "mean_entry_wait_s",
        "queued_vehicle_s",
        "pending",
    ):
        rec = (
            run_df.groupby(["recording", "direction"])[name]
            .mean()
            .groupby("recording")
            .mean()
        )
        summary[name] = cluster_mean(rec, rec.index)
    for label in ("model", "real"):
        prefix = "" if label == "model" else "real_"
        rate = run_df.assign(
            rate=1000
            * run_df[prefix + "completed_changes"]
            / run_df[prefix + "vehicle_km"]
        )
        rec = (
            rate.groupby(["recording", "direction"])
            .rate.mean()
            .groupby("recording")
            .mean()
        )
        summary[label + "_lane_changes_per_1000_vehicle_km"] = cluster_mean(
            rec, rec.index
        )
    result = dict(
        runs=len(runs),
        expected_runs=288,
        complete_runs=sum(r["status"] == "complete" for r in runs),
        collisions=sum(r["collision"] for r in runs),
        road_steps=sum(r["road_steps"] for r in runs),
        rollout_elapsed_seconds_sum=sum(r["elapsed_seconds"] for r in runs),
        summary=summary,
        drift_last30_minus_first30=drift,
    )
    save(OUT / "long_summary.json", result)
    return result


def analyze_lanes():
    _, arrays, _, _, _, _ = experiment_data()
    cohort = inventory()
    events_by_row = {}
    for event in cohort["events"]:
        events_by_row.setdefault(event["row"], []).append(event)
    records, continuity, temporal, checks = (
        [],
        [],
        [],
        dict(unowned_frames=0, exact_unowned_frames=0),
    )
    for path in sorted((OUT / "lane_runs").glob("*.npz")):
        if "randomness" in path.name:
            continue
        _, arm, seed = path.stem.split("_")
        with np.load(path) as z:
            trace = dict(z)
        for i, row in enumerate(trace.pop("rows")):
            log = np.asarray(arrays["agent_states"][row, 25:174])
            valid = (
                np.asarray(arrays["agent_valid"][row, 25:174])
                & np.asarray(arrays["agent_valid"][row, 24])[None]
            )
            states = trace["states"][i]
            error = np.linalg.norm(states[..., :2] - log[..., :2], axis=-1)
            maps = np.asarray(arrays["map_polylines"][row])
            centers = np.sort(
                maps[np.asarray(arrays["map_polyline_valid"][row]).any(-1), 0, 1]
            )
            initial = np.asarray(arrays["agent_states"][row, 24])
            trajectory = np.concatenate((initial[None], states))
            actor_ids = events_by_row[int(row)][0]["represented_ids"]
            simulated_events, _, _ = lane_events(
                trajectory,
                np.asarray(arrays["agent_valid"][row, 24:174]),
                centers,
                arrays["vehicle_dimensions"][row],
                vehicle_ids=np.asarray(actor_ids),
            )
            for event in events_by_row[int(row)]:
                actor = event["actor"]
                real_direction = int(
                    np.sign(
                        centers[abs(log[-1, actor, 1] - centers).argmin()]
                        - centers[abs(initial[actor, 1] - centers).argmin()]
                    )
                )
                simulated_direction = int(
                    np.sign(
                        centers[abs(states[-1, actor, 1] - centers).argmin()]
                        - centers[abs(initial[actor, 1] - centers).argmin()]
                    )
                )
                completion = any(
                    e["vehicle"] == event["vehicle"]
                    and e["completed"]
                    and e["direction"] == event["direction"]
                    for e in simulated_events
                )
                others = valid[:, 1:].copy()
                others[:, actor - 1] = False
                record = dict(
                    event_id=event["event_id"],
                    row=int(row),
                    recording=event["recording"],
                    arm=arm,
                    seed=int(seed),
                    topology=event["topology"],
                    topology_complete=event["topology_complete"],
                    observed_complete=event["observed_complete"],
                    source_status=event["status"],
                    ADE_m=float(error[:, 1:][valid[:, 1:]].mean()),
                    FDE_m=float(error[-1, 1:][valid[-1, 1:]].mean()),
                    target_ADE_m=float(error[:, actor][valid[:, actor]].mean()),
                    non_target_ADE_m=(
                        float(error[:, 1:][others].mean()) if others.any() else None
                    ),
                    direction_retained=real_direction == simulated_direction,
                    observed_completion_retained=(
                        bool(completion) if event["observed_complete"] else None
                    ),
                    collision=bool(trace["crashed"][i].any()),
                    npc_offroad=bool((trace["offroad"][i, :, 1:] & valid[:, 1:]).any()),
                )
                records.append(record)
                for f in range(149):
                    temporal.append(
                        dict(
                            event_id=event["event_id"],
                            recording=event["recording"],
                            arm=arm,
                            seed=int(seed),
                            time_s=(f + 1) * 0.04,
                            target_error_m=float(error[f, actor]),
                            NPC_mean_error_m=float(error[f, 1:][valid[f, 1:]].mean()),
                        )
                    )
            if arm == "takeover":
                continuity.extend(
                    dict(row=int(row), seed=int(seed), **h)
                    for h in prior.continuity(trace, i)
                )
                end = prior.first_contact(trace, i)
                mask = (~trace["takeover_owned"][i, :end]) & valid[:end, 1:]
                checks["unowned_frames"] += int(mask.sum())
                checks["exact_unowned_frames"] += int(
                    (
                        np.all(
                            trace["actions"][i, :end] == trace["base_actions"][i, :end],
                            axis=-1,
                        )
                        & mask
                    ).sum()
                )
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "lane_event_runs.csv", index=False)
    pd.DataFrame(temporal).to_csv(OUT / "lane_error_timeseries.csv", index=False)
    pd.DataFrame(continuity).to_csv(OUT / "lane_handover_continuity.csv", index=False)
    summaries = []
    for group_name, selected in [("all", frame)] + [
        (name, frame[frame.topology_complete & (frame.topology == name)])
        for name in ("none", "front", "rear", "front+rear")
    ]:
        for arm, group in selected.groupby("arm"):
            for metric in (
                "ADE_m",
                "FDE_m",
                "target_ADE_m",
                "non_target_ADE_m",
                "direction_retained",
                "observed_completion_retained",
                "collision",
                "npc_offroad",
            ):
                event = group.groupby(["event_id", "recording"])[metric].mean().dropna()
                summaries.append(
                    dict(
                        group=group_name,
                        arm=arm,
                        metric=metric,
                        **cluster_mean(
                            event.values, event.index.get_level_values("recording")
                        ),
                    )
                )
    save(
        OUT / "lane_summary.json",
        dict(
            cohort={k: v for k, v in cohort.items() if k != "events"},
            summary=summaries,
            checks=checks,
            handovers=len(continuity),
            continuity_max=(
                {
                    k: float(max(h[k] for h in continuity))
                    for k in (
                        "position_integration_residual_m",
                        "velocity_integration_residual_mps",
                        "acceleration_step_mps2",
                        "yaw_rate_step_rps",
                    )
                }
                if continuity
                else {}
            ),
        ),
    )
    pd.DataFrame(summaries).to_csv(OUT / "lane_summary.csv", index=False)


def trace_item(trace, index):
    return {k: v[index] for k, v in trace.items()}


def analyze_interventions():
    _, arrays, _, _, _, _ = experiment_data()
    specs = json.loads(
        ((BRIDGE / "reference_handover_audit") / "protocol.json").read_text()
    )["cases"]
    extension = json.loads((OUT / "intervention_extension.json").read_text())
    historical_specs = json.loads((BRIDGE / "intervention_cases.json").read_text())[
        "cases"
    ]
    records, curves, continuity = [], [], []
    unchanged = dict(unowned_frames=0, exact_unowned_frames=0)

    def append_record(spec, arm, seed, realized, baseline):
        record, series = intervention_record(
            spec, arm, seed, realized, baseline, arrays
        )
        onset, end = spec["onset_frame"], record["paired_precontact_end_frame"]
        actor = spec["actor"] + 1
        row = spec["row"]
        maps = np.asarray(arrays["map_polylines"][row])
        centers = np.sort(
            maps[np.asarray(arrays["map_polyline_valid"][row]).any(-1), 0, 1]
        )
        initial = np.asarray(arrays["agent_states"][row, 24])
        trajectory = np.concatenate((initial[None], realized["states"]))[: end + 1]
        valid = np.asarray(arrays["agent_valid"][row, 24 : 25 + end])
        events, _, _ = lane_events(
            trajectory, valid, centers, arrays["vehicle_dimensions"][row]
        )
        own = [e for e in events if e["vehicle"] == actor]
        executed = realized["actions"][onset:end, spec["actor"]]
        record.update(
            target_lane_crossed_precontact=any(e["cross_frame"] > onset for e in own),
            target_lane_completed_precontact=any(
                e["cross_frame"] > onset and e["completed"] for e in own
            ),
            target_minimum_acceleration_mps2=(
                float(executed[:, 0].min()) if len(executed) else None
            ),
            target_maximum_acceleration_mps2=(
                float(executed[:, 0].max()) if len(executed) else None
            ),
            target_peak_absolute_yaw_rate_rps=(
                float(abs(executed[:, 1]).max()) if len(executed) else None
            ),
        )
        if arm == "takeover":
            batch = {k: v[None] for k, v in realized.items()}
            continuity.extend(
                dict(group=record["group"], case=spec["case"], seed=int(seed), **item)
                for item in prior.continuity(batch, 0)
                if item["frame"] < end
            )
            mask = (~realized["takeover_owned"][:end]) & valid[1:, 1:]
            unchanged["unowned_frames"] += int(mask.sum())
            exact = np.all(
                realized["actions"][:end] == realized["base_actions"][:end], axis=-1
            )
            unchanged["exact_unowned_frames"] += int((mask & exact).sum())
        records.append(record)
        curves.extend(series)

    with np.load(BRIDGE / "intervention_traces.npz") as legacy:
        for arm in ARMS:
            for seed in SEEDS[:1] if arm == "tracker" else SEEDS:
                with np.load(
                    (BRIDGE / "reference_handover_audit") / f"{arm}_{seed}.npz"
                ) as saved:
                    trace = dict(saved)
                natural = {
                    s["row"]: trace_item(trace, i)
                    for i, s in enumerate(specs)
                    if s["kind"] == "null"
                }
                for i, s in enumerate(specs):
                    if s["kind"] == "null":
                        continue
                    append_record(s, arm, seed, trace_item(trace, i), natural[s["row"]])
                if arm == "autonomous":
                    with np.load(OUT / f"intervention_autonomous_{seed}.npz") as saved:
                        extra = dict(saved)
                for i, s in enumerate(extension):
                    if arm == "autonomous":
                        realized = trace_item(extra, i)
                        baseline = natural[s["row"]]
                    else:
                        prefix = f"{s['case']}_{arm}_{seed}/"
                        realized = {
                            k.split("/")[1]: legacy[k]
                            for k in legacy.files
                            if k.startswith(prefix)
                        }
                        null = next(
                            q
                            for q in historical_specs
                            if q["row"] == s["row"] and q["kind"] == "null"
                        )
                        prefix = f"{null['case']}_{arm}_{seed}/"
                        baseline = {
                            k.split("/")[1]: legacy[k]
                            for k in legacy.files
                            if k.startswith(prefix)
                        }
                    append_record(s, arm, seed, realized, baseline)
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "intervention_event_runs.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "intervention_timeseries.csv", index=False)
    pd.DataFrame(continuity).to_csv(
        OUT / "intervention_handover_continuity.csv", index=False
    )
    summary = []
    for (group, arm), selected in frame.groupby(["group", "arm"]):
        delays = selected.response_delay_s.dropna()
        row = dict(
            group=group,
            arm=arm,
            events=selected.row.nunique(),
            recordings=selected.recording.nunique(),
            runs=len(selected),
            responses=int(selected.expected_response.sum()),
            collisions=int(selected.collision.sum()),
            target_collisions=int(selected.target_collision.sum()),
            target_lane_crossings=int(selected.target_lane_crossed_precontact.sum()),
            target_lane_completions=int(
                selected.target_lane_completed_precontact.sum()
            ),
            response_types=dict(Counter(selected.response_type)),
            response_delay_median_s=float(delays.median()) if len(delays) else None,
            response_delay_range_s=(
                [float(delays.min()), float(delays.max())] if len(delays) else None
            ),
            minimum_gap_m=(
                float(selected.minimum_gap_m.min())
                if selected.minimum_gap_m.notna().any()
                else None
            ),
        )
        for metric in (
            "expected_response",
            "collision",
            "minimum_gap_m",
            "response_delay_s",
        ):
            e = selected.groupby(["row", "recording"])[metric].mean().dropna()
            row[metric + "_event_equal"] = cluster_mean(
                e, e.index.get_level_values("recording")
            )
        summary.append(row)
    checks = dict(
        maximum_prefix_state_error=float(frame.prefix_state_error.max()),
        maximum_prefix_action_error=float(frame.prefix_action_error.max()),
    )
    assert (
        checks["maximum_prefix_state_error"] < 1e-5
        and checks["maximum_prefix_action_error"] < 1e-5
    ), checks
    save(
        OUT / "intervention_summary.json",
        dict(
            summary=summary,
            pairing=checks,
            reference_preservation=unchanged,
            handover_count=len(continuity),
            continuity_max={
                name: max(item[name] for item in continuity)
                for name in (
                    "position_integration_residual_m",
                    "velocity_integration_residual_mps",
                    "acceleration_step_mps2",
                    "yaw_rate_step_rps",
                )
            },
            scope="Original brake/cut-in traces and original acceleration/release tracker/full traces reused; 54 new autonomous intervention runs. Delays are conditional on observed response before contact.",
        ),
    )
    pd.DataFrame(summary).to_csv(OUT / "intervention_summary.csv", index=False)


def analyze_reused_natural():
    with gzip.open(BRIDGE / "natural_records.json.gz", "rt") as f:
        records = json.load(f)
    frame = pd.DataFrame(records)
    columns = [
        "row",
        "recording",
        "arm",
        "seed",
        "ADE_m",
        "any_collision",
        "NPC_offroad",
        "takeovers",
    ]
    frame[columns].to_csv(OUT / "natural_population_reused_runs.csv", index=False)
    summary = {}
    for arm, group in frame.groupby("arm"):
        e = group.groupby(["row", "recording"]).ADE_m.mean().dropna()
        summary[arm] = dict(
            represented_scenes=int(group.row.nunique()),
            represented_runs=len(group),
            events_with_NPCs=len(e),
            ADE_event_equal=cluster_mean(e, e.index.get_level_values("recording")),
            collision_runs=int(group.any_collision.sum()),
            offroad_runs=int(group.NPC_offroad.sum()),
            admitted_events=int(group[group.takeovers > 0].row.nunique()),
        )
    save(
        OUT / "natural_population_summary.json",
        dict(
            summary=summary,
            source_sha256=sha(BRIDGE / "natural_records.json.gz"),
            scope="Reused historical full Test plus 98-scene regression; 10,053 unchanged scenes reused in original composite report. Original geometry retained; not newly rerun.",
        ),
    )


def export_plot_data():
    """Marginal masses and all four fully observed maneuvers for later figures."""
    groups = {}
    for path in sorted((OUT / "long_runs").glob("*.json")):
        metadata = json.loads(path.read_text())
        with np.load(path.with_suffix(".npz")) as data:
            for feature in ("speed", "headway", "gap", "acceleration"):
                for window in (-1, *range(12)):
                    pair = []
                    for arm in ("model", "real"):
                        hist = data[arm + "_" + feature][0]
                        values = hist.sum(0) if window == -1 else hist[window]
                        pair.append(
                            values / values.sum()
                            if values.sum()
                            else np.full_like(values, np.nan)
                        )
                    key = (
                        feature,
                        window,
                        metadata["recording"],
                        metadata["direction"],
                    )
                    groups.setdefault(key, []).append(pair)
    combined = {}
    for (feature, window, recording, direction), repeats in groups.items():
        combined.setdefault((feature, window, recording), []).append(
            np.nanmean(repeats, axis=0)
        )
    records = {}
    for (feature, window, recording), directions in combined.items():
        records.setdefault((feature, window), []).append(np.nanmean(directions, axis=0))
    rows = []
    for (feature, window), recordings in records.items():
        model, real = np.nanmean(recordings, axis=0)
        edges = FEATURE_EDGES[feature]
        for bin_index, (lower, upper) in enumerate(pairwise(edges)):
            rows.append(
                dict(
                    feature=feature,
                    window_start_s=window * 10,
                    bin_index=bin_index,
                    lower=lower,
                    upper=upper,
                    model_probability=model[bin_index],
                    real_probability=real[bin_index],
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "long_marginal_bins.csv", index=False)
    _, arrays, _, _, _, _ = experiment_data()
    events = {e["row"]: e for e in inventory()["events"] if e["observed_complete"]}
    curves, examples = [], []
    for path in sorted((OUT / "lane_runs").glob(f"*_tracker_{SEEDS[0]}.npz")):
        with np.load(path) as data:
            for i, row in enumerate(data["rows"]):
                if row not in events:
                    continue
                event = events[int(row)]
                actor = event["actor"]
                log = np.asarray(arrays["agent_states"][row, 24:174, actor])
                execution = np.concatenate((log[:1], data["states"][i, :, actor]))
                examples.append(
                    dict(
                        event_id=event["event_id"],
                        row=int(row),
                        final_lateral_error_m=float(execution[-1, 1] - log[-1, 1]),
                        final_lateral_velocity_mps=float(execution[-1, 3]),
                        logged_final_lateral_velocity_mps=float(log[-1, 3]),
                    )
                )
                for f in range(150):
                    curves.append(
                        dict(
                            event_id=event["event_id"],
                            time_s=f * 0.04,
                            logged_x_m=float(log[f, 0]),
                            logged_y_m=float(log[f, 1]),
                            logged_vy_mps=float(log[f, 3]),
                            tracker_x_m=float(execution[f, 0]),
                            tracker_y_m=float(execution[f, 1]),
                            tracker_vy_mps=float(execution[f, 3]),
                        )
                    )
    pd.DataFrame(curves).to_csv(OUT / "complete_maneuver_examples.csv", index=False)
    save(
        OUT / "qualitative_examples.json",
        dict(
            selection="All four strictly fully observed source maneuvers",
            examples=examples,
        ),
    )


def replay_checks():
    config, arrays, _, plans, population, fit = experiment_data()
    paths = sorted((OUT / "lane_runs").glob(f"*_takeover_{SEEDS[0]}.npz"))
    path = paths[0]
    with np.load(path) as saved:
        old = dict(saved)
    rows = old.pop("rows")
    test_rows = bridge._DATA[2]
    selected = np.searchsorted(test_rows, rows)
    draws = WorldExogenousState.load(
        path.with_name(f"{path.stem.split('_')[0]}_randomness_{SEEDS[0]}.npz")
    )
    fresh = highway_rollout(
        arrays,
        rows,
        plans[selected],
        draws,
        controller=prior.make_controller("takeover", config, draws, population, fit),
        tracking_config=TrackingConfig(**config["tracking"]),
    )
    short = dict(
        runs=len(rows),
        maximum_state_error=float(np.max(abs(fresh["states"] - old["states"]))),
        maximum_action_error=float(np.max(abs(fresh["actions"] - old["actions"]))),
        all_fields_bitwise_equal=all(np.array_equal(fresh[k], old[k]) for k in old),
        outcome_agreement=float(
            np.mean(np.all(fresh["crashed"] == old["crashed"], axis=(1, 2)))
        ),
    )
    with np.load(OUT / "long_runs/04_1_00_trace.npz") as saved:
        old = dict(saved)
    fresh, draws, _ = simulate_frozen_road(
        road_cohort("04_1"), population, fit["mobil"], 0
    )
    long = dict(
        runs=1,
        maximum_state_error=float(np.max(abs(fresh["states"] - old["states"]))),
        maximum_action_error=float(np.max(abs(fresh["actions"] - old["actions"]))),
        all_fields_bitwise_equal=all(np.array_equal(fresh[k], old[k]) for k in fresh),
        all_random_arrays_equal=all(
            np.array_equal(v, old["random_" + k]) for k, v in draws.items()
        ),
        outcome_agreement=float(np.array_equal(fresh["crashed"], old["crashed"])),
    )
    assert short["all_fields_bitwise_equal"] and long["all_fields_bitwise_equal"]
    save(
        OUT / "replay.json",
        dict(
            short=short,
            long=long,
            scope="Fresh initialization, same CPU/software/order; not cross-platform or snapshot restoration.",
        ),
    )


def validate_results():
    """Check denominators and record final analysis provenance without new rollouts."""
    guard_stage("long")
    guard_stage("short")
    assets = verify_assets()
    cohort = inventory()
    events = cohort["events"]
    lane = pd.read_csv(OUT / "lane_event_runs.csv")
    long = pd.read_csv(OUT / "long_execution_runs.csv")
    intervention = pd.read_csv(OUT / "intervention_event_runs.csv")
    replay = json.loads((OUT / "replay.json").read_text())
    parity = json.loads((OUT / "six_vehicle_parity.json").read_text())
    alignment = json.loads((OUT / "reference_alignment.json").read_text())
    reuse = json.loads((OUT / "reuse_verification.json").read_text())
    checks = dict(
        independent_maneuvers=len(
            {(e["recording"], e["vehicle"], e["event_id"]) for e in events}
        )
        == 175,
        unique_scenes=len({e["row"] for e in events}) == 175,
        strict_completion_denominator=sum(e["observed_complete"] for e in events) == 4,
        topology_denominator=sum(e["topology_complete"] for e in events) == 67,
        missing_neighbors_marked=all(
            e["topology_complete"] == (not e["missing_neighbor_ids"]) for e in events
        ),
        lane_runs=len(lane) == 1225
        and lane.groupby("arm").size().to_dict()
        == dict(autonomous=525, takeover=525, tracker=175),
        lane_identity_unique=not lane.duplicated(["event_id", "arm", "seed"]).any(),
        long_runs=len(long) == 288
        and not long.duplicated(["recording", "direction", "repeat"]).any(),
        complete_long_runs=bool(
            (long.status == "complete").all() and long.road_steps.sum() == 864000
        ),
        arrival_accounting=bool((long.requested == long.entered + long.pending).all()),
        intervention_runs=len(intervention) == 301
        and not intervention.duplicated(["group", "row", "arm", "seed"]).any(),
        extension_runs=int(
            (
                (intervention.arm == "autonomous")
                & intervention.group.isin(["acceleration", "corridor_release"])
            ).sum()
        )
        == 54,
        six_vehicle_parity=all(all(v.values()) for v in parity.values()),
        reference_alignment=alignment["all_historical_references_equal"]
        and alignment["scene_sequence_order_verified"],
        replay=all(
            replay[k]["all_fields_bitwise_equal"]
            and replay[k]["outcome_agreement"] == 1
            for k in ("short", "long")
        ),
        unchanged_reused_sources=all(
            sha(ROOT / p) == value for p, value in reuse["sources"].items()
        ),
    )
    for label, filename, key in (
        ("lane", "lane_summary.json", "checks"),
        ("intervention", "intervention_summary.json", "reference_preservation"),
    ):
        item = json.loads((OUT / filename).read_text())[key]
        checks[label + "_unowned_actions"] = (
            item["unowned_frames"] == item["exact_unowned_frames"]
        )
    short_runs = 0
    for path in (OUT / "lane_runs").glob("*.npz"):
        with np.load(path) as saved:
            if "randomness" in path.name:
                assert len(saved.files) == 10  # Eight arrays plus schema name/version.
                continue
            assert (
                np.isfinite(saved["states"]).all()
                and np.isfinite(saved["actions"]).all()
            )
            assert (saved["road_step_calls"] == 149).all()
            short_runs += len(saved["rows"])
    checks["complete_short_runs"] = short_runs == 1225
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"Evaluation verification failed: {failed}")
    save(
        OUT / "validation.json",
        dict(
            status="passed",
            checks=checks,
            frozen=assets,
            runs=dict(
                formal_long=288,
                formal_lane=1225,
                formal_extension=54,
                formal_total=1567,
                short_replay=32,
                long_replay=1,
                interface_parity=24,
                road_smoke_seconds=3,
            ),
        ),
    )
    paths = sorted(
        p
        for p in OUT.rglob("*")
        if p.is_file() and p.name != "analysis_provenance.json"
    )
    source = [
        Path(__file__),
        ROOT / "hierarchical_world_model/tests/test_frozen_traffic_evaluation.py",
    ]
    document = OUT / "README.md"
    if document.exists():
        source.append(document)
    save(
        OUT / "analysis_provenance.json",
        dict(
            python=platform.python_version(),
            packages={
                name: importlib.metadata.version(name)
                for name in (
                    "torch",
                    "numpy",
                    "scipy",
                    "pandas",
                    "highway-env",
                    "pytest",
                )
            },
            source_sha256={str(p.relative_to(ROOT)): sha(p) for p in source},
            artifact_sha256={str(p.relative_to(OUT)): sha(p) for p in paths},
            scope="Final analysis revision; numerical execution dependencies remain those checked by long_execution_protocol.json and short_execution_protocol.json. No fitting, threshold selection, Flow sampling or figure generation.",
        ),
    )
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("inventory", "long", "short", "analyze", "all"),
        default="all",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    verify_assets()
    protocol = dict(
        schema="frozen_reference_guided_traffic_evaluation",
        test_recordings=list(TEST_RECORDINGS),
        short_seeds=list(SEEDS),
        long_repeats=16,
        long_duration_s=120,
        dt_s=0.04,
        window_s=10,
        bootstrap_samples=BOOTSTRAPS,
        flow_invoked=False,
        fit_or_selection=False,
        test_role="Previously inspected Test; frozen-model evaluation, not a fresh blind test",
        primary_distances="JSD in nats using existing FEATURE_EDGES with underflow and overflow; empty distributions undefined",
        source_hashes={
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                Path(__file__),
                ROOT / "hierarchical_world_model/src/npc_experiments/frozen_road.py",
            ]
        },
    )
    p = OUT / "protocol.json"
    if not p.exists():
        save(p, protocol)
    if args.stage in ("inventory", "short", "all"):
        inventory()
    if args.stage in ("long", "all"):
        run_long()
    if args.stage in ("short", "all"):
        run_short()
    if args.stage in ("analyze", "all"):
        analyze_long()
        analyze_lanes()
        analyze_interventions()
        analyze_reused_natural()
        export_plot_data()
        replay_checks()
        validate_results()
    save(OUT / "asset_verification.json", verify_assets())


if __name__ == "__main__":
    main()
