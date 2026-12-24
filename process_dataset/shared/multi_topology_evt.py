"""Recording-held-out POT calibration for natural driving topologies."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from process_dataset.shared.risk_construction import (
    SEED,
    TARGET_PROBABILITIES,
    cluster_rate_interval,
    fit_evaluation_evt,
)
from process_dataset.shared.safety_envelope_risk import (
    SafetyEnvelopeRiskOptions,
    oriented_pair_intrusion,
    smoothmax_axis,
    trajectory_safety_envelope_risk_trace,
)
from tools.evt import fit_evt_model

ROOT = Path(__file__).resolve().parents[2]
OPTIONS = SafetyEnvelopeRiskOptions()
FRAMES = 150
STRIDE = 125
STATE_COLUMNS = ("xCenter", "yCenter", "heading", "xVelocity", "yVelocity")
MOTOR_CLASSES = frozenset({"car", "truck", "van", "bus", "truck_bus", "trailer"})
TOPOLOGIES = {"highD": "straight", "exiD": "freeway_merge_diverge",
              "rounD": "roundabout", "inD": "unsignalized_intersection"}


def envelope_score(traces):
    """Aggregate pair traces with the same smooth maximum and exposure as highD."""
    instant = smoothmax_axis(traces, OPTIONS.pair_smooth_beta, axis=0)
    return float(trajectory_safety_envelope_risk_trace(instant, options=OPTIONS, dt_seconds=.04)[-1])


def recording_split(metadata):
    """Split complete videos, with every available site represented in Test."""
    assignments = {}
    for site, rows in metadata.groupby("locationId", sort=True):
        ids = np.random.default_rng(SEED + int(site)).permutation(np.sort(rows.recordingId.to_numpy()))
        heldout = max(1, round(.17 * len(ids)))
        if len(ids) <= heldout:
            raise ValueError(f"Site {site} cannot supply both fit and test recordings")
        assignments.update((int(i), "test") for i in ids[:heldout])
        assignments.update((int(i), "train_val") for i in ids[heldout:])
    return assignments


def interaction_type(ego, other, *, lane_change=False):
    """Label the observed pair geometry at the highest-scoring sample."""
    angle = abs((other[2] - ego[2] + np.pi) % (2 * np.pi) - np.pi)
    if angle >= 5 * np.pi / 6:
        return "opposing"
    if angle >= np.pi / 4:
        return "crossing_or_turning"
    if lane_change or angle >= np.pi / 12:
        return "lane_change_or_oblique"
    dx, dy = other[:2] - ego[:2]
    side = abs(-np.sin(ego[2]) * dx + np.cos(ego[2]) * dy)
    return "parallel_adjacent" if side > 2.2 else "following"


def recording_events(dataset, recording, site, split, *, radius, carriageway_fn=None):
    data = ROOT / "natural_dataset" / dataset / "data"
    meta = pd.read_csv(data / f"{recording:02d}_tracksMeta.csv").set_index("trackId")
    meta = meta.loc[meta["class"].isin(MOTOR_CLASSES) & meta.length.gt(0) & meta.width.gt(0)]
    columns = ["trackId", "frame", *STATE_COLUMNS]
    if carriageway_fn is not None:
        columns.extend(["laneChange", "laneletId"])
        carriageway = carriageway_fn(site)
    else:
        carriageway = {}
    frame = pd.read_csv(data / f"{recording:02d}_tracks.csv", usecols=columns)
    ids, starts, ends, lower, upper, states, dimensions, changes, roads = [], [], [], [], [], [], [], [], []
    for track, rows in frame.loc[frame.trackId.isin(meta.index)].groupby("trackId", sort=False):
        rows = rows.sort_values("frame")
        if (np.diff(rows.frame.to_numpy()) != 1).any():
            continue
        state = rows[list(STATE_COLUMNS)].to_numpy(float)
        if not np.isfinite(state).all():
            continue
        state[:, 2] = np.deg2rad(state[:, 2])
        ids.append(int(track))
        starts.append(int(rows.frame.iloc[0]))
        ends.append(int(rows.frame.iloc[-1]) + 1)
        lower.append(state[:, :2].min(axis=0))
        upper.append(state[:, :2].max(axis=0))
        states.append(state)
        dims = meta.loc[track, ["length", "width"]].to_numpy(float)
        dimensions.append(dims)
        changes.append(rows.laneChange.to_numpy() > 0 if "laneChange" in rows else np.zeros(len(rows), bool))
        roads.append(rows.laneletId.map(carriageway).fillna(-1).to_numpy(int)
                     if carriageway else np.full(len(rows), -1))
    starts, ends, lower, upper = map(np.asarray, (starts, ends, lower, upper))
    records = []
    for i, ego in enumerate(states):
        if len(ego) < FRAMES:
            continue
        nearby = ((starts < ends[i]) & (ends > starts[i])
                  & np.all(upper >= lower[i] - radius, axis=1)
                  & np.all(lower <= upper[i] + radius, axis=1))
        nearby[i] = False
        pairs = []
        for j in np.flatnonzero(nearby):
            left, right = max(starts[i], starts[j]), min(ends[i], ends[j])
            first = slice(left - starts[i], right - starts[i])
            second = slice(left - starts[j], right - starts[j])
            a, b = ego[first], states[j][second]
            distance_sq = np.square(a[:, :2] - b[:, :2]).sum(axis=-1)
            if carriageway:
                c, d = roads[i][first], roads[j][second]
                divided = (c >= 0) & (d >= 0) & (c != d) & (np.cos(a[:, 2] - b[:, 2]) < -.5)
                distance_sq[divided] = np.inf
            if (distance_sq <= radius ** 2).any():
                risk = oriented_pair_intrusion(a, dimensions[i], b, dimensions[j], options=OPTIONS)
                risk[~np.isfinite(distance_sq)] = 0.
                pairs.append((j, left, right, distance_sq, risk))
        for begin in range(starts[i], ends[i] - FRAMES + 1, STRIDE):
            stop = begin + FRAMES
            traces, peak = [], (-1., -np.inf, -1, -1)
            for j, left, right, distance, risk in pairs:
                lo, hi = max(begin, left), min(stop, right)
                block = slice(lo - left, hi - left)
                if lo >= hi or (distance[block] > radius ** 2).all():
                    continue
                trace = np.zeros(FRAMES, np.float32)
                trace[lo - begin:hi - begin] = risk[block]
                best = int(np.lexsort((-distance[block], risk[block]))[-1])
                peak = max(peak, (float(risk[lo - left + best]), -float(distance[lo - left + best]), j, lo + best))
                traces.append(trace)
            if not traces:
                continue
            _, _, j, at = peak
            ai, bj = at - starts[i], at - starts[j]
            change = changes[i][max(0, ai - 25):ai + 26].any() or changes[j][max(0, bj - 25):bj + 26].any()
            records.append({"recording_id": recording, "site_id": site, "split": split, "ego_id": ids[i],
                            "frame": begin, "peak_neighbor_id": ids[j], "peak_frame": at,
                            "neighbor_count": len(traces), "event_risk": envelope_score(np.stack(traces)),
                            "interaction": interaction_type(ego[ai], states[j][bj], lane_change=change)})
    if not records:
        raise ValueError(f"No usable motor-vehicle interaction windows in {dataset}/{recording}")
    return pd.DataFrame(records)


def calibration_rows(events, model):
    test = events.loc[events.split.eq("test")]
    if test.empty or set(test.recording_id) & set(events.loc[~events.split.eq("test"), "recording_id"]):
        raise ValueError("POT calibration requires disjoint nonempty recording splits")
    totals = test.groupby("recording_id").size()
    rows, by_recording = [], []
    for target in TARGET_PROBABILITIES:
        level = model.return_level(1 / target)
        counts = test.event_risk.gt(level).groupby(test.recording_id).sum().reindex(totals.index)
        observed = counts.sum() / len(test)
        lower, upper = cluster_rate_interval(counts, totals)
        rows.append({"target_rate": target, "risk_level": level, "exceedances": int(counts.sum()),
                     "windows": len(test), "recordings": len(totals), "observed_rate": observed,
                     "absolute_error": abs(observed - target), "observed_ci95_lower": lower,
                     "observed_ci95_upper": upper, "gpd_branch": bool(level > model.u)})
        by_recording.extend({"target_rate": target, "recording_id": int(i),
                             "exceedances": int(counts[i]), "windows": int(totals[i])} for i in totals.index)
    return pd.DataFrame(rows), pd.DataFrame(by_recording)


def fit_calibration_model(values):
    model = fit_evaluation_evt(values)
    if model.exceedance_rate <= max(TARGET_PROBABILITIES):
        # All requested levels must lie above the selected POT threshold.
        model = fit_evt_model(
            values, return_periods=tuple(round(1 / p) for p in TARGET_PROBABILITIES),
            min_exceedances=200, max_tail_fraction=.20, max_threshold_candidates=400,
            min_threshold_exceedance_rate=1.05 * max(TARGET_PROBABILITIES), bootstrap_samples=0,
            random_seed=SEED,
        )
    return model


def fit_and_calibrate(events, output):
    fit = events.loc[~events.split.eq("test")]
    model = fit_calibration_model(fit.event_risk)
    model.to_json(output / "evt_train_val.json")
    calibration, recordings = calibration_rows(events, model)
    if not calibration.gpd_branch.all():
        raise ValueError("One or more calibrated levels are outside the fitted GPD tail")
    calibration.to_csv(output / "evt_test_calibration.csv", index=False)
    recordings.to_csv(output / "evt_test_by_recording.csv", index=False)
    return model, calibration


def frozen_highd():
    validation = ROOT / "results/evt/highD/risk_validation"
    report = json.loads((validation / "evt_validation.json").read_text())
    calibration = pd.read_csv(validation / "tail_calibration.csv").query("method == 'pot_gpd'").rename(columns={
        "target_probability": "target_rate", "threshold": "risk_level", "heldout_exceedances": "exceedances",
        "heldout_events": "windows", "observed_probability": "observed_rate",
    })
    calibration["recordings"] = len(report["heldout_recordings"])
    population = json.loads((ROOT / "results/evt/highD/evt_summary.json").read_text())
    return report["fit"], calibration, {
        "fit_recordings": len(report["fit_recordings"]), "fit_windows": report["fit_events"],
        "population_tail_windows": population["num_tail_segments"], "total_recordings": len(report["fit_recordings"])
        + len(report["heldout_recordings"]), "total_windows": report["fit_events"] + report["heldout_events"],
    }
