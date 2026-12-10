"""Compare source-window risk rankings and audit losses in the frozen rounD slots."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import shapely

from hierarchical_world_model.src.core.utils import file_sha256
from process_dataset.rounD.config import EVT, SEED, N
from process_dataset.rounD.events import process_recording
from process_dataset.rounD.road import MAP
from process_dataset.shared.geometry import corners, wrap
from process_dataset.shared.multi_topology_evt import (
    OPTIONS,
    envelope_score,
    fit_and_calibrate,
)
from process_dataset.shared.risk_construction import cluster_rate_interval
from process_dataset.shared.safety_envelope_risk import oriented_box_gap, smoothmax_axis
from tools.artifact_paths import PROJECT_ROOT

SOURCE = EVT
OUTPUT = EVT / "comparison"
DT = .04
CLOSE_GAP = 2.
SUSTAINED_S = .5
OBLIQUE_ANGLE = (45., 150.)
SENSITIVITY_GAPS = (.5, 1., CLOSE_GAP)
METHODS = {
    "random": ("random_order", True),
    "ttc": ("minimum_ttc_s", True),
    "distance": ("minimum_center_distance_m", True),
    "peak": ("envelope_peak", False),
    "full": ("event_risk", False),
}
TOPOLOGIES = {1: "entry", 2: "circulating", 3: "exit"}


def longest_run(mask):
    breaks = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return np.diff(breaks)[::2].max(initial=0)


def pair_endpoints(ego, other, ego_size, other_size):
    """Measure observed clearance and compute the conventional following baseline."""
    delta = other[:, :2] - ego[:, :2]
    cosine, sine = np.cos(ego[:, 2]), np.sin(ego[:, 2])
    longitudinal = delta[:, 0] * cosine + delta[:, 1] * sine
    lateral = -delta[:, 0] * sine + delta[:, 1] * cosine
    longitudinal -= (ego_size[0] + other_size[0]) / 2
    relative_velocity = ego[:, 3:5] - other[:, 3:5]
    closing = relative_velocity[:, 0] * cosine + relative_velocity[:, 1] * sine
    angle = np.rad2deg(np.abs(wrap(other[:, 2] - ego[:, 2])))
    following = ((longitudinal > 0) & (np.abs(lateral) < (ego_size[1] + other_size[1]) / 2)
                 & (angle <= 15.) & (closing > .05))
    ttc = np.divide(longitudinal, closing, out=np.full(ego.shape[0], np.inf), where=following)
    gap = oriented_box_gap(ego[:, :3], ego_size, other[:, :3], other_size)
    close = gap <= CLOSE_GAP
    oblique = close & (angle >= OBLIQUE_ANGLE[0]) & (angle < OBLIQUE_ANGLE[1])
    return (float(ttc.min()), float(np.linalg.norm(delta, axis=1).min()), float(gap.min()),
            close, int(longest_run(close)), int(oblique.sum()), float(angle[close].max(initial=0.)))


def exact_close_labels(ego, other, ego_size, other_size):
    """Sensitivity labels from the Euclidean distance between observed footprints."""
    gap = oriented_box_gap(ego, ego_size, other, other_size)
    # A positive separating-axis gap lower-bounds the polygon distance. Zero
    # and overlap need no refinement for positive close-distance thresholds.
    nearby_disjoint = (gap > 0) & (gap <= max(SENSITIVITY_GAPS))
    if nearby_disjoint.any():
        first = shapely.polygons(corners(ego[nearby_disjoint], ego_size))
        second = shapely.polygons(corners(other[nearby_disjoint], other_size))
        gap[nearby_disjoint] = shapely.distance(first, second)
    angle = np.rad2deg(np.abs(wrap(other[:, 2] - ego[:, 2])))
    oblique = (angle >= OBLIQUE_ANGLE[0]) & (angle < OBLIQUE_ANGLE[1])
    return np.asarray([((oblique & (gap <= cutoff)).any(), longest_run(gap <= cutoff) * DT >= SUSTAINED_S)
                       for cutoff in SENSITIVITY_GAPS])


def sensitivity_column(endpoint, cutoff):
    return f"exact_{endpoint}_{cutoff:g}m".replace(".", "p")


def audit_recording(job, *, threshold):
    recording, split = job
    windows, causes = [], []

    def audit(row, ego, ego_size, pairs, traces, represented, omitted):
        anchor = row["frame"]
        measures, close_by_frame = [], np.zeros(N, bool)
        exact_labels = np.zeros((len(SENSITIVITY_GAPS), 2), bool)
        for _, _, start, track, size, _ in pairs:
            left, right = max(anchor, start), min(anchor + N, start + len(track))
            step = slice(left - anchor, right - anchor)
            neighbor = track[left - start:right - start]
            measure = pair_endpoints(ego[step], neighbor, ego_size, size)
            exact_labels |= exact_close_labels(ego[step, :3], neighbor[:, :3], ego_size, size)
            close_by_frame[step] |= measure[3]
            measures.append(measure)
        lost = row["event_risk"] > threshold >= row["slot_risk"]
        if lost:
            deficits = {}
            for i, (other, critical, start, track, _, on_road) in enumerate(pairs):
                reason = omitted.get(i, "clipped_observed_support")
                missing_frames = int(np.count_nonzero(traces[i] > represented[i]))
                if not missing_frames and i not in omitted:
                    continue
                deficits.setdefault(reason, []).append(i)
                causes.append({"event_id": row["event_id"], "neighbor_id": other, "reason": reason,
                               "overlap_frames": min(anchor + N, start + len(track)) - max(anchor, start),
                               "critical_frame": critical, "critical_box_on_map": bool(on_road[critical - start]),
                               "pair_peak": float(traces[i].max()), "missing_positive_frames": missing_frames})
            for reason, indices in deficits.items():
                restored = represented.copy()
                restored[indices] = np.asarray(traces)[indices]
                row[f"loss_{reason}"] = bool((restored > represented).any())
                row[f"restores_tail_{reason}"] = envelope_score(restored) > threshold
        instant = smoothmax_axis(np.asarray(traces), OPTIONS.pair_smooth_beta, axis=0)
        row.update(minimum_ttc_s=min(pair[0] for pair in measures),
                   minimum_center_distance_m=min(pair[1] for pair in measures),
                   minimum_rotated_gap_m=min(pair[2] for pair in measures),
                   close_exposure_s=float(close_by_frame.sum() * DT),
                   longest_pair_close_s=max(pair[4] for pair in measures) * DT,
                   oblique_close_frames=max(pair[5] for pair in measures),
                   max_close_heading_deg=max(pair[6] for pair in measures),
                   envelope_peak=float(instant.max()))
        for cutoff, (oblique, sustained) in zip(SENSITIVITY_GAPS, exact_labels, strict=True):
            row[sensitivity_column("oblique_close", cutoff)] = oblique
            row[sensitivity_column("sustained_close", cutoff)] = sustained
        windows.append(row)

    process_recording(recording, split, window_audit=audit)
    return windows, causes


def compare(events, fraction):
    events = events.sort_values("event_id").reset_index(drop=True)
    events["random_order"] = np.random.default_rng(SEED).permutation(len(events))
    events["oblique_close"] = events.oblique_close_frames.gt(0)
    events["sustained_close"] = events.longest_pair_close_s.ge(SUSTAINED_S)
    events["observed_extreme"] = events.oblique_close | events.sustained_close
    comparison, differences, selections, recordings = [], [], [], []
    endpoints = ("oblique_close", "sustained_close", "observed_extreme")
    for scope, scope_rows in (("population", events), ("heldout", events.loc[events.split.eq("test")])):
        for topology, cohort in [("all", scope_rows), *scope_rows.groupby("maneuver", sort=True)]:
            budget = max(1, round(len(cohort) * fraction))
            totals = cohort.groupby("recording_id").size()
            selections_by_method = {}
            for method, (score, ascending) in METHODS.items():
                selected = cohort.sort_values([score, "event_id"], ascending=[ascending, True]).head(budget)
                selections_by_method[method] = selected
                selections.append(selected[["event_id"]].assign(scope=scope, maneuver=topology, method=method))
                per_recording = pd.DataFrame({"windows": totals,
                                             "selected": selected.groupby("recording_id").size().reindex(totals.index, fill_value=0)})
                metrics = {"scope": scope, "maneuver": topology, "method": method, "budget": budget,
                           "windows": len(cohort), "recordings": len(totals),
                           "minimum_rotated_gap_median_m": selected.minimum_rotated_gap_m.median(),
                           "close_exposure_mean_s": selected.close_exposure_s.mean(),
                           "longest_pair_close_mean_s": selected.longest_pair_close_s.mean()}
                for endpoint in endpoints:
                    hits, eligible = int(selected[endpoint].sum()), int(cohort[endpoint].sum())
                    metrics[f"{endpoint}_hits"] = hits
                    metrics[f"{endpoint}_eligible"] = eligible
                    metrics[f"{endpoint}_precision"] = hits / budget
                    metrics[f"{endpoint}_recall"] = hits / eligible if eligible else np.nan
                    per_recording[f"{endpoint}_eligible"] = cohort.groupby("recording_id")[endpoint].sum()
                    per_recording[f"{endpoint}_hits"] = selected.groupby("recording_id")[endpoint].sum().reindex(totals.index, fill_value=0)
                comparison.append(metrics)
                recordings.append(per_recording.reset_index().assign(scope=scope, maneuver=topology, method=method))
            for method, selected in selections_by_method.items():
                if method == "full":
                    continue
                for endpoint in endpoints:
                    full, control = selections_by_method["full"], selected
                    counts = cohort.groupby("recording_id")[endpoint].sum()
                    delta = (full.groupby("recording_id")[endpoint].sum().reindex(totals.index, fill_value=0)
                             - control.groupby("recording_id")[endpoint].sum().reindex(totals.index, fill_value=0))
                    lower, upper = cluster_rate_interval(delta, counts) if counts.sum() else (np.nan, np.nan)
                    differences.append({"scope": scope, "maneuver": topology, "control": method,
                                        "endpoint": endpoint, "hit_difference": int(delta.sum()),
                                        "recall_difference": delta.sum() / counts.sum() if counts.sum() else np.nan,
                                        "recall_difference_ci95_lower": lower,
                                        "recall_difference_ci95_upper": upper})
    return (events, pd.DataFrame(comparison), pd.DataFrame(differences),
            pd.concat(selections, ignore_index=True), pd.concat(recordings, ignore_index=True))


def distance_sensitivity(events, selections):
    """Score the same selected windows under the full grid of exact gap labels."""
    rows = []
    indexed = events.set_index("event_id")
    for (scope, maneuver), membership in selections.groupby(["scope", "maneuver"], sort=True):
        cohort = indexed if scope == "population" else indexed.loc[indexed.split.eq("test")]
        if maneuver != "all":
            cohort = cohort.loc[cohort.maneuver.eq(maneuver)]
        for cutoff in SENSITIVITY_GAPS:
            for endpoint in ("oblique_close", "sustained_close"):
                labels = cohort[sensitivity_column(endpoint, cutoff)]
                eligible = int(labels.sum())
                for method, selected in membership.groupby("method", sort=True):
                    hits = int(labels.loc[selected.event_id].sum())
                    rows.append(dict(scope=scope, maneuver=maneuver, gap_m=cutoff, endpoint=endpoint,
                                     method=method, selected=len(selected), eligible=eligible, hits=hits,
                                     recall=hits / eligible if eligible else np.nan))
    return pd.DataFrame(rows)


def load_inputs():
    assets = json.loads((SOURCE / "recording_inputs.json").read_text())
    if file_sha256(SOURCE / "events.csv") != assets["events_sha256"] or file_sha256(MAP) != assets["map_sha256"]:
        raise ValueError("Frozen event manifest or Lanelet2 source has changed")
    for recording, item in assets["recordings"].items():
        raw = PROJECT_ROOT / "natural_dataset/rounD/data"
        for name, digest in item["sha256"].items():
            if file_sha256(raw / name) != digest:
                raise ValueError(f"Frozen recording {recording} input has changed: {name}")
    frozen = pd.read_csv(SOURCE / "events.csv")
    threshold = json.loads((SOURCE / "evt_population.json").read_text())["u"]
    splits = json.loads((SOURCE / "recording_split.json").read_text())["splits"]
    return assets, frozen, threshold, splits


def run(workers):
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select the experiment with FITWMAMS_ROUND_RUN=traffic_world")
    assets, frozen, threshold, splits = load_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fraction = assets["events_tail"] / assets["events_total"]
    protocol = {
        "seed": SEED, "source_events_sha256": assets["events_sha256"], "splits": splits,
        "fixed_budget_fraction": fraction, "source_pot_threshold": threshold,
        "ranking": "Fixed top fraction per scope and maneuver, nearest integer with at least one where nonempty; event ID breaks ties.",
        "ttc": "Closing speed along ego heading, positive front bumper gap, lateral footprint overlap, heading difference <=15 deg.",
        "distance": "Minimum Euclidean center distance over co-observed motor pairs.",
        "close_gap_m": CLOSE_GAP, "sustained_close_min_s": SUSTAINED_S,
        "oblique_close_heading_deg": OBLIQUE_ANGLE,
        "observed_extreme": "Oblique close or continuous close with the same observed vehicle; independent of ranking scores.",
        "comparison_ci": "95% paired recording-cluster percentile interval on fixed selected event membership.",
        "recall_criteria": "Compare full vs controls on entry oblique recall and pooled sustained recall in both scopes; require positive hit differences to confirm both advantages.",
        "distance_sensitivity": {"exploratory": True, "gap_m": SENSITIVITY_GAPS,
                                 "geometry": "Shortest Euclidean polygon distance between observed oriented footprints.",
                                 "selection": "Reuse all original selected windows; keep the duration and angle cutoffs and the formal decision fixed."},
    }
    (OUTPUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    jobs = [(recording, split) for split, recordings in splits.items() for recording in recordings]
    windows, causes = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, batch in zip(jobs, pool.map(partial(audit_recording, threshold=threshold), jobs)):
            windows.extend(batch[0])
            causes.extend(batch[1])
            print(f"Recording {job[0]:02d}: {len(batch[0])} windows", flush=True)
    events = pd.DataFrame(windows)
    pd.testing.assert_frame_equal(events[frozen.columns.drop(["recording_index", "tail"])].set_index("event_id").sort_index(),
                                  frozen.drop(columns=["recording_index", "tail"]).set_index("event_id").sort_index())
    events["maneuver"] = events.topology.map(TOPOLOGIES)
    events["source_tail"] = events.event_risk.gt(threshold)
    events["retained_tail"] = events.source_tail & events.slot_risk.gt(threshold)
    source_tail = events.loc[events.source_tail].copy()
    if (len(source_tail), int(source_tail.retained_tail.sum())) != (assets["events_tail"], assets["source_tail_retained"]):
        raise ValueError("Replay did not reproduce the frozen tail representation")
    source_tail["neighbor_density"] = pd.cut(source_tail.visible_neighbors, [0, 3, 6, np.inf], labels=["1–3", "4–6", "7+"])
    for grouping in (["split", "maneuver", "neighbor_density"], ["maneuver", "neighbor_density"], ["recording_id"]):
        summary = (source_tail.groupby(grouping, observed=True).retained_tail
                   .agg(source_tail="size", retained="sum", retention_rate="mean").reset_index())
        summary["lost"] = summary.source_tail - summary.retained
        summary.to_csv(OUTPUT / ("slot_retention_by_" + "_".join(grouping) + ".csv"), index=False)
    lost = source_tail.loc[~source_tail.retained_tail].copy()
    flags = lost.filter(regex=r"^(loss_|restores_tail_)").columns
    lost[flags] = lost[flags].eq(True)
    lost.to_csv(OUTPUT / "slot_losses.csv", index=False)
    actor_causes = pd.DataFrame(causes)
    actor_causes.to_csv(OUTPUT / "slot_loss_actors.csv", index=False)
    cause_rows = []
    for reason, group in actor_causes.groupby("reason"):
        actual_loss = group.loc[group.missing_positive_frames.gt(0)]
        cause_rows.append({"reason": reason, "affected_windows": group.event_id.nunique(), "affected_actors": len(group),
                           "windows_with_positive_risk_loss": actual_loss.event_id.nunique(),
                           "windows_back_above_pot_if_reason_alone_restored": int(lost[f"restores_tail_{reason}"].eq(True).sum()),
                           "actors_critical_footprint_off_map": int((~group.critical_box_on_map).sum())})
    pd.DataFrame(cause_rows).to_csv(OUTPUT / "slot_loss_causes.csv", index=False)

    events, comparison, differences, selections, recordings = compare(events.drop(columns=flags), fraction)
    events.to_csv(OUTPUT / "window_endpoints.csv", index=False)
    comparison.to_csv(OUTPUT / "risk_comparison.csv", index=False)
    differences.to_csv(OUTPUT / "risk_comparison_paired.csv", index=False)
    recordings.to_csv(OUTPUT / "risk_comparison_by_recording.csv", index=False)
    selections.to_csv(OUTPUT / "ranked_selections.csv", index=False)
    distance_sensitivity(events, selections).to_csv(OUTPUT / "exact_distance_sensitivity.csv", index=False)
    with TemporaryDirectory() as directory:
        refit = Path(directory)
        _, calibration = fit_and_calibrate(events, refit)
        for name in ("evt_test_calibration.csv", "evt_test_by_recording.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(refit / name), pd.read_csv(SOURCE / name))
    primary = differences.loc[((differences.maneuver == "entry") & (differences.endpoint == "oblique_close"))
                              | ((differences.maneuver == "all") & (differences.endpoint == "sustained_close"))]
    failed = primary.loc[primary.hit_difference.le(0), ["scope", "maneuver", "control", "endpoint", "hit_difference"]]
    result = {"status": "pass" if failed.empty else "fail", "failed_primary_contrasts": failed.to_dict("records"),
              "calibration_mae_pp": 100 * calibration.absolute_error.mean(),
              "source_tail": len(source_tail), "retained_tail": int(source_tail.retained_tail.sum()),
              "lost_tail": len(lost), "tail_retention_rate": float(source_tail.retained_tail.mean())}
    (OUTPUT / "evt_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
