"""Fit a case-level correction for heavy-vehicle bias after background screening."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import sha256


def heavy_share(classes):
    return float(np.count_nonzero(classes) / len(classes))


def probability(scene, stratum):
    log_weight = stratum["slope"] * heavy_share(scene.classes) - stratum["max_log_weight"]
    return float(np.exp(min(0., log_weight)))


def motion_cell(kind, reference):
    ego = reference[0]
    if kind == "natural":
        return int(wrap(ego[-1, 2] - ego[0, 2]) > np.deg2rad(30.))
    stopped = ego[:, 3] < .5
    if stopped[0]:
        return int(not stopped.all())
    return 2 * int(stopped.any())


def fit_maneuvers(pilot, observed):
    """Set six-second maneuver weights from matched Train and Val support."""
    data = pd.read_csv(observed).query("qualified")
    support = json.loads(observed.with_suffix(".json").read_text())
    if support["dataset"] != "inD" or support["scope"] != "Train and Val observed windows":
        raise ValueError("Intersection maneuver calibration requires physically admitted inD Train and Val windows")
    weights, hashes = {}, {str(observed): sha256(observed)}
    control = None
    for kind, cells in (("tail", 3), ("natural", 2)):
        receipt, instances, references = (pilot / f"{kind}{suffix}" for suffix in (".json", "_instances.json", "_references.npz"))
        header = json.loads(receipt.read_text())
        if (not header["passed"] or header["dataset"] != "inD" or sha256(instances) != header["instances_sha256"]
                or sha256(references) != header["references_sha256"]):
            raise ValueError(f"Invalid physical pilot for {kind}")
        if control is not None and control != header["control"]:
            raise ValueError("Intersection cohorts must share the same physical control")
        control = header["control"]
        pilot_sizes = json.loads(instances.read_text())
        with np.load(references, allow_pickle=False) as traces:
            synthetic = pd.DataFrame([(row["scene"]["topology"], motion_cell(kind, ref))
                                      for row, ref in zip(pilot_sizes, traces["references"], strict=True)],
                                     columns=["topology", "cell"])
        sample = data.loc[data.source.eq(kind)].copy()
        if kind == "natural":
            sample["cell"] = sample.turn_left_share.astype(int)
        else:
            sample["cell"] = (sample.focal_start_from_stop_share + 2 * sample.focal_stops_in_window_share).astype(int)
        parent = np.bincount(sample.cell, minlength=cells)
        prior = 3. * (parent + .5) / (parent.sum() + .5 * cells)
        weights[kind] = []
        for i, rows in sample.groupby("topology"):
            count = np.bincount(rows.cell, minlength=cells)
            actual = np.bincount(synthetic.loc[synthetic.topology.eq(i), "cell"], minlength=cells)
            goal = (count + prior) / (len(rows) + prior.sum())
            generated = (actual + .5) / (actual.sum() + .5 * cells)
            scale = goal / generated
            weights[kind].append({"topology": int(i), "observed_counts": count.tolist(), "pilot_counts": actual.tolist(),
                                  "target_probability": goal.tolist(), "acceptance": (scale / scale.max()).tolist()})
        hashes.update({str(path): sha256(path) for path in (receipt, instances, references)})
    return {"dataset": "inD", "control": control, "strata": weights, "input_sha256": hashes,
            "categories": {"tail": ["other", "starts_from_stop", "slows_to_stop"], "natural": ["other", "left_turn"]}}


def fit(panel):
    """Estimate the distortion under the same earlier physical intake."""
    observed = panel / "observed_background_support.csv"
    intake_path = panel / "observed_background_support.json"
    pilot_path = panel / "tail_instances.json"
    pilot_receipt_path = panel / "tail.json"
    intake = json.loads(intake_path.read_text())
    pilot = json.loads(pilot_receipt_path.read_text())
    if (intake["scope"] != "Train and Val observed windows" or intake["dataset"] != pilot["dataset"]
            or sha256(pilot_receipt_path) != intake["panel_receipt_sha256"]["tail"]
            or sha256(pilot_path) != pilot["instances_sha256"]):
        raise ValueError("Heavy-vehicle correction requires same-intake Train and Val observations")
    measured = pd.read_csv(observed).query("qualified and source == 'tail'")
    data = json.loads(pilot_path.read_text())
    if not data or set(measured.topology) != {r["scene"]["topology"] for r in data}:
        raise ValueError("Both cohorts must cover each topology")
    parent_mean = measured.heavy_share.mean()
    summary = []
    for topology, group in measured.groupby("topology"):
        shares = np.array([heavy_share(r["scene"]["classes"]) for r in data if r["scene"]["topology"] == topology])
        n = len(group)
        source_average = group.heavy_share.mean()
        target = (n * source_average + 3. * parent_mean) / (n + 3.)

        def residual(slope):
            return np.average(shares, weights=np.exp(slope * shares)) - target

        left, right = -24., 24.
        if residual(left) > 0.:
            slope = left
        elif residual(right) < 0.:
            slope = right
        else:
            slope = float(brentq(residual, left, right))
        maximum = max(0., float(np.max(slope * shares)))
        summary.append({"topology": int(topology), "observed_windows": n, "pilot_windows": len(shares),
                        "observed_heavy_share": float(source_average), "target_heavy_share": float(target),
                        "pilot_heavy_share": float(shares.mean()), "slope": slope, "max_log_weight": maximum})
    return {"dataset": pilot["dataset"], "strata": summary, "source_equivalent_n": 3, "control": pilot["control"],
            "input_sha256": {path.name: sha256(path) for path in (observed, intake_path, pilot_path, pilot_receipt_path)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--maneuver-observations", type=Path)
    args = parser.parse_args()
    if args.maneuver_observations is None:
        result = fit(args.pilot)
        path = args.pilot / "heavy_share_calibration.json"
    else:
        result = fit_maneuvers(args.pilot, args.maneuver_observations)
        path = args.pilot / "maneuver_calibration.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path)
