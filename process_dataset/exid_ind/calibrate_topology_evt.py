"""Calibrate SEI on exiD and inD, then compile the four-topology evidence."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from process_dataset.exid_ind.carriageways import carriageways
from process_dataset.shared.io_utils import load_config
from process_dataset.shared.multi_topology_evt import (
    FRAMES,
    ROOT,
    SEED,
    STRIDE,
    TOPOLOGIES,
    fit_and_calibrate,
    frozen_highd,
    recording_events,
    recording_split,
)
from process_dataset.shared.risk_construction import fit_evaluation_evt, write_json
from tools.dataset_paths import CROSS_DATASETS, evt_calibration_path, evt_directory


def extract_one(job, *, cache, radius):
    dataset, recording, site, split = job
    target = cache / f"{recording:02d}.csv"
    if target.exists():
        frame = pd.read_csv(target)
        if not frame.recording_id.eq(recording).all() or not frame.split.eq(split).all():
            raise ValueError(f"Mismatched recording cache {target}")
        return len(frame)
    frame = recording_events(
        dataset, recording, site, split, radius=radius,
        carriageway_fn=carriageways if dataset == "exiD" else None,
    )
    temporary = target.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(target)
    print(dataset, recording, split, len(frame), flush=True)
    return len(frame)


def extract(dataset, workers):
    root = ROOT / "natural_dataset" / dataset
    metadata = pd.concat([pd.read_csv(p) for p in sorted((root / "data").glob("*_recordingMeta.csv"))], ignore_index=True)
    config = load_config(Path(__file__).with_name("configs.yaml"))[dataset]
    expected = config["recordings"]
    if len(metadata) != expected or not metadata.recordingId.is_unique or not metadata.frameRate.eq(25).all():
        raise ValueError(f"{dataset} does not contain the expected {expected} recordings at 25 Hz")
    assignments = recording_split(metadata)
    directory = evt_directory(dataset)
    cache = directory / "execution"
    directory.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(dataset, int(m.recordingId), int(m.locationId), assignments[m.recordingId]) for m in metadata.itertuples()]
    protocol = {"seed": SEED, "frame_rate_hz": 25, "samples_per_window": FRAMES, "stride_frames": STRIDE,
                "context_radius_m": config["context_radius_m"], "raw_directory": str(root),
                "recordings": {str(recording): {"site": site, "split": split} for _, recording, site, split in jobs},
                "context": "all co-observed motor vehicles entering the radius during the window; missing samples contribute zero",
                "interaction": "observed pair at peak SEI, using relative heading and published lane-change flag when available"}
    if dataset == "exiD":
        protocol["carriageway_context"] = "exclude opposite-heading pairs only when both annotated one-way lanelets are on distinct Lanelet2 carriageways"
    protocol_path = directory / "recording_protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError(f"Recording split changed for {dataset}")
    write_json(protocol_path, protocol)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        counts = list(pool.map(partial(extract_one, cache=cache, radius=config["context_radius_m"]), jobs))
    events = pd.concat([pd.read_csv(cache / f"{i:02d}.csv") for i in assignments], ignore_index=True)
    assert len(events) == sum(counts)
    assert not events.duplicated(["recording_id", "ego_id", "frame"]).any()
    _, calibration = fit_and_calibrate(events, directory)
    population = fit_evaluation_evt(events.event_risk)
    population.to_json(directory / "evt_population.json")
    events["tail"] = events.event_risk.gt(population.u)
    events.groupby(["site_id", "recording_id", "split", "interaction"], sort=True)["tail"].agg(
        windows="size", tail_windows="sum").reset_index().to_csv(directory / "interaction_counts.csv", index=False)
    print(dataset, len(events), int(events["tail"].sum()), calibration.absolute_error.mean(), flush=True)


def topology_summary():
    fit, calibration, population = frozen_highd()
    datasets = {"highD": (fit, calibration, population)}
    segments = pd.read_csv(ROOT / "results/evt/highD/natural_segments.csv", usecols=[
        "recording_id", "event_risk", "num_strict_cutins", "num_lane_changes", "peak_slot_name",
    ])
    highd_threshold = json.loads((ROOT / "results/evt/highD/evt_summary.json").read_text())["u"]
    segments["tail"] = segments.event_risk.gt(highd_threshold)
    segments["interaction"] = segments.peak_slot_name.fillna("unclassified")
    segments.loc[segments.num_lane_changes.gt(0), "interaction"] = "ego_lane_change"
    segments.loc[segments.num_strict_cutins.gt(0), "interaction"] = "strict_cut_in"
    composition = [segments.groupby("interaction")["tail"].agg(windows="size", tail_windows="sum").reset_index().assign(dataset="highD")]
    for dataset in CROSS_DATASETS:
        directory = evt_directory(dataset)
        fit = json.loads((directory / "evt_train_val.json").read_text())
        calibration = pd.read_csv(directory / "evt_test_calibration.csv")
        if dataset == "rounD":
            event = pd.read_csv(directory / "events.csv")
            event["interaction"] = event.topology.map({1: "entry", 2: "circulating", 3: "exit"})
            counts = event.groupby(["recording_id", "split", "interaction"])["tail"].agg(
                windows="size", tail_windows="sum").reset_index()
        else:
            counts = pd.read_csv(directory / "interaction_counts.csv")
        fit_counts = counts.loc[~counts.split.eq("test")]
        datasets[dataset] = (fit, calibration, {
            "fit_recordings": fit_counts.recording_id.nunique(), "fit_windows": int(fit_counts.windows.sum()),
            "population_tail_windows": int(counts.tail_windows.sum()), "total_recordings": counts.recording_id.nunique(),
            "total_windows": int(counts.windows.sum()),
        })
        composition.append(counts.groupby("interaction")[["windows", "tail_windows"]].sum().reset_index().assign(dataset=dataset))
    rows = []
    for name in TOPOLOGIES:
        fit, calibration, population = datasets[name]
        rows.append(calibration[["target_rate", "risk_level", "exceedances", "observed_rate", "absolute_error",
                                 "observed_ci95_lower", "observed_ci95_upper", "gpd_branch"]].assign(
            dataset=name, topology=TOPOLOGIES[name], **population, test_recordings=int(calibration.recordings.iloc[0]),
            test_windows=int(calibration.windows.iloc[0]), pot_u=fit["u"], gpd_xi=fit["xi"], gpd_beta=fit["beta"],
            mean_absolute_error=float(calibration.absolute_error.mean())))
    columns = ["dataset", "topology", "total_recordings", "fit_recordings", "test_recordings", "total_windows",
               "fit_windows", "test_windows", "population_tail_windows", "pot_u", "gpd_xi", "gpd_beta",
               "target_rate", "risk_level", "exceedances", "observed_rate", "absolute_error",
               "observed_ci95_lower", "observed_ci95_upper", "gpd_branch", "mean_absolute_error"]
    calibration_path = evt_calibration_path()
    calibration_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True)[columns].to_csv(calibration_path, index=False)
    pd.concat(composition, ignore_index=True)[["dataset", "interaction", "windows", "tail_windows"]].to_csv(
        calibration_path.parent / "interaction_counts.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("exiD", "inD", "summary"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.stage == "summary":
        topology_summary()
    else:
        extract(args.stage, args.workers)
