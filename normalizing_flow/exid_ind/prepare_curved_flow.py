"""Prepare three-stage training arrays with Train-only normalization inputs."""

from tools.dataset_paths import world_component

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import argparse
from pathlib import Path
import json

import numpy as np

from normalizing_flow.exid_ind.curved_conditions import (
    C0_DIM, K_DIM, Observations, constrain_knots, context, domain_run, project_initial,
)
from normalizing_flow.exid_ind.relational_coordinates import encode_start
from process_dataset.exid_ind.curved_slots import CLASSES, SLOTS
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import relocated_source_digest
from tools.dataset_paths import MAPPED_EXIT_WORLD


def recording_arrays(dataset, run, speed_limit, coordinates, group):
    number, rows = group
    observations = Observations(dataset, run)
    count, topo_count = len(rows), len(observations.strata)
    c0 = np.zeros((count, SLOTS, C0_DIM), np.float32)
    k = np.zeros((count, SLOTS, K_DIM), np.float32)
    projected = np.zeros_like(c0)
    size = np.zeros((count, SLOTS, 2), np.float32)
    active = np.zeros((count, SLOTS), bool)
    valid = np.zeros(count, bool)
    structures, contexts = [], []
    for i, row in enumerate(rows.itertuples(index=False)):
        scene, _, _ = observations.scene(number, row.slot_index)
        n = len(scene.route_keys)
        active[i, :n] = True
        c0[i, :n] = encode_start(scene, scene.c0) if coordinates == "relative" else scene.c0
        size[i, :n] = scene.size
        structures.append([[key, int(anchor), int(kind), int(first), int(last)]
                           for key, anchor, kind, (first, last) in zip(
                               scene.route_keys, scene.anchors, scene.classes, scene.activity, strict=True)])
        contexts.append(context(scene, topo_count))
        corrected = project_initial(scene, speed_limit=speed_limit)
        if corrected is not None:
            valid[i] = True
            projected[i, :n] = encode_start(corrected, corrected.c0) if coordinates == "relative" else corrected.c0
            targets = scene.knots()
            targets[:, 0, 0] = corrected.initial_s()
            axes = np.diff(np.maximum.accumulate(targets[..., 0], axis=1), axis=1)
            k[i, :n] = constrain_knots(corrected, np.column_stack((axes, targets[:, 1:, 1]))).k
    directory = world_component(Path(run), "normalizing_flow") / "observations"
    path = directory / f"{number:02d}"
    arrays = dict(c0=c0, k=k, projected=projected, size=size, active=active, valid=valid, context=np.stack(contexts))
    temp = path.with_suffix(".part.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path.with_suffix(".npz"))
    path.with_suffix(".json").write_text(json.dumps(structures, separators=(",", ":")) + "\n")
    return int(number), int(valid.sum()), count


def train_observed_speeds(observations, rows):
    bank = []
    train = rows.loc[rows.split.eq("train")]
    for number, group in train.groupby("recording_id"):
        state, _, _, _, frames, classes = observations.recording(number)
        indices = group.slot_index.to_numpy()
        actor = classes[indices] >= 0
        i, j = np.nonzero(actor)
        start = frames[indices[i], j, 0]
        bank.extend(np.linalg.norm(state[indices[i], j, start, 3:5], axis=1).tolist())
    if not bank or set(train.recording_id.unique()) != {
            int(i) for i, row in observations.split["recordings"].items() if row["split"] == "train"}:
        raise ValueError("Every Train recording must contribute observed speed")
    return float(np.nextafter(np.float32(max(bank)), np.float32(np.inf)))


def prepare(observations, workers, coordinates=None):
    if coordinates is None:
        relative = observations.split.get("revised_geometry", False) or observations.run.name == "traffic_world_relational"
        coordinates = "relative" if relative else "absolute"
    rows = observations.windows
    threshold = json.loads((observations.run / "slots/inputs.json").read_text())["threshold"]
    rows = rows.loc[rows.slot_index.ge(0)].copy()
    rows["tail_eligible"] = rows["tail"] & rows.retained_peak & rows.slot_risk.gt(threshold)
    rows = rows.loc[rows.split.ne("test") | rows.tail_eligible].copy()
    rows["topology"] = [observations.topologies[s, v] for s, v in zip(rows.site_id, rows.variant)]
    rows = rows.sort_values(["recording_id", "slot_index"])
    rows["record_index"] = rows.groupby("recording_id").cumcount()
    destination = world_component(observations.run, "normalizing_flow") / "observations"
    destination.mkdir(parents=True, exist_ok=True)
    protocol = {
        "slot_manifest_sha256": sha256(observations.run / "slots/inputs.json"),
        "slot_windows_sha256": sha256(observations.run / "slots/windows.csv"),
        "conditions_source_sha256": sha256(Path(__file__).with_name("curved_conditions.py")),
        "preparation_source_sha256": sha256(Path(__file__)),
        "classes": list(CLASSES[observations.dataset]), "dataset": observations.dataset,
        "coordinates": coordinates,
    }
    manifest = destination / "inputs.json"
    if manifest.is_file():
        existing = json.loads(manifest.read_text())
        expected = existing["protocol"].copy()
        for key, source in (("conditions_source_sha256", "curved_conditions.py"),
                            ("preparation_source_sha256", "prepare_curved_flow.py")):
            expected[key] = relocated_source_digest(Path(__file__).with_name(source), expected[key])
        if expected != protocol:
            raise ValueError("Existing Flow inputs differ from current slot evidence")
        speed_limit = existing["train_speed_limit_mps"]
    else:
        speed_limit = train_observed_speeds(observations, rows)
        manifest.write_text(json.dumps({"protocol": protocol, "train_speed_limit_mps": speed_limit}, indent=2) + "\n")
    jobs = [(number, group) for number, group in rows.groupby("recording_id")
            if not all((destination / f"{number:02d}.{ext}").is_file() for ext in ("npz", "json"))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fn = partial(recording_arrays, observations.dataset, observations.run, speed_limit, coordinates)
        for number, valid, total in pool.map(fn, jobs):
            print(f"recording {number:02d}: {valid}/{total} legal conditional starts", flush=True)
    rows.to_csv(destination / "rows.csv", index=False)
    return speed_limit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(CLASSES))
    parser.add_argument("--run", default=MAPPED_EXIT_WORLD)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--coordinates", choices=("absolute", "relative"))
    args = parser.parse_args()
    prepare(Observations(args.dataset, domain_run(args.dataset, args.run)), args.workers, args.coordinates)
