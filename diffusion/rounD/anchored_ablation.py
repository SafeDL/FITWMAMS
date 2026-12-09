"""Val-only diagnosis of knot anchoring and map-supported residual decoding."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from diffusion.rounD.ablation import OUTPUT, ZERO, conditioned_residual, graph, outcome, summarize
from diffusion.rounD.reference import SAMPLES, References, curved_reference
from hierarchical_world_model.rounD.reference_feasibility import first_boundary_failure
from hierarchical_world_model.rounD.world import Control
from normalizing_flow.rounD.conditions import KNOTS, observation, observed_frames, read_events
from normalizing_flow.rounD.staged_flow import BASELINES
from process_dataset.rounD.config import RESULTS, HISTORY, N, SEED, WORK

CANDIDATES = {"pchip": (0., False), "anchored025": (.25, False), "anchored050": (.50, False),
              "anchored_supported025": (.25, True), "anchored_supported050": (.50, True)}

from tools.dataset_paths import world_component


DIFFUSION_RESULTS = world_component(RESULTS, "diffusion")


def anchored_residual(scene, residual):
    """Reduce between-knot oscillation and taper corrections at interpolation anchors."""
    correction = gaussian_filter1d(residual, 1.20, axis=1, mode="nearest")
    for i, (first, last) in enumerate(scene.activity[1:]):
        anchors = first + KNOTS * (last - first) / (N - 1)
        distance = np.abs(SAMPLES[:, None] - anchors).min(axis=1)
        support = (SAMPLES > first) & (SAMPLES < last)
        correction[i] *= ((1. - np.exp(-np.square(distance / 7.))) * support)[:, None]
    return correction


def supported_residual(scene, base, proposal, control):
    """Keep the local PCHIP reference when a residual introduces road infeasibility."""
    output = proposal.copy()
    for i in range(1, len(scene.routes)):
        if first_boundary_failure(scene, i, proposal[i], control) >= 0 and first_boundary_failure(scene, i, base[i], control) < 0:
            output[i] = base[i]
    return output


def measure(job):
    event, residual, control, candidates = job
    scene, state, _ = observation(event, graph())
    truth = state[1:len(scene.routes), HISTORY:HISTORY + N]
    observed = observed_frames(event)[1:len(scene.routes), HISTORY:HISTORY + N]
    base = curved_reference(scene, ZERO)
    correction = anchored_residual(scene, residual)
    output = []
    for arm, (strength, preserve) in candidates.items():
        reference = curved_reference(scene, strength * correction) if strength else base
        if preserve:
            reference = supported_residual(scene, base, reference, control)
        output.append(outcome(event, scene, truth, observed, reference, control, arm))
    return output


def test_candidates(output, model_hash, control_hash):
    report = json.loads((output / "anchored_val_protocol.json").read_text())
    if (report["weight_sha256"], report["control_sha256"]) != (model_hash, control_hash):
        raise ValueError("Anchored decoder Val inputs have changed")
    measures = pd.read_csv(output / "anchored_val_summary.csv").set_index("arm")
    base = measures.loc["pchip"]
    improved = measures[(measures.ade_m < base.ade_m) &
                        (measures.tracking_window_on_road > base.tracking_window_on_road)].copy()
    if improved.empty:
        raise ValueError("No anchored decoder improved both ADE and tracking on Val")
    improved["physical_selection"] = [CANDIDATES[name][1] for name in improved.index]
    chosen = improved.sort_values(["physical_selection", "ade_m", "tracking_window_on_road"],
                                  ascending=[True, True, False]).index[0]
    strength, supported = CANDIDATES[chosen]
    selected = {"pchip": CANDIDATES["pchip"], chosen: (strength, supported)}
    if supported:
        # Also keep the unselected-residual arm to isolate the map selection.
        pure = next(name for name, settings in CANDIDATES.items() if settings == (strength, False))
        selected[pure] = CANDIDATES[pure]
    write_json(output / "anchored_test_freeze.json", {"selected": chosen, "arms": selected, "weight_sha256": model_hash,
               "control_sha256": control_hash, "val_summary_sha256": file_hash(output / "anchored_val_summary.csv"),
               "decision": "Prefer a pure anchored residual if it improves both endpoints on Val; evaluate map-supported and pure separately otherwise."})
    return selected


def run(device, workers, scope):
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select FITWMAMS_ROUND_RUN=traffic_world")
    source = BASELINES / "reference_tracking.json"
    control = Control(**json.loads(source.read_text())["control"])
    weight_hash, control_hash = file_hash(DIFFUSION_RESULTS / "reference_diffusion.pt"), file_hash(source)
    modes = CANDIDATES if scope == "val" else test_candidates(OUTPUT, weight_hash, control_hash)
    rows = read_events().query('split == @scope')
    records = [SimpleNamespace(**row) for row in rows.to_dict("records")]
    data = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        model = References(device)
        for offset in range(0, len(records), 96):
            batch = records[offset:offset + 96]
            scenes = [observation(event, graph())[0] for event in batch]
            residuals = conditioned_residual(model, scenes, [event.event_id for event in batch])
            jobs = [(event, residual, control, modes) for event, residual in zip(batch, residuals, strict=True)]
            for output in pool.map(measure, jobs, chunksize=2):
                data.extend(output)
            if offset == 0 or (offset // 96 + 1) % 5 == 0 or offset + 96 >= len(records):
                print(f"{scope} anchored decoder: {min(offset + 96, len(records))}/{len(records)}", flush=True)
    pairs = pd.DataFrame(data)
    summary = summarize(pairs)
    pairs.to_csv(OUTPUT / f"anchored_{scope}_pairs.csv", index=False)
    summary.to_csv(OUTPUT / f"anchored_{scope}_summary.csv", index=False)
    by_recording = pd.concat([summarize(items).assign(recording_id=recording)
                              for recording, items in pairs.groupby("recording_id")], ignore_index=True)
    by_recording.to_csv(OUTPUT / f"anchored_{scope}_by_recording.csv", index=False)
    write_json(OUTPUT / f"anchored_{scope}_protocol.json", {
        "seed": SEED, "split": scope, "recordings": sorted(rows.recording_id.unique().tolist()),
        "windows": len(rows), "candidates": modes,
        "weight_sha256": weight_hash, "control_sha256": control_hash,
        "rationale": "Reduce residual perturbations around the nominal soft knots. Supported variants may keep the PCHIP trajectory if map-only actor tracking is infeasible under the learned correction.",
    })
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--scope", choices=("val", "test"), default="val")
    args = parser.parse_args()
    run(args.device, args.workers, args.scope)
