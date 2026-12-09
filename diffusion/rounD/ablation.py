"""Select the roundabout residual scale on Val and measure factual errors."""

import argparse
import json
import os
from tools.dataset_paths import world_component

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from diffusion.rounD.reference import References, SAMPLES, curved_reference
from hierarchical_world_model.rounD.qualification import background_metrics, background_world
from hierarchical_world_model.rounD.world import Control
from hierarchical_world_model.rounD.world_evaluation import scene_seed
from normalizing_flow.rounD.conditions import observation, observed_frames, read_events
from normalizing_flow.rounD.staged_flow import BASELINES
from process_dataset.rounD.config import HISTORY, K, N, RESULTS, SEED, WORK
from process_dataset.rounD.road import RoundaboutRoadGraph
from process_dataset.src.geometry import wrap


DIFFUSION_RESULTS = world_component(RESULTS, "diffusion")

OUTPUT = world_component(RESULTS, "diffusion")
ZERO = np.zeros((K, len(SAMPLES), 2), np.float32)
CONDITIONAL_DRAWS = 8
DECODERS = {"pchip": 0., "residual_mean025": .25, "residual_mean050": .50, "residual_mean100": 1.}


@lru_cache(maxsize=1)
def graph() -> RoundaboutRoadGraph:
    return RoundaboutRoadGraph()


def conditioned_residual(model, scenes, event_ids):
    draws = []
    for j in range(CONDITIONAL_DRAWS):
        seeds = [int(np.random.SeedSequence([scene_seed(event), j]).generate_state(1, dtype=np.uint64)[0])
                 for event in event_ids]
        draws.append(model.residuals(scenes, seeds))
    return np.mean(draws, axis=0, dtype=np.float32)


def wrapped_curvature(pose):
    """Derive turn per travelled metre with a fixed local smoothing window."""
    dxy = gaussian_filter1d(np.gradient(pose[..., :2], axis=1), 2., axis=1, mode="nearest")
    dyaw = gaussian_filter1d(np.gradient(np.unwrap(pose[..., 2], axis=1), axis=1), 2., axis=1, mode="nearest")
    distance = np.linalg.norm(dxy, axis=-1)
    return np.divide(dyaw, distance, out=np.zeros_like(dyaw), where=distance >= .04), distance >= .04


def outcome(event, scene, truth, observed, reference, control, arm):
    frame = np.arange(N)
    mask = observed & (frame >= scene.activity[1:, :1]) & (frame <= scene.activity[1:, 1:])
    error = np.linalg.norm(reference[1:, :, :2] - truth[..., :2], axis=-1)
    heading_error = abs(wrap(reference[1:, :, 2] - truth[..., 2]))
    factual_curvature, moving = wrapped_curvature(truth[..., :3])
    generated_curvature, _ = wrapped_curvature(reference[1:, :, :3])
    # The local finite differences and smoother only enter the comparison if
    # their neighbourhood lies inside continuous sampled support.
    support = np.lib.stride_tricks.sliding_window_view(np.pad(mask, ((0, 0), (6, 6))), 13, axis=1).all(axis=-1)
    in_motion = support & moving
    valid_actors = np.flatnonzero(mask.any(axis=1))
    last = N - 1 - mask[valid_actors, ::-1].argmax(axis=1)
    world = background_world(scene, reference, control)
    for _ in range(N - 1):
        world.step()
    geometry = background_metrics(world)
    initial_offroad = ~scene.graph.on_road(scene.start()[1:], scene.size[1:])
    executed_offroad = world.offroad[1:] | initial_offroad
    curvature_error = abs(generated_curvature - factual_curvature)
    return {"event_id": event.event_id, "recording_id": event.recording_id, "topology": event.topology, "arm": arm,
            "observed_frames": int(mask.sum()), "actors": len(valid_actors), "curvature_frames": int(in_motion.sum()),
            "ade_m": float(error[mask].mean()) if mask.any() else np.nan,
            "fde_m": float(error[valid_actors, last].mean()) if len(last) else np.nan,
            "heading_mae_rad": float(heading_error[mask].mean()) if mask.any() else np.nan,
            "curvature_mae_per_m": float(curvature_error[in_motion].mean()) if in_motion.any() else np.nan,
            "tracking_window_on_road": bool(not executed_offroad.any()),
            "tracking_npc_count": len(executed_offroad), "tracking_npcs_on_road": int((~executed_offroad).sum()),
            "tracking_background_valid": bool(geometry["world_valid_prefix"] and not initial_offroad.any()),
            "tracking_background_collision": geometry["background_collision"]}


def evaluate(job):
    event, residual, control, modes = job
    scene, state, _ = observation(event, graph())
    observed = observed_frames(event)[1:len(scene.routes), HISTORY:HISTORY + N]
    truth = state[1:len(scene.routes), HISTORY:HISTORY + N]
    output = []
    for arm, scale in modes.items():
        reference = curved_reference(scene, residual * scale if scale else ZERO)
        output.append(outcome(event, scene, truth, observed, reference, control, arm))
    return output


def summarize(table):
    result = []
    for arm, group in table.groupby("arm"):
        value = {"arm": arm, "windows": len(group), "recordings": int(group.recording_id.nunique()),
                 "tracking_window_on_road": float(group.tracking_window_on_road.mean()),
                 "tracking_actor_on_road": float(group.tracking_npcs_on_road.sum() / group.tracking_npc_count.sum()),
                 "tracking_background_valid": float(group.tracking_background_valid.mean())}
        # Use the observation count appropriate to each endpoint.
        for name, weight in (("ade_m", "observed_frames"), ("fde_m", "actors"),
                             ("heading_mae_rad", "observed_frames"), ("curvature_mae_per_m", "curvature_frames")):
            keep = group[name].notna() & group[weight].gt(0)
            value[name] = float(np.average(group.loc[keep, name], weights=group.loc[keep, weight])) if keep.any() else np.nan
        result.append(value)
    return pd.DataFrame(result)


def calculations(rows, modes, model, control, pool):
    results = []
    records = [SimpleNamespace(**value) for value in rows.to_dict("records")]
    for at in range(0, len(records), 96):
        batch = records[at:at + 96]
        scenes = [observation(event, graph())[0] for event in batch]
        residuals = conditioned_residual(model, scenes, [event.event_id for event in batch])
        jobs = [(e, r, control, modes) for e, r in zip(batch, residuals, strict=True)]
        for output in pool.map(evaluate, jobs, chunksize=2):
            results.extend(output)
        if at == 0 or (at // 96 + 1) % 8 == 0 or at + 96 >= len(records):
            print(f"Processed {min(at + 96, len(records))}/{len(records)} recordings windows", flush=True)
    return pd.DataFrame(results)


def select_decoder(validation):
    by_arm = validation.set_index("arm")
    metric = by_arm.drop(index="pchip")
    eligible = metric.tracking_window_on_road.ge(by_arm.at["pchip", "tracking_window_on_road"])
    ranked = metric.assign(maintains_tracking=eligible).sort_values(["maintains_tracking", "ade_m", "fde_m"],
                                                                     ascending=[False, True, True])
    return str(ranked.index[0])


def run(device, workers):
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select FITWMAMS_ROUND_RUN=traffic_world")
    previous = json.loads((RESULTS / "qualification/qualification_result.json").read_text())
    if previous.get("status") != "pass":
        raise ValueError("world qualification has not passed")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    control_source = BASELINES / "reference_tracking.json"
    control = Control(**json.loads(control_source.read_text())["control"])
    digest = file_hash(DIFFUSION_RESULTS / "reference_diffusion.pt")
    protocol = OUTPUT / "ablation_selection.json"
    rows = read_events().query("split == 'val'").groupby(["recording_id", "topology"], group_keys=False).sample(
        frac=.20, random_state=SEED).sort_index()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        result = calculations(rows, DECODERS, References(device), control, pool)
    table = summarize(result)
    result.to_csv(OUTPUT / "ablation_val_pairs.csv", index=False)
    table.to_csv(OUTPUT / "ablation_val_summary.csv", index=False)
    split = [summarize(items).assign(recording_id=recording) for recording, items in result.groupby("recording_id")]
    pd.concat(split, ignore_index=True).to_csv(OUTPUT / "ablation_val_by_recording.csv", index=False)
    chosen = select_decoder(table)
    write_json(protocol, {"seed": SEED, "selected": chosen, "scale": DECODERS[chosen], "draws": CONDITIONAL_DRAWS,
                          "candidate_scales": DECODERS, "comparison": "identical curved geometry and tracking in both arms",
                          "selection": "Val only; prefer maintaining full-window on-road rate, then lowest ADE and FDE",
                          "weight_sha256": digest, "control_sha256": file_hash(control_source),
                          "recordings": sorted(rows.recording_id.unique().tolist()), "windows": len(rows)})
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    run(args.device, args.workers)
