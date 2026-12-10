"""Compare complete background qualification against unfiltered staged draws."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from diffusion.rounD.reference import SAMPLES, STEPS, References
from diffusion.shared.masked_residual import MaskedResidualDiffusion
from hierarchical_world_model.rounD.qualification import qualify
from hierarchical_world_model.rounD.reference_feasibility import executable_reference
from hierarchical_world_model.rounD.world import Control
from normalizing_flow.rounD.conditions import CONTEXT_DIM, DIM, Scene
from normalizing_flow.rounD.staged_flow import SLOTS, BASELINES, ScenarioSampler
from process_dataset.rounD.config import K, RESULTS, SEED, WORK
from tools.dataset_paths import world_component
from process_dataset.rounD.road import RoundaboutRoadGraph


DIFFUSION_RESULTS = world_component(RESULTS, "diffusion")
FLOW_RESULTS = world_component(RESULTS, "normalizing_flow")

TARGET = 256
OUTPUT = RESULTS / "qualification"


class FrozenReference(References):
    """Load the published residual only for this controlled world qualification comparison."""

    def __init__(self, device, checkpoint):
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = MaskedResidualDiffusion(K * len(SAMPLES) * 2, SLOTS * (DIM + CONTEXT_DIM), STEPS).to(device).eval()
        self.model.load_state_dict(data["state"])
        self.scale, self.device = data["scale"], device


@lru_cache(maxsize=1)
def graph():
    return RoundaboutRoadGraph()


def inspect(job):
    routes, anchors, values, activity, residual, control = job
    time = perf_counter()
    scene = Scene(routes, anchors, values, graph(), activity)
    reference = executable_reference(scene, residual, control=control, align_contacts=False)
    preview_time = perf_counter() - time
    row = qualify(scene, reference, control, diagnostics=True)
    return row | {"reference_s": preview_time, "qualification_s": perf_counter() - time - preview_time}, reference


def replay(job):
    routes, anchors, values, activity, reference, control = job
    time = perf_counter()
    scene = Scene(routes, anchors, values, graph(), activity)
    return qualify(scene, reference, control, diagnostics=True) | {"replay_s": perf_counter() - time}


def comparison(kind, model, frozen_reference, control, pool, count):
    seed = np.random.SeedSequence([SEED, 721, int(kind == "natural")])
    rng, reference_rng = (np.random.default_rng(child) for child in seed.spawn(2))
    rows, admitted, before = [], [], []
    target = WORK / "qualification" / kind
    target.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    while len(admitted) < count or len(before) < count:
        if len(rows) >= 80 * count:
            raise ValueError(f"{kind}: accepted only {len(admitted)} of {count} after {len(rows)} draws")
        batch_start = perf_counter()
        draws = model.draw(max(16, min(48, count - len(admitted))), rng)
        draw_s = (perf_counter() - batch_start) / len(draws)
        reference_seeds = reference_rng.integers(0, 2 ** 63 - 1, len(draws)).tolist()
        valid_ids = [i for i, (_, scene) in enumerate(draws) if scene is not None]
        cases = [draws[i][1] for i in valid_ids]
        reference_start = perf_counter()
        residuals = frozen_reference.residuals(cases, [reference_seeds[i] for i in valid_ids]) if cases else []
        reference_sampling_s = (perf_counter() - reference_start) / max(1, len(cases))
        checked = pool.map(inspect, [(s.routes, s.anchors, s.physical, s.activity, r, control)
                                     for s, r in zip(cases, residuals, strict=True)], chunksize=2)
        by_draw = dict(zip(valid_ids, checked, strict=True))
        for i, (_, scene) in enumerate(draws):
            number = len(rows)
            record = {"draw": number, "reference_seed": reference_seeds[i], "generation_s": draw_s,
                      "reference_sampling_s": 0., "reference_s": 0., "qualification_s": 0., "physical_steps": 0,
                      "before_panel": False, "after_panel": False, "qualified": False, "reasons": ["initial_projection"]}
            if scene is not None:
                result, ref = by_draw[i]
                record.update(result, reference_sampling_s=reference_sampling_s)
                if len(before) < count:
                    record["before_panel"] = True
                    before.append(number)
                if result["qualified"] and len(admitted) < count:
                    record["after_panel"] = True
                    case = (scene.routes, scene.anchors, scene.physical, scene.activity, ref, control)
                    admitted.append((number, case))
                    np.savez_compressed(target / f"{number:06d}.npz", routes=[" ".join(map(str, r)) for r in scene.routes],
                                        anchors=scene.anchors, physical=scene.physical, activity=scene.activity, reference=ref)
            rows.append(record)
        table = pd.DataFrame(rows)
        table.assign(reasons=table.reasons.map(lambda names: ";".join(names))).to_csv(OUTPUT / f"{kind}_attempts.csv", index=False)
        print(f"{kind}: {len(admitted)}/{count} accepted after {len(rows)} draws", flush=True)
    collection_s = perf_counter() - start
    pairs = [outcome | {"draw": number} for (number, _), outcome in
             zip(admitted, pool.map(replay, [args for _, args in admitted], chunksize=2), strict=True)]
    replayed = pd.DataFrame(pairs)
    replayed.to_csv(OUTPUT / f"{kind}_after_replay.csv", index=False)
    first = table[table.before_panel]
    source_before_end = table[table.draw.le(first.draw.max())]
    fields = ["generation_s", "reference_sampling_s", "reference_s", "qualification_s"]
    counts = table.reasons.explode().dropna().value_counts().rename_axis("reason").reset_index(name="attempts")
    counts["fraction_of_raw_attempts"] = counts.attempts / len(table)
    counts.to_csv(OUTPUT / f"{kind}_rejected_reasons.csv", index=False)
    return {"raw_attempts": len(table), "raw_acceptance_rate": float(table.qualified.mean()),
            "before": {"panel": len(first), "world_valid_prefix": float(first.world_valid_prefix.mean()),
                       "early_certified_unavoidable_collision": float(first.certified_unavoidable_collision_frame.notna().mean()),
                       "early_no_collision_free_probe": float(first.no_collision_free_early_probe.mean()),
                       "mean_serial_generation_and_reference_s": float(source_before_end[fields[:3]].sum().sum() / count)},
            "after": {"panel": len(replayed), "world_valid_prefix": float(replayed.world_valid_prefix.mean()),
                      "early_certified_unavoidable_collision": float(replayed.certified_unavoidable_collision_frame.notna().mean()),
                      "early_no_collision_free_probe": float(replayed.no_collision_free_early_probe.mean()),
                      "mean_wall_s_per_accepted": collection_s / count,
                      "mean_serial_total_s_per_accepted": float(table[fields].sum().sum() / count)},
            "collection_wall_s": collection_s, "physical_steps_all_attempts": int(table.physical_steps.sum()),
            "physical_steps_after_replay": int(replayed.physical_steps.sum())}


def run(device, workers, count):
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select FITWMAMS_ROUND_RUN=traffic_world for world qualification")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    world_frozen = BASELINES / "reference_tracking.json"
    frozen = json.loads(world_frozen.read_text())
    control = Control(**frozen["control"])
    checkpoint = DIFFUSION_RESULTS / "reference_diffusion.pt"
    expected = next(digest for name, digest in frozen["artifact_sha256"].items() if name.endswith("reference_diffusion.pt"))
    if file_hash(checkpoint) != expected:
        raise ValueError("The baseline residual reference no longer matches its frozen manifest")
    flow_hashes = {kind: file_hash(FLOW_RESULTS / f"{kind}_staged_flow.pt") for kind in ("tail", "natural")}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        reference = FrozenReference(device, checkpoint)
        summary = {kind: comparison(kind, ScenarioSampler(kind, graph(), device), reference, control, pool, count)
                   for kind in ("tail", "natural")}
    write_json(OUTPUT / "qualification_comparison.json", {"seed": SEED, "diagnostic_cases_per_population": count,
               "frozen_control_manifest_sha256": file_hash(world_frozen), "frozen_residual_sha256": expected,
               "flow_weight_sha256": flow_hashes,
               "before": "first projected staged candidates; per-actor map-only reference adjustment; no focal contact alignment or admission by background outcome",
               "after": "first qualified staged candidates in the same stream; replayed end to end on a fresh HighwayEnv road",
               "early_probe": "100 fixed actions, real Euler bicycle update, 5-frame gate and 10-frame diagnostic. The all-command collision certificate is a lower bound conditional on nominal background execution; a failed probe alone does not prove inevitability.",
               "results": summary,
               "background_gate_met": all(item["after"]["world_valid_prefix"] >= .92 for item in summary.values())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    run(args.device, args.workers, TARGET)
