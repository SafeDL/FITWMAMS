"""Build and seal the world evaluation qualified world diagnostic panel without an ADS."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd

from ads.common.instances import file_hash, json_hash
from ads.common.reporting import write_json
from ads.flow_planner.rounD.cohorts import physical_key
from diffusion.rounD.ablation import conditioned_residual
from diffusion.rounD.reference import References
from hierarchical_world_model.rounD.fixed_interaction_evaluation import (
    configuration,
    freeze_or_verify,
)
from hierarchical_world_model.rounD.handover_calibration import anchored_reference
from hierarchical_world_model.rounD.qualification import qualify
from hierarchical_world_model.rounD.world_evaluation import graph
from normalizing_flow.rounD.conditions import Scene
from normalizing_flow.rounD.staged_flow import ScenarioSampler
from process_dataset.rounD.config import RESULTS, SEED, WORK
from tools.artifact_paths import PROJECT_ROOT as ROOT

OUTPUT = RESULTS / "world_evaluation/qualified_generated"
SIZE = 256


def check(job):
    routes, anchors, values, activity, residual, control, decoder = job
    start = perf_counter()
    scene = Scene(routes, anchors, values, graph(), activity)
    references = anchored_reference(scene, residual, control, decoder)
    record = qualify(scene, references, control, diagnostics=True)
    return references, record, perf_counter() - start


def panel(kind, device, pool, reference_model, control, decoder, freeze_id, seen):
    sampler = ScenarioSampler(kind, graph(), device)
    seed = np.random.SeedSequence([SEED, 328, int(kind == "natural")])
    rng = np.random.default_rng(seed)
    folder = WORK / "world_eval_panel" / kind
    folder.mkdir(parents=True, exist_ok=True)
    records, attempts = [], []
    elapsed = perf_counter()
    while len(records) < SIZE and len(attempts) < SIZE * 80:
        n = 48
        t0 = perf_counter()
        samples = sampler.draw(n, rng)
        generation_time = (perf_counter() - t0) / n
        first = len(attempts)
        ids = {i: f"phase-c-qualified-{kind}-{first + i:06d}" for i in range(n)}
        queue = {i: scene for i, (_, scene) in enumerate(samples) if scene is not None}
        t0 = perf_counter()
        residuals = conditioned_residual(reference_model, list(queue.values()), [ids[i] for i in queue]) if queue else []
        decoder_time = (perf_counter() - t0) / max(1, len(queue))
        checks = dict(zip(queue, pool.map(check, [(scene.routes, scene.anchors, scene.physical, scene.activity, residual, control, decoder)
                                                   for scene, residual in zip(queue.values(), residuals, strict=True)], chunksize=2), strict=True))
        for i in range(n):
            item = {"draw": first + i, "external_id": ids[i], "qualified": False, "sealed": False,
                    "reason": "initial_projection", "physical_steps": 0, "generation_s": generation_time}
            if i in queue:
                scene = queue[i]
                references, metrics, worker_time = checks[i]
                key = physical_key(scene)
                eligible = metrics["qualified"] and key not in seen
                item.update(qualified=bool(eligible), physical_steps=metrics["physical_steps"], reference_and_check_s=worker_time,
                            decoder_s=decoder_time, world_valid_prefix=metrics.get("world_valid_prefix", False),
                            reason=";".join(metrics["reasons"]) if key not in seen else "duplicate_root")
                if eligible and len(records) < SIZE:
                    identity = json_hash([freeze_id, kind, ids[i], key])
                    path = folder / f"{identity}.npz"
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp, routes=[" ".join(map(str, r)) for r in scene.routes],
                                        anchors=scene.anchors, physical=scene.physical, activity=scene.activity, reference=references)
                    tmp.replace(path)
                    records.append({"instance_id": identity, "physical_key": key, "exogenous_reference_id": ids[i],
                                    "source": kind, "path": str(path.relative_to(ROOT)), "sha256": file_hash(path),
                                    "world_valid_prefix": bool(metrics["world_valid_prefix"])})
                    item.update(sealed=True)
                    seen.add(key)
            attempts.append(item)
        pd.DataFrame(attempts).to_csv(OUTPUT / f"{kind}_attempts.csv", index=False)
        print(f"world evaluation diagnostic {kind}: {len(records)}/{SIZE} accepted in {len(attempts)} draws", flush=True)
    if len(records) != SIZE:
        raise ValueError(f"Exhausted the diagnostic budget on {kind} after {len(records)} qualified instances")
    return {"cases": records, "candidate_attempts": len(attempts), "wall_s": perf_counter() - elapsed,
            "physical_steps": sum(row["physical_steps"] for row in attempts),
            "accepted_world_valid_fraction": sum(row["world_valid_prefix"] for row in records) / SIZE}


def run(device, workers):
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select FITWMAMS_ROUND_RUN=traffic_world")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    freeze_id = freeze_or_verify()
    control, _, _, decoder = configuration()
    seen = set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        ref = References(device)
        groups = {kind: panel(kind, device, pool, ref, control, decoder, freeze_id, seen) for kind in ("tail", "natural")}
    write_json(OUTPUT / "sealed.json", {"seed": SEED, "world_freeze_sha256": freeze_id,
                "purpose": "world evaluation generated qualification; reserve all identities for diagnostics, excluded from independent final evaluation",
                "qualification_uses_ads": False, "strata": groups})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    opts = parser.parse_args()
    run(opts.device, opts.workers)
