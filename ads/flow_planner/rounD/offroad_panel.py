"""Generate fresh, ADS-independent rounD instances and reserve all sampled identities."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ads.common.instances import file_hash, json_hash
from ads.common.randomness import named_stream
from ads.common.reporting import write_json
from ads.flow_planner.rounD.cohorts import physical_key
from ads.flow_planner.rounD.experiment_paths import INDEPENDENT, OUTPUT
from ads.flow_planner.rounD.independent_panel import ALLOCATION, PANEL, verify_world
from ads.flow_planner.rounD.independent_reservations import IDENTITY_FIELDS, build
from ads.flow_planner.rounD.root_pool import scene_file
from ads.flow_planner.rounD.search_roots import previews
from diffusion.rounD.reference import References
from hierarchical_world_model.rounD.fixed_interaction_evaluation import configuration
from hierarchical_world_model.rounD.world_evaluation import graph
from normalizing_flow.rounD.staged_flow import ScenarioSampler
from process_dataset.rounD.config import SEED
from tools.artifact_paths import read_artifact_json

EXPERIMENT = OUTPUT / "offroad_repair"
STORE = INDEPENDENT.parent / "offroad_repair/execution"
COHORTS = ("tail", "natural")
DRAW_SIZE = 48
BLOCK = 24
MECHANISM_SIZE = 512


def reserve(registry, row):
    for kind, field in IDENTITY_FIELDS.items():
        if row.get(field):
            registry[kind].add(row[field])


def historical_registry():
    registry, _ = build()
    panel = read_artifact_json(PANEL)
    for name in panel["blocks_sha256"]:
        block = INDEPENDENT / "admission" / Path(name).parent.name / Path(name).name
        if file_hash(block) != panel["blocks_sha256"][name]:
            raise ValueError(f"Historical admission block changed: {block}")
        ledger = block.with_suffix(".csv")
        if file_hash(ledger) != read_artifact_json(block)["sha256"]:
            raise ValueError(f"Historical admission ledger changed: {ledger}")
        with ledger.open(newline="") as file:
            for row in csv.DictReader(file):
                reserve(registry, row)
    for case in panel["recorded"]:
        reserve(registry, dict(case, root_id=case["instance_id"], reference_identity=case["instance_id"]))
    return registry


def new_registry():
    registry = historical_registry()
    for path in sorted(EXPERIMENT.glob("*/admission/*/*.json")):
        for row in read_artifact_json(path)["attempts"]:
            reserve(registry, row)
    return registry


def admission_block(phase, source, offset, count, sampler, model, pool, control, decoder, registry):
    folder = EXPERIMENT / phase / "admission" / source
    ledger = folder / f"roots-{offset:05d}.json"
    if ledger.exists():
        old = read_artifact_json(ledger)
        if len(old["cases"]) != count or old["seed"] != named_stream(
            SEED, "offroad_repair", phase, source, offset
        ):
            raise ValueError(f"Unexpected existing root block: {ledger}")
        return old["cases"]
    seed = named_stream(SEED, "offroad_repair", phase, source, offset)
    rng = np.random.default_rng(seed)
    scenes_dir = STORE / phase / "scenes" / source
    scenes_dir.mkdir(exist_ok=True, parents=True)
    cases, attempts = [], []
    while len(cases) < count:
        draws = sampler.draw(DRAW_SIZE, rng)
        jobs, rows = [], []
        for i, (raw, scene) in enumerate(draws, len(attempts)):
            ref_id = f"offroad_repair/{phase}/{source}/{offset}/{i}"
            key = physical_key(raw if scene is None else scene)
            root = json_hash(["offroad_repair", phase, source, key, ref_id])
            row = dict(
                root_id=root,
                physical_key=key,
                reference_identity=ref_id,
                draw=i,
                selected=False,
                reason="initial_projection",
                physical_steps=0,
            )
            if any(row[field] in registry[kind] for kind, field in IDENTITY_FIELDS.items()):
                row["reason"] = "duplicate_identity"
            elif scene is not None:
                jobs.append((row, scene))
            rows.append(row)
            reserve(registry, row)
        checks = previews([(r["reference_identity"], s) for r, s in jobs], model, pool, control, decoder)
        for (row, scene), (reference, checked) in zip(jobs, checks, strict=True):
            row.update(physical_steps=checked["physical_steps"], reason=";".join(checked["reasons"]))
            if checked["qualified"] and len(cases) < count:
                item = {field: row[field] for field in IDENTITY_FIELDS.values()}
                item.update(
                    source=source,
                    instance_id=row["root_id"],
                    exogenous_reference_id=row["reference_identity"],
                )
                cases.append(scene_file(item, scene, reference, scenes_dir))
                row["selected"] = True
            elif checked["qualified"]:
                row["reason"] = "block_full"
        attempts.extend(rows)
    write_json(ledger, dict(seed=seed, cases=cases, attempts=attempts))
    print(phase, source, offset, len(cases), "admitted from", len(attempts), flush=True)
    return cases


def generate(phase, size, workers=10):
    verify_world(read_artifact_json(ALLOCATION))
    registry = new_registry()
    config = {
        "phase": phase,
        "seed": SEED,
        "cohorts": list(COHORTS),
        "size_per_cohort": size,
        "stream": "named_stream(SEED, offroad_repair, phase, cohort, block_start)",
        "draw_size": DRAW_SIZE,
        "admitted_per_block": BLOCK,
        "uses_ads_in_admission": False,
        "source_protocol_sha256": file_hash(ALLOCATION),
        "world_freeze": read_artifact_json(ALLOCATION)["world_freeze_sha256"],
    }
    path = EXPERIMENT / phase / "allocation.json"
    if path.exists() and read_artifact_json(path) != config:
        raise ValueError(f"Allocation differs from frozen configuration: {path}")
    write_json(path, config)
    control, _, _, decoder = configuration()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        model = References("cuda")
        flows = {source: ScenarioSampler(source, graph(), "cuda") for source in COHORTS}
        for offset in range(0, size, BLOCK):
            for source in COHORTS:
                admission_block(
                    phase,
                    source,
                    offset,
                    min(BLOCK, size - offset),
                    flows[source],
                    model,
                    pool,
                    control,
                    decoder,
                    registry,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    generate("development", MECHANISM_SIZE)
