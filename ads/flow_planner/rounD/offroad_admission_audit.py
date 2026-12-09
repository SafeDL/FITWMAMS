"""Reproduce archived admission decisions and audit separation of all allocated identities."""

import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ads.common.instances import file_hash
from ads.common.randomness import named_stream
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.flow_planner.rounD.offroad_panel import COHORTS, EXPERIMENT, INDEPENDENT, OUTPUT, historical_registry
from ads.flow_planner.rounD.root_pool import decode, draw_latents
from ads.flow_planner.rounD.search_roots import previews
from ads.flow_planner.rounD.cohorts import physical_key
from ads.flow_planner.rounD.independent_reservations import IDENTITY_FIELDS
from diffusion.rounD.reference import References
from hierarchical_world_model.rounD.fixed_interaction_evaluation import configuration
from hierarchical_world_model.rounD.world_evaluation import graph
from normalizing_flow.rounD.staged_flow import ScenarioSampler
from process_dataset.rounD.config import SEED
from tools.artifact_paths import read_artifact_json


def parity():
    control, _, _, decoder = configuration()
    historical = OUTPUT / "search/observed_routes/shared_roots_admission.csv"
    expected_hash = read_artifact_json(historical.with_name("experiment.json"))["admission_sha256"]
    if file_hash(historical) != expected_hash:
        raise ValueError("Published search admission ledger differs from its receipt")
    with historical.open(newline="") as file:
        expected = list(csv.DictReader(file))[:24]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(int, range(6)))
        model = References("cuda")
        rng = np.random.default_rng(named_stream(SEED, "v3_observed_route_search_roots"))
        draws = decode(ScenarioSampler("tail", graph(), "cuda"), [draw_latents(rng) for _ in expected])
        for row, (_, scene) in zip(expected, draws, strict=True):
            if (physical_key(scene) if scene is not None else "") != row["physical_key"]:
                raise ValueError(f"Historical physical key differs: {row['reference_identity']}")
        recovered = [
            (row["reference_identity"], scene)
            for row, (_, scene) in zip(expected, draws, strict=True)
            if scene is not None
        ]
        checks = iter(previews(recovered, model, pool, control, decoder))
        for row, (_, scene) in zip(expected, draws, strict=True):
            checked = (
                next(checks)[1]
                if scene is not None
                else {"reasons": ["projection_or_reserved"], "qualified": False, "physical_steps": 0}
            )
            if (
                ";".join(checked["reasons"]) != row["reason"]
                or checked["physical_steps"] != int(row["qualification_steps"])
                or checked["qualified"] != (row["selected"] == "True")
            ):
                raise ValueError(f"Replayed admission differs: {row['reference_identity']}")
            rows.append(dict(source="published_search", **row))
        for source in COHORTS:
            allocation = read_artifact_json(INDEPENDENT / "sealed_panels.json")["cohorts"][source]
            cases = [allocation[i] for i in range(0, len(allocation), 500)]
            entries = [load_entry(case) for case in cases]
            keys = [(case["reference_identity"], scene) for case, scene, _ in entries]
            for case, (_, check) in zip(cases, previews(keys, model, pool, control, decoder), strict=True):
                if not check["qualified"] or check["physical_steps"] != 149:
                    raise ValueError(f"Independent acceptance changed: {case['reference_identity']}")
                rows.append(
                    dict(
                        source=f"published_final_{source}",
                        reference_identity=case["reference_identity"],
                        physical_key=case["physical_key"],
                        selected="True",
                        reason="",
                        qualification_steps=149,
                    )
                )
    return rows


def separation(phase=None):
    history = historical_registry()
    registry = {k: set() for k in IDENTITY_FIELDS}
    counts, collisions = {}, []
    scope = phase if phase is not None else "*"
    for path in sorted(EXPERIMENT.glob(f"{scope}/admission/*/*.json")):
        pool, _, group, _ = path.relative_to(EXPERIMENT).parts
        block = read_artifact_json(path)
        stats = counts.setdefault(f"{pool}/{group}", {"admitted": 0, "attempts": 0, "physical_steps": 0})
        selected = [r for r in block["attempts"] if r["selected"]]
        for kind, field in IDENTITY_FIELDS.items():
            if [r[field] for r in selected] != [c[field] for c in block["cases"]]:
                raise ValueError(f"Seal differs from selected rows: {path}")
        stats["admitted"] += len(selected)
        stats["attempts"] += len(block["attempts"])
        for row in block["attempts"]:
            stats["physical_steps"] += row["physical_steps"]
            for kind, field in IDENTITY_FIELDS.items():
                value = row[field]
                if value in history[kind] or value in registry[kind]:
                    collisions.append(dict(phase=pool, kind=kind, id=value, selected=row["selected"]))
                registry[kind].add(value)
    if any(r["selected"] for r in collisions):
        raise ValueError("Selected root overlaps a prior exposed identity")
    return {
        "historical_reserved": {k: len(v) for k, v in history.items()},
        "allocation": counts,
        "repeated_candidates": collisions,
        "new_distinct": {k: len(v) for k, v in registry.items()},
    }


