"""Recreate sealed inputs, verify content identities, then score an ADS-free straight-line probe."""

import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from ads.common.instances import GeneratedSource, array_hash
from ads.common.randomness import named_stream
from ads.common.setup import load_world
from ads.diffusion_planner.repair_cohorts import RUN, cohort_settings
from diffusion.highD.data import states_from_smooth_positions
from hierarchical_world_model.src.execution import trajectory_event_risk
from tools.artifact_paths import PROJECT_ROOT

ROOT = PROJECT_ROOT / "results/ads/highD"
OUTPUT = ROOT / "evaluation"
# The instance hashes incorporate the asset identifiers before repository relocation.
SEAL_REVISION = "84f0eed0ca84016510bb4adef7a286c11f69ae81"


def original_stream(planner, panel, base):
    path = base / ("cohorts" if planner == "carl" else "independent") / "sealed.json"
    historical = subprocess.check_output(
        ["git", "show", f"{SEAL_REVISION}:{path.relative_to(PROJECT_ROOT)}"], cwd=PROJECT_ROOT
    )
    seal = json.loads(historical)
    run = (
        "carl_three_source_repair"
        if planner == "carl"
        else (RUN if panel == "natural_generated" else seal["generation_stream"])
    )
    settings = cohort_settings(run)
    sampler, _, _, live = load_world(settings, distribution=panel)
    identity = seal["world_assets"][panel]
    for key in (
        "flow_checkpoint",
        "diffusion_checkpoint",
        "evt_model",
        "generation_contract",
        "interaction_errors",
    ):
        if live[key] != identity[key]:
            raise ValueError(f"Changed asset {key}")
    return GeneratedSource(
        sampler,
        identity,
        master_seed=settings["master_seed"],
        purpose="final_test",
        stream=named_stream(run, panel),
        source_kind=panel,
    ), settings["runtime"]["generation_batch_size"]


def probe_risk(batch):
    """Keep ego's initial longitudinal speed and lateral position. No policy outcome is an input."""
    start = np.stack([item.event.initial_states for item in batch])
    active = np.stack([item.event.valid for item in batch])
    size = np.stack([item.event.vehicle_dimensions for item in batch])
    plans = np.stack([item.event.soft_reference for item in batch])
    states = np.repeat(start[:, None], plans.shape[1] + 1, axis=1)
    states[:, 1:, 1:] = states_from_smooth_positions(start[:, 1:], plans)
    states[:, :, 0, 0] += start[:, None, 0, 2] * (np.arange(states.shape[1]) * 0.04)
    states[:, :, 0, 3:] = 0
    return trajectory_event_risk(states, active, vehicle_dimensions=size)


def reconstruct(job):
    torch.set_num_threads(1)
    planner, panel = job
    base = ROOT / planner / "repair"
    if planner == "carl":
        cohort = pd.read_csv(base / "independent/paired.csv")
        cohort = cohort.loc[cohort.panel.eq(panel)]
        examples = json.loads((base / "independent/paper_evidence/selection.json").read_text())["cases"]
        selected = {item["input"]["instance_id"] for item in examples}
    else:
        cohort = pd.read_csv(base / "independent" / f"{panel}.csv")
        examples = json.loads((base / "paper_evidence/gifs.json").read_text())["replays"]
        selected = {item["identity"]["instance_id"] for item in examples}
    expected = cohort.set_index("instance_id", verify_integrity=True)
    source, width = original_stream(planner, panel, base)
    rows, dimensions = [], []
    for start in range(0, len(expected), width):
        batch = source.sample(min(width, len(expected) - start))
        risks = probe_risk(batch)
        for item, risk in zip(batch, risks, strict=True):
            uid, event = item.instance_hash, item.event
            if (
                uid not in expected.index
                or expected.at[uid, "root"] != item.root_sample_id
                or (expected.at[uid, "exogenous_sha256"] != array_hash(event.exogenous_state.as_dict(), {}))
            ):
                raise ValueError(f"Recreated input differs: {planner} {panel} {start} {uid}")
            rows.append((planner, panel, uid, item.source_metadata["prior_draw_index"], risk))
            if uid in selected:
                for slot in np.flatnonzero(event.valid):
                    dimensions.append((uid, slot, *event.vehicle_dimensions[slot]))
        if start % 1024 == 0:
            print(planner, panel, len(rows), source.index, flush=True)
    if set(row[2] for row in rows) != set(expected.index):
        raise ValueError("Missing sealed inputs")
    return rows, dimensions, (planner, panel, len(rows), source.index)


def main():
    jobs = [(p, kind + "_generated") for p in ("carl", "diffusion_planner") for kind in ("tail", "natural")]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(reconstruct, jobs))
    for name, columns, rows in (
        (
            "reference_probe",
            ["ads", "panel", "instance_id", "draw_index", "risk"],
            [r for x in results for r in x[0]],
        ),
        (
            "replay_dimensions",
            ["instance_id", "slot", "length_m", "width_m"],
            [r for x in results for r in x[1]],
        ),
        ("probe_intake", ["ads", "panel", "accepted", "attempted"], [x[2] for x in results]),
    ):
        pd.DataFrame(rows, columns=columns).to_csv(OUTPUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
