"""Generate disjoint, physically admitted inD keep and development panels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from ads.common.cross_domain_admission import (
    atomic_json,
    content_digest,
    exogenous_digest,
    locked,
    root_digest,
)
from ads.common.cross_domain_seal import assign_one_kind, proportions
from ads.common.randomness import named_stream
from ads.vector_planner.inD import data, isolation
from diffusion.exid_ind.reference import ReferenceSampler
from hierarchical_world_model.exid_ind.curved_qualification import restore_scene
from hierarchical_world_model.exid_ind.curved_world import Control
from normalizing_flow.exid_ind.curved_flow import ScenarioSampler
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import installed_artifact_references, read_artifact_json
from tools.dataset_paths import world_component

REPAIR = data.RUN / "repair"
WORLD_FREEZE = data.WORLD / "world_assets/frozen.json"
KEEP_SIZE = 640
DEV_SIZE = 320
KINDS = ("tail", "natural")


def calibration():
    frozen = read_artifact_json(WORLD_FREEZE, relocate=True)
    files = {Path(name).stem: Path(name) for name in frozen["qualification_sha256"]}
    for path in files.values():
        if sha256(path) != frozen["qualification_sha256"][str(path)]:
            raise ValueError("World intake changed after freeze")
    scopes = {kind: data.read(files[kind]) for kind in KINDS}
    names = ("heavy_share_calibration", "maneuver_calibration")
    profiles = {name: files["tail"].with_name(f"{name}.json") for name in names}
    for name, path in profiles.items():
        if sha256(path) != scopes["tail"][f"{name}_sha256"]:
            raise ValueError(f"Frozen inD {name} changed")
    if sha256(profiles["maneuver_calibration"]) != scopes["natural"]["maneuver_calibration_sha256"]:
        raise ValueError("Tail and natural intake use different maneuver calibrations")
    return profiles


def add_exclusions(rows, excluded):
    roots, streams = isolation.identity_sets(rows)
    if (len(roots) != len(rows) or len(streams) != len(rows)
            or roots & excluded[0] or streams & excluded[1]):
        raise ValueError("Generated allocation repeats a held root or exogenous stream")
    excluded[0].update(roots)
    excluded[1].update(streams)


def panel_rows(folder):
    receipt = data.read(folder / "panel.json")
    if sha256(folder / "references.npz") != receipt["references_sha256"]:
        raise ValueError("Paired reference array differs from the frozen panel")
    for rows in receipt["panels"].values():
        for row in rows:
            root, stream = root_digest(row["scene"]), exogenous_digest(row["reference_seed"])
            if (root, stream, content_digest([root, stream])) != (
                    row["root_sha256"], row["exogenous_sha256"], row["instance_id"]):
                raise ValueError("Frozen panel identity differs from its scene and exogenous seed")
    return receipt["panels"]


def generate(name, folder, size, kinds, histories, exclusions, device, workers):
    profiles = calibration()
    obs = data.Observations("inD", data.WORLD)
    seed = named_stream(SEED, "inD_vector_planner_panel", name)
    inputs = dict(
        dataset="inD", panel=name, master_seed=SEED, seed=seed, size=size, kinds=list(kinds), device=device,
        world_sha256=sha256(WORLD_FREEZE),
        exclusions_sha256={str(path): sha256(path) for path in histories},
        calibration_sha256={key: sha256(path) for key, path in profiles.items()},
        flow_sha256={kind: sha256(world_component(data.WORLD, "normalizing_flow") / f"{kind}_staged_flow.pt")
                     for kind in kinds},
        reference_sha256=sha256(world_component(data.WORLD, "diffusion") / "reference_diffusion.pt"),
        runtime_sha256={"panels": sha256(__file__), "no_ads": sha256(assign_one_kind.__code__.co_filename)},
    )
    path = folder / "panel.json"
    if path.is_file():
        receipt = data.read(path)
        if installed_artifact_references(receipt["inputs"], dataset="inD", source_files={"panels": __file__}) != inputs:
            raise ValueError("Panel no longer matches its declared inputs")
        cases = panel_rows(folder)
        for rows in cases.values():
            add_exclusions(rows, exclusions)
        return
    folder.mkdir(parents=True, exist_ok=True)
    scenes, samples, proposals = {}, {}, {}
    control = Control(**data.read(data.WORLD / "world_assets/causal_response_frozen.json")["control"])
    cutoff = data.read(data.WORLD / "slots/inputs.json")["threshold"]
    refs = ReferenceSampler(obs, device)
    maneuvers = data.read(profiles["maneuver_calibration"])["strata"]
    shapes = data.read(profiles["heavy_share_calibration"])["strata"]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for kind, outer in zip(kinds, np.random.SeedSequence(seed).spawn(len(kinds)), strict=True):
            rng_seed, slot_seed = outer.spawn(2)
            rng = np.random.default_rng(rng_seed)
            prior, severity = proportions(obs, data.WORLD, kind)
            location = rng.choice(len(prior), size=size, p=prior)
            risk = rng.random(size) < severity[location]
            requested = list(zip(location.tolist(), risk.tolist(), strict=True))
            sampler = ScenarioSampler("inD", data.WORLD, kind, device)
            checkpoint = folder / f".{kind}.pkl"
            digest = content_digest([inputs, kind, requested, sorted(exclusions[0]), sorted(exclusions[1])])
            scenes[kind], samples[kind], attempts = assign_one_kind(
                obs, sampler, refs, pool, control, kind, prior, requested, slot_seed, cutoff, *exclusions, 5000,
                shape_weights=shapes if kind == "tail" else None, maneuver_weights=maneuvers[kind],
                checkpoint=(checkpoint, digest),
            )
            proposals[kind] = int(attempts.sum())
    traces = folder / "references.npz"
    part = traces.with_suffix(".part.npz")
    np.savez_compressed(part, **samples)
    part.replace(traces)
    atomic_json(path, dict(inputs=inputs, proposals=proposals, panels=scenes, policy_executions_before_panel=0,
                           references_sha256=sha256(traces)))
    for kind in kinds:
        (folder / f".{kind}.pkl").unlink(missing_ok=True)


def entries(obs, folder, kind):
    rows = panel_rows(folder)[kind]
    with np.load(folder / "references.npz", allow_pickle=False) as archive:
        references = archive[kind]
    for row, plan in zip(rows, references, strict=True):
        scene = restore_scene(obs.graph_for_topology(row["scene"]["topology"]), row["scene"])
        yield {k: v for k, v in row.items() if k != "scene"} | {"source": kind}, scene, plan[:len(scene.size)], None


def prepare(device, workers):
    histories = [isolation.REGISTRY]
    excluded = isolation.identity_sets(data.read(isolation.REGISTRY)["identities"])
    keep = REPAIR / "keep"
    generate("keep", keep, KEEP_SIZE, ("natural",), histories, excluded, device, workers)
    generate("development", REPAIR / "development", DEV_SIZE, KINDS,
             [*histories, keep / "panel.json"], excluded, device, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with locked(REPAIR / ".panels.lock"):
        prepare(args.device, args.workers)
