"""Generate IID physical instances and preseal the common independent panels."""

import argparse
from tools.dataset_paths import world_component

from concurrent.futures import ProcessPoolExecutor
import json
import os
import pickle
from tempfile import TemporaryDirectory
from time import monotonic
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from ads.common import policy_directory
from ads.common.cross_domain_admission import content_digest, exogenous_digest, root_digest, seal_independent
from diffusion.exid_ind.reference import ReferenceSampler
from hierarchical_world_model.exid_ind.curved_qualification import encode_scene, reference_envelope, supports_generated_ego, task
from hierarchical_world_model.exid_ind.curved_scene_calibration import motion_cell, probability
from hierarchical_world_model.exid_ind.curved_world import Control
from normalizing_flow.exid_ind.curved_conditions import K_DIM, Observations, domain_run
from normalizing_flow.exid_ind.curved_flow import ScenarioSampler
from process_dataset.exid_ind.curved_slots import FRAMES, SLOTS
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import read_artifact_json
from tools.dataset_paths import MAPPED_EXIT_WORLD


def proportions(observations, flow_run, cohort):
    frame = pd.read_csv(world_component(flow_run, "normalizing_flow") / "observations/rows.csv")
    mask = frame.tail_eligible if cohort == "tail" else frame.split.ne("test")
    observed = frame.loc[mask]
    maps = np.arange(len(observations.strata))
    proportion = observed.groupby("topology").size().reindex(maps, fill_value=0).to_numpy(float)
    rates = observed.groupby("topology").tail_eligible.mean().reindex(maps, fill_value=0.).to_numpy(float)
    if (proportion <= 0).any():
        raise ValueError("The frozen training prior omits one map stratum")
    return proportion / proportion.sum(), rates


def assign_one_kind(observations, sampler, reference, executor, control, kind, prior, requested, seed,
                    cutoff, history_roots, history_exogs, max_attempts, shape_weights=None, maneuver_weights=None,
                    checkpoint=None):
    n = len(requested)
    accepted, references = [None] * n, np.zeros((n, SLOTS, FRAMES, 6), np.float32)
    streams = [np.random.default_rng(key) for key in seed.spawn(n)]
    pending = list(range(n))
    attempts = np.zeros(n, dtype=int)
    if checkpoint is not None:
        path, digest = checkpoint
        if path.is_file():
            with path.open("rb") as stream:
                stored, accepted, references, attempts, streams = pickle.load(stream)
            if stored != digest or len(accepted) != n or len(streams) != n:
                raise ValueError(f"Incompatible no-ADS generation checkpoint {path}")
            for item in accepted:
                if item is None:
                    continue
                root, exog = item["root_sha256"], item["exogenous_sha256"]
                if root in history_roots or exog in history_exogs:
                    raise ValueError(f"Instance overlap while resuming {path}")
                history_roots.add(root)
                history_exogs.add(exog)
            pending = [i for i in pending if accepted[i] is None]
    last_saved = monotonic()
    while pending:
        incoming = []
        for topo in range(len(prior)):
            ids = [i for i in pending if requested[i][0] == topo][:128]
            if not ids:
                continue
            generators = [streams[i] for i in ids]
            from normalizing_flow.exid_ind.curved_conditions import C0_DIM
            controls = (
                np.stack([g.random((SLOTS, 4), dtype=np.float32) for g in generators]),
                np.stack([g.random(SLOTS, dtype=np.float32) for g in generators]),
                np.stack([g.standard_normal(SLOTS * C0_DIM, dtype=np.float32) for g in generators]),
                np.stack([g.standard_normal(SLOTS * K_DIM, dtype=np.float32) for g in generators]),
            )
            draw = sampler.decode(topo, *controls)
            attempts[ids] += 1
            if (attempts[ids] > max_attempts).any():
                raise ValueError(f"Independent no-ADS generation exhausted at topology {topo}")
            for i, (_, scene) in zip(ids, draw, strict=True):
                if not supports_generated_ego(scene):
                    continue
                if shape_weights is not None and streams[i].random() > probability(scene, shape_weights[topo]):
                    continue
                stream = int(streams[i].integers(0, 2**63 - 1))
                incoming.append((i, scene, stream))
        for begin in range(0, len(incoming), 96):
            subset = incoming[begin:begin + 96]
            scenes = [scene for _, scene, _ in subset]
            seeds = [identity for _, _, identity in subset]
            refs = reference.draw(scenes, seeds)
            ready = []
            for (i, scene, stream), nominal in zip(subset, refs, strict=True):
                risk = reference_envelope(scene, nominal)
                if (risk > cutoff) != requested[i][1]:
                    continue
                if maneuver_weights is not None:
                    weights = maneuver_weights[scene.topology]["acceptance"]
                    if streams[i].random() > weights[motion_cell(kind, nominal)]:
                        continue
                payload = encode_scene(scene)
                root, exogenous = root_digest(payload), exogenous_digest(stream)
                if root in history_roots or exogenous in history_exogs:
                    continue
                row = {"instance_id": content_digest([root, exogenous]), "root_sha256": root,
                       "exogenous_sha256": exogenous, "reference_seed": stream, "scene": payload,
                       "reference_event_risk": risk}
                ready.append((i, row, scene.graph.spec, nominal))
            jobs = [(spec, row["scene"], nominal, sampler.data["speed_limit"], control)
                    for _, row, spec, nominal in ready]
            for (i, row, _, nominal), outcome in zip(ready, executor.map(task, jobs, chunksize=2), strict=True):
                if not outcome["qualified"] or row["root_sha256"] in history_roots or row["exogenous_sha256"] in history_exogs:
                    continue
                accepted[i] = row
                references[i, :len(nominal)] = nominal
                history_roots.add(row["root_sha256"])
                history_exogs.add(row["exogenous_sha256"])
        previous = len(pending)
        pending = [i for i in pending if accepted[i] is None]
        if previous != len(pending):
            print(f"physically admitted {n - len(pending)}/{n}, {int(attempts.sum())} draws", flush=True)
        if checkpoint is not None and (not pending or monotonic() - last_saved >= 60):
            temp = path.with_suffix(".part")
            with temp.open("wb") as stream:
                pickle.dump((digest, accepted, references, attempts, streams), stream, protocol=pickle.HIGHEST_PROTOCOL)
            temp.replace(path)
            last_saved = monotonic()
    return accepted, references, attempts


def run(observations, flow_run, recipe, device, workers, max_attempts, seed, *, native_root=None,
        checkpoint_directory=None, exclusion_path=None):
    world = observations.run / "world_assets/frozen.json"
    response = json.loads((observations.run / "world_assets/causal_response_frozen.json").read_text())
    ad = policy_directory(observations.run) if native_root is None else native_root
    trained = ad / "repair" / recipe if native_root is None else ad / recipe
    weights = trained / "development/frozen_weights.json"
    manifest = json.loads(weights.read_text())
    if manifest["protocol"]["world_sha256"] != sha256(world):
        raise ValueError("Independent weights do not match the world freeze")
    intake = read_artifact_json(world, relocate=True)["qualification_sha256"]
    tail_path, = (Path(name) for name in intake if Path(name).name == "tail.json")
    if sha256(tail_path) != intake[str(tail_path)]:
        raise ValueError("Independent generation must use the frozen development intake")
    scope = json.loads(tail_path.read_text())
    profile_hash = scope.get("heavy_share_calibration_sha256")
    shape_weights = None
    if profile_hash:
        profile = tail_path.with_name("heavy_share_calibration.json")
        if sha256(profile) != profile_hash:
            raise ValueError("The frozen heavy-vehicle calibration changed")
        shape_weights = json.loads(profile.read_text())["strata"]
    maneuver_hash = scope.get("maneuver_calibration_sha256")
    maneuver_weights = {}
    if maneuver_hash:
        profile = tail_path.with_name("maneuver_calibration.json")
        natural_path, = (Path(name) for name in intake if Path(name).name == "natural.json")
        if (sha256(profile) != maneuver_hash or sha256(natural_path) != intake[str(natural_path)]
                or json.loads(natural_path.read_text()).get("maneuver_calibration_sha256") != maneuver_hash):
            raise ValueError("Both final layers require the frozen maneuver calibration")
        maneuver_weights = json.loads(profile.read_text())["strata"]
    count = manifest["pairs_per_layer"]
    history = ad / "repair/historical_exclusions.json" if exclusion_path is None else exclusion_path
    exclusion = read_artifact_json(history, relocate=True)
    if any(sha256(Path(path)) != digest for path, digest in exclusion["earlier_qualification_sha256"].items()):
        raise ValueError("An earlier qualification panel changed after its identities were reserved")
    forbidden = exclusion["identities"]
    roots = {row["root_sha256"] for row in forbidden}
    extern = {row["exogenous_sha256"] for row in forbidden}
    output = ad / "independent"
    output.mkdir(parents=True, exist_ok=True)
    panel = output / "sealed_panel.json"
    if panel.exists():
        raise FileExistsError(panel)
    cutoff = json.loads((observations.run / "slots/inputs.json").read_text())["threshold"]
    reference = ReferenceSampler(observations, device)
    data, samples, plan = {}, {}, {}
    cohort_rng = np.random.SeedSequence(seed).spawn(2)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for kind, outer in zip(("tail", "natural"), cohort_rng, strict=True):
            generator, slot_streams = outer.spawn(2)
            rng = np.random.default_rng(generator)
            prior, severity = proportions(observations, flow_run, kind)
            locations = rng.choice(len(prior), size=count, p=prior)
            indicators = rng.random(count) < severity[locations]
            requested = list(zip(locations.tolist(), indicators.tolist(), strict=True))
            sampler = ScenarioSampler(observations.dataset, flow_run, kind, device)
            checkpoint = None
            if checkpoint_directory is not None:
                checkpoint_directory.mkdir(parents=True, exist_ok=True)
                digest = content_digest(dict(dataset=observations.dataset, kind=kind, requested=requested, seed=seed,
                    history=sha256(history), reserved_roots=sorted(roots), reserved_streams=sorted(extern),
                    world=sha256(world), policy_freeze=sha256(weights), threshold=cutoff, source=sha256(Path(__file__)),
                    flow=sha256(world_component(flow_run, "normalizing_flow") / f"{kind}_staged_flow.pt"),
                    reference=sha256(world_component(observations.run, "diffusion") / "reference_diffusion.pt"),
                    shape=profile_hash, maneuver=maneuver_hash))
                checkpoint = checkpoint_directory / f"{kind}.pkl", digest
            cases, refs, attempts = assign_one_kind(observations, sampler, reference, pool, Control(**response["control"]), kind,
                                                   prior, requested, slot_streams, cutoff, roots, extern, max_attempts,
                                                   shape_weights=shape_weights if kind == "tail" else None,
                                                   maneuver_weights=maneuver_weights.get(kind), checkpoint=checkpoint)
            data[kind], samples[kind] = cases, refs
            plan[kind] = {"topology_prior": prior.tolist(), "source_tail_given_topology": severity.tolist(),
                          "draws": int(attempts.sum()), "largest_draws_per_admitted_instance": int(attempts.max())}
    traces = output / "sealed_references.npz"
    temp = traces.with_suffix(".part.npz")
    np.savez_compressed(temp, **samples)
    temp.replace(traces)
    # Publish the panel last. Its presence proves that both reference digests
    # already exist, including when an interrupted enrollment resumes.
    with TemporaryDirectory(dir=output, prefix=".seal-") as draft:
        staged = Path(draft) / panel.name
        seal_independent(data, [history], staged, count, world_freeze=world, policy_freeze=weights)
        details = {"scene_sha256": sha256(staged), "reference_sha256": sha256(traces), "seed": seed,
                   "heavy_share_calibration_sha256": profile_hash,
                   "maneuver_calibration_sha256": maneuver_hash,
                   "requested_topology_and_risk_cell_draws_are_independent": True, "cohorts": plan}
        receipt = Path(draft) / "sealed_references.json"
        receipt.write_text(json.dumps(details, indent=2) + "\n")
        receipt.replace(output / receipt.name)
        os.link(staged, panel)


def main(dataset):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=MAPPED_EXIT_WORLD)
    parser.add_argument("--flow-run")
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-attempts", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=SEED + 76533)
    args = parser.parse_args()
    obs = Observations(dataset, domain_run(dataset, args.run))
    flow_run = args.flow_run or (args.run if obs.split.get("revised_geometry") else "traffic_world_relational")
    run(obs, domain_run(dataset, flow_run), args.recipe, args.device, args.workers, args.max_attempts, args.seed)
