"""Screen generated scenes with real no-ADS background rollouts."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from diffusion.exid_ind.reference import ReferenceSampler
from hierarchical_world_model.exid_ind.curved_scene_calibration import (
    motion_cell,
    probability,
)
from hierarchical_world_model.exid_ind.curved_world import Control, qualify_background
from normalizing_flow.exid_ind.curved_conditions import (
    K_DIM,
    Observations,
    Scene,
    domain_run,
    legal,
)
from normalizing_flow.exid_ind.curved_flow import KINDS, ScenarioSampler
from normalizing_flow.shared.utils import select_device
from process_dataset.exid_ind.curved_slots import FRAMES, SLOTS
from process_dataset.exid_ind.lanelet_graph import load_graph
from process_dataset.shared.multi_topology_evt import envelope_score
from process_dataset.shared.recording_split import SEED, sha256
from process_dataset.shared.safety_envelope_risk import (
    oriented_box_gap,
    oriented_pair_intrusion,
)
from tools.dataset_paths import MAPPED_EXIT_WORLD, world_component


def encode_scene(scene):
    return {"topology": scene.topology, "routes": list(scene.route_keys), "anchors": scene.anchors.tolist(),
            "activity": scene.activity.tolist(), "classes": scene.classes.tolist(), "size": scene.size.tolist(),
            "c0": scene.c0.tolist(), "k": scene.k.tolist()}


def restore_scene(graph, record):
    return Scene(graph, int(record["topology"]), tuple(record["routes"]), np.asarray(record["anchors"], int),
                 np.asarray(record["activity"], int), np.asarray(record["classes"], int), np.asarray(record["size"], np.float32),
                 np.asarray(record["c0"], np.float32), np.asarray(record["k"], np.float32))


def supports_generated_ego(scene):
    return scene is not None and (not scene.graph.spec.revised_geometry or scene.classes[0] == 0)


def task(job):
    spec, record, reference, maximum_speed, control = job
    return qualify_background(restore_scene(load_graph(spec), record), reference, maximum_speed, control=control)


def features(scene):
    simultaneous = (scene.activity[1:, 0] == 0)
    poses = scene.start()
    gaps = oriented_box_gap(poses[0], scene.size[0], poses[1:][simultaneous], scene.size[1:][simultaneous])
    angles = scene.c0[:, 2]
    return {"slot_count": len(scene.route_keys), "ego_speed_mps": float(scene.c0[0, 3]),
            "closest_gap_m": float(gaps.min()) if len(gaps) else np.nan,
            "heavy_count": int(np.count_nonzero(scene.classes)), "ego_angle_rad": float(angles[0]),
            "heavy_share": float((scene.classes != 0).mean()), "ego_class": int(scene.classes[0])}


def reference_envelope(scene, reference):
    poses = reference[..., :3]
    velocity = reference[..., 3, None] * np.stack((np.cos(poses[..., 2]), np.sin(poses[..., 2])), axis=-1)
    states = np.concatenate((poses, velocity), axis=-1)
    traces = []
    for i, (first, last) in enumerate(scene.activity[1:], 1):
        part = slice(first, last + 1)
        values = np.zeros(FRAMES, np.float32)
        values[part] = oriented_pair_intrusion(states[0, part], scene.size[0], states[i, part], scene.size[i])
        traces.append(values)
    return envelope_score(np.stack(traces)) if traces else 0.


def distribution_comparison(observations, selected, proposed, observed, kind):
    cols = ["slot_count", "ego_speed_mps", "closest_gap_m", "heavy_count", "heavy_share", "ego_angle_rad",
            "reference_event_risk"]
    rows = []
    for topo in range(len(observations.strata)):
        reference = observed.loc[observed.topology.eq(topo)]
        for arm, candidates in (("sampled_legal_C0", proposed), ("qualified_background", selected)):
            subset = candidates.loc[candidates.topology.eq(topo)]
            for col in cols:
                a, b = reference[col].dropna(), subset[col].dropna()
                rows.append(dict(kind=kind, topology=topo, subset=arm, feature=col,
                                 observed_count=len(a), generated_count=len(b),
                                 observed_mean=a.mean(), generated_mean=b.mean(),
                                 observed_q10=a.quantile(.1), observed_median=a.median(), observed_q90=a.quantile(.9),
                                 generated_q10=b.quantile(.1), generated_median=b.median(), generated_q90=b.quantile(.9),
                                 wasserstein=wasserstein_distance(a, b) if len(a) and len(b) else np.nan))
    return pd.DataFrame(rows)


def observed_features(observations, kind, n):
    raw = pd.read_csv(world_component(observations.run, "normalizing_flow") / "observations/rows.csv")
    pool = raw.loc[raw.tail_eligible] if kind == "tail" else raw.loc[raw.split.ne("test")]
    rows = []
    for i, group in pool.groupby("topology"):
        sample = group.sample(n=min(len(group), n), random_state=SEED + i)
        for row in sample.sort_values("recording_id").itertuples(index=False):
            scene, *_ = observations.scene(row.recording_id, row.slot_index)
            if supports_generated_ego(scene):
                rows.append(dict(topology=i, **features(scene), reference_event_risk=row.slot_risk))
    return pd.DataFrame(rows)


def risk_quotas(observations, kind, per_site):
    """Allocate natural severity cells using only measured Train and Val exposure."""
    if kind == "tail":
        return [per_site] * len(observations.strata)
    rows = pd.read_csv(world_component(observations.run, "normalizing_flow") / "observations/rows.csv").query("split != 'test'")
    rates = rows.groupby("topology").tail_eligible.mean().reindex(range(len(observations.strata))).to_numpy()
    targets = rates * per_site
    counts = np.floor(targets).astype(int)
    remainder = int(round(targets.sum()) - counts.sum())
    for i in np.argsort(counts - targets, kind="stable")[:remainder]:
        counts[i] += 1
    return counts.tolist()


def qualified_kind(observations, sampler, references, executor, kind, per_site, limit, seed, minimum_slots,
                   *, risk_calibrated=False, control=Control(), shape_weights=None, maneuver_weights=None):
    data, metrics, kept, traces = [], [], [], []
    cutoff = json.loads((observations.run / "slots/inputs.json").read_text())["threshold"]
    quotas = risk_quotas(observations, kind, per_site) if risk_calibrated else None
    for topo in range(len(observations.strata)):
        rng = np.random.default_rng(np.random.SeedSequence([seed, topo, KINDS.index(kind)]))
        balance_rng = np.random.default_rng(np.random.SeedSequence([seed, topo, 61403]))
        accepted, attempts = 0, 0
        accepted_severity = {True: 0, False: 0}
        caps = {True: quotas[topo], False: per_site - quotas[topo]} if risk_calibrated else None
        while accepted < per_site and attempts < limit:
            amount = min(32, max(8, (per_site - accepted) * 2), limit - attempts)
            draws = sampler.draw(topo, amount, rng)
            viable = [(offset, result) for offset, (_, result) in enumerate(draws)
                      if supports_generated_ego(result) and len(result.route_keys) >= minimum_slots]
            identities = rng.integers(0, 2**63 - 1, size=amount).tolist()
            tr = references.draw([scene for _, scene in viable], [identities[i] for i, _ in viable]) if viable else []
            trace = {i: rf for (i, _), rf in zip(viable, tr, strict=True)}
            risk = {i: reference_envelope(scene, trace[i]) for i, scene in viable}
            initial = dict(viable)
            if risk_calibrated:
                retry = [(i, scene) for i, scene in viable if accepted_severity[risk[i] > cutoff] >= caps[risk[i] > cutoff]]
                for _ in range(2):
                    if not retry:
                        break
                    latent = rng.standard_normal((len(retry), SLOTS * K_DIM), dtype=np.float32)
                    redrawn = sampler.sample_knots([scene for _, scene in retry], latent)
                    new_refs = references.draw(redrawn, [identities[i] for i, _ in retry])
                    for (i, _), drawn, ref in zip(retry, redrawn, new_refs, strict=True):
                        risk[i] = reference_envelope(drawn, ref)
                        trace[i], initial[i] = ref, drawn
                    retry = [(i, scene) for i, scene in retry if accepted_severity[risk[i] > cutoff] >= caps[risk[i] > cutoff]]
            candidates = {i: scene for i, scene in initial.items()
                          if not risk_calibrated or accepted_severity[risk[i] > cutoff] < caps[risk[i] > cutoff]}
            shape_rejected = set()
            if shape_weights is not None:
                accepted_shape = {}
                for i, scene in candidates.items():
                    if balance_rng.random() <= probability(scene, shape_weights[topo]):
                        accepted_shape[i] = scene
                    else:
                        shape_rejected.add(i)
                candidates = accepted_shape
            maneuver_rejected = set()
            if maneuver_weights is not None:
                probabilities = maneuver_weights[topo]["acceptance"]
                maneuver_rejected = {i for i in candidates if balance_rng.random() >
                                     probabilities[motion_cell(kind, trace[i])]}
                candidates = {i: scene for i, scene in candidates.items() if i not in maneuver_rejected}
            work = [(scene.graph.spec, encode_scene(scene), trace[i], sampler.data["speed_limit"], control)
                    for i, scene in candidates.items()]
            results = dict(zip(candidates, executor.map(task, work), strict=True))
            for offset, (initial, final) in enumerate(draws):
                row = {"kind": kind, "topology": topo, "attempt": attempts + offset, "raw_initial_legal": legal(initial),
                       "projected_initial_legal": final is not None, "reference_seed": identities[offset],
                       "heavy_share_filter_rejected": offset in shape_rejected,
                       "maneuver_filter_rejected": offset in maneuver_rejected,
                       "physical_steps": 0, "world_valid_prefix": False, "qualified": False, "selected": False}
                if observations.split.get("revised_geometry"):
                    row["passenger_car_ego"] = initial.classes[0] == 0
                if offset in risk:
                    row["reference_event_risk"] = risk[offset]
                    row["reference_exceeds_evt_u"] = bool(risk[offset] > cutoff)
                    metrics.append(dict(topology=topo, **features(final), attempt=row["attempt"],
                                        reference_event_risk=risk[offset]))
                if offset in results:
                    row.update(results[offset])
                    severity = risk[offset] > cutoff
                    quota_available = not risk_calibrated or accepted_severity[severity] < caps[severity]
                    if row["qualified"] and accepted < per_site and quota_available:
                        payload = encode_scene(candidates[offset])
                        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True)
                        root = hashlib.sha256(encoded.encode()).hexdigest()
                        exogenous = hashlib.sha256(f"{root}:{identities[offset]}".encode()).hexdigest()
                        row.update(selected=True, scenario_sha256=root, exogenous_sha256=exogenous)
                        kept.append({"kind": kind, "scenario_sha256": root, "exogenous_sha256": exogenous,
                                     "reference_seed": identities[offset], "scene": payload})
                        reference = np.zeros((SLOTS, FRAMES, 6), np.float32)
                        reference[:len(final.route_keys)] = trace[offset]
                        traces.append(reference)
                        accepted += 1
                        accepted_severity[severity] += 1
                data.append(row)
            attempts += amount
        print(f"{kind} topology {topo}: {accepted}/{per_site} qualified in {attempts} draws", flush=True)
    return pd.DataFrame(data), pd.DataFrame(metrics), kept, np.asarray(traces)


def run(dataset, run, device, *, per_site, limit, seed, workers, name, kinds, minimum_slots, risk_calibrated, control,
        structural_calibration=None, maneuver_calibration=None):
    observations = Observations(dataset, run)
    destination = run / "qualification" / name
    destination.mkdir(parents=True, exist_ok=True)
    refs = ReferenceSampler(observations, device)
    shape_weights = None
    if structural_calibration is not None:
        profile = json.loads(structural_calibration.read_text())
        if (profile["dataset"] != dataset or profile["control"] != asdict(control) or not risk_calibrated
                or [s["topology"] for s in profile["strata"]] != list(range(len(observations.strata)))):
            raise ValueError("Heavy-vehicle correction and topology intake must use the same controls")
        shape_weights = profile["strata"]
        frozen_profile = destination / "heavy_share_calibration.json"
        if frozen_profile.exists() and sha256(frozen_profile) != sha256(structural_calibration):
            raise ValueError("The qualification label already uses a different heavy-vehicle calibration")
        if not frozen_profile.exists():
            copyfile(structural_calibration, frozen_profile)
    maneuver_weights = {}
    if maneuver_calibration is not None:
        profile = json.loads(maneuver_calibration.read_text())
        if profile["dataset"] != dataset or profile["control"] != asdict(control) or not risk_calibrated:
            raise ValueError("Maneuver weights must match the domain and calibrated physical control")
        maneuver_weights = profile["strata"]
        topology = list(range(len(observations.strata)))
        if any([row["topology"] for row in maneuver_weights[kind]] != topology for kind in kinds):
            raise ValueError("Maneuver calibration must cover each map stratum")
        frozen_profile = destination / "maneuver_calibration.json"
        if frozen_profile.exists() and sha256(frozen_profile) != sha256(maneuver_calibration):
            raise ValueError("The qualification label already uses a different maneuver calibration")
        if not frozen_profile.exists():
            copyfile(maneuver_calibration, frozen_profile)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as executor:
        for kind in kinds:
            sampler = ScenarioSampler(dataset, run, kind, device)
            audit, metrics, kept, traces = qualified_kind(observations, sampler, refs, executor, kind,
                                                          per_site, limit, seed, minimum_slots, risk_calibrated=risk_calibrated,
                                                          control=control, shape_weights=shape_weights if kind == "tail" else None,
                                                          maneuver_weights=maneuver_weights.get(kind))
            all_names = ["topology", "attempt"]
            selected = audit.loc[audit.selected, all_names]
            comparison = distribution_comparison(observations, selected.merge(metrics, on=all_names),
                                                 metrics, observed_features(observations, kind, 384), kind)
            comparison.to_csv(destination / f"{kind}_distribution.csv", index=False)
            audit.to_csv(destination / f"{kind}_attempts.csv", index=False)
            (destination / f"{kind}_instances.json").write_text(json.dumps(kept, separators=(",", ":")) + "\n")
            np.savez_compressed(destination / f"{kind}_references.npz", references=traces)
            target = per_site * len(observations.strata)
            checkpoint = world_component(run, "normalizing_flow") / f"{kind}_staged_flow.pt"
            receipt = {
                "dataset": dataset, "kind": kind, "seed": seed, "flow_sha256": sha256(checkpoint),
                "reference_diffusion_sha256": sha256(world_component(run, "diffusion") / "reference_diffusion.pt"),
                "world_source_sha256": sha256(Path(__file__).with_name("curved_world.py")),
                "instances_sha256": sha256(destination / f"{kind}_instances.json"),
                "references_sha256": sha256(destination / f"{kind}_references.npz"),
                "proposal_count": len(audit), "raw_initial_legal_rate": float(audit.raw_initial_legal.mean()),
                "projected_initial_legal_rate": float(audit.projected_initial_legal.mean()),
                "background_evaluated": int(audit.physical_steps.gt(0).sum()),
                "background_raw_pass_count": int(audit.qualified.sum()),
                "selected": len(kept), "target": target, "passed": len(kept) == target and len(kept) > 0,
                "world_valid_prefix_selected": float(audit.loc[audit.selected, "world_valid_prefix"].mean()) if kept else None,
                "ego_policy_executions": 0, "minimum_active_slots": minimum_slots,
                "risk_calibrated_before_policy_execution": risk_calibrated,
                "selected_evt_exceedances": int(audit.loc[audit.selected, "reference_exceeds_evt_u"].sum())
                if "reference_exceeds_evt_u" in audit else 0,
                "k_resampling_preserves_projected_c0": risk_calibrated,
                "heavy_share_calibration_sha256": sha256(structural_calibration)
                if shape_weights is not None and kind == "tail" else None,
                "heavy_share_filter_rejected": int(audit.heavy_share_filter_rejected.sum()),
                "maneuver_calibration_sha256": sha256(maneuver_calibration) if kind in maneuver_weights else None,
                "maneuver_filter_rejected": int(audit.maneuver_filter_rejected.sum()),
                "tail_quotas_by_topology": risk_quotas(observations, kind, per_site) if risk_calibrated else None,
                "control": asdict(control),
            }
            if observations.split.get("revised_geometry"):
                receipt["generated_ego_class"] = "car"
            (destination / f"{kind}.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(json.dumps(receipt, indent=2), flush=True)


def main(dataset, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=MAPPED_EXIT_WORLD)
    parser.add_argument("--name", default="development_qualification")
    parser.add_argument("--per-site", type=int, default=64)
    parser.add_argument("--limit", type=int, default=1024)
    parser.add_argument("--minimum-slots", type=int, default=1)
    parser.add_argument("--seed", type=int, default=SEED + 217)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    parser.add_argument("--risk-calibrated", action="store_true")
    parser.add_argument("--structural-calibration", type=Path)
    parser.add_argument("--maneuver-calibration", type=Path)
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument("--control-receipt", type=Path)
    tuning.add_argument("--boundary-horizon-s", type=float)
    args = parser.parse_args(argv)
    if Path(args.name).name != args.name or args.name in {".", ".."}:
        parser.error("--name must be a single directory name")
    if args.control_receipt:
        control = Control(**json.loads(args.control_receipt.read_text())["control"])
    elif args.boundary_horizon_s is not None:
        if args.boundary_horizon_s <= 0:
            parser.error("--boundary-horizon-s must be positive")
        control = Control(boundary_horizon_s=args.boundary_horizon_s)
    else:
        control = Control()
    run(dataset, domain_run(dataset, args.run), select_device(args.device), per_site=args.per_site, limit=args.limit,
        seed=args.seed, workers=args.workers, name=args.name, kinds=args.kinds, minimum_slots=args.minimum_slots,
        risk_calibrated=args.risk_calibrated, control=control, structural_calibration=args.structural_calibration,
        maneuver_calibration=args.maneuver_calibration)
