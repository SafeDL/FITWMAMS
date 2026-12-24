"""Read-only official planner comparison on sealed Lanelet2 cases."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import intersects_xy

from ads.common import policy_directory
from ads.common.lanelet_planner import ARMS, published_policy, rollout
from hierarchical_world_model.exid_ind.curved_calibration import load_train_assets
from hierarchical_world_model.exid_ind.curved_evaluation import scene_identity
from hierarchical_world_model.exid_ind.curved_qualification import restore_scene
from hierarchical_world_model.exid_ind.curved_world import tangent
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run, legal
from process_dataset.exid_ind.curved_slots import CLASSES, FRAMES
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import SEED, sha256
from process_dataset.shared.safety_envelope_risk import oriented_box_gap
from tools.artifact_paths import (
    PROJECT_ROOT,
    read_artifact_json,
    relocated_source_digest,
)
from tools.dataset_paths import MAPPED_EXIT_WORLD


@lru_cache(maxsize=1)
def history_table(dataset, recording):
    path = PROJECT_ROOT / "natural_dataset" / dataset / "data" / f"{recording:02d}_tracks.csv"
    columns = ["trackId", "frame", "xCenter", "yCenter", "xVelocity", "yVelocity", "xAcceleration", "yAcceleration"]
    frame = pd.read_csv(path, usecols=columns)
    return frame.set_index(["trackId", "frame"])[columns[2:]].sort_index()


def native_history(dataset, recording, frame, ids):
    table = history_table(dataset, recording)
    key = pd.MultiIndex.from_product([ids, np.arange(frame - 50, frame)], names=("trackId", "frame"))
    values = table.reindex(key).to_numpy().reshape(len(ids), 50, 6).transpose(1, 0, 2)
    valid = np.isfinite(values).all(axis=-1)
    values[~valid] = 0.
    return values, valid


def pack_recorded_reference(scene, state, coord):
    n = len(scene.route_keys)
    data = np.empty((n, FRAMES, 6), dtype=np.float32)
    for i, (first, last) in enumerate(scene.activity):
        indices = np.clip(np.arange(FRAMES), first, last)
        data[i] = np.column_stack((state[i, indices, :3], np.linalg.norm(state[i, indices, 3:5], axis=1),
                                   coord[i, indices, :2]))
    return data


def initial_observed_legal(scene, reference):
    first = scene.activity[:, 0]
    pos = reference[np.arange(len(first)), first, :3]
    if not scene.graph.on_road(pos, scene.size).all():
        return False
    i, j = np.triu_indices(len(first), 1)
    together = first[i] == first[j]
    i, j = i[together], j[together]
    return bool((oriented_box_gap(pos[i], scene.size[i], pos[j], scene.size[j]) > 0.).all())


def recorded_cases(observations, per_recording=0):
    rows = observations.windows.query("slot_index >= 0 and split == 'test'").sort_values(["recording_id", "slot_index"])
    for recording, group in rows.groupby("recording_id"):
        if per_recording and len(group) > per_recording:
            group = group.sample(n=per_recording, random_state=SEED + int(recording)).sort_values("slot_index")
        path = observations.run / "slots/recordings" / f"{recording:02d}.npz"
        with np.load(path) as block:
            actors = block["actors"]
        for row in group.itertuples(index=False):
            scene, state, coord = observations.scene(recording, row.slot_index)
            reference = pack_recorded_reference(scene, state, coord)
            case = {"instance_id": f"{observations.dataset}:recorded:{scene_identity(row)}", "source": "recorded",
                    "recording_id": int(recording), "site_id": int(row.site_id), "variant": row.variant,
                    "ego_id": int(row.ego_id), "frame": int(row.frame), "slot_index": int(row.slot_index),
                    "vru_omitted_context": bool(row.vru_omitted_context), "neighbor_context": row.neighbor_context,
                    "interaction": row.interaction, "eligible": initial_observed_legal(scene, reference),
                    "human_progress_m": float(reference[0, -1, 4] - reference[0, 0, 4])}
            yield case, scene, reference, actors[row.slot_index, :len(scene.route_keys)]


def generated_cases(observations, kind, folder=None):
    folder = folder or observations.run / "qualification/development_qualification"
    protocol = json.loads((folder / f"{kind}.json").read_text())
    instances = folder / f"{kind}_instances.json"
    traces = folder / f"{kind}_references.npz"
    if (not protocol["passed"] or protocol["instances_sha256"] != sha256(instances)
            or protocol["references_sha256"] != sha256(traces)):
        raise ValueError("Gate A requires an intact no-ADS admission receipt")
    cases = json.loads(instances.read_text())
    with np.load(traces) as data:
        references = data["references"]
    # Allocate exactly 256 generated cases across all strata without ADS results.
    quotas = {i: 256 // len(observations.strata) + int(i < 256 % len(observations.strata))
              for i in range(len(observations.strata))}
    for item, ref in zip(cases, references, strict=True):
        topo = item["scene"]["topology"]
        if quotas[topo] <= 0:
            continue
        quotas[topo] -= 1
        scene = restore_scene(observations.graph_for_topology(topo), item["scene"])
        meta = {"instance_id": item["exogenous_sha256"], "source": kind,
                "scenario_sha256": item["scenario_sha256"], "exogenous_sha256": item["exogenous_sha256"],
                "recording_id": None, "site_id": scene.graph.spec.site, "variant": scene.graph.spec.variant,
                "vru_omitted_context": False, "eligible": legal(scene), "qualification_sha256": sha256(folder / f"{kind}.json")}
        yield meta, scene, ref[:len(scene.route_keys)], None
    if any(quotas.values()):
        raise ValueError(f"Insufficient clean generated {kind} cases for Gate A")


def assess_world(meta, world):
    i = world.frame
    state = world.trace[:i + 1, 0]
    scene = world.scene
    path = scene.paths[0]
    progress = path.to_frenet(state[:, :3])[:, 0]
    contacts = sorted(right for left, right in world.collision_pairs if left == 0)
    contact = bool(contacts)
    collision_kind = "none"
    mechanism = "none"
    if contact:
        slot = contacts[0]
        rival = world.trace[i, slot, :3]
        delta = rival[:2] - state[-1, :2]
        tangent_ego = tangent(state[-1, 2])
        longitudinal = delta @ tangent_ego
        lateral = delta @ np.array([-tangent_ego[1], tangent_ego[0]])
        side = abs(lateral) > abs(longitudinal)
        collision_kind = "side" if side else ("front" if longitudinal >= 0 else "rear")
        heading_gap = abs(wrap(rival[2] - state[-1, 2]))
        contact_routes = (path, scene.paths[slot])
        lane_roles = {scene.graph.lanes[int(identifier)].role for route in contact_routes
                      for identifier in route.lane_ids}
        if np.deg2rad(55.) <= heading_gap <= np.deg2rad(125.):
            mechanism = "transverse_crossing"
        elif heading_gap > np.deg2rad(125.):
            mechanism = "opposing_paths"
        elif lane_roles.intersection({"onramp", "offramp", "interchange"}):
            mechanism = "ramp_interaction"
        elif side or heading_gap > np.deg2rad(15.):
            mechanism = "lateral_overlap"
        else:
            mechanism = "longitudinal_contact"
    offroad = bool(world.offroad[0])
    reference = world.references[0]
    approach = scene.graph.lanes[int(path.lane(reference[0, 4]))]
    angle = float(wrap(reference[-1, 2] - reference[0, 2]))
    maneuver = ("left" if angle > np.deg2rad(30.) else
                "right" if angle < -np.deg2rad(30.) else "through")
    nominal_progress = float(reference[-1, 4] - reference[0, 4])
    stable_freeflow = (approach.role == "through" and maneuver == "through"
                       and reference[:, 3].min() >= 20.
                       and not world.present[:i + 1, 1:].any())
    priority_zone = scene.graph.conflict_area
    in_priority_zone = bool(intersects_xy(priority_zone, *state[-1, :2]))
    return {**meta, "physical_steps": i, "collision": contact, "offroad": offroad, "violation": contact or offroad,
            "collision_sector": collision_kind, "collision_mechanism": mechanism,
            "progress_m": float(progress[-1] - progress[0]), "nominal_progress_m": nominal_progress,
            "route_heading_change_rad": angle, "route_turn": maneuver, "approach_role": approach.role,
            "map_speed_limit_mps": approach.speed_limit or scene.graph.spec.speed_limit,
            "ego_vehicle_length_m": float(scene.size[0, 0]),
            "ego_vehicle_class": CLASSES[world.assets.dataset][scene.classes[0]],
            "terminal_in_mapped_priority_area": in_priority_zone,
            "isolated_high_speed_reference": bool(stable_freeflow),
            "nominal_mean_speed_mps": float(reference[:i + 1, 3].mean()),
            "mean_braking_mps2": float(np.maximum(-world.commands[:i, 0, 0], 0.).mean()) if i else 0.,
            "mean_speed_mps": float(state[:, 3].mean()), "initial_speed_mps": float(state[0, 3]),
            "world_valid_prefix": not any(a > 0 for a, _ in world.collision_pairs) and not bool(world.offroad[1:].any()),
            "handover_count": len(world.takeovers)}


def record_digest(cases, flow_seed):
    body = json.dumps([flow_seed, *(meta for meta, *_ in cases)], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def run(dataset, run, device, *, batch_size=24, qualified_panel=None, recorded_per_recording=0):
    observations = Observations(dataset, run)
    observations.require_log_replay_gate()
    revised = observations.split.get("revised_geometry", False)
    upstream = run / "world_assets"
    world_path = upstream / "frozen.json"
    response_path = upstream / "causal_response_frozen.json"
    if not world_path.is_file():
        raise FileNotFoundError(f"Gate A awaits frozen world evidence at {world_path}")
    world_freeze = read_artifact_json(world_path, relocate=True)
    response = json.loads(response_path.read_text())
    if world_freeze["causal_response_sha256"] != sha256(response_path):
        raise ValueError("Mismatch between frozen world and selected response")
    if world_freeze.get("status") != "pass":
        raise ValueError("Gate A requires passed world validation")
    runtime = PROJECT_ROOT / "hierarchical_world_model/exid_ind"
    if any(sha256(runtime / name) != relocated_source_digest(runtime / name, world_freeze["source_sha256"][name],
                                                           dataset=dataset)
           for name in ("curved_world.py", "curved_support.py")):
        raise ValueError("The frozen traffic execution source has changed")
    expected_panels = {Path(path).name: digest for path, digest in world_freeze["qualification_sha256"].items()}
    if qualified_panel is None:
        parents = {Path(path).parent for path in world_freeze["qualification_sha256"]}
        qualified_panel, = parents
    if any(sha256(qualified_panel / name) != digest for name, digest in expected_panels.items()):
        raise ValueError("Gate A development differs from the world qualification evidence")
    from hierarchical_world_model.exid_ind.curved_world import Control
    assets = load_train_assets(run, response["thresholds"], Control(**response["control"]))
    output = policy_directory(run) / "gate_a"
    output.mkdir(parents=True, exist_ok=True)
    prepared = list(generated_cases(observations, "tail", qualified_panel)) + list(generated_cases(observations, "natural", qualified_panel))
    panel = output / "generated_panel.json"
    frozen_panel = [x[0] for x in prepared]
    if panel.is_file() and json.loads(panel.read_text()) != frozen_panel:
        raise ValueError("Gate A generated panel was already sealed")
    if not panel.is_file():
        panel.write_text(json.dumps(frozen_panel, indent=2) + "\n")
    evidence = {}
    for arm in ARMS:
        policy, tracker, release = published_policy(arm, device, native_lqr=revised)
        schedule = {"tail": lambda: (p for p in prepared if p[0]["source"] == "tail"),
                    "natural": lambda: (p for p in prepared if p[0]["source"] == "natural"),
                    "recorded": lambda: recorded_cases(observations, recorded_per_recording)}
        batches = output / "batches" / arm
        batches.mkdir(parents=True, exist_ok=True)
        items = []
        protocol = {"arm": arm, "seed": SEED, "world_sha256": sha256(world_path),
                    "analysis_sha256": sha256(Path(__file__)),
                    "generated_panel_sha256": sha256(panel), "release": release, "training_updates": 0,
                    "road_conflict_forecast": None, "recorded_is_diagnostic": True,
                    "recorded_windows_per_recording": recorded_per_recording, "batch_size": batch_size}
        if revised:
            protocol["tracker"] = tracker.__name__
            protocol["planner_features_sha256"] = sha256(Path(__file__).with_name("lanelet_planner.py"))
        protocol_path = batches / "protocol.json"
        if protocol_path.is_file():
            recorded = json.loads(protocol_path.read_text())
            source = relocated_source_digest(__file__, recorded["analysis_sha256"])
            if {**recorded, "analysis_sha256": source} != protocol:
                raise ValueError(f"Gate A policy protocol changed under {batches}")
            protocol = recorded
        else:
            protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
        for label, factory in schedule.items():
            from itertools import islice
            entries = factory()
            start = 0
            while True:
                block = list(islice(entries, batch_size))
                if not block:
                    break
                physical = []
                discarded = []
                for meta, scene, ref, actors in block:
                    if not meta["eligible"]:
                        discarded.append(dict(meta, physical_steps=0))
                        continue
                    history = native_history(dataset, meta["recording_id"], meta["frame"], actors) if actors is not None else None
                    physical.append((meta, scene, ref, history))
                path = batches / f"{label}_{start:05d}.json"
                checksum = record_digest(block, SEED)
                if path.is_file():
                    saved = json.loads(path.read_text())
                    if saved["input_sha256"] != checksum:
                        raise ValueError(f"Invalid Gate A resume input at {path}")
                    rows = saved["rows"]
                else:
                    worlds = rollout(physical, assets, policy, tracker)
                    rows = [assess_world(entry[0], world) for entry, world in zip(physical, worlds, strict=True)]
                    rows.extend(discarded)
                    temp = path.with_suffix(".part")
                    temp.write_text(json.dumps({"input_sha256": checksum, "rows": rows}, indent=2) + "\n")
                    temp.replace(path)
                items.extend(rows)
                start += len(block)
                if start % (batch_size * 8) == 0 or len(block) < batch_size:
                    print(f"Gate A {arm} {label}: {start} windows", flush=True)
        del policy
        frame = pd.DataFrame(items)
        frame.to_csv(output / f"{arm}_outcomes.csv", index=False)
        usable = frame.loc[frame.eligible].copy()
        for endpoint in ("collision", "offroad", "violation", "world_valid_prefix"):
            usable[endpoint] = usable[endpoint].astype(bool)
        summary = usable.groupby(["source", "site_id"], as_index=False).agg(
            windows=("instance_id", "size"), collision=("collision", "mean"), offroad=("offroad", "mean"),
            violation=("violation", "mean"), progress_m=("progress_m", "mean"), mean_speed_mps=("mean_speed_mps", "mean"),
            world_valid_prefix=("world_valid_prefix", "mean"), physical_steps=("physical_steps", "sum"))
        summary.to_csv(output / f"{arm}_by_site.csv", index=False)
        evidence[arm] = {"release": release, "outcomes_sha256": sha256(output / f"{arm}_outcomes.csv"),
                         "eligible_by_source": usable.groupby("source").size().to_dict(),
                         "offroad_by_source": usable.groupby("source").offroad.mean().to_dict(),
                         "violation_by_source": usable.groupby("source").violation.mean().to_dict()}
    job = {"status": "awaiting_native_and_physical_audit", "dataset": dataset, "arms": evidence,
           "generated_panel_sha256": sha256(panel), "world_sha256": sha256(world_path), "road_conflict_forecast": None,
           "recorded_windows_per_recording": recorded_per_recording, "training_updates": 0}
    if revised:
        job.update(tracker="NativeTracker", long_lanelets_segmented=True)
    (output / "read_only_comparison.json").write_text(json.dumps(job, indent=2) + "\n")
    if revised:
        from ads.common.cross_domain_playback import development_playbacks

        development_playbacks(observations, None, None, device, batch_size, stage="gate-a")


def main(dataset):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=MAPPED_EXIT_WORLD)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--recorded-per-recording", type=int, default=0,
                        help="Fixed Gate A diagnostic count per Test recording, or all windows with zero")
    parser.add_argument("--qualified-panel", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.recorded_per_recording < 0:
        parser.error("Batch size must be positive and the diagnostic window limit must be nonnegative")
    run(dataset, domain_run(dataset, args.run), args.device, batch_size=args.batch_size, qualified_panel=args.qualified_panel,
        recorded_per_recording=args.recorded_per_recording)
