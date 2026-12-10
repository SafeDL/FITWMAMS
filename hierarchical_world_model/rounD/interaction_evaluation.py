"""Measure contextual interaction and select roundabout tracking thresholds on Val."""

import argparse
import json
from tools.dataset_paths import world_component

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from diffusion.rounD.ablation import conditioned_residual
from diffusion.rounD.reference import References, curved_reference
from hierarchical_world_model.rounD.world import (DT, INTERVAL, Control, World, forward, leader_for,
                                                   merge_gap, newly_conflicting_arrivals, newly_unsafe_following,
                                                   track_reference)
from hierarchical_world_model.rounD.world_evaluation import (WORLD_SOURCES, assets, graph, npc_fit,
                                                              pick_threshold, verify_frozen)
from normalizing_flow.rounD.conditions import Scene, observation, read_events
from normalizing_flow.rounD.staged_flow import BASELINES
from process_dataset.rounD.config import EVT, HISTORY, N, RESULTS, SEED, WORK
from process_dataset.shared.risk_construction import cluster_rate_interval
from process_dataset.shared.safety_envelope_risk import oriented_box_gap
from tools.artifact_paths import PROJECT_ROOT as ROOT


DIFFUSION_RESULTS = world_component(RESULTS, "diffusion")
FLOW_RESULTS = world_component(RESULTS, "normalizing_flow")

MODES = {"log_replay": "logged", "always_reference": "reference", "always_autonomous": "autonomous",
         "selective_handover": "selective", "selective_handover_no_error_bank": "nominal"}
MANEUVERS = {1: "entry", 2: "circulating", 3: "exit"}


def recorded_motion(source, scene):
    raw = source[:len(scene.routes), HISTORY:HISTORY + N]
    speed = np.linalg.norm(raw[..., 3:5], axis=-1)
    return np.concatenate((raw[..., :3], speed[..., None], raw[..., 5:6], np.zeros_like(speed[..., None])), axis=-1).transpose(1, 0, 2)


def known_context(row, scene, trace, observed, begin):
    state = trace[begin]
    theirs = np.flatnonzero(observed[begin, 1:]) + 1
    ego, other = state[0], state[theirs]
    path = scene.paths[0]
    front, rear, merge = False, False, False
    if len(other):
        _, gap = leader_for(path, ego, other, scene.size[theirs], scene.size[0])
        front = bool(gap < 20)
        own = path.to_frenet(ego[:3])
        neighbor = path.to_frenet(other[:, :3])
        behind = own[0] - neighbor[:, 0]
        rear = bool(((behind > .1) & (behind < 22) & (abs(neighbor[:, 2]) < .42) &
                     (abs(neighbor[:, 1] - own[1]) < .55 * (scene.size[theirs, 1] + scene.size[0, 1]))).any())
        _, arrival, _ = merge_gap(path, ego, [scene.paths[i] for i in theirs], other, frozenset(scene.graph.circulating))
        merge = bool(np.isfinite(arrival) and arrival <= 4.)
    omitted = bool(row.omitted_context or ((~observed[begin, 1:]) & (scene.activity[1:, 1] >= begin)).any())
    if omitted:
        context = "omitted_or_not_entered"
    elif (front and (merge or rear)) or (merge and rear):
        context = "multiple_conflict_neighbors"
    elif front:
        context = "front_only"
    elif merge:
        context = "circulating_conflict_only"
    elif rear:
        context = "rear_only"
    else:
        context = "no_relevant_neighbor"
    lane = int(path.lane(path.to_frenet(ego[:3])[0]))
    topology = scene.graph.classify(lane)
    maneuver = "following_or_yielding" if front and not merge else MANEUVERS.get(topology, MANEUVERS.get(row.topology, "unknown"))
    return {"context": context, "maneuver": maneuver, "observed_front": front, "observed_rear": rear,
            "observed_circulating_conflict": merge, "omitted_or_not_entered": omitted}


def extra_negative(scene, trace, observed, candidates):
    for kind, (frame, affected) in candidates.items():
        focal = trace[frame, 0]
        forecast = forward(scene.paths[0], focal)
        for i in np.flatnonzero(observed[frame, 1:]) + 1:
            npc = trace[frame, i]
            if i == affected or np.linalg.norm(npc[:2] - focal[:2]) < 20.:
                continue
            following = forward(scene.paths[i], npc)
            if (oriented_box_gap(forecast, scene.size[0], following, scene.size[i]) > 8.).all():
                return kind, frame, int(i)
    return None


def presence_collision(trace, present, sizes, slot=0):
    gap = oriented_box_gap(trace[:, slot:slot + 1, :3], sizes[slot], trace[..., :3], sizes)
    gap[:, slot] = np.inf
    contacts = (gap <= 0.) & present[:, slot:slot + 1] & present
    return contacts


def measured_geometry(scene, trace, present):
    on_road = scene.graph.on_road(trace[..., :3], scene.size)
    ego = presence_collision(trace, present, scene.size)
    bg = False
    for i in range(1, trace.shape[1]):
        bg |= bool(presence_collision(trace, present, scene.size, i)[:, i + 1:].any())
    return {"collision": bool(ego.any()), "offroad": bool((present[:, 0] & ~on_road[:, 0]).any()),
            "background_collision": bg, "background_offroad": int((present[:, 1:] & ~on_road[:, 1:]).any(axis=0).sum())}


def script_command(kind, begin, frame, world, reference, settings):
    if not begin <= frame < begin + (30 if kind == "entry_acceleration" else 17):
        return None
    _, steering = track_reference(world.vehicles[0], reference[0], frame, settings)
    return (3. if kind == "entry_acceleration" else -6., steering)


def simulate(scene, reference, state, installed, mode, *, script=None, log_only_focal=False):
    if log_only_focal:
        # Execute the focal actor separately, then compare with the actual
        # recorded background trace without changing any simulated state.
        focal = Scene(scene.routes[:1], scene.anchors[:1], scene.physical[:1], scene.graph, scene.activity[:1])
        world = World(focal, reference[:1], installed, mode="reference", historical=state[:1])
    else:
        world = World(scene, reference, installed, mode=mode, historical=state)
    for frame in range(N - 1):
        command = script_command(*script, frame, world, reference, installed.control) if script else None
        world.step(command, external=True)
    return world


def visible_constraint(scene, trace, present, baseline, base_present, begin, slot, gap):
    circulating = frozenset(scene.graph.circulating)
    for frame in range(begin, N, INTERVAL):
        if not present[frame, slot] or not base_present[frame, slot]:
            continue
        ego, npc, ego_base = trace[frame, 0], trace[frame, slot], baseline[frame, 0]
        if np.linalg.norm(ego[:2] - npc[:2]) > 28.:
            continue
        actual = forward(scene.paths[0], ego)[None]
        expected = forward(scene.paths[0], ego_base)[None]
        following = forward(scene.paths[slot], npc)[None]
        size_a, size_b = scene.size[0], scene.size[slot]
        now = oriented_box_gap(actual, size_a, following, size_b) <= 0.
        nominal = oriented_box_gap(expected, size_a, following, size_b) <= 0.
        merge = newly_conflicting_arrivals(scene.paths[0], scene.paths[slot], ego, npc, actual, expected, following,
                                          size_a, size_b, circulating, gap).any()
        rear = newly_unsafe_following(actual, expected, following, ego, npc, size_a, size_b).any()
        if (now.any() and not nominal.any()) or merge or rear:
            return frame
    return -1


def compare_fact(scene, reference, truth, observed, trace, present, world):
    paired = observed[:, 1:] & present[:, 1:]
    d_observed = np.linalg.norm(trace[:, 1:, :2] - truth[:, 1:, :2], axis=-1)
    d_reference = np.linalg.norm(trace[:, 1:, :2] - reference[1:, :, :2].transpose(1, 0, 2), axis=-1)
    if world is None:
        geom = measured_geometry(scene, trace, present)
        kept = len(scene.routes) - 1
    else:
        geom = world.summary()
        kept = int((~world.switched[1:]).sum())
    supported = int(paired.sum())
    reference_supported = int(present[:, 1:].sum())
    return dict(geom, actors=len(scene.routes) - 1, reference_kept=kept, observed_frames=supported,
                observed_missing_frames=int((observed[:, 1:] & ~present[:, 1:]).sum()),
                ade_observed_m=float(d_observed[paired].mean()) if supported else np.nan,
                ade_reference_m=float(d_reference[present[:, 1:]].mean()) if reference_supported else np.nan)


def paired_stimulus(label, scene, trace, present, baseline, base_present, begin, slot, outcome, world, base_world, installed):
    geometry = presence_collision(trace, present, scene.size)
    target_index = np.flatnonzero(geometry[:, slot])
    change = visible_constraint(scene, trace, present, baseline, base_present, begin, slot,
                                float(np.clip(.75 * installed.npc.accepted_gap, .85, 1.15)))
    if world is None:
        handover, action, support, jump = -1, -1, 0., np.nan
    else:
        events = [event for event in world.takeovers if event["slot"] == slot]
        first = events[0] if events else {}
        handover = int(first.get("frame", -1))
        support = float(first.get("support", 0.))
        delta = abs(world.commands[:, slot] - base_world.commands[:, slot])
        visible = present[:-1, slot] & base_present[:-1, slot]
        changed = (delta >= [.5, .05]).any(axis=1)
        differences = np.flatnonzero(changed & visible & (np.arange(N - 1) >= begin))
        action = int(differences[0]) if len(differences) else -1
        if handover >= 0:
            before = trace[handover, slot]
            after = trace[handover + 1, slot]
            jump = max(0., float(np.linalg.norm(after[:2] - before[:2]) - before[3] * DT))
        else:
            jump = np.nan
    return dict(outcome, stimulus=label, stimulus_frame=begin, target_slot=slot,
                visible_constraint_change_frame=change, handover_frame=handover, action_detection_frame=action,
                support_fraction=support, position_step_excess_m=jump,
                target_collision=bool(len(target_index)), target_collision_frame=int(target_index[0]) if len(target_index) else -1,
                prefix_max_state_difference=float(np.max(abs(trace[:begin + 1] - baseline[:begin + 1]))))


def tracking_error(job):
    row, residual, control = job
    scene, state, _ = observation(row, graph())
    reference = curved_reference(scene, residual)
    installed = assets(control, (10., 12.))
    world = simulate(scene, reference, state, installed, "reference")
    difference = np.linalg.norm(world.trace[:, 0, :2] - reference[0, :, :2], axis=-1)
    velocity = abs(world.trace[:, 0, 3] - reference[0, :, 3])
    return {"event_id": row.event_id, "recording_id": row.recording_id,
            "ego_delta_p99_m": float(np.quantile(difference, .99)),
            "ego_speed_delta_p99_mps": float(np.quantile(velocity, .99))}


def tracking_errors(rows, model, control, scale, pool):
    records = [SimpleNamespace(**row) for row in rows.to_dict("records")]
    for start in range(0, len(records), 64):
        chunk = records[start:start + 64]
        scenes = [observation(row, graph())[0] for row in chunk]
        residuals = conditioned_residual(model, scenes, [row.event_id for row in chunk]) * scale
        jobs = [(row, residual, control) for row, residual in zip(chunk, residuals, strict=True)]
        yield from pool.map(tracking_error, jobs, chunksize=2)


def summarize_factual(frame, grouping):
    groups = frame.assign(valid_background=~(frame.background_collision | frame.background_offroad.gt(0)))
    return groups.groupby(grouping, dropna=False).agg(windows=("event_id", "size"), recordings=("recording_id", "nunique"),
        held_actors=("reference_kept", "sum"), actors=("actors", "sum"), ade_observed_m=("ade_observed_m", "mean"),
        ade_reference_m=("ade_reference_m", "mean"), valid_background_fraction=("valid_background", "mean")).reset_index()


def summarize_stimuli(frame, grouping):
    data = frame.assign(handovers=frame.handover_frame.ge(0), visible_changes=frame.visible_constraint_change_frame.ge(0),
                        actions=frame.action_detection_frame.ge(0), transition_failures=frame.position_step_excess_m.gt(1e-5))
    return data.groupby(grouping, dropna=False).agg(windows=("event_id", "size"), recordings=("recording_id", "nunique"),
        handovers=("handovers", "sum"), visible_changes=("visible_changes", "sum"), actions=("actions", "sum"),
        collisions=("target_collision", "sum"), transition_failures=("transition_failures", "sum"),
        max_prefix_difference=("prefix_max_state_difference", "max")).reset_index()


def contrast(data):
    output = []
    for label, group in data[data.stimulus.ne("spatial_negative")].groupby("stimulus"):
        keys = ["recording_id", "event_id", "target_slot", "stimulus_frame"]
        for metric in ("target_collision", "handover_frame"):
            table = group.pivot(index=keys, columns="mode", values=metric)
            if metric == "handover_frame":
                table = table.ge(0)
            by_recording = table.groupby(level="recording_id")
            for comp in ("always_reference", "selective_handover_no_error_bank"):
                full = "selective_handover"
                counts = by_recording.size()
                delta = table[full].astype(int) - table[comp].astype(int)
                per_recording = delta.groupby(level="recording_id").sum()
                lo, hi = cluster_rate_interval(per_recording.loc[counts.index], counts)
                output.append(dict(stimulus=label, metric=metric, comparison=comp, windows=len(delta),
                                   rate_difference=float(delta.mean()), ci95_lower=lo, ci95_upper=hi))
    return pd.DataFrame(output)


def select_tracking(device, workers):
    world_dir = RESULTS / "world_assets"
    frozen = world_dir / "frozen.json"
    if frozen.is_file():
        _, installed = verify_frozen()
        return installed.deviation_m, installed.deviation_speed

    qualification = RESULTS / "qualification/qualification_result.json"
    if json.loads(qualification.read_text())["status"] != "pass":
        raise ValueError("world qualification has not passed")
    selection = world_component(RESULTS, "diffusion") / "ablation_selection.json"
    settings = json.loads(selection.read_text())
    if settings["weight_sha256"] != file_hash(DIFFUSION_RESULTS / "reference_diffusion.pt"):
        raise ValueError("Val selected Diffusion checkpoint has changed")

    reference_tracking = BASELINES / "reference_tracking.json"
    control = Control(**json.loads(reference_tracking.read_text())["control"])
    rows = read_events().query("split == 'val'").groupby(["recording_id", "topology"], group_keys=False).sample(
        frac=.20, random_state=SEED).sort_index()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        evidence = pd.DataFrame(list(tracking_errors(rows, References(device), control, settings["scale"], pool)))
    world_dir.mkdir(parents=True, exist_ok=True)
    tracking = world_dir / "tracking_validation.csv"
    evidence.to_csv(tracking, index=False)
    thresholds = pick_threshold(evidence)
    fitted = npc_fit()
    artifacts = [DIFFUSION_RESULTS / "reference_diffusion.pt", WORK / "npc_calibration.npz",
                 *(FLOW_RESULTS / f"{kind}_staged_flow.pt" for kind in ("natural", "tail"))]
    artifacts.extend((EVT / "events.csv", EVT / "recording_split.json", selection, tracking,
                      qualification, reference_tracking))
    sources = (*WORLD_SOURCES, "diffusion/rounD/ablation.py", "diffusion/shared/masked_residual.py",
               "hierarchical_world_model/rounD/interaction_evaluation.py", "hierarchical_world_model/rounD/qualification.py",
               "normalizing_flow/rounD/staged_flow.py", "normalizing_flow/shared/conditional_stage.py",
               "HighwayEnv/highway_env/road/road.py", "HighwayEnv/highway_env/vehicle/kinematics.py",
               "HighwayEnv/highway_env/vehicle/objects.py", "natural_dataset/rounD/maps/lanelets/0_neuweiler/location0.osm")
    write_json(frozen, {"seed": SEED, "control": asdict(control),
                        "deviation_thresholds": list(thresholds), "residual_decoder": settings,
                        "npc_train_recordings": fitted["train_recordings"].tolist(),
                        "error_library_shape": list(fitted["errors"].shape),
                        "artifact_sha256": {str(path): file_hash(path) for path in artifacts},
                        "world_sources": {name: file_hash(ROOT / name) for name in sources}})
    return thresholds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    print("Frozen Val thresholds", select_tracking(args.device, args.workers), flush=True)
