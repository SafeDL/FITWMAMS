"""Validate factual modes and controlled causal responses on isolated recordings."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

from diffusion.exid_ind.reference import ReferenceSampler
from hierarchical_world_model.exid_ind.curved_calibration import load_train_assets
from hierarchical_world_model.exid_ind.curved_qualification import (
    encode_scene,
    restore_scene,
)
from hierarchical_world_model.exid_ind.curved_world import (
    DT,
    Control,
    CurvedWorld,
    conflict_geometry,
    constrained_tracking,
    occupancy_mask,
    steer_for_target,
    tangent,
    track_reference,
)
from normalizing_flow.exid_ind.curved_conditions import (
    LOG_REPLAY_EVIDENCE,
    LOG_REPLAY_MOVING_CENTER_LIMIT,
    Observations,
    domain_run,
)
from normalizing_flow.shared.utils import select_device
from process_dataset.exid_ind.curved_slots import FRAMES, decode_route
from process_dataset.shared.geometry import wrap
from process_dataset.exid_ind.lanelet_graph import load_graph
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import (
    PROJECT_ROOT,
    recorded_protocol,
    relocated_source_digest,
    resolve_artifact_path,
)
from tools.dataset_paths import MAPPED_EXIT_WORLD, world_component

MODES = ("log_replay", "always_reference", "always_autonomous", "selective_handover")
THRESHOLDS = ((.6, .8), (.95, 1.35), (1.35, 1.8), (1.8, 2.5))
STIMULI = {
    "exiD": ("ramp_entry_acceleration", "mainline_brake", "lateral_approach", "spatial_negative"),
    "inD": ("unprotected_entry", "early_yield", "spatial_negative"),
}


def scene_identity(row):
    return f"{row.recording_id}:{row.ego_id}:{row.frame}"


def measured_replay(scene, measured):
    count = len(scene.route_keys)
    value = np.zeros((FRAMES, count, 6))
    value[:, :, :3] = measured[:count, :, :3].transpose(1, 0, 2)
    value[:, :, 3] = np.linalg.norm(measured[:count, :, 3:5], axis=-1).T
    value[:, :, 4] = measured[:count, :, 5].T
    return value


def replay_ego_corridor(graph, path, poses, size):
    on_road = graph.on_road(poses, size)
    exit_frame = -1
    exit_gate = graph.exits.get(int(path.lane_ids[-1]))
    if exit_gate is not None and on_road[0]:
        continuation, clear = exit_gate.state(poses, size)
        on_road |= continuation
        offroad = np.flatnonzero(~on_road)
        complete = np.flatnonzero(clear & (np.arange(len(clear)) > 0))
        if len(complete) and (not len(offroad) or complete[0] < offroad[0]):
            exit_frame = int(complete[0])
            on_road[exit_frame + 1:] = True
    return on_road, exit_frame


def audit_log_replay(observations):
    """Compare both map geometries on the same measured ego footprints."""
    if not observations.split.get("revised_geometry"):
        raise ValueError("The paired log-replay audit requires the revised Lanelet2 geometry")
    rows = observations.windows.query("slot_index >= 0 and split == 'test'").sort_values(["recording_id", "slot_index"])
    output = observations.run / "world_evaluation/log_replay_gate"
    output.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for recording, group in rows.groupby("recording_id"):
        graph = observations.graph(recording)
        original = load_graph(replace(graph.spec, revised_geometry=False))
        states, _, dimensions, routes, *_ = observations.recording(recording)
        for row in group.itertuples(index=False):
            i = row.slot_index
            family = decode_route(routes[i, 0])
            path = graph.route(*family)
            poses, size = states[i, 0, :, :3], dimensions[i, 0]
            original_bad = ~original.on_road(poses, size)
            patched_bad = ~graph.on_road(poses, size)
            replay, exit_frame = replay_ego_corridor(graph, path, poses, size)
            final_bad = ~replay
            outcomes.append({"window_id": scene_identity(row), "recording_id": recording,
                             "site_id": row.site_id, "variant": row.variant, "interaction": row.interaction,
                             "neighbor_context": row.neighbor_context, "vru_omitted_context": row.vru_omitted_context,
                             "baseline_offroad_frames": int(original_bad.sum()),
                             "seam_corrected_frames": int((original_bad & ~patched_bad).sum()),
                             "exit_corrected_frames": int((patched_bad & ~final_bad).sum()),
                             "remaining_offroad_frames": int(final_bad.sum()), "exit_frame": exit_frame,
                             "new_offroad_frames": int((final_bad & ~original_bad).sum())})
        print(f"{observations.dataset} log replay recording {recording:02d}: {len(group)} windows", flush=True)
    table = pd.DataFrame(outcomes)
    path = output / "ego_corridor.csv"
    table.to_csv(path, index=False)
    summary = table.assign(baseline_offroad=table.baseline_offroad_frames.gt(0),
                           revised_offroad=table.remaining_offroad_frames.gt(0),
                           completed_exit=table.exit_frame.ge(0))
    by_recording = summary.groupby(["recording_id", "site_id", "variant"], as_index=False).agg(
        windows=("window_id", "size"), baseline_offroad=("baseline_offroad", "sum"),
        revised_offroad=("revised_offroad", "sum"), completed_exits=("completed_exit", "sum"))
    by_recording.to_csv(output / "by_recording.csv", index=False)
    result = {"dataset": observations.dataset, "test_recordings": list(by_recording.recording_id),
              "windows": len(summary), "baseline_offroad": int(summary.baseline_offroad.sum()),
              "revised_offroad": int(summary.revised_offroad.sum()),
              "baseline_offroad_rate": float(summary.baseline_offroad.mean()),
              "revised_offroad_rate": float(summary.revised_offroad.mean()),
              "seam_corrected_frames": int(summary.seam_corrected_frames.sum()),
              "exit_corrected_frames": int(summary.exit_corrected_frames.sum()),
              "new_offroad_frames": int(summary.new_offroad_frames.sum()),
              "lanelet_geometry_sha256": sha256(PROJECT_ROOT / "process_dataset/exid_ind/lanelet_graph.py"),
              "windows_sha256": sha256(observations.run / "slots/windows.csv"),
              "ego_corridor_sha256": sha256(path), "passed": False}
    report = output / "report.json"
    report.write_text(json.dumps(result, indent=2) + "\n")

    from hierarchical_world_model.exid_ind.replay.annotation_audit import (
        run as check_annotations,
    )
    from hierarchical_world_model.exid_ind.replay.map_audit import check_maps
    from hierarchical_world_model.exid_ind.replay.opendrive_check import (
        main as check_opendrive,
    )

    maps = check_maps(observations, output)
    annotations = check_annotations(observations.dataset, run_name=observations.run.name)
    companion = check_opendrive(observations.dataset, run_name=observations.run.name)
    moving = annotations["moving_windows"]
    center_outside = annotations["moving_center_over_0p25m_outside_windows"]
    center_rate = center_outside / moving if moving else 1.
    checks = {
        "geometry_and_seams": maps["map_seams_only"] and not result["new_offroad_frames"],
        "source_annotations_and_maps": bool(
            annotations["max_slot_raw_position_delta_m"] < .001
            and annotations["same_annotated_dimensions_to_mm_windows"] == result["windows"]
            and not annotations["sealed_offroad_raw_legal_windows"]
            and not annotations["sealed_legal_raw_offroad_windows"]
            and annotations["orthophoto_samples_in_image"]
            and companion.slot_windows.sum() == result["windows"]
            and companion.remaining_lanelet_windows.sum() == result["revised_offroad"]),
        "moving_center": bool(moving and center_rate <= LOG_REPLAY_MOVING_CENTER_LIMIT),
        "highway_env_exits": maps["all_exits_verified"],
    }
    result.update(**maps, moving_windows=moving, moving_center_outside_windows=center_outside,
                  moving_center_outside_rate=center_rate, moving_center_outside_limit=LOG_REPLAY_MOVING_CENTER_LIMIT,
                  checks=checks, passed=all(checks.values()),
                  evidence_sha256={name: sha256(output / name) for name in LOG_REPLAY_EVIDENCE})
    pending = report.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2) + "\n")
    pending.replace(report)
    return result


def natural_metrics(scene, measured, trace, present, reference, mode, world=None):
    target = measured_replay(scene, measured)
    recorded = occupancy_mask(scene)
    valid = present & recorded
    background = np.arange(len(scene.route_keys)) > 0
    delta = np.linalg.norm(trace[:, background, :2] - target[:, background, :2], axis=-1)
    measured_ok = valid[:, background]
    observed_count, paired_count = int(recorded[:, background].sum()), int(measured_ok.sum())
    end = scene.activity[background, 1]
    actors = np.flatnonzero(background)
    last_valid = valid[end, actors]
    rows = {
        "mode": mode, "paired_background_frames": paired_count, "observed_background_frames": observed_count,
        "background_ade_m": float(delta[measured_ok].mean()) if paired_count else np.nan,
        "background_fde_m": float(delta[end, np.arange(len(end))][last_valid].mean()) if last_valid.any() else np.nan,
        "covered_endpoints": int(last_valid.sum()), "background_count": len(end),
        "reference_ade_m": float(np.linalg.norm(trace[:, background, :2] - reference[background, :, :2].transpose(1, 0, 2),
                                               axis=-1)[measured_ok].mean()) if paired_count else np.nan,
        "handover_actors": int(world.switched[1:].sum()) if world else 0,
    }
    if world:
        rows.update(ego_offroad=bool(world.offroad[0]), background_offroad=int(world.offroad[1:].sum()),
                    background_collision=any(i > 0 for i, _ in world.collision_pairs),
                    ego_contact=any(i == 0 for i, _ in world.collision_pairs))
        if world.corridor_clearance is not None:
            rows.update(corridor_control_steps=int(world.corridor_control_steps.sum()),
                        corridor_control_changes=int(world.corridor_control_changes.sum()))
    else:
        i, j = np.where(present)
        off = np.zeros_like(present)
        off[i, j] = ~scene.graph.on_road(trace[i, j, :3], scene.size[j])
        if scene.graph.exits:
            legal, exit_frame = replay_ego_corridor(scene.graph, scene.paths[0], trace[:, 0, :3], scene.size[0])
            off[:, 0] = ~legal
            if exit_frame >= 0:
                present = present.copy()
                present[exit_frame + 1:, 0] = False
        from process_dataset.shared.safety_envelope_risk import oriented_box_gap
        a, b = np.triu_indices(len(scene.route_keys), 1)
        f, ix = np.where(present[:, a] & present[:, b])
        collisions = oriented_box_gap(trace[f, a[ix], :3], scene.size[a[ix]], trace[f, b[ix], :3], scene.size[b[ix]]) <= 0
        rows.update(ego_offroad=bool(off[:, 0].any()), background_offroad=int(off[:, 1:].any(axis=0).sum()),
                    background_collision=bool((a[ix][collisions] > 0).any()),
                    ego_contact=bool((a[ix][collisions] == 0).any()))
    return rows


def stimulus_choices(dataset, scene, reference):
    if len(scene.route_keys) < 2:
        return {}
    candidates = {}
    paths = scene.paths
    present = occupancy_mask(scene)
    for f in (15, 25, 35):
        ego = reference[0, f]
        active = np.flatnonzero(present[f])[1:]
        if not len(active):
            continue
        axis = tangent(ego[2])
        normal = np.array([-axis[1], axis[0]])
        for i in active:
            other = reference[i, f]
            relative = other[:2] - ego[:2]
            longitudinal, lateral = relative @ axis, relative @ normal
            heading_gap = abs(wrap(ego[2] - other[2]))
            conflict = [(s - ego[4], t - other[4]) for s, t in conflict_geometry(paths[0], paths[i])]
            if dataset == "exiD":
                if -50 < longitudinal < -8 and abs(lateral) < 1.75 and ego[3] >= 15. and heading_gap < .20:
                    candidates.setdefault("mainline_brake", (f, i, 0.))
                if -25 < longitudinal < 10 and 2.5 < abs(lateral) < 5.0 and heading_gap < .25 and ego[3] > 12.:
                    candidates.setdefault("lateral_approach", (f, i, np.sign(lateral)))
                lane = scene.graph.lanes[int(paths[0].lane(ego[4]))]
                if lane.role in {"onramp", "interchange"} and any(3 < a < 60 and -15 < b < 60 for a, b in conflict):
                    candidates.setdefault("ramp_entry_acceleration", (f, i, 0.))
            elif any(1.5 < a < 24 and -3. < b < 24 for a, b in conflict):
                if any(ident in scene.graph.yield_lanes for ident in paths[0].lane_ids):
                    candidates.setdefault("unprotected_entry", (f, i, 0.))
                if ego[3] > 2.:
                    candidates.setdefault("early_yield", (f, i, 0.))
            future = slice(f, int(scene.activity[i, 1]) + 1)
            separation = np.linalg.norm(reference[0, future, :2] - reference[i, future, :2], axis=-1)
            same_route_support = dataset == "inD" and not set(paths[0].lane_ids).isdisjoint(paths[i].lane_ids)
            if (abs(lateral) > (6.5 if dataset == "exiD" else 4.0)
                    and separation.min() > (15. if dataset == "exiD" else 12.)
                    and not any(-7 < a < 70 and -7 < b < 70 for a, b in conflict)
                    and not same_route_support
                    and disjoint_reference_corridors(reference[0, future, :2], reference[i, future, :2],
                                                     scene.size[0], scene.size[i], any_heading=dataset == "inD")):
                candidates.setdefault("spatial_negative", (f, i, 0.))
    return candidates


def disjoint_reference_corridors(ego, neighbor, ego_size, neighbor_size, *, any_heading=False):
    def swept_path(xy):
        keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-6]
        cleaned = xy[keep]
        return Point(cleaned[0]) if len(cleaned) == 1 else LineString(cleaned)

    extent = (np.linalg.norm(ego_size) + np.linalg.norm(neighbor_size)
              if any_heading else ego_size[1] + neighbor_size[1])
    limit = extent / 2 + .8
    return swept_path(ego).distance(swept_path(neighbor)) > limit


def stimulated_command(world, setting):
    kind, first, _, sign = setting
    f, ego = world.frame, world.vehicles[0]
    a, steer = track_reference(ego, world.references[0], f, world.control)
    age = f - first
    if not 0 <= age < 30:
        return corridor_script(world, a, steer)
    route = ego.path
    state = world.trace[f, 0]
    s = route.to_frenet(state[:3])[0]
    progress = s + max(2.0, ego.speed * .38)
    nominal = world.references[0]
    lateral = np.interp(progress, nominal[:, 4], nominal[:, 5])
    if kind == "lateral_approach":
        lateral += sign * 2.1 * min(1., age / 15.)
    pose = route.from_frenet(progress, lateral)
    if kind in {"mainline_brake", "early_yield", "spatial_negative"}:
        a = -5.2 if kind != "early_yield" else -3.5
    elif kind in {"ramp_entry_acceleration", "unprotected_entry"}:
        a = 2.6
    rear = pose[:2] - ego.LENGTH / 2 * tangent(pose[2])
    return corridor_script(world, a, steer_for_target(ego, rear, world.control.steering_limit))


def corridor_script(world, acceleration, steering):
    """Keep a controlled test stimulus executable using road geometry only."""
    state = world.trace[world.frame, 0:1]
    command = np.asarray([[np.clip(acceleration, max(-world.control.brake_limit, -state[0, 3] / DT),
                                    world.control.accel_limit), steering]])
    constrained_tracking(world.scene.graph, state, world.size[:1], command, [0], world.control)
    return command[0]


def replay(scene, reference, assets, mode, stimulus=None, ego_observed=None):
    world = CurvedWorld(scene, reference, assets, mode=mode)
    for f in range(FRAMES - 1):
        if stimulus is not None:
            command = stimulated_command(world, stimulus)
        elif ego_observed is not None:
            command = track_reference(world.vehicles[0], ego_observed, f, world.control)
        else:
            command = None
        world.step(command, external=(command is not None))
    return world


def stimulus_metrics(world, reference_world, label, settings, no_stimulus=None):
    first, slot, _ = settings
    events = [event for event in world.takeovers if event["slot"] == slot and event["frame"] >= first]
    event = events[0] if events else None
    matched = [sample for sample in no_stimulus.takeovers if sample["slot"] == slot] if no_stimulus else []
    changed = np.linalg.norm(world.commands[:, slot] - reference_world.commands[:, slot], axis=-1)
    at = np.flatnonzero((np.arange(len(changed)) >= first) & (changed > .15))
    command = world.commands[:, slot]
    commands_valid = ((command[:, 0] >= -world.control.brake_limit - 1e-8).all()
                      and (command[:, 0] <= world.control.accel_limit + 1e-8).all()
                      and (np.abs(command[:, 1]) <= world.control.steering_limit + 1e-8).all())
    contact_at, departure_at = world.first_contact_frame[slot], world.first_offroad_frame[slot]
    valid = commands_valid and departure_at < 0
    stable = not event or event["state_jump_m"] == 0.
    uncontaminated = np.r_[reference_world.first_offroad_frame, reference_world.first_contact_frame]
    return {
        "stimulus": label, "target_slot": int(slot), "stimulus_frame": first,
        "first_constraint_support_frame": event["frame"] if event else None,
        "handover_frame": event["frame"] if event else None, "support": event["support"] if event else 0.,
        "action_detection_frame": int(at[0]) if len(at) else None,
        "continuous_and_on_road": bool(valid and stable),
        "corridor_legal_to_contact": bool(stable and commands_valid and (departure_at < 0 or 0 <= contact_at < departure_at)),
        "target_first_contact_frame": int(contact_at),
        "target_offroad": bool(world.offroad[slot]), "takeover": bool(event),
        "paired_no_stimulus_takeover": bool(matched),
        "stimulus_added_handover": bool(event and not matched),
        "target_first_offroad_frame": int(world.first_offroad_frame[slot]),
        "paired_reference_first_offroad_frame": int(reference_world.first_offroad_frame[slot]),
        "ego_first_offroad_frame": int(world.first_offroad_frame[0]),
        "prefix_ego_and_target_legal": bool(reference_world.present[first, 0] and reference_world.present[first, slot]
                                            and ((uncontaminated < 0) | (uncontaminated > first)).all()),
        "target_legal_at_stimulus": bool(world.first_offroad_frame[slot] < 0 or world.first_offroad_frame[slot] >= first),
        "target_legal_from_handover": bool(event and valid and world.first_offroad_frame[slot] < 0),
        "ego_contact": (0, slot) in world.collision_pairs,
    }


def evaluate_job(job):
    identity, dataset, spec, packed, measured, reference, options, section, exercise = job
    scene = restore_scene(load_graph(spec), packed)
    settings = stimulus_choices(dataset, scene, reference) if exercise else {}
    facts, results = [], []
    if section == "test":
        assets = options[0]
        target = measured_replay(scene, measured)
        facts.append({**identity, **natural_metrics(scene, measured, target, occupancy_mask(scene), reference, MODES[0])})
        progress = scene.paths[0].to_frenet(target[:, 0, :3])[:, 0]
        ego_observed = np.column_stack((target[:, 0, :4], progress))
        for mode, arm in zip(("reference", "autonomous", "selective"), MODES[1:], strict=True):
            world = replay(scene, reference, assets, mode, ego_observed=ego_observed)
            facts.append({**identity, **natural_metrics(scene, measured, world.trace, world.present, reference, arm, world)})
    for label, stimulus in settings.items():
        params = (label, *stimulus)
        references = {}
        if section == "test":
            base = replay(scene, reference, options[0], "reference", params)
            references[options[0].control] = base
            results.append({**identity, "arm": "always_reference", **stimulus_metrics(base, base, label, stimulus)})
            auto = replay(scene, reference, options[0], "autonomous", params)
            results.append({**identity, "arm": "always_autonomous", **stimulus_metrics(auto, base, label, stimulus)})
        for assets in options:
            if assets.control not in references:
                references[assets.control] = replay(scene, reference, assets, "reference", params)
            world = replay(scene, reference, assets, "selective", params)
            arm = ("selective_handover" if section == "test" else
                   f"{assets.deviation_m:g}/{assets.deviation_speed:g}@{assets.control.boundary_horizon_s:g}")
            counterfactual = (replay(scene, reference, assets, "selective", ("neutral", FRAMES, stimulus[1], 0.))
                              if label == "spatial_negative" else None)
            results.append({**identity, "arm": arm, **stimulus_metrics(world, references[assets.control], label, stimulus, counterfactual)})
    return facts, results


def iterate(observations, references, rows, options, executor, section, *, workers, checkpoints=None, control_cases=None):
    facts, responses = [], []
    for number, block in rows.groupby("recording_id"):
        saved = checkpoints / f"{number:02d}.json" if checkpoints else None
        if saved is not None and saved.is_file():
            data = json.loads(saved.read_text())
            if data["case_count"] != len(block):
                raise ValueError(f"Frozen window count changed for recording {number}")
            facts.extend(data["factual"])
            responses.extend(data["controlled"])
            print(f"{section} recording {number:02d}: {len(block)} restored windows", flush=True)
            continue
        recording_facts, recording_responses = [], []
        windows = list(block.itertuples(index=False))
        for start in range(0, len(windows), max(64, workers * 5)):
            group = windows[start:start + max(64, workers * 5)]
            sample = [observations.scene(number, row.slot_index) for row in group]
            seeds = [SEED + number * 10**8 + row.ego_id * 10**4 + row.frame for row in group]
            refs = references.draw([scene for scene, _, _ in sample], seeds)
            payload = []
            for row, (scene, states, _), ref in zip(group, sample, refs, strict=True):
                meta = {"window_id": scene_identity(row), **{field: getattr(row, field) for field in (
                    "recording_id", "site_id", "variant", "interaction", "neighbor_context", "vru_omitted_context")}}
                exercise = control_cases is None or meta["window_id"] in control_cases
                payload.append((meta, observations.dataset, scene.graph.spec, encode_scene(scene), states, ref, options, section, exercise))
            for a, b in executor.map(evaluate_job, payload, chunksize=2):
                recording_facts.extend(a)
                recording_responses.extend(b)
        if saved is not None:
            temporary = saved.with_suffix(".part")
            temporary.write_text(json.dumps({"case_count": len(block), "factual": recording_facts,
                                             "controlled": recording_responses}, separators=(",", ":")) + "\n")
            temporary.replace(saved)
        facts.extend(recording_facts)
        responses.extend(recording_responses)
        print(f"{section} recording {number:02d}: {len(windows)} windows", flush=True)
    return pd.DataFrame(facts), pd.DataFrame(responses)


def options_for(run, dataset, horizons):
    if horizons:
        return [load_train_assets(run, values, Control(boundary_horizon_s=horizon))
                for horizon in horizons for values in THRESHOLDS]
    if dataset == "exiD":
        return [load_train_assets(run, values, Control(boundary_horizon_s=horizon))
                for horizon in (.44, .75) for values in (THRESHOLDS[0], THRESHOLDS[1], THRESHOLDS[-1])]
    return [load_train_assets(run, values) for values in THRESHOLDS]


def response_input(run, name):
    if name == "diffusion/assets.json":
        return world_component(run, "diffusion") / "assets.json"
    return resolve_artifact_path(name, base=run)


def calibrate(observations, references, executor, workers, per_recording, label, horizons):
    rows = observations.windows.query("slot_index >= 0 and split == 'val'")
    if per_recording:
        rows = pd.concat([r.sample(n=min(per_recording, len(r)), random_state=SEED + number)
                          for number, r in rows.groupby("recording_id")])
    rows = rows.sort_values(["recording_id", "frame"])
    options = options_for(observations.run, observations.dataset, horizons)
    _, responses = iterate(observations, references, rows, options, executor, "val", workers=workers)
    destination = observations.run / "world_evaluation" / label
    destination.mkdir(parents=True, exist_ok=True)
    responses.to_csv(destination / "val_controlled.csv", index=False)
    summary = []
    for arm, group in responses.groupby("arm") if len(responses) else []:
        executable = group.loc[group.prefix_ego_and_target_legal]
        table = executable.groupby("stimulus").agg(cases=("takeover", "size"), handovers=("takeover", "sum"),
                                              legal=("continuous_and_on_road", "mean"), contact=("ego_contact", "mean"))
        required = STIMULI[observations.dataset]
        complete = all(label in table.index for label in required)
        negative = table.loc["spatial_negative"] if "spatial_negative" in table.index else None
        positives = table.drop("spatial_negative", errors="ignore")
        rate = positives.handovers / positives.cases
        if complete:
            negative_added = executable.loc[executable.stimulus.eq("spatial_negative"), "stimulus_added_handover"]
            false_positive = float(negative_added.mean())
            score = min(rate) - false_positive
            comparable = executable.loc[executable.takeover & executable.target_legal_at_stimulus
                                        & executable.paired_reference_first_offroad_frame.eq(-1)]
            legal = float(comparable.corridor_legal_to_contact.mean())
        else:
            false_positive, score, legal = None, None, None
        summary.append({"arm": arm, "complete": complete, "coverage": table.cases.to_dict(),
                        "positive_handover_rates": rate.to_dict(), "spatial_false_positive": false_positive,
                        "spatial_raw_handover": float(negative.handovers / negative.cases) if negative is not None else None,
                        "target_legal_after_handover": legal, "worst_positive_minus_negative": score,
                        "target_legal_entire_window": float(comparable.continuous_and_on_road.mean()) if complete else None,
                        "target_legal_all_handover": float(group.loc[group.takeover, "continuous_and_on_road"].mean()),
                        "paired_target_reference_offroad": int(group.paired_reference_first_offroad_frame.ge(0).sum()),
                        "pre_stimulus_invalid": int((~group.prefix_ego_and_target_legal).sum()),
                        "paired_valid_handover_cases": len(comparable) if complete else 0})
    pd.DataFrame(summary).to_json(destination / "val_candidates.json", indent=2, orient="records")
    viable = [r for r in summary if r["complete"] and r["worst_positive_minus_negative"] > 0
              and r["target_legal_after_handover"] == 1.
              and (observations.dataset != "inD" or r["spatial_false_positive"] == 0.)]
    if not viable:
        print("Val response admission pending: no complete legal candidate with positive-minus-negative separation", flush=True)
        return None
    choice = max(viable, key=lambda row: (row["worst_positive_minus_negative"], -row["spatial_false_positive"]))
    selected, horizon = choice["arm"].split("@")
    limits = list(map(float, selected.split("/")))
    assets = load_train_assets(observations.run, limits, Control(boundary_horizon_s=float(horizon)))
    paths = ("diffusion/assets.json", "world_assets/npc_train_fit.json", "recording_split.json",
             f"world_evaluation/{label}/val_candidates.json", f"world_evaluation/{label}/val_controlled.csv")
    sources = {name: Path(__file__).with_name(name)
               for name in ("curved_evaluation.py", "curved_world.py", "curved_support.py")}
    receipt = {"dataset": observations.dataset, "calibration_recordings": sorted(rows.recording_id.unique().tolist()),
               "val_windows": len(rows), "thresholds": limits, "control": asdict(assets.control), "choice": choice,
               "paired_legality_endpoint": "through_first_contact",
               "paired_reference_control": True,
               "files": {name: sha256(response_input(observations.run, name)) for name in paths},
               "source_sha256": {name: sha256(path) for name, path in sources.items()}}
    destination = observations.run / "world_assets/causal_response_frozen.json"
    if destination.exists():
        return recorded_protocol(destination, receipt, dataset=observations.dataset, source_files=sources)
    destination.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def test_set(observations, references, executor, workers, receipt, label, controlled_per_recording):
    if not receipt.get("paired_reference_control"):
        raise ValueError("Val reference comparisons must use the same base controls in each arm")
    if any(sha256(response_input(observations.run, name)) != expected for name, expected in receipt["files"].items()):
        raise ValueError("World evaluation inputs changed after Val selection")
    for name, expected in receipt["source_sha256"].items():
        path = Path(__file__).with_name(name)
        if sha256(path) != relocated_source_digest(path, expected, dataset=observations.dataset):
            raise ValueError(f"World source changed after Val selection: {name}")
    rows = observations.windows.query("slot_index >= 0 and split == 'test'").sort_values(["recording_id", "frame"])
    assets = load_train_assets(observations.run, receipt["thresholds"], Control(**receipt["control"]))
    output = observations.run / "world_evaluation" / label
    checkpoints = output / "recordings"
    checkpoints.mkdir(parents=True, exist_ok=True)
    contract = {"val_sha256": sha256(observations.run / "world_assets/causal_response_frozen.json"),
                "windows_sha256": sha256(observations.run / "slots/windows.csv"),
                "controlled_target_windows_per_recording": controlled_per_recording}
    protocol = output / "protocol.json"
    if protocol.is_file() and json.loads(protocol.read_text()) != contract:
        raise ValueError("The fixed Test protocol under this label already differs")
    if not protocol.is_file():
        protocol.write_text(json.dumps(contract, indent=2) + "\n")
    selected = None
    if controlled_per_recording:
        portions = [part.sample(n=min(controlled_per_recording, len(part)), random_state=SEED + number)
                    for number, part in rows.groupby("recording_id")]
        selected = {scene_identity(row) for row in pd.concat(portions).itertuples(index=False)}
    facts, controlled = iterate(observations, references, rows, [assets], executor, "test", workers=workers,
                                 checkpoints=checkpoints, control_cases=selected)
    facts.to_csv(output / "test_factual.csv", index=False)
    controlled.to_csv(output / "test_controlled.csv", index=False)
    strata = ["site_id", "variant", "interaction", "neighbor_context", "mode"]
    facts.groupby(strata).agg(windows=("window_id", "size"), ade_m=("background_ade_m", "mean"),
                             fde_m=("background_fde_m", "mean"), offroad=("background_offroad", "sum"),
                             handovers=("handover_actors", "sum")).to_csv(output / "test_factual_strata.csv")
    if len(controlled):
        controlled.groupby(["site_id", "variant", "stimulus", "neighbor_context", "arm"]).agg(
            windows=("window_id", "size"), handovers=("takeover", "sum"), legal=("continuous_and_on_road", "sum"),
            contacts=("ego_contact", "sum")).to_csv(output / "test_controlled_strata.csv")
    factual = facts.groupby("mode").agg(
        reference_ade_m=("reference_ade_m", "mean"), background_ade_m=("background_ade_m", "mean"),
        background_fde_m=("background_fde_m", "mean"), background_offroad=("background_offroad", "sum"),
        handovers=("handover_actors", "sum"), actor_windows=("background_count", "sum")).to_dict("index")
    comparison = {}
    selected = controlled.query("arm == 'selective_handover'") if len(controlled) else controlled
    for stimulus, group in selected.groupby("stimulus") if len(selected) else []:
        eligible = group.loc[group.prefix_ego_and_target_legal]
        legal_after = eligible.loc[eligible.takeover & eligible.target_legal_at_stimulus
                                   & eligible.paired_reference_first_offroad_frame.eq(-1)]
        comparison[stimulus] = {
            "all_target_cases": len(group), "executable_stimulus_cases": len(eligible),
            "handover_count": int(eligible.takeover.sum()),
            "handover_rate": float(eligible.takeover.mean()) if len(eligible) else 0.,
            "added_handover_rate": float(eligible.stimulus_added_handover.mean()) if len(eligible) else 0.,
            "paired_reference_legal_and_handover": len(legal_after),
            "paired_legal_target_continuity": float(legal_after.continuous_and_on_road.mean()) if len(legal_after) else None,
            "paired_legal_through_contact": float(legal_after.corridor_legal_to_contact.mean()) if len(legal_after) else None,
        }
    known = comparison.get("spatial_negative")
    checks = {
        "all_stimuli_present": all(comparison.get(name, {}).get("executable_stimulus_cases", 0) > 0
                                   for name in STIMULI[observations.dataset]),
        "supported_legal_handover": all(
            comparison.get(label, {}).get("paired_legal_through_contact") == 1.
            for label in STIMULI[observations.dataset] if label != "spatial_negative"),
        "spatial_control_separation": known is not None and
        (observations.dataset != "inD" or known["added_handover_rate"] == 0.) and
        all(comparison.get(label, {}).get("handover_rate", 0.) > known["added_handover_rate"]
            for label in STIMULI[observations.dataset] if label != "spatial_negative"),
        "factual_selective_retention": (
            factual["selective_handover"]["reference_ade_m"] <= factual["always_autonomous"]["reference_ade_m"]
            and factual["selective_handover"]["handovers"] < factual["always_autonomous"]["handovers"]
        ),
    }
    report = {"dataset": observations.dataset, "test_recordings": sorted(rows.recording_id.unique().tolist()),
              "factual_windows": len(rows), "controlled_trial_rows": len(controlled),
              "factual_sha256": sha256(output / "test_factual.csv"), "controlled_sha256": sha256(output / "test_controlled.csv"),
              "factual_only_ade_fde": True, "scripted_stimuli_only": True, "factual_by_mode": factual,
              "controlled_selection_windows": len(selected) if selected is not None else len(rows),
              "controlled_by_stimulus": comparison, "checks": checks, "passed": all(checks.values()),
              "causal_response_sha256": sha256(observations.run / "world_assets/causal_response_frozen.json")}
    if observations.dataset == "inD":
        controlled_steps = facts.groupby("mode")[["corridor_control_steps", "corridor_control_changes"]].sum().astype(int)
        controlled_steps["change_fraction"] = (controlled_steps.corridor_control_changes
                                               / controlled_steps.corridor_control_steps.replace(0, np.nan))
        report["corridor_control_by_mode"] = controlled_steps.astype(object).where(controlled_steps.notna(), None).to_dict("index")
    state = output / "test_report.json"
    state.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        print("Frozen Test regression did not pass the controlled world gate", flush=True)
    return report


def seal_world(observations, panel, label):
    world = observations.run / "world_assets"
    receipt_path = world / "causal_response_frozen.json"
    receipt = json.loads(receipt_path.read_text())
    state = observations.run / "world_evaluation" / label / "test_report.json"
    report = json.loads(state.read_text())
    if not report["passed"] or report["causal_response_sha256"] != sha256(receipt_path):
        raise ValueError("World freeze requires a passing frozen Test regression")
    admission = [panel / f"{kind}.json" for kind in ("tail", "natural")]
    for path in admission:
        certified = json.loads(path.read_text())
        if (not certified["passed"] or not certified["risk_calibrated_before_policy_execution"]
                or certified.get("control") != receipt["control"]
                or certified["world_source_sha256"] != receipt["source_sha256"]["curved_world.py"]
                or certified["reference_diffusion_sha256"] != sha256(world_component(observations.run, "diffusion") / "reference_diffusion.pt")):
            raise ValueError("World freeze requires two matching risk-calibrated physical admission receipts")
        for profile in ("heavy_share_calibration", "maneuver_calibration"):
            expected = certified.get(f"{profile}_sha256")
            if expected and sha256(panel / f"{profile}.json") != expected:
                raise ValueError(f"World intake profile changed for {profile}")
    freeze = {"dataset": observations.dataset, "status": "pass", "seed": SEED,
              "causal_response_sha256": sha256(receipt_path),
              "test_report_sha256": sha256(state),
              "test_report_path": str(state),
              "qualification_sha256": {str(path.resolve()): sha256(path) for path in admission},
              "source_sha256": receipt["source_sha256"]}
    destination = world / "frozen.json"
    if destination.exists():
        recorded_protocol(destination, freeze, dataset=observations.dataset)
    else:
        destination.write_text(json.dumps(freeze, indent=2) + "\n")


def main(dataset, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=MAPPED_EXIT_WORLD)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--val-per-recording", type=int, default=100)
    parser.add_argument("--val-label", default="val_calibration")
    parser.add_argument("--val-preview-horizon", nargs="+", type=float)
    parser.add_argument("--test-label", default="test_fixed")
    parser.add_argument("--test-controlled-per-recording", type=int, default=0)
    parser.add_argument("--stage", choices=("log-replay-gate", "calibrate", "test", "seal"), default="calibrate")
    parser.add_argument("--qualified-panel", type=Path)
    args = parser.parse_args(argv)
    for label in (args.val_label, args.test_label):
        if Path(label).name != label or label in {".", ".."}:
            parser.error("Run labels must be single directory names")
    observations = Observations(dataset, domain_run(dataset, args.run))
    if args.stage == "log-replay-gate":
        print(json.dumps(audit_log_replay(observations), indent=2), flush=True)
        return
    observations.require_log_replay_gate()
    if args.stage == "seal":
        if args.qualified_panel is None:
            parser.error("--stage seal requires --qualified-panel")
        seal_world(observations, args.qualified_panel, args.test_label)
        return
    (observations.run / "world_evaluation").mkdir(parents=True, exist_ok=True)
    references = ReferenceSampler(observations, select_device(args.device))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        if args.stage == "calibrate":
            calibrate(observations, references, executor, args.workers, args.val_per_recording, args.val_label,
                      args.val_preview_horizon)
        else:
            path = observations.run / "world_assets/causal_response_frozen.json"
            test_set(observations, references, executor, args.workers, json.loads(path.read_text()), args.test_label,
                     args.test_controlled_per_recording)
