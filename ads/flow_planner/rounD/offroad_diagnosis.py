"""Pair frozen executions and align native rear-axle plans to 25 Hz vehicle footprints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import shapely

from ads.common.instances import file_hash
from ads.common.observations import from_local
from ads.common.reporting import write_json
from ads.flow_planner.rounD.experiment_paths import INDEPENDENT, OUTPUT, ROOT
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.flow_planner.rounD.independent_artifacts import figure_style, scene_for_playback, verify_playback
from ads.flow_planner.rounD.observed_witness import ResponseScene
from ads.flow_planner.rounD.playback import render_playback
from hierarchical_world_model.rounD.interaction_evaluation import known_context
from hierarchical_world_model.rounD.world import Control, DT, INTERVAL, tangent
from process_dataset.shared.geometry import corners, wrap
from tools.artifact_paths import read_artifact_json, resolve_artifact_path
from tools.figure_paths import research_figure_directory, save_research_figure
from tools.figure_qa import audit_manuscript_render
from tools.plot_style import GENERATED_COLOR, REAL_COLOR, style_axes

RESULT = OUTPUT / "offroad_repair"
EXTERNAL = ROOT / "results/ads/rounD/flow_planner/offroad_repair/execution"
FIGURES = research_figure_directory(RESULT)
ARMS = ("Official", "Tail-Repaired")
COHORTS = ("tail", "natural", "recorded")


def clearance(graph, pose, size):
    box = shapely.polygons(corners(pose, size))
    legal = graph.on_road(pose, size)
    gap = shapely.distance(box, graph.drivable.boundary)
    outside = np.zeros_like(gap)
    if (~legal).any():
        outside[~legal] = shapely.area(shapely.difference(box[~legal], graph.drivable))
    return legal, gap, outside


@lru_cache(maxsize=4)
def map_ends(graph):
    sections = []
    for lane_id, lane in graph.lanes.items():
        for edge, degree in ((0, graph.graph.in_degree), (-1, graph.graph.out_degree)):
            if degree(lane_id) == 0:
                sections.append(shapely.LineString([lane.left_points[edge], lane.right_points[edge]]))
    return shapely.union_all(sections)


@lru_cache(maxsize=4)
def boundary_audit_geometry(graph):
    road = graph.drivable
    # A diagnostic closing identifies narrow cracks and re-entrant corners without
    # offsetting every road edge. It is never used for the on-road endpoint.
    closed = road.buffer(0.02, quad_segs=16).buffer(-0.02, quad_segs=16)
    polygons = [road] if road.geom_type == "Polygon" else list(road.geoms)
    outer = shapely.union_all([poly.exterior for poly in polygons])
    islands = shapely.union_all([ring for poly in polygons for ring in poly.interiors])
    return outer, islands, closed


def planned_center(local, state, heading, offset, times):
    # Match the float32 in-place rear-axle shift in NativeTracker.initialize.
    rear = state.copy()
    rear[:2] -= offset * tangent(heading)
    xy = np.vstack([rear[:2], from_local(local[:, :2], rear)])
    yaw = np.unwrap(np.r_[heading, heading + local[:, 2]])
    clock = np.arange(len(xy)) * 0.1
    angle = np.interp(times, clock, yaw)
    point = np.stack([np.interp(times, clock, xy[:, i]) for i in (0, 1)], axis=-1)
    return np.column_stack([point + offset * tangent(angle), wrap(angle)])


def first(mask):
    found = np.flatnonzero(mask)
    return int(found[0]) if len(found) else -1


def diagnose_arm(
    scene, archive, plans, *, omitted_context=0, conflict_frame=-1, deviated_frame=-1, clean_prefix=True
):
    """Return aligned per-physics-frame measurements and the terminal diagnostic."""
    trace, present = archive["trace"], archive["present"]
    commands, handovers = archive["commands"], archive["takeovers"]
    actual = trace[:, 0]
    n = len(actual)
    decisions = np.asarray(plans["decision_frames"])
    if not np.array_equal(decisions, np.arange(0, n - 1, INTERVAL)):
        raise ValueError("Decision clock differs from the executed trace")
    planned = np.full((n, 3), np.nan)
    active_decision = np.full(n, -1)
    raw_knot_outside = np.zeros(n, bool)
    for i, frame in enumerate(decisions):
        frames = np.arange(frame + 1, min(n, frame + INTERVAL + 1))
        args = [
            plans["local_poses"][i],
            plans["observation_state"][i],
            plans["observation_heading"][i],
            np.broadcast_to(plans["offset"], (len(decisions),))[i],
        ]
        elapsed = (frames - frame) * DT
        planned[frames] = planned_center(*args, elapsed)
        active_decision[frames] = frame
        # The 0.10 s knot falls between two 25 Hz observations.
        knots = np.arange(1, int(np.floor(elapsed[-1] / 0.1 + 1.0e-9)) + 1) * 0.1
        if knots.size:
            outside = ~scene.graph.on_road(planned_center(*args, knots), scene.size[0])
            for knot in knots[outside]:
                raw_knot_outside[frames[elapsed >= knot - 1.0e-9]] = True
    planned[0] = actual[0, :3]
    route = scene.paths[0]
    route_s = route.to_frenet(actual[:, :3])[:, 0]
    lane = np.asarray(route.lane(route_s), dtype=int)
    legal, gap, area = clearance(scene.graph, actual[:, :3], scene.size[0])
    plegal, pgap, parea = clearance(scene.graph, planned, scene.size[0])
    delta = actual[:, :2] - planned[:, :2]
    lateral = np.sum(delta * tangent(planned[:, 2] + np.pi / 2), axis=1)
    yaw_error = wrap(actual[:, 2] - planned[:, 2])
    turn = wrap(np.diff(actual[:, 2]))
    step = np.linalg.norm(np.diff(actual[:, :2], axis=0), axis=1)
    curve = np.divide(turn, step, out=np.full_like(turn, np.nan), where=step > 1.0e-6)
    command = np.vstack([np.full(2, np.nan), commands[:, 0]])
    settings = Control()
    accel_min = np.r_[np.nan, np.maximum(-settings.brake_limit, -actual[:-1, 3] / DT)]
    observations = SimpleNamespace(omitted_context=omitted_context, topology=0)
    contexts = []
    for frame in sorted(set([*decisions, n - 1])):
        visible = ResponseScene(SimpleNamespace(scene=scene, trace=trace, present=present, frame=frame))
        visible.activity = scene.activity
        context = known_context(observations, visible, trace, present, frame)
        group = (
            "unknown"
            if context["omitted_or_not_entered"]
            else (
                ("front_and_rear" if context["observed_rear"] else "front_only")
                if context["observed_front"]
                else ("rear_only" if context["observed_rear"] else "none")
            )
        )
        contexts.append(dict(frame=frame, target_lane_context=group, **context))
    context = pd.DataFrame(contexts).set_index("frame").reindex(range(n), method="ffill")
    takeover_slots = [",".join(str(int(r[1])) for r in handovers if r[0] == i) for i in range(n)]
    frame_table = pd.DataFrame(
        {
            "frame": np.arange(n),
            "time_s": np.arange(n) * DT,
            "decision_frame": active_decision,
            "x_m": actual[:, 0],
            "y_m": actual[:, 1],
            "heading_rad": actual[:, 2],
            "speed_mps": actual[:, 3],
            "acceleration_mps2": actual[:, 4],
            "steering_rad": actual[:, 5],
            "curvature_inv_m": np.r_[np.nan, curve],
            "command_acceleration_mps2": command[:, 0],
            "command_steer_rad": command[:, 1],
            "at_acceleration_bound": (
                (command[:, 0] >= settings.accel_limit - 1.0e-7) | (command[:, 0] <= accel_min + 1.0e-7)
            ),
            "at_steering_bound": abs(command[:, 1]) >= settings.steering_limit - 1.0e-7,
            "plan_x_m": planned[:, 0],
            "plan_y_m": planned[:, 1],
            "plan_heading_rad": planned[:, 2],
            "lateral_error_m": lateral,
            "heading_error_rad": yaw_error,
            "on_road": legal,
            "clearance_m": gap,
            "outside_area_m2": area,
            "plan_on_road": plegal,
            "plan_clearance_m": pgap,
            "plan_outside_area_m2": parea,
            "active_plan_prior_knot_outside": raw_knot_outside,
            "lane_id": lane,
            "npc_handover_slots": takeover_slots,
            "visible_slots": [",".join(map(str, np.flatnonzero(row[1:]) + 1)) for row in present],
        }
    ).join(context)
    terminal = n - 1
    box = shapely.Polygon(corners(actual[-1, :3], scene.size[0]))
    boundary_distance = box.distance(map_ends(scene.graph))
    final_cycle = int(decisions[-1])
    indices = np.arange(final_cycle + 1, n)
    plan_first = first(~plegal[indices] | raw_knot_outside[indices])
    outer, islands, closed = boundary_audit_geometry(scene.graph)
    closing_covers = bool(not legal[-1] and closed.covers(box))
    geometry_ok = bool(legal[0] and boundary_distance > 0.05 and area[-1] > 1.0e-8 and not closing_covers)
    if legal[-1]:
        mechanism = "no_terminal_offroad"
    elif not geometry_ok:
        mechanism = "map_end_or_marginal_geometry"
    else:
        mechanism = "planning_intrusion" if plan_first >= 0 else "tracking_mismatch"
    cycle_ends = np.unique(np.r_[decisions, terminal])
    losses = np.diff(gap[cycle_ends]) < -1.0e-7
    start = len(losses)
    while start and losses[start - 1]:
        start -= 1
    gain = gap[cycle_ends[start]] - gap[-1]
    accumulation = bool(len(losses) - start >= 2 and gain >= 0.1)
    summary = {
        "mechanism": mechanism,
        "admissible_geometry": geometry_ok,
        "clean_prefix": bool(clean_prefix),
        "terminal_frame": terminal,
        "final_cycle": final_cycle,
        "lane_id": int(lane[-1]),
        "topology": {1: "entry", 2: "circulation", 3: "exit"}.get(scene.graph.classify(int(lane[-1])), "other"),
        "maneuver": context.iloc[-1].maneuver,
        "target_lane_context": context.iloc[-1].target_lane_context,
        "context": context.iloc[-1].context,
        "visible_context_first_change_frame": first(context.context.to_numpy() != context.context.iloc[0]),
        "first_observed_conflict_frame": int(conflict_frame),
        "reference_deviation_frame": int(deviated_frame),
        "first_npc_handover_frame": int(min(handovers[:, 0])) if len(handovers) else -1,
        "first_margin_decrease_frame": first(np.r_[False, np.diff(gap) < -1.0e-7]),
        "terminal_plan_breach_frame": final_cycle + 1 + plan_first if plan_first >= 0 else -1,
        "first_execution_breach_frame": first(~legal),
        "terminal_tracking_lateral_m": lateral[-1],
        "terminal_tracking_heading_rad": yaw_error[-1],
        "accumulated_clearance_loss": accumulation,
        "clearance_loss_start_frame": int(cycle_ends[start]) if accumulation else -1,
        "terminal_outside_area_m2": area[-1],
        "map_end_distance_m": boundary_distance,
        "initial_on_road": bool(legal[0]),
        "outer_boundary_contact": bool(box.intersects(outer)),
        "island_boundary_contact": bool(box.intersects(islands)),
        "possible_map_crack": closing_covers,
        "terminal_plan_outside_area_m2": parea[-1],
    }
    return frame_table, summary


def historical_tables():
    from ads.flow_planner.rounD.independent_evaluate import outcome_class

    rows = []
    for cohort in COHORTS:
        frames = []
        for arm in ARMS:
            receipt = read_artifact_json(INDEPENDENT / f"{arm}_receipt.json")
            path = INDEPENDENT / f"{arm}_{cohort}.csv"
            if file_hash(path) != receipt["outcomes_sha256"][cohort]:
                raise ValueError(f"Frozen arm outcome changed: {path}")
            table = pd.read_csv(path).set_index("instance_id")
            table["outcome"] = outcome_class(table)
            frames.append(table)
        paired = frames[0].join(frames[1], lsuffix="_official", rsuffix="_repaired", validate="one_to_one")
        if (
            len(paired) != len(frames[1])
            or not paired.physical_key_official.eq(paired.physical_key_repaired).all()
            or not paired.policy_stream_official.eq(paired.policy_stream_repaired).all()
        ):
            raise ValueError(f"Unpaired physical instances or random streams in {cohort}")
        paired["cohort"] = cohort
        rows.append(paired.reset_index())
    return pd.concat(rows, ignore_index=True)


def historical_transition_summary(table):
    records = []
    for cohort, panel in table.groupby("cohort", sort=False):
        a, b = panel.terminal_frame_official, panel.terminal_frame_repaired
        groups = {
            "safe_to_offroad": ~panel.violation_official & panel.offroad_repaired,
            "collision_to_offroad": panel.collision_official & panel.offroad_repaired,
            "offroad_to_safe": panel.offroad_official & ~panel.violation_repaired,
            "persistent_offroad": panel.offroad_official & panel.offroad_repaired,
        }
        for label, mask in groups.items():
            records.append(
                dict(
                    cohort=cohort,
                    transition=label,
                    denominator=len(panel),
                    pairs=int(mask.sum()),
                    earlier_official_end=int((mask & a.lt(b)).sum()),
                    equal_end_frame=int((mask & a.eq(b)).sum()),
                    earlier_repaired_end=int((mask & a.gt(b)).sum()),
                    official_compound=int((mask & panel.offroad_official & panel.collision_official).sum()),
                    repaired_compound=int((mask & panel.offroad_repaired & panel.collision_repaired).sum()),
                )
            )
    return pd.DataFrame(records)


def make_summary_figures(table):
    transitions = historical_transition_summary(table)
    transitions.to_csv(RESULT / "offroad_transitions.csv", index=False)
    plt = figure_style()
    effects = pd.concat([pd.read_csv(INDEPENDENT / name) for name in ("generated.csv", "recorded.csv")])
    effects = effects[
        effects.reference.eq(ARMS[0]) & effects.candidate.eq(ARMS[1]) & effects.endpoint.eq("offroad")
    ]
    effects = effects.set_index("cohort").loc[list(COHORTS)]
    fig, ax = plt.subplots(figsize=(6.7, 2.5))
    fig.subplots_adjust(left=0.28, right=0.97, bottom=0.23, top=0.83)
    y = np.arange(3)
    x, lo, hi = [100 * effects[k].to_numpy() for k in ("difference", "paired95_lower", "paired95_upper")]
    ax.axvline(0, color="0.35", linestyle="--", linewidth=0.8)
    for i in y:
        color = REAL_COLOR if i < 2 else GENERATED_COLOR
        ax.barh(i, x[i], height=.35, color=color, linewidth=0)
        ax.text(.98, i, f"[{lo[i]:+.2f}, {hi[i]:+.2f}]", ha="right", va="center",
                transform=ax.get_yaxis_transform(), fontsize=8)
    ax.set(
        yticks=y,
        yticklabels=["Tail (5,000)", "Routine (5,000)", "Recorded (2,338)"],
        ylim=(2.55, -0.55),
        xlim=(min(-.15, x.min() * 1.25), max(.2, x.max() * 1.65 + .12)),
        xlabel="Off-road rate difference (percentage points)",
    )
    ax.set_title("Published Tail-Repaired minus Official", loc="left", pad=9)
    style_axes(ax, grid=False)
    audits = {}

    def save(fig, name):
        checks = audit_manuscript_render(fig, name)
        for key in ("text", "collisions"):
            checks[key].pop("pdf", None)
        path = save_research_figure(fig, RESULT / f"{name}.png")
        audits[name] = {"file": str(path.relative_to(ROOT)), "sha256": file_hash(path), "checks": checks}
        plt.close(fig)

    save(fig, "published_offroad_effect")

    values = transitions.pivot(index="transition", columns="cohort", values="pairs").loc[
        ["safe_to_offroad", "collision_to_offroad", "offroad_to_safe", "persistent_offroad"], list(COHORTS)
    ]
    fig, ax = plt.subplots(figsize=(6.6, 2.65))
    fig.subplots_adjust(left=0.32, right=0.98, top=0.74, bottom=0.11)
    labels = ["Safe to off-road", "Collision to off-road", "Off-road to safe", "Persistent off-road"]
    ax.set(
        xlim=(-0.5, 2.5),
        ylim=(3.5, -0.5),
        xticks=range(3),
        yticks=range(4),
        xticklabels=["Tail", "Routine", "Recorded"],
        yticklabels=labels,
    )
    ax.set_title("Paired terminal transitions (windows)", loc="left", pad=10)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, counts in enumerate(values.to_numpy()):
        ax.axhspan(i - 0.47, i + 0.47, color=GENERATED_COLOR if i < 2 else REAL_COLOR, alpha=0.10, linewidth=0)
        for j, count in enumerate(counts):
            ax.text(j, i, str(count), ha="center", va="center", fontsize=10)
    save(fig, "published_offroad_transitions")
    write_json(RESULT / "historical_figure_checks.json", audits)


def cases_by_id():
    panel = read_artifact_json(INDEPENDENT / "sealed_panels.json")
    return {c["instance_id"]: c for cases in [*panel["cohorts"].values(), panel["recorded"]] for c in cases}


def analyze_pair(job):
    row, case, captures = job
    _, scene, _ = load_entry(case)
    names, frames, reports = ("official", "repaired"), [], []
    for arm, name in zip(ARMS, names, strict=True):
        manifest = captures[arm]
        archive_path = resolve_artifact_path(row[f"trace_{name}"], base=ROOT)
        if (
            not manifest["exact_state_command_mask_endpoint"]
            or file_hash(archive_path) != manifest["archived_trace_sha256"]
            or manifest["scene_sha256"] != case["sha256"]
            or file_hash(Path(manifest["plans"])) != manifest["plans_sha256"]
        ):
            raise ValueError("Plan or archive identity changed")
        with np.load(archive_path) as archive, np.load(manifest["plans"]) as plans:
            f, summary = diagnose_arm(
                scene,
                archive,
                dict(plans),
                omitted_context=case.get("omitted_context", 0),
                conflict_frame=row[f"conflict_frame_{name}"],
                deviated_frame=row[f"deviated_frame_{name}"],
                clean_prefix=row[f"world_valid_prefix_{name}"],
            )
        if (summary["first_execution_breach_frame"] >= 0) != row[f"offroad_{name}"]:
            raise ValueError("Geometry differs from the historical off-road endpoint")
        frames.append(f)
        reports.append(summary)
    common = min(map(len, frames))
    a, b = (f.iloc[:common] for f in frames)
    commands = ["command_acceleration_mps2", "command_steer_rad"]
    diff = (a[commands] - b[commands]).abs().to_numpy()
    # Exclude machine-level differences from these descriptive divergence times.
    control_diff = (diff[:, 0] > 0.02) | (diff[:, 1] > 0.005)
    divergence = first(control_diff)
    sustained = first(control_diff[:-1] & control_diff[1:])
    plan_columns = ["plan_x_m", "plan_y_m"]
    distance = np.linalg.norm((a[plan_columns] - b[plan_columns]).to_numpy(), axis=1)
    for arm, f in zip(ARMS, frames, strict=True):
        f.insert(0, "arm", arm)
        f["both_observed"] = f.frame < common
    output = EXTERNAL / "historical_frames" / case["source"] / (case["instance_id"] + ".csv.gz")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(output, index=False)
    return dict(
        instance_id=case["instance_id"],
        cohort=case["source"],
        recording_id=case.get("recording_id"),
        official_terminal_frame=reports[0]["terminal_frame"],
        common_terminal_frame=common - 1,
        official_clean_prefix=reports[0]["clean_prefix"],
        first_common_command_difference_frame=divergence,
        first_sustained_command_difference_frame=sustained,
        first_common_plan_difference_frame=first(distance > 0.05),
        first_common_measured_position_difference_frame=first(np.hypot(a.x_m - b.x_m, a.y_m - b.y_m) > 0.05),
        frames=str(output),
        **reports[1],
    )


def historical_diagnosis(table):
    captures = pd.read_csv(RESULT / "historical_replay.csv")
    if captures.duplicated(["instance_id", "arm"]).any():
        raise ValueError("Duplicate verified capture")
    targets = table.loc[~table.violation_official & table.offroad_repaired].copy()
    if (
        len(targets) != 109
        or set(captures.instance_id) != set(targets.instance_id)
        or len(captures) != 2 * len(targets)
    ):
        raise ValueError("Paired replays are incomplete")
    seals = cases_by_id()
    jobs = []
    for row in targets.to_dict("records"):
        identity = row["instance_id"]
        manifest = captures[captures.instance_id.eq(identity)].set_index("arm").to_dict("index")
        jobs.append((row, seals[identity], manifest))
    with ProcessPoolExecutor(4) as pool:
        results = pd.DataFrame(pool.map(analyze_pair, jobs, chunksize=2))
    results.to_csv(RESULT / "historical_diagnosis.csv", index=False)
    strata = (
        results.groupby(["cohort", "mechanism", "topology", "target_lane_context"])
        .size()
        .rename("cases")
        .reset_index()
    )
    strata["new_offroad_in_cohort"] = strata.groupby("cohort").cases.transform("sum")
    strata.to_csv(RESULT / "historical_diagnosis_strata.csv", index=False)
    render_case(results, targets, seals)


def render_case(results, targets, seals):
    # Most common admissible mechanism, closest to its median terminal time.
    eligible = results.loc[
        results.admissible_geometry
        & results.clean_prefix
        & results.official_clean_prefix
        & results.cohort.isin(["tail", "natural"])
    ]
    group = eligible.mechanism.value_counts().index[0]
    eligible = eligible[eligible.mechanism == group].copy()
    eligible["distance"] = (eligible.terminal_frame - eligible.terminal_frame.median()).abs()
    sample = eligible.sort_values(["distance", "instance_id"]).iloc[0]
    case = seals[sample.instance_id]
    row = targets.set_index("instance_id").loc[sample.instance_id].to_dict()
    row.update(instance_id=sample.instance_id, source=sample.cohort, topology=sample.topology, outcome=group)
    for name in ("official", "repaired"):
        for field in ("trace", "trace_sha256"):
            row[f"{name}_{field}"] = row[f"{field}_{name}"]
    job = (1, row, (sample.cohort, sample.topology, group, "offroad"), 0, case)
    record = render_playback(
        job,
        load_scene=scene_for_playback,
        evidence=RESULT,
        gifs=FIGURES,
        planner_names=("Official", "Tail-Repaired"),
    )
    record = verify_playback(record, row)
    record["ego_plan_alignment_csv"] = str(sample.frames)
    write_json(RESULT / "historical_case.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("summary", "attribution"))
    args = parser.parse_args()
    RESULT.mkdir(exist_ok=True, parents=True)
    table = historical_tables()
    if args.stage == "summary":
        make_summary_figures(table)
    else:
        historical_diagnosis(table)


if __name__ == "__main__":
    main()
