"""Reproduce and render paired, sealed Lanelet2 safety outcomes at 25 Hz."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ads.common import policy_directory
from ads.common.cross_domain_admission import ARMS, exact_align
from ads.common.cross_domain_evaluate import (
    independent_entries,
    load_arm,
    read_protocol,
)
from ads.common.cross_domain_gate_a import assess_world, generated_cases
from ads.common.cross_domain_materials import load_panel
from ads.common.lanelet_planner import published_policy, rollout
from hierarchical_world_model.exid_ind.curved_calibration import load_train_assets
from hierarchical_world_model.exid_ind.curved_world import DT, Control
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run
from process_dataset.shared.geometry import corners
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT, resolve_artifact_path
from tools.dataset_paths import MAPPED_EXIT_WORLD
from tools.playback_style import (
    CONTACT_COLOR,
    EGO_COLOR,
    ROAD_COLOR,
    SLOT_COLOR,
    TARGET_COLOR,
)
from tools.plot_style import get_pyplot

OUTCOME_NAMES = {
    (True, False): "repaired",
    (False, False): "both_safe",
    (True, True): "persistent",
    (False, True): "new_violation",
}


def select_cases(outcomes):
    cases = {}
    for source in ("tail", "natural"):
        official, _, repaired = exact_align(outcomes, source)
        for identity in official.index:
            result = (bool(official.at[identity, "violation"]), bool(repaired.at[identity, "violation"]))
            cases.setdefault(OUTCOME_NAMES[result], (source, identity))
    return cases


def development_corner_cases(tables):
    """Choose comparable mechanisms in both domains with a deterministic within-category rule."""
    examples = {}
    labels = {}
    for source in ("tail", "natural"):
        official, _, repaired = exact_align(tables, source)
        valid = official.world_valid_prefix & repaired.world_valid_prefix
        common_steps = np.minimum(official.physical_steps, repaired.physical_steps)
        if source == "tail":
            categories = [
                ("01_tail_front_side_repaired", "Front or side collision resolved",
                 official.collision_sector.isin(["front", "side"]) & ~repaired.violation),
                ("02_tail_offroad_repaired", "Road departure resolved",
                 official.offroad & ~official.collision & ~repaired.violation),
                ("04_tail_persistent_collision", "Collision in both runs", official.collision & repaired.collision),
                ("05_tail_added_rear_collision", "New rear contact", ~official.violation & repaired.collision_sector.eq("rear")),
            ]
            ranking = common_steps
        else:
            categories = [("03_natural_both_safe", "Both runs safe", ~official.violation & ~repaired.violation)]
            ranking = repaired.progress_m - official.progress_m
        for name, label, mask in categories:
            eligible = ranking[valid & mask]
            if eligible.empty:
                continue
            # exact_align sorted by identity, so equal distances have a stable tie-break.
            identity = (eligible - eligible.median()).abs().idxmin()
            examples[name] = source, identity
            labels[name] = {"outcome": label, "eligible_pairs": len(eligible),
                            "selection_metric": "progress_difference_m" if source == "natural" else "common_physical_steps",
                            "category_median": float(eligible.median()), "selected_value": float(eligible[identity])}
    return examples, labels


def frame_table(identity, worlds):
    rows = []
    for arm, world in worlds.items():
        switch = {event["slot"]: event["frame"] for event in world.takeovers}
        for f, slot in zip(*np.where(world.present[:world.frame + 1]), strict=True):
            x, y, heading, speed, accel, steer = world.trace[f, slot]
            offroad = world.first_offroad_frame[slot]
            contact = world.first_contact_frame[slot]
            rows.append({"instance_id": identity, "arm": arm, "frame": f, "time_s": f * DT,
                         "slot": slot, "x_m": x, "y_m": y, "heading_rad": heading,
                         "speed_mps": speed, "acceleration_mps2": accel, "steering_rad": steer,
                         "length_m": world.size[slot, 0], "width_m": world.size[slot, 1],
                         "autonomous_npc": slot in switch and f >= switch[slot],
                         "offroad_observed": 0 <= offroad <= f, "contact_observed": 0 <= contact <= f})
    return pd.DataFrame(rows)


def render(worlds, output, *, case_title=None, arm_colors=None):
    from matplotlib import font_manager
    from matplotlib.patches import Polygon

    font = subprocess.check_output(["fc-match", "-f", "%{family}\t%{file}", "Times New Roman"], text=True)
    family, path = font.split("\t", 1)
    if family != "Times New Roman":
        raise RuntimeError("Playback requires Times New Roman")
    font_manager.fontManager.addfont(path)
    plt = get_pyplot()
    with plt.rc_context({"font.family": family}):
        return render_graph(plt, Polygon, worlds, output, case_title=case_title, arm_colors=arm_colors)


def render_graph(plt, polygon, worlds, output, *, case_title=None, arm_colors=None):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    gallery = case_title is not None
    fig, row = plt.subplots(1, len(worlds), figsize=(11.6, 4.8) if gallery else (9.5, 4.6), dpi=100, squeeze=False)
    axes = row[0]
    fig.subplots_adjust(left=.083, right=.978, bottom=.18, top=.83, wspace=.24)
    if gallery:
        fig.subplots_adjust(left=.073, right=.982, bottom=.24, top=.84, wspace=.17)
    header = fig.text(.5, .95, "", ha="center", fontsize=12)
    xy = np.concatenate([world.trace[:world.frame + 1, 0, :2] for world in worlds.values()])
    lo, hi = xy.min(axis=0) - 9., xy.max(axis=0) + 9.
    middle, half = (lo + hi) / 2, (hi - lo) / 2
    span = max(half[0], half[1], 12.)
    # Follow each ego at the same metric scale, including after one execution ends.
    first = next(iter(worlds.values()))
    view_width = np.clip(42 + 1.4 * first.trace[0, 0, 3], 48, 95)
    actors, trails, messages = {}, {}, {}
    progress, contact_slots = {}, {}
    for ax, (arm, world) in zip(axes, worlds.items(), strict=True):
        graph = world.scene.graph
        pavement = list(graph.drivable.geoms) if graph.drivable.geom_type == "MultiPolygon" else [graph.drivable]
        for part in pavement:
            ax.fill(*np.asarray(part.exterior.coords).T, color=ROAD_COLOR, linewidth=.5)
            for island in part.interiors:
                ax.fill(*np.asarray(island.coords).T, color="white", linewidth=.45)
        for lane in graph.lanes.values():
            ax.plot(*lane.center.T, c="white", ls="--", lw=.52, alpha=.50)
        ax.set(xlim=(middle[0] - span, middle[0] + span), ylim=(middle[1] - span, middle[1] + span),
               title=arm, xlabel="x (m)", aspect="equal")
        ax.tick_params(labelsize=8)
        if gallery:
            progress[arm] = world.scene.paths[0].to_frenet(world.trace[:world.frame + 1, 0, :3])[:, 0]
            contact_slots[arm] = {j for i, j in world.collision_pairs if i == 0}
            title = arm if arm_colors else ("Official Flow Planner" if arm == ARMS[0] else "Pure-weight tail repair")
            ax.set_title(title, fontsize=12)
        actors[arm] = [ax.add_patch(polygon(np.zeros((4, 2)), animated=False, edgecolor="#303030", lw=.6))
                       for _ in world.size]
        trails[arm] = [ax.plot([], [], lw=1., alpha=.75)[0] for _ in world.size]
        if gallery:
            pos = ax.get_position(original=True)
            messages[arm] = fig.text((pos.x0 + pos.x1) / 2, .11, "", ha="center", fontsize=10)
        else:
            messages[arm] = ax.text(.035, .965, "", transform=ax.transAxes, va="top", fontsize=9,
                                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
    axes[0].set_ylabel("y (m)")
    legend = list(arm_colors.items()) if arm_colors else [("Ego", EGO_COLOR)]
    if any(len(world.size) > 1 for world in worlds.values()):
        legend.extend([("Reference NPC", "#bcbcbc" if arm_colors else TARGET_COLOR),
                       ("Autonomous NPC", "#707070" if arm_colors else SLOT_COLOR)])
    legend.append(("Contact / departure", CONTACT_COLOR))
    handles = ([Patch(facecolor="none" if color == CONTACT_COLOR else color,
                      edgecolor=color if color == CONTACT_COLOR else "#303030", label=label)
                for label, color in legend] if gallery else
               [Line2D([], [], color=color, lw=2, label=label) for label, color in legend])
    fig.legend(handles=handles,
               loc="lower center", ncol=len(legend), frameon=False, fontsize=9)
    frames, last = [], max(world.frame for world in worlds.values())
    for f in range(last + 1):
        header.set_text(f"{case_title}   ·   {f * DT:.2f} s" if gallery else f"{f * DT:.2f} s")
        for ax, (arm, world) in zip(axes, worlds.items(), strict=True):
            shown = min(f, world.frame)
            if gallery:
                x, y = world.trace[shown, 0, :2]
                ax.set_xlim(x - view_width / 2, x + view_width / 2)
                ax.set_ylim(y - view_width * .29, y + view_width * .29)
            switches = {event["slot"]: event["frame"] for event in world.takeovers}
            frame_offroad = getattr(world, "ego_offroad_by_frame", None)
            for slot, patch in enumerate(actors[arm]):
                visible = bool(world.present[shown, slot])
                patch.set_visible(visible)
                line = trails[arm][slot]
                line.set_visible(visible)
                if not world.present[shown, slot]:
                    continue
                patch.set_xy(corners(world.trace[shown, slot, :3], world.size[slot]))
                color = (EGO_COLOR if slot == 0 else SLOT_COLOR if switches.get(slot, last + 1) <= shown
                         else TARGET_COLOR)
                if arm_colors:
                    color = arm_colors[arm] if slot == 0 else ("#707070" if switches.get(slot, last + 1) <= shown else "#bcbcbc")
                patch.set_facecolor(color)
                start = max(0, shown - 50)
                trail = world.trace[start:shown + 1, slot][world.present[start:shown + 1, slot]]
                line.set_data(trail[:, 0], trail[:, 1])
                line.set_color(color)
                terminal = slot == 0 and (bool(frame_offroad[shown]) if frame_offroad is not None else
                                          world.first_violation is not None and shown == world.first_violation)
                if gallery and shown == world.frame and slot in contact_slots[arm]:
                    terminal = True
                patch.set_edgecolor(CONTACT_COLOR if terminal else "#303030")
                patch.set_linewidth(1.8 if terminal else .6)
            status = "Executing"
            if frame_offroad is not None:
                status = "Outside mapped corridor" if frame_offroad[shown] else "Inside mapped corridor"
            if f >= world.frame and frame_offroad is None:
                status = "Completed"
                if world.first_contact_frame[0] >= 0:
                    status = "Collision"
                if world.offroad[0]:
                    status = "Collision and off-road" if status == "Collision" else "Off-road"
                if world.exit_frames[0] >= 0:
                    status = "Completed at map exit"
            speed, steering = world.trace[shown, 0, (3, 5)]
            dynamics = f"{speed:.1f} m/s"
            if np.isfinite(steering):
                dynamics += f"  |  steer {np.rad2deg(steering):+.1f}°"
            if gallery:
                if contact_slots[arm] and f >= world.frame:
                    status = "Collision + off-road" if world.offroad[0] else "Collision"
                distance = progress[arm][shown] - progress[arm][0]
                messages[arm].set_text(f"{status} at {shown * DT:.2f} s   |   {speed:.1f} m/s   |   Route progress {distance:.1f} m")
            else:
                messages[arm].set_text(f"{status}\n{dynamics}")
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        frames.append(Image.fromarray(rgb).convert("P", palette=Image.Palette.ADAPTIVE))
    plt.close(fig)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=[40] * last + [40 if gallery else 840],
                   loop=0, disposal=2, optimize=False)
    return len(frames)


def run(observations, recipe, native, device, batch_size):
    policy_run = policy_directory(observations.run)
    independent = policy_run / "independent"
    summary_path = independent / "stage_3_4_result.json"
    result = json.loads(summary_path.read_text())
    panels = {}
    for arm, record in result["arms"].items():
        path = resolve_artifact_path(record["path"], base=PROJECT_ROOT)
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Independent outcomes changed for {arm}")
        panels[arm] = pd.read_csv(path, low_memory=False)
    seal = independent / "sealed_panel.json"
    references = independent / "sealed_references.npz"
    saved_refs = json.loads((independent / "sealed_references.json").read_text())
    if (sha256(seal) != result["sealed_panel_sha256"] or saved_refs["scene_sha256"] != sha256(seal)
            or saved_refs["reference_sha256"] != sha256(references)):
        raise ValueError("The playback panel differs from the evaluated panel")
    entries = {"tail": [], "natural": []}
    for entry in independent_entries(observations, json.loads(seal.read_text()), references):
        entries[entry[0]["source"]].append(entry)
    cases = select_cases(panels)
    core, assets, _ = read_protocol(observations, recipe, native)
    weight_freeze = policy_run / "repair" / recipe / "development/frozen_weights.json"
    if json.loads(seal.read_text())["policy_freeze_sha256"] != sha256(weight_freeze):
        raise ValueError("Playback weights must match the independent seal")
    evidence = independent / "corner_cases"
    figures = PROJECT_ROOT / "figures" / observations.dataset / "independent/corner_cases"
    evidence.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, (source, identity) in cases.items():
        records = entries[source]
        position = next(i for i, row in enumerate(records) if row[0]["instance_id"] == identity)
        start = position // batch_size * batch_size
        worlds = {}
        for arm in (ARMS[0], ARMS[2]):
            saved = panels[arm].set_index("instance_id").loc[identity]
            batch = independent / "batches" / arm / f"{source}_{start:05d}.json"
            if not batch.is_file():
                raise ValueError("Playback batch size differs from the independent evaluation")
            original = json.loads(batch.read_text())
            if [row["instance_id"] for row in original["rows"]] != [
                    entry[0]["instance_id"] for entry in records[start:start + batch_size]]:
                raise ValueError("Playback batch ordering differs from the independent evaluation")
            policy, tracker = load_arm(core["algorithm"], arm, core["arms"], device,
                                       native_lqr=core.get("tracker") == "NativeTracker")
            candidates = rollout(records[start:start + batch_size], assets, policy, tracker, mode="final_test")
            world = candidates[position - start]
            reported = assess_world(records[position][0], world)
            for key in ("physical_steps", "collision", "offroad", "violation"):
                if reported[key] != saved[key]:
                    raise ValueError(f"Playback differs from the independent outcome for {identity} in {arm}")
            if not np.isclose(reported["progress_m"], saved.progress_m, rtol=1e-5, atol=1e-4):
                raise ValueError(f"Playback progress differs for {identity} in {arm}")
            worlds[arm] = world
        csv = evidence / f"{name}.csv"
        gif = figures / f"{name}.gif"
        frame_table(identity, worlds).to_csv(csv, index=False)
        count = render(worlds, gif)
        manifest[name] = {"instance_id": identity, "source": source, "frames": count,
                          "csv": str(csv.relative_to(PROJECT_ROOT)), "csv_sha256": sha256(csv),
                          "gif": str(gif.relative_to(PROJECT_ROOT)), "gif_sha256": sha256(gif)}
    (evidence / "playbacks.json").write_text(json.dumps(
        {"independent_result_sha256": sha256(summary_path), "physical_hz": round(1 / DT),
         "absent_outcomes": sorted(set(OUTCOME_NAMES.values()).difference(cases)), "examples": manifest},
        indent=2) + "\n")


def development_playbacks(observations, recipe, native, device, batch_size, *, stage):
    root = policy_directory(observations.run)
    gate_a = stage == "gate-a"
    gallery = stage == "development-corner-cases"
    if gate_a:
        evidence_path = root / "gate_a/read_only_comparison.json"
        receipt = json.loads(evidence_path.read_text())
        freeze = json.loads((observations.run / "world_assets/frozen.json").read_text())
        qualification, = {resolve_artifact_path(name, base=PROJECT_ROOT).parent for name in freeze["qualification_sha256"]}
        cases = {source: list(generated_cases(observations, source, qualification)) for source in ("tail", "natural")}
        from ads.common.lanelet_planner import ARMS as OFFICIAL
        arm_paths = {arm: root / "gate_a" / f"{arm}_outcomes.csv" for arm in OFFICIAL}
        digests = {arm: receipt["arms"][arm]["outcomes_sha256"] for arm in OFFICIAL}
        response = json.loads((observations.run / "world_assets/causal_response_frozen.json").read_text())
        assets = load_train_assets(observations.run, response["thresholds"], Control(**response["control"]))
        use_lqr = receipt.get("tracker") == "NativeTracker"
        for arm in OFFICIAL:
            protocol = json.loads((root / "gate_a/batches" / arm / "protocol.json").read_text())
            if protocol["batch_size"] != batch_size:
                raise ValueError("Diagnostic playback batch size must match the Gate A execution")
    else:
        core, assets, _ = read_protocol(observations, recipe, native)
        plan_path = root / "repair/development.json"
        plan = json.loads(plan_path.read_text())
        output = root / "repair" / recipe / "development"
        evidence_path = output / f"gate_cross_domain_{core['arms'][ARMS[2]]['updates']}.json"
        receipt = json.loads(evidence_path.read_text())
        core["development_sha256"] = sha256(plan_path)
        if receipt["protocol"] != core:
            raise ValueError("Diagnostic playback training arms or development identities changed")
        arm_paths = {arm: output / f"{arm}.csv" for arm in ARMS}
        arm_paths.update({arm: resolve_artifact_path(name, base=PROJECT_ROOT) for arm, name in receipt.get("reused_development_arms", {}).items()})
        if "reused_official_sha256" in receipt:
            arm_paths[ARMS[0]] = root / "repair/baseline_1000/development/Official.csv"
        digests = receipt["executed_tables_sha256"]
        cases = {source: list(load_panel(observations, Path(plan["qualification"]), source)) for source in ("tail", "natural")}
        use_lqr = core.get("tracker") == "NativeTracker"
    if any(sha256(path) != digests[arm] for arm, path in arm_paths.items()):
        raise ValueError("The diagnostic outcomes no longer match their receipt")
    tables = {arm: pd.read_csv(path, low_memory=False) for arm, path in arm_paths.items()}
    if gate_a:
        examples = {}
        for data in tables.values():
            generated = data.loc[data.source.isin(cases) & data.world_valid_prefix.eq(True)]
            collision = generated.loc[generated.collision.eq(True)]
            for kind, rows in (("offroad", generated.loc[generated.offroad.eq(True) & generated.collision.eq(False)]),
                               ("front", collision.loc[collision.collision_sector.eq("front")]),
                               ("crossing_or_side", collision.loc[collision.collision_sector.eq("side")]),
                               ("rear", collision.loc[collision.collision_sector.eq("rear")])):
                if len(rows) and kind not in examples:
                    row = rows.sort_values("instance_id").iloc[0]
                    examples[kind] = (row.source, row.instance_id)
        display_arms = tuple(tables)
    else:
        if gallery:
            examples, labels = development_corner_cases(tables)
        else:
            examples = select_cases(tables)
        display_arms = (ARMS[0], ARMS[2])
    output = evidence_path.parent / "playback"
    figures = PROJECT_ROOT / "figures" / observations.dataset / root.name / ("gate_a" if gate_a else Path("development") / recipe)
    if gallery:
        output = evidence_path.parent / "corner_cases"
        figures = PROJECT_ROOT / "figures" / observations.dataset / "runs" / root.name / "repair" / recipe / "corner_cases"
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, (source, identity) in sorted(examples.items()):
        parts = cases[source]
        pos = next(index for index, entry in enumerate(parts) if entry[0]["instance_id"] == identity)
        start = pos // batch_size * batch_size
        cohort = parts[start:start + batch_size]
        worlds = {}
        outcomes = {}
        for arm in display_arms:
            if gate_a:
                policy, tracker, _ = published_policy(arm, device, native_lqr=use_lqr)
            else:
                policy, tracker = load_arm(core["algorithm"], arm, core["arms"], device, native_lqr=use_lqr)
            worlds[arm] = rollout(cohort, assets, policy, tracker, mode="development")[pos - start]
            actual = assess_world(parts[pos][0], worlds[arm])
            row = tables[arm].set_index("instance_id", drop=False).loc[identity]
            if any(row[key] != actual[key] for key in ("physical_steps", "collision", "offroad", "violation")):
                raise ValueError(f"Diagnostic playback does not match the saved outcome for {identity} in {arm}")
            if gallery:
                for key in ("instance_id", "root_sha256", "exogenous_sha256", "collision_sector", "collision_mechanism"):
                    if row[key] != actual[key]:
                        raise ValueError(f"Diagnostic replay differs for {arm}: {identity}/{key}")
                if not np.isclose(row.progress_m, actual["progress_m"], rtol=1e-5, atol=1e-4):
                    raise ValueError(f"Diagnostic progress differs for {identity} in {arm}")
                outcomes[arm] = {k: actual[k] for k in ("physical_steps", "collision", "offroad",
                                                         "collision_sector", "collision_mechanism", "progress_m")}
        data, gif = output / f"{name}.csv", figures / f"{name}.gif"
        frames = frame_table(identity, worlds)
        title = None
        if gallery:
            a, b = worlds.values()
            np.testing.assert_array_equal(a.present[0], b.present[0])
            np.testing.assert_array_equal(a.trace[0], b.trace[0])
            frames["terminal_frame"] = frames.frame.eq(frames.arm.map({arm: w.frame for arm, w in worlds.items()}))
            title = f"{observations.dataset}   ·   {'Routine' if source == 'natural' else 'Long-tail'} development   ·   {labels[name]['outcome']}"
        frames.to_csv(data, index=False)
        manifest[name] = {"instance_id": identity, "source": source, "frames": render(worlds, gif, case_title=title),
                          "csv": str(data.relative_to(PROJECT_ROOT)), "csv_sha256": sha256(data),
                          "gif": str(gif.relative_to(PROJECT_ROOT)), "gif_sha256": sha256(gif)}
        if gallery:
            manifest[name].update(labels[name], arms=outcomes, root_sha256=actual["root_sha256"],
                                  exogenous_sha256=actual["exogenous_sha256"], site=int(actual["site_id"]),
                                  variant=actual["variant"], route_turn=actual["route_turn"])
    (output / "playbacks.json").write_text(json.dumps(
        {"stage": stage, "outcome_receipt_sha256": sha256(evidence_path), "physical_hz": round(1 / DT),
         "examples": manifest}, indent=2) + "\n")


def main(dataset):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=MAPPED_EXIT_WORLD)
    parser.add_argument("--stage", choices=("gate-a", "development", "development-corner-cases", "independent"),
                        default="independent")
    parser.add_argument("--recipe")
    parser.add_argument("--native", type=Path)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.stage != "gate-a" and (args.recipe is None or args.native is None):
        parser.error("Development and independent playback both require a recipe and native receipt")
    observations = Observations(dataset, domain_run(dataset, args.run))
    if args.stage == "independent":
        run(observations, args.recipe, args.native, args.device, args.batch_size)
    else:
        development_playbacks(observations, args.recipe, args.native, args.device, args.batch_size, stage=args.stage)
