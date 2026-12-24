"""Recompute independent safety summaries and audit published figures and replays."""

import argparse
import subprocess
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from ads.failure_search.paired_statistics import binary_summary
from ads.flow_planner.rounD import independent_evaluate as evaluation
from ads.flow_planner.rounD.experiment_paths import ROOT
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.flow_planner.rounD.independent_panel import ARM_NAMES, DEST
from ads.flow_planner.rounD.observed_witness import ResponseScene
from ads.flow_planner.rounD.playback import FINAL_HOLD_MS, STRIDE, render_playback
from hierarchical_world_model.rounD.interaction_evaluation import known_context
from hierarchical_world_model.rounD.world import DT
from tools.artifact_paths import read_artifact_json, resolve_artifact_path
from tools.figure_paths import research_figure_directory, save_research_figure
from tools.figure_qa import audit_manuscript_render
from tools.plot_style import REFERENCE_COLOR, get_pyplot, style_axes

FIGURES = research_figure_directory(DEST)
PLAYBACKS = DEST / "playbacks"
FIGURE_RECEIPT = DEST / "figures.json"
CASE_TYPES = ("forward_conflict_repaired", "low_speed_rear_repaired", "both_safe", "persistent", "added")
LOW_REAR_SPEED_MPS = 4.
ENDPOINTS = {"violation": "Combined violation", "collision": "Collision", "offroad": "Off-road",
             "front": "Front contact", "rear": "Rear contact", "side": "Side contact"}
COHORTS = {"tail": "Long tail", "natural": "Natural", "recorded": "Recorded"}
REFERENCE_COLORS = ("#4C78A8", "#F58518")


def figure_style():
    plt = get_pyplot()
    from matplotlib import font_manager

    paths = subprocess.check_output(["fc-list", "Times New Roman", "-f", "%{file}\n"], text=True)
    for path in sorted(set(paths.splitlines())):
        font_manager.fontManager.addfont(path)
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "pdf.fonttype": 42,
                         "svg.fonttype": "none", "savefig.bbox": None, "font.size": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5})
    return plt


def official_trace(row):
    path = resolve_artifact_path(row.official_trace, base=ROOT)
    if file_hash(path) != row.official_trace_sha256:
        raise ValueError("Official trace changed before replay selection")
    with np.load(path, allow_pickle=False) as data:
        return data["trace"], data["present"]


def rear_speed(row):
    trace, _ = official_trace(row)
    return float(trace[int(row.terminal_frame_official), 0, 3])


def forward_or_circulating(row, case):
    if row.contact_family_official == "front":
        return True
    _, scene, _ = load_entry(case)
    trace, present = official_trace(row)
    frame = max(int(row.terminal_frame_official) - 5, 0)
    observed = ResponseScene(SimpleNamespace(scene=scene, trace=trace, present=present, frame=frame))
    observed.activity = scene.activity
    scope = SimpleNamespace(omitted_context=False, topology=0)
    return known_context(scope, observed, trace, present, frame)["observed_circulating_conflict"]


def choose_replays(table, cases):
    a, b = table.violation_official, table.violation_repaired
    eliminated_collision = table.collision_official & ~b
    masks = {"forward_conflict_repaired": eliminated_collision & table.contact_family_official.isin(["front", "side"]),
             "low_speed_rear_repaired": eliminated_collision & table.contact_family_official.eq("rear"),
             "both_safe": ~a & ~b, "persistent": a & b, "added": ~a & b}
    maps = {row["instance_id"]: row for group in ("tail", "natural") for row in cases[group]}
    chosen, missing = [], []
    for category in CASE_TYPES:
        matching = table.loc[masks[category]].copy()
        if category == "low_speed_rear_repaired" and len(matching):
            matching["official_terminal_speed_mps"] = [rear_speed(row) for row in matching.itertuples()]
            matching = matching.loc[matching.official_terminal_speed_mps.le(LOW_REAR_SPEED_MPS)]
        if category == "forward_conflict_repaired" and len(matching):
            matching = matching.loc[[forward_or_circulating(row, maps[row.instance_id]) for row in matching.itertuples()]]
        if matching.empty:
            missing.append(category)
            continue
        preferred = "natural" if category == "both_safe" else "tail"
        matching["clean_background"] = matching.world_valid_prefix_official & matching.world_valid_prefix_repaired
        matching["preferred_group"] = matching.source.eq(preferred)
        matching["common_observed_frames"] = matching[["terminal_frame_official", "terminal_frame_repaired"]].min(axis=1)
        chosen_row = matching.sort_values(["clean_background", "preferred_group", "common_observed_frames", "physical_key"],
                                          ascending=[False, False, False, True]).iloc[0].to_dict()
        identity = chosen_row["instance_id"]
        item = maps[identity]
        _, scene, _ = load_entry(item)
        lane = scene.paths[0].lane(scene.initial_s()[0])
        layout = int(scene.graph.classify(int(lane)))
        chosen_row.update(outcome=category, topology=layout)
        chosen.append((len(chosen) + 1, chosen_row, (preferred, 0, category, "violation"),
                       int(chosen_row["source"] != preferred), item))
    return chosen, missing


def scene_for_playback(item, _graph):
    _, scene, reference = load_entry(item)
    return scene, reference


def verify_playback(record, row):
    gif = resolve_artifact_path(record["gif"], base=ROOT)
    csv = resolve_artifact_path(record["csv"], base=ROOT)
    terminals = [row[f"terminal_frame_{arm}"] for arm in ("official", "repaired")]
    shown = np.union1d(np.arange(0, max(terminals) + 1, STRIDE), terminals)
    with Image.open(gif) as image:
        if image.n_frames != record["frames_in_gif"] or image.n_frames != len(shown) or image.n_frames < 2:
            raise ValueError("Incomplete paired GIF")
        durations = [round(int(gap) * DT * 1000) for gap in np.diff(shown)] + [FINAL_HOLD_MS]
        for frame, duration in enumerate(durations):
            image.seek(frame)
            if image.info.get("duration") != duration:
                raise ValueError("A paired GIF frame has a duration that differs from physical elapsed time")
    trace = pd.read_csv(csv)
    for arm in ("official", "repaired"):
        frames = trace.loc[trace.policy.eq(arm) & trace.slot.eq(0)].frame.to_numpy(int)
        if not np.array_equal(frames, np.arange(row[f"terminal_frame_{arm}"] + 1)):
            raise ValueError("A paired GIF CSV is missing physics frames")
    return dict(record, gif_sha256=file_hash(gif), csv_sha256=file_hash(csv))


def metrics(arms, data):
    effects, transitions, recorded = [], [], []
    for ref, candidate in combinations(arms, 2):
        for group in evaluation.GROUPS:
            a, b = data[ref, group], data[candidate, group]
            rows = evaluation.paired_outcomes(a, b, group, ref, candidate)
            for row in rows:
                k = row["endpoint"]
                if k in evaluation.ENDPOINTS and group != "recorded":
                    result = binary_summary(a[k], b[k])
                    if not np.allclose(result["confidence_interval"], [row["paired95_lower"], row["paired95_upper"]]):
                        raise ValueError("Disagreement between exact paired implementations")
                    row.update(one_sided95_upper=result["one_sided_upper"],
                               mcnemar_exact_two_sided_p=result["mcnemar_exact_two_sided_p"])
            effects.extend(rows)
            transitions.append(pd.DataFrame({"cohort": group, "reference": ref, "candidate": candidate,
                                             "instance_id": a.instance_id, "recording_id": a.recording_id,
                                             "before": evaluation.outcome_class(a), "after": evaluation.outcome_class(b)}))
            if group == "recorded":
                for rid, indices in a.groupby("recording_id").indices.items():
                    subset = evaluation.paired_outcomes(a.iloc[indices], b.iloc[indices], group, ref, candidate,
                                                estimate_intervals=False)
                    recorded.extend(dict(r, recording_id=int(rid)) for r in subset)
    effects = pd.DataFrame(effects)
    transitions = pd.concat(transitions, ignore_index=True)
    generated = effects[effects.cohort.ne("recorded")]
    return {"generated.csv": generated, "recorded.csv": effects[effects.cohort.eq("recorded")],
            "recorded_by_recording.csv": pd.DataFrame(recorded), "paired_transitions.csv": transitions,
            "transition_matrix.csv": transitions.groupby(["cohort", "reference", "candidate", "before", "after"])
            .size().rename("pairs").reset_index()}


def plot_effects(table, arms, keys, name, title, subtitle, xlabel, scale, destination):
    plt = figure_style()
    height = 2.05 + .25 * len(keys)
    fig, axis = plt.subplots(figsize=(7.2, height))
    fig.subplots_adjust(left=.31, right=.97, bottom=.65/height, top=1-.88/height)
    positions = np.arange(len(keys))
    index = table.set_index(["reference", "candidate", "cohort", "endpoint"])
    limits = []
    for arm, color, offset in zip(arms[:2], REFERENCE_COLORS, (-.14, .14), strict=True):
        subset = index.loc[[(arm, arms[2], g, e) for g, e in keys]]
        differences = subset.difference.to_numpy() * scale
        limits.extend(differences)
        axis.barh(positions + offset, differences, height=.22, color=color, label=f"vs {arm}")
    bound = max(.01, max(abs(value) for value in limits))
    axis.set_xlim(min(0., min(limits)) - .12 * bound, max(0., max(limits)) + .12 * bound)
    axis.axvline(0., color=REFERENCE_COLOR, lw=.7, linestyle="--")
    axis.set(ylim=(len(keys)-.5, -.5), xlabel=xlabel)
    axis.set_yticks(positions, [f"{COHORTS[g]}  /  {ENDPOINTS[e]}" if e in ENDPOINTS else COHORTS[g]
                                for g, e in keys])
    style_axes(axis, grid=False)
    axis.tick_params(color="black", width=.7)
    axis.set_axisbelow(True)
    axis.xaxis.grid(True, color="#E7E7E7", lw=.6)
    fig.text(.31, 1-.13/height, title, fontsize=11, fontweight="bold", va="top")
    fig.text(.31, 1-.37/height, subtitle, fontsize=8, va="top")
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncols=2, frameon=False, borderaxespad=0, handlelength=1.5)
    try:
        audit = audit_manuscript_render(fig, name)
        # The layout audit uses a disposable PDF. Only keep its measured properties.
        for check in ("collisions", "text"):
            audit[check].pop("pdf", None)
        path = save_research_figure(fig, destination / f"{name}.png")
        return {"path": str(path.relative_to(ROOT)), "sha256": file_hash(path), "rendering": audit}
    finally:
        plt.close(fig)


def replays(data, arms, cases, figures, evidence):
    pairs = []
    for group in ("tail", "natural"):
        a, b = [data[arm, group].set_index("instance_id") for arm in (arms[0], arms[2])]
        table = a.add_suffix("_official").join(b.add_suffix("_repaired"), validate="one_to_one")
        table = table.rename(columns={f"{col}_{arm}": f"{arm}_{col}" for col in ("trace", "trace_sha256")
                                      for arm in ("official", "repaired")})
        table["source"], table["physical_key"] = group, table.physical_key_official
        pairs.append(table.reset_index())
    jobs, missing = choose_replays(pd.concat(pairs, ignore_index=True), cases)
    for folder in (figures, evidence):
        folder.mkdir(exist_ok=True, parents=True)
    saved = []
    for job in jobs:
        record = render_playback(job, load_scene=scene_for_playback, evidence=evidence, gifs=figures,
                                       planner_names=("Official Flow Planner", arms[2]))
        verified = verify_playback(record, job[1])
        verified["gif"] = str((FIGURES / "playbacks" / Path(record["gif"]).name).relative_to(ROOT))
        verified["csv"] = str((PLAYBACKS / Path(record["csv"]).name).relative_to(ROOT))
        saved.append(verified)
    pd.DataFrame(saved).to_csv(evidence / "playback_index.csv", index=False)
    return {"categories_present": [r["actual_outcome"] for r in saved], "categories_absent": missing,
            "index_sha256": file_hash(evidence / "playback_index.csv")}


def admission_tables(cases):
    counts, reasons = [], []
    for group in ("tail", "natural"):
        attempts = pd.concat([pd.read_csv(p, keep_default_na=False) for p in
                              sorted((DEST / "admission" / group).glob("batch-*.csv"))], ignore_index=True)
        if attempts.loc[attempts.selected, "root_id"].tolist() != [r["root_id"] for r in cases[group]]:
            raise ValueError("Selected admission rows differ from the sealed population")
        passed = attempts.reason.eq("")
        if (~passed & attempts.selected).any():
            raise ValueError("An unqualified case reached the independent pool")
        counts.append(dict(cohort=group, draws=len(attempts), passed=int(passed.sum()), selected=int(attempts.selected.sum()),
                           passed_after_quota=int((passed & ~attempts.selected).sum()), pass_rate=float(passed.mean()),
                           background_physics_steps=int(attempts.qualification_steps.sum())))
        for reason, rows in attempts[~passed].groupby("reason"):
            reasons.append(dict(cohort=group, reasons=reason, draws=len(rows), fraction_of_draws=len(rows)/len(attempts),
                                background_physics_steps=int(rows.qualification_steps.sum())))
    return {"admission_counts.csv": pd.DataFrame(counts), "admission_rejections.csv": pd.DataFrame(reasons)}


def verify(cases, data, *, verify_figures=True):
    report = read_artifact_json(evaluation.RESULT)
    summaries = metrics(ARM_NAMES, data) | admission_tables(cases)
    for name, calculated in summaries.items():
        comparable = calculated.reset_index(drop=True)
        comparable = comparable.mask(comparable.isna(), np.nan)
        pd.testing.assert_frame_equal(pd.read_csv(evaluation.archived_evidence(name)), comparable,
                                      check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-12)
    effects = pd.concat([summaries[name] for name in ("generated.csv", "recorded.csv")], ignore_index=True)
    official, keep, repaired = ARM_NAMES
    selected = effects.loc[effects.candidate.eq(repaired)].set_index(["reference", "cohort", "endpoint"])
    primary = [(ref, group, key) for ref in (official, keep)
               for group in ("tail", "natural") for key in ("violation", "collision")]
    checks = {
        "improves_both_strata_vs_both": bool((selected.loc[primary, "difference"] < 0.).all()),
        "natural_joint_safe_progress_holds": bool(selected.at[(official, "natural", "both_safe_progress_m"), "difference"] >= -.5),
        "recorded_violation_and_collision_improve": all(selected.at[(official, "recorded", e), "difference"] < 0.
                                                        for e in ("violation", "collision")),
    }
    bounds = {f"{a}_{g}_{e}": bool(selected.at[(a, g, e), "paired95_upper"] < 0.) for a, g, e in primary}
    if (report["acceptance_checks"] != checks or report["two_sided_upper_below_zero"] != bounds
            or report["status"] != ("pass" if all(checks.values()) else "fail")):
        raise ValueError("Published independent criteria differ from the paired outcomes")
    if verify_figures:
        figures = read_artifact_json(FIGURE_RECEIPT)
        if set(figures) != {"generated_safety", "progress", "recorded_safety"}:
            raise ValueError("Independent figures are incomplete")
        for name, record in figures.items():
            path = resolve_artifact_path(record["path"], base=ROOT)
            if path != FIGURES / f"{name}.png" or file_hash(path) != record["sha256"]:
                raise ValueError(f"Independent figure differs from its receipt: {path}")
            with Image.open(path) as image:
                if any(abs(dpi - 300) > .05 for dpi in image.info["dpi"]):
                    raise ValueError(f"Unexpected figure resolution: {path}")
        index = PLAYBACKS / "playback_index.csv"
        if file_hash(index) != report["playback"]["index_sha256"]:
            raise ValueError("Playback index differs from its receipt")
        clips = pd.read_csv(index)
        if (clips.actual_outcome.tolist() != list(CASE_TYPES)
                or clips.actual_outcome.tolist() != report["playback"]["categories_present"]):
            raise ValueError("The five independent replay outcomes are incomplete")
        for record in clips.to_dict("records"):
            group, instance = record["actual_source"], record["instance_id"]
            terminal = {}
            for arm, label in ((official, "official"), (repaired, "repaired")):
                row = data[arm, group].loc[data[arm, group].instance_id.eq(instance)].iloc[0]
                terminal[f"terminal_frame_{label}"] = row.terminal_frame
            if verify_playback(record, terminal) != record:
                raise ValueError(f"Independent replay differs from its receipt: {instance}")
    return report, effects


def render():
    cases = evaluation.execution()
    data = evaluation.tables(cases)
    _, effects = verify(cases, data, verify_figures=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=FIGURES) as staging:
        images = Path(staging)
        figures = {}
        for name, groups, title, subtitle in (
            ("generated_safety", ("tail", "natural"), "Independent generated scenarios",
             "5,000 long-tail and 5,000 natural pairs  ·  95% intervals in generated.csv"),
            ("recorded_safety", ("recorded",), "Fixed recording regression",
             "2,338 paired windows  ·  95% intervals in the route-history source table"),
        ):
            keys = [(group, e) for group in groups for e in evaluation.ENDPOINTS]
            figures[name] = plot_effects(effects, ARM_NAMES, keys, name, title, subtitle,
                                   "Tail-Repaired effect on event rate (pp)", 100., images)
        figures["progress"] = plot_effects(effects, ARM_NAMES, [(g, "both_safe_progress_m") for g in evaluation.GROUPS],
                                     "progress", "Paired progress in jointly safe windows",
                                     "Paired 95% bootstrap intervals in the source tables", "Tail-Repaired effect on progress (m)", 1., images)
        for record in figures.values():
            record["path"] = str((FIGURES / Path(record["path"]).name).relative_to(ROOT))
        for image in images.iterdir():
            image.replace(FIGURES / image.name)
        write_json(FIGURE_RECEIPT, figures)
    verify(cases, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.render:
        render()
    else:
        cases = evaluation.execution()
        status, _ = verify(cases, evaluation.tables(cases))
        print(status["status"])
