"""Audit the frozen repair results and render paired corner-case GIFs."""

import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ads.common.instances import GeneratedInstance, array_hash, file_hash
from ads.common.reporting import write_json
from ads.diffusion_planner.repair_cohorts import CANDIDATES, KINDS, WORK
from ads.failure_search.paired_behavior import describe, precontact_states
from ads.failure_search.paired_statistics import binary_summary
from ads.failure_search.semantic_strata import instance_semantics
from tools.artifact_paths import read_artifact_json, resolve_artifact_path
from tools.playback_style import generated_lane_edges, road_panel

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "results/ads/highD/diffusion_planner/repair"
FINAL = STUDY / "independent"
OUTPUT = STUDY / "paper_evidence"
FIGURES = ROOT / "figures/ads/highD/diffusion_planner/corner_cases"
ARMS = CANDIDATES
CONTEXTS = (
    "rear_closing",
    "front_closing",
    "front_and_rear",
    "reference_entry",
    "reference_front_braking",
    "adjacent_traffic",
    "no_modeled_front_or_rear",
)
DT = 0.04


def source_context(row):
    """Use only the sealed input; reference intentions are not response labels."""
    instance = GeneratedInstance.load(row["path"])
    if (
        instance.instance_hash != row["instance_id"]
        or instance.root_sample_id != row["root"]
        or file_hash(row["path"]) != row["file_sha256"]
        or array_hash(instance.event.exogenous_state.as_dict(), {})
        != row["exogenous_sha256"]
    ):
        raise ValueError("Input identity differs from the sealed cohort")
    event = instance.event
    semantics = instance_semantics(instance)
    front = [
        r
        for r in semantics["roles"]
        if r["side"] == "same" and r["relation"] == "front"
    ]
    rear = [
        r for r in semantics["roles"] if r["side"] == "same" and r["relation"] == "rear"
    ]
    adjacent = [r for r in semantics["roles"] if r["side"] == "adjacent"]
    labels, actors = [], {}
    for label, slots in (
        ("rear_closing", [r["slot"] for r in rear if r["relative_speed_mps"] > 0.05]),
        (
            "front_closing",
            [r["slot"] for r in front if r["relative_speed_mps"] < -0.05],
        ),
        ("front_and_rear", [r["slot"] for r in front + rear] if front and rear else []),
        ("adjacent_traffic", [r["slot"] for r in adjacent]),
    ):
        if slots:
            labels.append(label)
            actors[label] = slots
    entry, braking = [], []
    lane = event.geometry.nearest_lane(event.initial_states[0, :2])
    front_slots = {r["slot"] for r in front}
    for slot in np.flatnonzero(event.valid[1:]) + 1:
        xy = np.vstack(
            (event.initial_states[slot, :2], event.soft_reference[:, slot - 1])
        )
        lanes = np.array([event.geometry.nearest_lane(point) for point in xy])
        if (
            lanes[0] != lane
            and np.convolve((lanes == lane).astype(int), np.ones(5), "valid").max() >= 5
        ):
            entry.append(int(slot))
        acceleration = np.diff(xy[:, 0], n=2) / DT**2
        if (
            slot in front_slots
            and np.convolve(
                (acceleration <= -1.5).astype(int), np.ones(5), "valid"
            ).max()
            >= 5
        ):
            braking.append(int(slot))
    for label, slots in (
        ("reference_entry", entry),
        ("reference_front_braking", braking),
    ):
        if slots:
            labels.append(label)
            actors[label] = slots
    if not front and not rear:
        labels.append("no_modeled_front_or_rear")
    return dict(
        instance_id=row["instance_id"],
        root=row["root"],
        topology=semantics["stratum"],
        contexts=labels,
        actors=actors,
        initial_roles=semantics["roles"],
    )


def outcome(before, after):
    if before["collision"]:
        return "repaired" if after["full_traffic_safe"] else "persistent"
    if after["collision"] or after["offroad"]:
        return "regression" if not before["offroad"] else "persistent"
    return (
        "maintained"
        if before["full_traffic_safe"] and after["full_traffic_safe"]
        else "other"
    )


def progress_summary(before, after):
    a = np.array([r["progress_m"] for r in before])
    b = np.array([r["progress_m"] for r in after])
    delta = b - a
    return dict(
        n=len(a),
        before_mean_m=float(a.mean()),
        after_mean_m=float(b.mean()),
        paired_mean_change_m=float(delta.mean()),
        paired_median_change_m=float(np.median(delta)),
        paired_change_quantiles_m=dict(
            zip(
                ("p05", "p25", "p75", "p95"),
                np.quantile(delta, [0.05, 0.25, 0.75, 0.95]).tolist(),
            )
        ),
        cases_losing_more_than_5m=int((delta < -5).sum()),
        interpretation="descriptive progress diagnostic, no new acceptance threshold",
    )


def paired_summary(before, after):
    result = {
        key: binary_summary([r[key] for r in before], [r[key] for r in after])
        for key in (
            "collision",
            "offroad",
            "collision_or_offroad",
            "avoidable_stop",
            "stalled",
        )
    }
    result["outcomes"] = dict(
        Counter(outcome(a, b) for a, b in zip(before, after, strict=True))
    )
    result["progress"] = progress_summary(before, after)
    keep = [i for i, r in enumerate(before) if r["full_traffic_safe"]]
    result["progress_on_original_safe_inputs"] = (
        progress_summary([before[i] for i in keep], [after[i] for i in keep])
        if keep
        else None
    )
    return result


def load_domain(kind, seal, freeze):
    ref = seal["purpose_manifests"]["final_test"][kind]
    if file_hash(ref["path"]) != ref["sha256"]:
        raise ValueError("Cohort manifest changed")
    identities = read_artifact_json(ref["path"])
    directory = (
        WORK / "action_aligned/replay" / ("protective_front_braking_student_" + kind)
    )
    arms = ("official", *ARMS)
    measured = {}
    for arm in arms:
        contract = read_artifact_json(directory / arm / "contract.json")
        if (
            contract["inputs"] != identities
            or contract["model"] != freeze["models"][arm]
        ):
            raise ValueError(
                "Executed model or input differs from the frozen comparison"
            )
        entries = read_artifact_json(directory / arm / "outcomes.json")
        if len(entries) != len(identities) or any("record" not in r for r in entries):
            raise ValueError("Incomplete independent execution")
        measured[arm] = [r["record"] for r in entries]
        for identity, record in zip(identities, measured[arm], strict=True):
            if (
                record["instance_hash"] != identity["instance_id"]
                or record["root_sample_id"] != identity["root"]
                or not record["numerical_valid"]
            ):
                raise ValueError("Execution identity or numerical validity failed")
    for i in range(len(identities)):
        if (
            len(
                {
                    (rows[i]["assets_hash"], rows[i]["policy_stream_id"])
                    for rows in measured.values()
                }
            )
            != 1
        ):
            raise ValueError("Unpaired world or planning randomness")
    return identities, measured


def choose_cases(kind, identities, contexts, measured):
    """Show all available input contexts and adverse outcomes, without severity ranking."""
    by_id = {
        r["instance_id"]: (r, c) for r, c in zip(identities, contexts, strict=True)
    }
    selected, used = [], set()
    before, after = measured["official"], measured["recent"]
    requests = [(context, "repaired") for context in CONTEXTS]
    requests += [
        ("front_closing", "maintained"),
        ("reference_entry", "maintained"),
        ("reference_front_braking", "maintained"),
        ("no_modeled_front_or_rear", "maintained"),
        ("all", "persistent"),
        ("all", "regression"),
    ]
    # Tail shows the corner cases; routine additionally shows preservation and regressions.
    if kind == "natural_generated":
        requests = [
            ("all", "repaired"),
            ("front_closing", "maintained"),
            ("no_modeled_front_or_rear", "maintained"),
            ("all", "persistent"),
            ("all", "regression"),
        ]
    coverage = []
    for context, category in requests:
        candidates = [
            i
            for i, c in enumerate(contexts)
            if (context == "all" or context in c["contexts"])
            and outcome(before[i], after[i]) == category
        ]
        available = [i for i in candidates if identities[i]["instance_id"] not in used]
        coverage.append(
            dict(context=context, outcome=category, eligible=len(candidates))
        )
        if not available:
            continue
        i = min(available, key=lambda j: identities[j]["instance_id"])
        identity = identities[i]["instance_id"]
        used.add(identity)
        row, membership = by_id[identity]
        selected.append(
            dict(
                name=f"{kind}_{context}_{category}",
                kind=kind,
                arm="recent",
                context=context,
                outcome=category,
                identity=row,
                membership=membership,
                before=before[i],
                after=after[i],
                eligible_cases=len(candidates),
            )
        )
    return selected, coverage


def load_trace(record, instance):
    if file_hash(record["trace"]) != record["trace_sha256"]:
        raise ValueError("Saved simulation trajectory changed")
    with np.load(resolve_artifact_path(record["trace"]), allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    if not np.array_equal(arrays["states"][0], instance.event.initial_states):
        raise ValueError("Playback does not start at the shared initial state")
    if bool(arrays["diagnostic_crashed"][:, 0].any()) != record["collision"]:
        raise ValueError("Playback contact flags disagree with the collision record")
    if bool(arrays["diagnostic_offroad"][:, 0].any()) != record["offroad"]:
        raise ValueError("Playback road flags disagree with the outcome record")
    return arrays


def observed_behavior(record, arrays, event):
    diagnostics = [
        {
            key.removeprefix("diagnostic_"): value[tick]
            for key, value in arrays.items()
            if key.startswith("diagnostic_")
        }
        for tick in range(len(arrays["states"]) - 1)
    ]
    prefix = precontact_states(
        SimpleNamespace(states=arrays["states"], diagnostics=diagnostics, record=record)
    )
    return describe(prefix, event)


def render_case(case):
    from matplotlib import font_manager

    instance = GeneratedInstance.load(case["identity"]["path"])
    arrays = [load_trace(case[key], instance) for key in ("before", "after")]
    event = instance.event
    lanes = generated_lane_edges(event.geometry)
    font_path = Path.home() / ".local/share/fonts/MicrosoftTimesNewRoman/Times.TTF"
    font_manager.fontManager.addfont(str(font_path))
    font_path = font_manager.findfont("Times New Roman", fallback_to_default=False)
    font = ImageFont.truetype(font_path, 22)
    small = ImageFont.truetype(font_path, 19)
    last = max(len(a["states"]) for a in arrays) - 1
    ticks = sorted(
        {
            *range(0, last + 1, 3),
            last,
            *(len(a["states"]) - 1 for a in arrays),
            *(
                int(np.flatnonzero(a["diagnostic_crashed"][:, 0])[0]) + 1
                for a in arrays
                if a["diagnostic_crashed"][:, 0].any()
            ),
        }
    )
    frames = []
    focus = case["membership"]["actors"].get(case["context"], [])
    for tick in ticks:
        frame = Image.new("RGB", (1440, 800), "white")
        draw = ImageDraw.Draw(frame)
        draw.text(
            (26, 12),
            f"{case['context'].replace('_', ' ')} | {case['outcome']} | {case['kind']}",
            font=font,
            fill="#222222",
        )
        for row, (label, data, record, color) in enumerate(
            zip(
                ("Original", "Fine-tuned + braking retention (recent)"),
                arrays,
                (case["before"], case["after"]),
                ("#4C78A8", "#F58518"),
                strict=True,
            )
        ):
            states = data["states"]
            observed = min(tick, len(states) - 1)
            diagnostic = max(0, observed - 1)
            crashed = (
                data["diagnostic_crashed"][diagnostic]
                if observed
                else np.zeros(len(event.valid), bool)
            )
            pairs = (
                np.argwhere(np.triu(data["diagnostic_collision_pairs"][diagnostic], 1))
                if observed
                else []
            )
            ended = (
                f" | trace ended at {observed * DT:.2f}s" if observed != tick else ""
            )
            title = (
                f"{label} | t={observed * DT:.2f}s | "
                f"episode collision: {'yes' if record['collision'] else 'no'} | "
                f"off-road: {'yes' if record['offroad'] else 'no'}{ended}"
            )
            panel = road_panel(
                states,
                observed,
                event.valid,
                event.vehicle_dimensions,
                lanes,
                size=(1440, 320),
                view_width=120,
                title=title,
                focus=focus[0] if focus else None,
                secondary=focus[1:],
                crashed=crashed,
                pairs=pairs,
            )
            top = 48 + row * 360
            frame.paste(panel, (0, top))
            draw.rectangle((18, top + 8, 25, top + 310), fill=color)
            velocity = float(np.linalg.norm(states[observed, 0, 2:4]))
            acceleration = float(data["controls"][diagnostic, 0]) if observed else None
            progress = float(states[observed, 0, 0] - states[0, 0, 0])
            text = f"Ego speed: {velocity:.1f} m/s | progress: {progress:.1f} m"
            if acceleration is not None:
                text += f" | longitudinal command: {acceleration:.1f} m/s2"
            draw.text((120, top + 318), text, font=small, fill="#222222")
        draw.text(
            (26, 774),
            "Same initial state and external randomness; NPCs respond separately. Red: ego; yellow outline: contact.",
            font=small,
            fill="#333333",
        )
        frames.append(frame.quantize(colors=192))
    FIGURES.mkdir(parents=True, exist_ok=True)
    destination = FIGURES / (case["name"] + ".gif")
    durations = [int(round(1000 * DT * (b - a))) for a, b in zip(ticks, ticks[1:])] + [
        800
    ]
    frames[0].save(
        destination,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
    )
    with Image.open(destination) as saved:
        if saved.n_frames != len(frames):
            raise ValueError("GIF omitted a selected physical frame")
        for index in range(saved.n_frames):
            saved.seek(index)
            saved.convert("RGB").load()
    csv_path = OUTPUT / "replays" / (case["name"] + ".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with csv_path.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "policy",
                "time_s",
                "actor",
                "x_m",
                "y_m",
                "vx_mps",
                "vy_mps",
                "ax_mps2",
                "ay_mps2",
                "ego_acceleration_command",
                "ego_yaw_command",
                "contact",
                "offroad",
            ]
        )
        for policy, data in zip(("official", "recent"), arrays, strict=True):
            for tick, current in enumerate(data["states"]):
                for slot in np.flatnonzero(event.valid):
                    control = (
                        data["controls"][tick - 1].tolist() if tick else [None, None]
                    )
                    contact = (
                        bool(data["diagnostic_crashed"][tick - 1, slot])
                        if tick
                        else False
                    )
                    offroad = (
                        bool(data["diagnostic_offroad"][tick - 1, slot])
                        if tick
                        else False
                    )
                    writer.writerow(
                        [
                            policy,
                            tick * DT,
                            int(slot),
                            *current[slot].tolist(),
                            *control,
                            contact,
                            offroad,
                        ]
                    )
                    count += 1
    return {
        key: case[key]
        for key in (
            "name",
            "kind",
            "arm",
            "context",
            "outcome",
            "identity",
            "membership",
            "eligible_cases",
        )
    } | dict(
        gif=str(destination),
        states_csv=str(csv_path),
        csv_rows=count,
        frames=len(frames),
        physical_ticks=ticks,
        source_traces={
            key: {
                k: case[key][k]
                for k in ("trace", "trace_sha256", "collision", "offroad", "progress_m")
            }
            for key in ("before", "after")
        },
        gif_decoded_all_frames=True,
        observed_precontact_behavior={
            key: observed_behavior(case[key], data, event)
            for key, data in zip(("before", "after"), arrays, strict=True)
        },
    )


def run():
    freeze = read_artifact_json(FINAL / "freeze.json")
    if file_hash(freeze["cohorts"]["path"]) != freeze["cohorts"]["sha256"]:
        raise ValueError("Final seal changed")
    seal, accepted = read_artifact_json(freeze["cohorts"]["path"]), read_artifact_json(FINAL / "report.json")
    OUTPUT.mkdir(exist_ok=True)
    report = dict(
        scope="fixed highD generated panels; three material batches, one training seed; combined fine-tuning and braking retention",
        source_report=str(FINAL / "report.json"),
        new_ads_executions=0,
        new_training_updates=0,
        context_definition="post-evaluation descriptive analysis of sealed initial geometry and pre-existing reference intentions; no outcomes used in membership",
        missing_context="unmodeled neighbours remain unknown; reference intention is not observed human response",
        populations={},
        search={},
    )
    cases = []
    memberships = []
    for kind in KINDS:
        identities, measured = load_domain(kind, seal, freeze)
        with ProcessPoolExecutor(max_workers=8) as pool:
            contexts = list(pool.map(source_context, identities, chunksize=32))
        memberships.extend(dict(kind=kind, **c) for c in contexts)
        groups = {
            context: [i for i, c in enumerate(contexts) if context in c["contexts"]]
            for context in CONTEXTS
        }
        summaries = {}
        for arm in ARMS:
            before, after = measured["official"], measured[arm]
            summaries[arm] = {"all": paired_summary(before, after), "contexts": {}}
            original = accepted["results"][arm][kind]["official"]["metrics"]
            for metric in (
                "collision",
                "offroad",
                "collision_or_offroad",
                "avoidable_stop",
                "stalled",
            ):
                for key in ("before", "after", "added", "repaired", "one_sided_upper"):
                    if summaries[arm]["all"][metric][key] != original[metric][key]:
                        raise ValueError(
                            "Recomputed safety statistics differ from frozen results"
                        )
            for group, indices in groups.items():
                summaries[arm]["contexts"][group] = (
                    paired_summary(
                        [before[i] for i in indices], [after[i] for i in indices]
                    )
                    if indices
                    else None
                )
        selected, availability = choose_cases(kind, identities, contexts, measured)
        cases.extend(selected)
        report["populations"][kind] = dict(
            n=len(identities),
            arms=summaries,
            gif_availability=availability,
            context_counts={k: len(v) for k, v in groups.items()},
        )
        print(
            kind,
            report["populations"][kind]["context_counts"],
            "selected GIFs",
            len(selected),
            flush=True,
        )
    for algorithm in ("diffusion_planner", "carl"):
        base = ROOT / "results/ads/highD" / algorithm / "search/comparison"
        comparison = read_artifact_json(base / "report.json")
        geometry = read_artifact_json(base / "trajectory_geometry.json")
        rows = []
        for radius in geometry["contract"]["radii_m"]:
            by_method = {
                m: [
                    r
                    for r in geometry["coverage"]
                    if r["radius_m"] == radius and r["method"] == m
                ]
                for m in ("allocated", "uniform")
            }
            a, b = [
                sorted(by_method[m], key=lambda r: r["repetition"])
                for m in ("allocated", "uniform")
            ]
            rows.append(
                dict(
                    radius_m=radius,
                    allocated=[r["cover_representatives"] for r in a],
                    uniform=[r["cover_representatives"] for r in b],
                    allocated_mean=float(
                        np.mean([r["cover_representatives"] for r in a])
                    ),
                    uniform_mean=float(
                        np.mean([r["cover_representatives"] for r in b])
                    ),
                )
            )
        report["search"][algorithm] = dict(
            source=str(base / "report.json"),
            means=comparison["means"],
            coverage=rows,
            interpretation="equal complete-cost total coverage; three technical search repetitions",
        )
    write_json(OUTPUT / "contexts.json", memberships)
    write_json(OUTPUT / "report.json", report)
    render_gifs(cases)


def render_gifs(cases):
    with ProcessPoolExecutor(max_workers=4) as pool:
        rendered = []
        for item in pool.map(render_case, cases):
            rendered.append(item)
            print("GIF", item["name"], item["frames"], flush=True)
    write_json(
        OUTPUT / "gifs.json",
        dict(
            selection="recent candidate chosen as the latest batch, not by best test score; first lexicographic unused identity per context and outcome; adverse cases retained",
            context_groups_overlap=True,
            new_ads_executions=0,
            gif_only=True,
            display="paired physical time; ended trajectories explicitly held for display only; final frame paused 0.8s",
            replays=rendered,
        ),
    )


if __name__ == "__main__":
    run()
