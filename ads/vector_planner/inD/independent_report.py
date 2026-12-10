"""Verify the sealed inD test and recompute independent paired statistics."""
import argparse

import numpy as np
import pandas as pd
import torch

from ads.common.cross_domain_admission import (
    ENDPOINTS,
    atomic_json,
    content_digest,
    locked,
    paired_endpoints,
    transitions,
)
from ads.common.cross_domain_playback import frame_table, render
from ads.common.new_ads_admission import world_assets
from ads.common.reporting import cluster_difference_ci
from ads.vector_planner.inD.world import rollout
from ads.vector_planner.inD import conditional, data, development, independent, repair
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import PROJECT_ROOT, resolve_artifact_path
from tools.figure_paths import research_figure_directory
from tools.plot_style import GENERATED_COLOR, REAL_COLOR

BASE_TABLE = f"{repair.ARMS[0]}.csv"


def load_tables(seed, step, cohorts):
    tables, sources = {}, {}
    for arm in repair.ARMS:
        folder = independent.arm_folder(seed, arm)
        protocol = folder / "protocol.json"
        receipt = data.read(protocol)
        identity = content_digest(receipt)
        expected_seed = SEED if arm == repair.ARMS[0] else seed
        if (receipt["seed"] != expected_seed or receipt["arm"] != arm
                or receipt["weights_sha256"] != sha256(independent.approved_checkpoint(seed, step, arm))
                or receipt["seal_sha256"] != sha256(independent.ROOT / "seal.json")
                or receipt["mode"] != independent.MODE or receipt["batch"] != independent.BATCH):
            raise ValueError(f"Evaluation protocol changed for {seed}/{arm}")
        blocks = []
        sources[str(protocol.relative_to(independent.ROOT))] = sha256(protocol)
        for kind, rows in cohorts.items():
            declared = set()
            for start in range(0, len(rows), independent.BATCH):
                path = folder / kind / f"{start:05d}.csv"
                declared.add(path)
                table = pd.read_csv(path, float_precision="round_trip")
                independent.check_table(table, rows[start:start + independent.BATCH], kind, identity)
                blocks.append(table)
                sources[str(path.relative_to(independent.ROOT))] = sha256(path)
            if declared != set((folder / kind).glob("*.csv")):
                raise ValueError(f"Unexpected execution outside the sealed {kind} cohort")
        tables[arm] = pd.concat(blocks, ignore_index=True).set_index("instance_id", verify_integrity=True).sort_index()
    return tables, sources


def grouped_statistics(tables):
    results, strata, recordings = {}, [], []
    after = tables[repair.ARMS[2]]
    for source in independent.SIZES:
        result = results[source] = {}
        candidate = after.loc[after.source.eq(source)]
        for arm in repair.ARMS[:2]:
            baseline = tables[arm].loc[candidate.index]
            paired = paired_endpoints(baseline, candidate)
            valid = baseline.world_valid_prefix & candidate.world_valid_prefix
            safe = valid & ~baseline.violation & ~candidate.violation
            if not safe.any():
                raise ValueError("Paired test has no common-safe instances for progress")
            result[arm] = dict(endpoints=paired, transitions=transitions(baseline, candidate),
                               contact_attribution=development.tail_changes(baseline, candidate),
                               common_safe_progress=dict(n=int(safe.sum()), change_m=float(
                                   (candidate.progress_m - baseline.progress_m)[safe].mean())))
            if source == "recorded":
                if not baseline.recording_id.equals(candidate.recording_id) or baseline.recording_id.nunique() != 6:
                    raise ValueError("Recorded test does not pair six recording clusters")
                for endpoint, effect in paired.items():
                    delta = candidate[endpoint].astype(int) - baseline[endpoint].astype(int)
                    effect["recording_cluster_ci95"], count = cluster_difference_ci(delta, baseline.recording_id)
                    assert count == 6
                for recording, before in baseline.groupby("recording_id"):
                    target = candidate.loc[before.index]
                    recordings.append(summary_row(before, target, source, arm, recording_id=int(recording)))
            group = ["route_turn", "target_lane_context"]
            if not baseline[group].equals(candidate[group]):
                raise ValueError("Policies differ in paired scenario and context labels")
            for (maneuver, neighbors), before in baseline.groupby(group, dropna=False):
                target = candidate.loc[before.index]
                strata.append(summary_row(before, target, source, arm, maneuver=maneuver, target_lane_context=neighbors))
    return results, strata, recordings


def summary_row(before, after, source, arm, **context):
    row = dict(source=source, reference=arm, n=len(before), **context)
    for endpoint in ENDPOINTS:
        left, right = before[endpoint], after[endpoint]
        row.update({endpoint + "_both": int((left & right).sum()),
                    endpoint + "_eliminated": int((left & ~right).sum()),
                    endpoint + "_added": int((~left & right).sum()),
                    endpoint + "_neither": int((~left & ~right).sum())})
    safe = ~before.violation & ~after.violation & before.world_valid_prefix & after.world_valid_prefix
    row.update(common_safe=int(safe.sum()),
               common_safe_progress_delta_m=float((after.progress_m - before.progress_m)[safe].mean()))
    return row


def acceptance_checks(statistics):
    safety = {}
    for cohort, comparisons in statistics.items():
        for arm, result in comparisons.items():
            composite = result["endpoints"]["violation"]
            interval = (composite["recording_cluster_ci95"] if cohort == "recorded"
                        else composite["confidence_interval"])
            safety[f"{cohort}/{arm}"] = dict(
                net_composite_reduction=composite["repaired"] > composite["added"],
                composite_ci_below_zero=interval[1] < 0.,
                progress_at_least_minus_half_meter=result["common_safe_progress"]["change_m"] >= -development.MARGIN,
            )
    collision = {cohort: statistics[cohort][repair.ARMS[0]]["endpoints"]["collision"][
        "difference_after_minus_before"] <= 0. for cohort in ("natural", "recorded")}
    return safety, collision


def finish():
    step, cohorts = independent.open_seal()
    files, reserved = independent.exclusion_history(cohorts["recorded"])
    seal = data.read(independent.ROOT / "seal.json")
    if ({path: sha256(path) for path in files} != {resolve_artifact_path(name, base=PROJECT_ROOT): value
                                                   for name, value in seal["source_sha256"].items()}
            or dict(zip(independent.isolation.KEYS, map(len, reserved), strict=True)) != seal["reserved_counts"]):
        raise ValueError("Historical identity roster changed after sealing")
    for kind in independent.panels.KINDS:
        independent.panels.add_exclusions(cohorts[kind], reserved)
    receipts, sources, by_seed = {}, {}, []
    for seed in repair.SEEDS:
        tables, batches = load_tables(seed, step, cohorts)
        sources.update(batches)
        stats, strata, recordings = grouped_statistics(tables)
        if seed == SEED:
            acceptance, collision = acceptance_checks(stats)
        for cohort, comparisons in stats.items():
            for arm, result in comparisons.items():
                progress = result["common_safe_progress"]
                for endpoint, evidence in result["endpoints"].items():
                    cluster = evidence.get("recording_cluster_ci95", (None, None))
                    by_seed.append(dict(seed=seed, source=cohort, reference=arm, endpoint=endpoint,
                                        n=evidence["n_instances"],
                                        **{k: evidence[k] for k in ("before", "after", "repaired", "added")},
                                        difference_pp=100 * evidence["difference_after_minus_before"],
                                        ci95_low_pp=100 * evidence["confidence_interval"][0],
                                        ci95_high_pp=100 * evidence["confidence_interval"][1],
                                        recording_cluster_ci95_low_pp=None if cluster[0] is None else 100 * cluster[0],
                                        recording_cluster_ci95_high_pp=None if cluster[1] is None else 100 * cluster[1],
                                        mcnemar_exact_two_sided_p=evidence["mcnemar_exact_two_sided_p"],
                                        common_safe=progress["n"], common_safe_progress_m=progress["change_m"]))
        output = independent.ROOT / str(seed)
        files = {
            f"{arm}.csv": table.reset_index()
            for arm, table in tables.items()
            if arm != repair.ARMS[0] or seed == SEED
        }
        files.update({"paired_strata.csv": pd.DataFrame(strata), "per_recording.csv": pd.DataFrame(recordings)})
        hashes = {}
        if seed != SEED:
            hashes[BASE_TABLE] = sha256(independent.ROOT / str(SEED) / BASE_TABLE)
        for name, frame in files.items():
            path = output / name
            stage = path.with_suffix(".part")
            frame.to_csv(stage, index=False)
            stage.replace(path)
            hashes[name] = sha256(path)
        receipt = output / "paired_results.json"
        atomic_json(receipt, dict(seed=seed, update=step, counts=independent.SIZES, statistics=stats, tables=hashes))
        receipts[str(seed)] = sha256(receipt)
    total = sum(independent.SIZES.values())
    stability = independent.ROOT / "paired_by_seed.csv"
    part = stability.with_suffix(".part")
    pd.DataFrame(by_seed).to_csv(part, index=False)
    part.replace(stability)
    path = independent.ROOT / "completion.json"
    atomic_json(path, dict(counts=independent.SIZES, selected_update=step, main_seed=SEED,
                           seed_receipts=receipts, main_seed_rollouts=3 * total,
                           distinct_rollouts=(1 + 2 * len(repair.SEEDS)) * total,
                           base_reused_for=list(repair.SEEDS[1:]), shared_inference_shield=False,
                           fallback_total=0, seal_sha256=sha256(independent.ROOT / "seal.json"),
                           paired_by_seed_sha256=sha256(stability),
                           model_accepted=all(all(checks.values()) for checks in acceptance.values())
                           and all(collision.values()),
                           acceptance_checks=acceptance, collision_nonincrease_vs_base=collision,
                           batches_sha256=sources))
    return data.read(path)


def verify_completion():
    root = independent.ROOT
    report = data.read(root / "completion.json")
    step, cohorts = independent.open_seal()
    n = sum(independent.SIZES.values())
    if (report["selected_update"] != step or report["counts"] != independent.SIZES
            or report["main_seed"] != SEED or report["main_seed_rollouts"] != 3 * n
            or report["distinct_rollouts"] != (1 + 2 * len(repair.SEEDS)) * n
            or set(report["seed_receipts"]) != set(map(str, repair.SEEDS))
            or report["fallback_total"] or report["shared_inference_shield"]
            or report["paired_by_seed_sha256"] != sha256(root / "paired_by_seed.csv")
            or report["seal_sha256"] != sha256(root / "seal.json")):
        raise ValueError("Invalid completion receipt for the sealed inD test")
    _, reserved = independent.exclusion_history(cohorts["recorded"])
    for kind in independent.panels.KINDS:
        independent.panels.add_exclusions(cohorts[kind], reserved)
    folders = {independent.arm_folder(seed, arm) for seed in repair.SEEDS for arm in repair.ARMS}
    expected_sources = {folder / "protocol.json" for folder in folders}
    expected_sources.update(folder / kind / f"{start:05d}.csv" for folder in folders for kind, rows in cohorts.items()
                            for start in range(0, len(rows), independent.BATCH))
    if set(report["batches_sha256"]) != {str(path.relative_to(root)) for path in expected_sources}:
        raise ValueError("Completion does not cover every sealed execution batch")
    for name, digest in report["batches_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Execution evidence changed: {name}")
    for seed, digest in report["seed_receipts"].items():
        path = root / seed / "paired_results.json"
        if sha256(path) != digest:
            raise ValueError(f"Paired statistics changed for seed {seed}")
        for name, expected in data.read(path)["tables"].items():
            source = root / str(SEED) / name if name == BASE_TABLE else path.parent / name
            if sha256(source) != expected:
                raise ValueError(f"Paired summary changed: {seed}/{name}")
    main = data.read(root / str(SEED) / "paired_results.json")
    acceptance, collision = acceptance_checks(main["statistics"])
    accepted = all(all(checks.values()) for checks in acceptance.values()) and all(collision.values())
    if (report["acceptance_checks"] != acceptance or report["collision_nonincrease_vs_base"] != collision
            or report["model_accepted"] != accepted):
        raise ValueError("Model acceptance differs from the independent paired outcomes")
    return report


def playback(device):
    step, cohorts = independent.open_seal()
    tables, _ = load_tables(SEED, step, cohorts)
    base, _, repaired = (tables[arm] for arm in repair.ARMS)
    output = independent.ROOT / "playbacks"
    image_dir = research_figure_directory(output)
    output.mkdir(exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    obs = data.Observations("inD", data.WORLD)
    assets = world_assets(obs)
    policies = {arm: conditional.load_policy(device, independent.approved_checkpoint(SEED, step, arm))
                for arm in repair.ARMS}
    clean = base.world_valid_prefix & repaired.world_valid_prefix
    categories = {
        "tail_eliminated_collision": ("tail", clean & base.collision & ~repaired.violation),
        "tail_eliminated_offroad": ("tail", clean & base.offroad & ~base.collision & ~repaired.violation),
        "tail_added_violation": ("tail", clean & ~base.violation & repaired.violation),
        "natural_common_safe": ("natural", clean & ~base.violation & ~repaired.violation),
        "recorded_common_safe": ("recorded", clean & ~base.violation & ~repaired.violation),
    }
    colors = dict(zip(repair.ARMS, (REAL_COLOR, "#757575", GENERATED_COLOR), strict=True))
    titles = dict(zip(repair.ARMS, ("Base", "Natural-Keep-Only", "Tail-Repaired"), strict=True))
    summaries = []
    with np.load(independent.ROOT / "references.npz", allow_pickle=False) as references:
        for name, (kind, select) in categories.items():
            common = base.loc[base.source.eq(kind) & select]
            if common.empty:
                continue
            metric = (repaired.progress_m - base.progress_m).loc[common.index]
            identity = (metric - metric.median()).abs().idxmin()
            rows = cohorts[kind]
            index = next(k for k, row in enumerate(rows) if row["instance_id"] == identity)
            start = index // independent.BATCH * independent.BATCH
            group = rows[start:start + independent.BATCH]
            refs = references[kind][start:start + independent.BATCH] if kind in independent.panels.KINDS else [None] * len(group)
            entries = [independent.entry(obs, kind, row, ref) for row, ref in zip(group, refs, strict=True)]
            worlds = {}
            for arm, policy in policies.items():
                world = rollout(entries, assets, policy, mode=independent.MODE)[index - start]
                saved = tables[arm].loc[identity]
                if ((world.frame, int(world.first_contact_frame[0]), int(world.first_offroad_frame[0]))
                        != (saved.physical_steps, saved.first_contact_frame, saved.first_offroad_frame)):
                    raise ValueError("Playback diverged from the sealed matched batch")
                worlds[titles[arm]] = world
            records = output / f"{name}.csv"
            figure = image_dir / f"{name}.gif"
            frame_table(identity, worlds).to_csv(records, index=False)
            n = render(worlds, figure, case_title=name.replace("_", " ").capitalize(),
                       arm_colors={titles[arm]: value for arm, value in colors.items()})
            summaries.append(dict(example=name, source=kind, instance_id=identity, category_pairs=len(common),
                                  fps=25, frames=n, image=str(figure.relative_to(PROJECT_ROOT)),
                                  image_sha256=sha256(figure), evidence=str(records.relative_to(PROJECT_ROOT)),
                                  evidence_sha256=sha256(records)))
    pd.DataFrame(summaries).to_csv(output / "manifest.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("finish", "playback"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    independent.open_seal()
    with locked(independent.ROOT / f".{args.stage}.lock"):
        if args.stage == "finish":
            report = finish()
            print({key: report[key] for key in ("counts", "main_seed_rollouts", "distinct_rollouts", "fallback_total")})
        else:
            playback(args.device)
