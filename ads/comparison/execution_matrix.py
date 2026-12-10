"""Build the four-topology execution matrix from authoritative experiment receipts."""

import argparse
import json
from pathlib import Path

import pandas as pd

from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT, resolve_artifact_path
from ads.comparison.frozen_safety import LANELET_RUNS
from tools.dataset_paths import ads_directory, evt_directory, world_directory
from ads.comparison import search_comparison

RESULTS = PROJECT_ROOT / "results"
COMPARISON = RESULTS / "ads/dataset_comparison"


def read(path):
    return json.loads(path.read_text())


def location(path):
    return str(path.relative_to(PROJECT_ROOT))


def search_deltas(values, counts, roots, concentration, one_m_suffix):
    metrics = ("0.25", "0.5", "1", "2", "4")
    return {"adaptive_minus_uniform_cases": values[counts], "adaptive_minus_uniform_roots": values[roots],
            "adaptive_minus_uniform_max_root_share_pp": 100. * values[concentration],
            **{f"adaptive_minus_uniform_cover_{meters}m": values[
                f"cover_{meters if meters in metrics[:2] else meters + one_m_suffix}m"] for meters in metrics}}


def highd():
    physical = world_directory("highD") / "bridge/test_report.json"
    data = read(physical)
    outcomes = pd.read_csv(COMPARISON / "paired_safety.csv").query("dataset == 'highD'")
    modes = sorted(outcomes.deployment.unique())
    return {"planner": "Diffusion Planner; CaRL", "independent_deployments": "; ".join(modes), "test_recordings": len(data["recordings"]),
            "world_test_windows": data["unique_scenes"], "world_stage": data["status"],
            "search_budget_unit": "matched wall-clock fee", "search_repetitions": 3,
            "development_stage": "frozen archive", "independent_stage": "evaluated in frozen archive",
            "independent_tail_pairs": int(outcomes.loc[outcomes.panel.eq("tail_generated"), "n"].iloc[0]),
            "independent_natural_pairs": int(outcomes.loc[outcomes.panel.eq("natural_generated"), "n"].iloc[0]),
            "world_evidence": location(physical),
            "search_evidence": "results/ads/highD/failure_search/README.md",
            "policy_evidence": "results/ads/highD/evaluation/paired_effects.csv"}


def roundabout():
    traffic = RESULTS / "hierarchical_world_model/rounD"
    policy = RESULTS / "ads/rounD/flow_planner"
    slots = read(evt_directory("rounD") / "comparison/evt_qualification.json")
    background = read(traffic / "qualification/qualification_result.json")["per_population"]
    world_path = traffic / "world_evaluation/world_result.json"
    world = read(world_path)
    search_path = policy / "search/observed_routes/search_gate.json"
    search = read(search_path)
    pooled = pd.read_csv(search_path.with_name("pooled_deduplicated_summary.csv"))
    pooled = pooled.loc[pooled.method.eq("equal_cost_adaptive")].set_index("endpoint")
    collisions = int(pooled.at["collision", "deduplicated_outputs"])
    if collisions != search["pooled_distinct_collision_witnesses"]:
        raise ValueError("rounD pooled collision tally differs from the search gate")
    final_path = policy / "independent/independent_result.json"
    final = read(final_path)
    return {"planner": "Flow Planner + native LQR", "retained_source_tail_windows": slots["retained_tail"],
            "qualified_tail_background": background["tail"]["qualified_replayed"],
            "qualified_natural_background": background["natural"]["qualified_replayed"], "test_recordings": 4,
            **{f"selected_{kind}_valid_background_fraction": values["world_valid_prefix"]
               for kind, values in background.items()},
            "world_stage": world["status"], "world_test_windows": world["paired_factual"]["windows"],
            "reference_only_ade_m": world["paired_factual"]["ade_observed_m"]["always_reference"],
            "selective_handover_ade_m": world["paired_factual"]["ade_observed_m"]["selective_handover"],
            "autonomous_only_ade_m": world["paired_factual"]["ade_observed_m"]["always_autonomous"],
            "search_stage": search["status"], "search_repetitions": 3, "search_budget_unit": "25 Hz physical steps",
            "search_budget_per_arm": 450000,
            "pooled_unique_verified_search_cases": int(pooled.at["all", "deduplicated_outputs"]),
            "pooled_unique_verified_collision_cases": collisions,
            "development_stage": "admitted", "independent_stage": f"evaluated, {final['status']}",
            "independent_tail_pairs": final["pair_counts"]["tail"], "independent_natural_pairs": final["pair_counts"]["natural"],
            "independent_recorded_pairs": final["pair_counts"]["recorded"],
            **search_deltas(search["collision_mean_differences"], "deduplicated_outputs", "roots", "maximum_root_fraction", ""),
            "world_evidence": location(world_path), "search_evidence": location(search_path),
            "policy_evidence": location(final_path)}


def lanelet(dataset):
    traffic = world_directory(dataset)
    slots = read(traffic / "slots/coverage.json")
    world_path = traffic / "world_assets/frozen.json"
    world = read(world_path)
    test_path = resolve_artifact_path(world["test_report_path"], base=PROJECT_ROOT)
    factual = read(test_path)
    intake = {Path(path).stem: read(resolve_artifact_path(path, base=PROJECT_ROOT))
              for path in world["qualification_sha256"]}
    split = read(traffic / "recording_split.json")["counts"]
    result = {
        **{f"{name}_recordings": count for name, count in split.items()},
        "retained_source_tail_windows": slots["tail_risk_and_peak_retained"],
        **{f"qualified_{kind}_background": intake[kind]["selected"] for kind in ("tail", "natural")},
        **{f"selected_{kind}_valid_background_fraction": intake[kind]["world_valid_prefix_selected"]
           for kind in ("tail", "natural")},
        "world_stage": world["status"], "world_test_windows": factual["factual_windows"],
        **{f"{mode}_ade_m": factual["factual_by_mode"][mode]["background_ade_m"]
           for mode in ("always_reference", "selective_handover", "always_autonomous")},
        "world_evidence": location(test_path),
    }
    if dataset == "inD":
        return {**result, **ind_vector(sha256(world_path))}

    policy = ads_directory(dataset, LANELET_RUNS[dataset][0])
    admission = policy / "base_admission/base_decision.json"
    independent = policy / "independent"
    final = independent / "acceptance.json"
    accepted = read(final)["model_acceptance"] == "accepted_on_primary_composite_violation"
    search = policy / "search/base_budget_review.json"
    receipt = read(search)
    budgets = [read(path)["charged_physical_steps"] for path in sorted(search.parent.glob("adaptive_*/report_450000.json"))]
    budget, = set(budgets)
    report = read(independent / "paired_results.json")
    return dict(
        result, planner="CaRL", base_adaptation_updates=read(admission)["selected_update"],
        base_admission_evidence=location(admission), search_stage="verified", search_repetitions=len(budgets),
        search_budget_unit="25 Hz physical steps", search_budget_per_arm=budget,
        pooled_unique_verified_search_cases=receipt["unique_cases"],
        pooled_unique_verified_collision_cases=receipt["unique_collision_cases"],
        development_stage=read(policy / "repair/development/decision.json")["decision"],
        independent_stage="evaluated, pass" if accepted else "evaluated, fail",
        **{f"independent_{name}_pairs": count for name, count in report["counts"].items()},
        search_evidence=location(search), policy_evidence=location(final))


def ind_vector(world_digest):
    from ads.vector_planner.inD import development, search

    admission = search.BASE
    decision = read(admission)
    report_path = admission.parent / "revalidation/admission.json"
    report = read(report_path)
    search.frozen_base()
    if report["world_sha256"] != world_digest or report["val_windows"] != decision["val_windows"]:
        raise ValueError("The inD VectorPlanner admission differs from its frozen inputs")
    for name, digest in report["tables_sha256"].items():
        if sha256(report_path.parent / name) != digest:
            raise ValueError(f"Changed VectorPlanner Val evidence: {name}")
    search_path = search.ROOT / "verification.json"
    acquisition = read(search_path)
    if acquisition["base_decision_sha256"] != sha256(admission) or acquisition["world_sha256"] != world_digest:
        raise ValueError("The inD search used a different Base or world")
    final_stage, cohorts = "not_sealed", dict(tail=0, natural=0, recorded=0)
    release_path = development.OUTPUT / "release.json"
    release = development.verify_release() if release_path.is_file() else None
    evidence = release_path if release is not None else admission
    final = development.EVALUATION / "completion.json"
    seal = development.EVALUATION / "seal.json"
    if final.is_file():
        if release is None:
            raise ValueError("Independent VectorPlanner results require a frozen development decision")
        from ads.vector_planner.inD.independent_report import verify_completion

        independent = verify_completion()
        cohorts = independent["counts"]
        final_stage, evidence = ("accepted" if independent["model_accepted"] else "evaluated"), final
    elif seal.is_file():
        from ads.vector_planner.inD.independent import open_seal

        _, sealed = open_seal()
        cohorts = {cohort: len(rows) for cohort, rows in sealed.items()}
        final_stage, evidence = "sealed", seal
    return dict(
        planner="VectorPlanner", base_adaptation_updates=decision["selected_update"],
        base_admission_evidence=location(admission), development_stage=release["status"] if release else "not_run",
        search_stage="verified", independent_stage=final_stage,
        search_repetitions=len({row["repetition"] for row in acquisition["reports"]}),
        search_budget_unit="25 Hz physical steps", search_budget_per_arm=acquisition["per_repeat_budget"],
        pooled_unique_verified_search_cases=acquisition["distinct_cases"],
        pooled_unique_verified_collision_cases=acquisition["distinct_collisions"],
        independent_tail_pairs=cohorts["tail"], independent_natural_pairs=cohorts["natural"],
        independent_recorded_pairs=cohorts["recorded"],
        search_evidence=location(search_path), policy_evidence=location(evidence))


def main():
    search = search_comparison.main()
    columns = ["dataset", "topology", "total_recordings", "total_windows", "population_tail_windows", "mean_absolute_error"]
    calibration = pd.read_csv(RESULTS / "evt/dataset_comparison/calibration.csv")[columns].drop_duplicates().set_index("dataset")
    if not calibration.index.is_unique:
        raise ValueError("Expected one overall risk calibration scope per domain")
    rows = []
    for dataset, record in (("highD", highd()), ("exiD", lanelet("exiD")), ("rounD", roundabout()),
                            ("inD", lanelet("inD"))):
        metrics = calibration.loc[dataset].to_dict()
        percentage_points = 100. * metrics.pop("mean_absolute_error")
        matched = search.loc[search.dataset.eq(dataset)]
        reps = matched.groupby(["ads", "repetition"]).arm.nunique()
        comparison = {
            "complete_paired_search_repetitions": int(reps.eq(2).sum()),
            "search_comparison_evidence": location(search_comparison.OUTPUT),
            "search_comparison_planner": "; ".join(sorted(matched.ads.unique())),
        }
        if dataset != "highD" and reps.eq(2).all():
            metrics_to_compare = ["verified_cases", "collision_cases", "scene_roots", "maximum_root_share",
                                  *search_comparison.COVERAGE.values()]
            arms = matched.set_index(["repetition", "arm"])[metrics_to_compare].unstack("arm")
            comparison.update({
                f"matched_adaptive_minus_uniform_{metric}": (
                    arms[metric]["adaptive"] - arms[metric]["uniform"]
                ).mean() for metric in metrics_to_compare
            })
        rows.append({"dataset": dataset, **metrics, "heldout_evt_mae_pp": percentage_points, **record, **comparison})
    output = COMPARISON / "execution_matrix.csv"
    pd.DataFrame(rows).to_csv(output, index=False, float_format="%.8g")
    print(output)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
