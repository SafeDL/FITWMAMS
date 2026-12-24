"""Build the four-topology execution matrix from authoritative experiment receipts."""

from math import isclose
from pathlib import Path

import pandas as pd

from ads.comparison import search_comparison
from ads.comparison.frozen_safety import LANELET_RUNS, verify_hash
from hierarchical_world_model.comparison.plot_topology_evidence import MODES, factual_metrics
from hierarchical_world_model.src.stochastic_drivers.raw_data import recording_splits
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT, read_artifact_json, resolve_artifact_path
from tools.dataset_paths import ads_directory, evt_directory, world_directory

RESULTS = PROJECT_ROOT / "results"
COMPARISON = RESULTS / "ads/dataset_comparison"


def location(path):
    return str(path.relative_to(PROJECT_ROOT))


def recording_counts(dataset, splits):
    ids = [int(ident) for name in ("train", "val", "test") for ident in splits[name]]
    if len(set(ids)) != len(ids) or not all(splits[name] for name in ("train", "val", "test")):
        raise ValueError(f"Overlapping or empty recording split for {dataset}")
    return {f"{name}_recordings": len(splits[name]) for name in ("train", "val", "test")}


def highd():
    physical = world_directory("highD") / "bridge/test_report.json"
    data = read_artifact_json(physical)
    splits = recording_splits()
    if sorted(splits["test"]) != sorted(data["recordings"]):
        raise ValueError("highD bridge and training splits disagree on held-out recordings")
    return {
        "planner": "Diffusion Planner; CaRL",
        **recording_counts("highD", splits),
        "world_test_windows": data["unique_scenes"],
        "world_stage": data["status"],
        "search_budget_unit": "matched wall-clock fee",
        "search_repetitions": 3,
        "development_stage": "frozen archive",
        "independent_stage": "evaluated in frozen archive",
        "world_evidence": location(physical),
        "search_evidence": "results/ads/highD/failure_search/README.md",
        "policy_evidence": "results/ads/highD/evaluation/paired_effects.csv",
    }


def roundabout():
    traffic = RESULTS / "hierarchical_world_model/rounD"
    policy = RESULTS / "ads/rounD/flow_planner"
    slots = read_artifact_json(evt_directory("rounD") / "comparison/evt_qualification.json")
    background = read_artifact_json(traffic / "qualification/qualification_result.json")["per_population"]
    world_path = traffic / "world_evaluation/world_result.json"
    world = read_artifact_json(world_path)
    search_path = policy / "search/observed_routes/search_gate.json"
    search = read_artifact_json(search_path)
    pooled_path = search_path.with_name("pooled_deduplicated_summary.csv")
    verify_hash(pooled_path, search["evidence_sha256"][pooled_path.name])
    pooled = pd.read_csv(pooled_path)
    pooled = pooled.loc[pooled.method.eq("equal_cost_adaptive")].set_index("endpoint")
    collisions = int(pooled.at["collision", "deduplicated_outputs"])
    if collisions != search["pooled_distinct_collision_witnesses"]:
        raise ValueError("rounD pooled collision tally differs from the search gate")
    final_path = policy / "independent/independent_result.json"
    final = read_artifact_json(final_path)
    return {
        "planner": "Flow Planner + native LQR",
        "retained_source_tail_windows": slots["retained_tail"],
        "qualified_tail_background": background["tail"]["qualified_replayed"],
        "qualified_natural_background": background["natural"]["qualified_replayed"],
        **recording_counts("rounD", read_artifact_json(evt_directory("rounD") / "recording_split.json")["splits"]),
        **{
            f"selected_{kind}_valid_background_fraction": values["world_valid_prefix"]
            for kind, values in background.items()
        },
        "world_stage": world["status"],
        "world_test_windows": world["paired_factual"]["windows"],
        "search_stage": search["status"],
        "search_repetitions": 3,
        "search_budget_unit": "25 Hz physical steps",
        "search_budget_per_arm": 450000,
        "pooled_unique_verified_search_cases": int(pooled.at["all", "deduplicated_outputs"]),
        "pooled_unique_verified_collision_cases": collisions,
        "development_stage": "admitted",
        "independent_stage": f"evaluated, {final['status']}",
        "independent_tail_pairs": final["pair_counts"]["tail"],
        "independent_natural_pairs": final["pair_counts"]["natural"],
        "independent_recorded_pairs": final["pair_counts"]["recorded"],
        "world_evidence": location(world_path),
        "search_evidence": location(search_path),
        "policy_evidence": location(final_path),
    }


def lanelet(dataset):
    traffic = world_directory(dataset)
    slots = read_artifact_json(traffic / "slots/coverage.json")
    world_path = traffic / "world_assets/frozen.json"
    world = read_artifact_json(world_path)
    test_path = resolve_artifact_path(world["test_report_path"], base=PROJECT_ROOT)
    factual = read_artifact_json(test_path)
    intake = {
        Path(path).stem: read_artifact_json(resolve_artifact_path(path, base=PROJECT_ROOT))
        for path in world["qualification_sha256"]
    }
    split = read_artifact_json(traffic / "recording_split.json")
    ids = {
        name: [key for key, row in split["recordings"].items() if row["split"] == name]
        for name in ("train", "val", "test")
    }
    if {name: len(rows) for name, rows in ids.items()} != split["counts"]:
        raise ValueError(f"{dataset} recording counts disagree with the roster")
    result = {
        **recording_counts(dataset, ids),
        "retained_source_tail_windows": slots["tail_risk_and_peak_retained"],
        **{f"qualified_{kind}_background": intake[kind]["selected"] for kind in ("tail", "natural")},
        **{
            f"selected_{kind}_valid_background_fraction": intake[kind]["world_valid_prefix_selected"]
            for kind in ("tail", "natural")
        },
        "world_stage": world["status"],
        "world_test_windows": factual["factual_windows"],
        "world_evidence": location(test_path),
    }
    if dataset == "inD":
        return {**result, **ind_vector(sha256(world_path))}

    policy = ads_directory(dataset, LANELET_RUNS[dataset][0])
    admission = policy / "base_admission/base_decision.json"
    independent = policy / "independent"
    final = independent / "acceptance.json"
    accepted = read_artifact_json(final)["model_acceptance"] == "accepted_on_primary_composite_violation"
    search = policy / "search/base_budget_review.json"
    receipt = read_artifact_json(search)
    budgets = [
        read_artifact_json(path)["charged_physical_steps"]
        for path in sorted(search.parent.glob("adaptive_*/report_450000.json"))
    ]
    (budget,) = set(budgets)
    report = read_artifact_json(independent / "paired_results.json")
    return dict(
        result,
        planner="CaRL",
        base_adaptation_updates=read_artifact_json(admission)["selected_update"],
        base_admission_evidence=location(admission),
        search_stage="verified",
        search_repetitions=len(budgets),
        search_budget_unit="25 Hz physical steps",
        search_budget_per_arm=budget,
        pooled_unique_verified_search_cases=receipt["unique_cases"],
        pooled_unique_verified_collision_cases=receipt["unique_collision_cases"],
        development_stage=read_artifact_json(policy / "repair/development/decision.json")["decision"],
        independent_stage="evaluated, pass" if accepted else "evaluated, fail",
        **{f"independent_{name}_pairs": count for name, count in report["counts"].items()},
        search_evidence=location(search),
        policy_evidence=location(final),
    )


def ind_vector(world_digest):
    from ads.vector_planner.inD import development, search

    admission = search.BASE
    decision = read_artifact_json(admission)
    report_path = admission.parent / "revalidation/admission.json"
    report = read_artifact_json(report_path)
    search.frozen_base()
    if report["world_sha256"] != world_digest or report["val_windows"] != decision["val_windows"]:
        raise ValueError("The inD VectorPlanner admission differs from its frozen inputs")
    for name, digest in report["tables_sha256"].items():
        if sha256(report_path.parent / name) != digest:
            raise ValueError(f"Changed VectorPlanner Val evidence: {name}")
    search_path = search.ROOT / "verification.json"
    acquisition = read_artifact_json(search_path)
    if (
        acquisition["base_decision_sha256"] != sha256(admission)
        or acquisition["world_sha256"] != world_digest
    ):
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
        planner="VectorPlanner",
        base_adaptation_updates=decision["selected_update"],
        base_admission_evidence=location(admission),
        development_stage=release["status"] if release else "not_run",
        search_stage="verified",
        independent_stage=final_stage,
        search_repetitions=len({row["repetition"] for row in acquisition["reports"]}),
        search_budget_unit="25 Hz physical steps",
        search_budget_per_arm=acquisition["per_repeat_budget"],
        pooled_unique_verified_search_cases=acquisition["distinct_cases"],
        pooled_unique_verified_collision_cases=acquisition["distinct_collisions"],
        independent_tail_pairs=cohorts["tail"],
        independent_natural_pairs=cohorts["natural"],
        independent_recorded_pairs=cohorts["recorded"],
        search_evidence=location(search_path),
        policy_evidence=location(evidence),
    )


def risk_calibration(data):
    """Check all five held-out exceedance rates before reporting a domain mean."""
    expected = {0.02, 0.01, 0.005, 0.002, 0.001}
    for dataset, rows in data.groupby("dataset"):
        if len(rows) != len(expected) or set(rows.target_rate) != expected:
            raise ValueError(f"Incomplete or repeated EVT targets for {dataset}")
        rates = rows.exceedances / rows.test_windows
        errors = (rates - rows.target_rate).abs()
        if (
            not rates.between(0, 1).all()
            or not (rates - rows.observed_rate).abs().lt(1e-12).all()
            or not (errors - rows.absolute_error).abs().lt(1e-12).all()
            or not (errors.mean() - rows.mean_absolute_error).abs().lt(1e-12).all()
        ):
            raise ValueError(f"EVT rates or mean error disagree with counts for {dataset}")
    columns = [
        "dataset",
        "topology",
        "total_recordings",
        "test_recordings",
        "total_windows",
        "population_tail_windows",
        "mean_absolute_error",
    ]
    return data[columns].drop_duplicates().set_index("dataset", verify_integrity=True)


def main():
    search = search_comparison.main()
    calibration = risk_calibration(pd.read_csv(RESULTS / "evt/dataset_comparison/calibration.csv"))
    screening = pd.read_csv(RESULTS / "evt/dataset_comparison/selection.csv").set_index(
        "dataset", verify_integrity=True
    )
    safety = pd.read_csv(COMPARISON / "paired_safety.csv")
    factual = factual_metrics()
    rows = []
    for dataset, record in (
        ("highD", highd()),
        ("exiD", lanelet("exiD")),
        ("rounD", roundabout()),
        ("inD", lanelet("inD")),
    ):
        metrics = calibration.loc[dataset].to_dict()
        total = sum(record[f"{name}_recordings"] for name in ("train", "val", "test"))
        if total != metrics["total_recordings"] or record["test_recordings"] != metrics.pop(
            "test_recordings"
        ):
            raise ValueError(f"EVT and world recording counts disagree for {dataset}")
        metrics["heldout_evt_mae_pp"] = 100.0 * metrics.pop("mean_absolute_error")
        rule = screening.loc[dataset]
        if (
            rule.n != metrics["total_windows"]
            or not isclose(rule.original_test_mae_pp, metrics["heldout_evt_mae_pp"], abs_tol=1e-7)
            or rule.cv_loss > rule.original_cv_loss
            or rule.cv_mae_pp > rule.original_cv_mae_pp
        ):
            raise ValueError(f"Screening selection and the original EVT evidence disagree for {dataset}")
        metrics.update(
            screening_evt_family=rule.family,
            screening_site_weight=rule.site_weight,
            screening_heldout_evt_mae_pp=rule.test_mae_pp,
            screening_evt_parameters=location(evt_directory(dataset) / "refit_parameters.csv"),
        )
        ade = factual.loc[factual.dataset.eq(dataset)].set_index("mode", verify_integrity=True)
        (metrics["ade_windows"],) = ade.windows.unique()
        (metrics["ade_evidence"],) = ade.source.unique()
        metrics.update({f"{mode}_ade_m": ade.at[mode, "ade_m"] for mode in MODES})
        outcomes = safety.loc[safety.dataset.eq(dataset)]
        metrics["independent_deployments"] = "; ".join(sorted(outcomes.deployment.unique()))
        for cohort in ("tail", "natural", "recorded"):
            if dataset == "highD" and cohort == "recorded":
                continue
            panel = cohort if cohort == "recorded" else cohort + "_generated"
            counts = outcomes.loc[outcomes.panel.eq(panel), "n"].unique()
            key = f"independent_{cohort}_pairs"
            if len(counts) != 1 or record.get(key, counts[0]) != counts[0]:
                raise ValueError(f"Inconsistent pair counts for {dataset} {panel}")
            record[key] = int(counts[0])
        matched = search.loc[search.dataset.eq(dataset)]
        comparison = {
            "complete_paired_search_repetitions": matched.groupby(["ads", "repetition"]).ngroups,
            "search_comparison_evidence": location(search_comparison.OUTPUT),
            "search_comparison_planner": "; ".join(sorted(matched.ads.unique())),
            "coverage_scope": matched.coverage_scope.unique().item(),
        }
        # The two highD planners have different time budgets and remain separate in the source table.
        if matched.ads.nunique() == 1:
            metrics_to_compare = [
                "verified_cases",
                "collision_cases",
                "scene_roots",
                "maximum_root_share",
                *search_comparison.COVERAGE.values(),
            ]
            arms = matched.set_index(["repetition", "arm"])[metrics_to_compare].unstack("arm")
            difference = arms.xs("adaptive", axis=1, level="arm") - arms.xs("uniform", axis=1, level="arm")
            comparison.update(difference.mean().add_prefix("matched_adaptive_minus_uniform_").to_dict())
        rows.append({"dataset": dataset, **metrics, **record, **comparison})
    output = COMPARISON / "execution_matrix.csv"
    pending = output.with_suffix(".pending")
    pd.DataFrame(rows).to_csv(pending, index=False, float_format="%.8g")
    pending.replace(output)
    print(output)


if __name__ == "__main__":
    main()
