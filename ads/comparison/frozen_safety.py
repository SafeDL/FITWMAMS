"""Recompute the available frozen independent safety comparisons."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ads.common.cross_domain_admission import ARMS, exact_align
from ads.common.instances import file_hash
from ads.common.reporting import cluster_difference_ci
from ads.failure_search.paired_statistics import binary_summary
from hierarchical_world_model.src.evaluation.frozen_assets import (
    WORLD_CONFIG,
    WORLD_SELECTION,
    verify_frozen_assets,
)
from process_dataset.shared.recording_split import SEED
from tools.artifact_paths import (
    PROJECT_ROOT,
    read_artifact_json,
    relocated_source_digest,
    resolve_artifact_path,
)
from tools.dataset_paths import ads_directory

DIRECTORY = PROJECT_ROOT / "results/ads/dataset_comparison"
FROZEN_INPUTS = {
    "inD": (
        "results/hierarchical_world_model/inD/world_assets/frozen.json",
        "results/hierarchical_world_model/inD/world_assets/causal_response_frozen.json",
        "results/ads/inD/vector_planner/base_admission/base_decision.json",
        "results/ads/inD/vector_planner/search/verification.json",
        "results/ads/inD/vector_planner/repair/development/release.json",
        "results/ads/inD/vector_planner/evaluation/seal.json",
        "results/ads/inD/vector_planner/evaluation/completion.json",
        "results/ads/inD/vector_planner/evaluation/paired_by_seed.csv",
    ),
    "highD": (
        "results/ads/highD/evaluation/paired_effects.csv",
        "results/ads/highD/carl/repair/independent/freeze.json",
        "results/ads/highD/carl/repair/independent/report.json",
        "results/ads/highD/diffusion_planner/repair/independent/freeze.json",
        "results/ads/highD/diffusion_planner/repair/independent/report.json",
    ),
    "rounD": (
        "results/evt/rounD/comparison/evt_qualification.json",
        "results/evt/rounD/comparison/evt_result.json",
        "results/hierarchical_world_model/rounD/qualification/qualification_result.json",
        "results/hierarchical_world_model/rounD/world_evaluation/world_result.json",
        "results/hierarchical_world_model/rounD/world_assets/frozen.json",
        "results/hierarchical_world_model/rounD/world_assets/interaction_frozen.json",
        "results/hierarchical_world_model/rounD/world_assets/causal_response_frozen.json",
        "results/hierarchical_world_model/rounD/gate_a/deployment.json",
        "results/ads/rounD/flow_planner/audit/audit_gate.json",
        "results/ads/rounD/flow_planner/witness_gate_observed_routes/witness_gate.json",
        "results/ads/rounD/flow_planner/search/observed_routes/search_gate.json",
        "results/ads/rounD/flow_planner/repair/observed_routes/joint_sequence_refit/development_gate.json",
        "results/ads/rounD/flow_planner/repair/observed_routes/joint_sequence_refit/training_protocol.json",
        "results/ads/rounD/flow_planner/repair/observed_routes/joint_sequence_refit/weights.json",
        "results/ads/rounD/flow_planner/repair/observed_routes/conditional_repair/weights.json",
        "results/ads/rounD/flow_planner/independent/independent_protocol.json",
        "results/ads/rounD/flow_planner/independent/excluded_identities.json",
        "results/ads/rounD/flow_planner/independent/execution_protocol.json",
        "results/ads/rounD/flow_planner/independent/sealed_panels.json",
        "results/ads/rounD/flow_planner/independent/independent_result.json",
    ),
    "exiD": (
        "results/hierarchical_world_model/exiD/world_assets/frozen.json",
        "results/hierarchical_world_model/exiD/world_assets/causal_response_frozen.json",
        "results/ads/exiD/carl/independent/completion_audit.json",
        "results/ads/exiD/carl/independent/acceptance.json",
        "results/ads/exiD/carl/independent/paired_results.json",
        "results/ads/exiD/carl/independent/sealed_panel.json",
        "results/ads/exiD/carl/independent/sealed_references.json",
        "results/ads/exiD/carl/repair/development/frozen_weights.json",
        "results/ads/exiD/carl/repair/development/decision.json",
        "results/ads/exiD/carl/repair/historical_exclusions.json",
        "results/ads/exiD/carl/base_admission/base_decision.json",
        "results/ads/exiD/carl/search/base_budget_review.json",
    ),
}


def verify_hash(path, expected):
    if Path(path).suffix == ".py":
        expected = relocated_source_digest(path, expected)
    if file_hash(path) != expected:
        raise ValueError(f"Frozen artifact changed: {path}")


def verify_highd_assets(freeze):
    for component in freeze.get("world", {}).get("files", []):
        path = resolve_artifact_path(component["path"])
        if path in (PROJECT_ROOT / WORLD_CONFIG, PROJECT_ROOT / WORLD_SELECTION):
            verify_frozen_assets({path: component["sha256"]})
        else:
            verify_hash(path, component["sha256"])
    for deployment in freeze["models"].values():
        path = resolve_artifact_path(deployment["path"])
        verify_hash(path, deployment["sha256"])
        if path.suffix == ".json":
            spec = read_artifact_json(path)
            for component in spec.values():
                if isinstance(component, dict) and {"path", "sha256"} <= component.keys():
                    verify_hash(resolve_artifact_path(component["path"]), component["sha256"])


def round_evidence():
    from ads.flow_planner.rounD import (
        development_assessment,
        independent_artifacts,
        independent_evaluate,
    )
    from ads.flow_planner.rounD.gate_a_panel import load_panel
    from ads.flow_planner.rounD.joint_sequence_refit import BATCHES
    from ads.flow_planner.rounD.joint_sequence_refit import (
        PROTOCOL as TRAINING_PROTOCOL,
    )
    from ads.flow_planner.rounD.root_pool import deployment
    from ads.flow_planner.rounD.search_gate import verify as verify_search
    from ads.flow_planner.rounD.search_roots import verify_gates

    deployment()
    load_panel()
    verify_gates()
    verify_search()
    development_assessment.verify()
    verify_hash(BATCHES, read_artifact_json(TRAINING_PROTOCOL)["batches_sha256"])
    cases = independent_evaluate.execution()
    tables = independent_evaluate.tables(cases)
    result, _ = independent_artifacts.verify(cases, tables)
    return independent_evaluate, tables, result


LANELET_RUNS = {
    "exiD": ("carl", "carl", "Pure-Weight Tail-Repaired", 23703),
}


def lanelet_evidence(domain):
    if domain != "exiD":
        raise ValueError("Individual frozen Lanelet2 outcomes are available for exiD")
    from ads.carl.exiD.independent_evaluation import open_seal

    run, _, candidate, recorded_count = LANELET_RUNS[domain]
    root = ads_directory(domain, run)
    independent = root / "independent"
    report_path = independent / "paired_results.json"
    audit_path = independent / "completion_audit.json"
    acceptance = read_artifact_json(independent / "acceptance.json")
    verify_hash(audit_path, acceptance["completion_audit_sha256"])
    verify_hash(report_path, acceptance["paired_results_sha256"])
    audit = read_artifact_json(audit_path)
    for name, digest in audit["evidence_sha256"].items():
        verify_hash(independent / name, digest)
    if not audit["accepted_execution"] or audit["executed_policy_windows"] != 3 * (10000 + recorded_count):
        raise ValueError("Incomplete exiD execution audit")
    open_seal(root, "repair")
    verdict = acceptance["model_acceptance"] == "accepted_on_primary_composite_violation"
    if audit["official_fallbacks"] != 0:
        raise ValueError(f"Frozen {domain} audit reports software fallbacks")
    report = read_artifact_json(report_path)
    tables = panel_tables(independent, report, candidate, recorded_count)
    return report, tables, verdict


def panel_tables(independent, report, candidate, recorded_count):
    expected_counts = {"tail": 5000, "natural": 5000, "recorded": recorded_count}
    if report["counts"] != expected_counts:
        raise ValueError(f"Incomplete frozen panel at {independent}")
    names = ("Base", "Natural-Keep-Only", candidate)
    if set(report["tables"]) != set(names):
        raise ValueError(f"Unexpected frozen arms at {independent}")
    tables = {}
    for name, common in zip(names, ARMS, strict=True):
        path = independent / (name + ".csv")
        verify_hash(path, report["tables"][name])
        table = pd.read_csv(path, low_memory=False)
        if (
            table.source.value_counts().to_dict() != expected_counts
            or not table.official_fallbacks.eq(0).all()
        ):
            raise ValueError(f"Incomplete or invalid frozen outcomes at {path}")
        tables[common] = table
    return tables


ENDPOINTS = {"violation": "collision_or_offroad", "collision": "collision", "offroad": "offroad"}


def paired_endpoints(baseline, candidate, cohort, published=None):
    if cohort == "recorded" and not baseline.recording_id.equals(candidate.recording_id):
        raise ValueError("Recorded outcomes do not pair within recordings")
    for endpoint, metric in ENDPOINTS.items():
        outcome = binary_summary(baseline[endpoint], candidate[endpoint])
        if published is not None and any(
            outcome[key] != published[endpoint][key] for key in ("before", "after", "repaired", "added")
        ):
            raise ValueError(f"Frozen endpoint disagrees with paired rows: {cohort} {endpoint}")
        low, high = outcome["confidence_interval"]
        p = outcome["mcnemar_exact_two_sided_p"]
        method = "paired_discordance_exact_binomial_bonferroni"
        if cohort == "recorded":
            delta = candidate[endpoint].astype(int) - baseline[endpoint].astype(int)
            (low, high), _ = cluster_difference_ci(delta, candidate.recording_id)
            p, method = None, "paired_recording_cluster_bootstrap"
        yield dict(
            panel=cohort if cohort == "recorded" else cohort + "_generated",
            metric=metric,
            n=len(candidate),
            before=outcome["before"],
            after=outcome["after"],
            eliminated=outcome["repaired"],
            added=outcome["added"],
            difference_pp=100 * outcome["difference_after_minus_before"],
            ci95_low_pp=100 * low,
            ci95_high_pp=100 * high,
            mcnemar_exact_two_sided_p=p,
            interval_method=method,
        )


def lanelet_rows(domain, algorithm, candidate_name, report, tables):
    for cohort in ("tail", "natural", "recorded"):
        base, keep, candidate = exact_align(tables, cohort)
        for arm, baseline in zip(("Base", "Natural-Keep-Only"), (base, keep), strict=True):
            published = report["statistics"][cohort][arm]["endpoints"]
            for row in paired_endpoints(baseline, candidate, cohort, published):
                yield dict(
                    dataset=domain,
                    ads=algorithm,
                    deployment="pure_weight",
                    reference=arm,
                    training_subset="verified_reached_suffixes",
                    candidate=candidate_name,
                    **row,
                )


def highd_effects():
    from ads.comparison.highD import repair_consistency, shield_attribution

    with TemporaryDirectory() as temp:
        repair_consistency.main(Path(temp))
        for table in ("paired_effects.csv", "across_subsets.csv"):
            verify_hash(Path(temp) / table, file_hash(repair_consistency.OUTPUT / table))
    with TemporaryDirectory() as temp:
        shield_attribution.summarize(Path(temp))
        for path in Path(temp).glob("*.csv"):
            verify_hash(path, file_hash(shield_attribution.OUTPUT / path.name))
        effects = pd.read_csv(Path(temp) / "shield_attribution.csv")
    return effects.loc[effects.deployment.isin(("pure_weight", "shield_only", "combined"))]


def vector_ind_rows(root, report):
    from ads.vector_planner.inD import independent, repair

    folder = root / str(report["main_seed"])
    published = read_artifact_json(folder / "paired_results.json")
    for name, digest in published["tables"].items():
        verify_hash(folder / name, digest)
    tables = {
        common: pd.read_csv(folder / f"{arm}.csv", low_memory=False)
        for common, arm in zip(ARMS, repair.ARMS, strict=True)
    }
    for table in tables.values():
        if (
            table.source.value_counts().to_dict() != independent.SIZES
            or not table.fallback.eq(0).all()
            or not table.violation.equals(table.collision | table.offroad)
        ):
            raise ValueError("Published VectorPlanner outcomes disagree with the frozen cohort")
    rows = list(lanelet_rows("inD", "vector_planner", ARMS[-1], published, tables))
    for row in rows:
        row["training_subset"] = "verified_causal_execution"
        if row["panel"] == "recorded":
            endpoint = {"collision_or_offroad": "violation", "collision": "collision", "offroad": "offroad"}
            stats = published["statistics"]["recorded"][row["reference"]]["endpoints"][
                endpoint[row["metric"]]
            ]
            row["mcnemar_exact_two_sided_p"] = stats["mcnemar_exact_two_sided_p"]
            row["window_ci95_low_pp"], row["window_ci95_high_pp"] = 100 * np.asarray(
                stats["confidence_interval"]
            )
            row["history_source"] = "measured"
    return rows


def verify_inputs(freeze):
    if freeze["seed"] != SEED or set(freeze) != {*FROZEN_INPUTS, "seed"}:
        raise ValueError("Unexpected domains or primary seed in the frozen comparison")
    for domain, required in FROZEN_INPUTS.items():
        missing = set(required).difference(freeze[domain])
        if missing:
            raise ValueError(f"Missing frozen inputs for {domain}: {sorted(missing)}")
        for name, digest in freeze[domain].items():
            path = resolve_artifact_path(name, base=PROJECT_ROOT)
            verify_hash(path, digest)
            if domain == "highD" and path.name == "freeze.json":
                verify_highd_assets(read_artifact_json(path))


def main(output=None):
    from ads.flow_planner.rounD import measured_history_evidence as measured
    from ads.vector_planner.inD import independent, independent_report

    archive = DIRECTORY / "paired_safety.csv"
    if output is not None and output.resolve() == archive.resolve():
        raise ValueError("Choose an output path outside the published archive")
    verify_inputs(read_artifact_json(DIRECTORY / "method_freeze.json"))
    effects = highd_effects()
    evaluation, round_tables, result = round_evidence()
    receipt = read_artifact_json(measured.RECEIPT)
    verify_hash(evaluation.PROTOCOL, receipt["execution_sha256"])
    replacements = measured.tables(evaluation.execution()["recorded"])
    for arm, frame in replacements.items():
        verify_hash(measured.RUN / arm / f"{arm}_recorded.csv", receipt["outcomes_sha256"][arm])
        round_tables[arm, "recorded"] = frame
    for name, digest in receipt["summaries_sha256"].items():
        verify_hash(evaluation.DEST / name, digest)
    rows = []
    for cohort in evaluation.GROUPS:
        candidate = round_tables[evaluation.REPAIRED, cohort]
        for arm in (evaluation.OFFICIAL, evaluation.KEEP):
            baseline = round_tables[arm, cohort]
            if not baseline[evaluation.IDENTITY].equals(candidate[evaluation.IDENTITY]):
                raise ValueError(f"Unpaired {cohort} outcomes")
            for row in paired_endpoints(baseline, candidate, cohort):
                rows.append(
                    dict(
                        dataset="rounD",
                        ads="flow_planner",
                        deployment="pure_weight",
                        reference=arm,
                        training_subset="verified_joint_sequences",
                        candidate=evaluation.REPAIRED,
                        history_source="measured" if cohort == "recorded" else np.nan,
                        **row,
                    )
                )
    _, algorithm, candidate_name, _ = LANELET_RUNS["exiD"]
    report, tables, _ = lanelet_evidence("exiD")
    rows.extend(lanelet_rows("exiD", algorithm, candidate_name, report, tables))
    published = pd.read_csv(archive, float_precision="round_trip")
    rows.extend(vector_ind_rows(independent.ROOT, independent_report.verify_completion()))
    safety = pd.concat([effects, pd.DataFrame(rows)], ignore_index=True).drop(
        columns=["one_sided95_upper_pp"], errors="ignore"
    )
    keys = ["dataset", "ads", "deployment", "panel", "reference", "metric", "training_subset", "candidate"]
    pd.testing.assert_frame_equal(
        safety.set_index(keys, verify_integrity=True).sort_index().sort_index(axis=1),
        published.set_index(keys, verify_integrity=True).sort_index().sort_index(axis=1),
        check_dtype=False,
        rtol=1e-8,
        atol=1e-12,
    )
    print(f"Verified {len(safety)} paired estimates against execution evidence.")
    if output is not None:
        temporary = output.with_suffix(".pending")
        safety.to_csv(temporary, index=False, float_format="%.10g")
        temporary.replace(output)
    print(f"rounD acceptance: {result['status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.output)
