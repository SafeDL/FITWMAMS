"""Build the matched-cost search table from the four domains' frozen ledgers."""

import numpy as np
import pandas as pd

from ads.comparison.frozen_safety import LANELET_RUNS, verify_hash
from ads.failure_search.trajectory_diversity import RADII_M
from tools.artifact_paths import PROJECT_ROOT, read_artifact_json

RESULTS = PROJECT_ROOT / "results"
OUTPUT = RESULTS / "ads/dataset_comparison/four_domain_equal_budget.csv"
COVERAGE = {radius: f"cover_{radius:g}m" for radius in RADII_M}


def highd():
    for algorithm in ("carl", "diffusion_planner"):
        root = RESULTS / "ads/highD" / algorithm / "search/comparison"
        report = read_artifact_json(root / "report.json")
        verify_hash(root / "outputs.csv", report["outputs_sha256"])
        verify_hash(root / "trajectory_geometry.json", report["geometric_coverage_sha256"])
        cases = pd.read_csv(root / "outputs.csv")
        geometry = pd.DataFrame(read_artifact_json(root / "trajectory_geometry.json")["coverage"])
        for pair in report["pairs"]:
            repeat = pair["repetition"]
            for arm, stats in pair["arms"].items():
                verified = cases.loc[cases.repetition.eq(repeat) & cases.method.eq(arm)]
                if len(verified) != stats["qualified"] or not verified.physical_hash.is_unique:
                    raise ValueError("HighD matched-cost deduplication differs from its receipt")
                roots = verified.root_id.value_counts()
                radii = geometry.loc[geometry.repetition.eq(repeat) & geometry.method.eq(arm)].set_index(
                    "radius_m"
                )
                yield dict(
                    dataset="highD",
                    ads=algorithm,
                    repetition=repeat,
                    arm="adaptive" if arm == "allocated" else arm,
                    matched_budget=pair["common_endpoint_s"],
                    budget_unit="active_execution_seconds",
                    verified_cases=len(verified),
                    collision_cases=len(verified),
                    scene_roots=len(roots),
                    maximum_root_share=roots.max() / len(verified),
                    coverage_scope="collision",
                    **{
                        column: int(radii.at[radius, "cover_representatives"])
                        for radius, column in COVERAGE.items()
                    },
                )


def roundabout():
    path = RESULTS / "ads/rounD/flow_planner/search/observed_routes/equal_cost_summary.csv"
    receipt = read_artifact_json(path.with_name("search_gate.json"))
    verify_hash(path, receipt["evidence_sha256"][path.name])
    data = pd.read_csv(path)
    for (repeat, name), rows in data.groupby(["repetition", "method"]):
        if name not in {"uniform_subset", "equal_cost_adaptive"}:
            continue
        metrics = rows.set_index("endpoint")
        all_ = metrics.loc["all"]
        charges = ["ads_steps", "initial_root_admission_steps", "qualification_steps", "witness_steps"]
        if (
            not metrics.physical_steps.eq(450000).all()
            or not metrics[charges].sum(axis=1).eq(metrics.physical_steps).all()
            or all_.deduplicated_outputs
            != metrics.at["collision", "deduplicated_outputs"]
            + metrics.at["pure_offroad", "deduplicated_outputs"]
        ):
            raise ValueError("Unmatched rounD search budget")
        yield dict(
            dataset="rounD",
            ads="flow_planner",
            repetition=int(repeat),
            arm="adaptive" if name == "equal_cost_adaptive" else "uniform",
            matched_budget=450000,
            budget_unit="physical_steps",
            verified_cases=int(all_.deduplicated_outputs),
            collision_cases=int(metrics.at["collision", "deduplicated_outputs"]),
            scene_roots=int(all_.roots),
            maximum_root_share=all_.maximum_root_fraction,
            coverage_scope="all",
            **{column: int(all_[column]) for column in COVERAGE.values()},
        )


def lanelet(domain):
    run, algorithm, _, _ = LANELET_RUNS[domain]
    root = RESULTS / "ads" / domain / run
    final = read_artifact_json(root / "independent/sealed_panel.json")
    independent = [row for rows in final["panels"].values() for row in rows]
    independent_roots = {r["root_sha256"] for r in independent}
    independent_streams = {r["exogenous_sha256"] for r in independent}
    initial_fields = ["root_id", "instance_id", "physical_steps", "qualified", "outcome_sha256"]
    for repeat in range(3):
        shared = []
        for arm in ("adaptive", "uniform"):
            directory = root / "search" / f"{arm}_{repeat}"
            report_path = directory / "report_450000.json"
            budget = 450000
            report = read_artifact_json(report_path)
            ledger = pd.read_csv(directory / "outcomes.csv", low_memory=False)
            if (
                report["charged_physical_steps"] != budget
                or ledger.physical_steps.sum() != budget
                or not ledger[["ads_steps", "witness_steps", "background_steps"]]
                .sum(axis=1)
                .eq(ledger.physical_steps)
                .all()
            ):
                raise ValueError(f"Unmatched budget: {directory}")
            shared.append(ledger.loc[ledger.operator.eq("shared"), initial_fields].reset_index(drop=True))
            verified = ledger.loc[ledger.qualified.eq(True)]
            roots = verified.root_id.value_counts()
            if (
                not verified.outcome_sha256.is_unique
                or len(verified) != report["qualified_failures"]
                or len(roots) != report["distinct_roots"]
                or not np.isclose(roots.max() / len(verified), report["maximum_root_share"])
            ):
                raise ValueError(f"Deduplication ledger differs from {report_path}")
            if independent_roots & set(ledger.root_sha256) or independent_streams & set(
                ledger.exogenous_sha256
            ):
                raise ValueError(f"Search queried an independent world in {directory}")
            yield dict(
                dataset=domain,
                ads=algorithm,
                repetition=repeat,
                arm=arm,
                matched_budget=budget,
                budget_unit="physical_steps",
                verified_cases=len(verified),
                collision_cases=int(verified.collision.eq(True).sum()),
                scene_roots=len(roots),
                maximum_root_share=report["maximum_root_share"],
                coverage_scope="all",
                **{column: report["coverage"][str(radius)] for radius, column in COVERAGE.items()},
            )
        pd.testing.assert_frame_equal(*shared, check_dtype=False)


def intersection():
    from ads.vector_planner.inD import materials, search

    receipt = read_artifact_json(search.ROOT / "verification.json")
    materials.audit_search()
    for report in receipt["reports"]:
        yield dict(
            dataset="inD",
            ads=receipt["model"],
            repetition=report["repetition"],
            arm=report["arm"],
            matched_budget=receipt["per_repeat_budget"],
            budget_unit="physical_steps",
            verified_cases=report["verified_cases"],
            collision_cases=report["collision_cases"],
            scene_roots=report["distinct_roots"],
            maximum_root_share=report["maximum_root_share"],
            coverage_scope="all",
            **{column: report["coverage"][str(radius)] for radius, column in COVERAGE.items()},
        )


SETTINGS = {
    ("highD", "carl"),
    ("highD", "diffusion_planner"),
    ("rounD", "flow_planner"),
    ("exiD", "carl"),
    ("inD", "vector_planner"),
}


def validate_pairs(table):
    """Require three matched technical repetitions per planner before publishing or plotting."""
    keys = ["dataset", "ads", "repetition"]
    settings = set(table[["dataset", "ads"]].itertuples(index=False, name=None))
    if settings != SETTINGS or table.isna().any().any():
        raise ValueError("Expected complete search evidence for all five ADS settings")
    if table.duplicated([*keys, "arm"]).any() or set(table.arm) != {"uniform", "adaptive"}:
        raise ValueError("Expected distinct adaptive and uniform arms")
    pairs = table.groupby(keys)
    if not pairs.size().eq(2).all() or not pairs.size().groupby(level=[0, 1]).size().eq(3).all():
        raise ValueError("Expected three paired repetitions per setting")
    straight = table.dataset.eq("highD")
    if (
        not pairs.matched_budget.nunique().eq(1).all()
        or not table.budget_unit.eq(np.where(straight, "active_execution_seconds", "physical_steps")).all()
        or not table.loc[~straight, "matched_budget"].eq(450000).all()
        or not table.matched_budget.gt(0).all()
    ):
        raise ValueError("Unmatched search budget or unit")
    if not table.coverage_scope.eq(np.where(straight, "collision", "all")).all():
        raise ValueError("Unexpected trajectory coverage scope")
    counts = table[["verified_cases", "collision_cases", "scene_roots", *COVERAGE.values()]]
    if (
        not np.isfinite(table[["matched_budget", "maximum_root_share", *counts.columns]]).all().all()
        or not table.maximum_root_share.between(0, 1).all()
        or (counts < 0).any().any()
        or (counts % 1 != 0).any().any()
        or counts.gt(table.verified_cases, axis=0).any().any()
        or not table.loc[straight, "verified_cases"].eq(table.loc[straight, "collision_cases"]).all()
    ):
        raise ValueError("Invalid search counts or root concentration")


def main():
    data = pd.DataFrame([*highd(), *roundabout(), *lanelet("exiD"), *intersection()])
    validate_pairs(data)
    pending = OUTPUT.with_suffix(".pending")
    data.to_csv(pending, index=False, float_format="%.10g")
    pending.replace(OUTPUT)
    return data


if __name__ == "__main__":
    main()
