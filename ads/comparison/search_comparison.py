"""Build the matched-cost search table from the four domains' frozen ledgers."""

import pandas as pd

from ads.search.trajectory_diversity import RADII_M
from ads.comparison.frozen_safety import LANELET_RUNS, PROJECT_ROOT, read_json, verify_hash

RESULTS = PROJECT_ROOT / "results"
OUTPUT = RESULTS / "ads/dataset_comparison/four_domain_equal_budget.csv"
COVERAGE = {radius: f"cover_{radius:g}m" for radius in RADII_M}


def highd():
    for algorithm in ("carl", "diffusion_planner"):
        root = RESULTS / "ads/highD" / algorithm / "search/comparison"
        report = read_json(root / "report.json")
        verify_hash(root / "outputs.csv", report["outputs_sha256"])
        verify_hash(root / "trajectory_geometry.json", report["geometric_coverage_sha256"])
        cases = pd.read_csv(root / "outputs.csv")
        geometry = pd.DataFrame(read_json(root / "trajectory_geometry.json")["coverage"])
        for pair in report["pairs"]:
            repeat = pair["repetition"]
            for arm, stats in pair["arms"].items():
                verified = cases.loc[cases.repetition.eq(repeat) & cases.method.eq(arm)]
                if len(verified) != stats["qualified"] or not verified.physical_hash.is_unique:
                    raise ValueError("HighD matched-cost deduplication differs from its receipt")
                roots = verified.root_id.value_counts()
                radii = geometry.loc[geometry.repetition.eq(repeat) & geometry.method.eq(arm)].set_index("radius_m")
                yield dict(dataset="highD", ads=algorithm, repetition=repeat, arm="adaptive" if arm == "allocated" else arm,
                           matched_budget=pair["common_endpoint_s"], budget_unit="active_execution_seconds",
                           verified_cases=len(verified), collision_cases=len(verified), scene_roots=len(roots),
                           maximum_root_share=roots.max()/len(verified), coverage_scope="collision",
                           **{column: int(radii.at[radius, "cover_representatives"]) for radius, column in COVERAGE.items()})


def roundabout():
    path = RESULTS / "ads/rounD/flow_planner/search/observed_routes/equal_cost_summary.csv"
    data = pd.read_csv(path)
    for (repeat, name), rows in data.groupby(["repetition", "method"]):
        if name not in {"uniform_subset", "equal_cost_adaptive"}:
            continue
        metrics = rows.set_index("endpoint")
        all_ = metrics.loc["all"]
        if all_.physical_steps != 450000:
            raise ValueError("Unmatched rounD search budget")
        yield dict(dataset="rounD", ads="flow_planner", repetition=int(repeat),
                   arm="adaptive" if name == "equal_cost_adaptive" else "uniform",
                   matched_budget=450000, budget_unit="physical_steps", verified_cases=int(all_.deduplicated_outputs),
                   collision_cases=int(metrics.at["collision", "deduplicated_outputs"]), scene_roots=int(all_.roots),
                   maximum_root_share=all_.maximum_root_fraction, coverage_scope="all",
                   **{column: int(all_[column]) for column in COVERAGE.values()})


def lanelet(domain):
    run, algorithm, _, _ = LANELET_RUNS[domain]
    root = RESULTS / "ads" / domain / run
    final = read_json(root / "independent/sealed_panel.json")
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
            report = read_json(report_path)
            ledger = pd.read_csv(directory / "outcomes.csv", low_memory=False)
            if (report["charged_physical_steps"] != budget or ledger.physical_steps.sum() != budget
                    or not ledger[["ads_steps", "witness_steps", "background_steps"]].sum(axis=1).eq(ledger.physical_steps).all()):
                raise ValueError(f"Unmatched budget: {directory}")
            shared.append(ledger.loc[ledger.operator.eq("shared"), initial_fields].reset_index(drop=True))
            verified = ledger.loc[ledger.qualified.eq(True)]
            roots = verified.root_id.value_counts()
            if (not verified.outcome_sha256.is_unique or len(verified) != report["qualified_failures"]
                    or len(roots) != report["distinct_roots"]):
                raise ValueError(f"Deduplication ledger differs from {report_path}")
            if independent_roots & set(ledger.root_sha256) or independent_streams & set(ledger.exogenous_sha256):
                raise ValueError(f"Search queried an independent world in {directory}")
            yield dict(dataset=domain, ads=algorithm, repetition=repeat, arm=arm,
                       matched_budget=budget, budget_unit="physical_steps", verified_cases=len(verified),
                       collision_cases=int(verified.collision.eq(True).sum()), scene_roots=len(roots),
                       maximum_root_share=report["maximum_root_share"], coverage_scope="all",
                       **{column: report["coverage"][str(radius)] for radius, column in COVERAGE.items()})
        pd.testing.assert_frame_equal(*shared, check_dtype=False)


def intersection():
    from ads.vector_planner.inD import materials, search

    receipt = read_json(search.ROOT / "verification.json")
    materials.audit_search()
    for report in receipt["reports"]:
        yield dict(dataset="inD", ads=receipt["model"], repetition=report["repetition"], arm=report["arm"],
                   matched_budget=receipt["per_repeat_budget"], budget_unit="physical_steps",
                   verified_cases=report["verified_cases"], collision_cases=report["collision_cases"],
                   scene_roots=report["distinct_roots"], maximum_root_share=report["maximum_root_share"],
                   coverage_scope="all",
                   **{column: report["coverage"][str(radius)] for radius, column in COVERAGE.items()})


def main():
    data = pd.DataFrame([*highd(), *roundabout(), *lanelet("exiD"),
                         *intersection()])
    expected = 30
    if len(data) != expected:
        raise ValueError(f"Expected {expected} frozen search arms, found {len(data)}")
    pending = OUTPUT.with_suffix(".pending")
    data.to_csv(pending, index=False, float_format="%.10g")
    pending.replace(OUTPUT)
    return data


if __name__ == "__main__":
    main()
