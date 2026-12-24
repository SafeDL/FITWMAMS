"""Compare three correction banks on each ADS's sealed, paired evaluation cases."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ads.carl.repair_protocol import OUTPUT as CARL_RESULTS
from ads.carl.repair_protocol import SUBSET_METADATA as CARL_SUBSET_METADATA
from ads.diffusion_planner.repair_cohorts import (
    COUNT,
    KINDS,
    SUBSET_METADATA,
    read,
    verify,
)
from ads.diffusion_planner.repair_cohorts import (
    FINAL as PLANNER,
)
from ads.failure_search.paired_statistics import binary_summary

OUTPUT = CARL_RESULTS.parents[1] / "evaluation"
CARL = CARL_RESULTS / "independent"
METRICS = ("collision_or_offroad", "collision", "offroad")


def check_panel(rows, manifest, arms):
    identity = ["instance_id", "root", "exogenous_sha256"]
    expected = pd.DataFrame(read(verify(manifest)))[identity]
    actual = rows[identity]
    if len(actual) != COUNT or (actual.nunique() != COUNT).any():
        raise ValueError("Expected one row per independent evaluation case")
    if not actual.sort_values("instance_id", ignore_index=True).equals(
        expected.sort_values("instance_id", ignore_index=True)
    ):
        raise ValueError("Paired rows differ from the sealed evaluation cases")

    for arm in arms:
        missing = f"{arm}_missing"
        if missing in rows and rows[missing].ne("").any():
            raise ValueError(f"Missing outcomes for {arm}")
        columns = [f"{arm}_{key}" for key in METRICS]
        if not rows[columns].dtypes.eq(bool).all():
            raise ValueError(f"Missing or invalid binary outcome for {arm}")
        union = rows[f"{arm}_collision"] | rows[f"{arm}_offroad"]
        if not rows[f"{arm}_collision_or_offroad"].equals(union):
            raise ValueError(f"Combined event disagrees with collision or offroad for {arm}")


def compare(rows, results, subsets, ads, panel):
    group = dict(ads=ads, panel=panel, reference="official")
    effects, consistency = [], []
    for metric in METRICS:
        before = rows[f"official_{metric}"]
        outcomes = {}
        upper_bounds = []
        for subset, arm in subsets.items():
            after = rows[f"{arm}_{metric}"]
            effect = binary_summary(before, after)
            archived = results[arm][panel]["official"]
            archived = archived.get("metrics", archived)[metric]
            for key in effect:
                if effect[key] != archived[key]:
                    raise ValueError(f"Paired result differs from the archive for {arm}/{metric}/{key}")
            low, high = effect["confidence_interval"]
            upper = 100 * effect["one_sided_upper"]
            effects.append(dict(
                **group, metric=metric, training_subset=subset, candidate=arm, n=len(rows),
                before=effect["before"], after=effect["after"],
                eliminated=effect["repaired"], added=effect["added"],
                difference_pp=100 * effect["difference_after_minus_before"],
                ci95_low_pp=100 * low, ci95_high_pp=100 * high, one_sided95_upper_pp=upper,
            ))
            outcomes[subset] = after
            upper_bounds.append(upper)
        candidates = pd.DataFrame(outcomes)
        consistency.append(dict(
            **group, metric=metric, n=len(rows), subsets=len(subsets),
            lower_count_subsets=int((candidates.sum() < before.sum()).sum()),
            upper_below_zero_subsets=sum(upper < 0 for upper in upper_bounds),
            largest_one_sided95_upper_pp=max(upper_bounds),
            reference_events=int(before.sum()),
            eliminated_by_all=int((before & ~candidates.any(axis=1)).sum()),
            added_by_all=int((~before & candidates.all(axis=1)).sum()),
        ))
    return effects, consistency


def main(destination=OUTPUT):
    planner_subsets = {meta["scientific_id"]: arm for arm, meta in SUBSET_METADATA.items()}
    carl_subsets = {meta["scientific_id"]: arm for arm, meta in CARL_SUBSET_METADATA.items()}
    if planner_subsets.keys() != carl_subsets.keys() or len(planner_subsets) != 3:
        raise ValueError("Expected the same three acquisition sources for each ADS")
    effects, consistency = [], []
    for ads, directory, subsets in (
        ("diffusion_planner", PLANNER, planner_subsets),
        ("carl", CARL, carl_subsets),
    ):
        report = read(directory / "report.json")
        freeze = read(verify(report["freeze"]))
        manifests = read(verify(freeze["cohorts"]))["purpose_manifests"]["final_test"]
        if set(subsets.values()) != set(report["results"]):
            raise ValueError(f"Candidates differ from the archived report for {ads}")
        combined = None
        if "paired_csv" in report:
            combined = pd.read_csv(verify(report["paired_csv"]), keep_default_na=False)
            if set(combined["panel"]) != set(KINDS):
                raise ValueError(f"Unexpected evaluation panels for {ads}")
        for panel in KINDS:
            if combined is None:
                rows = pd.read_csv(directory / f"{panel}.csv", keep_default_na=False)
            else:
                rows = combined.loc[combined["panel"] == panel]
            check_panel(rows, manifests[panel], [*subsets.values(), "official"])
            paired, across = compare(rows, report["results"], subsets, ads, panel)
            effects.extend(paired)
            consistency.extend(across)

    destination.mkdir(parents=True, exist_ok=True)
    tables = {"paired_effects.csv": effects, "across_subsets.csv": consistency}
    with TemporaryDirectory(dir=destination) as staging:
        for name, records in tables.items():
            pd.DataFrame(records).to_csv(Path(staging) / name, index=False, float_format="%.10g")
        for name in tables:
            (Path(staging) / name).replace(destination / name)


if __name__ == "__main__":
    main()
