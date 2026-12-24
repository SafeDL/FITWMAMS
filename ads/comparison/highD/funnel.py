"""Reconcile each highD CaRL paid prefix separately with the surviving root ledgers."""


import pandas as pd

from ads.comparison.highD.reference_risk import ROOT
from tools.artifact_paths import read_artifact_json

CARL = ROOT / "carl"
REPAIR = CARL / "repair"
OUT = REPAIR / "diagnostics"
MATERIAL = REPAIR / "materials"
LATEST = "root_conditioned_search"
BATCHES = {
    "original": CARL / "search",
    "cost_matched_search": REPAIR / "cost_matched_search/carl",
    LATEST: REPAIR / LATEST / "carl",
}
ROLES = ["prior_ads", "progress_parent_ads", "terminal_probe_ads", "failed_parent_ads"]


def matched_split():
    verified = pd.DataFrame(read_artifact_json(MATERIAL / "matched_verified.json"))
    if not verified.qualified.all():
        raise ValueError("Unverified matched material")
    keys = ["root_id", "failure_physical_hash"]
    columns = []
    for name in ("training", "validation"):
        entries = read_artifact_json(MATERIAL / f"carl_adaptive_matched_tail/{name}_annotated.json")[
            "entries"
        ]
        part = pd.DataFrame(entries)
        verified = verified.merge(
            part[keys].assign(**{name: 1}), how="left", on=keys, validate="one_to_one"
        )
        if verified[name].sum() != len(part):
            raise ValueError("Unlinked split entry")
        columns.append(name)
    if verified[columns].sum(axis=1).gt(1).any():
        raise ValueError("Train and validation overlap")
    return (
        verified[keys + columns]
        .rename(columns={"failure_physical_hash": "physical_hash"})
        .fillna(0)
    )


def main():
    split = matched_split()
    roots, rows = [], []
    for batch, path in BATCHES.items():
        folder = path / "comparison"
        outputs = pd.read_csv(folder / "outputs.csv")
        diagnostics = folder / "root_search_diagnostics.csv"
        ledger = pd.read_csv(diagnostics) if diagnostics.exists() else None
        for pair in read_artifact_json(folder / "report.json")["pairs"]:
            rep = pair["repetition"]
            for arm, totals in pair["arms"].items():
                key = {"batch": batch, "repetition": rep, "method": arm}
                out = outputs[(outputs.method == arm) & (outputs.repetition == rep)]
                counts = out.groupby("root_id").size().rename("unique_outputs")
                if len(out) != totals["qualified"]:
                    raise ValueError("Incorrect paid prefix")
                info = counts.reset_index()
                if ledger is not None:
                    info = ledger[
                        (ledger.repetition == rep) & (ledger.method == arm)
                    ].copy()
                    info["ads"] = info[ROLES].sum(axis=1)
                    if (
                        info.ads.sum() != totals["ads"]
                        or info.qualified_executions.sum()
                        != totals["failures_with_verified_labels"]
                    ):
                        raise ValueError("Inconsistent ADS or qualification count")
                    pd.testing.assert_series_equal(
                        info.set_index("root_id").unique_outputs.sort_index(),
                        counts.reindex(sorted(info.root_id), fill_value=0),
                    )
                summary = {
                    k: totals[k]
                    for k in (
                        "attempts",
                        "root_generation_attempts",
                        "root_ads",
                        "ads",
                        "valid_failures",
                        "failures_with_safe_solution",
                        "failures_with_verified_labels",
                        "qualified",
                    )
                }
                summary.update(
                    output_roots=len(counts), largest_share=counts.max() / counts.sum()
                )
                if batch == LATEST and arm == "allocated":
                    linked = out.merge(
                        split,
                        on=["physical_hash", "root_id"],
                        how="left",
                        validate="one_to_one",
                    )
                    if linked.training.isna().any():
                        raise ValueError("Missing label provenance")
                    for phase in ["training", "validation"]:
                        n = linked.groupby("root_id")[phase].sum()
                        info[phase] = info.root_id.map(n).fillna(0).astype(int)
                        summary[phase] = int(n.sum())
                        summary[phase + "_roots"] = int((n > 0).sum())
                for field in (
                    "generation_attempts",
                    "valid_failures",
                    "failures_with_safe_solution",
                    "eligible_anchors",
                ):
                    info[field] = pd.NA
                roots.append(info.assign(**key))
                rows.append({**key, **summary})
    by_root = pd.concat(roots, ignore_index=True)
    by_round = pd.DataFrame(rows)
    if (
        by_round.training.sum() != split.training.sum()
        or by_round.validation.sum() != split.validation.sum()
    ):
        raise ValueError("Matched split totals inconsistent")
    for name, frame in [("root_funnel", by_root), ("round_funnel", by_round)]:
        frame.convert_dtypes().to_csv(OUT / f"{name}.csv", index=False, na_rep="NA")


if __name__ == "__main__":
    main()
