"""Round-level search evidence. Never combine historical and diagnostic repetitions."""

import pandas as pd

from ads.comparison.frozen_safety import DIRECTORY, verify_hash
from ads.comparison.highD.funnel import BATCHES
from ads.comparison.search_comparison import OUTPUT, validate_pairs
from tools.artifact_paths import read_artifact_json

ADS = DIRECTORY.parent
ROUND = ADS / "rounD/flow_planner/search"
IND = ADS / "inD/vector_planner"


def straight():
    for name, folder in BATCHES.items():
        if name == "original":
            continue
        root = folder / "comparison"
        report = read_artifact_json(root / "report.json")
        verify_hash(root / "outputs.csv", report["outputs_sha256"])
        verify_hash(
            root / "trajectory_geometry.json", report["geometric_coverage_sha256"]
        )
        data = pd.read_csv(root / "outputs.csv")
        geometry = pd.DataFrame(
            read_artifact_json(root / "trajectory_geometry.json")["coverage"]
        )
        cover = geometry[geometry.radius_m == 1].set_index(
            ["repetition", "method"], verify_integrity=True
        )
        for pair in report["pairs"]:
            r = pair["repetition"]
            for method, counts in pair["arms"].items():
                cases = data[(data.repetition == r) & (data.method == method)]
                roots = cases.root_id.value_counts()
                row = cover.loc[(r, method)]
                if (
                    not cases.physical_hash.is_unique
                    or len(cases) != counts["qualified"]
                    or row.outputs != len(cases)
                    or row.roots != len(roots)
                ):
                    raise ValueError("Different highD paid prefixes")
                yield {
                    "dataset": "highD",
                    "ads": "carl",
                    "series": name,
                    "repetition": r,
                    "arm": "adaptive" if method == "allocated" else method,
                    "matched_budget": pair["common_endpoint_s"],
                    "budget_unit": "active_execution_seconds",
                    "verified_cases": len(cases),
                    "collision_cases": len(cases),
                    "scene_roots": len(roots),
                    "maximum_root_share": roots.max() / len(cases),
                    "cover_1m": row.cover_representatives,
                    "coverage_scope": "collision",
                    "evidence": "diagnostic_prefix",
                }


def roundabout():
    history = pd.read_csv(ROUND / "receipt_history.csv")
    live = history[history.version == "worktree"]
    witness = live.loc[live.role == "witness", "status"].item()
    gate = history.query("role=='receipt' and version=='worktree'")
    if (
        len(gate) != 9
        or gate.protocol_match.sum() != 3
        or not gate.status.eq("match").all()
    ):
        raise ValueError("Different rounD receipt history")
    data = pd.read_csv(ROUND / "observed_routes/equal_cost_summary.csv")
    for (r, method), block in data.groupby(["repetition", "method"]):
        metrics = block.set_index("endpoint", verify_integrity=True)
        all_ = metrics.loc["all"]
        yield {
            "dataset": "rounD",
            "ads": "flow_planner",
            "series": "observed_routes",
            "repetition": r,
            "arm": method,
            "matched_budget": all_.physical_steps,
            "budget_unit": "physical_steps",
            "verified_cases": all_.deduplicated_outputs,
            "collision_cases": metrics.at["collision", "deduplicated_outputs"],
            "offroad_only": metrics.at["pure_offroad", "deduplicated_outputs"],
            "scene_roots": all_.roots,
            "maximum_root_share": all_.maximum_root_fraction,
            "cover_1m": all_.cover_1m,
            "coverage_scope": "all",
            "evidence": "registration_only_no_ledger_or_common_execution",
            "live_protocol_match": gate[
                gate.path.str.endswith(f"/{method}_{r}_summary.json")
            ].protocol_match.item(),
            "witness_link_match": witness == "match",
        }


def historical():
    data = pd.read_csv(OUTPUT)
    validate_pairs(data)
    for row in data[data.dataset != "rounD"].to_dict("records"):
        for key in list(row):
            if key.startswith("cover_") and key != "cover_1m":
                del row[key]
        domain = row["dataset"]
        row.update(series="original", evidence="collision_prefix")
        if domain != "highD":
            folder = (
                ADS
                / domain
                / row["ads"]
                / "search"
                / f"{row['arm']}_{row['repetition']}"
            )
            ledger = pd.read_csv(folder / "outcomes.csv", low_memory=False)
            cases = ledger[ledger.qualified.eq(True)]
            if (
                len(cases) != row["verified_cases"]
                or cases.collision.sum() != row["collision_cases"]
                or cases.root_id.nunique() != row["scene_roots"]
                or ledger.physical_steps.sum() != row["matched_budget"]
            ):
                raise ValueError("Ledger summary mismatch")
            both = (cases.collision & cases.offroad).sum()
            row.update(
                offroad_cases=cases.offroad.sum(),
                both=both,
                offroad_only=cases.offroad.sum() - both,
                evidence="historical_with_inert_reference"
                if domain == "inD"
                else "paired_ledger",
            )
        yield row


def effective():
    for r in pd.read_csv(IND / "effective_search/rounds.csv").itertuples():
        if r.physical_steps != 450000 or r.reference_moves or r.reserved_overlap:
            raise ValueError("Invalid inD diagnostic")
        yield {
            "dataset": "inD",
            "ads": "vector_planner",
            "series": "effective_search",
            "repetition": r.repetition,
            "arm": r.arm,
            "matched_budget": r.physical_steps,
            "budget_unit": "physical_steps",
            "verified_cases": r.qualified,
            "collision_cases": r.collision,
            "offroad_cases": r.offroad,
            "both": r.both,
            "offroad_only": r.offroad - r.both,
            "scene_roots": r.roots,
            "maximum_root_share": r.max_root_share,
            "cover_1m": r.cover_1m,
            "coverage_scope": "all",
            "wall_s": r.wall_s,
            "evidence": "new_diagnostic_not_training",
        }


def main():
    data = pd.DataFrame([*effective(), *historical(), *straight(), *roundabout()])
    keys = ["dataset", "ads", "series", "repetition"]
    if (
        len(data) != 51
        or data.duplicated(keys + ["arm"]).any()
        or not data.groupby(keys).matched_budget.nunique().eq(1).all()
    ):
        raise ValueError("Incomplete or mixed technical rounds")
    curved = data[data.dataset != "highD"]
    if (
        not (curved.collision_cases + curved.offroad_only)
        .eq(curved.verified_cases)
        .all()
    ):
        raise ValueError("Union counts do not reconcile")
    for k in ("offroad_cases", "both", "offroad_only"):
        data[k] = data[k].astype("Int64")
    data.to_csv(DIRECTORY / "search_diagnostics.csv", index=False, na_rep="NA")


if __name__ == "__main__":
    main()
