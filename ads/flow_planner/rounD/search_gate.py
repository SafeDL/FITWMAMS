"""Gate the repair stage on the fully charged paired search experiment."""

import json

import pandas as pd

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from ads.flow_planner.rounD.budgeted_search import CREDITS, RADII_M, summaries
from ads.flow_planner.rounD.initial_states import METHODS, REPETITIONS
from ads.flow_planner.rounD.search_roots import SEARCH
from tools.artifact_paths import read_artifact_json, read_experiment_json

DEST = SEARCH / "observed_routes"

def run(directory, repetitions, identity):
    protocol = directory / "experiment.json"
    receipts, rows, arm_frames = {}, [], {}
    for method in METHODS:
        matched_batches = []
        for rep in repetitions:
            prefix = directory / f"{method}_{rep}"
            outcomes = prefix.with_suffix(".csv")
            report = prefix.with_name(f"{prefix.name}_summary.json")
            summary = read_experiment_json(report)
            common = directory / f"common_{rep}.json"
            if (summary["scope"]["protocol_sha256"] != identity or summary["outcomes_sha256"] != file_hash(outcomes)
                    or summary["scope"]["shared_evaluation_sha256"] != file_hash(common) or
                    sum(summary["costs"].values()) != CREDITS or summary["physical_steps"] != CREDITS):
                raise ValueError(f"Search arm evidence changed: {prefix.name}")
            receipts[report.name] = file_hash(report)
            for stats in summary["diversity"]:
                rows.append(dict(method=method, repetition=rep, physical_steps=CREDITS, **summary["costs"], **stats))
            table = pd.read_csv(outcomes, low_memory=False)
            accepted = table.loc[table.qualified_failure.eq(True)].copy()
            accepted["repetition"] = rep
            matched_batches.append(accepted)
        arm_frames[method] = pd.concat(matched_batches).drop_duplicates("outcome_hash", keep="first")
    per_run = pd.DataFrame(rows)
    per_run.to_csv(directory / "equal_cost_summary.csv", index=False)
    metrics = ["deduplicated_outputs", "roots", "known_contexts", "maximum_root_fraction", *(f"cover_{r:g}m" for r in RADII_M)]
    paired = per_run.groupby(["method", "endpoint"])[metrics].mean()
    paired.to_csv(directory / "paired_repetition_means.csv")
    pooled = []
    for method, frame in arm_frames.items():
        for stats in summaries(frame.to_dict("records")):
            pooled.append(dict(method=method, **stats))
    pd.DataFrame(pooled).to_csv(directory / "pooled_deduplicated_summary.csv", index=False)
    selected = "equal_cost_adaptive"
    enriched = arm_frames[selected]
    pool = enriched.loc[enriched.failure_type.eq("collision")]
    pool.to_csv(directory / "pooled_collision_witnesses.csv", index=False)
    mix = pool.groupby(["collision_family", "response_family"], as_index=False).agg(
        demonstrations=("outcome_hash", "size"), independent_roots=("root_id", "nunique"))
    mix.to_csv(directory / "pooled_collision_response_mix.csv", index=False)
    comparison = paired.loc[(selected, "collision")] - paired.loc[("uniform_subset", "collision")]
    coverage = comparison[[f"cover_{r:g}m" for r in RADII_M]]
    concentrations = per_run.loc[per_run.method.eq(selected) & per_run.endpoint.isin(["all", "collision"]),
                                 "maximum_root_fraction"]
    pace = pool.loc[pool.response_family.eq("pace")]
    yield_ = pool.loc[pool.response_family.eq("yield")]
    criteria = {"max_root_share_le_30_pct_in_all_paired_runs": bool(concentrations.max() <= .30),
                "more_distinct_collision_outputs": bool(comparison.deduplicated_outputs > 0),
                "more_independent_collision_roots": bool(comparison.roots > 0),
                "more_known_collision_contexts": bool(comparison.known_contexts > 0),
                "higher_mean_collision_coverage_across_five_radii": bool(coverage.mean() > 0),
                "at_least_200_pooled_collision_witnesses": len(pool) >= 200,
                "at_least_25_pooled_collision_roots": pool.root_id.nunique() >= 25,
                "both_responses_from_multiple_independent_roots": min(pace.root_id.nunique(), yield_.root_id.nunique()) >= 8}
    outputs = ("equal_cost_summary.csv", "paired_repetition_means.csv", "pooled_deduplicated_summary.csv",
               "pooled_collision_witnesses.csv", "pooled_collision_response_mix.csv")
    report = {"status": "pass" if all(criteria.values()) else "fail", "criteria": criteria,
              "search_protocol_sha256": file_hash(protocol), "arm_receipts_sha256": receipts,
              "decision_source_sha256": file_hash(__file__), "root_concentration_max": float(concentrations.max()),
              "pooled_distinct_collision_witnesses": len(pool), "pooled_distinct_collision_roots": int(pool.root_id.nunique()),
              "collision_mean_differences": {name: float(delta) for name, delta in comparison.items()},
              "evidence_sha256": {name: file_hash(directory / name) for name in outputs}}
    write_json(directory / "search_gate.json", report)
    print(paired.to_string(), flush=True)
    print(json.dumps(criteria), flush=True)


def verify(directory=DEST):
    record = read_artifact_json(directory / "search_gate.json")
    protocol = directory / "experiment.json"
    if record["status"] != "pass" or record["search_protocol_sha256"] != file_hash(protocol):
        raise ValueError("The observed-route search release did not pass")
    for group in ("arm_receipts_sha256", "evidence_sha256"):
        for name, digest in record[group].items():
            if file_hash(directory / name) != digest:
                raise ValueError(f"Published search evidence changed: {name}")
    table = pd.read_csv(directory / "equal_cost_summary.csv")
    if (len(table) != len(METHODS) * len(REPETITIONS) * 3
            or not table.physical_steps.eq(CREDITS).all()
            or not table[["qualification_steps", "ads_steps", "witness_steps",
                          "initial_root_admission_steps"]].sum(axis=1).eq(CREDITS).all()):
        raise ValueError("Search arms do not reconcile to the common budget")
    witnesses = pd.read_csv(directory / "pooled_collision_witnesses.csv", low_memory=False)
    if (not witnesses.outcome_hash.is_unique or len(witnesses) != record["pooled_distinct_collision_witnesses"]
            or witnesses.root_id.nunique() != record["pooled_distinct_collision_roots"]):
        raise ValueError("The deduplicated search summary differs from its witnesses")
    return record


if __name__ == "__main__":
    print(verify()["status"])
