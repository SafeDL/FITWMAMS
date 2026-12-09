"""Audit nonzero-prefix safe alternatives on the read-only historical and development cases."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from ads.common.instances import file_hash
from ads.flow_planner.rounD.experiment_paths import INDEPENDENT, OUTPUT, ROOT
from ads.flow_planner.rounD.offroad_witness import verify_response
from tools.artifact_paths import read_artifact_json

DEST = OUTPUT / "offroad_repair"
STORAGE = INDEPENDENT.parent / "offroad_repair/execution"


def historical():
    panel = read_artifact_json(INDEPENDENT / "sealed_panels.json")
    tasks = []
    for cohort, cases in {**panel["cohorts"], "recorded": panel["recorded"]}.items():
        before, after = [
            pd.read_csv(INDEPENDENT / f"{arm}_{cohort}.csv").set_index("instance_id")
            for arm in ("Official", "Tail-Repaired")
        ]
        if not before.index.equals(after.index):
            raise ValueError("Historical arms have different instances")
        by_id = {row["instance_id"]: row for row in cases}
        for identity in after.index[after.offroad & ~before.violation]:
            row, case = after.loc[identity], by_id[identity]
            trace = ROOT / row.trace
            if file_hash(trace) != row.trace_sha256:
                raise ValueError(f"Historical trace changed for {identity}")
            tasks.append((dict(case, root_id=case.get("root_id", identity)), trace))
    if len(tasks) != 109:
        raise ValueError("Historical offroad transition count changed")
    return tasks


def run_one(task):
    pool, case, trace = task
    dest = STORAGE / pool / "suffixes"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (case["instance_id"] + ".json")
    recorded = pool == "historical" and case["source"] == "recorded"
    cached = json.loads(path.read_text()) if path.exists() else None
    if cached and (not recorded or cached.get("prehistory") == "route_generated_blas32"):
        row = cached
        if (
            row["trace_sha256"] != file_hash(trace)
            or row["verified"]
            and file_hash(Path(row["witness"])) != row["witness_sha256"]
        ):
            raise ValueError("Cached suffix audit does not match its source")
        return row
    with threadpool_limits(32 if recorded else 1, user_api="blas"):
        row = verify_response(
            case, trace, dest, budget=12 * 2 * 149 * 4, compare_responses=False, generated_history=recorded
        )
    if recorded:
        row["prehistory"] = "route_generated_blas32"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(row, indent=2) + "\n")
    temp.replace(path)
    return row


def run(pool, tasks, workers):
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(run_one, ((pool, case, trace) for case, trace in tasks)))
    rows = [{k: v for k, v in row.items() if k not in ("trials", "decisions")} for row in results]
    path = DEST / pool / "same_prefix_outcomes.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"{pool} paired alternatives: {sum(r['verified'] for r in results)} / {len(results)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--development", type=Path, help="JSON list of development case and trace records")
    args = parser.parse_args()
    if args.development:
        run(
            "development",
            [(r, Path(r["trace"])) for r in json.loads(args.development.read_text())],
            args.workers,
        )
    else:
        run("historical", historical(), args.workers)
