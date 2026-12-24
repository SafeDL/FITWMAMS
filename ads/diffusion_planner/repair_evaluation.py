"""Shared closed-loop episode execution, paired statistics, and acceptance verdicts."""

import csv
from pathlib import Path

import numpy as np

from ads.common import batch_evaluation
from ads.common.nuplan.policy import NonFiniteTrajectoryError
from ads.common.randomness import PolicyRandomContext
from ads.failure_search.paired_statistics import binary_summary
from ads.failure_search.repair_comparison_search import SEED

METRICS = ("collision", "offroad", "collision_or_offroad", "stalled", "avoidable_stop", "sustained_low_speed")


def run_case(job):
    # The batch evaluator verifies cached hashes and atomically commits each individual record.
    path, directory, purpose = job
    failures = []
    for attempt in range(2):
        dest = Path(directory) if attempt == 0 else Path(directory) / "same_input_retry"
        dest.mkdir(parents=True, exist_ok=True)
        try:
            entry = batch_evaluation.execute((path, dest, True))
        except (OSError, FloatingPointError, NonFiniteTrajectoryError, RuntimeError) as error:
            failures.append(f"{type(error).__name__}: {error}")
            continue
        r = entry["record"]
        expected = PolicyRandomContext("diffusion_planner", SEED, purpose, r["instance_hash"])
        if r["instance_hash"] != Path(path).stem and Path(path).name != "instance.npz":
            raise ValueError("Wrong saved episode identity")
        if r["policy_stream_id"] != expected.identity:
            raise ValueError("Wrong planning noise realization")
        reasons = entry["traffic_qualification"]["reasons"]
        if (not r["numerical_valid"] or not r["environment_valid"]
                or ("incomplete_execution" in reasons and not r["safety_failure"])):
            failures.append(f"Invalid numeric, initial or incomplete execution: {reasons}")
            continue
        return dict(record={**r, "collision_or_offroad": bool(r["collision"] or r["offroad"]),
                    "full_traffic_safe": entry["traffic_qualification"]["qualified"], "traffic_reasons": reasons,
                    "trace": entry["trajectory"], "trace_sha256": entry["trajectory_sha256"]}, retry_errors=failures)
    return dict(missing=failures)


def paired_comparison(rows, reference_name, candidate, common):
    summaries, worst = {}, {}
    for metric in METRICS:
        before = [rows[reference_name][i]["record"][metric] for i in common]
        after = [rows[candidate][i]["record"][metric] for i in common]
        if before:
            s = binary_summary(before, after)
            s.update(persistent=s["before"] - s["repaired"], both_safe=len(before) - s["before"] - s["added"],
                     repair_rate=s["repaired"] / s["before"] if s["before"] else None,
                     added_rate=s["added"] / (len(before) - s["before"]) if len(before) > s["before"] else None)
            summaries[metric] = s
        adverse = [[bool(item["record"][metric]) if "missing" not in item else fallback for item in rows[arm]]
                   for arm, fallback in ((reference_name, False), (candidate, True))]
        worst[metric] = binary_summary(*adverse)
    exits = sum(rows[reference_name][i]["record"]["collision"] and not rows[candidate][i]["record"]["collision"]
                and rows[candidate][i]["record"]["offroad"] for i in common)
    progress = {k: float(np.mean([rows[k][i]["record"]["progress_m"] for i in common]))
                for k in (reference_name, candidate)} if common else {}
    return dict(valid_pairs=len(common), missing_pairs=len(rows[candidate]) - len(common), metrics=summaries,
                worst_case=worst, avoided_collision_but_offroad=exits, mean_progress_m=progress)


def write_pairs(path, identities, arms):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        fields = (*METRICS, "progress_m", "npc_collision", "physics_steps", "missing")
        writer.writerow(["instance_id", "root", "exogenous_sha256", "policy_stream_id",
                         *[f"{arm}_{f}" for arm in arms for f in fields]])
        for i, identity in enumerate(identities):
            values = []
            for outcomes in arms.values():
                item = outcomes[i]
                rec = item["record"] if "missing" not in item else {}
                values.extend([rec.get(f) for f in fields[:-1]] + [" | ".join(item.get("missing", []))])
            stream_id = PolicyRandomContext("diffusion_planner", SEED, "final_test", identity["instance_id"]).identity
            writer.writerow([identity["instance_id"], identity["root"], identity["exogenous_sha256"], stream_id, *values])
    temp.replace(path)
