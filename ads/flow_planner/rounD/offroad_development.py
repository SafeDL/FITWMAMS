"""Run the released policy on isolated mechanism-diagnosis roots before any training."""

import argparse
from collections import Counter
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd

from ads.common.instances import file_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.reporting import write_json
from ads.flow_planner.rounD.conditional_repair import OFFICIAL, REPAIRED, load_policy
from ads.flow_planner.rounD.gate_a import make_world, world_setup
from ads.flow_planner.rounD.gate_a_flow import observe
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.flow_planner.rounD.offroad_panel import BLOCK, COHORTS, EXPERIMENT, MECHANISM_SIZE, STORE
from ads.flow_planner.rounD.offroad_replay import RecordingTracker, plan_arrays
from ads.flow_planner.rounD.planner import rollout_policy
from ads.flow_planner.rounD.rollout import clean_before, save_rollout
from process_dataset.rounD.config import SEED
from tools.artifact_paths import read_artifact_json

DEVELOPMENT = EXPERIMENT / "development"


def execute(cases, policy, *, official=False):
    entries = [load_entry(case) for case in cases]
    for item, _, _ in entries:
        item.update(policy_mode="development", policy_seed=SEED, policy_random_id=item["instance_id"])
    worlds, _ = rollout_policy(
        entries,
        world_setup()[0],
        policy,
        world_factory=make_world,
        observer=observe,
        tracker_factory=RecordingTracker,
    )
    outcomes = []
    for case, world in zip(cases, worlds, strict=True):
        summary = world.summary()
        if not summary["finite"]:
            raise FloatingPointError(case["instance_id"])
        identity = case["instance_id"]
        row = dict(
            case,
            **summary,
            world_valid_prefix=clean_before(world),
            policy_stream=PolicyRandomContext(policy.algorithm, SEED, "development", identity).identity,
        )
        if official or summary["offroad"]:
            folder = STORE / "development" / "failures" / identity
            if official:
                folder = folder / "official"
            folder.mkdir(exist_ok=True, parents=True)
            trace, plans = folder / "trace.npz", folder / "plans.npz"
            save_rollout(trace, world)
            np.savez_compressed(plans, **plan_arrays(world))
            row.update(
                trace=str(trace),
                trace_sha256=file_hash(trace),
                plans=str(plans),
                plans_sha256=file_hash(plans),
            )
        outcomes.append(row)
    return outcomes


def run():
    policy = load_policy(REPAIRED, "cuda")
    failures = []
    for offset in range(0, MECHANISM_SIZE, BLOCK):
        for source in COHORTS:
            stem = f"roots-{offset:05d}.json"
            ledger = DEVELOPMENT / "admission" / source / stem
            while not ledger.exists():
                sleep(2)
            path = DEVELOPMENT / "execution" / source / stem
            if path.exists():
                block = read_artifact_json(path)
                if block["admission_sha256"] != file_hash(ledger):
                    raise ValueError(f"Admission changed since development rollout: {ledger}")
                rows = block["outcomes"]
            else:
                rows = execute(read_artifact_json(ledger)["cases"], policy)
                write_json(path, dict(admission_sha256=file_hash(ledger), outcomes=rows))
            failures.extend(row for row in rows if row["offroad"])
            write_json(DEVELOPMENT / "failures.json", failures)
            print(source, offset, "offroad total", len(failures), flush=True)


def diagnose():
    from ads.flow_planner.rounD.offroad_diagnosis import diagnose_arm

    output = []
    for row in read_artifact_json(DEVELOPMENT / "failures.json"):
        _, scene, _ = load_entry(row)
        trace, plans = Path(row["trace"]), Path(row["plans"])
        if file_hash(trace) != row["trace_sha256"] or file_hash(plans) != row["plans_sha256"]:
            raise ValueError(f"Development capture changed for {row['instance_id']}")
        with np.load(trace) as archive, np.load(plans) as capture:
            frames, summary = diagnose_arm(
                scene,
                archive,
                dict(capture),
                clean_prefix=row["world_valid_prefix"],
                conflict_frame=row["conflict_frame"] if row["conflict_frame"] is not None else -1,
                deviated_frame=row["deviated_frame"] if row["deviated_frame"] is not None else -1,
            )
        frames.to_csv(trace.with_name("frame_measures.csv"), index=False)
        output.append(
            dict(
                instance_id=row["instance_id"],
                source=row["source"],
                collision=row["collision"],
                clean_full=not row["background_collision"] and not row["background_offroad"],
                frame_measures=str(trace.with_name("frame_measures.csv")),
                **summary,
            )
        )
    pd.DataFrame(output).to_csv(DEVELOPMENT / "attribution.csv", index=False)


def official_comparison():
    cases = read_artifact_json(DEVELOPMENT / "failures.json")
    records = []
    cache = DEVELOPMENT / "official_comparison.json"
    previous = read_artifact_json(cache) if cache.is_file() else []
    known = {r["instance_id"]: r for r in previous}
    pending = [r for r in cases if r["instance_id"] not in known]
    if pending:
        policy = load_policy(OFFICIAL, "cuda")
        for start in range(0, len(pending), BLOCK):
            selected = [
                {
                    k: row[k]
                    for k in (
                        "instance_id",
                        "source",
                        "root_id",
                        "sha256",
                        "path",
                        "physical_key",
                        "reference_identity",
                        "exogenous_reference_id",
                    )
                }
                for row in pending[start : start + BLOCK]
            ]
            known.update({r["instance_id"]: r for r in execute(selected, policy, official=True)})
    for case in cases:
        record = known[case["instance_id"]]
        if record["policy_stream"] != case["policy_stream"] or record["sha256"] != case["sha256"]:
            raise ValueError("Paired development arms disagree on scene or decision stream")
        records.append(record)
    write_json(cache, records)


def seal_mechanism_gate():
    attribution = pd.read_csv(DEVELOPMENT / "attribution.csv")
    suffix = pd.read_csv(DEVELOPMENT / "same_prefix_outcomes.csv")
    official = pd.DataFrame(read_artifact_json(DEVELOPMENT / "official_comparison.json"))
    official["official_endpoint"] = np.select(
        [official.offroad & official.collision, official.offroad, official.collision],
        ["offroad_and_collision", "offroad", "collision"],
        default="safe",
    )
    result = attribution.merge(
        suffix[["instance_id", "verified", "start", "full_horizon", "prefix_exact"]],
        on="instance_id",
        validate="one_to_one",
    )
    result = result.merge(
        official[["instance_id", "official_endpoint"]], on="instance_id", validate="one_to_one"
    )
    if len(result) != len(read_artifact_json(DEVELOPMENT / "failures.json")):
        raise ValueError("Attribution, paired comparison or suffix proof missing")
    # One row per generated root. Successful full-horizon matching prefixes must start after zero.
    if (
        not result.loc[result.verified, "start"].gt(0).all()
        or not result.loc[result.verified, "full_horizon"].eq(149).all()
        or not result.loc[result.verified, "prefix_exact"].eq(True).all()
    ):
        raise ValueError("Invalid nonzero reached-state proof")
    output = {}
    for key, group in result.groupby("mechanism"):
        hit = group[group.verified & group.admissible_geometry & group.clean_full & group.clean_prefix]
        output[key] = {
            "roots": len(group),
            "official_endpoints": dict(Counter(group.official_endpoint)),
            "verified_suffixes": len(hit),
            "verified_terminal_lanes": sorted(map(int, hit.lane_id.unique())),
            "verified_official_safe": int(hit.official_endpoint.eq("safe").sum()),
            "passes": len(hit) >= 10 and hit.lane_id.nunique() >= 2,
        }
    current = [
        r for path in DEVELOPMENT.glob("execution/*/*.json") for r in read_artifact_json(path)["outcomes"]
    ]
    counts = dict(Counter(r["source"] for r in current))
    if (
        counts != dict.fromkeys(COHORTS, MECHANISM_SIZE)
        or len({r["root_id"] for r in current}) != 2 * MECHANISM_SIZE
    ):
        raise ValueError("Development execution is incomplete or contains duplicate roots")
    write_json(
        DEVELOPMENT / "mechanism_gate.json",
        {
            "cases": counts,
            "current_offroad": dict(Counter(r["source"] for r in current if r["offroad"])),
            "mechanisms": output,
            "diagnostic_scope": "development, generated roots; conditional on current offroad",
            "inputs": {
                name: file_hash(DEVELOPMENT / name)
                for name in (
                    "allocation.json",
                    "failures.json",
                    "official_comparison.json",
                    "attribution.csv",
                    "same_prefix_outcomes.csv",
                    "admission_audit.json",
                )
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", nargs="?", default="execute", choices=("diagnose", "official", "execute", "seal")
    )
    {"diagnose": diagnose, "official": official_comparison, "execute": run, "seal": seal_mechanism_gate}[
        parser.parse_args().action
    ]()
