"""Evaluate independently seeded CaRL repair weights on the sealed generated exiD panels."""

import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from ads.carl.exiD.highway_development import evaluate_entries
from ads.carl.exiD.highway_evaluation import paired_tables
from ads.carl.exiD.highway_training import ROOT, STABILITY_OUTPUT, STABILITY_SEEDS, UPDATES, read
from ads.carl.exiD.independent_evaluation import cases, open_seal
from ads.carl.exiD.ramp_cohort import WORLD
from ads.carl.lanelet import CaRLLanelet
from ads.common.cross_domain_admission import content_digest
from ads.common.native_policy_evaluation import ARMS
from ads.common.native_repair_world import runtime_hash
from ads.common.new_ads_admission import world_assets
from ads.common.new_ads_cases import freeze
from ads.common.reporting import paired_binary_difference_ci
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import relocated_source_digest

INDEPENDENT = ROOT / "independent"
REPAIRED = ARMS[2]
COHORTS = ("tail", "natural")
IDENTITY = ["instance_id", "root_sha256", "exogenous_sha256", "source"]
ENDPOINTS = ["violation", "collision", "offroad"]
OUTCOMES = [*ENDPOINTS, "progress_m", "mean_speed_mps", "physical_steps", "world_valid_prefix",
            "first_contact_frame", "first_offroad_frame", "official_fallbacks"]


def replicate(seed):
    folder = STABILITY_OUTPUT / str(seed)
    protocol = folder / "paired_training.json"
    receipt = read(folder / REPAIRED / "receipt.json")
    weight = folder / REPAIRED / "weights.pth"
    recipe = read(protocol)
    if (receipt["protocol_sha256"] != sha256(protocol) or receipt["updates"] != UPDATES
            or receipt["weights_sha256"] != sha256(weight) or recipe["seed"] != seed
            or recipe["original_training_sha256"] != sha256(ROOT / "repair/paired_training.json")
            or recipe["arms"] != [REPAIRED] or recipe["inference_shield"]
            or receipt["loss_sha256"] != sha256(folder / REPAIRED / "training_loss.csv")
            or receipt["monitor_sha256"] != sha256(folder / REPAIRED / "val_monitor.csv")
            or any(recipe[name] != sha256(folder / f"{name}.json") for name in ("keep_stream", "correction_stream"))):
        raise ValueError(f"Invalid exiD replicate at training seed {seed}")
    return weight


def validate_pairs(frame, expected):
    keyed = frame.set_index("instance_id", verify_integrity=True).sort_index()
    if not keyed[IDENTITY[1:]].equals(expected):
        raise ValueError("Outcomes do not cover the assigned root and exogenous stream pairs")
    if (not all(pd.api.types.is_bool_dtype(keyed[field]) for field in ENDPOINTS)
            or not keyed.violation.equals(keyed.collision | keyed.offroad)
            or not keyed.official_fallbacks.eq(0).all()
            or not np.isfinite(keyed[["progress_m", "mean_speed_mps"]].to_numpy()).all()):
        raise ValueError("Invalid paired safety or motion outcomes")
    return keyed


def partition(identity, shards):
    return int(content_digest(identity), 16) % shards


def evaluate_shard(seed, shard, shards, members, panel, device):
    folder = STABILITY_OUTPUT / str(seed) / "shards"
    destination = folder / f"{shard:03d}.csv"
    receipt = destination.with_suffix(".json")
    if receipt.is_file():
        if read(receipt)["table_sha256"] != sha256(destination):
            raise ValueError(f"Frozen safety rows changed at {destination}")
        validate_pairs(pd.read_csv(destination), members)
        return seed, shard, len(members)

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        obs = Observations("exiD", WORLD)
        assets = world_assets(obs)
        policy = CaRLLanelet(device, checkpoint=replicate(seed))
        assigned = set(members.index)
        selected = cases("carl", obs, panel, INDEPENDENT / "sealed_references.npz", assigned.__contains__)
        results = []
        while batch := list(islice(selected, 16)):
            results.extend(evaluate_entries(batch, assets, policy, "final_test"))

    frame = validate_pairs(pd.DataFrame(results), members)
    temporary = destination.with_suffix(".part")
    frame[IDENTITY[1:] + OUTCOMES].to_csv(temporary)
    temporary.replace(destination)
    freeze(receipt, {
        "seed": seed,
        "shard": shard,
        "shards": shards,
        "windows": len(frame),
        "table_sha256": sha256(destination),
    })
    return seed, shard, len(frame)


def inputs(shards, device):
    approved, panel, reference = open_seal(ROOT, "repair")
    weights = {SEED: approved[REPAIRED], **{seed: replicate(seed) for seed in STABILITY_SEEDS}}
    weights_sha256 = {str(seed): sha256(path) for seed, path in weights.items()}
    if len(set(weights_sha256.values())) != len(weights):
        raise ValueError("The replicate seeds did not produce distinct weights")
    identity = pd.DataFrame([
        {"source": cohort, **{key: row[key] for key in IDENTITY[:3]}}
        for cohort in COHORTS for row in panel["panels"][cohort]
    ]).set_index("instance_id", verify_integrity=True).sort_index()[IDENTITY[1:]]
    if identity.source.value_counts().to_dict() != dict.fromkeys(COHORTS, 5000):
        raise ValueError("Expected the original 5,000 + 5,000 generated pairs")
    primary_protocol = read(INDEPENDENT / "windows" / "Base" / "protocol.json")
    runner = Path(evaluate_entries.__code__.co_filename)
    recorded_runner = relocated_source_digest(runner, primary_protocol["runner_rows_sha256"], dataset="exiD")
    if (primary_protocol["native_runtime_sha256"] != runtime_hash("exiD")
            or recorded_runner != sha256(runner)
            or primary_protocol["input_receipt"] != sha256(INDEPENDENT / "sealed_panel.json")
            or primary_protocol["purpose"] != "final_test"):
        raise ValueError("The seed study and the original experiment require the same frozen execution")
    freeze(STABILITY_OUTPUT / "evaluation_protocol.json", {
        "training_seeds": list(weights),
        "weights_sha256": weights_sha256,
        "panel_sha256": sha256(INDEPENDENT / "sealed_panel.json"),
        "reference_sha256": sha256(reference),
        "primary_protocol_sha256": sha256(INDEPENDENT / "windows" / "Base" / "protocol.json"),
        "primary_outcomes_sha256": sha256(INDEPENDENT / "paired_results.json"),
        "native_runtime_sha256": runtime_hash("exiD"),
        "device": device,
        "shards": shards,
    })
    return panel, identity


def summarize(members):
    def core(arm):
        return validate_pairs(primary[arm].loc[expected.index].reset_index(), expected)

    expected = pd.concat(members).sort_index()
    _, primary = paired_tables(INDEPENDENT)
    base = core("Base")
    frames = {SEED: core(REPAIRED)}
    paths = {}
    for seed in STABILITY_SEEDS:
        folder = STABILITY_OUTPUT / str(seed)
        chunks = []
        for i, assigned in enumerate(members):
            path = folder / "shards" / f"{i:03d}.csv"
            receipt = read(path.with_suffix(".json"))
            if receipt != {"seed": seed, "shard": i, "shards": len(members),
                           "windows": len(assigned), "table_sha256": sha256(path)}:
                raise ValueError(f"Invalid shard receipt at {path}")
            chunks.append(validate_pairs(pd.read_csv(path), assigned))
        frame = pd.concat(chunks).sort_index()
        output = folder / "outcomes.csv"
        frame.to_csv(output)
        frames[seed] = frame
        paths[str(seed)] = sha256(output)

    results = []
    for seed, candidate in frames.items():
        for cohort in COHORTS:
            before = base.loc[base.source.eq(cohort)]
            after = candidate.loc[before.index]
            both_safe = ~before.violation & ~after.violation
            for endpoint in ENDPOINTS:
                delta = after[endpoint].astype(int) - before[endpoint].astype(int)
                added, eliminated = int(delta.eq(1).sum()), int(delta.eq(-1).sum())
                lower, upper = paired_binary_difference_ci(delta)
                results.append({
                    "training_seed": seed, "cohort": cohort, "endpoint": endpoint,
                    "windows": len(delta), "base_events": int(before[endpoint].sum()),
                    "repaired_events": int(after[endpoint].sum()), "eliminated": eliminated, "added": added,
                    "change_pp": 100 * delta.mean(), "lower_95_pp": 100 * lower, "upper_95_pp": 100 * upper,
                    "mcnemar_exact_p": binomtest(added, added + eliminated).pvalue if added + eliminated else 1.0,
                    "both_safe_windows": int(both_safe.sum()),
                    "both_safe_progress_change_m": (after.progress_m - before.progress_m).loc[both_safe].mean(),
                })
    per_seed = STABILITY_OUTPUT / "paired_by_seed.csv"
    summary = STABILITY_OUTPUT / "violation_reduction.csv"
    data = pd.DataFrame(results)
    data.to_csv(per_seed, index=False)
    reduction = data.loc[data.endpoint.eq("violation")].assign(reduction_pp=lambda table: -table.change_pp)
    grouped = reduction.groupby("cohort", sort=False).reduction_pp.agg(["count", "mean", "min", "max"])
    grouped = grouped.rename(columns={"count": "seeds", "mean": "mean_reduction_pp",
                                      "min": "min_reduction_pp", "max": "max_reduction_pp"})
    grouped["range_pp"] = grouped.max_reduction_pp - grouped.min_reduction_pp
    grouped.to_csv(summary)
    freeze(STABILITY_OUTPUT / "evaluation_receipt.json", {
        "protocol_sha256": sha256(STABILITY_OUTPUT / "evaluation_protocol.json"),
        "new_outcomes_sha256": paths,
        "paired_by_seed_sha256": sha256(per_seed),
        "violation_reduction_sha256": sha256(summary),
    })
    print(grouped.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("evaluate", "summarize"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--shards", type=int, default=32)
    args = parser.parse_args()
    if args.workers < 1 or not 1 <= args.shards <= 64:
        parser.error("workers must be positive and shards must be between 1 and 64")
    STABILITY_OUTPUT.mkdir(parents=True, exist_ok=True)
    with (STABILITY_OUTPUT / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        panel, identity = inputs(args.shards, "cpu")
        partitions = identity.index.map(lambda key: partition(key, args.shards))
        members = [identity.loc[partitions == i] for i in range(args.shards)]
        if args.action == "evaluate":
            from concurrent.futures import as_completed

            with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
                jobs = []
                for seed in STABILITY_SEEDS:
                    (STABILITY_OUTPUT / str(seed) / "shards").mkdir(exist_ok=True)
                    for i, assigned in enumerate(members):
                        jobs.append(pool.submit(evaluate_shard, seed, i, args.shards, assigned, panel, "cpu"))
                for job in as_completed(jobs):
                    print("Finished training seed, shard, windows", *job.result(), flush=True)
        summarize(members)


if __name__ == "__main__":
    main()
