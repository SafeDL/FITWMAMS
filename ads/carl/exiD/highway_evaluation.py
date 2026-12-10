"""Report highway development evidence and run the once-sealed CaRL evaluation."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import pandas as pd
import torch
from scipy.stats import binom, binomtest

from ads.carl.exiD.highway_base import arm_weight
from ads.carl.exiD.highway_history import ARCHIVE, HISTORY_RECEIPT, ROOT, historical_snapshot
from ads.carl.exiD.highway_panel import entries
from ads.carl.exiD.independent_evaluation import contact_timing, evaluate, finish, paired_playback
from ads.carl.exiD.independent_seal import approved_weights, seal
from ads.carl.exiD.ramp_cohort import WORLD
from ads.carl.exiD.native_paired_evidence import plot
from ads.common.native_policy_evaluation import ARMS
from ads.common.new_ads_cases import freeze
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.shared.recording_split import sha256


def paired_tables(directory):
    report = json.loads((directory / "paired_results.json").read_bytes())
    tables = {}
    for arm in ARMS:
        path = directory / (arm + ".csv")
        if sha256(path) != report["tables"][arm]:
            raise ValueError(f"Paired table differs from the rollout receipt for {arm}")
        t = pd.read_csv(path).set_index("instance_id", verify_integrity=True).sort_index()
        if t.source.value_counts().to_dict() != report["counts"]:
            raise ValueError(f"Reported allocation differs from the outcome table for {arm}")
        tables[arm] = t
    return report, tables


def report_endpoints(directory, report, tables):
    records = []
    for layer, n in report["counts"].items():
        for arm in ARMS:
            rows = tables[arm].query("source == @layer")
            for metric in ("violation", "collision", "offroad"):
                count = int(rows[metric].sum())
                ci = binomtest(count, n).proportion_ci(method="exact")
                records.append(dict(layer=layer, arm=arm, endpoint=metric, windows=n, events=count,
                                    rate=count/n, lower_95=ci.low, upper_95=ci.high))
    pd.DataFrame(records).to_csv(directory / "endpoint_rates.csv", index=False)
    contacts = contact_timing(tables)
    for (layer, _), cells in contacts.groupby(["source", "reference"]):
        if cells.pairs.sum() != report["counts"][layer]:
            raise ValueError("Early-contact diagnostic does not cover all pairs")
    contacts.to_csv(directory / "early_contact_pairs.csv", index=False)
    outputs = ["endpoint_rates.csv", "early_contact_pairs.csv"]
    if "recorded" in report["counts"]:
        # Recording windows can overlap. In addition to the window-level
        # description, treat each withheld recording as a single comparison.
        rows = []
        for arm in ARMS[:2]:
            before = tables[arm].query("source == 'recorded'")
            for metric in ("violation", "collision", "offroad"):
                diff = tables[ARMS[2]].loc[before.index, metric].astype(int) - before[metric].astype(int)
                rates = diff.groupby(before.recording_id).mean().sort_values()
                n = len(rates)
                if n != 15:
                    raise ValueError("Held-out recording coverage differs from the assigned 15 recordings")
                lower = max(i for i in range(n//2) if 2*binom.cdf(i, n, .5) <= .05)
                added, removed = int((rates > 0).sum()), int((rates < 0).sum())
                p = float(binomtest(added, added + removed).pvalue) if added + removed else 1.
                rows.append(dict(reference=arm, endpoint=metric, recordings=n, improved=removed,
                                 equal=n-added-removed, worsened=added, median_rate_change=rates.median(),
                                 lower_95=rates.iloc[lower], upper_95=rates.iloc[-lower-1], sign_test_p=p))
        pd.DataFrame(rows).to_csv(directory / "recording_paired_changes.csv", index=False)
        outputs.append("recording_paired_changes.csv")
    freeze(directory / "endpoint_evidence.json", dict(
        paired_results_sha256=sha256(directory / "paired_results.json"),
        file_sha256={name: sha256(directory / name) for name in outputs},
        rate_interval="Two-sided 95% Clopper-Pearson.",
        paired_change="See paired_results.json for conservative exact paired intervals and two-sided exact McNemar tests.",
        recording_unit="Window rates describe the frozen recordings. Recording summaries use the median within-recording rate change, a binomial order-statistic interval and a two-sided sign test excluding ties.",
        contact_cutoff="Any first contact at or before physics frame 20 (0.8 s). All windows remain in main rates.",
    ))


def development(stage, device):
    directory = ROOT / stage / "development"
    report, tables = paired_tables(directory)
    if report["counts"] != {"tail": 448, "natural": 448}:
        raise ValueError("Expected complete three-arm development tables for 448 + 448 pairs")
    report_endpoints(directory, report, tables)
    plot(directory, "exiD", "development")
    obs = Observations("exiD", WORLD)

    def select(chosen):
        for entry in entries(obs):
            meta = entry[0]
            key = meta["instance_id"]
            if key in chosen:
                base = tables["Base"].loc[key]
                if (base.source != meta["source"] or base.root_sha256 != meta["root_sha256"]
                        or base.exogenous_sha256 != meta["exogenous_sha256"]):
                    raise ValueError(f"Playback identity differs from the development table at {key}")
                yield entry

    weights = {arm: arm_weight(ROOT, stage, arm) for arm in ARMS}
    paired_playback("carl", device, obs, directory, weights, tables, select, "development")


def run_shard(stage, arm, shard, shards, device):
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        evaluate("carl", stage, arm, shard, shards, device, root=ROOT)


def batch(stage, device, workers, requested_shards):
    approved_weights(ROOT, stage)
    directory = ROOT / "independent"
    if not (directory / "sealed_panel.json").is_file():
        raise ValueError("The independent panel must be sealed before running a batch")
    prior = {json.loads(path.read_bytes())["shards"] for path in directory.glob("windows/*/protocol.json")}
    if len(prior) > 1 or (requested_shards is not None and prior and requested_shards not in prior):
        raise ValueError("Resume the original shard allocation; concurrency may change between runs")
    shards = requested_shards if requested_shards is not None else next(iter(prior), 16)
    if workers < 1 or shards < 1:
        raise ValueError("Workers and shards must be positive")
    with ProcessPoolExecutor(max_workers=min(workers, len(ARMS)*shards), mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(run_shard, stage, arm, shard, shards, device): (arm, shard)
                for shard in range(shards) for arm in ARMS}
        try:
            for job in as_completed(jobs):
                job.result()
                print("Finished", *jobs[job], "of", shards, flush=True)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("history", "development", "seal", "evaluate", "batch", "summarize"))
    parser.add_argument("--stage", choices=("repair", "targeted_repair"), default="repair")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, help="Fixed assignment, independent of the worker count")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.operation == "evaluate" and not args.arm:
        parser.error("evaluate requires --arm")
    if (args.stage == "repair" and args.operation in ("evaluate", "batch", "summarize")
            and (ROOT / "independent/acceptance.json").is_file()):
        from ads.comparison.frozen_safety import lanelet_evidence

        report, _, accepted = lanelet_evidence("exiD")
        print({"counts": report["counts"], "model_accepted": accepted})
        return
    if args.operation == "history":
        print(json.dumps(historical_snapshot(), indent=2))
    elif args.operation == "development":
        development(args.stage, args.device)
    elif args.operation == "seal":
        historical_snapshot()
        seal("carl", args.stage, args.device, args.workers, root=ROOT,
             historical=ARCHIVE, historical_receipt=HISTORY_RECEIPT)
    elif args.operation == "evaluate":
        evaluate("carl", args.stage, args.arm, args.shard, args.shards or 1, args.device, root=ROOT)
    elif args.operation == "batch":
        batch(args.stage, args.device, args.workers, args.shards)
    else:
        finish("carl", args.stage, args.device, root=ROOT)
        output = ROOT / "independent"
        report_endpoints(output, *paired_tables(output))


if __name__ == "__main__":
    main()
