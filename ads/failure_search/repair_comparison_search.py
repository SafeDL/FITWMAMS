"""Run the two frozen, cost-matched search comparisons on the published world."""

import argparse
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from ads.common.evaluation import WorldEvaluator
from ads.common.instances import GeneratedSource, file_hash
from ads.common.nuplan.assets import official_path
from ads.common.randomness import named_stream
from ads.common.reporting import write_json
from ads.common.setup import REPO_ROOT, load_policy, load_world
from ads.failure_search.paired_audit import audit
from ads.failure_search.paired_engine import PairedConfig, PairedSearch
from ads.failure_search.paired_runtime import (
    RESULTS_ROOT,
    append_record,
    snapshot_sources,
)
from ads.failure_search.paired_state import BudgetExceeded, GainConfig, ResourceCaps
from tools.artifact_paths import read_artifact_json as read

OUTPUT = REPO_ROOT / "results/ads/highD/failure_search/runs"
SETTINGS = REPO_ROOT / "ads/configs/highd.yaml"
PRODUCTION = RESULTS_ROOT / "full_budget_search"
ALGORITHMS = ("diffusion_planner", "carl")
METHODS = ("uniform", "allocated")
SEED = 20260926


def checkpoint(algorithm):
    return (official_path(algorithm) if algorithm == ALGORITHMS[0]
            else REPO_ROOT / "ads/carl/artifacts/official.pth")


def read_journal(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def contract(output):
    target = output / "search_protocol.json"
    if target.exists():
        return read(target)
    historical = read(PRODUCTION / "protocol.json")
    recorded = read(PRODUCTION / "report.json")
    prior_times = []
    for job in recorded["jobs"]:
        repeat = job["repetition"]
        record = read(PRODUCTION / f"repeat_{repeat}/runtime.json")
        prior_times.append(max(
            record["additional_active_wall_s"],
            job["resources"]["wall_s"] + job["resources"]["overhead_wall_s"],
        ))
    settings = yaml.safe_load(SETTINGS.read_text())
    sampler, _, _, assets = load_world(settings)
    del sampler
    paths = {a: checkpoint(a) for a in ALGORITHMS}
    carl = read(paths["carl"].with_suffix(".json"))
    if file_hash(paths["carl"]) != carl["sha256"]:
        raise ValueError("official CaRL checkpoint differs from its published digest")
    jobs = []
    for algorithm in ALGORITHMS:
        for repeat, old in enumerate(historical["jobs"]):
            # Alternate the process order within pairs and across architectures.
            order = METHODS[::(-1 if (repeat + ALGORITHMS.index(algorithm)) % 2 else 1)]
            for method in order:
                name = f"{algorithm}/repeat_{repeat}/{method}"
                group = f"{algorithm}_repeat_{repeat}"
                config = PairedConfig(
                    method="risk_subset", initial_samples=64, elite_fraction=.25,
                    standard_joint_fraction=.2 if method == "allocated" else 0.,
                    semantic_trial=True, operator_feedback=method == "allocated",
                    seed=named_stream("search_source_and_carl", group + "_chain"),
                    allow_safe_stop=True, generation_physics_limit=149,
                )
                jobs.append(dict(name=name, algorithm=algorithm, method=method, repetition=repeat,
                                 config=asdict(config), caps=old["caps"],
                                 active_cap_s=900 * math.ceil((prior_times[repeat] + 300) / 900),
                                 stream=named_stream("search_source_and_carl", group + "_world")))
    sources = snapshot_sources()
    plan = dict(schema="paired_search_source_and_carl_v1", master_seed=SEED,
                settings_sha256=file_hash(SETTINGS),
                history={name: file_hash(PRODUCTION / name) for name in ("protocol.json", "report.json")},
                prior_active_search_s=prior_times, world=assets,
                policies={a: file_hash(path) for a, path in paths.items()},
                model_args_sha256=file_hash(paths["diffusion_planner"].with_name("args.json")),
                search_sources=sources, jobs=jobs,
                reuse=dict(search_prefixes=0, weights=0,
                           reason="Full-window qualification permits safe stops and checks precontact traffic. Legacy search credit and training sets differ."),
                wall_rule="Sequential jobs on one GPU. Active spending includes launch, persistence and independent audit. Calls already in progress can settle after the cap. Common output prefix uses the smaller completed total, bounded by the preset cap.",
                cap_rule="Historical production hard call caps. Count generation acceptance checks in the same physics cap. Wall cap is the larger of measured additional or historical attempt time, plus 300 s, rounded up to 900 s.")
    write_json(target, plan)
    return read(target)


def run_job(output, name):
    launched = float(os.environ.get("FITWMAMS_SEARCH_LAUNCHED", time.perf_counter()))
    lockfile = output / name / "lock"
    with lockfile.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_job(output, name, launched)


def _run_job(output, name, launched):
    protocol_path = output / "search_protocol.json"
    protocol = read(protocol_path)
    job = next(row for row in protocol["jobs"] if row["name"] == name)
    directory = output / name
    result_path = directory / "report.json"
    if result_path.exists():
        return read(result_path)
    if file_hash(SETTINGS) != protocol["settings_sha256"]:
        raise ValueError("frozen world settings changed")
    # Search dispatch and shared simulation sources are frozen. The downstream
    # training and reporting modules have independent execution contracts.
    dispatch = str(Path(__file__).resolve().relative_to(REPO_ROOT))
    if dispatch not in protocol["search_sources"]:
        raise ValueError(f"search execution source missing from frozen protocol: {dispatch}")
    for filename, digest in protocol["search_sources"].items():
        if filename.startswith(("ads/carl/repair_", "ads/carl/archive_development")):
            continue
        if filename.startswith(("ads/common/", "ads/carl/", "ads/common/nuplan/")) or filename in (
            dispatch, "ads/diffusion_planner/policy.py",
        ):
            if file_hash(REPO_ROOT / filename) != digest:
                raise ValueError(f"search execution source changed: {filename}")
    tree = directory / "search"
    commits_path = directory / "completion.jsonl"
    commits = read_journal(commits_path)
    resume = (tree / "configuration.json").exists()
    prior = commits[-1]["complete_active_wall_s"] if commits else 0.
    if resume and read(tree / "state.json")["attempt_count"] != len(commits):
        raise ValueError("incomplete paid attempt requires audit before continuation")
    torch.set_num_threads(1)
    settings = yaml.safe_load(SETTINGS.read_text())
    sampler, factory, evt, assets = load_world(settings)
    path = checkpoint(job["algorithm"])
    if (assets != protocol["world"]
            or file_hash(path) != protocol["policies"][job["algorithm"]]
            or (job['algorithm'] == ALGORITHMS[0]
                and file_hash(checkpoint(ALGORITHMS[0]).with_name("args.json"))
                != protocol["model_args_sha256"])):
        raise ValueError("frozen world or official ADS differs")
    evaluator = WorldEvaluator(load_policy(job["algorithm"], path, device=settings["runtime"]["device"]),
                               job["algorithm"], factory, evt,
                               purpose="search", seed=SEED, dependency_scope="full")
    source = GeneratedSource(sampler, assets, master_seed=SEED, purpose="search", stream=job["stream"])
    search = PairedSearch(source, evaluator, factory, tree, ResourceCaps(**job["caps"]),
                          config=PairedConfig(**job["config"]), resume=resume,
                          gain_config=GainConfig(**job["gains"]) if "gains" in job else None,
                          protocol_sha256=file_hash(protocol_path))
    search.calls.deadline = launched + job["active_cap_s"] - prior
    interrupted = False

    def pause_after_attempt(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, pause_after_attempt)
    signal.signal(signal.SIGINT, pause_after_attempt)
    start_path = directory / "segment_start.json"
    if start_path.exists():
        raise ValueError("prior process did not settle its active segment")
    append_record(directory / "segments.jsonl", dict(event="start", prior_active_wall_s=prior,
                  first_attempt=len(commits), startup_wall_s=time.perf_counter() - launched))
    write_json(start_path, dict(prior_active_wall_s=prior, first_attempt=len(commits)))
    status = "active_wall_cap"
    try:
        while time.perf_counter() < search.calls.deadline:
            limit = next((key for key, cap in job["caps"].items()
                          if search.resources.used[key] >= cap), None)
            if limit or interrupted:
                status = "paused" if interrupted else limit
                break
            try:
                row = search.step()
            except BudgetExceeded as error:
                status = str(error)
                break
            elapsed = prior + time.perf_counter() - launched
            append_record(commits_path, dict(attempt=row["attempt"],
                                            complete_active_wall_s=elapsed))
            n = search.resources.used["ads_executions"]
            if "original" in row and n % 64 == 0:
                print(f"{name} ADS={n} validated={len(search.archive.outputs)} "
                      f"known={len(search.archive.cells)} elapsed={elapsed:.1f}s", flush=True)
            if row["status"].startswith("global_budget_exhausted"):
                status = row.get("exhausted_resource", "verification_or_wall_cap")
                break
        search._checkpoint("paused" if interrupted else "budget_complete")
        checked = audit(tree)
        elapsed = prior + time.perf_counter() - launched
        report = dict(status="paused" if interrupted else "complete", stop_reason=status,
                      total_active_wall_s=elapsed, resources=dict(search.resources.used),
                      active_cap_s=job["active_cap_s"], audit=checked,
                      attempts_sha256=file_hash(tree / "attempts.jsonl"),
                      completions_sha256=file_hash(commits_path),
                      calls_sha256=file_hash(tree / "calls.jsonl"))
        append_record(directory / "segments.jsonl", dict(event="end", **report))
        write_json(directory / ("pause.json" if interrupted else "report.json"), report)
        start_path.unlink()
        return report
    finally:
        if start_path.exists():
            print(f"{name} has an unsettled active segment at {start_path}", file=sys.stderr)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "search.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1)
        protocol = contract(output)
        for job in protocol["jobs"]:
            directory = output / job["name"]
            if (directory / "report.json").is_file():
                continue
            directory.mkdir(parents=True, exist_ok=True)
            print(f"Starting {job['name']}", flush=True)
            subprocess.run([sys.executable, "-m", __spec__.name, "--output", str(output),
                            "--job", job["name"]],
                           check=True, env={**os.environ, "FITWMAMS_SEARCH_LAUNCHED": str(time.perf_counter())})
            if not (directory / "report.json").is_file():
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--job")
    args = parser.parse_args()
    if args.job:
        run_job(args.output, args.job)
    else:
        run(args.output)
