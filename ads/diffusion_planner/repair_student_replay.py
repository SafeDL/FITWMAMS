"""Parallel closed-loop replay helpers for action-aligned Diffusion Planner repair."""

import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from ads.common import batch_evaluation
from ads.common.instances import file_hash
from ads.diffusion_planner.repair_cohorts import WORK, read, save_once, verify
from ads.diffusion_planner.repair_evaluation import paired_comparison, run_case


REPLAY_WORK = WORK / "action_aligned"
RUN = "diffusion_planner_action_aligned"


def danger_identities(panel):
    identities = []
    for ref in panel:
        row = read(verify(ref))
        if not row["qualified"] or file_hash(row["instance_path"]) != row["instance_sha256"]:
            raise ValueError("Changed or unqualified dangerous input")
        identities.append(dict(path=row["instance_path"], file_sha256=row["instance_sha256"],
                               instance_id=row["instance_id"], root=row["root_id"],
                               exogenous_sha256=row["exogenous_sha256"]))
    return identities


def replay(settings, identities, model, arm, purpose, panel):
    directory = REPLAY_WORK / "replay" / panel / arm
    directory.mkdir(parents=True, exist_ok=True)
    spec = dict(model=model, settings=settings, purpose=purpose, inputs=identities)
    save_once(directory / "contract.json", spec)
    ledger = REPLAY_WORK / "replay" / "usage.sqlite"
    jobs = [(r["path"], directory, purpose) for r in identities]
    results = []
    with ProcessPoolExecutor(max_workers=settings["runtime"]["workers"],
                             mp_context=multiprocessing.get_context("spawn"),
                             initializer=batch_evaluation.initialize,
                             initargs=(settings, "diffusion_planner", str(verify(model)), ledger, purpose)) as pool:
        for i, (expected, outcome) in enumerate(zip(identities, pool.map(run_case, jobs), strict=True), 1):
            r = outcome.get("record")
            if r and (r["instance_hash"], r["root_sample_id"]) != (expected["instance_id"], expected["root"]):
                raise ValueError("Runtime instance differs from frozen input")
            results.append(outcome)
            if i % 64 == 0 or i == len(jobs):
                print(f"{panel} {arm}: {i}/{len(jobs)}", flush=True)
    save_once(directory / "outcomes.json", results)
    return results


def compare(identities, compared):
    common = []
    for i, (original, candidate) in enumerate(zip(compared["official"], compared["student"], strict=True)):
        a, b = original.get("record"), candidate.get("record")
        if a and b:
            for key in ("assets_hash", "policy_stream_id", "physics_dt_s"):
                if a.get(key) != b.get(key):
                    raise ValueError(f"Pair differs in {key}")
            common.append(i)
    paired = paired_comparison(compared, "official", "student", common)
    per_root = {}
    for i in common:
        original, candidate = [compared[k][i]["record"] for k in ("official", "student")]
        counts = per_root.setdefault(identities[i]["root"], Counter())
        counts["pairs"] += 1
        counts["collision_original"] += original["collision"]
        counts["collision_candidate"] += candidate["collision"]
        counts["clean_repair"] += bool(original["collision"] and candidate["full_traffic_safe"])
    paired.update(per_root=per_root, clean_repaired_roots=sum(r["clean_repair"] > 0 for r in per_root.values()))
    return paired
