"""Run paired native HighwayEnv panels and evaluate early replication safeguards."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.common.cross_domain_admission import atomic_json
from ads.common.instances import file_hash
from ads.common.setup import REPO_ROOT, load_policy
from ads.common.world import FrozenWorldFactory
from ads.comparison.highD import braking, shield_attribution
from ads.comparison.highD.braking import CACHE, MODEL
from ads.comparison.highD.student_gate import passed
from ads.comparison.highD.student_stream import KEYS
from ads.failure_search.paired_statistics import binary_summary, mean_bootstrap

IDENTITY = [*KEYS, "stream"]
METRICS = ("violation", "collision", "offroad")
BATCH = 16


def initialize(paths):
    torch.set_num_threads(1)
    braking.factory = FrozenWorldFactory(
        REPO_ROOT / "hierarchical_world_model/config.yaml", device="cpu"
    )
    braking.models = {
        arm: load_policy(MODEL, p, device="cuda") for arm, p in paths.items()
    }


def execute(job):
    path, batch, purpose = job
    if path.exists():
        return
    for row in batch:
        if file_hash(CACHE / (row["instance"] + ".npz")) != row["file_sha256"]:
            raise ValueError("Cache changed")
    rows, _ = braking.execute(batch, audit=False, purpose=purpose)
    roster = {r["instance"]: r for r in batch}
    for row in rows:
        target = roster[row["instance"]]
        if target["root"] != row["root"] or target["stream"] != row["stream"]:
            raise ValueError("Policy stream or root changed")
        row.update(exogenous=target["exogenous"], panel=target["panel"])
    temp = path.with_suffix(".partial")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(path)


def validate(frame, panel, hashes):
    weights = pd.DataFrame(list(hashes.items()), columns=["arm", "weights"])
    target = panel[["panel", *IDENTITY]].merge(weights, how="cross")
    order = [*IDENTITY, "arm"]
    pd.testing.assert_frame_equal(
        target.sort_values(order).reset_index(drop=True),
        frame[target.columns].sort_values(order).reset_index(drop=True),
    )
    if (
        frame.isna().any().any()
        or not np.isfinite(frame.progress_m).all()
        or not frame[["collision", "offroad"]].isin([True, False]).all().all()
    ):
        raise ValueError("Incomplete evaluation")


def publish(path, frame):
    if path.exists():
        pd.testing.assert_frame_equal(
            frame,
            pd.read_csv(path, float_precision="round_trip"),
            check_exact=True,
            check_dtype=False,
        )
    else:
        temp = path.with_suffix(".partial")
        frame.to_csv(temp, index=False)
        temp.replace(path)


def run(folder, panel, paths, purpose):
    hashes = {k: file_hash(p) for k, p in paths.items()}
    binding = {
        "arms": hashes,
        "batch": BATCH,
        "purpose": purpose,
        "seal": file_hash(folder / "seal.json"),
        "runtime": {
            p.name: file_hash(p)
            for p in [
                Path(__file__),
                Path(braking.__file__),
                Path(shield_attribution.__file__),
            ]
        },
    }
    atomic_json(folder / "execution.json", binding)
    output = folder / "outcomes.csv"
    if output.exists():
        result = pd.read_csv(output, float_precision="round_trip")
        validate(result, panel, hashes)
        return result
    directory = folder / "batches"
    directory.mkdir(exist_ok=True)
    rows = panel.to_dict("records")
    jobs = [
        (directory / f"{i // BATCH:04d}.csv", rows[i : i + BATCH], purpose)
        for i in range(0, len(rows), BATCH)
    ]
    with ProcessPoolExecutor(
        22, mp_context=get_context("spawn"), initializer=initialize, initargs=(paths,)
    ) as pool:
        for i, _ in enumerate(pool.map(execute, jobs), 1):
            if i % 8 == 0:
                print(purpose, i, len(jobs), flush=True)
    result = pd.concat(
        [pd.read_csv(p, float_precision="round_trip") for p, _, _ in jobs],
        ignore_index=True,
    )
    result["weights"] = result.arm.map(hashes)
    validate(result, panel, hashes)
    publish(output, result)
    return result


def progress_summary(before, after):
    """Describe efficiency on common-safe pairs, even if that set is empty."""
    safe = ~(before.violation | after.violation)
    a, b = before.progress_m[safe], after.progress_m[safe]
    change = b - a
    low, high = (
        mean_bootstrap(change)["confidence_interval"]
        if len(change)
        else (np.nan, np.nan)
    )
    return {
        "common_safe": len(change),
        "progress_before_m": a.mean(),
        "progress_after_m": b.mean(),
        "progress_delta_m": change.mean(),
        "progress_low95_m": low,
        "progress_high95_m": high,
    }


def compare(outcomes, pairs):
    rows = []
    outcomes = outcomes.assign(violation=outcomes.collision | outcomes.offroad)
    for panel, group in outcomes.groupby("panel"):
        arms = {
            arm: block.set_index(IDENTITY, verify_integrity=True).sort_index()
            for arm, block in group.groupby("arm")
        }
        for first, second in pairs:
            a, b = arms[first], arms[second]
            if not a.index.equals(b.index):
                raise ValueError("Different matched cohort")
            delta = {k: int(b[k].sum() - a[k].sum()) for k in METRICS}
            progress = progress_summary(a, b)
            for k in METRICS:
                effect = binary_summary(a[k], b[k])
                left, right = effect["confidence_interval"]
                rows.append(
                    {
                        "panel": panel,
                        "before_arm": first,
                        "after_arm": second,
                        "metric": k,
                        "pairs": len(a),
                        "before": effect["before"],
                        "after": effect["after"],
                        "removed": effect["repaired"],
                        "added": effect["added"],
                        "delta_pp": 100 * delta[k] / len(a),
                        "low_pp": 100 * left,
                        "high_pp": 100 * right,
                        "alpha": 0.05,
                        "p": effect["mcnemar_exact_two_sided_p"],
                        **progress,
                        "gate": passed(panel, delta) if first == "base" else None,
                    }
                )
    return pd.DataFrame(rows)
