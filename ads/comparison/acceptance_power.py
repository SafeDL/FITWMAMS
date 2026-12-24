"""Prospective sizes using frozen Base and repair runs on development roots only."""

import argparse
from functools import lru_cache
from multiprocessing import get_context
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from ads.common.independent_power import exact_paired_power
from ads.comparison import joint_mechanism as joint
from ads.comparison import route_execution as original
from ads.comparison.highD.retention_pool import ROOT as RETENTION
from ads.comparison.protocol import TABLES, sha256
from ads.flow_planner.rounD.diagnostic_search import monitor

SIZES = (5000, 7500, 10000)
ALPHA = 0.01
TARGET = 0.85
KEYS = ["root", "instance"]
CURVED = {"exiD": "carl", "inD": "vector_planner", "rounD": "flow_planner"}


def paired_bounds(added, eliminated, n):
    """Project two simultaneous 99.5% exact discordance intervals onto their difference."""
    if n <= 0 or min(added, eliminated) < 0 or added + eliminated > n:
        raise ValueError("Invalid discordant counts")
    plus, minus = [
        binomtest(k, n).proportion_ci(1 - ALPHA / 2, method="exact")
        for k in (added, eliminated)
    ]
    return plus.low - minus.high, plus.high - minus.low


def size_options(base, keep, repaired):
    options = []
    for n in SIZES:
        row = {"planned_per_layer": n}
        for name, control in (("base", base), ("keep", keep)):
            if control is None:
                continue
            if not control.index.equals(repaired.index) or not control.index.is_unique:
                raise ValueError("Development outcomes must have paired identities")
            fit = exact_paired_power(
                control.to_numpy(),
                repaired.to_numpy(),
                n,
                shrinkage=0.70,
                alpha=ALPHA,
                upper_only=False,
            )
            for field in (
                "development_pairs",
                "development_added",
                "development_eliminated",
                "discounted_reduction",
                "power",
            ):
                row[name + "_" + field] = fit[field]
        row["joint_lower"] = (
            max(0.0, row["base_power"] + row["keep_power"] - 1)
            if keep is not None
            else np.nan
        )
        options.append(row)
    return options


def keep_identity(d):
    if d == "rounD":
        repair = original.conditional_repair
        return repair.release()[0][repair.ARM_NAMES[1]], None
    arm = original.repair.ARMS[1]
    if d == "exiD":
        path = original.highway_base.arm_weight(
            original.highway_base.ROOT, "repair", arm
        )
    else:
        release = original.data.read(original.development.OUTPUT / "release.json")
        path = original.development.candidate(
            release["seed"], release["selected_update"], arm
        )
    return sha256(path), path


@lru_cache(maxsize=1)
def policy(d):
    _, path = keep_identity(d)
    if d == "rounD":
        repair = original.conditional_repair
        return repair.load_policy(repair.ARM_NAMES[1], "cuda")
    if d == "exiD":
        return original.CaRLLanelet("cuda", checkpoint=path)
    return original.conditional.load_policy("cuda", path)


def run_batch(keys):
    agent = policy(domain)
    if domain == "rounD":
        entries = [joint.traffic.entry(inputs[key]) for key in keys]
        with monitor("Emp", threshold):
            worlds = joint.traffic.initial.run_ads(entries, agent)
            return [
                joint.traffic.evaluate(item, world, False)
                for item, world in zip(entries, worlds, strict=True)
            ]
    rows = []
    for key in keys:
        item = inputs[key]
        w = joint.lane.execute(domain, item, assets, agent)
        outcome = original.assess_final_world({}, w, domain)
        rows.append(
            {
                "instance": key,
                "root": item[0]["root_sha256"],
                **{
                    k: outcome[k]
                    for k in (
                        "violation",
                        "world_valid_prefix",
                        "physical_steps",
                        "collision",
                        "offroad",
                        "progress_m",
                    )
                },
            }
        )
    return rows


def keep_run(d, workers):
    global domain, inputs, assets, threshold
    domain = d
    folder = joint.PANELS[d, CURVED[d]]
    spec = joint.lane.read(folder / "execution.json")
    inputs, assets = joint.inputs(d, CURVED[d], folder, spec)
    threshold = spec["threshold" if d == "rounD" else "det_m"]
    roster = joint.roster(folder)
    keys = list(inputs)
    assert len(keys) == 1024 and set(keys) == set(roster.instance)
    step = 8 if d == "rounD" else 1
    output = folder / "keep_emp.csv.gz"
    digest = keep_identity(d)[0]
    if output.exists():
        data = pd.read_csv(output)
    else:
        start = perf_counter()
        rows = []
        with get_context("fork").Pool(workers) as pool:
            jobs = [keys[i : i + step] for i in range(0, len(keys), step)]
            for part in pool.imap(run_batch, jobs):
                rows.extend(part)
                if len(rows) % 128 == 0:
                    print(d, len(rows), perf_counter() - start, flush=True)
        data = pd.DataFrame(rows).assign(weight=digest)
    assert len(data) == len(data.merge(roster[KEYS], on=KEYS, validate="1:1")) == 1024
    assert data.weight.eq(digest).all() and data.violation.equals(
        data.collision | data.offroad
    )
    if not output.exists():
        data.to_csv(output, index=False, mode="x")
    print(d, data.violation.sum(), data.physical_steps.sum())


def outcome(data):
    assert len(data) == data.root.nunique() == data.instance.nunique() == 1024
    assert data.violation.equals(data.collision | data.offroad)
    return data.set_index(KEYS, verify_integrity=True).sort_index().violation


def report():
    rows = []
    for (d, planner), folder in joint.PANELS.items():
        emp = pd.read_csv(folder / "outcomes.csv.gz").query("mode=='Emp'")
        base = outcome(emp[emp.arm.eq("Base")])
        keep = None
        if d != "highD":
            control = pd.read_csv(folder / "keep_emp.csv.gz")
            assert control.weight.eq(keep_identity(d)[0]).all()
            keep = outcome(control)
            label = "Repaired"
        elif planner == "carl":
            label = "carl_adaptive_matched_tail"
        else:
            continuation = pd.read_csv(folder / "continuation/outcomes.csv.gz")
            emp = continuation[continuation["mode"].eq("Emp")]
            assert outcome(emp[emp.arm.eq("Base")]).equals(base)
            label = "B"
        if d == "highD" and (folder / "keep_emp.csv.gz").exists():
            control = pd.read_csv(folder / "keep_emp.csv.gz")
            assert control.weight.eq(sha256(RETENTION / planner / "weights.pth")).all()
            keep = outcome(control)
        candidate = outcome(emp[emp.arm.eq(label)])
        options = size_options(base, keep, candidate)
        for row in options:
            rows.append(
                {
                    "domain": d,
                    "ads": planner,
                    "candidate": label,
                    "alpha": ALPHA,
                    "shrinkage": 0.7,
                    "target": TARGET,
                    **row,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "acceptance_power.csv", index=False, float_format="%.10g")
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=(*CURVED, "report"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.domain == "report":
        report()
    else:
        keep_run(args.domain, args.workers)
