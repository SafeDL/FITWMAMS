"""Reconcile independent development streams and the original physical-step ledger."""

import sys

import numpy as np
import pandas as pd
import torch

from ads.comparison import diagnostic_tables as accounting
from ads.comparison import discovery, execution_support
from ads.comparison.protocol import TABLES
from ads.comparison.search_support import assess, calibrate, references
from ads.failure_search.trajectory_diversity import RADII_M, cover_order, distance

CHECKPOINTS = (25, 50, 75, 100)


def coverage(events, shapes):
    indices = events.attempt.to_list()
    dist = np.zeros((len(indices), len(indices)))
    for i, key in enumerate(indices):
        for j in range(i):
            dist[i, j] = dist[j, i] = distance(shapes[key], shapes[indices[j]])
    order, radii = cover_order(dist, events.instance_id.to_list())
    assert len(order) == len(indices)
    return pd.Series(
        dict(zip([indices[i] for i in order], radii, strict=True)), dtype=float
    )


def counts(data, signature, shapes, steps):
    failures = data[data.F & data.f_at.le(steps)]
    cases = data[data.Q & data.q_at.le(steps)]
    assert set(cases.attempt) <= set(failures.attempt)
    result = {"budget": steps}
    for name, events in (("failure", failures), ("witnessed", cases)):
        distinct = events.drop_duplicates(signature)
        per_root = distinct.root_id.value_counts()
        result.update(
            {
                name + "_raw": len(events),
                name + "_roots": events.root_id.nunique(),
                name + "_distinct": len(distinct),
                name + "_collision": int(distinct.collision.sum()),
                name + "_offroad": int(distinct.offroad.sum()),
                name + "_max_share": per_root.max() / len(distinct)
                if len(distinct)
                else np.nan,
            }
        )
        radii = coverage(distinct, shapes)
        for radius in RADII_M:
            result[f"{name}_cover_{radius:g}m"] = int((radii > radius).sum())
    return result


def support(domain, path, values, attempts):
    trees = calibrate(domain)
    for name, iterator in (
        ("reference", references(domain, path, values)),
        ("executed", execution_support.observations(domain, path, values)),
    ):
        source = path / f"{name}_support.csv.gz"
        if source.exists():
            x = pd.read_csv(source)
        else:
            x = assess(pd.DataFrame(iterator), trees)
            x.to_csv(source, index=False)
        assert x.attempt.equals(attempts.attempt) and x.status.notna().all()
        attempts[name + "_status"] = x.status


def read_arm(domain, stage, run, arm):
    path = discovery.folder(domain, stage, run) / "arms" / arm
    spec, values = pd.read_pickle(path / "progress.pkl")
    expected = None if stage == "fit" else discovery.fit(domain)
    assert spec["fit"] == expected and spec["arm"] == arm and spec["run"] == run
    assert spec["purpose"] == f"discovery/{stage}"
    assert spec["master"] == 20260926 and not spec["shield"]
    rows = values.get("rows", values["state"].rows)
    attempts = pd.DataFrame(rows)
    accounting.validate(attempts, discovery.LIMIT)
    assert not attempts[["replay_steps", "det_steps", "joint_steps", "D"]].any().any()
    csv = pd.read_csv(path / "attempts.csv.gz", low_memory=False)
    keys = ["attempt", "root_id", "instance_id", "physical_steps", "F", "Q", "operator"]
    pd.testing.assert_frame_equal(csv[keys], attempts[keys], check_dtype=False)
    sig = discovery.SIGNATURE[domain]
    assert attempts.loc[attempts.F, sig].notna().all()
    shared = attempts.operator.eq("shared")
    assert (
        shared.is_monotonic_decreasing
        and attempts.loc[shared, "eligible"].sum() == spec["initial"]
    )
    shapes = {}
    for row in rows:
        trace, _ = accounting.evidence(domain, path, row)
        if row["F"]:
            shapes[row["attempt"]] = trace["shape"]
        if row["parent"] is not None:
            parents = values["state"].cases if domain == "rounD" else rows
            parent = parents[row["parent"]]
            assert (
                parent["attempt"] < row["attempt"]
                and parent["root_id"] == row["root_id"]
            )
    support(domain, path, values, attempts)
    tag = {
        "domain": domain,
        "stage": stage,
        "run": run,
        "arm": arm,
        "stream": spec["stream"],
    }
    snapshots = [
        {
            **tag,
            "percent": p,
            **counts(attempts, sig, shapes, discovery.LIMIT * p // 100),
        }
        for p in CHECKPOINTS
    ]
    accounting.increment(attempts)
    totals = dict(
        snapshots[-1],
        setup_s=values["setup"],
        wall_s=attempts.wall_seconds.sum(),
        attempts=len(rows),
        admitted=attempts.eligible.sum(),
        invalid=(attempts.eligible & attempts.world_valid_prefix.eq(False)).sum(),
        censored=attempts.reason.eq("budget_censored").sum(),
        target_share=spec["share"],
    )
    for name in ("ads_steps", "background_steps", "witness_steps"):
        totals[name] = attempts[name].sum()
    for name in ("reference", "executed"):
        col = attempts.loc[attempts.eligible, name + "_status"]
        for status in (
            "inside",
            "outside",
            "no_support_cell",
            "no_visible",
            "truncated",
        ):
            totals[name + "_" + status] = col.eq(status).sum()
    detail = []
    for (action, reason), part in attempts.groupby(["source_type", "reason"]):
        detail.append(
            {
                **tag,
                "action": action,
                "reason": reason,
                "n": len(part),
                "paid": part.physical_steps.sum(),
                "new_roots": part.new_F.sum(),
                "F": part.F.sum(),
                "Q": part.Q.sum(),
                "repeated": part.repeated.sum(),
                "witness_steps": part.witness_steps.sum(),
            }
        )
    for name, part in attempts.groupby("source_type"):
        totals[name + "_steps"] = part.physical_steps.sum()
    assert sum(x["paid"] for x in detail) == discovery.LIMIT
    matched = attempts[attempts.F].drop_duplicates(sig)
    context = matched.groupby(
        ["maneuver", "collision", "offroad", "executed_status"], dropna=False
    ).size()
    context.rename("n").to_csv(path / "failure_context.csv")
    print(tag, totals["failure_distinct"], totals["witnessed_distinct"], flush=True)
    return attempts, totals, snapshots, detail


def report(stage):
    costs, snapshots, breakdown, overlaps = [], [], [], []
    for domain in discovery.DOMAINS:
        old = set()
        streams = set()
        for part, run in [("fit", 0)] + (
            [("screen", r) for r in range(3)] if stage == "screen" else []
        ):
            arms = ("adaptive",) if part == "fit" else discovery.ARMS
            group = {}
            cohort = set()
            for arm in arms:
                data, cost, curves, reasons = read_arm(domain, part, run, arm)
                assert cost["stream"] not in streams
                group[arm] = data
                costs.append(cost)
                snapshots.extend(curves)
                breakdown.extend(reasons)
                fields = ["root_id", "instance_id", "policy_stream"] + (
                    ["physical_key", "reference_identity"]
                    if domain == "rounD"
                    else ["root_sha256", "exogenous_sha256"]
                )
                for field in fields:
                    cohort.update(data.loc[data.eligible, field].dropna())
            assert not cohort.intersection(old)
            old.update(cohort)
            assert len({x["stream"] for x in costs[-len(arms) :]}) == 1
            streams.add(cost["stream"])
            if part == "screen":
                overlaps.append(
                    accounting.overlap(domain, group).assign(domain=domain, run=run)
                )
    table = pd.DataFrame(costs)
    assert table.budget.sum() == (900000 if stage == "fit" else 11700000)
    for label, rows in (
        ("cost", costs),
        ("checkpoints", snapshots),
        ("reasons", breakdown),
    ):
        pd.DataFrame(rows).to_csv(TABLES / f"discovery_{label}.csv", index=False)
    if overlaps:
        pd.concat(overlaps).to_csv(TABLES / "discovery_overlap.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    report(sys.argv[1])
