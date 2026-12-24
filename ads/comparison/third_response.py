"""Post-seal Route-IDM sensitivity. Never feed these outcomes back to either arm."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.comparison.protocol import freeze, sha256
from ads.comparison.replay_search import ROOTS, Meter, Replay, attempts, joint


def roster(domain, folder):
    records = []
    sources = {}
    for arm in ("fresh", "adaptive"):
        src = folder / arm
        spec, values, rows = attempts(domain, src)
        sources[arm] = spec, values
        for r in rows:
            if r["both"]:
                assert r["first_failure"] and r["replayed"]
                records.append(
                    {
                        "root": r["root_id"],
                        "instance": r["instance_id"],
                        "arm": arm,
                        "attempt": r["attempt"],
                        "record": r,
                    }
                )
    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No shared failures to verify")
    # An ancestor can be diagnosed on a different descendant in each arm.
    df["all_sources"] = df.groupby(["root", "instance"]).arm.transform(
        lambda x: " ".join(sorted(x))
    )
    df = df.sort_values(["root", "instance", "arm"])
    df["selected"] = ~df.root.duplicated()
    return df, sources


def emp_screen(domain, trials, collision):
    """Price the first Emp qualification without consulting later or Det trials."""
    first, cost = [], 0
    for row in trials:
        if row["mode"] != "Emp":
            continue
        cost += row["steps"]
        if row["repeat"] == 1:
            first.append(dict(row, reproduced=False))
            if row["safe"]:
                continue
        else:
            assert first[-1]["candidate"] == row["candidate"] and row["safe"]
            first[-1]["reproduced"] = True
        choices = joint.eligible(domain, first, collision)
        if choices:
            return next(iter(choices)), cost
    return -1, cost


def assess(replay, folder, sources, item):
    start = perf_counter()
    r = item.record
    spec, values = sources[item.arm]
    saved, entry = replay.restore(folder / item.arm, values, r)
    trials = saved.get("joint", [])
    emp, cost = emp_screen(replay.domain, trials, r["collision"])
    out = {
        "root": item.root,
        "instance": item.instance,
        "methods": item.all_sources,
        "emp_rule": emp if trials else None,
        "joint_rule": r.get("common"),
        "emp_screen_steps": cost if trials else None,
        "joint_screen_steps": r["joint_steps"],
        "censored": "joint" not in saved,
    }
    meter = Meter(3 * 149)
    with meter.monitor(replay.cls):
        meter.stage = "base"
        base, trace = replay.run_base(entry, spec["det_m"])
        np.testing.assert_array_equal(saved["Emp"]["states"][0], trace["states"][0])
        assert len(trace["commands"]) == meter.paid["base"]
        out.update(
            valid=base["world_valid_prefix"],
            failure=base["violation"],
            base_steps=meter.paid["base"],
            collision=base["collision"],
            offroad=base["offroad"],
            base_progress=base["progress_m"],
            route_controls=trace["stats"][0],
            projection_gt5=trace["stats"][3],
        )
        evidence = {"base": trace}
        tried = {}
        for screen in ("emp", "joint"):
            selected = out[screen + "_rule"]
            if selected is None or selected < 0:
                out[screen + "_steps"] = 0
                continue
            if selected not in tried:
                meter.stage = str(selected)
                candidate = joint.library(replay.domain, entry)[selected]
                matches = [
                    x
                    for x in saved["joint"]
                    if x["candidate"] == selected and x["mode"] == "Emp"
                ]
                assert len(matches) == 2 and all(
                    x["parameters"] == repr(candidate) and x["usable"] for x in matches
                )
                result, evidence[selected] = joint.trial(
                    replay.domain,
                    entry,
                    replay.assets,
                    "Route-IDM",
                    spec["det_m"],
                    candidate,
                )
                assert result["steps"] == meter.paid[str(selected)]
                tried[selected] = result
            for k in (
                "safe",
                "usable",
                "progress_m",
                "end_risk",
                "missing",
                "stall",
                "collision",
                "offroad",
                "steps",
                "background",
            ):
                out[screen + "_" + k] = tried[selected][k]
    out["paid"] = sum(meter.paid.values())
    assert out["paid"] == out["base_steps"] + sum(x["steps"] for x in tried.values())
    out["elapsed_s"] = perf_counter() - start
    return out, evidence


def summarize(domain, t):
    t = t.copy()
    for screen in ("emp", "joint"):
        for k in ("safe", "usable", "progress_m", "end_risk"):
            if screen + "_" + k not in t:
                assert not t[screen + "_rule"].ge(0).any()
                t[screen + "_" + k] = np.nan
    rows = []
    valid = t.valid & t.failure
    both = t.emp_rule.ge(0) & t.joint_rule.ge(0)
    for screen, opposite in (("emp", "joint"), ("joint", "emp")):
        safe = t[screen + "_safe"].eq(True)
        passes = t[screen + "_usable"].eq(True)
        other = t[opposite + "_usable"].eq(True)
        case = valid & both
        rows.append(
            {
                "domain": domain,
                "screen": screen,
                "common_failures": len(t),
                "base_invalid": (~t.valid).sum(),
                "replicated": valid.sum(),
                "comparable": case.sum(),
                "same": (case & (t.emp_rule == t.joint_rule)).sum(),
                "paired_safe": (case & safe).sum(),
                "paired_pass": (case & passes).sum(),
                "gain": (case & passes & ~other).sum(),
                "loss": (case & ~passes & other).sum(),
                "no_candidate": t[screen + "_rule"].lt(0).sum(),
                "censored": t.censored.sum(),
                "delivered": t[screen + "_rule"].ge(0).sum(),
                "passed_total": passes.sum(),
                "passed_and_replicated": (valid & passes).sum(),
                "paired_end_risk": t.loc[case, screen + "_end_risk"].sum(),
                "paired_progress": t.loc[case, screen + "_progress_m"].mean(),
                "screen_steps_complete": t.loc[
                    ~t.censored, screen + "_screen_steps"
                ].sum(),
                "screen_steps_censored": t.loc[
                    t.censored, screen + "_screen_steps"
                ].sum(min_count=1)
                if t.censored.any()
                else 0,
                "standalone_steps": t.base_steps.sum() + t[screen + "_steps"].sum(),
                "shared_steps": t.paid.sum(),
                "shared_wall_s": t.elapsed_s.sum(),
            }
        )
    return pd.DataFrame(rows)


def run(domain, folder):
    dest = folder / "route_idm"
    (dest / "traces").mkdir(parents=True, exist_ok=True)
    frozen = {
        a: sha256(folder / a / "attempts.csv.gz")
        for a in ("fresh", "adaptive", "reallocated")
    }
    freeze(
        dest / "protocol.json",
        {
            "source": sha256(Path(__file__)),
            "restore": sha256(Path(__file__).with_name("replay_search.py")),
            "search": sha256(folder / "protocol.json"),
            "ledgers": frozen,
            "validation": sha256(ROOTS[domain] / "route_val.csv"),
            "selection": "lexicographic instance per root",
            "controller": "Route-IDM",
            "phase": folder.parent.name,
        },
    )
    df, sources = roster(domain, folder)
    df.drop(columns="record").to_csv(dest / "sources.csv", index=False)
    replay = Replay(domain)
    records = []
    for item in df[df.selected].itertuples():
        path = dest / "traces" / (item.instance + ".pkl.gz")
        if not path.exists():
            result = assess(replay, folder, sources, item)
            tmp = path.with_suffix(".pending.gz")
            pd.to_pickle(result, tmp)
            tmp.replace(path)
        record, _ = pd.read_pickle(path)
        assert record["root"] == item.root and record["instance"] == item.instance
        records.append(record)
    table = pd.DataFrame(records)
    table.to_csv(dest / "cases.csv", index=False)
    return summarize(domain, table)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for d in sys.argv[1:] or ROOTS:
        dest = ROOTS[d] / "allocation/0"
        data = run(d, dest)
        data.to_csv(dest / "route_idm/summary.csv", index=False)
        print(data.to_string(index=False))
