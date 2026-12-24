"""Recording-paired descriptive contrasts, with the reference-defined denominator kept fixed."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ads.comparison.intervals import Clusters, interval
from ads.comparison.protocol import DOMAINS

ROOT = Path("results/hierarchical_world_model")
SIZES = {"highD": 9841, "exiD": 23703, "rounD": 3154, "inD": 1813}
GROUPS = list(
    product(
        ("free", "following", "cut_in", "release"),
        ("none", "front", "rear", "both", "unknown"),
    )
)
NAMES = (
    "factual",
    "responses",
    "opportunities",
    "strata",
    "by_recording",
    "fixed_horizon",
    "background",
)


def windows(frame, clusters):
    index = frame.query("script==0 and mode=='Emp'").set_index("window")
    result = []
    for (mode, script), x in frame.groupby(["mode", "script"]):
        row = {
            "mode": mode,
            "script": script,
            "windows": len(x),
            "recordings": x.recording.nunique(),
            "npc": x.npc.sum(),
            "available": x.available.sum(),
            "valid": x.valid.sum(),
            "coverage": x.valid.sum() / x.available.sum(),
            "scored": x.ade.count(),
            "stops": x.stop.lt(149).sum(),
            "controlled": x.controlled.sum(),
            "adjusted": x.adjusted.sum(),
            "adjusted_rate": x.adjusted.sum() / x.controlled.sum(),
            "handovers": x.switches.sum(min_count=1),
            "max_dv": x.max_dv.max(),
            "max_dsteer": x.max_dsteer.max(),
        }
        row["handover_rate"] = row["handovers"] / row["npc"]
        for name in (
            "contact",
            "background",
            "ego_exit",
            "npc_exit",
            "route_controls",
            "leader",
            "terminal",
            "projection_gt5",
            "accel_clip",
            "steer_limit",
        ):
            row[name] = (
                x[name].sum()
                if mode == "Route-IDM"
                or name in ("contact", "background", "ego_exit", "npc_exit")
                else None
            )
        if not script:
            assert set(x.window) == set(index.index)
            for name in ("ade", "fde"):
                x = x.assign(delta=index.loc[x.window, name].to_numpy() - x[name])
                boot = clusters.means(x, "recording", [name, "delta"])
                row[name] = x[name].mean()
                row[name + "_lo"], row[name + "_hi"] = interval(boot[name])
                row["paired_" + name] = x.delta.count()
                row["emp_minus_" + name] = x.delta.mean()
                row["emp_minus_" + name + "_lo"], row["emp_minus_" + name + "_hi"] = (
                    interval(boot.delta)
                )
        result.append(row)
    return result


def classify(x, stop):
    exposed = x.change.lt(stop)
    detected = x.action.lt(stop)
    earlier = exposed & detected & x.action.lt(x.change)
    later = exposed & detected & ~earlier
    ok = later & (x.accel * x.direction).gt(0)
    return pd.DataFrame(
        {
            "before_change": ~exposed,
            "early": earlier,
            "opposite": later & ~ok,
            "consistent": ok,
            "no_action": exposed & ~detected & (stop >= 149),
            "censored_no_action": exposed & ~detected & (stop < 149),
            "censored": stop < 149,
            "cumulative": x.consistent.lt(stop),
            "extra": x.extra.lt(stop),
            "handover": x.onset.lt(stop),
            "delay": ((x.action - x.change) * 0.04).where(ok),
        }
    )


def paired(a, b, clusters):
    assert (
        a.index.equals(b.index)
        and a.change.equals(b.change)
        and a.direction.equals(b.direction)
    )
    end = np.minimum(a.stop, b.stop)
    left, right = classify(a, end), classify(b, end)
    d = left.consistent.astype(int) - right.consistent.astype(int)
    scores = pd.DataFrame(
        {
            "recording": a.recording,
            "emp": left.consistent,
            "other": right.consistent,
            "delta": d,
        }
    )
    draws = clusters.means(scores, "recording", ["emp", "other", "delta"])
    row = {
        "n": len(a),
        "windows": a.window.nunique(),
        "recordings": a.recording.nunique(),
        "before_change": left.before_change.sum(),
        "censored": left.censored.sum(),
        "mean_stop": end.mean(),
        "min_stop": end.min(),
        "both": (left.consistent & right.consistent).sum(),
        "emp_only": d.eq(1).sum(),
        "other_only": d.eq(-1).sum(),
        "neither": (~left.consistent & ~right.consistent).sum(),
    }
    for k in ("emp", "other", "delta"):
        row[k] = scores[k].sum()
        row[k + "_pct"] = 100 * scores[k].mean()
        row[k + "_lo"], row[k + "_hi"] = interval(draws[k] * 100)
    return row


def detailed(a, b, keys):
    end = np.minimum(a.stop, b.stop)
    frame = a[keys].copy()
    frame["emp"] = classify(a, end).consistent
    frame["other"] = classify(b, end).consistent
    frame["censored"] = end.lt(149)
    frame["before_change"] = a.change.ge(end)
    frame["n"] = 1
    return frame.groupby(keys).sum()


def tables(d, w, actors):
    actors = actors.astype(
        {
            k: float
            for k in ("extra", "onset", "consistent", "action", "change", "accel")
        }
    )
    clusters = Clusters(w.recording, d, "response")
    modes = set(w["mode"])
    out = {k: [] for k in NAMES}
    out["factual"] = windows(w, clusters)
    stimuli = w.query("mode=='Emp' and script==1")
    for m in modes:
        assert set(w[(w["mode"] == m) & (w.script == 1)].window) == set(stimuli.window)
    fixed = actors[actors["mode"] == "R"]
    for kind, ctx in GROUPS:
        part = fixed[(fixed.kind == kind) & (fixed.context == ctx)]
        out["opportunities"].append(
            {
                "kind": kind,
                "context": ctx,
                "windows": ((stimuli.kind == kind) & (stimuli.context == ctx)).sum(),
                "slots": len(part),
                "related": part.group.eq("related").sum(),
                "not_visible": part.group.eq("not_visible").sum(),
                "background": part.group.eq("background").sum(),
                "undetermined": part.group.eq("undetermined").sum(),
            }
        )
    related = {}
    for mode, x in actors.groupby("mode"):
        group = (
            x[x.group == "related"]
            .set_index(["window", "slot"], drop=False)
            .sort_index()
        )
        related[mode] = group
        for horizon, end in [
            ("twins", group.stop),
            ("window", pd.Series(149, index=group.index)),
        ]:
            events = classify(group, end)
            assert events.iloc[:, :6].sum(axis=1).eq(1).all()
            row = events.drop(columns="delay").sum().to_dict()
            if mode in ("R", "Route-IDM", "A"):
                row.update(extra=None, handover=None)
            out["fixed_horizon"].append(
                dict(
                    mode=mode,
                    horizon=horizon,
                    n=len(group),
                    **row,
                    delay_median_s=events.delay.median()
                    if events.delay.notna().any()
                    else None,
                )
            )
        for name, mask in [
            ("route", x.group == "background"),
            ("distance", x.separated),
        ]:
            q = x[mask]
            out["background"].append(
                {
                    "mode": mode,
                    "definition": name,
                    "n": len(q),
                    "extra_before_cutoff": q.extra.lt(q.stop).sum()
                    if len(q) and mode not in ("A", "Route-IDM", "R")
                    else None,
                    "action_before_cutoff": q.action.lt(q.stop).sum()
                    if len(q)
                    else None,
                }
            )
    emp = related.pop("Emp")
    for name, ref in related.items():
        out["responses"].append(dict(comparator=name, **paired(emp, ref, clusters)))
        for label, keys, idx in [
            ("by_recording", ["recording"], clusters.ids),
            (
                "strata",
                ["kind", "context", "direction"],
                pd.MultiIndex.from_tuples(
                    [(k, c, s) for k, c in GROUPS for s in (-1, 1)]
                ),
            ),
        ]:
            stats = detailed(emp, ref, keys).reindex(idx, fill_value=0)
            stats.index.names = keys
            out[label].extend(
                stats.reset_index().assign(comparator=name).to_dict("records")
            )
    return {name: pd.DataFrame(rows).assign(domain=d) for name, rows in out.items()}


def run(d):
    p = ROOT / d / "response"
    w = pd.read_csv(p / "windows.csv.gz")
    actors = pd.read_csv(p / "actors.csv.gz")
    assert (
        w.window.nunique() == SIZES[d]
        and not w.duplicated(["window", "mode", "script"]).any()
    )
    assert actors.groupby(["window", "slot"]).size().eq(w["mode"].nunique()).all()
    for key, table in tables(d, w, actors).items():
        table.to_csv(p / (key + ".csv"), index=False)
        if key == "responses":
            print(
                d,
                table[
                    [
                        "comparator",
                        "n",
                        "emp",
                        "other",
                        "delta_pct",
                        "delta_lo",
                        "delta_hi",
                    ]
                ].to_string(index=False),
            )


if __name__ == "__main__":
    for domain in sys.argv[1:] or DOMAINS:
        run(domain)
    for key in NAMES:
        files = [ROOT / d / "response" / (key + ".csv") for d in DOMAINS]
        if all(path.exists() for path in files):
            pd.concat([pd.read_csv(path) for path in files], ignore_index=True).to_csv(
                ROOT / "dataset_comparison" / ("response_" + key + ".csv"), index=False
            )
