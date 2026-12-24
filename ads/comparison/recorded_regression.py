"""Val cut points, all recorded outcomes, and the two pressure cohorts per recording."""

from pathlib import Path

import numpy as np
import pandas as pd

from ads.comparison.protocol import ADS, TABLES, freeze, sha256
from ads.comparison.source_support import DOMAINS, folder

DEPLOYMENTS = {
    "exiD": ("Base", "Natural-Keep-Only", "Pure-Weight Tail-Repaired"),
    "rounD": ("Official", "Natural-Keep-Only", "Tail-Repaired"),
}


def outcomes(domain):
    if domain == "exiD":
        root = ADS / domain / "carl/independent"
    else:
        root = ADS / domain / "flow_planner/independent"
    parts = []
    for label, arm in zip(
        ("Base", "Keep", "Repaired"), DEPLOYMENTS[domain], strict=True
    ):
        if domain == "exiD":
            t = (
                pd.read_csv(root / f"{arm}.csv", low_memory=False)
                .query("source=='recorded'")
                .copy()
            )
            t["window"] = t.instance_id.str.removeprefix("exiD:recorded:").str.replace(
                ":", "-"
            )
        else:
            t = pd.read_csv(root / f"{arm}_recorded.csv")
            t["window"] = t.instance_id
        assert t.violation.equals(t.collision | t.offroad)
        part = t.set_index(["window", "recording_id"], verify_integrity=True)[
            ["world_valid_prefix", "violation", "collision", "offroad", "progress_m"]
        ]
        if parts:
            assert not part.index.symmetric_difference(parts[0].index).size
        parts.append(part.add_prefix(label + "_"))
    return pd.concat(parts, axis=1).reset_index()


def select(domain):
    root = folder(domain)
    history = pd.read_csv(root / "history.csv.gz").query("split=='val'")
    threshold = {
        k: float(history[k].quantile(0.1, interpolation="lower"))
        for k in ("distance", "jiao")
    }
    assert all(np.isfinite(t) and t > 0 for t in threshold.values())
    freeze(
        root / "pressure.json",
        dict(
            quantile=0.1,
            split="val",
            interpolation="lower",
            windows=len(history),
            source=sha256(Path(__file__)),
            threshold=threshold,
            overlap=0,
            include_all_ties=True,
            include_infinite=False,
        ),
    )
    raw = pd.read_csv(root / "candidates.csv")
    data = raw[["window", "recording_id", "distance", "jiao", "current_overlap"]].copy()
    data["gap"] = data.distance.le(threshold["distance"])
    data["ttc"] = data.jiao.le(threshold["jiao"])
    data["intersection"] = data.gap & data.ttc
    return data


def regression(domain):
    data = select(domain)
    t = outcomes(domain)
    df = data.merge(
        t, on=["window", "recording_id"], how="outer", indicator=True, validate="1:1"
    )
    df["recorded"] = df._merge.ne("left_only")
    df.drop(columns="_merge").to_csv(
        folder(domain) / "pressure_windows.csv.gz", index=False
    )
    records = []
    for rid, part in df.groupby("recording_id"):
        for screen in ("all", "ttc", "gap", "intersection"):
            picked = (
                part[part.recorded] if screen == "all" else part[part[screen].eq(True)]
            )
            x = picked[picked.recorded]
            for arm in ("Keep", "Repaired"):
                valid = x.Base_world_valid_prefix.eq(True) & x[
                    arm + "_world_valid_prefix"
                ].eq(True)
                for endpoint in ("violation", "collision", "offroad"):
                    a = x["Base_" + endpoint].eq(True)
                    b = x[arm + "_" + endpoint].eq(True)
                    records.append(
                        dict(
                            domain=domain,
                            recording=int(rid),
                            screen=screen,
                            arm=arm,
                            endpoint=endpoint,
                            available=len(picked),
                            paired=len(x),
                            outside_roster=len(picked) - len(x),
                            base=a.sum(),
                            candidate=b.sum(),
                            eliminated=(a & ~b).sum(),
                            added=(~a & b).sum(),
                            both_valid=valid.sum(),
                            base_valid=(a & valid).sum(),
                            candidate_valid=(b & valid).sum(),
                            delta_pp=100 * (b.mean() - a.mean()),
                            valid_delta_pp=100 * (b[valid].mean() - a[valid].mean()),
                        )
                    )
    return pd.DataFrame(records)


if __name__ == "__main__":
    joined = pd.concat([regression(d) for d in DOMAINS])
    joined.to_csv(TABLES / "recorded_pressure.csv", index=False)
    print(
        joined.query("arm=='Repaired' and endpoint=='violation'")
        .groupby(["domain", "screen"])[
            ["available", "paired", "base", "candidate", "both_valid"]
        ]
        .sum()
    )
