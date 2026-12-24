"""Replay the common failures, keeping every mechanism root in the denominator."""

import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from ads.comparison import joint_response as response
from ads.comparison.highD import nominal_base_audit as audit
from ads.comparison.mechanism_tables import PANELS
from ads.comparison.protocol import freeze, sha256

lane, high, traffic = response.lane, response.high, response.traffic


def roster(folder):
    data = pd.read_csv(folder / "outcomes.csv.gz").query(
        "arm=='Base' and mode in ['Emp','Det']"
    )
    frames = []
    for mode in response.MODES:
        x = data[data["mode"] == mode].set_index(
            ["root", "instance"], verify_integrity=True
        )
        assert len(x) == 1024 and x.violation.equals(x.collision | x.offroad)
        assert not (x.eligible & ~(x.violation & x.world_valid_prefix)).any()
        frames.append(
            x[
                [
                    "world_valid_prefix",
                    "violation",
                    "collision",
                    "offroad",
                    "eligible",
                    "verified",
                    "physical_steps",
                    "reason",
                ]
            ].add_prefix(mode + "_")
        )
    panel = frames[0].join(frames[1], how="outer", validate="1:1").reset_index()
    assert len(panel) == panel.instance.nunique() == panel.root.nunique() == 1024
    panel["comparable"] = panel.Emp_world_valid_prefix & panel.Det_world_valid_prefix
    panel["both"] = panel.comparable & panel.Emp_violation & panel.Det_violation
    panel["joint_eligible"] = panel.Emp_eligible & panel.Det_eligible
    return panel


def inputs(domain, model, folder, spec):
    if domain == "highD":
        assert not spec["shield"] and spec["source"] == sha256(Path(high.__file__))
        assert spec["deployments"]["official"] == sha256(high.paths(model)["official"])
        assert spec["seal"] == sha256(high.DEST / "seal.json")
        assert high.read(high.DEST / "seal.json")["streams"] == sha256(
            high.DEST / "streams.csv"
        )
        streams = pd.read_csv(high.DEST / "streams.csv").query("panel=='mechanism'")
        return streams.set_index("instance", drop=False).to_dict("index"), None
    if domain == "rounD":
        assert spec["runner"] == sha256(Path(traffic.__file__))
        source = folder / "mechanism/roots.json"
        assert (
            sha256(source) == spec["panel"]
            and spec["release"] == traffic.repair.release()[0]
        )
        return {
            x["instance_id"]: x for x in traffic.read(source)["cases"]
        }, traffic.base.world_setup()[0]
    assert spec["runner"] == sha256(Path(lane.__file__)) and not spec["shield"]
    assert spec["panel"] == sha256(folder / "panel.json")
    assert spec["weights"] == [sha256(p) for p in lane.weights(domain)]
    obs = lane.original.data.Observations(
        domain,
        lane.original.highway_base.WORLD
        if domain == "exiD"
        else lane.original.data.WORLD,
    )
    return {
        x[0]["instance_id"]: x for x in lane.panels.entries(obs, folder, "tail")
    }, lane.original.world_assets(obs)


def run_case(record):
    key = record["instance"]
    path = dest / "traces" / (key + ".pkl.gz")
    if path.exists():
        return
    item = cases[key]
    if domain == "highD":
        entry = audit.load_case(item)
        assert entry.root_sample_id == record["root"]
    elif domain == "rounD":
        entry = traffic.entry(item)
        assert entry[0]["root_id"] == record["root"]
    else:
        entry = item
        assert entry[0]["root_sha256"] == record["root"]
    collisions = {m: record[m + "_collision"] for m in response.MODES}
    result = response.diagnose(domain, entry, assets, threshold, collisions)
    tmp = path.with_suffix(".pending.gz")
    pd.to_pickle(
        result, tmp, compression={"method": "gzip", "compresslevel": 1, "mtime": 0}
    )
    tmp.replace(path)


def verify(summary, rows):
    assert sum(r["steps"] for r in rows) == summary["steps"] <= response.CAP
    assert len(rows) == summary["attempts"] and rows
    assert np.array_equal(
        np.cumsum([r["steps"] for r in rows]), [r["cumulative"] for r in rows]
    )
    assert all(r["start"] == 0 and 0 < r["steps"] <= 149 for r in rows)
    for i in {r["candidate"] for r in rows}:
        group = [r for r in rows if r["candidate"] == i]
        assert len({r["parameters"] for r in group}) == 1
        for m in response.MODES:
            x = [r for r in group if r["mode"] == m]
            assert x and [r["repeat"] for r in x] == ([1, 2] if x[0]["safe"] else [1])
            if x[0]["direction"] or i == summary["common"]:
                assert len(x) == 2 and all(
                    r["usable"]
                    and r["safe"]
                    and r["reproduced"]
                    and r["direction"]
                    and r["steps"] == 149
                    for r in x
                )
    assert summary["common"] in {r["candidate"] for r in rows} | {-1}
    assert summary["common"] < 0 or not summary["censored"]


def run(dataset, model, workers):
    global domain, dest, cases, assets, threshold
    domain = dataset
    folder = PANELS[domain, model]
    panel = roster(folder)
    spec = lane.read(folder / "execution.json")
    threshold = spec["threshold" if domain == "rounD" else "det_m"]
    cases, assets = inputs(domain, model, folder, spec)
    assert set(cases) == set(panel.instance)
    dest = folder / "joint"
    (dest / "traces").mkdir(parents=True, exist_ok=True)
    freeze(
        dest / "protocol.json",
        dict(
            domain=domain,
            model=model,
            seed=20260926,
            start=0,
            mode_order=list(response.MODES),
            step_cap=response.CAP,
            implementation=sha256(Path(response.__file__)),
            execution=sha256(folder / "execution.json"),
            inputs=sha256(folder / "outcomes.csv.gz"),
            end_risk=sha256(Path(response.end_risk.__file__)),
            minimum_screening_loss_pct=5,
            full_steps=149,
            duplicate_on_safe=True,
        ),
    )
    jobs = panel[panel.both].to_dict("records")
    with get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_case, jobs), 1):
            if i % 10 == 0:
                print(domain, model, i, len(jobs), flush=True)
    results, ledger = [], []
    for obs in jobs:
        key = obs["instance"]
        summary, rows, traces = pd.read_pickle(dest / "traces" / (key + ".pkl.gz"))
        verify(summary, rows)
        results.append(dict(instance=key, **summary))
        for r in rows:
            trace = traces[r["candidate"], r["mode"]]
            assert len(trace["states"]) == 1 + r["steps"]
            ledger.append(dict(root=obs["root"], instance=key, **r))
    frame = panel.merge(
        pd.DataFrame(results), on="instance", how="left", validate="1:1"
    )
    frame["D"] = frame.common.ge(0)
    assert not (frame.D & ~frame.both).any()
    frame.to_csv(dest / "roots.csv", index=False)
    pd.DataFrame(ledger).to_csv(dest / "executions.csv.gz", index=False)
    print(
        domain,
        model,
        len(frame),
        len(jobs),
        frame.D.sum(),
        len(ledger),
        frame.steps.sum(),
        flush=True,
    )


if __name__ == "__main__":
    for d, a in PANELS:
        if d in sys.argv[2:]:
            run(d, a, int(sys.argv[1]))
