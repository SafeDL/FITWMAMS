"""Five paired, unshielded frozen policies on independent exiD natural and tail roots."""

from pathlib import Path
from multiprocessing import get_context
from time import perf_counter
import sys

import numpy as np
import pandas as pd
from ads.carl.exiD import imitation_development as dev
from ads.comparison import end_risk
from ads.common.randomness import PolicyRandomContext
from ads.vector_planner.inD.panels import entries
from ads.comparison.protocol import sha256

OUT = dev.OUT / "independent"


def evaluate(item, arm, assets, model):
    meta = item[0]
    key = meta["instance_id"]
    stream = PolicyRandomContext("carl", 20260926, "final_test", key)
    start = perf_counter()
    w, decisions = dev.execute(item, assets, model, mode="final_test")
    seconds = perf_counter() - start
    assert not any(d["fallback"] for d in decisions)
    row = dev.assess_final_world({}, w, "exiD")
    return dict(
        instance=key,
        root=meta["root_sha256"],
        stream=stream.identity,
        panel=meta["source"],
        arm=arm,
        decisions=len(decisions),
        seconds=seconds,
        **row,
        **end_risk.curve(w, row, meta),
    )


def batch(job):
    i, arm = job
    path = OUT / "batches" / f"{arm}_{i:05}.csv"
    if not path.exists():
        policy = dev.model(arm)
        result = [evaluate(item, arm, assets, policy) for item in cases[i : i + 12]]
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(result).to_csv(tmp, index=False)
        tmp.replace(path)
    return path


def run(workers):
    global cases, assets
    manifest = dev.DEV / "frozen_weights.json"
    spec = dev.read(manifest)
    assert spec["weights"] == {a: sha256(p) for a, p in dev.weights().items()}
    assert dev.read(OUT / "panel.json")["inputs"] == sha256(OUT / "enrollment.json")
    obs = dev.Observations("exiD", dev.WORLD)
    assets = dev.world_assets(obs)
    cases = [item for k in ("natural", "tail") for item in entries(obs, OUT, k)]
    for col in ("root_sha256", "instance_id", "exogenous_sha256"):
        assert (
            len(set(item[0][col] for item in cases))
            == len(cases)
            == spec["pairs_per_layer"] * 2
        )
    dev.freeze(
        OUT / "execution.json",
        dict(
            panel=sha256(OUT / "panel.json"),
            runner=sha256(Path(__file__)),
            diagnostics=sha256(Path(end_risk.__file__)),
            manifest=sha256(manifest),
            shield=False,
            mode="final_test",
        ),
    )
    (OUT / "batches").mkdir(exist_ok=True)
    paths = []
    with get_context("fork").Pool(workers) as pool:
        for a in dev.WEIGHTS:
            for path in pool.imap(batch, [(i, a) for i in range(0, len(cases), 12)]):
                paths.append(path)
                if len(paths) % 20 == 0:
                    print(a, len(paths) * 12, flush=True)
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    assert (df.groupby("instance").stream.nunique() == 1).all()
    assert not df.duplicated(["instance", "arm"]).any() and len(df) == len(cases) * 5
    df.to_csv(OUT / "outcomes.csv.gz", index=False)


if __name__ == "__main__":
    run(int(sys.argv[1]))
