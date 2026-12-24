"""Compare executed and reference prefixes with the same fixed Train/Val neighborhoods."""

import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.comparison.diagnostic_tables import increment, support_table
from ads.comparison.search_support import ROOTS, assess, calibrate, context, run


def observations(domain, dest, values):
    if domain == "exiD":
        from ads.carl.exiD.diagnostic_search import search

        sampler = search.ScenarioSampler(domain, search.WORLD, "tail", "cuda")
        cohort = values["state"].rows
    else:
        cohort = values["rows"]
    for r in cohort:
        k = r["attempt"]
        obs = {"attempt": k, "status": "not_admitted"}
        if (
            not r["eligible"]
            or r["ads_steps"] < 5
            or (r["violation"] and r["ads_steps"] == 5)
        ):
            if r["eligible"]:
                obs["status"] = "truncated"
            yield obs
            continue
        trace = pd.read_pickle(dest / "traces" / f"{k:06}.pkl.gz")
        if domain == "exiD":
            root, z = values["state"].latents[k]
            assert root == r["root_id"]
            ((_, scene),) = sampler.decode(
                z.topology,
                z.structure[None],
                z.dimensions[None],
                z.initial[None],
                z.knots[None],
            )
            assert search.root_digest(search.encode_scene(scene)) == r["root_sha256"]
            size = scene.size
        else:
            size = trace["scene"]["size"]
        emp = trace["Emp"]
        state = emp["states"][:6]
        h = state[:, :, 2]
        v = state[:, :, 3:4] * np.stack((np.cos(h), np.sin(h)), axis=-1)
        obs.update(
            context(
                np.concatenate((state[:, :, :3], v), axis=2), emp["visible"][:6], size
            )
        )
        yield obs


def full(domain, dest):
    start = perf_counter()
    if not (dest / "support.csv.gz").exists():
        run(domain, dest)
    trees = calibrate(domain)
    _, values = pd.read_pickle(dest / "progress.pkl")
    raw = values["state"].rows if domain == "exiD" else values["rows"]
    support = pd.DataFrame(observations(domain, dest, values))
    frame = assess(support, trees)
    frame.to_csv(dest / "executed_support.csv.gz", index=False)
    t = pd.DataFrame(raw)
    increment(t)
    t = t.join(
        frame.drop(columns="attempt").rename(columns={"maneuver": "planned_maneuver"})
    )
    support_table(t).to_csv(dest / "executed_natural_support.csv", index=False)
    print(domain, dest, perf_counter() - start, pd.crosstab(t.status, t.F), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for domain, root in ROOTS.items():
        for path in sorted(root.glob("*/*/*/attempts.csv.gz")):
            if "preflight" in path.parts or (
                sys.argv[1:] and domain not in sys.argv[1:]
            ):
                continue
            if not (path.parent / "executed_natural_support.csv").exists():
                full(domain, path.parent)
