"""Offline natural-support diagnostics, isolated from the search feedback."""

import hashlib
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch

from ads.comparison.protocol import ADS, freeze, sha256
from ads.comparison.source_support import context, FEATURES, folder

ROOTS = {
    d: ADS / d / model / "diagnostic_search"
    for d, model in (("exiD", "carl"), ("rounD", "flow_planner"))
}


def matrix(part):
    x = part[list(FEATURES)].to_numpy(dtype=float, copy=True)
    x[:, 3] = np.minimum(x[:, 3], 6.0)
    return x


def calibrate(domain):
    source = folder(domain) / "history.csv.gz"
    history = pd.read_csv(source)
    # Keep missing observations separate from a visible pair with no intersection.
    data = history[history.gap.notna() & history.split.isin(["train", "val"])]
    trees = {}
    config = []
    for key, block in data.groupby(["maneuver", "role"]):
        train = block[block.split == "train"]
        val = block[block.split == "val"]
        tail = train[train["tail"]]
        if len(tail) < 5 or len(val) < 20:
            continue
        scale = matrix(train).std(0).clip(1e-5)
        tree = cKDTree(matrix(tail) / scale)
        distance = tree.query(matrix(val) / scale)[0]
        radius = np.quantile(distance, 0.95)
        config.append(
            dict(
                maneuver=key[0],
                role=key[1],
                train=len(train),
                tail=len(tail),
                val=len(val),
                scale=scale.tolist(),
                radius=radius,
            )
        )
        trees[key] = tree, scale, radius
    freeze(
        ROOTS[domain] / "support.json",
        dict(
            features=list(FEATURES),
            horizon=0.2,
            ttc_cap=6,
            minimum_tail=5,
            minimum_val=20,
            quantile=0.95,
            reference=sha256(source),
            source=sha256(Path(__file__)),
            criteria=config,
        ),
    )
    return trees


def reference_context(plan, activity, size):
    lo, hi = activity.T
    frames = np.arange(6)[:, None]
    visible = (lo <= frames) & (hi >= frames)
    a = plan[:, :6].transpose(1, 0, 2)
    h = a[:, :, 2]
    states = np.concatenate(
        [a[:, :, :3], a[:, :, 3:4] * np.stack([np.cos(h), np.sin(h)], -1)], axis=-1
    )
    return context(states, visible, size)


def references(domain, root, values):
    if domain == "exiD":
        from ads.carl.exiD.diagnostic_search import search

        flow = search.ScenarioSampler(domain, search.WORLD, "tail", "cuda")
        sampler = search.ReferenceSampler(
            search.Observations(domain, search.WORLD), "cuda"
        )
        iterator = zip(values["state"].rows, values["state"].latents, strict=True)
    else:
        iterator = ((r, None) for r in values["rows"])
    seen = {}
    for r, pair in iterator:
        record = dict(attempt=r["attempt"], status="no_reference")
        if "reference_sha256" not in r:
            yield record
            continue
        digest = r["reference_sha256"]
        if digest not in seen:
            if domain == "exiD":
                assert pair[0] == r["root_id"]
                scene, plan = search.materialize(pair[1], flow, sampler)
                activity, size = scene.activity, scene.size
            else:
                trace = pd.read_pickle(root / "traces" / f"{r['attempt']:06}.pkl.gz")
                plan = trace["plan"]
                activity, size = trace["scene"]["activity"], trace["scene"]["size"]
            assert (
                hashlib.sha256(np.ascontiguousarray(plan).tobytes()).hexdigest()
                == digest
            )
            seen[digest] = reference_context(plan, activity, size)
        record.update(**seen[digest], reference_sha256=digest)
        yield record


def assess(data, trees):
    data.loc[data.gap.isna() & data.role.notna(), "status"] = "no_visible"
    data.loc[data.gap.notna(), "status"] = "no_support_cell"
    data["tail_distance"] = np.nan
    for key, x in data.groupby(["maneuver", "role"]):
        if key in trees:
            tree, scale, radius = trees[key]
            distance = tree.query(matrix(x) / scale)[0]
            data.loc[x.index, "tail_distance"] = distance
            data.loc[x.index, "status"] = np.where(
                distance > radius, "outside", "inside"
            )
    return data


def run(domain, root):
    start = perf_counter()
    trees = calibrate(domain)
    _, values = pd.read_pickle(root / "progress.pkl")
    rows = pd.DataFrame(references(domain, root, values))
    data = assess(rows, trees)
    data.to_csv(root / "support.csv.gz", index=False)
    print(
        domain,
        root,
        len(data),
        perf_counter() - start,
        data.status.value_counts(),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for d in ROOTS:
        if len(sys.argv) == 1:
            calibrate(d)
        else:
            for path in ROOTS[d].glob(sys.argv[1] + "/*/*/attempts.csv.gz"):
                run(d, path.parent)
