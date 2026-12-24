"""Weighted local trajectory prior from complete Train tracks, with Val-only calibration."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import softmax

from ads.comparison.protocol import freeze, seed, sha256
from ads.comparison.search_support import ROOTS, folder

K = 16
TEMPERATURES = (0.1, 0.3, 1.0, 3.0)
CACHE = Path("/tmp") / ("fit_prior_" + sha256(Path(__file__))[:12])


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def partition(task):
    d, rid, part = task
    raw = Path("natural_dataset") / d / "data" / f"{rid:02d}_tracks.csv"
    fields = [
        "trackId",
        "frame",
        "xCenter",
        "yCenter",
        "heading",
        "xVelocity",
        "yVelocity",
        "length",
        "width",
    ]
    t = pd.read_csv(raw, usecols=fields)[fields].sort_values(["trackId", "frame"])
    t.heading = np.deg2rad(t.heading)
    tracks = {i: x.iloc[:, 1:].to_numpy() for i, x in t.groupby("trackId")}
    result = []
    for row in part.itertuples():
        hist = []
        for slot, actor in enumerate(map(int, row.actors.split())):
            track = tracks[actor]
            t0 = int(row.frame - track[0, 0])
            if t0 < 25 or t0 >= len(track):
                continue
            prefix = track[t0 - 25 : t0 + 1]
            assert np.array_equal(
                prefix[:, 0], np.arange(row.frame - 25, row.frame + 1)
            )
            hist.append((slot, prefix[:, 1:], track[t0 : t0 + 150]))
        assert len(hist) >= 2 and hist[0][0] == 0
        ego = hist[0][1]
        slot, op, truth = min(
            hist[1:], key=lambda x: np.linalg.norm(x[1][-1, :2] - ego[-1, :2])
        )
        origin = op[-1, :3]
        q = rotation(origin[2])
        relative = (ego[-1, :2] - origin[:2]) @ q
        features = np.concatenate(
            [
                relative,
                op[-1, 5:],
                ego[-1, 5:],
                *[((x[::5, 3:5] @ q).reshape(-1)) for x in (op, ego)],
            ]
        )
        forecast = None
        if len(truth) == 150:
            assert np.array_equal(truth[:, 0], np.arange(row.frame, row.frame + 150))
            forecast = np.column_stack(
                (
                    (truth[:, 1:3] - origin[:2]) @ q,
                    np.unwrap(truth[:, 3] - origin[2]),
                    np.linalg.norm(truth[:, 4:6], axis=1),
                )
            )
        result.append(
            (
                row.window,
                row.group,
                rid,
                slot,
                features,
                forecast,
                ego if row.split == "val" else None,
                op if row.split == "val" else None,
            )
        )
    return result


def fit(domain):
    cache = CACHE / (domain + ".pkl")
    if cache.exists():
        return pd.read_pickle(cache)
    cache.parent.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    df = pd.read_csv(folder(domain) / "history.csv.gz").query("pair and split!='test'")
    part = df.sort_values(["window"]).drop_duplicates("group")
    val = sorted(part[part.split == "val"].recording_id.unique())
    holdout = val[-1]
    jobs = [(domain, k, x) for k, x in part.groupby("recording_id")]
    fit_rows, calibration, pilot = [], [], []
    with ProcessPoolExecutor(4) as pool:
        for (_, rid, _), batch in zip(jobs, pool.map(partition, jobs), strict=True):
            if rid == holdout:
                pilot.extend(batch)
            elif rid in val:
                calibration.extend(r for r in batch if r[5] is not None)
            else:
                fit_rows.extend(r for r in batch if r[5] is not None)
    assert len(fit_rows) >= K and calibration and pilot
    x = np.stack([r[4] for r in fit_rows])
    size = x.std(0).clip(1e-5)
    lookup = cKDTree(x / size)
    paths = np.stack([r[5] for r in fit_rows])
    stats = []
    for r in calibration:
        dist, idx = lookup.query(r[4] / size, k=K)
        errors = np.linalg.norm(paths[idx, :, :2] - r[5][None, :, :2], axis=2).mean(1)
        stats.append([dist, errors.argmin(), errors.min()])
    losses = []
    for temp in TEMPERATURES:
        loss = np.mean(
            [
                -np.log(softmax(-(dist - dist.min()) / temp)[i].clip(1e-12))
                for dist, i, _ in stats
            ]
        )
        losses.append(float(loss))
    best = TEMPERATURES[np.argmin(losses)]
    rng = np.random.default_rng(seed(domain, "cat", "interface"))
    packets = []
    for i in rng.permutation(len(pilot))[:24]:
        key, group, rid, slot, features, _, ego, op = pilot[i]
        dist, idx = lookup.query(features / size, k=K)
        prob = softmax(-(dist - dist.min()) / best)
        choices = paths[idx].copy()
        choices[:, :, :2] = choices[:, :, :2] @ rotation(op[-1, 2]).T + op[-1, :2]
        choices[:, :, 2] += op[-1, 2]
        choices[:, 0, 3] = np.linalg.norm(op[-1, 3:5])
        packets.append(
            {
                "window": key,
                "group": group,
                "recording": rid,
                "slot": slot,
                "ego": ego,
                "opponent": op,
                "candidates": choices,
                "sources": [fit_rows[j][0] for j in idx],
                "probability": prob,
            }
        )
    spec = {
        "source": sha256(Path(__file__)),
        "master": 20260926,
        "train": len(x),
        "validation": len(stats),
        "val_pilot_recording": int(holdout),
        "candidates": K,
        "temperatures": list(TEMPERATURES),
        "negative_log_likelihood": losses,
        "selected": best,
        "mean_min_ade_m": float(np.mean([s[2] for s in stats])),
        "scale": size.tolist(),
        "pilot": [r["window"] for r in packets],
        "physical_steps": 0,
    }
    freeze(ROOTS[domain] / "opponent.json", spec)
    print(domain, len(x), len(stats), best, perf_counter() - start, flush=True)
    pd.to_pickle(packets, cache)
    return packets


if __name__ == "__main__":
    for d in ROOTS:
        fit(d)
