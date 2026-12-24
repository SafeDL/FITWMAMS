"""Causal following anchors in the original highD Train and Val recordings."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ads.comparison.highD.continuation_modes import OUT
from ads.comparison.protocol import freeze, sha256
from hierarchical_world_model.src.stochastic_drivers.raw_data import recording_splits
from process_dataset.highD.preprocess import prepare_recording
from process_dataset.shared.io_utils import load_config

DATA = Path("natural_dataset/highD/data")
CACHE = Path("/tmp") / ("highd_following_" + sha256(Path(__file__))[:16])
HISTORY = 5
WINDOW = 50
MINIMUM = 20
FEATURES = ("speed", "gap", "closing", "stimulus")
SCALES = np.array([5.0, 10.0, 2.0, 0.75])
METRICS = ("detected_s", "peak", "hard_s", "speed_loss", "minimum_gap", "end_risk")


def extract(recording):
    path = CACHE / f"{recording:02}.npz"
    if path.exists():
        return
    raw = prepare_recording(
        DATA, recording, load_config("process_dataset/highD/config.yaml")
    )
    t = raw.tracks.sort_index().reset_index()
    vehicle = t.id.to_numpy()
    frame = t.frame.to_numpy()
    leader = t.precedingId.to_numpy()
    x = t.x.to_numpy()
    length = raw.tracks_meta.width.reindex(vehicle).to_numpy()
    speed = np.hypot(t.xVelocity, t.yVelocity).to_numpy()
    dv = (speed - np.roll(speed, HISTORY)) / (HISTORY * 0.04)
    previous = np.roll(dv, 1)
    threshold = np.array([-1.0, -3.0, -5.0])
    onset = ((dv[:, None] <= threshold) & (previous[:, None] > threshold)).any(1)
    index = (vehicle.astype(np.int64) << 32) + frame
    assert (np.diff(index) > 0).all()
    i = np.flatnonzero(leader > 0)
    j = np.searchsorted(index, (leader[i].astype(np.int64) << 32) + frame[i])
    good = j < len(index)
    i, j = i[good], j[good]
    take = (
        (frame[j] == frame[i])
        & (vehicle[j] == leader[i])
        & ((frame[i] % 50 == 0) | onset[j])
    )
    i, j = i[take], j[take]
    valid = np.ones(len(i), bool)
    bad = np.r_[0, np.cumsum(t._abnormal.to_numpy())]
    for a in (i, j):
        lo = np.maximum(a - HISTORY, 0)
        hi = np.minimum(a + WINDOW, len(t) - 1)
        valid &= (
            (vehicle[lo] == vehicle[hi])
            & (frame[hi] - frame[lo] == HISTORY + WINDOW)
            & (bad[hi + 1] == bad[lo])
        )
    gap = x[j] - x[i] - (length[i] + length[j]) / 2
    valid &= (gap > 0) & (gap < 120)
    i, j = i[valid], j[valid]
    occupied = np.zeros(len(i), bool)
    for side in ("left", "right"):
        for role in ("Preceding", "Following", "Alongside"):
            who = t[f"{side}{role}Id"].to_numpy()[i]
            k = np.searchsorted(index, (who.astype(np.int64) << 32) + frame[i]).clip(
                max=len(index) - 1
            )
            occupied |= (
                (who > 0)
                & (vehicle[k] == who)
                & (frame[k] == frame[i])
                & (abs(x[k] - x[i]) <= 30)
            )
    a = i[:, None] + np.arange(-HISTORY, WINDOW + 1)
    b = j[:, None] + np.arange(-HISTORY, WINDOW + 1)
    features = np.column_stack((speed[i], gap[valid], speed[i] - speed[j], dv[j]))
    category = (
        (length[i] >= 8).astype(int) * 4 + (length[j] >= 8).astype(int) * 2 + occupied
    )
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        recording=np.full(len(i), recording),
        vehicle=vehicle[i],
        leader=vehicle[j],
        frame=frame[i],
        features=features,
        category=category,
        speed=speed[a],
        front=speed[b],
        gap=x[b] - x[a] - (length[i] + length[j])[:, None] / 2,
    )
    tmp.replace(path)


def read(ids):
    parts = []
    for rec in ids:
        with np.load(CACHE / f"{rec:02}.npz") as x:
            parts.append(dict(x))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def metrics(speed, front, gap, n):
    acc = (speed[:, HISTORY : HISTORY + n + 1] - speed[:, : n + 1]) / (HISTORY * 0.04)
    found = acc <= -1.0
    delay = np.where(found.any(1), found.argmax(1) * 0.04, np.nan)
    at = HISTORY + n
    closing = speed[:, at] - front[:, at]
    risk = (closing > 0) & (gap[:, at] <= np.maximum(2, 1.5 * closing))
    return np.column_stack(
        (
            delay,
            acc.min(1),
            0.04 * (acc[:, 1:] <= -3).sum(1),
            speed[:, HISTORY] - speed[:, at],
            gap[:, HISTORY : at + 1].min(1),
            risk,
        )
    )


class Support:
    def __init__(self, pool):
        self.pool = pool
        self.trees = {}
        for k in np.unique(pool["category"]):
            idx = np.flatnonzero(pool["category"] == k)
            self.trees[k] = idx, cKDTree(pool["features"][idx] / SCALES)

    def neighbors(self, k, features):
        if k not in self.trees:
            return np.array([], int), np.array([])
        idx, tree = self.trees[k]
        d, j = tree.query(features / SCALES, k=min(128, len(idx)))
        d, j = np.atleast_1d(d), np.atleast_1d(j)
        keep = ~pd.MultiIndex.from_arrays(
            [self.pool[name][idx[j]] for name in ("recording", "vehicle")]
        ).duplicated()
        return idx[j[keep]], d[keep]


def calibrate():
    CACHE.mkdir(exist_ok=True)
    split = recording_splits()
    ids = split["train"] + split["val"]
    assert not set(ids) & set(split["test"])
    with ProcessPoolExecutor(3) as pool:
        for i, _ in enumerate(pool.map(extract, ids), 1):
            print(i, len(ids), flush=True)
    train = read(split["train"])
    val = read(split["val"])
    support = Support(train)
    sample = np.arange(0, len(val["recording"]), 10)
    assert set(val["recording"][sample]) == set(split["val"])
    rows = []
    for i in sample:
        idx, d = support.neighbors(val["category"][i], val["features"][i])
        distance = d[MINIMUM - 1] if len(idx) >= MINIMUM else np.inf
        rows.append(
            dict(
                recording=val["recording"][i],
                vehicle=val["vehicle"][i],
                frame=val["frame"][i],
                strong=val["features"][i, 3] <= -3,
                distance=distance,
            )
        )
    quality = pd.DataFrame(rows)
    assert len(quality) == (len(val["frame"]) + 9) // 10
    cutoff = min(1.5, float(quality.distance.quantile(0.95)))
    quality["supported"] = quality.distance <= cutoff
    freeze(
        OUT / "following.json",
        dict(
            source=sha256(Path(__file__)),
            train=split["train"],
            val=split["val"],
            sample_hz=25,
            smoothing_frames=HISTORY,
            window=WINDOW,
            minimum_followers=MINIMUM,
            minimum_recordings=3,
            features=list(FEATURES),
            scales=SCALES.tolist(),
            radius=cutoff,
            calibration="Val every tenth, 95th percentile capped at 1.5",
            vehicle_length_cut_m=8,
            adjacent_m=30,
            detect=-1,
            hard=-3,
            quantiles=[0.05, 0.95],
        ),
    )
    quality.to_csv(OUT / "following_calibration.csv.gz", index=False)
    result = []
    for tag, data in (("train", train), ("val", val)):
        for rec in split[tag]:
            mask = data["recording"] == rec
            stim = data["features"][mask, 3]
            result.append(
                dict(
                    split=tag,
                    recording=rec,
                    anchors=mask.sum(),
                    followers=np.unique(data["vehicle"][mask]).size,
                    braking=(stim <= -1).sum(),
                    strong=(stim <= -3).sum(),
                    severe=(stim <= -5).sum(),
                    min_accel=stim.min(initial=0),
                )
            )
    pd.DataFrame(result).to_csv(OUT / "following_recordings.csv", index=False)
    print(cutoff, quality.groupby("strong").supported.agg(["size", "mean"]))


if __name__ == "__main__":
    calibrate()
