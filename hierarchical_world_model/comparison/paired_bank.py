"""Regenerate Train trajectories in scratch space and quantify whole-path compression."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from hierarchical_world_model.exid_ind import curved_calibration as lane
from hierarchical_world_model.highD import calibrate_error_trajectories as high
from hierarchical_world_model.rounD import calibration as ring

ROOT = Path("results/hierarchical_world_model")
SEED = 20260926
SIZES = (4, 8, 16, 32, 64)


def extract(job):
    domain, group, scratch = job
    if domain == "highD":
        high.CACHE = scratch
        high.raw_errors(group)
        return
    if domain == "rounD":
        errors = ring.extract(*group)[1]
    else:
        run = lane.domain_run(domain, lane.MAPPED_EXIT_WORLD)
        distance = lane.domain_config(domain)["interaction_distance_m"]
        errors = lane.extract(domain, run, distance, "train", group)[1]
    np.save(scratch / f"{domain}_{group[0]:02d}.npy", errors)
    print(domain, group[0], len(errors), flush=True)


def collect(scratch):
    jobs = []
    for domain in ("exiD", "rounD", "inD"):
        if domain == "rounD":
            rows = ring.read_events()
        else:
            run = lane.domain_run(domain, lane.MAPPED_EXIT_WORLD)
            data = lane.Observations(domain, run)
            data.require_log_replay_gate()
            rows = data.windows.query("slot_index >= 0").sort_values(
                ["recording_id", "frame", "ego_id"]
            )
        groups = rows.query("split == 'train'").groupby("recording_id")
        jobs.extend((domain, group, scratch) for group in groups)
    jobs.extend(("highD", i, scratch) for i in high.recording_splits()["train"])
    with ProcessPoolExecutor(22) as pool:
        list(pool.map(extract, jobs))
    high.CACHE = scratch
    high.tracking_errors(
        high.load_yaml(high.ROOT / "hierarchical_world_model/config.yaml")
    )


def blocks(files):
    for path in files:
        data = np.load(path, mmap_mode="r")
        for start in range(0, len(data), 8192):
            values = data[start : start + 8192].astype(np.float32)
            # Heading displacement at a 2 m lever arm, in metres.
            values[..., 2] *= 2
            yield values.reshape(len(values), -1)


def distances(x, y):
    return (x * x).sum(1)[:, None] + (y * y).sum(1) - 2 * (x @ y.T)


def reduce_paths(files, m):
    model = MiniBatchKMeans(
        n_clusters=m, random_state=SEED, n_init=1, batch_size=8192, reassignment_ratio=0
    )
    for x in blocks(files):
        model.partial_fit(x)
    best = np.full(m, np.inf)
    centers = model.cluster_centers_
    reps = np.empty_like(centers)
    for x in blocks(files):
        dist = distances(x, centers)
        ids = np.argmin(dist, axis=0)
        d = dist[ids, np.arange(m)]
        reps[d < best] = x[ids[d < best]]
        best = np.minimum(best, d)
    counts = np.zeros(m, dtype=np.int64)
    loss = 0.0
    for x in blocks(files):
        index = distances(x, reps).argmin(1)
        counts += np.bincount(index, minlength=m)
        loss += np.sum((x - reps[index]) ** 2, dtype=float)
    reps = reps.reshape(m, -1, 3)
    reps[..., 2] *= 0.5
    return loss / reps.shape[1], counts, reps


def curve(args):
    domain, group, files = args
    rows, models = [], {}
    for m in SIZES:
        loss, count, paths = reduce_paths(files, m)
        rows.append(dict(domain=domain, group=group, m=m, train=count.sum(), sse=loss))
        models[m] = (paths, count)
    return rows, models


def audit_train(scratch, domain):
    dest = ROOT / domain / "paired_handover"
    rows = []
    if domain == "highD":
        with np.load(high.MODEL_PATH) as frozen:
            reps = frozen["trajectories"]
        for i, group in enumerate(high.GROUPS):
            files = sorted(scratch.glob(f"*/{group}.npy"))
            reference = reps[i].copy()
            reference[..., 2] *= 2
            reference = reference.reshape(len(reference), -1)
            total = 0.0
            for x in blocks(files):
                nearest = distances(x, reference).argmin(1)
                total += np.sum((x - reference[nearest]) ** 2, dtype=float)
            n = sum(len(np.load(f, mmap_mode="r")) for f in files)
            rows.append(
                dict(
                    group=group,
                    train=n,
                    sse=total / high.STEPS,
                    rmse_m=(total / high.STEPS / n) ** 0.5,
                )
            )
        pd.DataFrame(rows).to_csv(dest / "frozen_distortion.csv", index=False)
        rows = []
        for rec in high.recording_splits()["train"]:
            record = json.loads((scratch / f"{rec:02d}/report.json").read_text())
            rows.append(dict(recording=rec, **record["counts"]))
    else:
        for path in sorted(scratch.glob(f"{domain}_*.npy")):
            rows.append(
                dict(
                    recording=int(path.stem.split("_")[1]),
                    trajectories=len(np.load(path, mmap_mode="r")),
                )
            )
    assert len(rows) == {"highD": 42, "exiD": 64, "inD": 21, "rounD": 15}[domain]
    pd.DataFrame(rows).assign(split="train").to_csv(
        dest / "train_recordings.csv", index=False
    )


def build(scratch, domain):

    jobs = [("highD", g, sorted(scratch.glob(f"*/{g}.npy"))) for g in high.GROUPS]
    totals = json.loads((high.OUTPUT / "calibration.json").read_text())["groups"]
    for d, n in (("exiD", 60877), ("rounD", 73292), ("inD", 4370)):
        totals[d] = n
        jobs.append((d, d, sorted(scratch.glob(f"{d}_*.npy"))))
    jobs = [job for job in jobs if job[0] == domain]
    with ProcessPoolExecutor(len(jobs)) as pool:
        outputs = list(pool.map(curve, jobs))
    table = pd.DataFrame([row for rows, _ in outputs for row in rows])
    assert all(row.train == totals[row.group] for row in table.itertuples())
    report = []
    models = [models for _, models in outputs]
    for domain, data in table.groupby("domain"):
        summary = data.groupby("m")[["train", "sse"]].sum()
        summary["rmse_m"] = (summary.sse / summary.train) ** 0.5
        summary["gain_to_double"] = 1 - summary.rmse_m.shift(-1) / summary.rmse_m
        # Resolution is fixed at 32 representatives per group; its sufficiency
        # is decided on Val by decision agreement with 64 (compliant_validation).
        summary["selected"] = summary.index == 32
        summary["domain"] = domain
        report.append(summary.reset_index())
        if domain == "highD":
            with np.load(high.MODEL_PATH) as bank:
                paths = bank["trajectories"]
                counts = np.rint(
                    bank["weights"]
                    * np.array([totals[g] for g in high.GROUPS])[:, None]
                ).astype(np.int64)
                np.testing.assert_allclose(
                    counts / counts.sum(1, keepdims=True), bank["weights"], rtol=1e-12
                )
            levels = {
                f"{key}_{m}": np.stack([part[m][i] for part in models])
                for m in SIZES
                for i, key in enumerate(("paths", "counts"))
            }
            levels["paths_32"], levels["counts_32"] = paths, counts
        else:
            levels = {
                f"{key}_{m}": models[0][m][i][None]
                for m in SIZES
                for i, key in enumerate(("paths", "counts"))
            }
            paths, counts = levels["paths_32"], levels["counts_32"]
        dest = ROOT / domain / "paired_handover"
        dest.mkdir(exist_ok=True)
        np.savez_compressed(
            dest / "paired_error_bank.npz",
            paths=paths,
            counts=counts,
            weights=counts / counts.sum(1, keepdims=True),
            **levels,
        )
    out = ROOT / domain / "paired_handover"
    out.mkdir(exist_ok=True)
    pd.concat(report).to_csv(out / "quantization.csv", index=False)
    table.to_csv(out / "train_groups.csv", index=False)
    audit_train(scratch, domain)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        collect(Path(directory))
        for domain in ("highD", "exiD", "rounD", "inD"):
            build(Path(directory), domain)
