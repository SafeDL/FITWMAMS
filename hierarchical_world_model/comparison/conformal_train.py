"""Isolated per-recording extraction, Train fitting and Val pair calibration."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numba import njit

from ads.comparison.protocol import SEED, freeze, sha256
from hierarchical_world_model.exid_ind import curved_calibration as lane
from hierarchical_world_model.highD import calibrate_error_trajectories as high
from hierarchical_world_model.src import frenet_conformal as fc
from normalizing_flow.rounD.conditions import observation, observed_frames, read_events
from process_dataset.exid_ind.curved_slots import decode_route
from process_dataset.rounD.config import HISTORY, N
from process_dataset.rounD.road import RoundaboutRoadGraph

ROOT = Path("results/hierarchical_world_model")
DOMAINS = ("highD", "exiD")
ALL_DOMAINS = ("highD", "exiD", "rounD", "inD")
BLIND_DOMAINS = ("rounD", "inD")
SPLITS = ("train", "val", "test")
EPOCHS = 16
LABEL = "修改后的冻结回归"


def scope_label(domain):
    if domain not in ALL_DOMAINS:
        raise ValueError(domain)
    return LABEL if domain in DOMAINS else "跨拓扑零泄露盲测"


def folder(domain):
    if domain not in ALL_DOMAINS:
        raise ValueError(domain)
    return ROOT / domain / "conformal_handover"


def observations(domain="exiD"):
    if domain not in ("exiD", "inD"):
        raise ValueError(domain)
    return lane.Observations(domain, lane.domain_run(domain, lane.MAPPED_EXIT_WORLD))


def partition(domain):
    if domain == "highD":
        split = high.recording_splits()
        sizes = (42, 9, 9)
    elif domain == "rounD":
        events = read_events()[["recording_id", "split"]].drop_duplicates()
        assert len(events) == 22
        split = {
            key: sorted(map(int, events.loc[events.split == key, "recording_id"]))
            for key in SPLITS
        }
        sizes = (15, 3, 4)
    else:
        obs = observations(domain)
        obs.require_log_replay_gate()
        split = {
            s: sorted(
                int(i) for i, r in obs.split["recordings"].items() if r["split"] == s
            )
            for s in SPLITS
        }
        sizes = (64, 14, 15) if domain == "exiD" else (21, 6, 6)
        assert len(obs.split["recordings"]) == sum(sizes)
    assert tuple(len(split[s]) for s in SPLITS) == sizes
    assert len(set().union(*split.values())) == sum(sizes)
    return split


@njit(cache=True)
def pairs(state, groups, eligible):
    found = []
    for i in range(len(state)):
        if eligible[i]:
            j = i + 1
            while j < len(state) and groups[i] == groups[j]:
                if (
                    eligible[j]
                    and np.hypot(state[i, 0] - state[j, 0], state[i, 1] - state[j, 1])
                    <= fc.RANGE
                ):
                    found.append((i, j))
                j += 1
    if not found:
        return np.empty((0, 2), np.int64)
    return np.array(found, dtype=np.int64).reshape(-1, 2)


def straight(rec, train):
    path = high.ROOT / "process_dataset/highD/config.yaml"
    cfg = high.load_config(path)
    raw = high.prepare_recording(
        high.resolve_data_path(cfg["paths"]["raw_dir"], path), rec, cfg
    )
    high.canonical_lateral(raw, high.parse_lane_markings(raw.recording_meta))
    t = raw.tracks
    ids, frames = (t.index.get_level_values(k).to_numpy() for k in ("id", "frame"))
    meta = raw.tracks_meta.loc[ids]
    group = frames * 3 + meta.drivingDirection.to_numpy()
    valid = ~t._abnormal.to_numpy()
    idx = np.flatnonzero(valid & (frames % (15 if train else 1) == 0))
    idx = idx[np.argsort(group[idx], kind="stable")]
    state = np.column_stack(
        (
            t.x,
            t.y,
            np.arctan2(t.yVelocity, t.xVelocity),
            np.hypot(t.xVelocity, t.yVelocity),
        )
    )
    size = meta[["width", "height"]].to_numpy(float)[idx]
    x = fc.neighbours(state[idx], group[idx], valid[idx], size)
    bad = np.r_[0, (~valid).cumsum()]
    end = np.minimum(idx + fc.STEPS, len(t) - 1)
    ok = (
        (ids[idx] == ids[end])
        & (frames[end] - frames[idx] == fc.STEPS)
        & (bad[end + 1] == bad[idx])
    )
    ab = pairs(state[idx], group[idx], ok) if not train else np.empty((0, 2), int)
    keep = np.flatnonzero(ok)
    remap = ok.cumsum() - 1
    a = idx[keep]
    hist = np.maximum(0, a[:, None] + np.arange(1 - fc.HISTORY, 1))
    good = (
        valid[hist]
        & (ids[hist] == ids[a, None])
        & (frames[hist] == frames[a, None] + np.arange(1 - fc.HISTORY, 1))
    )
    h = fc.histories(state[hist], good, np.zeros(len(a)))
    origin = state[a, :3]
    future = state[a[:, None] + fc.NODES, :3]
    return dict(
        h=h,
        x=x[keep],
        origin=origin,
        future=future,
        target=future - origin[:, None],
        size=size[keep],
        ab=remap[ab],
        identity=np.column_stack((frames[a], ids[a])),
    )


def lane_windows(domain, rec):
    obs = observations(domain)
    rows = obs.windows.query("recording_id==@rec and slot_index>=0").sort_values(
        ["frame", "ego_id"]
    )
    with np.load(obs.run / "slots/recordings" / f"{rec:02d}.npz") as data:
        actors = data["actors"]
    for row in rows.itertuples():
        scene, raw, sd = obs.scene(rec, row.slot_index)
        yield (
            row,
            scene,
            raw,
            sd,
            actors[row.slot_index, : len(scene.paths)],
            lane.occupancy_mask(scene).T,
            scene.route_keys,
        )


def ring_windows(rec):
    graph = RoundaboutRoadGraph()
    rows = read_events().query("recording_id==@rec").sort_values(["frame", "ego_id"])
    for row in rows.itertuples():
        scene, state, coords = observation(row, graph)
        count = len(scene.routes)
        ids = np.array(row.track_ids.split(), dtype=np.int64)
        assert len(ids) == count and ids[0] == row.ego_id
        keys = [",".join(map(str, route)) for route in scene.routes]
        yield (
            row,
            scene,
            state[:count, HISTORY : HISTORY + N],
            coords[:count, HISTORY : HISTORY + N],
            ids,
            observed_frames(row)[:count, HISTORY:],
            keys,
        )


def curved(domain, rec, train):
    return route_samples(lane_windows(domain, rec), train)


def ring(rec, train):
    return route_samples(ring_windows(rec), train)


def route_samples(windows, train):
    blocks = []
    offset = 0
    names = {}
    seen = set()
    for row, scene, raw, sd, ids, live, keys in windows:
        paths = scene.paths
        n = len(paths)
        pose = np.concatenate(
            (raw[:n, :, :3], np.linalg.norm(raw[:n, :, 3:5], axis=-1, keepdims=True)),
            axis=-1,
        )
        anchors = np.arange((-row.frame) % 15, 150 - fc.STEPS, 15)
        f, i = np.where(live[:, anchors].T)
        f = anchors[f]
        current = pose[i, f]
        x = fc.neighbours(current, f, np.ones(len(i), bool), scene.size[i])
        for frame in anchors:
            sub = f == frame
            ctx = np.zeros((n, 12), np.float32)
            ctx[i[sub]] = x[sub]
            fc.map_context(paths, sd[:n, frame], pose[:, frame, 3], ctx, live[:, frame])
            x[sub] = ctx[i[sub]]
        ok = live[i, f + fc.STEPS]
        ab = pairs(current, f, ok) if not train else np.empty((0, 2), int)
        keep = np.flatnonzero(ok)
        if not len(keep):
            continue
        if train:
            unique = []
            for k in keep:
                key = (row.frame + f[k], ids[i[k]])
                if key not in seen:
                    unique.append(k)
                    seen.add(key)
            if not unique:
                continue
            keep = np.array(unique)
        ab = (ok.cumsum() - 1)[ab] + offset
        offset += len(keep)
        i, f = i[keep], f[keep]
        hist = f[:, None] + np.arange(1 - fc.HISTORY, 1)
        good = (hist >= 0) & live[i[:, None], hist.clip(0)]
        origin = sd[i, f]
        h = fc.histories(
            pose[i[:, None], hist.clip(0)], good, pose[i, f, 2] - origin[:, 2]
        )
        nodes = f[:, None] + fc.NODES
        target = sd[i[:, None], nodes] - origin[:, None]
        target[..., 2] = lane.wrap(target[..., 2])
        routes = np.array([names.setdefault(k, len(names)) for k in keys])
        blocks.append(
            dict(
                h=h,
                x=x[keep],
                origin=origin,
                target=target,
                future=pose[i[:, None], nodes, :3],
                size=scene.size[i],
                route=routes[i],
                ab=ab,
                identity=np.column_stack((row.frame + f, ids[i])),
            )
        )
    arrays = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    arrays["routes"] = np.array(list(names))
    if not train:
        a, b = arrays["ab"].T
        identity = arrays["identity"]
        keys = np.column_stack(
            (identity[a, 0], np.sort(np.stack((identity[a, 1], identity[b, 1]), 1), 1))
        )
        arrays["ab"] = arrays["ab"][np.unique(keys, axis=0, return_index=True)[1]]
    return arrays


def extract(job):
    domain, split, rec = job
    path = folder(domain) / "samples" / f"{split}_{rec:02}.npz"
    if not path.exists():
        if domain == "highD":
            data = straight(rec, split == "train")
        elif domain == "rounD":
            data = ring(rec, split == "train")
        else:
            data = curved(domain, rec, split == "train")
        if split == "train":
            data = {k: data[k] for k in ("h", "x", "target")}
        assert all(np.isfinite(data[k]).all() for k in ("h", "x", "target"))
        with path.with_suffix(".pending").open("wb") as stream:
            np.savez(
                stream,
                **{
                    k: v.astype(np.float32) if v.dtype.kind == "f" else v
                    for k, v in data.items()
                },
            )
        path.with_suffix(".pending").replace(path)
    with np.load(path) as z:
        print(domain, split, rec, len(z["h"]), flush=True)
    return path


def prepare(domain, splits):
    dest = folder(domain)
    (dest / "samples").mkdir(parents=True, exist_ok=True)
    split = partition(domain)
    freeze(
        dest / "training.json",
        dict(
            domain=domain,
            seed=SEED,
            recordings=split,
            epochs=EPOCHS,
            history_frames=10,
            route_frenet_context_dim=12,
            nodes=fc.NODES.tolist(),
            range_m=fc.RANGE,
            train_stride=15,
            evaluation_stride=1 if domain == "highD" else 15,
            anchors=(
                "every eligible same-direction pair"
                if domain == "highD"
                else "all active slot pairs on curved_calibration grid, unique recording/frame/unordered ids"
            ),
            device="RTX 4090 D",
            batch=4096,
            lr=0.003,
            weight_decay=0.01,
            beta_nll=0.5,
            factorized_kinematic_mean=True,
            single_sided_ordered_pairs=True,
            vel_cap=list(fc.VEL_CAP),
            accel_cap=list(fc.ACCEL_CAP),
        ),
    )
    jobs = [(domain, s, r) for s in splits for r in split[s]]
    with ProcessPoolExecutor(10) as pool:
        return list(pool.map(extract, jobs))


def fit(domain):
    dest = folder(domain)
    path = dest / "predictor.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = fc.Predictor().cuda()
    params = sum(p.numel() for p in model.parameters())
    assert params < 100000
    blocks = []
    for rec in partition(domain)["train"]:
        with np.load(dest / "samples" / f"train_{rec:02}.npz") as z:
            blocks.append(
                tuple(torch.from_numpy(z[k]).cuda() for k in ("h", "x", "target"))
            )
    h, x, y = (torch.cat(c) for c in zip(*blocks, strict=True))
    del blocks
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    rows = []
    for epoch in range(EPOCHS):
        total = torch.zeros((), device="cuda")
        for idx in torch.randperm(len(h), device="cuda").split(4096):
            mean, scale = model(h[idx], x[idx])
            residual = y[idx] - mean
            nll = 0.5 * (residual[..., :2] / scale).square() + scale.log()
            loss = (scale.detach() * nll).mean() + 0.5 * (
                residual[..., 2] / 0.04
            ).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, error_if_nonfinite=True
            )
            opt.step()
            total += loss.detach() * len(idx)
        sched.step()
        rows.append(
            dict(
                domain=domain,
                seed=SEED,
                device=torch.cuda.get_device_name(),
                epoch=epoch + 1,
                parameters=params,
                samples=len(h),
                loss=float(total / len(h)),
            )
        )
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(dest / "train.csv", index=False)
    torch.save(model.cpu().state_dict(), path)


def load(domain):
    model = fc.Predictor()
    model.load_state_dict(
        torch.load(
            folder(domain) / "predictor.pt", map_location="cpu", weights_only=True
        )
    )
    return model.eval()


@njit(cache=True)
def score(pred, true, size, ab, radii, box):
    """Single-sided ordered pair scoring: actor a is predicted ego, b is known partner."""
    n = len(ab)
    values = np.empty((2 * n, 5))
    adjacent = np.zeros(2 * n, np.bool_)
    for r in range(n):
        u_idx, v_idx = ab[r]
        for direction in range(2):
            i, j = (u_idx, v_idx) if direction == 0 else (v_idx, u_idx)
            row = 2 * r + direction
            worst = static = -np.inf
            total = 0.0
            parallel = True
            side = False
            for k in range(8):
                a, b = true[i, k], true[j, k]
                m = fc.box_normal(a, b, size[i], size[j])[0]
                mu, s, mu_euc = fc.anisotropic_clearance(
                    pred[i, k], b, size[i], size[j]
                )
                worst = max(worst, (mu - m) / s)
                static = max(static, mu_euc - m)
                total += s
                x, y = b[0] - a[0], b[1] - a[1]
                c, t = np.cos(a[2]), np.sin(a[2])
                parallel &= (
                    m > 0
                    and np.cos(a[2] - b[2]) > np.cos(0.1)
                    and 2.8 <= abs(y * c - x * t) <= 5.0
                )
                side |= abs(x * c + y * t) < (size[i, 0] + size[j, 0]) * 0.5
            radius = radii[i]
            values[row, 0] = worst
            values[row, 1] = total / 8
            values[row, 2] = static / radius
            values[row, 3] = radius
            values[row, 4] = box[i]
            adjacent[row] = parallel and side
    return values, adjacent


@torch.inference_mode()
def evaluate_record(job):
    domain, split, rec = job
    dest = folder(domain)
    model = load(domain)
    with np.load(dest / "samples" / f"{split}_{rec:02}.npz") as z:
        h, x = z["h"], z["x"]
        batches = [
            model(torch.from_numpy(h[j : j + 4096]), torch.from_numpy(x[j : j + 4096]))
            for j in range(0, len(h), 4096)
        ]
        mean, scale = (torch.cat(b).numpy() for b in zip(*batches, strict=True))
        origin = z["origin"]
        if domain == "highD":
            pred = fc.decode(None, origin[:, None], mean, scale)
            group = (
                (h[:, -1, 3] < -0.5).astype(int)
                + 2 * (abs(h[:, -1, 1]) > 0.15)
                + 4 * (h[:, -2, 2] == 0)
            )
        else:
            graph = (
                RoundaboutRoadGraph()
                if domain == "rounD"
                else observations(domain).graph(rec)
            )
            idx = z["route"]
            pred = np.empty((len(h), 8, 6))
            for i, key in enumerate(z["routes"]):
                route = (
                    graph.route(tuple(map(int, key.split(","))))
                    if domain == "rounD"
                    else graph.route(*decode_route(key))
                )
                mask = idx == i
                pred[mask] = fc.decode(
                    route, origin[mask, None], mean[mask], scale[mask]
                )
            group = np.zeros(len(h), int)
        with np.load(dest.parent / "paired_handover/paired_error_bank.npz") as bank:
            paths = bank["paths"]
            assert paths.shape[1] == 32
            radius = np.asarray(
                np.linalg.norm(paths[..., :2], axis=-1).max((1, 2))[group],
                dtype=np.float64,
            )
        future = np.asarray(z["future"], dtype=np.float64)
        box = (
            np.linalg.norm(pred[..., :2] - future[..., :2], axis=-1) / scale.max(-1)
        ).max(1)
        ab = z["ab"]
        size = np.asarray(z["size"], dtype=np.float64)
        ordered = np.empty((2 * len(ab), 2), np.int64)
        if len(ab):
            ordered[0::2] = ab
            ordered[1::2] = ab[:, ::-1]
        values, adj = score(pred, future, size, ab, radius, box)
        sample = np.random.default_rng(SEED + rec).permutation(np.flatnonzero(adj))[
            :512
        ]
        subset = ordered[sample]
        result = dest / f"{split}_{rec:02}_scores.npz"
        ids = z["identity"]
        np.savez_compressed(
            result,
            scores=values,
            adjacent=adj,
            sample=sample,
            pred_ego=pred[subset[:, 0]],
            true_other=future[subset[:, 1]],
            size_ego=size[subset[:, 0]],
            size_other=size[subset[:, 1]],
            identity=np.column_stack((ids[ordered[:, 0]], ids[ordered[:, 1], 1])),
        )
        print(split, domain, rec, len(values), flush=True)
        return result


def calculate(domain, split):
    assert split in ("val", "test")
    dest = folder(domain)
    if split == "test":
        assert (dest / "rule.json").exists()
    jobs = [(domain, split, r) for r in partition(domain)[split]]
    with ProcessPoolExecutor(6) as pool:
        files = list(pool.map(evaluate_record, jobs))
    blocks = []
    for path in files:
        with np.load(path) as z:
            blocks.append(z["scores"])
    values = np.concatenate(blocks)
    if split == "val":
        rows = [
            dict(
                alpha_pct=p,
                pairs=len(values),
                q=fc.quantile(values[:, 0], p),
                radius_factor=fc.quantile(values[:, 2], p),
                box_q=fc.quantile(values[:, 4], p),
            )
            for p in fc.ALPHAS
        ]
        freeze(
            dest / "calibration.json",
            dict(domain=domain, weights=sha256(dest / "predictor.pt"), quantiles=rows),
        )
        print(rows)
    else:
        test_summary(domain, files, blocks, values)


def test_summary(domain, files, blocks, values):
    dest = folder(domain)
    calibration = json.loads((dest / "calibration.json").read_text())
    assert calibration["weights"] == sha256(dest / "predictor.pt")
    rows = []
    detail = []
    for spec in calibration["quantiles"]:
        q = spec["q"]
        hits = (values[:, 0] <= q).sum()
        # Evaluation-only point on the static width/coverage curve. Never a gate parameter.
        factor = np.partition(values[:, 2], hits - 1)[hits - 1]
        stats = []
        for path, data in zip(files, blocks, strict=True):
            rec = int(path.stem.split("_")[1])
            with np.load(path) as z:
                pe, to, ue, vo = (
                    z["pred_ego"],
                    z["true_other"],
                    z["size_ego"],
                    z["size_other"],
                )
                point = one = two = 0
                for a, b, u, v in zip(pe, to, ue, vo, strict=True):
                    point += fc.conflict(a, a, b, u, v, 0.0, 0.15, True)
                    one += fc.conflict(a, a, b, u, v, q, 0.15, True)
                    two += any(
                        fc.box_normal(
                            pa,
                            pb,
                            u + 2 * spec["box_q"] * max(pa[4:]),
                            v,
                        )[0]
                        <= 0
                        for pa, pb in zip(a, b, strict=True)
                    )
                stats.append(
                    [
                        len(data),
                        data[:, 1].sum() * q,
                        data[:, 3].sum() * factor,
                        len(pe),
                        point,
                        one,
                        two,
                    ]
                )
                detail.append(
                    dict(
                        recording=rec,
                        alpha_pct=spec["alpha_pct"],
                        pairs=len(data),
                        coverage=(data[:, 0] <= q).mean(),
                        mean_margin=q * data[:, 1].mean(),
                        static_matched=factor * data[:, 3].mean(),
                        parallel=len(pe),
                        point=point,
                        directional=one,
                        omnidirectional=two,
                    )
                )
        stats = np.array(stats)
        n = len(stats)
        weights = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, size=2000)
        boot = weights @ stats
        lo, hi = np.quantile((boot[:, 1] - boot[:, 2]) / boot[:, 0], [0.025, 0.975])
        _, width, static, count, point, one, two = stats.sum(0)
        rows.append(
            dict(
                domain=domain,
                evaluation=scope_label(domain),
                alpha_pct=spec["alpha_pct"],
                q=q,
                pairs=len(values),
                coverage=hits / len(values),
                margin_m=width / len(values),
                static_raw_m=values[:, 3].mean(),
                static_raw_coverage=(values[:, 2] <= 1).mean(),
                static_val_m=spec["radius_factor"] * values[:, 3].mean(),
                static_val_coverage=(values[:, 2] <= spec["radius_factor"]).mean(),
                static_matched_m=static / len(values),
                matched_coverage=(values[:, 2] <= factor).mean(),
                delta_lo=lo,
                delta_hi=hi,
                parallel=int(count),
                point=int(point),
                directional=int(one),
                omnidirectional=int(two),
                reduction=1 - one / two if two else np.nan,
            )
        )
    pd.DataFrame(rows).to_csv(dest / "coverage.csv", index=False)
    pd.DataFrame(detail).to_csv(dest / "coverage_by_recording.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    domain = sys.argv[1]
    if sys.argv[2:] == ["test"]:
        assert (folder(domain) / "rule.json").exists()
        prepare(domain, ["test"])
        calculate(domain, "test")
    elif sys.argv[2:] == ["val"]:
        assert (folder(domain) / "predictor.pt").exists()
        calculate(domain, "val")
    else:
        prepare(domain, ["train", "val"])
        fit(domain)
        calculate(domain, "val")
