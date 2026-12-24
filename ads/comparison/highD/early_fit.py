"""Budget-matched clipped braking supervision from verified early B/D states."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.common.cross_domain_admission import atomic_json, locked
from ads.common.instances import array_hash, file_hash
from ads.common.randomness import PolicyRandomContext, named_stream
from ads.common.setup import load_policy
from ads.comparison.highD import early_anchors, student_fit
from ads.comparison.highD.brake_trial import BATCH, RATE, STEPS
from ads.comparison.highD.braking import MODEL, SEED
from ads.comparison.highD.early_stream import ARMS, DEST, NAME, PLAN, checked, original
from ads.comparison.highD.student_stream import KEYS
from ads.diffusion_planner.repair import configure_local_updates
from ads.diffusion_planner.repair_cohorts import read
from hierarchical_world_model.src.core.dynamics import HIGHD_INTEGRATION_SPEED_MAX_MPS

WEIGHTS = DEST / "weights.csv"
TRAIN = DEST / "training.csv"
PREFLIGHT = DEST / "preflight.csv"


def records():
    roster = checked().query("panel == 'training'").reset_index(drop=True)
    pools = {}
    for arm in ARMS:
        rows = pd.read_csv(DEST / arm / "replays.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(roster, rows[roster.columns])
        tried = rows[rows.replays > 0]
        ok = rows[rows.accepted]
        if (
            not rows.arm.eq(arm).all()
            or not tried.replays.eq(2).all()
            or not tried.collect_steps.eq(tried.frame).all()
            or not tried.frame.between(5, 120).all()
            or not tried.frame.mod(5).eq(0).all()
            or not tried.closing_mps.gt(0).all()
            or not tried.ttc_s.between(0, 6).all()
            or not tried.acceleration.le(-2).all()
            or not (tried.release.gt(0.5) if arm == "B" else tried.release.eq(0)).all()
            or not tried.replay_steps.eq(2 * (tried.frame + tried.steps)).all()
            or not ok.replays.eq(2).all()
            or not ok.progress_m.gt(0).all()
            or not ok.aligned.eq(True).all()
            or not ok.steps.ge(25).all()
            or not ok.frame.add(ok.steps).eq(149).all()
            or not ok.root.is_unique
        ):
            raise ValueError("Invalid early braking replay")
        np.testing.assert_allclose(ok.acceleration, ok.executed, atol=1e-5, rtol=0)
        pools[arm] = rows
    return pools


def selection(pools):
    eligible = {k: v[v.accepted] for k, v in pools.items()}
    n = len(eligible["B"])
    if n < BATCH:
        return {}
    if len(eligible["D"]) >= BATCH:
        n = min(n, len(eligible["D"]))
    else:
        del eligible["D"]
    return {
        k: df.iloc[
            np.random.default_rng(named_stream(SEED, NAME, k)).permutation(len(df))[:n]
        ].reset_index(drop=True)
        for k, df in eligible.items()
    }


def schedule(n):
    rng = np.random.default_rng(SEED)
    return np.stack([rng.choice(n, BATCH, replace=False) for _ in range(STEPS)])


def dataset(arm, anchors):
    samples, contexts = [], []
    for r in anchors.itertuples():
        with np.load(DEST / arm / "anchors" / r.features, allow_pickle=False) as saved:
            features = dict(saved)
        if array_hash(features, {}) != r.features_hash:
            raise ValueError("Changed reached features")
        samples.append({"features": features})
        contexts.append(
            (
                PolicyRandomContext(MODEL, SEED, "training", r.instance),
                int(r.frame) // 5,
            )
        )
    return anchors, samples, contexts


def batch(model, data, indices, step):
    prediction, raw, request, base = student_fit.forward(model, data, indices)
    loss = student_fit.penalty(request, base)
    norms = student_fit.gradient(loss, prediction)
    rows = data[0].iloc[indices][["arm", *KEYS]].copy()
    rows = rows.assign(
        anchor=indices,
        step=step,
        position=np.arange(len(indices)),
        request=request.detach().cpu().numpy(),
        speed_request=raw.detach().cpu().numpy(),
        base=base.detach().cpu().numpy(),
        prediction_gradient=norms,
        loss=loss.item(),
    )
    return loss, rows.assign(
        upper=rows.request >= 4,
        lower=rows.request <= -8,
        speed_saturated=rows.speed_request >= HIGHD_INTEGRATION_SPEED_MAX_MPS,
    )


def train(arm, anchors, indices):
    torch.manual_seed(SEED)
    start = perf_counter()
    initial = original()["A"]
    model = load_policy(MODEL, initial, device="cuda")
    if configure_local_updates(model) != read(PLAN)["trainable"]:
        raise ValueError("Changed training layers")
    data = dataset(arm, anchors)
    pre = pd.concat(
        [
            batch(model, data, np.arange(i, min(i + BATCH, len(anchors))), 0)[1]
            for i in range(0, len(anchors), BATCH)
        ]
    )
    parameters = [p for p in model.network.parameters() if p.requires_grad]
    prior = [p.detach().clone() for p in parameters]
    optimizer = torch.optim.Adam(parameters, lr=RATE)
    logs = []
    for step, ids in enumerate(indices, 1):
        loss, rows = batch(model, data, ids, step)
        keep = sum(
            (p - q).square().sum() for p, q in zip(parameters, prior, strict=True)
        )
        optimizer.zero_grad(set_to_none=True)
        (keep + loss).backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        logs.append(rows.assign(keep=keep.item(), update_norm=norm.item()))
    delta = (
        sum(
            (p.detach() - q).square().sum()
            for p, q in zip(parameters, prior, strict=True)
        )
        .sqrt()
        .item()
    )
    path = DEST / arm / "candidate.pth"
    model.save(path, optimizer=False)
    log = pd.concat(logs)
    active = int(log.prediction_gradient.gt(0).sum())
    weights = {
        "arm": arm,
        "source": file_hash(initial),
        "sha256": file_hash(path),
        "seed": SEED,
        "steps": STEPS,
        "batch": BATCH,
        "rate": RATE,
        "optimizer": "Adam",
        "coefficient": 1,
        "delta_l2": delta,
        "positive_draws": active,
        "viable": delta > 0 and active > 0,
        "training_s": perf_counter() - start,
    }
    print(weights, flush=True)
    return pre, log, weights


def costs(pools, pre, log):
    rows = []
    both = pd.concat(pools.values(), ignore_index=True)
    for arm, r in pools.items():
        row = {
            "arm": arm,
            "candidates": len(r),
            "triggered": int(r.replays.gt(0).sum()),
            "verified": int(r.accepted.sum()),
            "collect_steps": r.collect_steps.sum(),
            "replay_prefix_steps": 2 * r.frame.sum(),
            "replay_suffix_steps": 2 * r.steps.sum(),
            "total_steps": r.collect_steps.sum() + r.replay_steps.sum(),
            "wall_s": r.arm_wall_s.iloc[0],
            "replay_worker_s": r.replay_seconds.sum(),
        }
        for name, frame in {
            "candidate": both,
            "trigger": both[both.replays > 0],
            "verified": both[both.accepted],
            "selected": pre,
            "drawn": log,
        }.items():
            roots = set(frame[frame.arm == arm].root)
            other_roots = set(frame[frame.arm != arm].root)
            if name in {"selected", "drawn"}:
                row[name] = len(roots)
            row[name + "_intersection"] = len(roots & other_roots)
        for phase, frame in (("initial", pre), ("draw", log)):
            g = frame[frame.arm == arm]
            row[phase + "_positive"] = g.prediction_gradient.gt(0).sum()
            for key in ("upper", "lower", "speed_saturated"):
                row[phase + "_" + key] = g[key].sum()
        rows.append(row)
    return pd.DataFrame(rows)


def binding():
    inputs = [
        DEST / "seal.json",
        DEST / "isolation.json",
        DEST / "acquisition.json",
        Path(__file__),
        Path(student_fit.__file__),
        *[DEST / k / "replays.csv" for k in ARMS],
    ]
    acquisition = read(DEST / "acquisition.json")
    if acquisition["runner"] != file_hash(Path(early_anchors.__file__)) or acquisition[
        "replay"
    ] != file_hash(Path(early_anchors.replay.__file__)):
        raise ValueError("Acquisition source changed")
    return {
        str(p.relative_to(DEST) if DEST in p.parents else p.name): file_hash(p)
        for p in inputs
    }


def verify():
    if binding() != read(DEST / "fit.json"):
        raise ValueError("Different fit inputs")
    pools = records()
    selected = selection(pools)
    paths = original()
    pre = pd.read_csv(PREFLIGHT)
    log = pd.read_csv(TRAIN)
    weights = pd.read_csv(WEIGHTS).set_index("arm", verify_integrity=True)
    trained = (
        set(selected)
        if "B" in weights.index and weights.at["B", "viable"]
        else set(selected) & {"B"}
    )
    if (
        set(weights.index) != trained
        or set(log.arm) != trained
        or set(pre.arm) != trained
    ):
        raise ValueError("Wrong training arms")
    for arm, row in weights.iterrows():
        anchors = selected[arm]
        sched = schedule(len(anchors)).ravel()
        path = DEST / arm / "candidate.pth"
        draws = log[log.arm == arm]
        np.testing.assert_array_equal(draws.anchor, sched)
        np.testing.assert_array_equal(
            draws.step, np.repeat(np.arange(1, STEPS + 1), BATCH)
        )
        np.testing.assert_array_equal(draws.position, np.tile(np.arange(BATCH), STEPS))
        for frame, refs in [
            (pre[pre.arm == arm], anchors),
            (draws, anchors.iloc[sched]),
        ]:
            np.testing.assert_array_equal(frame[KEYS], refs[KEYS])
            np.testing.assert_allclose(frame.base, refs.executed, atol=1e-5, rtol=0)
        active = draws.prediction_gradient.gt(0).sum()
        if (
            row.positive_draws != active
            or row.viable != (active > 0 and row.delta_l2 > 0)
            or row.sha256 != file_hash(path)
            or row.source != file_hash(paths["A"])
            or (
                row.seed,
                row.steps,
                row.batch,
                row.rate,
                row.optimizer,
                row.coefficient,
            )
            != (SEED, STEPS, BATCH, RATE, "Adam", 1)
        ):
            raise ValueError("Different training settings or candidate")
        if row.viable:
            paths[arm] = path
    pd.testing.assert_frame_equal(
        costs(pools, pre, log),
        pd.read_csv(DEST / "costs.csv"),
        check_dtype=False,
    )
    return paths


def fit():
    settings = read(PLAN)["training"]
    if (
        settings["batch"],
        settings["steps"],
        settings["rate"],
        settings["coefficient"],
        settings["optimizer"],
    ) != (BATCH, STEPS, RATE, 1, "Adam"):
        raise ValueError("Training diverged from preregistration")
    if WEIGHTS.exists():
        verify()
        return
    pools = records()
    selected = selection(pools)
    atomic_json(DEST / "fit.json", binding())
    pre, logs, weights = [], [], []
    for arm, anchors in selected.items():
        stats, log, weight = train(arm, anchors, schedule(len(anchors)))
        pre.append(stats)
        logs.append(log)
        weights.append(weight)
        if arm == "B" and not weight["viable"]:
            break
    empty = pd.DataFrame(
        columns=[
            "arm",
            "root",
            "prediction_gradient",
            "upper",
            "lower",
            "speed_saturated",
        ]
    )
    first = pd.concat(pre) if pre else empty
    draws = pd.concat(logs) if logs else empty
    first.to_csv(PREFLIGHT, index=False)
    draws.to_csv(TRAIN, index=False)
    costs(pools, first, draws).to_csv(DEST / "costs.csv", index=False)
    pd.DataFrame(
        weights, columns=list(weights[0]) if weights else ["arm", "viable"]
    ).to_csv(WEIGHTS, index=False)
    verify()


if __name__ == "__main__":
    torch.set_num_threads(1)
    with locked(DEST / "fit.lock"):
        fit()
