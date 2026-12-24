"""Train the clipped DP B objective on one pass over distinct verified roots."""

import numpy as np
import pandas as pd
import torch

from ads.common.cross_domain_admission import locked
from ads.common.instances import array_hash, file_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.setup import load_policy
from ads.comparison.highD.brake_trial import BATCH, RATE, preservation, requests
from ads.comparison.highD.braking import FIT, MODEL, SEED
from ads.comparison.highD.student_anchors import BANK, training_roster
from ads.comparison.highD.student_stream import EXPANSION, TARGET
from ads.diffusion_planner.repair import configure_local_updates
from ads.diffusion_planner.repair_cohorts import read, verify
from hierarchical_world_model.src.core.dynamics import HIGHD_INTEGRATION_SPEED_MAX_MPS


def penalty(request, base):
    return preservation(request.clamp(-8.0, 4.0), base)


def gradient(loss, prediction):
    (derivative,) = torch.autograd.grad(loss, prediction, retain_graph=True)
    norms = derivative.flatten(1).norm(dim=1)
    if not torch.isfinite(norms).all():
        raise ValueError("Invalid prediction gradient")
    return norms.detach().cpu().numpy()


def selected(records, roster):
    pd.testing.assert_frame_equal(records[roster.columns], roster)
    anchors = records.loc[records.accepted.eq(True)].reset_index(drop=True)
    if (
        len(anchors) < TARGET
        or not anchors.root.is_unique
        or not anchors.panel.eq("training").all()
        or not anchors.frame.between(5, 120).all()
        or not anchors.frame.mod(5).eq(0).all()
        or not anchors.frame.add(anchors.steps).eq(149).all()
        or not anchors.replays.eq(2).all()
        or not anchors.progress_m.gt(0).all()
        or not anchors.aligned.eq(True).all()
        or not anchors.release.gt(0.5).all()
        or not anchors.acceleration.le(-2.0).all()
        or not anchors.features.eq(anchors.instance + ".npz").all()
    ):
        raise ValueError("Insufficient or invalid verified B training roots")
    np.testing.assert_allclose(
        anchors.executed, anchors.acceleration, atol=1e-5, rtol=0
    )
    return anchors.iloc[:TARGET]


def schedule():
    order = np.random.default_rng(SEED).permutation(TARGET)
    return [order[i : i + BATCH] for i in range(0, TARGET, BATCH)]


def data():
    records = pd.read_csv(EXPANSION / "replays.csv", float_precision="round_trip")
    anchors = selected(records, training_roster(records))
    samples, contexts = [], []
    for r in anchors.itertuples():
        with np.load(BANK / r.features, allow_pickle=False) as saved:
            features = dict(saved)
        if array_hash(features, {}) != r.features_hash:
            raise ValueError("Reached observation changed")
        samples.append({"features": features})
        contexts.append(
            (
                PolicyRandomContext(MODEL, SEED, "training", r.instance),
                int(r.frame) // 5,
            )
        )
    return anchors, samples, contexts


def forward(model, dataset, indices):
    anchors, samples, contexts = dataset
    prediction = model.native_sample(
        [samples[j] for j in indices], [contexts[j] for j in indices], track_grad=True
    )
    offset, speed, base = torch.as_tensor(
        anchors.iloc[indices][
            ["rear_offset_m", "speed_mps", "acceleration"]
        ].to_numpy(),
        device=prediction.device,
        dtype=prediction.dtype,
    ).T
    raw, request = requests(prediction, offset, speed)
    return prediction, raw, request, base


def preflight(policy, dataset):
    roots = dataset[0].root
    stats = []
    for start in range(0, len(roots), BATCH):
        ids = np.arange(start, min(start + BATCH, len(roots)))
        prediction, raw, request, base = forward(policy, dataset, ids)
        norms = gradient(penalty(request, base), prediction)
        for j, idx in enumerate(ids):
            stats.append(
                {
                    "root": roots.at[idx],
                    "anchor": idx,
                    "request": request[j].item(),
                    "speed_saturated": bool(raw[j] >= HIGHD_INTEGRATION_SPEED_MAX_MPS),
                    "upper": bool(request[j] >= 4),
                    "lower": bool(request[j] <= -8),
                    "release": (request[j].clamp(-8, 4) - base[j]).item(),
                    "clipped_gradient": norms[j],
                }
            )
    frame = pd.DataFrame(stats)
    frame.to_csv(EXPANSION / "preflight.csv", index=False)
    effective = int(frame.clipped_gradient.gt(0).sum())
    print("B preflight", len(frame), effective, flush=True)
    if effective < BATCH:
        raise ValueError("Insufficient nonzero clipped gradients")


def fit():
    torch.set_num_threads(1)
    output = EXPANSION / "B/candidate.pth"
    if output.exists() or (EXPANSION / "weights.csv").exists():
        raise FileExistsError("Refusing to replace the trained B candidate")
    dataset = data()
    training = read(FIT / "conservative_training.json")
    initial = verify(training["candidate"])
    plan = read(EXPANSION / "protocol.json")
    if (
        training["updates"] != 250
        or file_hash(initial) != plan["initial"]
        or plan["target"] != TARGET
        or plan["seed"] != SEED
        or plan["shield"]
        or plan["teacher"] != read(FIT / "protocol.json")["official"]["sha256"]
    ):
        raise ValueError("Inconsistent starting point or training protocol")
    torch.manual_seed(SEED)
    model = load_policy(MODEL, initial, device="cuda")
    if configure_local_updates(model) != training["trainable"]:
        raise ValueError("Changed trainable parameters")
    preflight(model, dataset)
    parameters = [p for p in model.network.parameters() if p.requires_grad]
    prior = [p.detach().clone() for p in parameters]
    optimizer = torch.optim.Adam(parameters, lr=RATE)
    logs = []
    batches = schedule()
    for step, indices in enumerate(batches, 1):
        prediction, raw, request, base = forward(model, dataset, indices)
        keep = sum(
            (p - q).square().sum() for p, q in zip(parameters, prior, strict=True)
        )
        loss = penalty(request, base)
        norms = gradient(loss, prediction)
        optimizer.zero_grad(set_to_none=True)
        (keep + loss).backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        for j, idx in enumerate(indices):
            logs.append(
                {
                    "step": step,
                    "position": j,
                    "anchor": idx,
                    "root": dataset[0].at[idx, "root"],
                    "request": request[j].item(),
                    "speed_request": raw[j].item(),
                    "base": base[j].item(),
                    "prediction_gradient": norms[j],
                    "update_norm": norm.item(),
                    "keep": keep.item(),
                    "loss": loss.item(),
                }
            )
    history = pd.DataFrame(logs)
    if history.root.nunique() != TARGET or not history.prediction_gradient.gt(0).any():
        raise ValueError("Incomplete coverage or no effective supervision")
    if all(torch.equal(p, q) for p, q in zip(parameters, prior, strict=True)):
        raise ValueError("Unchanged B weights")
    history.to_csv(EXPANSION / "training.csv", index=False)
    model.save(output, optimizer=False)
    receipt = {
        "arm": "B",
        "source": file_hash(initial),
        "sha256": file_hash(output),
        "common_updates": 250,
        "seed": SEED,
        "optimizer": "Adam",
        "rate": RATE,
        "steps": len(batches),
        "batch": BATCH,
        "roots": history.root.nunique(),
        "nonzero_gradient": history.prediction_gradient.gt(0).sum(),
        "training": file_hash(EXPANSION / "training.csv"),
        "replays": file_hash(EXPANSION / "replays.csv"),
        "protocol": file_hash(EXPANSION / "protocol.json"),
    }
    pd.DataFrame([receipt]).to_csv(EXPANSION / "weights.csv", index=False, mode="x")
    print(receipt, flush=True)


if __name__ == "__main__":
    with locked(EXPANSION / "fit.lock"):
        fit()
