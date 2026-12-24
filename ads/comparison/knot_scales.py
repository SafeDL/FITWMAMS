"""Calibrate physical-coordinate perturbations to conditional Flow displacements on Val."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ads.comparison.protocol import seed, sha256, TABLES
from ads.common.new_ads_cases import freeze
from ads.comparison.highD.safety_stream import cohort_settings, load_world
from normalizing_flow.rounD import staged_flow as ring
from normalizing_flow.highD import scenario as straight
from diffusion.rounD.ablation import graph

LATENT = 0.2


def output(d):
    return Path("results/normalizing_flow") / d / "knot_comparison"


def ring_values(x):
    return np.concatenate([x[..., :3].cumsum(-1), x[..., 3:]], -1)


def undo(x):
    return np.concatenate(
        [np.diff(x[..., :3], axis=-1, prepend=0), x[..., 3:]], -1
    ).astype(np.float32)


def ring_raw(model, scenes, noise):
    context = np.stack([s.context() for s in scenes])
    values = np.zeros((len(scenes), ring.SLOTS, ring.C0_DIM), np.float32)
    for v, s in zip(values, scenes, strict=True):
        v[: len(s.routes)] = s.physical[:, :ring.C0_DIM]
    active, ctx, c0 = ring.tensor_inputs(context, values, model.device)
    x = model.model.knots.decode(
        noise, active, model.model.knot_context(ctx, c0, active)
    )
    return ring_values(x)


def high_raw(model, c0, slots, noise):
    valid = straight.feature_valid_from_slot_mask(model.schema, slots)
    norm = straight.normalize_features(c0, valid, model.schema)
    device = next(model.parameters()).device
    ctx = torch.as_tensor(
        np.column_stack([norm, slots]), dtype=torch.float32, device=device
    )
    sampled = straight._sample_flow(
        model.constraint_flow, ctx, base_noise=torch.as_tensor(noise, device=device)
    )
    return straight.inverse_constraint(
        sampled.cpu().numpy().reshape(-1, 6, 6), slots, model.schema, c0
    )[0]


def train_and_val(d):
    if d == "highD":
        from process_dataset.highD import run_risk_construction as src

        path = src.ROOT / "diffusion/highD/config.yaml"
        data = src.load_data_bundle(src.yaml.safe_load(path.read_text()), path.parent)
        table = data.flow_arrays
        mask = table["slot_mask"].astype(bool)
        train = table["split_index"] == 0
        fit = table["trajectory_constraint"][train][mask[train]]
        rows = np.flatnonzero((table["split_index"] == 1) & mask.any(1))
        chosen = np.random.default_rng(seed(d, "knot-val")).choice(
            rows, 256, replace=False
        )
        return fit, table["features"][chosen], mask[chosen], table["segment_id"][chosen]
    rows = ring.read_events()
    entries = rows.query("split=='train'")
    fit = []
    for r in entries.itertuples():
        scene = ring.observation(r, graph())[0]
        fit.append(ring_values(scene.physical[:, 6:]))
    subset = rows.query("split=='val'").sample(n=256, random_state=seed(d, "knot-val"))
    scenes = [ring.observation(r, graph())[0] for r in subset.itertuples()]
    mask = np.arange(ring.SLOTS) < np.array([len(s.routes) for s in scenes])[:, None]
    return np.concatenate(fit), scenes, mask, subset.event_id.to_numpy()


def rms(delta, mask):
    squared = np.where(mask, (delta**2).sum(-1), 0)
    return np.sqrt(squared.sum(-1) / (3 * mask.sum(-1)))


def variations(d, model, contexts, mask, latent, eps, covariance):
    n = len(mask)
    draws = eps.shape[1]
    z = np.concatenate(
        [latent[:, None], latent[:, None] + LATENT * eps], axis=1
    ).reshape(n * (draws + 1), -1)
    if d == "highD":
        x = high_raw(
            model,
            np.repeat(contexts, draws + 1, axis=0),
            np.repeat(mask, draws + 1, axis=0),
            z,
        )
    else:
        x = ring_raw(model, [s for s in contexts for _ in range(draws + 1)], z)
    x = x.reshape(n, draws + 1, mask.shape[1], 6)
    delta = eps.reshape(n, draws, mask.shape[1], 6) @ np.linalg.cholesky(covariance).T
    return x[:, 0], x[:, 1:], delta.astype(np.float32) * mask[:, None, :, None]


@torch.inference_mode()
def fit(d):
    dest = output(d)
    dest.mkdir(exist_ok=True, parents=True)
    train, val, mask, ids = train_and_val(d)
    cov = np.cov(train.T)
    np.savetxt(dest / "train_covariance.csv", cov, delimiter=",")
    rng = np.random.default_rng(seed(d, "knot-scale"))
    z = rng.standard_normal((256, mask.shape[1] * 6), dtype=np.float32)
    eps = rng.standard_normal((256, 8, z.shape[-1]), dtype=np.float32)
    model = (
        load_world(cohort_settings("highD_safety"))[0].flow
        if d == "highD"
        else ring.ScenarioSampler("tail", graph(), "cpu")
    )
    x, latent, delta = variations(d, model, val, mask, z, eps, cov)
    a = rms(latent - x[:, None], mask[:, None])
    b = rms(delta, mask[:, None])
    scale = np.sqrt((a**2).sum() / (b**2).sum())
    frame = pd.DataFrame(
        dict(
            window=np.repeat(ids, 8),
            draw=np.tile(np.arange(8), 256),
            slots=np.repeat(mask.sum(1), 8),
            latent_m=a.ravel(),
            physical_m=b.ravel() * scale,
        )
    )
    frame.to_csv(dest / "val_rms.csv", index=False)
    freeze(
        dest / "scale.json",
        dict(
            source=sha256(Path(__file__)),
            plan=sha256(TABLES / "safety_protocol.json"),
            val=sha256(dest / "val_rms.csv"),
            covariance=sha256(dest / "train_covariance.csv"),
            train_slots=len(train),
            latent=LATENT,
            physical=float(scale),
            tolerance=0.05,
            weight="equal origins and draws, equal active knots within draw",
            metric="RMS displacement in road longitudinal/lateral meters before projection and rejection",
        ),
    )
    print(d, scale, frame.latent_m.describe(), flush=True)


if __name__ == "__main__":
    fit(sys.argv[1])
