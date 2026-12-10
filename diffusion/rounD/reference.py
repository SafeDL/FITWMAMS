"""Masked diffusion of joint Frenet residuals about the PCHIP soft plans."""

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from torch import nn

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from diffusion.shared.masked_residual import MaskedResidualDiffusion
from normalizing_flow.rounD.conditions import (
    CONTEXT_DIM,
    DIM,
    KNOTS,
    observation,
    observed_frames,
    read_events,
)
from normalizing_flow.shared.utils import set_seed
from process_dataset.rounD.config import HISTORY, RESULTS, SEED, K, N
from process_dataset.rounD.road import RoundaboutRoadGraph, fit_corridor
from process_dataset.shared.geometry import wrap
from tools.dataset_paths import world_component

DIFFUSION_RESULTS = world_component(RESULTS, "diffusion")

SAMPLES = np.r_[np.arange(0, N - 1, 5), N - 1]
EPOCHS = 45
STEPS = 100
INFERENCE_STEPS = 18


def condition(scene):
    values = np.zeros((K + 1, DIM), np.float32)
    values[:len(scene.routes)] = scene.physical
    values /= np.asarray([1, 1, .3, 12, 6, 2, 20, 20, 20, 1, 1, 1], np.float32)
    ctx = scene.context()
    free = np.zeros((K, len(SAMPLES), 1), dtype=np.float32)
    for i, (first, last) in enumerate(scene.activity[1:]):
        knots = np.rint(first + KNOTS * (last - first) / (N - 1)).astype(int)
        free[i, :, 0] = (SAMPLES > first) & (SAMPLES < last) & ~np.isin(SAMPLES, knots)
    return np.concatenate((values, ctx), axis=1).ravel(), free


def examples(rows, graph):
    out, masks, contexts = [], [], []
    for event in rows.itertuples(index=False):
        scene, _, coordinates = observation(event, graph)
        ctx, mask = condition(scene)
        mask = mask * observed_frames(event)[1:, HISTORY + SAMPLES, None]
        residual = np.zeros((K, len(SAMPLES), 2), np.float32)
        residual[:len(scene.routes) - 1] = (coordinates[1:len(scene.routes), HISTORY + SAMPLES, :2]
                                             - scene.soft()[1:, SAMPLES])
        out.append(residual)
        masks.append(mask)
        contexts.append(ctx)
    return tuple(np.asarray(x, np.float32) for x in (out, masks, contexts))


def train(device):
    set_seed(SEED)
    graph = RoundaboutRoadGraph()
    rows = read_events()
    train, train_mask, train_c = examples(rows[rows.split == "train"], graph)
    val, val_mask, val_c = examples(rows[rows.split == "val"], graph)
    scale = np.maximum(train[train_mask[..., 0].astype(bool)].std(0), [0.12, .04]).astype(np.float32)
    x, m, c, vx, vm, vc = [torch.as_tensor(v, device=device) for v in
                          (train / scale, train_mask, train_c, val / scale, val_mask, val_c)]
    model = MaskedResidualDiffusion(K * len(SAMPLES) * 2, (K + 1) * (DIM + CONTEXT_DIM), STEPS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=1e-4)
    validation = torch.Generator(device=device).manual_seed(SEED + 890)
    fixed_t = torch.randint(STEPS, (len(vx),), generator=validation, device=device)
    fixed_noise = torch.randn(vx.shape, device=device, generator=validation)
    best, records = float("inf"), []
    checkpoint = DIFFUSION_RESULTS / "reference_diffusion.pt"
    for epoch in range(EPOCHS):
        step_losses = []
        model.train()
        for ids in torch.randperm(len(x), device=device).split(192):
            batch = x[ids]
            loss = model.objective(batch, m[ids], c[ids],
                                   torch.randint(STEPS, (len(ids),), device=device), torch.randn_like(batch))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            step_losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            val_loss = np.mean([float(model.objective(vx[i], vm[i], vc[i], fixed_t[i], fixed_noise[i]))
                                for i in torch.arange(len(vx), device=device).split(256)])
        records.append({"epoch": epoch + 1, "train_loss": float(np.mean(step_losses)), "val_loss": val_loss})
        if val_loss < best:
            best = val_loss
            torch.save({"scale": scale, "state": model.state_dict(), "epoch": epoch + 1}, checkpoint)
        if epoch % 10 == 0:
            print(records[-1], flush=True)
    directory = RESULTS / "world_assets"
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(directory / "reference_train_val.csv", index=False)
    entry = min(records, key=lambda r: r["val_loss"])
    write_json(directory / "reference_diffusion.json", {
        "checkpoint": str(checkpoint), "sha256": file_hash(checkpoint), "seed": SEED,
        "train_windows": len(x), "val_windows": len(vx), "train_recordings": sorted(map(int, rows[rows.split == "train"].recording_id.unique())),
        "val_recordings": sorted(map(int, rows[rows.split == "val"].recording_id.unique())),
        "epochs": EPOCHS, "selected_epoch": entry["epoch"], "selection_metric": "Val fixed-noise masked velocity loss",
        "val_loss": entry["val_loss"], "residual_scale_sd": scale.tolist(), "knots": KNOTS.tolist(),
        "target": "joint slot Frenet PCHIP residual over projected soft knots; only observed Train samples supervise loss",
        "geometry": "oriented footprints inside Lanelet2 polygons with a lateral inset applied to soft knots and sampled residual paths",
    })


class References:
    def __init__(self, device):
        data = torch.load(DIFFUSION_RESULTS / "reference_diffusion.pt", map_location="cpu", weights_only=False)
        self.model = MaskedResidualDiffusion(K * len(SAMPLES) * 2, (K + 1) * (DIM + CONTEXT_DIM), STEPS).to(device).eval()
        self.model.load_state_dict(data["state"])
        self.scale, self.device = data["scale"], device

    def residuals(self, scenes, seeds):
        ctx, mask = zip(*(condition(s) for s in scenes))
        x, m = (torch.as_tensor(np.stack(z), device=self.device) for z in (ctx, mask))
        noise = np.stack([np.random.default_rng(seed).standard_normal((K, len(SAMPLES), 2), dtype=np.float32)
                          for seed in seeds])
        standardized = self.model.sample(x, m, torch.as_tensor(noise, device=self.device), INFERENCE_STEPS).cpu().numpy()
        return standardized * self.scale


def curved_reference(scene, residual):
    base = scene.soft()
    count = len(scene.routes)
    correction = PchipInterpolator(SAMPLES, residual[:count - 1], axis=1)(np.arange(N))
    frames = np.arange(N)
    for i, (first, last) in enumerate(scene.activity[1:]):
        fade = np.clip(np.minimum(frames - first, last - frames) / 5, 0, 1)
        base[i + 1] += correction[i] * fade[:, None]
    tracks = []
    poses = scene.start()
    knots = scene.knots()
    for i, (path, xy, (first, last)) in enumerate(zip(scene.paths, base, scene.activity)):
        sl = slice(first, last + 1)
        xy = xy[sl]
        xy[0] = knots[i, 0]
        progress = np.maximum.accumulate(np.clip(xy[:, 0], xy[0, 0], path.s[-1]))
        lateral = gaussian_filter1d(np.clip(xy[:, 1], -2, 2), 2., mode="nearest")
        lateral[0] = xy[0, 1]
        pose = path.from_frenet(progress, lateral)
        movement = gaussian_filter1d(np.gradient(pose[:, :2], axis=0), 2.5, axis=0, mode="nearest")
        speed = np.linalg.norm(movement, axis=1) * 25
        course = np.where(speed > .35, np.arctan2(movement[:, 1], movement[:, 0]), pose[:, 2])
        beta = np.arcsin(np.clip(path.curvature(progress) * scene.size[i, 0] / 2, -.26, .26))
        yaw = wrap(gaussian_filter1d(np.unwrap(course - beta), 2., mode="nearest"))
        pose, lateral = fit_corridor(scene.graph, path, progress, lateral, yaw, scene.size[i])
        pose[0], speed[0] = poses[i], scene.physical[i, 3]
        track = np.column_stack((pose, speed, progress, lateral))
        full = track[np.clip(frames, first, last) - first].copy()
        full[:first, 3] = full[last + 1:, 3] = 0.
        tracks.append(full)
    return np.stack(tracks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    train(parser.parse_args().device)
