"""Train and decode masked Frenet residuals for directed traffic scenes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import isotonic_regression
from torch import nn

from diffusion.shared.masked_residual import MaskedResidualDiffusion
from normalizing_flow.exid_ind.curved_conditions import (
    C0_DIM,
    CONTEXT_DIM,
    K_DIM,
    KNOTS,
    Observations,
    context,
    fit_corridor,
)
from normalizing_flow.shared.utils import select_device, set_seed
from process_dataset.exid_ind.curved_slots import FRAMES, SLOTS
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import SEED, sha256
from tools.dataset_paths import world_component, world_directory

SAMPLES = np.r_[np.arange(0, FRAMES - 1, 5), FRAMES - 1]
STEPS = 100
INFERENCE_STEPS = 18
EPOCHS = 45
IND_UPDATES = 22_000
BATCH_SIZE = 192
IND_EMA_DECAY = .995
REFERENCE_DRAWS = 8


def mask_and_context(scene, topology_count):
    count = len(scene.route_keys)
    physical = np.zeros((SLOTS, C0_DIM + 2 + K_DIM), np.float32)
    physical[:count] = np.column_stack((scene.c0, scene.size, scene.k))
    free = np.zeros((SLOTS - 1, len(SAMPLES), 1), np.float32)
    for i, (first, last) in enumerate(scene.activity[1:]):
        knots = np.rint(first + KNOTS * (last - first) / (FRAMES - 1)).astype(int)
        free[i, :, 0] = (SAMPLES > first) & (SAMPLES < last) & ~np.isin(SAMPLES, knots)
    return free, np.r_[context(scene, topology_count), physical.ravel()]


def make_model(topology_count):
    size = SLOTS * (CONTEXT_DIM + C0_DIM + 2 + K_DIM) + topology_count
    return MaskedResidualDiffusion((SLOTS - 1) * len(SAMPLES) * 2, size, STEPS)


def examples(dataset, run, group):
    number, rows = group
    base = Observations(dataset, run)
    targets, masks, conditions = [], [], []
    for row in rows.itertuples(index=False):
        scene, _, measured = base.scene(number, row.slot_index)
        n = len(scene.route_keys)
        if n == 1:
            continue
        mask, ctx = mask_and_context(scene, len(base.strata))
        if not mask.any():
            continue
        target = np.zeros((SLOTS - 1, len(SAMPLES), 2), np.float32)
        target[:n - 1] = measured[1:n, SAMPLES, :2] - scene.soft(constrain=False)[1:, SAMPLES]
        targets.append(target * mask)
        masks.append(mask)
        conditions.append(ctx)
    return number, tuple(np.asarray(item, np.float32) for item in (targets, masks, conditions))


def tensor_data(arrays, center, span, scale, device):
    target, mask, context = arrays
    return tuple(torch.as_tensor(value, device=device) for value in (target / scale, mask, (context - center) / span))


def train(observations, device, epochs, workers):
    observations.require_log_replay_gate()
    set_seed(SEED)
    rows = observations.windows.query("slot_index >= 0 and split != 'test'")
    jobs = list(rows.groupby("recording_id"))
    data = {"train": [], "val": []}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for recording, block in pool.map(partial(examples, observations.dataset, observations.run), jobs):
            split = observations.split["recordings"][str(recording)]["split"]
            if len(block[0]):
                data[split].append((recording, block))
            print(f"{split} recording {recording:02d}: {len(block[0])} observed sequences", flush=True)
    arrays = {split: tuple(np.concatenate(which) for which in zip(*(item[1] for item in blocks))) for split, blocks in data.items()}
    raw, mask, condition = arrays["train"]
    scale = np.maximum(raw[mask[..., 0].astype(bool)].std(0), [.12, .04]).astype(np.float32)
    center, span = condition.mean(0), condition.std(0).clip(min=.035)
    x, m, c = tensor_data(arrays["train"], center, span, scale, device)
    vx, vm, vc = tensor_data(arrays["val"], center, span, scale, device)
    model = make_model(len(observations.strata)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=1e-4)
    intersection = observations.dataset == "inD"
    batches = ceil(len(x) / BATCH_SIZE)
    epochs = epochs if epochs is not None else (ceil(IND_UPDATES / batches) if intersection else EPOCHS)
    budget = min(IND_UPDATES, epochs * batches) if intersection else epochs * batches
    if budget < 1:
        raise ValueError("Training requires at least one optimizer update")
    if intersection:
        ema = deepcopy(model).requires_grad_(False).eval()
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, budget, eta_min=2.e-5)
    else:
        ema = model
    generator = torch.Generator(device=device).manual_seed(SEED + 890)
    t = torch.randint(STEPS, (len(vx),), device=device, generator=generator)
    noise = torch.randn(vx.shape, device=device, generator=generator)
    output = world_component(observations.run, "diffusion")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "reference_diffusion.pt"
    log, best, updates = [], float("inf"), 0
    for epoch in range(epochs):
        model.train()
        losses = []
        for index in torch.randperm(len(x), device=device).split(BATCH_SIZE):
            target = x[index]
            loss = model.objective(target, m[index], c[index], torch.randint(STEPS, (len(index),), device=device),
                                   torch.randn_like(target))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            updates += 1
            if intersection:
                schedule.step()
                with torch.no_grad():
                    torch._foreach_lerp_(tuple(ema.parameters()), tuple(model.parameters()), 1. - IND_EMA_DECAY)
            losses.append(loss.detach())
            if updates == budget:
                break
        ema.eval()
        with torch.inference_mode():
            indices = torch.arange(len(vx), device=device).split(256)
            validation = [float(ema.objective(vx[i], vm[i], vc[i], t[i], noise[i])) for i in indices]
            weights = [float(vm[i].sum()) for i in indices] if intersection else None
        entry = {"epoch": epoch + 1, "train_loss": float(torch.stack(losses).mean()),
                 "val_loss": float(np.average(validation, weights=weights))}
        if intersection:
            entry.update(updates=updates, learning_rate=optimizer.param_groups[0]["lr"])
        log.append(entry)
        if entry["val_loss"] < best:
            best = entry["val_loss"]
            temp = checkpoint.with_suffix(".part.pt")
            torch.save({"dataset": observations.dataset, "weights": ema.state_dict(), "residual_scale": scale,
                        "context_center": center, "context_scale": span, "epoch": epoch + 1}, temp)
            temp.replace(checkpoint)
        if epoch == 0 or (epoch + 1) % 5 == 0 or updates == budget:
            print(entry, flush=True)
    pd.DataFrame(log).to_csv(output / "train_val.csv", index=False)
    receipt = {
        "dataset": observations.dataset, "sha256": sha256(checkpoint), "epochs": epochs,
        "window_manifest_sha256": sha256(observations.run / "slots" / "windows.csv"),
        "source_sha256": sha256(Path(__file__)), "seed": SEED,
        "train_recordings": [int(i) for i, _ in data["train"]], "val_recordings": [int(i) for i, _ in data["val"]],
        "train_windows": len(x), "val_windows": len(vx), "selected": min(log, key=lambda row: row["val_loss"]),
        "residual_scale": scale.tolist(), "knots": KNOTS.tolist(), "inference_steps": INFERENCE_STEPS,
    }
    if intersection:
        receipt.update(optimizer_updates=updates, batch_size=BATCH_SIZE, learning_rate_schedule="cosine",
                       ema_decay=IND_EMA_DECAY)
    (output / "assets.json").write_text(json.dumps(receipt, indent=2) + "\n")


class ReferenceSampler:
    def __init__(self, observations, device):
        checkpoint = world_component(observations.run, "diffusion") / "reference_diffusion.pt"
        receipt = json.loads(checkpoint.with_name("assets.json").read_text())
        if receipt["sha256"] != sha256(checkpoint) or receipt["dataset"] != observations.dataset:
            raise ValueError("Diffusion checkpoint differs from the recorded asset")
        self.topology_count, self.device = len(observations.strata), device
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = make_model(self.topology_count).to(device).eval()
        self.model.load_state_dict(data["weights"])
        self.scale, self.center, self.span = (data[name] for name in ("residual_scale", "context_center", "context_scale"))
        self.decoder = receipt.get("decoder") if observations.dataset == "inD" else None

    def residuals(self, scenes, seeds=None):
        mask, ctx = (np.stack(item) for item in zip(*(mask_and_context(s, self.topology_count) for s in scenes)))
        noise = (np.zeros((*mask.shape[:-1], 2), dtype=np.float32) if seeds is None else
                 np.stack([np.random.default_rng(seed).standard_normal(mask.shape[1:-1] + (2,), dtype=np.float32)
                           for seed in seeds]))
        if len(noise) != len(scenes):
            raise ValueError("Expected one fixed residual draw per scene")
        tensors = (torch.as_tensor(x, device=self.device) for x in ((ctx - self.center) / self.span, mask, noise))
        return self.model.sample(*tensors, INFERENCE_STEPS).cpu().numpy() * self.scale

    def draw(self, scenes, seeds):
        if self.decoder is None:
            values = self.residuals(scenes, seeds)
            return [decode_reference(scene, residual) for scene, residual in zip(scenes, values, strict=True)]
        mode = self.decoder["mode"]
        if mode == "residual_mean":
            values = self.draw_set(scenes, seeds).mean(axis=0, dtype=np.float32)
        else:
            values = self.residuals(scenes, None if mode == "residual_zero_latent" else seeds)
        return [decode_intersection(scene, residual, self.decoder)
                for scene, residual in zip(scenes, values, strict=True)]

    def draw_set(self, scenes, seeds):
        seeds = list(seeds)
        if len(seeds) != len(scenes):
            raise ValueError("Expected one fixed seed per scene")
        sets = [[np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, j))
                 if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence([int(seed), j])
                 for seed in seeds] for j in range(1, REFERENCE_DRAWS)]
        return np.stack([self.residuals(scenes, keys) for keys in (seeds, *sets)])


def anchored_residual(residual, first, last, *, smooth=False):
    knots = first + KNOTS * (last - first) / (FRAMES - 1)
    frames = np.unique(np.r_[SAMPLES[(SAMPLES > first) & (SAMPLES < last)], knots])
    values = PchipInterpolator(SAMPLES, residual, axis=0)(frames)
    if smooth:
        values *= (1. - np.exp(-np.square(np.abs(frames[:, None] - knots).min(axis=1) / 7.)))[:, None]
    values[np.isin(frames, knots)] = 0.
    return PchipInterpolator(frames, values, axis=0)(np.arange(first, last + 1))


def monotone_progress(progress, first, last, anchor_progress):
    """Project interior frames interval by interval with fixed, possibly fractional knots."""
    knots = first + KNOTS * (last - first) / (FRAMES - 1)
    frames = np.arange(first, last + 1)
    output = np.empty_like(progress)
    for f0, f1, s0, s1 in zip(knots[:-1], knots[1:], anchor_progress[:-1], anchor_progress[1:], strict=True):
        indices = (frames > f0) & (frames < f1)
        if indices.any():
            values = isotonic_regression(progress[indices]).x
            output[indices] = np.clip(values, s0, s1)
        output[frames == f0] = s0
    output[-1] = anchor_progress[-1]
    return output


def decode_reference(scene, residual=None, *, intersection=False):
    """Convert soft-plan plus residual positions to an oriented corridor reference."""
    positions = scene.soft()
    entries = scene.start()
    knots = scene.knots() if intersection else None
    reference = []
    for i, (route, (first, last)) in enumerate(zip(scene.paths, scene.activity, strict=True)):
        xy = positions[i, first:last + 1].copy()
        if i and residual is not None:
            xy += anchored_residual(residual[i - 1], int(first), int(last), smooth=intersection)
        xy[0] = (scene.initial_s()[i], scene.c0[i, 1])
        if intersection and i:
            anchor_s = np.clip(knots[i, :, 0], xy[0, 0], route.s[-1])
            s = monotone_progress(xy[:, 0], first, last, anchor_s)
            d = xy[:, 1]
        else:
            speed_along = np.diff(xy[:, 0]) * 25
            speed_along = np.maximum(gaussian_filter1d(speed_along, 1.6, mode="nearest"), 0.)
            s = np.r_[xy[0, 0], xy[0, 0] + np.cumsum(speed_along) / 25]
            s = np.clip(s, 0., route.s[-1])
            d = gaussian_filter1d(xy[:, 1], 1.6, mode="nearest")
        d[0] = xy[0, 1]
        pose = route.from_frenet(s, d)
        movement = gaussian_filter1d(np.gradient(pose[:, :2], axis=0), 1.8, axis=0, mode="nearest")
        speed = np.linalg.norm(movement, axis=1) * 25
        course = np.where(speed > .45, np.arctan2(movement[:, 1], movement[:, 0]), pose[:, 2])
        beta = np.arcsin(np.clip(route.curvature(s) * scene.size[i, 0] / 2., -.27, .27))
        angle = wrap(course - beta - pose[:, 2])
        pose, d = fit_corridor(scene.graph, route, s, d, angle, scene.size[i])
        pose[0], speed[0] = entries[i], scene.c0[i, 3]
        full = np.column_stack((pose, speed, s, d))[np.clip(np.arange(FRAMES), first, last) - first]
        full[:first, 3] = full[last + 1:, 3] = 0.
        reference.append(full)
    return np.stack(reference)


def tracking_offroad(scene, reference, control, speed_limit):
    from hierarchical_world_model.exid_ind.curved_world import Control, CurvedWorld

    world = CurvedWorld(scene, reference, mode="reference", background_only=True,
                        control=Control(**control), speed_limit=speed_limit)
    for _ in range(FRAMES - 1):
        world.step()
    return world.offroad


def decode_intersection(scene, residual, decoder):
    reference = decode_reference(scene, decoder["scale"] * residual, intersection=True)
    if decoder["map_fallback"] and len(scene.activity) > 1:
        options = (decoder["control"], decoder["speed_limit"])
        invalid = tracking_offroad(scene, reference, *options)
        if invalid.any():
            baseline = decode_reference(scene, intersection=True)
            fallback = invalid & ~tracking_offroad(scene, baseline, *options)
            reference[fallback] = baseline[fallback]
    return reference


def verify(observations):
    directory = world_component(observations.run, "diffusion")
    receipt = json.loads((directory / "assets.json").read_bytes())
    if (receipt["dataset"] != observations.dataset
            or receipt["sha256"] != sha256(directory / "reference_diffusion.pt")
            or receipt["window_manifest_sha256"] != sha256(observations.run / "slots/windows.csv")):
        raise ValueError("Diffusion weights or recording window manifest differ from the release")
    for split in ("train", "val"):
        records = receipt[f"{split}_recordings"]
        if not records or len(set(records)) != len(records) or any(
            observations.split["recordings"][str(number)]["split"] != split for number in records
        ):
            raise ValueError(f"Invalid Diffusion {split} recording membership")
    if observations.dataset == "inD" and "decoder" in receipt:
        path = directory / "reference_val_selection.json"
        if sha256(path) != receipt["decoder_selection_sha256"]:
            raise ValueError("The frozen inD Val decoder selection has changed")
        selection = json.loads(path.read_bytes())
        if (selection["decoder"] != receipt["decoder"] or selection["checkpoint_sha256"] != receipt["sha256"]
                or selection["val_recordings"] != sorted(receipt["val_recordings"])):
            raise ValueError("The frozen inD decoder does not match the Val selection")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("exiD", "inD"))
    parser.add_argument("stage", choices=("train", "verify"), nargs="?", default="train")
    parser.add_argument("--run")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    observations = Observations(args.dataset, world_directory(args.dataset, args.run))
    if args.stage == "verify":
        print(json.dumps(verify(observations), indent=2))
        return
    train(observations, select_device(args.device), args.epochs, args.workers)


if __name__ == "__main__":
    main()
