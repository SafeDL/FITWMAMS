"""Apply matched corrections alongside the exact natural highD keep stream."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ads.common import handback_fit as fit
from ads.common.nuplan.features import rear_offset
from ads.common.randomness import PolicyRandomContext
from ads.comparison.highD import handback as native
from ads.comparison.highD import natural_keep as keep
from ads.comparison.highD.brake_trial import acceleration
from ads.comparison.protocol import SEED, seed, sha256

BATCH = 8


def retention(planner):
    folder = keep.ROOT / planner
    config = json.loads((folder / "training.json").read_text())
    assert config["source"] == sha256(Path(keep.__file__))
    assert config["weights"] == sha256(keep.joint.high.paths(planner)["official"])
    assert config["qualification"] == sha256(folder / "qualification.csv")
    assert config["steps"] == keep.STEPS and config["batch"] == keep.BATCH
    assert config["seed"] == seed(planner, "natural_keep")
    anchors = {}
    for name, digest in config["inputs"].items():
        file = folder / "anchors" / name
        assert sha256(file) == digest
        anchors.update(pd.read_pickle(file)[1])
    keys = sorted(anchors)
    assert len(keys) == config["eligible_roots"]
    rng = np.random.default_rng(config["seed"])
    for _ in range(keep.STEPS):
        indices = rng.choice(len(keys), keep.BATCH, replace=False)
        frames = rng.integers(keep.retention.ANCHORS, size=keep.BATCH)
        yield [anchors[keys[i]][j] for i, j in zip(indices, frames, strict=True)]


def tracker(prediction, offsets, speeds):
    acc = acceleration(prediction, offsets, speeds)
    direction = F.normalize(prediction[:, :, 2:4], dim=-1)
    local = prediction[:, :, :2] + offsets[:, None, None] * (
        direction - direction.new_tensor([1.0, 0.0])
    )
    origin = torch.zeros_like(local[:, :1])
    path = torch.cat((origin, local), dim=1)
    ahead = path[:, :, 0] >= (speeds * 0.35).clamp_min(3.0)[:, None]
    idx = torch.where(ahead.any(1), ahead.int().argmax(1), path[:, :, 0].argmax(1))
    point = path[torch.arange(len(path), device=path.device), idx]
    yaw = (2 * speeds * point[:, 1] / point.square().sum(1).clamp_min(1.0)).clamp(
        -0.6, 0.6
    )
    return torch.stack((acc, yaw), 1)


def material(item, planner, row, data):
    assert item.purpose == "repair" and row["digest"] == native.digest(data)
    context = PolicyRandomContext(planner, SEED, "development", item.instance_hash)
    assert context.identity == row["policy_stream"]
    samples = []
    start = int(row["start"])
    for tick in range(start, len(data["actions"])):
        f = native.FRAMES[tick]
        samples.append(
            {
                "features": native.observation(item, planner, data, tick),
                "context": (context, tick),
                "target": data["actions"][tick],
                "length": float(item.event.vehicle_dimensions[0, 0]),
                "steps": min(5, 149 - f),
                "command": data["commands"][f],
                "offset": rear_offset(item.event.vehicle_dimensions),
                "speed": np.linalg.norm(data["trace"][f, 0, 2:4]),
            }
        )
    if planner == "carl":
        batch = keep.collate(samples, "cpu")
        predicted = keep.carl.actuator(
            batch["target"], batch["features"]["measurements"], batch["length"], steps=1
        )[:, 0]
    else:
        poses = torch.tensor(
            np.stack([s["target"] for s in samples]), dtype=torch.float64
        )
        pred = torch.cat(
            (poses[:, :, :2], poses[:, :, 2:].cos(), poses[:, :, 2:].sin()), -1
        )
        predicted = tracker(
            pred,
            *[
                torch.tensor([s[k] for s in samples], dtype=torch.float64)
                for k in ("offset", "speed")
            ],
        )
    np.testing.assert_allclose(
        predicted.numpy(), np.stack([s["command"] for s in samples]), atol=1e-3, rtol=0
    )
    count = int(row["count"]) or len(samples)
    if row["arm"] != "full":
        assert count < len(samples) and native.FRAMES[start + count] == row["returned"]
    return samples, count


def loss(model, samples, n):
    if model.algorithm == "carl":
        batch = keep.collate(samples, "cuda")
        action, _ = keep.carl.actor(model.network, batch["features"])
        command = keep.carl.actuator(
            action, batch["features"]["measurements"], batch["length"], steps=1
        )[:, 0]
    else:
        pred = model.native_sample(
            samples, [s["context"] for s in samples], track_grad=True
        )
        command = tracker(
            pred,
            *[pred.new_tensor([s[k] for s in samples]) for k in ("offset", "speed")],
        )
    target = command.new_tensor(np.stack([s["command"] for s in samples]))
    delta = (command - target) * command.new_tensor([1.0, 10.0])
    costs = F.smooth_l1_loss(
        delta, torch.zeros_like(delta), reduction="none", beta=0.1
    ).mean(-1)
    return fit.mean(costs, n)


def train(planner, dest, pool):
    if fit.complete(dest):
        return
    dest.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEED)
    model, names = keep.network(planner)
    config = json.loads((keep.ROOT / planner / "training.json").read_text())
    assert names == config["trainable"]
    teacher = keep.joint.high.policy(planner, "official")
    teacher.network.eval().requires_grad_(False)
    params = [p for p in model.network.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=keep.RATE, weight_decay=keep.WEIGHT_DECAY)
    stream = list(fit.draws(pool, BATCH, keep.STEPS))
    log = []
    start = perf_counter()
    for i, mini in enumerate(retention(planner)):
        optimizer.zero_grad(set_to_none=True)
        if planner == "carl":
            natural, _ = keep.carl.loss(
                model.network, teacher.network, keep.collate(mini, "cuda")
            )
        else:
            natural = keep.dp.retention_loss(model, teacher, mini)
        natural.backward()
        tail = loss(model, fit.sample(pool, stream[i * BATCH : (i + 1) * BATCH]), BATCH)
        (0.25 * tail).backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        log.append(
            {
                "update": i + 1,
                "keep": natural.item(),
                "correction": tail.item(),
                "norm": norm.item(),
                "seconds": perf_counter() - start,
            }
        )
    assert len(log) == keep.STEPS
    fit.save(dest, model.network.state_dict(), stream, log)


def policy(planner, path):
    student, _ = keep.network(planner)
    student.network.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    return student
