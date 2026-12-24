"""Reconstruct reached native inputs and validate the first LQR command."""

import numpy as np
import torch
from torch.nn import functional as F

from ads.common import handback_lqr as native
from ads.common.curved_execution_loss import flow_commands


def commands(poses, samples, assets):
    state = poses.new_tensor(np.stack([s["state_ego"] for s in samples]))
    dims = poses.new_tensor(np.stack([s["dimension"] for s in samples]))
    offset = poses.new_tensor([s["offset"] for s in samples])
    return flow_commands(
        poses,
        state[:, 3],
        state[:, 5],
        dims,
        offset,
        assets.control,
        getattr(assets, "speed_limit", float("inf")),
    )[:, 0]


def cost(poses, samples, assets):
    command = commands(poses, samples, assets)
    target = poses.new_tensor(np.stack([s["applied"] for s in samples]))
    scale = poses.new_tensor([2.0, 0.25])
    return F.smooth_l1_loss(
        command / scale, target / scale, beta=0.35, reduction="none"
    ).mean(1)


def material(item, row, data, assets):
    assert native.digest(data) == row["digest"]
    context = native.context(item[0], len(item) == 3)
    assert context.identity == row["policy_stream"]
    start = int(row["start"])
    count = int(row["count"]) or len(data["actions"])
    samples = []
    for i in range(len(data["actions"])):
        tick = start + i
        f = native.FRAMES[tick]
        sample = native.observation(item, data, f)
        sample.update(
            context=(context, tick),
            state_ego=data["trace"][f, 0],
            dimension=item[1].size[0],
            applied=data["commands"][f, 0],
            owner=2 if row["mode"] == "clear" else 1,
            road=bool(row["offroad"] and not row["collision"]),
        )
        samples.append(sample)
    if row["arm"] != "full":
        assert count < len(samples) and native.FRAMES[start + count] == row["returned"]
    poses = torch.as_tensor(data["actions"], dtype=torch.float64)
    prediction = torch.cat(
        (poses[:, :, :2], poses[:, :, 2:].cos(), poses[:, :, 2:].sin()), -1
    )
    applied = commands(prediction, samples, assets)
    np.testing.assert_allclose(
        applied.numpy(), np.stack([s["applied"] for s in samples]), atol=1e-4, rtol=0
    )
    return samples, count
