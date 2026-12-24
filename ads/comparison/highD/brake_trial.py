"""Differentiable highD tracker and one-sided execution loss used by DP B."""

import torch
from torch.nn import functional as F

from hierarchical_world_model.src.core.dynamics import HIGHD_INTEGRATION_SPEED_MAX_MPS

BATCH = 8
RATE = 1e-5
STEPS = 32


def requests(prediction, offsets, speeds):
    direction = F.normalize(prediction[:, 0, 2:4], dim=-1)
    center = prediction[:, 0, :2] + offsets[:, None] * (
        direction - direction.new_tensor([1.0, 0.0])
    )
    raw = center.norm(dim=1) / 0.1
    return raw, 1.5 * (raw.clamp(max=HIGHD_INTEGRATION_SPEED_MAX_MPS) - speeds)


def acceleration(prediction, offsets, speeds):
    return requests(prediction, offsets, speeds)[1].clamp(-8.0, 4.0)


def preservation(actual, base):
    return F.huber_loss((actual - base).relu(), torch.zeros_like(actual))
