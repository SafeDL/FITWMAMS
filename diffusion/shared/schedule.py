"""Shared diffusion noise schedules and timestep embeddings."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    frequencies = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat((torch.sin(angles), torch.cos(angles)), dim=1)
    return F.pad(embedding, (0, dim - embedding.shape[1]))


def cosine_beta_schedule(steps: int, offset: float = 0.008) -> torch.Tensor:
    points = np.linspace(0, steps, steps + 1, dtype=np.float64)
    alpha = np.cos(((points / steps) + offset) / (1.0 + offset) * np.pi / 2) ** 2
    alpha = alpha / alpha[0]
    beta = 1.0 - alpha[1:] / alpha[:-1]
    return torch.tensor(np.clip(beta, 1.0e-5, 0.999), dtype=torch.float32)
