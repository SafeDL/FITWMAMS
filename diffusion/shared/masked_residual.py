"""Conditional diffusion of masked planar trajectory residuals."""

import numpy as np
import torch
from torch import nn

from .schedule import cosine_beta_schedule, sinusoidal_embedding


class MaskedResidualDiffusion(nn.Module):
    """Generate two-dimensional residuals only at free trajectory samples."""

    def __init__(self, target_dim, context_dim, steps):
        super().__init__()
        width = 384
        self.input = nn.Linear(target_dim + context_dim + 64, width)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
            for _ in range(4)
        ])
        self.output = nn.Linear(width, target_dim)
        self.register_buffer("alpha", torch.cumprod(1 - cosine_beta_schedule(steps), dim=0))

    def forward(self, x, t, ctx):
        vec = self.input(torch.cat((x.flatten(1), ctx, sinusoidal_embedding(t, 64)), dim=1))
        for layer in self.layers:
            vec = vec + layer(vec)
        return self.output(vec).view_as(x)

    def objective(self, clean, mask, ctx, t, noise):
        alpha = self.alpha[t, None, None, None]
        noisy = (alpha.sqrt() * clean + (1 - alpha).sqrt() * noise) * mask
        velocity = alpha.sqrt() * noise - (1 - alpha).sqrt() * clean
        guess = self(noisy, t, ctx)
        return (((guess - velocity) ** 2) * mask).sum() / (mask.sum() * 2).clamp_min(1)

    @torch.inference_mode()
    def sample(self, ctx, mask, initial, inference_steps):
        value = initial * mask
        schedule = np.linspace(len(self.alpha) - 1, 0, inference_steps).round().astype(int)
        for index, step in enumerate(schedule):
            alpha = self.alpha[step]
            t = torch.full((len(ctx),), step, device=ctx.device, dtype=torch.long)
            prediction = self(value, t, ctx) * mask
            clean = (alpha.sqrt() * value - (1 - alpha).sqrt() * prediction).clamp(-5, 5)
            if index + 1 == len(schedule):
                return clean * mask
            predicted_noise = (1 - alpha).sqrt() * value + alpha.sqrt() * prediction
            previous = self.alpha[schedule[index + 1]]
            value = previous.sqrt() * clean + (1 - previous).sqrt() * predicted_noise
