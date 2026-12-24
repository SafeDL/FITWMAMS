"""Fixed-slot spline stages with shared active-actor normalization."""

import numpy as np
import torch
from torch import nn

from .model import build_coupling_flow


class ConditionalStage(nn.Module):
    """Model one continuous factor, with independent noise on empty slots."""

    def __init__(self, slots, features, context_features, root, **flow_options):
        super().__init__()
        self.slots = slots
        self.features = features
        self.flow = build_coupling_flow(slots * features, context_features, root, **flow_options)
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))

    def fit_normalizer(self, values, active):
        self.mean.copy_(values[active].mean(0))
        self.scale.copy_(values[active].std(0, unbiased=False).clamp_min(.035))

    def normalize(self, values, active):
        return torch.where(active[..., None], (values - self.mean) / self.scale, 0.)

    def training_nll(self, normalized, active, context, *, jitter=.015):
        noise = torch.randn_like(normalized)
        augmented = torch.where(active[..., None], normalized + jitter * noise, noise)
        return -self.flow.log_prob(augmented.flatten(1), context=context).mean()

    @torch.inference_mode()
    def decode(self, noise, active, context):
        noise = torch.as_tensor(noise, device=self.mean.device, dtype=self.mean.dtype)
        if noise.shape != (len(context), self.slots * self.features):
            raise ValueError("A stage needs one correctly sized base draw per scene")
        normalized, _ = self.flow._transform.inverse(noise, context=self.flow._embedding_net(context))
        physical = normalized.reshape(-1, self.slots, self.features) * self.scale + self.mean
        return torch.where(active[..., None], physical, 0.).cpu().numpy().astype(np.float32, copy=False)
