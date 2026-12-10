"""Autoregressive first factor p(M | topology) for variable traffic slots."""

import torch
from torch import nn
from torch.nn import functional as F

from process_dataset.exid_ind.curved_slots import FRAMES, SLOTS


class SceneStructure(nn.Module):
    """Predict route and anchor, class, entry and exit, or end of scene."""

    def __init__(self, route_count, class_count, route_geometry=None, context_radius=0.):
        super().__init__()
        width = 80
        self.route_count, self.class_count = route_count, class_count
        self.route_embedding = nn.Embedding(route_count + 1, 40)
        self.class_embedding = nn.Embedding(class_count, 12)
        self.entry_embedding = nn.Embedding(FRAMES, 12)
        self.exit_embedding = nn.Embedding(FRAMES, 12)
        self.encoder = nn.GRU(76, width, batch_first=True)
        self.route_head = nn.Linear(width, route_count + 1)
        self.class_head = nn.Linear(width + 40, class_count)
        self.entry_head = nn.Linear(width + 52, FRAMES)
        self.exit_head = nn.Linear(width + 64, FRAMES)
        self.register_buffer("frames", torch.arange(FRAMES))
        self.register_buffer("route_geometry", torch.as_tensor(route_geometry, dtype=torch.float32)
                             if route_geometry is not None else None)
        self.context_radius = context_radius

    def route_prior(self, focal):
        geom = self.route_geometry
        xy = geom[focal, :2]
        separation = torch.linalg.vector_norm(xy[:, None, :] - geom[None, :, :2], dim=-1)
        beyond_corridor = separation - geom[focal, 2, None] - geom[None, :, 2] - self.context_radius
        prior = -(beyond_corridor.clamp_min(0.) / 12.).square()
        prior[:, 0] = 0.
        return prior

    def input(self, routes, classes, first, last):
        return torch.cat((self.route_embedding(routes), self.class_embedding(classes),
                          self.entry_embedding(first), self.exit_embedding(last)), dim=-1)

    def loss(self, sample):
        routes, classes, first, last = sample.unbind(-1)
        embedding = self.input(routes[:, :-1], classes[:, :-1], first[:, :-1], last[:, :-1])
        padding = embedding.new_zeros((len(sample), 1, embedding.shape[-1]))
        history, _ = self.encoder(torch.cat((padding, embedding), dim=1))
        present = routes != 0
        used = torch.cat((torch.ones_like(present[:, :1]), present[:, :-1]), dim=1)
        logits = self.route_head(history)
        if self.route_geometry is not None:
            logits[:, 1:] = logits[:, 1:] + self.route_prior(routes[:, 0])[:, None]
        logits[:, 0, 0] = -torch.inf
        route_loss = F.cross_entropy(logits[used], routes[used])
        feat = torch.cat((history[present], self.route_embedding(routes[present])), dim=-1)
        kind_loss = F.cross_entropy(self.class_head(feat), classes[present])
        feat = torch.cat((feat, self.class_embedding(classes[present])), dim=-1)
        non_focal = present.clone()
        non_focal[:, 0] = False
        if not non_focal.any():
            return route_loss + kind_loss
        indices = non_focal[present]
        enter = first[non_focal]
        arrive_logits = self.entry_head(feat[indices]).masked_fill(self.frames > FRAMES - 10, -torch.inf)
        leave_feat = torch.cat((feat[indices], self.entry_embedding(enter)), dim=-1)
        leave_logits = self.exit_head(leave_feat).masked_fill(self.frames < enter[:, None] + 9, -torch.inf)
        return route_loss + kind_loss + F.cross_entropy(arrive_logits, enter) + F.cross_entropy(leave_logits, last[non_focal])

    @staticmethod
    def categorical(logits, uniform):
        probabilities = logits.softmax(dim=-1)
        cdf = probabilities.cumsum(-1)
        cdf[:, -1] = 1.
        return (cdf <= uniform[:, None]).sum(-1).clamp_max(cdf.shape[-1] - 1)

    @torch.inference_mode()
    def decode(self, uniforms):
        """Map replayable base uniforms to the joint discrete condition."""
        if (uniforms.ndim != 3 or uniforms.shape[1:] != (SLOTS, 4)
                or not torch.all((uniforms >= 0.) & (uniforms < 1.))):
            raise ValueError("Expected four [0,1) draws per traffic slot")
        count = len(uniforms)
        sample = torch.zeros((count, SLOTS, 4), dtype=torch.long, device=uniforms.device)
        previous = uniforms.new_zeros((count, 1, self.encoder.input_size))
        hidden = None
        active = torch.ones(count, dtype=torch.bool, device=uniforms.device)
        prior = None
        for i in range(SLOTS):
            out, hidden = self.encoder(previous, hidden)
            out = out[:, 0]
            logits = self.route_head(out)
            if i == 0:
                logits[:, 0] = -torch.inf
            elif prior is not None:
                logits = logits + prior
            route = self.categorical(logits, uniforms[:, i, 0])
            if i == 0 and self.route_geometry is not None:
                prior = self.route_prior(route)
            active &= route != 0
            feat = torch.cat((out, self.route_embedding(route)), dim=-1)
            kind = self.categorical(self.class_head(feat), uniforms[:, i, 1])
            feat = torch.cat((feat, self.class_embedding(kind)), dim=-1)
            if i == 0:
                enter, leave = route.new_zeros(count), route.new_full((count,), FRAMES - 1)
            else:
                logits = self.entry_head(feat).masked_fill(self.frames > FRAMES - 10, -torch.inf)
                enter = self.categorical(logits, uniforms[:, i, 2])
                feat = torch.cat((feat, self.entry_embedding(enter)), dim=-1)
                logits = self.exit_head(feat).masked_fill(self.frames < enter[:, None] + 9, -torch.inf)
                leave = self.categorical(logits, uniforms[:, i, 3])
            sample[:, i] = torch.stack((route, kind, enter, leave), dim=-1) * active[:, None]
            if not active.any():
                break
            previous = self.input(*sample[:, i].unbind(-1))[:, None]
        return sample.cpu().numpy()
