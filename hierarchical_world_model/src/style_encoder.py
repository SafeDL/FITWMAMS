"""Causal observations and domain-local latent driver models."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .stochastic_drivers import idm_population as idm

ROOT = Path("results/hierarchical_world_model")
GAPS = {"exiD": (0.45, 2.40), "rounD": (0.50, 2.60), "inD": (1.20, 4.50)}
BOUNDS = {
    "highD": (idm.LOWER, idm.UPPER),
    **{
        name: ([low, 0.3, 0.25, 0.35, 0.55], [high, 6, 3.2, 3.8, 6.5])
        for name, low, high in [
            ("exiD", 3.0, 55.0),
            ("rounD", 2.0, 22.0),
            ("inD", 2.0, 22.0),
        ]
    },
}


def observe(states, valid, sizes, slot, path=None):
    own = states[slot]
    others = np.flatnonzero(valid & (np.arange(len(valid)) != slot))
    peers = states[others]
    if path is None:
        distance, lateral = (peers[:, :2] - own[:2]).T
        angle, offset, curvature = own[2], 0.0, 0.0
    else:
        progress, offset, angle = path.to_frenet(own[:3])
        relative = path.to_frenet(peers[:, :3]) if len(peers) else np.empty((0, 3))
        distance, lateral = relative[:, 0] - progress, relative[:, 1] - offset
        turn = path.from_frenet(progress + 1.0)[2] - path.from_frenet(progress - 1.0)[2]
        curvature = abs(np.sin(turn)) * 0.5
    gaps = distance - (sizes[others, 0] + sizes[slot, 0]) / 2
    follow = (
        (distance > 0)
        & (gaps <= 72)
        & (abs(lateral) < (sizes[others, 1] + sizes[slot, 1]) / 2)
    )
    leader = others[np.where(follow, gaps, np.inf).argmin()] if follow.any() else -1
    gap = max(0.1, gaps[follow].min()) if leader >= 0 else 1e4
    closing = own[3] - states[leader, 3] if leader >= 0 else 0.0
    adjacent = (abs(lateral) > 1.8) & (abs(lateral) < 5.4) & (abs(distance) < 35)
    if path is not None:
        adjacent &= np.sign(lateral) * np.sin(peers[:, 2] - own[2]) < -0.015
    signal = np.max(np.where(adjacent, 1 - abs(distance) / 35, 0), initial=0.0)
    return (
        [
            own[3] * np.cos(angle),
            own[3] * np.sin(angle),
            0,
            0,
            1,
            leader >= 0,
            1 / gap if leader >= 0 else 0,
            min(12, gap / max(own[3], 0.5)) if leader >= 0 else 0,
            closing,
            signal > 0,
            signal,
        ],
        curvature,
        offset,
        leader,
    )


def local_limit(scene, slot, state, domain_limit):
    if not getattr(scene.graph, 'lanes', None):
        return domain_limit
    path = scene.paths[slot]
    progress = path.to_frenet(state[:3])[0]
    posted = scene.graph.lanes[int(path.lane(progress))].speed_limit
    return min(domain_limit, posted) if posted and posted > 0 else domain_limit


def prefix(states, valid, sizes, slot, frame, heavy, limit, path=None, conflict=None):
    assert 0 <= frame < len(states)
    assert np.isfinite(limit) and limit >= 0
    history = np.zeros((10, 11), np.float32)
    curvature = 0.0
    for index, tick in enumerate(range(frame - 45, frame + 1, 5)):
        if tick < 0 or not valid[tick, slot]:
            continue
        row, curvature, _, _ = observe(states[tick], valid[tick], sizes, slot, path)
        if conflict is not None:
            delay = conflict(states[tick], valid[tick])
            if np.isfinite(delay):
                row[9:] = [1, 1 / (1 + delay)]
        history[index] = row
        if index >= 2 and history[index - 2, 4]:
            history[index, 2:4] = (history[index, :2] - history[index - 2, :2]) * 2.5
        elif index >= 1 and history[index - 1, 4]:
            history[index, 2:4] = (history[index, :2] - history[index - 1, :2]) * 5
    count, following, social = history[:, [4, 5, 9]].sum(0)
    gates = [count / 10, following / max(count, 1), social / max(count, 1)]
    return (
        history,
        np.float32([heavy, limit / 40, curvature * 50, gates[2]]),
        np.float32(gates),
    )


def social(domain, fraction, curvature):
    straight = 0.05 + 0.85 * fraction
    if domain == "highD":
        return straight, 0.25 * (0.5 - fraction)
    low, high = GAPS[domain]
    return 0.05 + 0.65 * fraction, low + (high - low) * fraction


def prior(domain, spread):
    if domain == "highD":
        folder = ROOT / domain / "model_assets"
        data = np.load(folder / "idm_population.npz")
        politeness = json.loads((folder / "mobil.json").read_text())["mobil"][
            "politeness"
        ]
        center = np.tile(np.exp(data["log_mean"]), (2, 1))
        scale = np.tile(np.sqrt(data["log_cov"].diagonal()), (2, 1))
        fraction = np.full(2, (politeness - 0.05) / 0.85)
    elif domain == 'rounD':
        data = np.load(ROOT / domain / 'execution/npc_calibration.npz')['parameters']
        center = np.tile(data[[0, 4, 3, 1, 2]], (2, 1))
        low, high = GAPS[domain]
        fraction = np.full(2, np.clip((data[5] - low) / (high - low), .001, .999))
        scale = spread[:, :5]
    else:
        data = np.load(ROOT / domain / "world_assets/npc_train_fit.npz")["parameters"]
        center = data[:, [0, 4, 3, 1, 2]]
        low, high = GAPS[domain]
        fraction = (data[:, 5] - low) / (high - low)
        scale = spread[:, :5]
    return (
        np.c_[np.log(center), np.log(fraction / (1 - fraction))],
        np.c_[scale, spread[:, 5]],
    )


class Encoder(nn.Module):
    def __init__(self, domain, mean, sigma):
        super().__init__()
        self.domain = domain
        self.register_buffer("mu0", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("sd0", torch.as_tensor(sigma, dtype=torch.float32))
        self.register_buffer(
            "bounds", torch.tensor(np.array(BOUNDS[domain]), dtype=torch.float32)
        )
        self.register_buffer(
            "scale", torch.tensor([40, 2, 4, 3, 1, 1, 0.2, 4, 10, 1, 1])
        )
        self.register_buffer("indices", torch.tensor([0, 1, 1, 0, 1, 2]))
        self.conv = nn.Sequential(
            nn.Conv1d(11, 32, 3), nn.LayerNorm([32, 8]), nn.SiLU(), nn.Flatten()
        )
        self.head = nn.Sequential(nn.Linear(260, 72), nn.SiLU(), nn.Linear(72, 12))

    def forward(self, history, context, gates):
        features = self.conv((history / self.scale).reshape(-1, 10, 11).transpose(1, 2))
        prediction = self.head(torch.cat((features, context.reshape(-1, 4)), 1))
        delta, raw = prediction.reshape(*context.shape[:-1], 12).chunk(2, -1)
        vehicle = context[..., 0].long()
        mean, sigma = self.mu0[vehicle], self.sd0[vehicle]
        ratio = gates.index_select(-1, self.indices) * (F.softplus(raw) + 1e-4)
        return mean + sigma * delta * (ratio / (1 + ratio)), sigma * torch.rsqrt(
            1 + ratio
        )

    def decode(self, mean, sigma, vehicle, shift=0.0):
        center, width = self.mu0[vehicle], self.sd0[vehicle] * 2.5
        if not torch.is_tensor(shift) or shift.ndim == 0:
            conservative_sign = mean.new_tensor([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0])
            shift = conservative_sign * shift
        latent = (mean + shift * sigma).clamp(center - width, center + width)
        physical = latent[..., :5].exp().clamp(*self.bounds)
        angle = latent[..., 5:].sigmoid().clamp(1e-6, 1 - 1e-6) * (np.pi / 2)
        return torch.cat((physical, angle), -1)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(13, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
            nn.Tanh(),
        )
        self.register_buffer(
            "scale", torch.tensor([40, 5, 2, 3, 5, 1, 40, 2, 0.2, 10, 2, 4, 0.1])
        )
        self.register_buffer("bounds", torch.tensor([1.0, 0.04]))

    def forward(self, features):
        return self.net(features / self.scale) * self.bounds


def load_encoder(domain):
    folder = ROOT / domain / "style_takeover"
    weights = torch.load(
        folder / "style_encoder.pt", map_location="cpu", weights_only=True
    )
    encoder = Encoder(domain, weights["mu0"], weights["sd0"])
    encoder.load_state_dict(weights)
    return encoder.eval()


def load(domain):
    folder = ROOT / domain / 'style_takeover'
    encoder = load_encoder(domain)
    residual = Residual()
    residual.load_state_dict(
        torch.load(folder / "residual_policy.pt", map_location="cpu", weights_only=True)
    )
    return encoder.eval(), residual.eval()
