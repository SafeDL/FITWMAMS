"""Observation-conditioned control residuals for the frozen inD VectorPlanner."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from ads.vector_planner.inD import model


ARCHITECTURE = "conditional_vector_planner"
EXPERT_NAMES = ("brake", "pace", "road")
EXPERT_CHANNELS = dict(brake=1, pace=1, road=3)
BRAKE_LIMIT = .50
PACE_LIMIT = .25
ROAD_LIMIT = (.35, .12, .18)
SECTOR_FEATURES = 8
SHARED_LAYERS = ("base.decoder.layers.1.", "base.trajectory.")


def sector_context(neighbors, ego):
    visible = neighbors[:, :, -1, 8] != 0
    last = torch.where(visible[:, :, None], neighbors[:, :, -1, :6], 0.)
    x, y, vx = last[..., 0], last[..., 1], last[..., 4]
    ego_vx = ego[:, 0:1]
    ego_speed = ego[:, :2].norm(dim=-1)
    front = visible & (x > .5) & (x < 30.) & (y.abs() < 2.8)
    rear = visible & (x < -.5) & (x > -35.) & (y.abs() < 4.5)
    side = visible & (x > -4.) & (x < 25.) & (y.abs() >= 2.8) & (y.abs() < 15.)
    return torch.stack((
        front.any(1).float(),
        torch.where(front, 1. - x / 30., 0.).amax(1),
        torch.where(front, ((ego_vx - vx) / 10.).clamp(0., 1.5), 0.).amax(1),
        rear.any(1).float(),
        torch.where(rear, 1. + x / 35., 0.).amax(1),
        torch.where(rear, ((vx - ego_vx) / 10.).clamp(0., 1.5), 0.).amax(1),
        torch.where(side, 1. - torch.hypot(x, y) / 30., 0.).clamp_min(0.).amax(1),
        (ego_speed / 10.).clamp(0., 1.5),
    ), dim=-1)


class ControlExpert(nn.Module):
    def __init__(self, width, channels=3, limit=ROAD_LIMIT):
        super().__init__()
        self.channels = channels
        self.register_buffer("limit", torch.as_tensor(limit), persistent=False)
        self.context = nn.Sequential(nn.LayerNorm(3 * width), nn.Linear(3 * width, 64))
        self.decoded = nn.LayerNorm(width)
        self.output = nn.Sequential(nn.Linear(width + 64, 64), nn.GELU(), nn.Linear(64, channels))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, context, decoded):
        expanded = self.context(context)[:, None].expand(-1, decoded.shape[1], -1)
        raw = self.output(torch.cat((expanded, self.decoded(decoded)), dim=-1))
        return F.pad(self.limit * raw.tanh(), (0, 3 - self.channels))


class ConditionalRepair(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        router_width = 3 * width + SECTOR_FEATURES
        self.router = nn.Sequential(nn.LayerNorm(router_width), nn.Linear(router_width, 128),
                                    nn.GELU(), nn.Linear(128, 4))
        nn.init.zeros_(self.router[-1].weight)
        with torch.no_grad():
            self.router[-1].bias.copy_(torch.tensor([2., 0., 0., 0.]))
        self.brake = ControlExpert(width, EXPERT_CHANNELS["brake"], BRAKE_LIMIT)
        self.pace = ControlExpert(width, EXPERT_CHANNELS["pace"], PACE_LIMIT)
        self.road = ControlExpert(width, EXPERT_CHANNELS["road"], ROAD_LIMIT)

    def forward(self, context, decoded, router_context=None, owner=None, *, return_residuals=False):
        logits = self.router(context if router_context is None else router_context)
        probabilities = logits.softmax(dim=-1)
        residuals = torch.stack((self.brake(context, decoded), self.pace(context, decoded),
                                 self.road(context, decoded)), dim=1)
        if owner is not None:
            labels = torch.arange(1, 4, device=owner.device)
            assigned = (owner[:, None] == labels)[:, :, None, None]
            residuals = torch.where(assigned, residuals, residuals.detach())
        delta = (probabilities[:, 1:, None, None] * residuals).sum(dim=1)
        return (delta, logits, residuals) if return_residuals else (delta, logits)


class ConditionalVectorTransformer(nn.Module):
    def __init__(self, base: model.VectorTransformer):
        super().__init__()
        self.base = base
        self.conditional_repair = ConditionalRepair(model.WIDTH)
        for name, parameter in self.base.named_parameters(prefix="base"):
            parameter.requires_grad_(name.startswith(SHARED_LAYERS))

    @classmethod
    def from_base(cls, base):
        return cls(deepcopy(base)).to(next(base.parameters()).device)

    def forward(self, route, neighbors, ego, *, owner=None, return_logits=False, return_residuals=False):
        base = self.base
        # Mirror the frozen VectorTransformer input path to expose its two attention outputs.
        count = len(ego)
        road = base.map_token((route / base.map_scale).reshape(count, -1, model.POINTS_PER_TOKEN * 8))
        road = base.map_context(road + base.stations)
        visible = neighbors[:, :, -1, 8] != 0
        past = neighbors[:, :, -16::3, :8] / base.agent_scale
        past = torch.where(visible[:, :, None, None], past, 0.)
        actors = base.agent_token(past.flatten(2))
        ego_token = base.ego_token(ego / base.ego_scale)[:, None]
        actors = torch.cat((ego_token, actors), dim=1)
        visible = F.pad(visible, (1, 0), value=True)
        queries = ego_token + base.queries
        agent_out = base.agent_context(queries, actors, actors, key_padding_mask=~visible, need_weights=False)[0]
        queries = queries + agent_out
        route_out = base.route_context(queries, road, road, need_weights=False)[0]
        decoded = base.decoder.layers[0](queries + route_out)
        controls = base.trajectory(base.decoder.layers[1](decoded))
        context = torch.cat((decoded[:, :6].mean(1), agent_out[:, :6].mean(1), route_out[:, :6].mean(1)), dim=-1)
        router_context = torch.cat((context, sector_context(neighbors, ego)), dim=-1)
        delta, logits, *extra = self.conditional_repair(context, decoded, router_context, owner,
                                                        return_residuals=return_residuals)
        if owner is not None:
            controls = controls.detach()
        plan = base.decode(route, ego, controls + delta)
        if return_residuals:
            return (plan, logits, *extra) if return_logits else (plan, *extra)
        return (plan, logits) if return_logits else plan


class ConditionalVectorPolicy(model.VectorPolicy):
    def __init__(self, device, payload):
        self.device = torch.device(device)
        self.network = ConditionalVectorTransformer(model.VectorTransformer()).to(self.device).eval()
        self.network.load_state_dict(payload["state_dict"], strict=True)


def load_policy(device, checkpoint):
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    architecture = payload.get("architecture", model.VectorPolicy.algorithm)
    if architecture == model.VectorPolicy.algorithm:
        return model.VectorPolicy(device, checkpoint)
    if architecture == ARCHITECTURE:
        return ConditionalVectorPolicy(device, payload)
    raise ValueError(f"Unknown inD VectorPlanner checkpoint architecture: {architecture}")
