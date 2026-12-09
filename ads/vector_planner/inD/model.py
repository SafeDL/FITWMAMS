"""Route-vector and causal agent Transformer with a learned Frenet trajectory decoder."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
import torch
from torch import nn
from torch.nn import functional as F

from ads.common.lanelet_planner import native_observation
from ads.common.observations import to_local
from process_dataset.src.geometry import read_lanelet2, wrap


WIDTH = 128
POINTS_PER_TOKEN = 8
ROUTE_STEP = .5
ROUTE_FIRST = -8.
STATIONS = ROUTE_FIRST + ROUTE_STEP * np.arange(264)
LEARNED_KNOTS = 20
TAU = .8
KNOT_TIMES = (0., .1, .2, .3, .4, .55, .7, .9, 1.1, 1.35, 1.6, 1.9, 2.2, 2.55, 2.95,
              3.4, 4., 4.7, 5.6, 6.7, 8.)
FIELDS = ("route", "neighbors", "ego")


def at_route_station(route, station):
    coordinate = (station - ROUTE_FIRST) / ROUTE_STEP
    index = coordinate.floor().long().clamp(0, route.shape[1] - 2)
    idx = index[..., None].expand(-1, -1, route.shape[-1])
    return torch.lerp(route.gather(1, idx), route.gather(1, idx + 1), (coordinate - index)[..., None])


@lru_cache(maxsize=16)
def borders(graph):
    nodes, _, _ = read_lanelet2(graph.spec.path, origin=graph.spec.origin)
    return {key: tuple(shapely.LineString([nodes[node] for node in identifiers])
                      for identifiers in (lane.left, lane.right))
            for key, lane in graph.lanes.items()}


@lru_cache(maxsize=1024)
def road_margins(graph, path):
    stations = np.linspace(0., path.s[-1], int(np.ceil(path.s[-1] / .25)) + 1)
    pose = path.from_frenet(stations)
    lanes = path.lane(stations)
    widths = np.empty((len(stations), 2))
    for key in np.unique(lanes):
        select = lanes == key
        points = shapely.points(pose[select, :2])
        widths[select] = np.stack([shapely.distance(points, line) for line in borders(graph)[key]], axis=-1)
    return stations, widths


def route_encoding(scene, anchor, pose):
    path = scene.paths[0]
    station, lateral, angle = path.to_frenet(pose)
    along = station + STATIONS
    points = path.from_frenet(along)
    # Interpolate surveyed centerline headings across segment joins.
    yaw = np.interp(along, path.heading_s, path.heading) - np.arctan2(anchor[3], anchor[2])
    distance, width = road_margins(scene.graph, path)
    left, right = (np.interp(along, distance, side) for side in width.T)
    route = np.column_stack((to_local(points[:, :2], anchor), np.cos(yaw), np.sin(yaw),
                             10. * path.curvature(along), left, right,
                             (along >= 0.) & (along <= path.s[-1])))
    return {"route": route.astype(np.float32), "frenet": np.array([lateral, angle], dtype=np.float32)}


def observe(world, history):
    return native_observation(world, history, map_encoder=route_encoding)


def inputs(sample):
    x = sample["features"]
    ego = np.concatenate((x["ego_current_state"][4:], x["ego_dimensions"],
                          x["frenet"], [sample["offset"]])).astype(np.float32)
    return {"route": x["route"], "neighbors": x["neighbor_agents_past"].astype(np.float32), "ego": ego}


class VectorTransformer(nn.Module):
    """Polyline tokens, route self-attention, agent cross-attention and smooth future queries."""

    def __init__(self):
        super().__init__()
        self.map_token = nn.Sequential(nn.Linear(8 * POINTS_PER_TOKEN, WIDTH), nn.GELU(),
                                       nn.Linear(WIDTH, WIDTH))
        self.agent_token = nn.Sequential(nn.Linear(8 * 6, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.ego_token = nn.Sequential(nn.Linear(11, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.stations = nn.Parameter(torch.randn(len(STATIONS) // POINTS_PER_TOKEN, WIDTH) * .02)
        self.map_context = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            WIDTH, 4, WIDTH * 3, dropout=0., batch_first=True, norm_first=True, activation="gelu"),
            3, enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.randn(LEARNED_KNOTS, WIDTH) * .02)
        self.agent_context = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.route_context = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.decoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            WIDTH, 4, WIDTH * 3, dropout=0., batch_first=True, norm_first=True, activation="gelu"),
            2, enable_nested_tensor=False)
        self.trajectory = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 3))
        nn.init.normal_(self.trajectory[-1].weight, std=.002)
        nn.init.zeros_(self.trajectory[-1].bias)
        self.register_buffer("map_scale", torch.tensor([35., 35., 1., 1., 1., 2., 2., 1.]), persistent=False)
        self.register_buffer("agent_scale", torch.tensor([35., 35., 1., 1., 10., 10., 2., 5.]), persistent=False)
        self.register_buffer("ego_scale", torch.tensor([10., 10., 3., 3., .5, .5, 5., 2., 2., .5, 1.5]), persistent=False)
        knots = torch.tensor(KNOT_TIMES)
        time = torch.arange(81) / 10.
        upper = torch.searchsorted(knots, time, right=True).clamp(max=len(knots) - 1)
        self.register_buffer("lower_knot", upper - 1, persistent=False)
        self.register_buffer("upper_knot", upper, persistent=False)
        self.register_buffer("knot_fraction", ((time - knots[upper - 1]) / (knots[upper] - knots[upper - 1]))[:, None],
                             persistent=False)
        self.register_buffer("decay", (-time / TAU).exp(), persistent=False)

    def forward(self, route, neighbors, ego):
        n = len(ego)
        road = self.map_token((route / self.map_scale).reshape(n, -1, POINTS_PER_TOKEN * 8))
        road = self.map_context(road + self.stations)
        visible = neighbors[:, :, -1, 8] != 0
        past = neighbors[:, :, -16::3, :8] / self.agent_scale
        past = torch.where(visible[:, :, None, None], past, 0.)
        actors = self.agent_token(past.flatten(2))
        ego_token = self.ego_token(ego / self.ego_scale)[:, None]
        actors = torch.cat((ego_token, actors), dim=1)
        visible = F.pad(visible, (1, 0), value=True)
        queries = ego_token + self.queries
        queries = queries + self.agent_context(queries, actors, actors, key_padding_mask=~visible, need_weights=False)[0]
        queries = queries + self.route_context(queries, road, road, need_weights=False)[0]
        controls = self.trajectory(self.decoder(queries))
        return self.decode(route, ego, controls)

    def decode(self, route, ego, controls):
        speed0 = ego[:, :2].norm(dim=-1)
        # The residual starts at zero, while initial tracking errors decay independently
        # of the network. LQR always receives the true current rear axle as its origin.
        knots = F.pad(controls, (0, 0, 1, 0))
        residual = torch.lerp(knots[:, self.lower_knot], knots[:, self.upper_knot], self.knot_fraction)
        speed = (speed0[:, None] + 6. * residual[..., 0]).clamp_min(0.)
        station = F.pad((.05 * (speed[:, 1:] + speed[:, :-1])).cumsum(1), (1, 0))
        point = at_route_station(route[..., :4], station)
        direction = F.normalize(point[..., 2:4], dim=-1)
        normal = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
        lateral = self.decay * ego[:, 8:9] + 2. * residual[..., 1]
        route_yaw = torch.atan2(direction[..., 1], direction[..., 0])
        yaw = route_yaw - self.decay * route_yaw[:, :1] + .45 * residual[..., 2]
        orientation = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        center = point[..., :2] + lateral[..., None] * normal
        current = torch.stack((ego[:, 10], torch.zeros_like(speed0)), dim=-1)
        center = center + (current - center[:, 0])[:, None] * self.decay[None, :, None]
        rear = center - ego[:, None, 10:11] * orientation
        return torch.cat((rear[:, 1:], orientation[:, 1:]), dim=-1)


class VectorPolicy:
    algorithm = "vector_planner"
    observe = staticmethod(observe)

    def __init__(self, device, checkpoint: Path | None = None):
        self.device = torch.device(device)
        self.network = VectorTransformer().to(self.device).eval()
        if checkpoint is not None:
            payload = torch.load(checkpoint, weights_only=True, map_location=self.device)
            if "architecture" in payload and payload["architecture"] != self.algorithm:
                raise ValueError("Wrong VectorPlanner checkpoint architecture")
            self.network.load_state_dict(payload["state_dict"], strict=True)

    def native_sample(self, samples, contexts, *, track_grad=False):
        vectors = [inputs(sample) for sample in samples]
        tensors = [torch.as_tensor(np.stack([x[name] for x in vectors]), device=self.device) for name in FIELDS]
        with torch.set_grad_enabled(track_grad):
            return self.network(*tensors)
