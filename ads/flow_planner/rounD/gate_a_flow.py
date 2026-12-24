"""Build the native Flow Planner observation on the Lanelet2 world."""

from functools import lru_cache

import numpy as np
import shapely

from ads.common.observations import to_local
from ads.flow_planner.rounD.gate_a_adapters import native_api
from ads.flow_planner.rounD.planner import build_observation
from hierarchical_world_model.rounD.world import tangent


@lru_cache(maxsize=2)
def lane_samples(graph):
    shapes = []
    for lane in graph.lanes.values():
        points = (lane.center, lane.left_points, lane.right_points)
        geometry = [shapely.LineString(part) for part in points]
        samples = [
            shapely.get_coordinates(
                shapely.line_interpolate_point(line, np.linspace(0.0, 1.0, 20), normalized=True)
            )
            for line in geometry
        ]
        shapes.append((lane.identifier, lane.speed_limit, points[0], *samples))
    return shapes


def native_map(world, ego):
    encode, remedy, *_ = native_api()
    static = lane_samples(world.scene.graph)
    ordered = sorted(static, key=lambda lane: np.min(np.sum((lane[2] - ego[:2]) ** 2, axis=-1)))[:70]
    count = len(ordered)
    center, left, right = np.zeros((3, 70, 20, 2), dtype=np.float64)
    if count:
        for array, idx in zip((center, left, right), (3, 4, 5), strict=True):
            array[:count] = to_local(np.stack([lane[idx] for lane in ordered]), ego)
    present = np.zeros((70, 20), bool)
    present[:count] = True
    lights = np.zeros((70, 20, 4), np.float32)
    lights[:count, :, 3] = 1.0
    vectors = encode(center, left, right, present, lights)
    limits, available = np.zeros((70, 1), np.float32), np.zeros((70, 1), bool)
    limits[:count, 0] = [lane[1] for lane in ordered]
    available[:count] = True
    identifiers = [lane[0] for lane in ordered]
    route = set(remedy(world.scene.paths[0].lane_ids.tolist(), set(identifiers)))
    subset = [index for index, identifier in enumerate(identifiers) if identifier in route][:25]
    route_lanes = np.zeros((25, 20, 12), np.float32)
    route_limits, route_mask = np.zeros((25, 1), np.float32), np.zeros((25, 1), bool)
    route_lanes[: len(subset)] = vectors[subset]
    route_limits[: len(subset)] = limits[subset]
    route_mask[: len(subset)] = available[subset]
    return {
        "lanes": vectors,
        "lanes_speed_limit": limits,
        "lanes_has_speed_limit": available,
        "route_lanes": route_lanes,
        "route_lanes_speed_limit": route_limits,
        "route_lanes_has_speed_limit": route_mask,
    }


def observe(world):
    data = build_observation(world)
    offset = data["offset"]
    ego = data["state"].astype(float).copy()
    ego[:2] -= offset * tangent(data["heading"])
    data["features"].update(native_map(world, ego))
    data["features"]["ego_dimensions"] = world.size[0].copy()
    return data
