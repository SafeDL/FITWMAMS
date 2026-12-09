"""Independent rounD adapter comparisons against the pinned nuPlan pipeline."""

from tools.artifact_paths import PROJECT_ROOT

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import shapely
import yaml

from ads.common.observations import from_local, to_local
from ads.flow_planner.rounD.planner import build_observation
from hierarchical_world_model.rounD.world import DT, tangent
from process_dataset.src.geometry import wrap

DEVKIT = PROJECT_ROOT / "external_resources/upstream_code/nuplan-devkit"
TRACKER_CONFIG = DEVKIT / "nuplan/planning/script/config/simulation/ego_controller/tracker/lqr_tracker.yaml"
UPSTREAM = PROJECT_ROOT / "ads/diffusion_planner/upstream/data_process"


@lru_cache(maxsize=1)
def native_api():
    if not DEVKIT.is_dir():
        raise FileNotFoundError(DEVKIT)
    if str(DEVKIT) not in sys.path:
        sys.path.insert(0, str(DEVKIT))
    from ads.diffusion_planner.upstream.data_process.map_process import _lane_polyline_process, _prune_route_by_connectivity
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.controller.tracker.tracker_utils import (
        get_interpolated_reference_trajectory_poses, get_velocity_curvature_profiles_with_derivatives_from_poses,
    )
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    options = yaml.safe_load(TRACKER_CONFIG.read_text())
    options = {key: value for key, value in options.items() if not key.startswith("_")}
    for key in ("jerk_penalty", "curvature_rate_penalty"):
        options[key] = float(options[key])
    return (_lane_polyline_process, _prune_route_by_connectivity, EgoState, StateSE2, StateVector2D, TimePoint,
            VehicleParameters, LQRTracker, SimulationIteration, InterpolatedTrajectory, options,
            get_interpolated_reference_trajectory_poses, get_velocity_curvature_profiles_with_derivatives_from_poses)


@lru_cache(maxsize=2)
def lane_samples(graph):
    shapes = []
    for lane in graph.lanes.values():
        points = (lane.center, lane.left_points, lane.right_points)
        geometry = [shapely.LineString(part) for part in points]
        samples = [shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0., 1., 20), normalized=True))
                   for line in geometry]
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
    lights[:count, :, 3] = 1.
    vectors = encode(center, left, right, present, lights)
    limits, available = np.zeros((70, 1), np.float32), np.zeros((70, 1), bool)
    limits[:count, 0] = [lane[1] for lane in ordered]
    available[:count] = True
    identifiers = [lane[0] for lane in ordered]
    route = set(remedy(world.scene.paths[0].lane_ids.tolist(), set(identifiers)))
    subset = [index for index, identifier in enumerate(identifiers) if identifier in route][:25]
    route_lanes = np.zeros((25, 20, 12), np.float32)
    route_limits, route_mask = np.zeros((25, 1), np.float32), np.zeros((25, 1), bool)
    route_lanes[:len(subset)] = vectors[subset]
    route_limits[:len(subset)] = limits[subset]
    route_mask[:len(subset)] = available[subset]
    return {"lanes": vectors, "lanes_speed_limit": limits, "lanes_has_speed_limit": available,
            "route_lanes": route_lanes, "route_lanes_speed_limit": route_limits, "route_lanes_has_speed_limit": route_mask}


def observe_native_map(world):
    data = build_observation(world)
    offset = data["offset"]
    ego = data["state"].astype(float).copy()
    ego[:2] -= offset * tangent(data["heading"])
    data["features"].update(native_map(world, ego))
    return data


class NativeTracker:
    """Native LQR tracking with a 10 Hz plan and the shared 25 Hz physics."""

    def __init__(self, poses, observation, frame):
        self.poses, self.observation, self.frame = poses, observation, frame
        self.tracker = None

    def initialize(self, length, width):
        (_, _, self.EgoState, self.Pose, self.Vector, self.Time, Vehicle, LQRTracker, self.Iteration, Trajectory,
         options, poses_from_trajectory, profiles_from_poses) = native_api()
        offset = self.observation["offset"]
        self.vehicle = Vehicle(width, length / 2 + offset, length / 2 - offset, offset, length,
                               "rounD motor vehicle", "rounD")
        self.tracker = LQRTracker(**options, vehicle=self.vehicle)
        heading = self.observation["heading"]
        state = self.observation["state"].copy()
        state[:2] -= offset * tangent(heading)
        points = np.vstack((state[:2], from_local(self.poses[:, :2], state)))
        angles = wrap(heading + np.r_[0., self.poses[:, 2]])
        speeds = np.r_[np.linalg.norm(state[2:4]), np.linalg.norm(np.diff(points, axis=0), axis=-1) / options["discretization_time"]]
        times_s = np.arange(len(points)) * options["discretization_time"]
        trajectory = [self.ego(*point, angle, speed, 0., 0., seconds)
                      for point, angle, speed, seconds in zip(points, angles, speeds, times_s, strict=True)]
        self.trajectory = Trajectory(trajectory)
        self.times, sampled = poses_from_trajectory(self.trajectory, options["discretization_time"])
        self.speed, _, self.curvature, _ = profiles_from_poses(options["discretization_time"], sampled,
                                                              options["jerk_penalty"], options["curvature_rate_penalty"])
        self.horizon = np.arange(options["tracking_horizon"]) * options["discretization_time"]
        self.lookahead = options["tracking_horizon"] * options["discretization_time"]
        self.tracker._compute_reference_velocity_and_curvature_profile = self.cached_profiles

    def cached_profiles(self, iteration, trajectory):
        now = iteration.time_point.time_s
        speed = np.interp(now + self.lookahead, self.times[:-1], self.speed)
        curve = np.interp(now + self.horizon, self.times[:-1], self.curvature)
        return speed, curve

    def ego(self, x, y, heading, speed, acceleration, steering, seconds):
        return self.EgoState.build_from_rear_axle(self.Pose(x, y, heading), self.Vector(speed, 0.),
              self.Vector(acceleration, 0.), steering, self.Time(int(round(seconds * 1_000_000))), self.vehicle)

    def command(self, world):
        if self.tracker is None:
            self.initialize(*world.size[0])
        state = world.trace[world.frame, 0]
        point = state[:2] - self.observation["offset"] * tangent(state[2])
        frame = world.frame - self.frame
        now = self.Iteration(self.Time(int(round(frame * DT * 1_000_000))), frame)
        following = self.Iteration(self.Time(int(round((frame + 1) * DT * 1_000_000))), frame + 1)
        ego = self.ego(*point, *state[2:6], now.time_point.time_s)
        action = self.tracker.track_trajectory(now, following, ego, self.trajectory)
        return float(action.rear_axle_acceleration_2d.x), state[5] + DT * action.tire_steering_rate
