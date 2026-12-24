"""Official CaRL single-policy raster and direct actions on exiD Lanelet2."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ads.carl.policy import CaRLPolicy
from ads.common.control import carl_action_commands
from ads.common.lanelet_native import vendor_path
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT
from tools.upstream_source import verify_upstream_checkout

SOURCE = vendor_path("carl")
vendor_path("carl/nuPlan")

from carl_nuplan.planning.gym.environment.helper.environment_area import (
    RectangleEnvironmentArea,
)
from carl_nuplan.planning.gym.environment.helper.environment_cache import (
    DetectionCache,
    MapCache,
)
from carl_nuplan.planning.gym.environment.observation_builder.default.default_observation_builder import (
    DefaultObservationBuilder,
)
from carl_nuplan.planning.gym.environment.observation_builder.default.default_renderer import (
    DefaultRenderer,
)
from carl_nuplan.planning.gym.environment.trajectory_builder.action_trajectory_builder import (
    ActionTrajectoryBuilder,
)
from carl_nuplan.planning.gym.policy.ppo.ppo_config import GlobalConfig
from carl_nuplan.planning.gym.policy.ppo.ppo_model import PPOPolicy

COMMIT = "2677d1477193ecb5eb41ad8d7e4eda78057fd8a9"
CHECKPOINT_SHA = "b3d7c9f687743dd3a9b2377b177ada37dc4ae7c9a563a853c18b3158b8d2954d"


class LaneletMapCache(MapCache):
    def __init__(self, map_api, area, origin):
        self.origin = origin
        self.lanes = {key: lane for key, lane in map_api.lanes.items() if lane.polygon.intersects(area)}
        route = {key: block for key, block in map_api.route.items() if block.polygon.intersects(area)}
        self.roadblocks = {block.id: block for block in map_api.drivable if block.polygon.intersects(area)}
        self.roadblocks.update(route)
        self.route_roadblock_ids = map_api.ids
        self.roadblock_connectors = {}
        self.lane_connectors = {}
        self.traffic_lights = {}
        self.intersections = {}
        self.car_parks = {}
        self.stop_lines = {}


class CaRLLanelet:
    algorithm = "carl"
    history = False

    def __init__(self, device, *, checkpoint=None):
        official = PROJECT_ROOT / "ads/carl/artifacts/official.pth"
        checkpoint = Path(checkpoint) if checkpoint is not None else official
        commit = verify_upstream_checkout("CaRL", COMMIT)
        if sha256(official) != CHECKPOINT_SHA:
            raise ValueError("CaRL source or checkpoint differs from the pinned release")
        self.area = RectangleEnvironmentArea()
        self.renderer = DefaultRenderer(self.area)
        self.builder = DefaultObservationBuilder(self.area, self.renderer, inference=False)
        self.action_builder = ActionTrajectoryBuilder()
        self.policy = CaRLPolicy.load(checkpoint, device=device)
        self.policy.network.eval()
        self.checkpoint = checkpoint
        self.evidence = {"source_commit": commit, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                         "official_checkpoint_sha256": CHECKPOINT_SHA,
                         "actor": "deterministic official beta mode", "bev_shape": [9, 256, 256],
                         "bev_frames": 1, "ego_measurements": 10, "previous_action": True, "critic_measurements": 4,
                         "front_back_left_right_m": [78., 50., 64., 64.], "pixels_per_m": 2.,
                         "action_period_s": .1, "accel_scale_mps2": [-3.2, 2.4],
                         "steering_scale_rad": .83775804096, "steering_semantics": "target angle mapped to rate at decision",
                         "nominal_ego_height_m": 1.6,
                         "map_speed": "lane tag, then recording posted limit, otherwise official unknown value"}

    def reset(self, world_input, stream):
        self.world_input = world_input
        # The raster is planar. nuPlan's cached box corners still compare
        # heights when consecutive observations have identical poses.
        self.world_input.vehicle.height = 1.6
        self.action = np.zeros(2, np.float32)
        self.policy.reset(stream)

    def encode(self, observed):
        ego, tracked = observed.history.current_state
        map_api = self.world_input.map_api
        area = self.area.get_global_polygon(ego.center)
        origin = self.area.get_global_origin(ego.center)
        cache = LaneletMapCache(map_api, area, origin)
        detection = DetectionCache(ego, tracked.tracked_objects, self.area)
        inputs = SimpleNamespace(history=observed.history, iteration=SimpleNamespace(index=1))
        # STEP consumes the externally converted Lanelet2 map cache. The
        # renderer and ten ego quantities come directly from the pinned author code.
        features = self.builder.build_observation(inputs, None, {"map_cache": cache, "detection_cache": detection,
                                                                  "last_action": self.action.copy(), "remaining_time": 1.,
                                                                  "remaining_progress": 1., "comfort_score": 1.,
                                                                  "ttc_score": 1.})
        return features, detection

    def decide(self, observed):
        features, visible = self.encode(observed)
        action, _ = self.policy.predict(features)
        if not np.isfinite(action).all() or not np.all(abs(action) <= 1.):
            raise ValueError("CaRL returned an invalid normalized action")
        self.action = action
        ego = observed.history.current_state[0]
        state = ego.dynamic_car_state
        a, rate = carl_action_commands(action, steering=ego.tire_steering_angle,
                                       speed=state.rear_axle_velocity_2d.x,
                                       acceleration=state.rear_axle_acceleration_2d.x)
        return SimpleNamespace(acceleration=a, rate=rate, error="", actor=action.tolist(),
                               visible_slots=[int(v.track_token) for v in visible.vehicles])

    def attest(self, observed):
        features, visible = self.encode(observed)
        native = PPOPolicy(self.builder.get_observation_space(), self.action_builder.get_action_space(),
                           config=GlobalConfig()).to(self.policy.device)
        native.load_state_dict(torch.load(self.checkpoint, map_location="cpu", weights_only=True), strict=True)
        native.eval()
        tensors = {k: v.float() for k, v in self.policy.tensors(features).items()}
        with torch.inference_mode():
            expected = native(tensors, deterministic=True)[0].cpu().numpy()[0]
        result = self.decide(observed)
        np.testing.assert_allclose(result.actor, expected, rtol=1e-6, atol=1e-7)
        ego = observed.history.current_state[0]
        command = self.action_builder.build_trajectory(expected, ego, {}).dynamic_car_state
        ref = [command.rear_axle_acceleration_2d.x, command.tire_steering_rate]
        np.testing.assert_allclose([result.acceleration, result.rate], ref, rtol=1e-6, atol=1e-7)
        return {"max_actor_difference": float(np.max(abs(np.array(result.actor) - expected))),
                "max_command_difference": float(np.max(abs(np.array([result.acceleration, result.rate]) - ref))),
                "active_raster_pixels": np.count_nonzero(features["bev_semantics"], axis=(1, 2)).tolist(),
                "visible_slots": len(visible.vehicles)}
