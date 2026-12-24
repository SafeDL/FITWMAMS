"""Package layout, scene geometry, and high-speed plant tests."""


from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import hierarchical_world_model as world
from diffusion.highD.data import matches_dataset_contract
from hierarchical_world_model import src
from hierarchical_world_model.src.core.dynamics import (
    HIGHD_INTEGRATION_SPEED_MAX_MPS,
    DynamicsConfig,
    KinematicTrafficDynamics,
)
from hierarchical_world_model.src.core.sequential_dataset import recording_lane_map
from hierarchical_world_model.src.highway import HighwayEnvTraffic
from hierarchical_world_model.src.npc_experiments import (
    calibration,
    road,
)
from hierarchical_world_model.src.scene_geometry import (
    SceneGeometry,
    VehicleDimensions,
    initial_state_collision_envelope,
    initial_state_separation,
)
from hierarchical_world_model.src.stochastic_drivers import driver_policy, online
from hierarchical_world_model.src.stochastic_drivers.idm_population import (
    MODEL_PATH as IDM_PATH,
)
from hierarchical_world_model.src.stochastic_drivers.lane_trajectory import (
    MODEL_PATH as LANE_PATH,
)
from hierarchical_world_model.src.stochastic_drivers.online import (
    nearest_leader_observation,
)
from hierarchical_world_model.src.stochastic_drivers.raw_data import DRIVER_DATA_DIR

# --- test_package_layout ---

def test_contract_allows_only_the_published_sequence_cache_move(tmp_path):
    manifest = tmp_path / "natural_dataset/highD/prepared/sequence_cache/manifest.json"
    original = tmp_path / "results/highd_shared_training_data/highd_sequence_cache/sequence_cache/manifest.json"
    checkpoint = {
        "sequence_manifest": str(original),
        "sequence_manifest_mtime_ns": 123,
        "ego_future_in_condition": False,
    }
    declared = {**checkpoint, "sequence_manifest": str(manifest)}
    assert matches_dataset_contract(checkpoint, checkpoint, tmp_path)
    assert matches_dataset_contract(checkpoint, declared, tmp_path)
    for change in (dict(sequence_manifest="other"), dict(ego_future_in_condition=True),
                   dict(sequence_manifest_mtime_ns=0)):
        assert not matches_dataset_contract(checkpoint, declared | change, tmp_path)
        assert not matches_dataset_contract(checkpoint | change, declared, tmp_path)
    for contract in (checkpoint, declared):
        del contract["sequence_manifest_mtime_ns"]
    assert not matches_dataset_contract(checkpoint, declared, tmp_path)


def test_public_exports_are_unique_and_resolve_to_the_maintained_components():
    for package in (world, src):
        assert len(package.__all__) == len(set(package.__all__))
        for name in package.__all__:
            assert getattr(package, name) is not None
    assert world.WorldModelConfig is src.WorldModelConfig


def test_npc_package_keeps_repository_and_model_paths():
    root = Path(__file__).resolve().parents[2]
    assert calibration.ROOT == root
    assert (
        calibration.MOBIL_PATH
        == root / "results/hierarchical_world_model/highD/model_assets/mobil.json"
    )


def test_runtime_artifacts_have_descriptive_names_without_single_file_folders():
    artifacts = (
        Path(__file__).resolve().parents[2]
        / "results/hierarchical_world_model/highD/model_assets"
    )
    assert IDM_PATH == artifacts / "idm_population.npz"
    assert LANE_PATH == artifacts / "lane_trajectory.json"
    assert calibration.MOBIL_PATH == artifacts / "mobil.json"
    assert not any(path.is_dir() for path in artifacts.iterdir())
    assert all(
        (artifacts / name).is_file()
        for name in (
            "idm_population.npz",
            "mobil.json",
            "lane_trajectory.json",
            "lane_fit.json",
            "selection.json",
        )
    )


def test_code_directory_contains_no_model_files_or_training_data():
    code = Path(__file__).resolve().parents[1]
    assert not (code / "model_assets").exists()
    assert not any(
        path.suffix in {".npz", ".npy", ".pt", ".csv"}
        for path in code.rglob("*")
        if path.is_file()
    )


def test_driver_and_gate_training_inputs_are_owned_by_the_shared_data_directory():
    shared = Path(__file__).resolve().parents[2] / "natural_dataset/highD/prepared"
    assert DRIVER_DATA_DIR == shared / "driver_behavior"
    assert (DRIVER_DATA_DIR / "manifest.json").is_file()
    assert (DRIVER_DATA_DIR / "road_cohorts.npz").is_file()


def test_autonomous_experiments_and_world_response_share_the_driving_kernel():
    for name in (
        "corrected_acceleration",
        "causal_maneuver_features",
        "exclusive_lane_probabilities",
        "response_history_features",
        "physical_leader_observation",
        "sample_lane_choice",
    ):
        assert (
            getattr(road, name) is getattr(online, name) is getattr(driver_policy, name)
        )


# --- test_scene_geometry ---


@pytest.mark.parametrize("sign", (-1.0, 1.0))
def test_recorded_road_preserves_direction_width_and_carriageway_separation(sign):
    metadata = {
        "upperLaneMarkings": [1.0, 4.0, 8.0],
        "lowerLaneMarkings": [20.0, 23.5, 27.5],
    }
    origin = sign * 5.0
    lanes, valid, edges = recording_lane_map(
        metadata, ego_global_y_m=origin, lateral_sign=sign
    )
    np.testing.assert_allclose(
        lanes[:, 0, 1], sign * np.array([-2.5, 1.0, 16.75, 20.5])
    )
    np.testing.assert_allclose(lanes[:, 0, 4], [3.0, 4.0, 3.5, 4.0])
    np.testing.assert_array_equal(edges, [[0, 1, 1], [1, 0, 1], [2, 3, 1], [3, 2, 1]])
    assert valid.all()


def _map(shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    lanes = np.zeros((3, 5, 6), np.float32)
    valid = np.ones((3, 5), bool)
    lanes[..., 0] = np.linspace(-40.0, 40.0, 5)
    lanes[:, :, 1] = np.asarray((-3.2, 0.0, 4.1))[:, None] + shift
    lanes[..., 2] = 1.0
    lanes[:, :, 4] = np.asarray((3.2, 3.6, 4.2))[:, None]
    return lanes, valid


def test_scene_geometry_preserves_nonstandard_lanes_and_adjacency() -> None:
    lanes, valid = _map()
    geometry = SceneGeometry.from_map_polylines(lanes, valid)
    assert np.allclose([geometry.center_y(i) for i in range(3)], (-3.2, 0.0, 4.1))
    assert geometry.adjacent_lane(1, -1) == 0
    assert geometry.adjacent_lane(1, 1) == 2
    assert geometry.adjacent_lane(0, -1) is None
    assert geometry.relative_lane(0, 2) == 2
    assert np.allclose(geometry.lateral_bounds, (-4.8, 6.2))


def test_scene_geometry_does_not_join_opposite_carriageways() -> None:
    centers = np.asarray((-8.43, -4.325, -0.22, 9.675, 13.735, 17.8))
    widths = np.asarray((4.32, 3.89, 4.32, 4.23, 3.89, 4.24))
    geometry = SceneGeometry.straight_template(
        lane_centers_y=centers, lane_widths=widths
    )
    assert geometry.adjacent_lane(2, -1) == 1
    assert geometry.adjacent_lane(2, 1) is None
    assert geometry.adjacent_lane(3, -1) is None
    assert geometry.adjacent_lane(3, 1) == 4

    lanes = np.zeros((len(centers), 4, 6), dtype=np.float64)
    lanes[..., 0] = np.linspace(-50.0, 50.0, 4)
    lanes[..., 1] = centers[:, None]
    lanes[..., 4] = widths[:, None]
    geometry = SceneGeometry.from_map_polylines(
        lanes, np.ones(lanes.shape[:2], dtype=bool)
    )
    assert geometry.adjacent_lane(2, -1) == 1
    assert geometry.adjacent_lane(2, 1) is None
    assert geometry.adjacent_lane(3, -1) is None
    assert geometry.adjacent_lane(3, 1) == 4


def test_highway_backend_uses_map_not_off_center_ego_and_real_dimensions() -> None:
    lanes, valid_map = _map(shift=7.0)
    geometry = SceneGeometry.from_map_polylines(lanes, valid_map)
    states = np.zeros((7, 6), np.float32)
    states[0, :4] = (0.0, 7.8, 20.0, 0.0)  # deliberately between lane centres
    states[1, :4] = (12.0, 7.0, 18.0, 0.0)
    valid = np.asarray((1, 1, 0, 0, 0, 0, 0), bool)
    dimensions = VehicleDimensions(
        np.asarray((5.2, 3.4, 4.8, 4.8, 4.8, 4.8, 4.8)),
        np.asarray((2.0, 1.6, 1.8, 1.8, 1.8, 1.8, 1.8)),
    )
    traffic = HighwayEnvTraffic()
    traffic.reset(
        states,
        valid,
        scene_geometry=geometry,
        vehicle_dimensions=dimensions,
    )
    assert traffic.scene_geometry is geometry
    assert traffic.ego.LENGTH == 5.2
    assert traffic.background[0].LENGTH == 3.4
    assert np.isclose(traffic.scene_geometry.center_y(1), 7.0)


def test_geometry_and_offroad_are_translation_invariant() -> None:
    for shift in (0.0, 23.5):
        lanes, valid_map = _map(shift)
        geometry = SceneGeometry.from_map_polylines(lanes, valid_map)
        positions = np.asarray(((0.0, shift), (0.0, shift + 6.25)))
        assert geometry.offroad(positions).tolist() == [False, True]
        assert geometry.offroad(
            np.asarray(((0.0, shift + 5.3),)),
            vehicle_width_m=np.asarray((2.0,)),
        ).item()


def test_initial_sat_matches_backend_for_rotated_long_trucks():
    states = np.zeros((7, 6), np.float32)
    states[0, :4] = (0, 0, 23.345184, -0.114539)
    states[1, :4] = (2.860913, -3.939039, 21.527462, 0.225147)
    states[2, :4] = (-11.654087, -3.808035, 18.685223, -0.089593)
    dims = np.tile([4.8, 1.8], (7, 1))
    dims[1:3] = ((16.98, 2.5), (12.03, 2.83))
    traffic = HighwayEnvTraffic()
    traffic.reset(states, np.arange(7) < 3, vehicle_dimensions=dims)
    gaps = initial_state_separation(states, dims)
    vehicles = traffic._slot_vehicles()
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert (gaps[a, b] <= 0) == vehicles[a]._is_colliding(vehicles[b], 0)[0]
    assert gaps[1, 2] < 0


def test_collision_envelope_matches_backend_prediction_for_rotated_pairs():
    from HighwayEnv.highway_env.utils import are_polygons_intersecting, rect_corners

    rng = np.random.default_rng(139)
    states = np.zeros((256, 2, 6))
    states[..., :2] = rng.uniform(-8, 8, (256, 2, 2))
    heading = rng.uniform(-0.4, 0.4, (256, 2))
    speed = rng.uniform(5, 45, (256, 2))
    states[..., 2] = speed * np.cos(heading)
    states[..., 3] = speed * np.sin(heading)
    dimensions = np.array([[16.0, 2.5], [4.8, 1.8]])
    gaps = initial_state_collision_envelope(states, dimensions, 0.04)[:, 0, 1]
    prediction_only = 0
    for index, state in enumerate(states):
        polygons = []
        for slot in range(2):
            corners = rect_corners(
                state[slot, :2], *dimensions[slot], heading[index, slot]
            )
            polygons.append(np.vstack((corners, corners[0])))
        current, predicted, _ = are_polygons_intersecting(
            *polygons, state[0, 2:4] * 0.04, state[1, 2:4] * 0.04
        )
        assert (gaps[index] <= 0) == predicted
        prediction_only += predicted and not current
    assert prediction_only > 0


def test_rotated_vehicle_road_overhang_is_checked_during_execution():
    geometry = SceneGeometry.straight_template(lane_centers_y=np.array([0.0]))
    states = np.zeros((7, 6), np.float32)
    states[0, 2:4] = (10, 1)
    dims = np.tile([16.0, 2.5], (7, 1))
    traffic = HighwayEnvTraffic()
    traffic.reset(
        states, np.arange(7) == 0, scene_geometry=geometry, vehicle_dimensions=dims
    )
    result = traffic.step(np.zeros((6, 2)), ego_action=np.zeros(2))
    assert result.offroad[0]


def test_boundary_clearance_distinguishes_small_overhang_from_center_outside():
    geometry = SceneGeometry.straight_template(lane_centers_y=np.array([0.0]))
    positions = np.array([[0, 0], [0, 0.95], [0, 2.0]])
    clearance = geometry.boundary_clearance(positions, vehicle_width_m=1.8)
    np.testing.assert_allclose(clearance, [0.9, -0.05, -1.1])
    assert geometry.offroad(positions, vehicle_width_m=1.8).tolist() == [
        False,
        True,
        True,
    ]
    assert geometry.offroad(positions, vehicle_width_m=1.8, margin_m=0.1).tolist() == [
        False,
        False,
        True,
    ]
    assert geometry.offroad(positions[:1], vehicle_width_m=1.8, margin_m=-1.0).item()
    shifted = SceneGeometry.straight_template(lane_centers_y=np.array([23.5]))
    positions[:, 1] += 23.5
    np.testing.assert_allclose(
        shifted.boundary_clearance(positions, vehicle_width_m=1.8), clearance
    )


def test_leader_gap_uses_pair_specific_half_lengths() -> None:
    states = torch.zeros(1, 7, 6)
    valid = torch.zeros(1, 7, dtype=torch.bool)
    valid[:, :3] = True
    states[0, 1, :3] = torch.tensor((0.0, 0.0, 20.0))
    states[0, 2, :3] = torch.tensor((10.0, 0.0, 18.0))
    lengths = torch.tensor(((4.8, 6.0, 2.0, 4.8, 4.8, 4.8, 4.8),))
    gap, _, _, leader = nearest_leader_observation(
        states,
        valid,
        vehicle_lengths_m=lengths,
        vehicle_widths_m=torch.full_like(lengths, 1.8),
    )
    assert leader[0, 0].item() == 2
    assert torch.isclose(gap[0, 0], torch.tensor(6.0))  # 10 - (6 + 2) / 2


# --- test_high_speed_plant ---

def test_unicycle_plant_preserves_highd_speed_above_50_mps() -> None:
    dynamics = KinematicTrafficDynamics(
        DynamicsConfig(speed_max_mps=HIGHD_INTEGRATION_SPEED_MAX_MPS)
    )
    state = torch.zeros((1, 7, 6), dtype=torch.float32)
    state[0, 1, 2] = 56.0
    control = torch.zeros((1, 7, 2), dtype=torch.float32)
    control[0, 1, 0] = 1.0
    valid = torch.zeros((1, 7), dtype=torch.bool)
    valid[0, 1] = True
    advanced = dynamics.step(state, control, valid, 0.04)
    assert torch.isclose(advanced[0, 1, 2], torch.tensor(56.04), atol=1.0e-4)


def test_highway_plant_matches_high_speed_unicycle_step() -> None:
    states = np.zeros((7, 6), np.float32)
    states[0, :3] = [0.0, 0.0, 56.0]
    states[1, :3] = [50.0, 3.6, 56.0]
    valid = np.zeros(7, bool)
    valid[:2] = True
    world = HighwayEnvTraffic()
    world.reset(states, valid)
    background = np.zeros((6, 2), np.float32)
    background[0, 0] = 1.0
    advanced = world.step(background, ego_action=np.zeros(2, np.float32)).states
    assert abs(float(advanced[1, 2]) - 56.04) < 1.0e-4
    assert abs(float(advanced[0, 2]) - 56.0) < 1.0e-4


def test_highway_idm_ego_is_not_forced_below_50_mps() -> None:
    states = np.zeros((7, 6), np.float32)
    states[0, :3] = [0.0, 0.0, 56.0]
    valid = np.zeros(7, bool)
    valid[0] = True
    world = HighwayEnvTraffic()
    world.reset(states, valid, idm_config={"target_speed": 56.0})
    advanced = world.step(np.zeros((6, 2), np.float32)).states
    assert advanced[0, 2] > 50.0


def test_stop_time_integration_matches_highway_and_never_moves_backwards():
    states = np.zeros((7, 6), np.float32)
    states[0, :3] = [0, 0, 0.1]
    states[1, :3] = [50, 3.6, 0]
    valid = np.zeros(7, bool)
    valid[:2] = True
    controls = np.zeros((7, 2), np.float32)
    controls[:2, 0] = -8
    dynamics = KinematicTrafficDynamics(DynamicsConfig(speed_max_mps=100))
    tensor = dynamics.step(
        torch.from_numpy(states)[None],
        torch.from_numpy(controls)[None],
        torch.from_numpy(valid)[None],
        0.04,
    )[0].numpy()
    world = HighwayEnvTraffic()
    world.reset(states, valid)
    result = world.step(controls[1:], ego_action=controls[0]).states
    np.testing.assert_allclose(result, tensor, atol=1e-6)
    assert abs(result[0, 0] - 0.1**2 / 16) < 1e-7
    assert result[1, 0] == 50
    for _ in range(25):
        result = world.step(controls[1:], ego_action=controls[0]).states
    assert abs(result[0, 0] - 0.1**2 / 16) < 1e-7
    assert result[1, 0] == 50


def test_crashed_vehicle_overrides_cached_acceleration_and_applies_impact():
    states = np.zeros((7, 6), np.float32)
    states[0, :3] = [0, 0, 20]
    states[1, :3] = [50, 3.6, 20]
    valid = np.zeros(7, bool)
    valid[:2] = True
    world = HighwayEnvTraffic()
    world.reset(states, valid)
    vehicle = world.background[0]
    vehicle.crashed = True
    vehicle.impact = np.array([0.25, 0.0])
    background = np.zeros((6, 2), np.float32)
    background[0] = [4, 0.5]
    result = world.step(background, ego_action=np.zeros(2)).states
    assert result[1, 2] < 20
    assert result[1, 3] == 0
    assert vehicle.impact is None
    assert result[1, 0] > 51.0


def test_collision_transition_replays_after_snapshot_restore():
    states = np.zeros((7, 6), np.float32)
    states[0, :3] = [0, 0, 20]
    states[1, :3] = [50, 3.6, 20]
    valid = np.zeros(7, bool)
    valid[:2] = True
    world = HighwayEnvTraffic()
    world.reset(states, valid)
    world.background[0].impact = np.array([0.1, -0.02])
    snapshot = world.snapshot()
    control = np.zeros((6, 2), np.float32)
    first = world.step(control, ego_action=np.zeros(2)).states
    world.restore(snapshot)
    replay = world.step(control, ego_action=np.zeros(2)).states
    np.testing.assert_array_equal(first, replay)
