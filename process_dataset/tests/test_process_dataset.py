"""Safety-envelope risk, EVT, event bank, natural segments, Lanelet2, and rounD comparison tests."""


from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely
import yaml

from process_dataset.comparison import refit_evt
from process_dataset.exid_ind.lanelet_graph import Route, load_graph, recording_map
from process_dataset.exid_ind.recording_freeze import freeze
from process_dataset.highD.__main__ import DEFAULT_CONFIG_PATH as HIGHD_CLI_CONFIG
from process_dataset.highD.event_bank import (
    ACTOR_COLUMNS,
    build_testing_event_bank,
    write_event_bank,
)
from process_dataset.highD.natural_segments import (
    NaturalSegmentOptions,
    _audit_lateral_events,
    compute_untracked_audit,
    validate_lateral_integrity,
)
from process_dataset.rounD.risk_comparison import (
    compare,
    exact_close_labels,
    pair_endpoints,
)
from process_dataset.shared.geometry import corners, wrap
from process_dataset.shared.io_utils import load_config
from process_dataset.shared.risk_construction import (
    minimum_following_ttc,
    ranked_representatives,
    recording_bootstrap_values,
)
from process_dataset.shared.safety_envelope_risk import (
    SEI_COMPONENT_NAMES,
    SafetyEnvelopeRiskOptions,
    oriented_box_gap,
    pairwise_safety_envelope_intrusion,
)
from tools.artifact_paths import PROJECT_ROOT
from tools.dataset_paths import (
    EVT_CALIBRATION,
    EVT_COMPARISON,
    world_directory,
)
from tools.evt import threshold_stability

# --- test_safety_envelope_risk ---

def _pair(*, other_x: float, other_y: float, other_vx: float, other_vy: float):
    zero = np.zeros(1, dtype=np.float32)
    return pairwise_safety_envelope_intrusion(
        ego_x=zero,
        ego_y=zero,
        ego_vx=np.asarray([25.0], dtype=np.float32),
        ego_vy=zero,
        ego_ax=zero,
        ego_ay=zero,
        other_x=np.asarray([other_x], dtype=np.float32),
        other_y=np.asarray([other_y], dtype=np.float32),
        other_vx=np.asarray([other_vx], dtype=np.float32),
        other_vy=np.asarray([other_vy], dtype=np.float32),
        other_ax=zero,
        other_ay=zero,
        ego_length=4.8,
        ego_width=1.8,
        other_length=4.8,
        other_width=1.8,
        valid=np.ones(1, dtype=bool),
        options=SafetyEnvelopeRiskOptions(),
    )


def test_longitudinal_closing_creates_longitudinal_risk() -> None:
    score, components = _pair(other_x=18.0, other_y=0.0, other_vx=10.0, other_vy=0.0)
    index = SEI_COMPONENT_NAMES.index("sei_longitudinal_deficit")
    assert score[0] > 0.0
    assert components[0, index] > 0.0


def test_lateral_closing_creates_lateral_risk() -> None:
    score, components = _pair(other_x=0.0, other_y=4.0, other_vx=25.0, other_vy=-2.0)
    index = SEI_COMPONENT_NAMES.index("sei_lateral_deficit")
    assert score[0] > 0.0
    assert components[0, index] > 0.0


def test_larger_vehicle_dimensions_raise_intrusion() -> None:
    zero = np.zeros(1, dtype=np.float32)
    common = {
        "ego_x": zero,
        "ego_y": zero,
        "ego_vx": np.asarray([25.0], dtype=np.float32),
        "ego_vy": zero,
        "ego_ax": zero,
        "ego_ay": zero,
        "other_x": np.asarray([25.0], dtype=np.float32),
        "other_y": zero,
        "other_vx": np.asarray([25.0], dtype=np.float32),
        "other_vy": zero,
        "other_ax": zero,
        "other_ay": zero,
        "ego_length": 4.8,
        "ego_width": 1.8,
        "other_width": 1.8,
        "valid": np.ones(1, dtype=bool),
        "options": SafetyEnvelopeRiskOptions(),
    }
    car, _ = pairwise_safety_envelope_intrusion(**common, other_length=4.8)
    truck, _ = pairwise_safety_envelope_intrusion(**common, other_length=16.0)
    assert truck[0] > car[0]


def test_parallel_oriented_risk_is_exactly_the_frozen_formula() -> None:
    rng = np.random.default_rng(927)
    n = 320
    arrays = {name: rng.normal(size=n) for name in (
        "ego_x", "ego_y", "ego_vx", "ego_vy", "ego_ax", "ego_ay",
        "other_x", "other_y", "other_vx", "other_vy", "other_ax", "other_ay",
    )}
    options = replace(SafetyEnvelopeRiskOptions(), prediction_use_acceleration=True)
    sizes = {"ego_length": 4.6, "ego_width": 1.9, "other_length": 6.2, "other_width": 2.25}
    valid = rng.uniform(size=n) > .15
    args = dict(**arrays, **sizes, valid=valid, options=options)
    baseline = pairwise_safety_envelope_intrusion(**args)
    same = pairwise_safety_envelope_intrusion(**args, ego_yaw=np.zeros(n), other_yaw=np.zeros(n))
    for old, new in zip(baseline, same):
        np.testing.assert_array_equal(old, new)

    yaw = .81
    for actor in ("ego", "other"):
        for x, y in (("x", "y"), ("vx", "vy"), ("ax", "ay")):
            i, j = f"{actor}_{x}", f"{actor}_{y}"
            args[i], args[j] = np.cos(yaw) * args[i] - np.sin(yaw) * args[j], np.sin(yaw) * args[i] + np.cos(yaw) * args[j]
    turned = pairwise_safety_envelope_intrusion(**args, ego_yaw=yaw, other_yaw=yaw)
    for old, new in zip(baseline, turned):
        np.testing.assert_allclose(old, new, atol=1e-8)


def test_sat_tests_the_neighbor_axes_as_well_as_ego_axes() -> None:
    ego = np.array([0., 0., 0.])
    size = np.array([4., 2.])
    other = np.array([[3.6, 2.5, -.5], [2.6, 0., -.5]])
    gap = oriented_box_gap(ego, size, other, size)
    assert gap[0] > 0
    assert gap[1] < 0


# --- test_evt ---

def test_threshold_scan_keeps_unique_thresholds_and_corrected_scale() -> None:
    values = np.repeat(np.linspace(0.0, 1.0, 30), 4)
    rows = threshold_stability(
        values,
        min_exceedances=8,
        max_tail_fraction=0.8,
        max_threshold_candidates=60,
    )
    thresholds = [row["u"] for row in rows]
    assert len(thresholds) == len(set(thresholds))
    for row in rows:
        assert np.isclose(row["modified_scale"], row["beta"] - row["xi"] * row["u"])


# --- test_risk_construction ---

def test_recording_bootstrap_keeps_whole_recordings_and_multiplicity():
    frame = pd.DataFrame({"recording_id": [1, 1, 2], "event_risk": [0.1, 0.2, 0.9]})
    values = recording_bootstrap_values(frame, [2, 1, 1])
    np.testing.assert_array_equal(values, [0.9, 0.1, 0.2, 0.1, 0.2])


def test_ttc_ignores_adjacent_absent_and_nonclosing_actors():
    states = np.zeros((1, 2, 4, 6))
    states[..., 0, 2] = 20
    states[..., 1:, 0] = [14, 5, 8]
    states[..., 1:, 2] = [15, 0, 0]
    states[..., 2, 1] = 4
    valid = np.ones((1, 2, 4), bool)
    valid[..., 3] = False
    dimensions = np.tile([4.0, 2.0], (1, 4, 1))
    np.testing.assert_allclose(minimum_following_ttc(states, valid, dimensions), [2])
    states[..., 1, 2] = 25
    assert np.isinf(minimum_following_ttc(states, valid, dimensions)).all()


def test_ttc_excludes_times_with_missing_ego():
    states = np.zeros((1, 2, 2, 6))
    states[..., 0, 2] = 20
    states[..., 1, 2] = 10
    states[0, :, 1, 0] = [5, 24]
    valid = np.ones((1, 2, 2), bool)
    valid[0, 0, 0] = False
    dimensions = np.tile([4.0, 2.0], (1, 2, 1))
    np.testing.assert_allclose(minimum_following_ttc(states, valid, dimensions), [2])


def test_ranked_methods_cap_interaction_groups_and_distinguish_peak_exposure():
    frame = pd.DataFrame(
        {
            "event_id": ["a", "b", "c", "d"],
            "interaction_group": ["g", "g", "h", "i"],
            "event_risk": [0.6, 0.9, 0.8, 0.1],
            "peak_instant_risk": [0.55, 0.3, 0.4, 0.05],
            "minimum_ttc_s": [3.0, 4.0, 2.0, np.inf],
        }
    )
    assert ranked_representatives(frame, "peak", u=0.5).event_id.tolist() == [
        "a",
        "c",
        "d",
    ]
    assert ranked_representatives(frame, "envelope_evt", u=0.5).event_id.tolist() == [
        "b",
        "c",
    ]
    assert ranked_representatives(frame, "ttc", u=0.5).event_id.tolist() == [
        "c",
        "a",
        "d",
    ]
    for method in ("random", "ttc", "peak", "envelope_evt"):
        result = ranked_representatives(frame, method, u=0.5)
        assert result.interaction_group.is_unique
    left = ranked_representatives(frame, "random", u=0.5)
    right = ranked_representatives(frame.iloc[::-1], "random", u=0.5)
    assert left.event_id.tolist() == right.event_id.tolist()


# --- test_event_bank ---

def _segments() -> pd.DataFrame:
    rows = []
    for index in range(12):
        row = {
            "segment_id": f"e{index}",
            "recording_id": 1 + index // 6,
            "ego_id": 10 + index,
            "window_start_frame": index * 100,
            "window_end_frame": index * 100 + 149,
            "event_risk": index / 11.0,
            "num_untracked_candidates": 0,
            "max_untracked_pair_risk": 0.0,
            "untracked_risk_exceeds_tracked_peak": False,
        }
        row.update(dict.fromkeys(ACTOR_COLUMNS, -1))
        rows.append(row)
    # e0/e1 overlap and share two of three actors, so they form one group.
    rows[0]["same_front_id"] = 99
    rows[1]["same_rear_id"] = 99
    rows[0]["left_front_id"] = 98
    rows[1]["left_rear_id"] = 98
    rows[1]["window_start_frame"] = 50
    return pd.DataFrame(rows)


def test_event_bank_has_stable_identity_groups_and_equal_role_budgets() -> None:
    frame = _segments()
    splits = {f"e{i}": "train" if i < 6 else "test" for i in range(12)}
    result = build_testing_event_bank(
        frame,
        evt_threshold=0.5,
        exceedance_rate=1.0 / 3.0,
        split_by_event=splits,
        seed=7,
    )
    events = result.events.set_index("event_id")
    assert (
        events.loc["e0", "interaction_group"] == events.loc["e1", "interaction_group"]
    )
    assert (events["source_event_id"] == events.index).all()
    assert events.groupby("split")["empirical_selected"].sum().to_dict() == {
        "test": 2,
        "train": 2,
    }
    assert result.summary["events"] == 12


def test_event_bank_rejects_missing_split_assignment() -> None:
    try:
        build_testing_event_bank(
            _segments(),
            evt_threshold=0.5,
            exceedance_rate=0.2,
            split_by_event={"e0": "train"},
        )
    except ValueError as error:
        assert "split" in str(error)
    else:
        raise AssertionError("missing split assignment was accepted")


def test_event_export_keeps_all_tail_events_across_source_splits(tmp_path):
    result = build_testing_event_bank(
        _segments(),
        evt_threshold=0.25,
        exceedance_rate=1.0 / 3.0,
        split_by_event={f"e{i}": "train" if i < 6 else "test" for i in range(12)},
    )
    write_event_bank(result, tmp_path / "event_bank")
    exported = pd.read_csv(tmp_path / "manifests/evt_tail_all.csv")
    assert set(exported.event_id) == {f"e{i}" for i in range(3, 12)}
    assert set(exported.split) == {"train", "test"}
    assert list((tmp_path / "manifests").iterdir()) == [
        tmp_path / "manifests/evt_tail_all.csv"
    ]


def test_interaction_groups_do_not_merge_through_a_long_chain() -> None:
    frame = _segments().iloc[:3].copy()
    frame["recording_id"] = 1
    frame["window_start_frame"] = [0, 100, 200]
    frame["window_end_frame"] = [149, 249, 349]
    for name in ACTOR_COLUMNS:
        frame[name] = -1
    frame.loc[0, ["same_front_id", "left_front_id"]] = [90, 91]
    frame.loc[1, ["same_front_id", "left_front_id"]] = [90, 91]
    frame.loc[2, ["same_front_id", "left_front_id"]] = [90, 91]
    result = build_testing_event_bank(
        frame,
        evt_threshold=0.5,
        exceedance_rate=1.0 / 3.0,
        split_by_event={"e0": "train", "e1": "train", "e2": "train"},
        seed=7,
    )
    groups = result.events.set_index("event_id")["interaction_group"]
    assert groups["e0"] == groups["e1"]
    assert groups["e2"] != groups["e0"]


# --- test_natural_segments ---

def test_config_layout_keeps_data_paths() -> None:
    root = Path(__file__).resolve().parents[2]
    config_path = root / "process_dataset/highD/config.yaml"
    assert HIGHD_CLI_CONFIG == config_path

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert (config_path.parent / config["paths"]["raw_dir"]).resolve() == (
        root / "natural_dataset/highD/data"
    )
    assert (config_path.parent / config["paths"]["output_dir"]).resolve() == (
        root / "results/evt/highD"
    )
    assert (
        HIGHD_CLI_CONFIG.parent / config["paths"]["highd_preprocessing_config"]
    ).resolve() == config_path
    cache_dir = HIGHD_CLI_CONFIG.parent / config["paths"]["sequence_cache_dir"]
    assert cache_dir.resolve() == root / (
        "natural_dataset/highD/prepared"
    )


def _vehicle(vehicle_id: int, lane: np.ndarray, x: float) -> dict:
    frames = np.arange(150, dtype=np.int64)
    return {
        "id": vehicle_id,
        "frames": frames,
        "initial": 0,
        "final": 149,
        "continuous": True,
        "frame_to_pos": None,
        "x": np.full(150, x, dtype=np.float32),
        "lane": lane.astype(np.int16),
        "vy_left": np.zeros(150, dtype=np.float32),
        "abnormal": np.zeros(150, dtype=bool),
        "class": "Car",
    }


def _audit(crossing: int, *, source_lane: int = 2) -> dict:
    ego_lane = np.full(150, 3, dtype=np.int16)
    target_lane = np.full(150, source_lane, dtype=np.int16)
    target_lane[crossing:] = 3
    vehicles = {
        0: _vehicle(0, ego_lane, 0.0),
        1: _vehicle(1, target_lane, 20.0),
    }
    frame_index = {frame: np.asarray((0, 1), dtype=np.int64) for frame in range(150)}
    lane_info = {
        "lanes": {
            1: {"direction": 1},
            2: {"direction": 1},
            3: {"direction": 1},
        },
        "direction_1_lanes": [1, 2, 3],
        "direction_2_lanes": [],
    }
    return _audit_lateral_events(
        ego_id=0,
        vehicle_ids=[0, 1],
        start_frame=0,
        options=NaturalSegmentOptions(),
        vehicles=vehicles,
        frame_index=frame_index,
        lane_info=lane_info,
    )


def test_complete_lane_change_is_labeled_as_strict_cutin() -> None:
    audit = _audit(50)
    assert audit["complete"]
    assert audit["num_lane_changes"] == 1
    assert audit["num_strict_cutins"] == 1
    assert audit["primary_cutin_cross_frame"] == 50


def test_lane_change_without_two_seconds_post_context_is_rejected() -> None:
    audit = _audit(120)
    assert not audit["complete"]
    assert audit["reject_reason"] == "insufficient_post_cross_context"


def test_non_adjacent_lane_change_is_rejected() -> None:
    audit = _audit(50, source_lane=1)
    assert not audit["complete"]
    assert audit["reject_reason"] == "non_adjacent_lane_change"


def test_downstream_contract_rejects_legacy_segments() -> None:
    with pytest.raises(RuntimeError, match="predates lateral-event"):
        validate_lateral_integrity(
            pd.DataFrame({"segment_id": ["old"]}),
            source="legacy.csv",
        )
    validate_lateral_integrity(
        pd.DataFrame({"lateral_event_complete": [1, 1]}),
        source="current.csv",
    )


def test_untracked_risk_ignores_abnormal_frames_in_complete_tracks() -> None:
    vehicles = {
        0: _vehicle(0, np.full(150, 3), 0.0),
        1: _vehicle(1, np.full(150, 3), 12.0),
    }
    for vehicle_id, vehicle in vehicles.items():
        vehicle.update(
            y_left=np.zeros(150, dtype=np.float32),
            vx=np.full(150, 25.0 - vehicle_id, dtype=np.float32),
            ax=np.zeros(150, dtype=np.float32),
            ay_left=np.zeros(150, dtype=np.float32),
            length=4.7,
            lat_width=1.9,
        )
    kwargs = {
        "ego_id": 0,
        "anchor_frame": 0,
        "vehicles": vehicles,
        "options": NaturalSegmentOptions(),
        "tracked_peak_pair_risk": 0.0,
        "candidate_ids": [1],
    }
    reference = compute_untracked_audit(**kwargs)
    vehicles[1]["abnormal"][10:20] = True
    vehicles[1]["x"][10:20] = 0.0
    result = compute_untracked_audit(**kwargs)
    assert result["max_untracked_pair_risk"] > 0.0
    assert result["max_untracked_pair_risk"] == reference["max_untracked_pair_risk"]
    assert result["max_untracked_neighbor_id"] == 1
    assert result["max_untracked_risk_frame"] not in range(10, 20)


# --- test_lanelet_graph ---

def test_parallel_straight_frenet_has_exact_endpoint_extension():
    route = Route(np.array([[10., 5.], [20., 5.], [30., 5.]]), (1,), (20.,))
    coordinates = np.array([[-4., 2., .15], [6., -1., -.10], [23., 1., -.2]])
    poses = route.from_frenet(*coordinates.T)
    np.testing.assert_allclose(poses[:, :2], coordinates[:, :2] + [10., 5.])
    np.testing.assert_allclose(route.to_frenet(poses), coordinates)


def test_inD_construction_switch_and_map_priority_rules():
    normal = recording_map("inD", 1, 10)
    construction = recording_map("inD", 1, 11)
    assert construction == recording_map("inD", 1, 17)
    assert normal == recording_map("inD", 1, 7)
    assert normal.path != construction.path
    specs = [normal, construction, recording_map("inD", 2, 19), recording_map("inD", 3, 30),
             recording_map("inD", 4, 4)]
    graphs = [load_graph(spec) for spec in specs]
    assert [len(graph.priorities) for graph in graphs] == [8, 8, 10, 5, 3]
    assert all(graph.priority_pairs for graph in graphs)
    assert "bus_lane" in graphs[-1].excluded.values()


def test_exiD_shoulder_excluded_from_vehicle_corridor():
    graph = load_graph(recording_map("exiD", 0, 5))
    assert "emergency_lane" in graph.excluded.values()
    assert set(graph.lanes).isdisjoint(graph.excluded)
    assert any(lane.role == "onramp" for lane in graph.lanes.values())
    a, b = next(iter(graph.graph.edges))
    path = graph.route((a, b))
    assert path.s[-1] > graph.lanes[a].path.s[-1]
    assert graph.on_road(path.from_frenet(path.s[-1] / 2), [4., 1.5])


def test_revised_bendplatz_seams_keep_outer_edges_and_islands():
    spec = recording_map("inD", 1, 11)
    original = load_graph(spec)
    revised = load_graph(replace(spec, revised_geometry=True))
    assert len(revised.filled_seams) == 3
    np.testing.assert_allclose(sorted(hole.area for hole in revised.filled_seams), [.61517, 1.02486, 1.48096], atol=1e-5)
    assert revised.drivable.envelope.equals(original.drivable.envelope)
    assert shapely.symmetric_difference(revised.drivable, original.drivable).equals(shapely.union_all(revised.filled_seams))
    assert revised.excluded == original.excluded


def test_recording_splits_keep_exact_evt_test(tmp_path):
    for dataset, counts in {"exiD": (64, 14, 15), "inD": (21, 6, 6)}.items():
        source = PROJECT_ROOT / "results/evt" / dataset / "recording_protocol.json"
        expected = json.loads(source.read_text())["recordings"]
        result = freeze(dataset, tmp_path / f"{dataset}.json")
        rows = result["recordings"]
        assert set(rows) == set(expected)
        assert {key for key, row in rows.items() if row["split"] == "test"} == {
            key for key, row in expected.items() if row["split"] == "test"}
        assert Counter(row["split"] for row in rows.values()) == dict(zip(("train", "val", "test"), counts))


# --- test_round_risk_comparison ---

def test_ttc_enforces_longitudinal_following_and_independent_oblique_contact():
    size = np.array([4., 2.])
    ego = np.tile([0., 0., 0., 5., 0.], (3, 1))
    other = np.array([[6., 0., 0., 3., 0.], [3., 0., np.pi / 2, 0., 3.],
                      [6., 0., np.pi, -3., 0.]])
    ttc, _, gap, close, sustained, oblique, _ = pair_endpoints(ego, other, size, size)
    assert ttc == 1.
    assert np.isclose(gap, 0.)
    assert close.all()
    assert sustained == 3
    assert oblique == 1


def test_close_exposure_keeps_disconnected_runs_separate():
    size = np.array([4., 2.])
    ego = np.zeros((5, 5))
    other = ego.copy()
    other[:, 0] = [4., 8., 6., 4., 8.]
    ttc, _, _, close, sustained, oblique, _ = pair_endpoints(ego, other, size, size)
    assert np.isinf(ttc)
    assert close.sum() == 3
    assert sustained == 2
    assert oblique == 0


def test_exact_clearance_refines_diagonal_gaps_and_preserves_continuity():
    size = np.array([2., 2.])
    ego = np.zeros((13, 3))
    other = np.tile([3.5, 3.5, np.pi / 2], (13, 1))
    # Both separating axes give 1.5 m, but the polygon distance exceeds 2 m.
    assert not exact_close_labels(ego, other, size, size).any()

    other[:, :2] = [3.2, 3.2]
    np.testing.assert_array_equal(exact_close_labels(ego, other, size, size),
                                  [[False, False], [False, False], [True, True]])
    other[6, 0] = 4.5
    np.testing.assert_array_equal(exact_close_labels(ego, other, size, size),
                                  [[False, False], [False, False], [True, False]])


def test_matched_budget_and_stable_ties_use_identical_candidates_for_each_ranker():
    events = pd.DataFrame({"event_id": ["c", "b", "a", "d"], "recording_id": [2, 1, 1, 2],
                           "split": ["test", "train", "train", "test"], "maneuver": "entry",
                           "minimum_ttc_s": np.inf, "minimum_center_distance_m": 2.,
                           "envelope_peak": .1, "event_risk": .2, "minimum_rotated_gap_m": 1.,
                           "close_exposure_s": .4, "longest_pair_close_s": .3, "oblique_close_frames": 1})
    _, result, _, selected, recordings = compare(events, .5)
    for scope, expected in [("population", {"a", "b"}), ("heldout", {"c"})]:
        rows = result.query("scope == @scope and maneuver == 'all'")
        assert len(rows) == 5
        assert rows.budget.eq(len(expected)).all()
        for method in set(rows.method) - {"random"}:
            assert set(selected.query("scope == @scope and maneuver == 'all' and method == @method").event_id) == expected
    assert recordings.query("scope == 'heldout' and maneuver == 'all'").selected.eq(1).all()


# --- test_cross_dataset_paths ---

def test_domain_evt_configs_match_published_recordings():
    for domain in ("exiD", "inD"):
        cfg = load_config(PROJECT_ROOT / "process_dataset/exid_ind/configs.yaml")[domain]
        protocol = json.loads((PROJECT_ROOT / "results/evt" / domain / "recording_protocol.json").read_text())
        assert cfg["recordings"] == len(protocol["recordings"])
        assert cfg["context_radius_m"] == protocol["context_radius_m"]


def test_world_directory_rejects_traversal(monkeypatch):
    monkeypatch.setenv("FITWMAMS_EXID_RUN", "../bad")
    with pytest.raises(ValueError, match="single experiment directory name"):
        world_directory("exiD")


def test_shared_geometry_wrap_and_corners():
    wrapped = wrap(np.array([-np.pi - 0.5, 0.0, np.pi + 0.5]))
    np.testing.assert_allclose(wrapped, [np.pi - 0.5, 0.0, -np.pi + 0.5])
    box = corners(np.array([1.0, 2.0, 0.0]), np.array([4.0, 2.0]))
    np.testing.assert_allclose(box, [[3.0, 3.0], [-1.0, 3.0], [-1.0, 1.0], [3.0, 1.0]])


def test_evt_names_isolate_inputs_and_compiled_results(monkeypatch):
    from tools.dataset_paths import evt_calibration_path, evt_directory

    for key in ("EXID", "ROUND", "IND"):
        monkeypatch.delenv(f"FITWMAMS_{key}_RUN", raising=False)
    assert evt_calibration_path() == EVT_CALIBRATION
    assert evt_directory("rounD") == PROJECT_ROOT / "results/evt/rounD"
    monkeypatch.setenv("FITWMAMS_EXID_RUN", "pilot")
    exid_only = evt_calibration_path()
    assert exid_only.parent == EVT_COMPARISON / "runs/exiD=pilot/rounD=/inD="
    assert evt_directory("exiD") == PROJECT_ROOT / "results/evt/exiD/runs/pilot"
    assert evt_directory("inD") == PROJECT_ROOT / "results/evt/inD"
    monkeypatch.setenv("FITWMAMS_IND_RUN", "pilot")
    assert evt_calibration_path() != exid_only
    assert evt_directory("inD") == PROJECT_ROOT / "results/evt/inD/runs/pilot"


def test_pot_folds_isolate_recordings_even_with_multiple_maneuvers():
    train = pd.DataFrame({"recording_id": np.repeat(np.arange(12), 2), "site_id": [1, 2] * 12, "split": "train"})
    heldout = []
    for fit, valid in refit_evt.grouped_folds(train):
        assert set(fit.recording_id).isdisjoint(valid.recording_id)
        heldout.extend(valid.recording_id.unique())
    assert sorted(heldout) == list(range(12))
    with pytest.raises(ValueError, match="Test"):
        list(refit_evt.grouped_folds(train.assign(split="test")))


def test_pot_pinball_and_exceedances_use_strict_greater_than():
    data = pd.DataFrame({"recording_id": 4, "site_id": [1, 1, 2, 2], "event_risk": [0., 1., 2., 3.]})
    model = (np.ones(5), {2: np.full(5, 2.)})
    n, hits, loss = refit_evt.aggregate(refit_evt.evaluate(data, model))
    np.testing.assert_array_equal(n, [4])
    np.testing.assert_array_equal(hits, np.ones((1, 5)))
    np.testing.assert_allclose(loss[0], 1 / refit_evt.LEVELS)


def test_population_rule_rejects_loss_or_calibration_regression():
    options = pd.DataFrame(
        [
            ("gpd", 0.03, 1.0, 0.60, 0.22),
            ("exponential", 0.05, 0.0, 0.71, 0.18),
            ("gpd", 0.04, 1.0, 0.62, 0.16),
        ],
        columns=["family", "tail_fraction", "site_weight", "validation_loss", "validation_mae_pp"],
    )
    for domain, family in [("exiD", "gpd"), ("rounD", "stability")]:
        ranked = refit_evt.operating_rule(domain, options, (0.70, 0.20))
        chosen = ranked[ranked.selected]
        assert len(chosen) == 1 and chosen.iloc[0].family == family
        assert chosen.iloc[0].validation_mae_pp <= 0.20
        assert chosen.iloc[0].validation_loss <= 0.70


def test_population_cutoffs_match_selected_rule_and_account_for_all_windows():
    table = pd.read_csv(refit_evt.DEST / "selection.csv").set_index("dataset", verify_integrity=True)
    assert set(table.index) == set(refit_evt.DOMAINS)
    for domain, row in table.iterrows():
        assert row.cv_loss <= row.original_cv_loss and row.cv_mae_pp <= row.original_cv_mae_pp
        assert row.old_hits + row.entered - row.left == row.hits
        levels = refit_evt.challenge_levels(domain)
        assert -1 in levels and all(v > 0 for v in levels.values())
        assert (len(levels) > 1) == (row.site_weight > 0)
