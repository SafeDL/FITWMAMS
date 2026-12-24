"""rounD interaction handover, qualification, published sources, and evidence tests."""


import json
from types import SimpleNamespace

import numpy as np
import pytest
from highway_env.utils import are_polygons_intersecting

from hierarchical_world_model.rounD import world_evaluation as world
from hierarchical_world_model.rounD.causal_response_validation import (
    CausalResponseWorld,
)
from hierarchical_world_model.rounD.fixed_interaction_evaluation import write_batch
from hierarchical_world_model.rounD.interaction_evaluation import (
    known_context,
    presence_collision,
)
from hierarchical_world_model.rounD.interaction_handover import (
    InteractionRule,
    InteractionWorld,
    encounter_roles,
    forecast_after_action,
    response_support,
)
from hierarchical_world_model.rounD.interaction_support import MechanismSupportedWorld
from hierarchical_world_model.rounD.qualification import (
    certified_early_collision,
    early_focal_support,
    qualify,
    swept_pair_gap,
)
from hierarchical_world_model.rounD.world import DT, Control, World, tangent
from normalizing_flow.rounD.conditions import DIM, Scene
from process_dataset.rounD.config import N
from process_dataset.rounD.road import Route
from process_dataset.shared.geometry import corners

# --- test_round_interaction_handover ---

def test_role_requires_a_real_leading_or_shared_merge_relation():
    path = Route(np.array([[0., 0.], [100., 0.]]), [7], [100.])
    other_path = Route(np.array([[0., 5.], [100., 5.]]), [8], [100.])
    scene = SimpleNamespace(paths=[path, path], graph=SimpleNamespace(circulating=()),
                            size=np.array([[4., 2.], [4., 2.]]))
    values = np.array([[15., 0., 0., 5., 0., 0.], [10., 0., 0., 6., 0., 0.]])
    assert encounter_roles(scene, values, 1) == "following"
    scene.paths[1] = other_path
    values[1, 1] = 5.
    assert encounter_roles(scene, values, 1) is None


def test_paired_action_evidence_counts_one_whole_error_draw_once():
    ego = np.zeros((16, 9, 3))
    keep = np.zeros_like(ego)
    keep[:, :, 0] = 8.
    keep[2, 3:6, 0] = 1.
    change = keep.copy()
    change[2, 3:6, 0] = 8.
    change[5, 4, 0] = 2.
    assert response_support(ego, [4., 2.], keep, change, [4., 2.]) == (1, 1)


def test_prospective_braking_cannot_move_a_stopped_npc_backwards():
    path = Route(np.array([[0., 0.], [100., 0.]]), [7], [100.])
    pose = forecast_after_action(path, np.array([15., 0., 0., .1, 0., 0.]), -7.)
    assert pose[0, 0] == 15.
    assert (np.diff(pose[:, 0]) >= 0.).all()
    assert pose[-1, 0] < 15.01


def test_deferred_trigger_leaves_actor_eligible_for_next_decision(monkeypatch):
    world = object.__new__(InteractionWorld)
    world.scene = object()
    world.rule = InteractionRule(False)
    world.takeovers, world.deferred = [], []
    world.first_conflict_frame = -1
    world.switched = np.zeros(2, bool)

    def fake_step(self, values, external):
        self.switched[1] = True
        self.first_conflict_frame = 20
        self.takeovers.append({"slot": 1, "frame": 20, "support": 1 / 16})

    monkeypatch.setattr(World, "check_takeover", fake_step)
    monkeypatch.setattr("hierarchical_world_model.rounD.interaction_handover.encounter_roles", lambda *_: None)
    world.check_takeover(None, True)
    assert not world.switched[1] and world.first_conflict_frame == -1 and not world.takeovers
    assert world.deferred[0]["support"] == 1 / 16

    monkeypatch.setattr("hierarchical_world_model.rounD.interaction_handover.encounter_roles", lambda *_: "following")
    world.check_takeover(None, True)
    assert world.switched[1] and world.first_conflict_frame == 20
    assert world.takeovers[0]["support"] == 1 / 16


def test_regression_batches_preserve_missing_observations_for_resume(tmp_path):
    path = tmp_path / "batch.json"
    facts, trials = write_batch(path, "configuration", [([{"ade": np.nan}], [{"trigger": np.int64(5)}])])
    assert json.loads(path.read_text()) == {
        "facts": [{"ade": None}], "freeze_sha256": "configuration", "trials": [{"trigger": 5}],
    }
    assert facts[0]["ade"] is None and trials[0]["trigger"] == 5


def test_role_support_retains_one_paired_draw_for_the_correct_interaction(monkeypatch):
    world = object.__new__(MechanismSupportedWorld)
    world.support = "role_support"
    world.takeovers, world.deferred = [], []
    world.first_conflict_frame = -1
    world.switched = np.zeros(3, bool)

    def candidates(self, values, external):
        self.first_conflict_frame = 20
        self.switched[1:] = True
        self.takeovers.extend([
            {"slot": 1, "frame": 20, "relational_role": "following", "following_support": 0., "merge_support": 1 / 16},
            {"slot": 2, "frame": 20, "relational_role": "following", "following_support": 1 / 16, "merge_support": 0.},
        ])

    monkeypatch.setattr(InteractionWorld, "check_takeover", candidates)
    world.check_takeover(None, True)

    assert world.first_conflict_frame == 20
    np.testing.assert_array_equal(world.switched, [False, False, True])
    assert world.deferred[0]["slot"] == 1
    assert world.takeovers[0]["following_support"] == 1 / 16


def test_ego_attribution_compares_bounded_actions_without_mutating_visibility(monkeypatch):
    world = object.__new__(CausalResponseWorld)
    world.assets = SimpleNamespace(control=Control(), npc=object())
    world.frame = 0
    world.present = np.array([[True, True]])
    world.scene, world.vehicles = object(), []
    states = np.zeros((2, 6))
    states[:, 3] = 3.

    def response(*args):
        return (-4. if args[-1][0] else 2.), 0.

    monkeypatch.setattr("hierarchical_world_model.rounD.causal_response_validation.autonomous", response)
    assert world.ego_changes_response(states, 1)
    assert world.present[0, 0]

    def both_brake_beyond_limit(*args):
        return (-13. if args[-1][0] else -12.), 0.

    monkeypatch.setattr("hierarchical_world_model.rounD.causal_response_validation.autonomous", both_brake_beyond_limit)
    assert not world.ego_changes_response(states, 1)


# --- test_round_qualification ---

class RoadFixture:
    def __init__(self):
        self.paths = {i: Route(np.array([[0., y], [50., y], [100., y]]), [i], [100.])
                      for i, y in enumerate((0., 4.))}

    def route(self, ids):
        return self.paths[ids[0]]

    def on_road(self, pose, size):
        points = corners(pose, size)
        return ((points[..., 0] >= 0.) & (points[..., 0] <= 100.) &
                (points[..., 1] >= -3.) & (points[..., 1] <= 8.)).all(axis=-1)


def test_prediction_matches_backend_even_for_stationary_rotated_vehicles():
    rng = np.random.default_rng(20260926)
    a = np.column_stack((np.zeros((25, 2)), rng.uniform(-.5, .5, 25)))
    b = np.column_stack((rng.uniform(-4., 4., (25, 2)), rng.uniform(-2., 2., 25)))
    sa = np.zeros(len(a))
    sb = rng.uniform(2., 12., len(b))
    size_a = np.broadcast_to([4.1, 1.8], (len(a), 2))
    size_b = np.broadcast_to([4.7, 1.9], (len(b), 2))
    polygons_a, polygons_b = corners(a, size_a), corners(b, size_b)
    expected = [are_polygons_intersecting(np.r_[p, p[:1]], np.r_[q, q[:1]],
                                          DT * v * tangent(ya), DT * w * tangent(yb))[1]
                for p, q, v, w, ya, yb in zip(polygons_a, polygons_b, sa, sb, a[:, 2], b[:, 2], strict=True)]
    np.testing.assert_array_equal(swept_pair_gap(a, size_a, sa, b, size_b, sb) <= 0., expected)


def test_qualification_does_not_consult_future_focal_reference():
    graph = RoadFixture()
    values = np.zeros((2, DIM), np.float32)
    values[:, :6] = [[.15, 0., 0., 5., 4., 2.], [.20, 0., 0., 5., 4., 2.]]
    scene = Scene(((0,), (1,)), np.array([0, 1]), values, graph, np.array([[0, N - 1]] * 2))
    t = np.arange(N) * DT
    ref = np.zeros((2, N, 6))
    ref[:, :, 0] = np.array([15., 20.])[:, None] + 5. * t
    ref[1, :, 1] = 4.
    ref[:, :, 3] = 5.
    ref[:, :, 4] = ref[:, :, 0]
    control = Control()
    before = qualify(scene, ref, control, diagnostics=True)
    ref[0, 25:] = ref[1, 25:]
    after = qualify(scene, ref, control, diagnostics=True)
    assert before == after
    assert after["qualified"] and after["physical_steps"] == N - 1


def test_first_step_certificate_requires_overlap_for_all_controls():
    graph = RoadFixture()
    values = np.zeros((2, DIM), np.float32)
    values[:, :6] = [[.15, 0., 0., 2., 4., 2.], [.20, 0., 0., 0., 4., 2.]]
    scene = Scene(((0,), (1,)), np.array([0, 1]), values, graph, np.array([[0, N - 1]] * 2))
    trace = np.zeros((6, 2, 6))
    present = np.ones((6, 2), bool)
    trace[0, 1, :3] = [20., 0., 0.]
    trace[1:, 1, :3] = [16., 0., 0.]
    assert certified_early_collision(scene, trace, present, Control(), 5) == 1
    assert not early_focal_support(scene, trace, present, Control(), 5)["first_window_feasible"]
    trace[1:, 1, 1] = 5.
    assert certified_early_collision(scene, trace, present, Control(), 5) is None


# --- test_round_published_sources ---

def test_checked_in_world_matches_its_frozen_inputs():
    data, _ = world.verify_frozen()
    assert set(world.WORLD_SOURCES) - {"tools/dataset_paths.py"} <= set(data["world_sources"])


def test_named_run_verifies_sources_from_the_project_root(tmp_path, monkeypatch):
    name = "process_dataset/rounD/road.py"
    road = tmp_path / name
    road.parent.mkdir(parents=True)
    road.write_text("selected map reader")
    artifact = tmp_path / "results/rounD/runs/trial/world_assets/npc.npz"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"original-npc-fit")
    run = artifact.parent
    (run / "frozen.json").write_text(json.dumps({
        "world_sources": {name: world.file_hash(road)},
        "artifact_sha256": {str(artifact): world.file_hash(artifact)},
        "control": {}, "deviation_thresholds": [1., 2.],
    }))
    monkeypatch.setattr(world, "DIRECTORY", run)
    monkeypatch.setattr(world, "ROOT", tmp_path)
    monkeypatch.setattr(world, "assets", lambda control, thresholds: thresholds)
    assert world.verify_frozen()[1] == [1., 2.]
    artifact.write_bytes(b"modified-npc-fit")
    with pytest.raises(ValueError, match="Frozen world dependency changed"):
        world.verify_frozen()


# --- test_round_interaction_evidence ---

def test_unobserved_late_actor_is_not_classified_as_no_neighbor():
    path = Route(np.array([[0., 0.], [100., 0.]]), [7], [100.])
    graph = SimpleNamespace(circulating=(), classify=lambda _lane: 1)
    scene = SimpleNamespace(graph=graph, paths=[path, path], size=np.array([[4., 2.], [4., 2.]]),
                            activity=np.array([[0, 149], [20, 149]]))
    trace = np.array([[[20., 0., 0., 5., 0., 0.], [30., 0., 0., 4., 0., 0.]]])
    missing = known_context(SimpleNamespace(omitted_context=0, topology=1), scene, trace,
                            np.array([[True, False]]), 0)
    assert missing["context"] == "omitted_or_not_entered"
    assert not missing["observed_front"]
    visible = known_context(SimpleNamespace(omitted_context=0, topology=1), scene, trace,
                            np.array([[True, True]]), 0)
    assert visible["context"] == "front_only"
    assert visible["observed_front"]


def test_log_contact_is_restricted_to_co_observed_actors():
    trace = np.zeros((2, 2, 6))
    sizes = np.array([[4., 2.], [4., 2.]])
    visible = np.array([[True, False], [True, True]])
    np.testing.assert_array_equal(presence_collision(trace, visible, sizes), [[False, False], [False, True]])
