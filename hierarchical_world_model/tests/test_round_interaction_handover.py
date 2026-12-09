import json
from types import SimpleNamespace

import numpy as np

from hierarchical_world_model.rounD.causal_response_validation import CausalResponseWorld
from hierarchical_world_model.rounD.fixed_interaction_evaluation import write_batch
from hierarchical_world_model.rounD.interaction_handover import (
    InteractionRule, InteractionWorld, encounter_roles, forecast_after_action, response_support,
)
from hierarchical_world_model.rounD.interaction_support import MechanismSupportedWorld
from hierarchical_world_model.rounD.world import Control, World
from process_dataset.rounD.road import Route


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
