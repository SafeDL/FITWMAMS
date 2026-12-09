"""Actual highway backend history restoration and bounded suffix correction."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from ads.common.environment import PolicyEnvironment
from ads.common.instances import file_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.world import FrozenWorldFactory
from ads.diffusion_planner.reached_states import (
    ReachedCalls,
    ReachedSamples,
    capture,
    correct,
    query_frame,
    restore,
)


class ConstantSpeedPlanner:
    device = 'cpu'

    def __init__(self, speed):
        self.speed = speed
        self.calls = 0

    def reset(self, context):
        self.random_context, self.decision = context, 0

    def predict(self, observation):
        self.calls += 1
        self.decision += 1
        trajectory = np.zeros((80, 3), np.float32)
        trajectory[:, 0] = np.arange(1, 81) * .1 * self.speed
        return trajectory, None


def test_fixed_single_query_does_not_move_until_a_solution_is_found():
    assert query_frame(range(0, 150, 5), 99) == 70
    assert query_frame(range(0, 150, 5), 30) == 5
    assert query_frame(range(0, 150, 5), 29) is None


def test_highway_snapshot_restores_history_controller_and_next_physical_states(instance):
    torch.set_num_threads(1)
    factory = FrozenWorldFactory(device='cpu')
    env = PolicyEnvironment('diffusion_planner', [instance], factory,
                            purpose='repair', random_events=False)
    obs, _ = env.reset()
    planner = ConstantSpeedPlanner(20)
    planner.reset(PolicyRandomContext('diffusion_planner', 20260926, 'search', instance.instance_hash))
    for _ in range(6):
        obs, _, _, _, _ = env.step(planner.predict(obs)[0])
    snapshot = capture(env, planner)
    saved_obs = deepcopy(obs)
    expected_decision = planner.decision
    obs, _, _, _, _ = env.step(planner.predict(obs)[0])
    expected_states = np.asarray(env.physics_states).copy()
    expected_controls = np.asarray(env.physics_controls).copy()
    restored = restore(env, snapshot, planner)
    assert planner.decision == expected_decision
    for key in saved_obs['features']:
        np.testing.assert_array_equal(saved_obs['features'][key], restored['features'][key])
    np.testing.assert_array_equal(saved_obs['history'], restored['history'])
    env.step(planner.predict(restored)[0])
    np.testing.assert_array_equal(env.physics_states, expected_states)
    np.testing.assert_array_equal(env.physics_controls, expected_controls)


def test_reached_query_combines_solver_tracker_cost_and_resumes_without_policy_calls(
    instance, evt, tmp_path
):
    torch.set_num_threads(1)
    factory = FrozenWorldFactory(device='cpu')
    planner = ConstantSpeedPlanner(45)
    kwargs = {'policy_sha256': 'scripted-test-policy', 'protocol_sha256': 'component-test', 'cap': 128}
    report = correct(instance, planner, factory, evt, tmp_path, **kwargs)
    assert report['learner_execution']['safety_failure']
    assert report['query_frame'] is not None
    assert report['resources']['used']['ads_executions'] == 2
    assert report['resources']['used']['verification_executions'] <= 128
    assert report['qualified_new_suffix']
    assert report['tensors']['anchors'] > 0
    calls = planner.calls
    resumed = correct(instance, planner, factory, evt, tmp_path, **kwargs)
    assert resumed == report and planner.calls == calls


def test_validation_sources_never_enter_reached_state_learning(instance, evt, tmp_path):
    with pytest.raises(ValueError, match='protected'):
        correct(instance, ConstantSpeedPlanner(20), FrozenWorldFactory(), evt, tmp_path,
                policy_sha256='test', protocol_sha256='test',
                protected_roots=[instance.root_sample_id])


def test_settled_prefix_calls_resume_without_repeating_the_learner_rollout(
    instance, evt, tmp_path, monkeypatch
):
    torch.set_num_threads(1)
    factory = FrozenWorldFactory(device='cpu')
    planner = ConstantSpeedPlanner(45)
    original_call = ReachedCalls.call

    def interrupt_before_call(self, *args, **kwargs):
        if self.cursor == 5:
            raise RuntimeError('test interruption at a settled call boundary')
        return original_call(self, *args, **kwargs)

    kwargs = {'policy_sha256': 'scripted-test-policy', 'protocol_sha256': 'component-test', 'cap': 128}
    monkeypatch.setattr(ReachedCalls, 'call', interrupt_before_call)
    with pytest.raises(RuntimeError, match='settled call boundary'):
        correct(instance, planner, factory, evt, tmp_path, **kwargs)
    previous = planner.calls
    monkeypatch.setattr(ReachedCalls, 'call', original_call)
    report = correct(instance, planner, factory, evt, tmp_path, **kwargs)
    assert report['qualified_new_suffix']
    assert planner.calls == previous
    assert report['resources']['used']['ads_executions'] == 2


def test_tracker_failure_or_missing_budget_never_produces_training_labels(instance, evt, tmp_path):
    torch.set_num_threads(1)
    report = correct(instance, ConstantSpeedPlanner(45), FrozenWorldFactory(), evt, tmp_path,
                     policy_sha256='test', protocol_sha256='test', cap=2)
    assert not report['qualified_new_suffix']
    assert report['resources']['used']['verification_executions'] == 2
    assert 'tensors' not in report


def test_suffix_anchors_are_deduplicated_and_validation_connections_are_quarantined(
    instance, evt, tmp_path
):
    torch.set_num_threads(1)
    query = tmp_path / 'query'
    report = correct(instance, ConstantSpeedPlanner(45), FrozenWorldFactory(), evt, query,
                     policy_sha256='test', protocol_sha256='test', cap=128)
    path = tmp_path / 'instance.npz'
    instance.save(path)
    entry = {'instance_path': str(path), 'instance_sha256': file_hash(path),
             'report_path': str(query / 'report.json'), 'report_sha256': file_hash(query / 'report.json')}
    key = report['anchor_exact'][0]
    samples = ReachedSamples([entry, entry], existing_anchors=[key])
    assert len(samples) == len(report['anchor_exact']) - 1
    assert all(row['anchor_exact'] != key for row in samples.metadata)
    assert samples[0]['future_valid'][0].any()
    excluded = ReachedSamples([entry], validation_anchors=[key])
    assert not len(excluded) and len(excluded.quarantined) == 1
