"""One bounded correction query at a state reached by the trained planner."""

import fcntl
import json
import time
from collections import Counter, OrderedDict
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ads.common.environment import PolicyEnvironment
from ads.common.evaluation import EpisodeResult, summarise_trace
from ads.common.expert import Candidate, CandidateController, TeacherExecution
from ads.common.instances import GeneratedInstance, file_hash
from ads.common.nuplan.teacher import demonstration
from ads.common.randomness import PolicyRandomContext
from ads.common.reporting import write_json
from ads.common.witness import WitnessTrace, _finish, solve
from ads.diffusion_planner.label_tracking import LabelTracker
from ads.failure_search.paired_audit import audit_resource_calls
from ads.failure_search.paired_materials import check_purpose, read_json, tensor_samples
from ads.failure_search.paired_runtime import MeteredCalls, resource_header, save_trace
from ads.failure_search.paired_state import ResourceCaps, ResourceLedger
from ads.failure_search.paired_supervision import (
    SupervisionRules,
    anchor_keys,
    save_tensors,
)

SNAPSHOT_FIELDS = (
    'controller', 'decision_count', '_last_ego_action', '_next_event',
    '_npc_response_mode_counts', '_npc_action_delta_sum', '_npc_action_delta_count',
    'physics_states', 'physics_controls', 'physics_diagnostics',
    'previous_native_action', 'initial_failure', 'initial_info',
)


def capture(env, policy=None):
    snapshot = {
        'event_id': env.event.event_id, 'algorithm': env.algorithm,
        'world': env.world.snapshot(),
        'runtime': {name: deepcopy(getattr(env, name)) for name in SNAPSHOT_FIELDS},
        'environment_rng': deepcopy(env._rng.bit_generator.state),
    }
    if policy is not None:
        snapshot['policy'] = {'random_context': policy.random_context,
                              'decision': policy.decision}
    return snapshot


def restore(env, snapshot, policy=None):
    if (env.event.event_id != snapshot['event_id']
            or env.algorithm != snapshot['algorithm']):
        raise ValueError('reached-state snapshot belongs to another instance')
    env.world.restore(snapshot['world'])
    for name, value in snapshot['runtime'].items():
        setattr(env, name, deepcopy(value))
    env._rng.bit_generator.state = deepcopy(snapshot['environment_rng'])
    if policy is not None:
        policy.random_context = snapshot['policy']['random_context']
        policy.decision = snapshot['policy']['decision']
    return env._observation()


def query_frame(available_frames, terminal_frame):
    eligible = [frame for frame in available_frames if 5 <= frame <= terminal_frame - 25]
    return max(eligible) if eligible else None


def _load_trace(stem, instance):
    metadata = read_json(stem.with_suffix('.json'))
    if (metadata['input_instance_hash'] != instance.instance_hash
            or file_hash(metadata['path']) != metadata['sha256']):
        raise ValueError('cached reached-state execution identity or bytes changed')
    with np.load(metadata['path'], allow_pickle=False) as data:
        states, controls = data['states'].copy(), data['controls'].copy()
        arrays = {key[11:]: data[key].copy() for key in data.files
                  if key.startswith('diagnostic_')}
    diagnostics = [{key: value[tick] for key, value in arrays.items()}
                   for tick in range(len(states) - 1)]
    if 'candidate' in metadata:
        execution = TeacherExecution(Candidate(**metadata['candidate']), metadata['success'],
                                     metadata['execution_reward'], metadata['execution_progress'],
                                     states, controls)
        return WitnessTrace(instance, execution, diagnostics, metadata['qualification'],
                            metadata['dependencies'])
    return EpisodeResult(instance, metadata['record'], states, controls, diagnostics)


class ReachedCalls:
    """Resume settled calls by reading them; unresolved reservations stay charged."""

    def __init__(self, directory, instance, cap):
        self.directory, self.instance = Path(directory), instance
        self.directory.mkdir(parents=True, exist_ok=True)
        horizon = len(instance.event.soft_reference)
        self.ledger = ResourceLedger(ResourceCaps(0, 2, cap, horizon * (cap + 2)))
        header_path = self.directory / 'resources.json'
        if header_path.exists():
            header = read_json(header_path)
            settled = audit_resource_calls(self.directory, header,
                                           caps=asdict(self.ledger.caps))
            self.ledger.used = Counter(header['used'])
            self.ledger.calls = [settled[index] for index in range(len(settled))]
        self.meter = MeteredCalls(self.ledger, self.directory)
        self.cursor = 0

    def call(self, kind, function, *, start=0, request=None):
        stem = self.directory / f'call_{self.cursor:03d}'
        identity = {'kind': kind, 'start_frame': start, 'request': request,
                    'instance_id': self.instance.instance_hash}
        identity_path = stem.with_suffix('.request.json')
        if self.cursor < len(self.ledger.calls):
            if read_json(identity_path) != identity:
                raise ValueError('resumed reached-state call sequence changed')
            result = _load_trace(stem, self.instance)
        else:
            write_json(identity_path, identity)

            def execute():
                result = function(stem)
                metadata = save_trace(self.directory, stem.name, result)
                if hasattr(result, 'execution'):
                    metadata.update(execution_reward=result.execution.reward,
                                    execution_progress=result.execution.progress)
                    write_json(stem.with_suffix('.json'), metadata)
                # Saved traces retain the actual prefix for causal observations;
                # only newly executed suffix steps enter the physical cost.
                return SimpleNamespace(states=result.states[start:], result=result)

            result = self.meter.call(
                kind, execute, instance_id=self.instance.instance_hash,
                physics_limit=len(self.instance.event.soft_reference) - start,
            ).result
        self.cursor += 1
        return result

    def verify(self):
        header = resource_header(self.ledger)
        if self.cursor != header['call_count']:
            raise ValueError('cached reached-state calls were not fully replayed')
        audit_resource_calls(self.directory, header)
        return header


def collect(instance, policy, factory, evt, snapshot_path):
    context = PolicyRandomContext('diffusion_planner', 20260926, 'search', instance.instance_hash)
    policy.reset(context)
    env = PolicyEnvironment('diffusion_planner', [instance], factory,
                            purpose='repair', random_events=False)
    observation, info = env.reset()
    terminated, truncated, reward = env.initial_failure, False, 0.0
    snapshots = {}
    started = time.perf_counter()
    while not (terminated or truncated):
        snapshots[int(env.world.reference_index)] = capture(env, policy)
        with context.step(policy.decision, policy.device):
            action, _ = policy.predict(observation)
        observation, value, terminated, truncated, info = env.step(action)
        reward += value
    result = summarise_trace(instance, env.physics_states, env.physics_controls,
                             env.physics_diagnostics, info, evt_model=evt, reward=reward,
                             elapsed_s=time.perf_counter() - started)
    result.record.update(policy_stream_id=context.identity, policy_random_mode=context.mode)
    frame = query_frame(snapshots, len(result.states) - 1) if result.failure else None
    result.record['training_query_frame'] = frame
    if frame is not None:
        torch.save(snapshots[frame], snapshot_path)
        result.record['query_snapshot'] = {'path': str(snapshot_path.resolve()),
                                           'sha256': file_hash(snapshot_path)}
    return result


def replay_next_decision(instance, policy, factory, snapshot, collection):
    env = PolicyEnvironment('diffusion_planner', [instance], factory,
                            purpose='repair', random_events=False)
    env.reset()
    observation = restore(env, snapshot, policy)
    start = int(env.world.reference_index)
    with policy.random_context.step(policy.decision, policy.device):
        action, _ = policy.predict(observation)
    env.step(action)
    states = np.asarray(env.physics_states, np.float32)
    controls = np.asarray(env.physics_controls, np.float32)
    np.testing.assert_array_equal(states, collection.states[:len(states)])
    np.testing.assert_array_equal(controls, collection.controls[:len(controls)])
    for actual, expected in zip(env.physics_diagnostics[start:],
                                collection.diagnostics[start:start + 5], strict=True):
        for key in actual.keys() & expected.keys():
            np.testing.assert_array_equal(actual[key], expected[key])
    return EpisodeResult(instance, {'snapshot_replay_bitwise_equal': True,
                                    'comparison_scope': 'all states and ego controls; saved shared diagnostic fields',
                                    'new_physics_steps': len(states) - 1 - start},
                         states, controls, env.physics_diagnostics)


def execute_suffix(instance, factory, snapshot, candidate, *, witness=None, allow_safe_stop=False):
    env = PolicyEnvironment('diffusion_planner', [instance], factory,
                            purpose='repair', random_events=False)
    env.reset()
    observation = restore(env, snapshot)
    start = int(env.world.reference_index)
    current = replace(instance.event, initial_states=env._states().copy())
    if witness is None:
        env.controller = CandidateController(current, candidate)
    tracker = LabelTracker(instance, witness.states) if witness is not None else None
    terminated, truncated, reward = False, False, 0.0
    info = {'stalled': False}
    while not (terminated or truncated):
        action = tracker.predict(observation)[0] if tracker is not None else 0
        observation, value, terminated, truncated, info = env.step(action)
        reward += value
    result = _finish(instance, env, candidate, terminated, info, reward,
                     allow_stop=allow_safe_stop)
    if allow_safe_stop:
        return result
    progress = float(result.states[-1, 0, 0] - result.states[start, 0, 0])
    duration = (len(instance.event.soft_reference) - start) * .04
    minimum = .1 * float(np.clip(np.linalg.norm(current.initial_states[0, 2:4]), 2, 45)) * duration
    result.qualification.update(remaining_progress_m=progress,
                                minimum_remaining_progress_m=minimum)
    if progress < minimum:
        result.qualification['qualified'] = False
        result.qualification['reasons'].append('insufficient_remaining_progress')
        result.execution.success = False
    return result


def correct(instance, policy, factory, evt, directory, *, policy_sha256,
            protocol_sha256, protected_roots=(), cap=128, rules=None, allow_safe_stop=False):
    """Use exactly one fixed pre-failure state and the common combined call cap."""
    check_purpose(instance, protected_roots)
    if type(cap) is not int or not 1 <= cap <= 128:
        raise ValueError('combined suffix solver/tracker cap must be in [1,128]')
    rules = SupervisionRules() if rules is None else rules
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    contract = {'policy_sha256': policy_sha256, 'protocol_sha256': protocol_sha256,
                'instance_id': instance.instance_hash, 'cap': cap,
                'query_rule': 'latest_decision_at_least_25_steps_before_first_ego_failure_frame_ge_5',
                'remaining_progress_fraction_of_current_speed': None if allow_safe_stop else .1,
                'supervision_rules': asdict(rules), 'source_sha256': file_hash(__file__)}
    contract = json.loads(json.dumps(contract))
    contract_path = directory / 'contract.json'
    if contract_path.exists() and read_json(contract_path) != contract:
        raise ValueError('reached-state collection contract changed')
    write_json(contract_path, contract)
    with (directory / 'execution.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls = ReachedCalls(directory, instance, cap)
        completed_path = directory / 'report.json'
        if completed_path.exists():
            completed = read_json(completed_path)
            if (completed['instance_id'] != instance.instance_hash
                    or completed['policy_sha256'] != policy_sha256
                    or completed['protocol_sha256'] != protocol_sha256):
                raise ValueError('cached completed query belongs to another model or input')
            for name, digest in completed['evidence'].items():
                if file_hash(directory / name) != digest:
                    raise ValueError('completed reached-state evidence changed')
            for index in range(len(calls.ledger.calls)):
                _load_trace(directory / f'call_{index:03d}', instance)
            if completed.get('tensors') and file_hash(completed['tensors']['path']) != completed['tensors']['sha256']:
                raise ValueError('qualified suffix tensors changed')
            return completed
        collection = calls.call('ads', lambda stem: collect(
            instance, policy, factory, evt, directory / 'snapshot.pt'))
        frame = collection.record['training_query_frame']
        base = {'instance_id': instance.instance_hash, 'root_id': instance.root_sample_id,
                'source_kind': instance.source_kind, 'learner_execution': collection.record,
                'policy_sha256': policy_sha256, 'protocol_sha256': protocol_sha256,
                'query_frame': frame, 'qualified_new_suffix': False}
        if frame is None:
            base['status'] = ('already_safe' if not collection.failure
                              else 'no_eligible_pre_failure_state')
        else:
            saved = collection.record['query_snapshot']
            if file_hash(saved['path']) != saved['sha256']:
                raise ValueError('reached-state snapshot bytes changed')
            snapshot = torch.load(saved['path'], map_location='cpu', weights_only=False)
            proof = calls.call('ads', lambda stem: replay_next_decision(
                instance, policy, factory, snapshot, collection), start=frame,
                request={'snapshot_sha256': saved['sha256']})
            if not proof.record['snapshot_replay_bitwise_equal']:
                raise ValueError('reached-state history or external random time did not replay')
            virtual = SimpleNamespace(event=replace(
                instance.event, initial_states=np.asarray(snapshot['runtime']['physics_states'][-1])))

            def execute(candidate):
                return calls.call('witness', lambda stem: execute_suffix(
                    instance, factory, snapshot, candidate, allow_safe_stop=allow_safe_stop), start=frame,
                    request=asdict(candidate))

            def track(witness):
                return calls.call('tracking', lambda stem: execute_suffix(
                    instance, factory, snapshot, witness.execution.candidate, witness=witness,
                    allow_safe_stop=allow_safe_stop),
                    start=frame, request=asdict(witness.execution.candidate))

            solution = solve(virtual, failed=True, execute=execute, track=track, cap=cap)
            base['status'] = solution.status
            base['solver_attempts'] = [{**row, 'candidate': asdict(row['candidate'])}
                                       for row in solution.attempts]
            if solution.qualified:
                samples = demonstration(instance, solution.witness.states, 'diffusion_planner',
                                        frames=range(frame, len(solution.witness.states) - 3, 5))
                base.update(qualified_new_suffix=True,
                            tensors=save_tensors(directory / 'supervision.npz', samples),
                            anchor_exact=[anchor_keys(sample, rules)[0] for sample in samples],
                            instance_id_for_sampling=instance.instance_hash + '@query=' + str(frame),
                            critical_through_frame=frame + 25)
        base['resources'] = calls.verify()
        base['evidence'] = {path.name: file_hash(path) for path in sorted(directory.iterdir())
                            if path.is_file() and path.name not in ('report.json', 'execution.lock')}
        write_json(directory / 'report.json', base)
        return base


class ReachedSamples:
    """Actual suffix tensors, with global anchor deduplication and use isolation."""

    def __init__(self, entries, *, existing_anchors=(), validation_anchors=(), protected_roots=()):
        self.entries, self.metadata, self.indices = entries, [], []
        self.cache, self.quarantined = OrderedDict(), []
        seen, validation = set(existing_anchors), set(validation_anchors)
        for entry_index, entry in enumerate(entries):
            if (file_hash(entry['instance_path']) != entry['instance_sha256']
                    or file_hash(entry['report_path']) != entry['report_sha256']):
                raise ValueError('reached-state learning material identity changed')
            instance = GeneratedInstance.load(entry['instance_path'])
            check_purpose(instance, protected_roots)
            report = read_json(entry['report_path'])
            if not report['qualified_new_suffix']:
                continue
            if (report['instance_id'] != instance.instance_hash
                    or file_hash(report['tensors']['path']) != report['tensors']['sha256']):
                raise ValueError('reached-state tensor bytes or original input changed')
            directory = Path(entry['report_path']).parent
            for name, digest in report['evidence'].items():
                if file_hash(directory / name) != digest:
                    raise ValueError('qualified suffix execution evidence changed')
            if validation & set(report['anchor_exact']):
                self.quarantined.append({'instance_id': instance.instance_hash,
                                          'reason': 'supervised_validation_anchor_overlap'})
                continue
            produced = list(tensor_samples(report['tensors']['path']))
            rules = SupervisionRules(**read_json(directory / 'contract.json')['supervision_rules'])
            keys = [anchor_keys(sample, rules)[0] for sample in produced]
            if keys != report['anchor_exact']:
                raise ValueError('qualified suffix X/Y/mask identities changed')
            for index, (sample, key) in enumerate(zip(produced, keys, strict=True)):
                if key in seen:
                    continue
                seen.add(key)
                self.indices.append((entry_index, index))
                self.metadata.append({
                    'scene_id': instance.root_sample_id,
                    'instance_id': report['instance_id_for_sampling'],
                    'frame_id': sample['frame_id'], 'domain': 'correction',
                    'label_source': 'expert', 'purpose': 'repair',
                    'source_kind': instance.source_kind, 'anchor_exact': key,
                    'critical_window': sample['frame_id'] <= report['critical_through_frame'],
                })

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        entry_index, anchor = self.indices[index]
        if entry_index not in self.cache:
            report = read_json(self.entries[entry_index]['report_path'])
            self.cache[entry_index] = list(tensor_samples(report['tensors']['path']))
            if len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(entry_index)
        return {**self.cache[entry_index][anchor], **self.metadata[index]}
