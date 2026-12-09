"""The training actuator must reproduce deployment, including steering limiting."""

import numpy as np
import pytest
import torch

from ads.carl.repair_objective import actuator, actor, configure
from ads.carl.policy import CaRLPolicy
from ads.common.control import ContinuousController


@pytest.mark.parametrize("speed,action",[(0.1,(-1.,.1)),(30.,(.2,.001)),(35.,(-.8,1.)),(20.,(.7,-1.))])
def test_differentiable_actuator_matches_physics_requests(instance,speed,action):
    state=instance.event.initial_states[0].copy()
    state[2:]=[speed,0,-.4,0]
    controller=ContinuousController(instance.event)
    controller.steering=.02
    controller.update_target(action)
    controls=[]
    speeds=[]
    for i in range(5):
        speeds.append(np.linalg.norm(state[2:4]))
        control=controller.control(state)
        controls.append(control)
        state[4]=control[0]
        state[2]=max(0.,state[2]+control[0]*.04)
    measurements=torch.tensor([[0,0,speed,0,-.4,0,.02,0,0,0]],dtype=torch.float64)
    actions=torch.tensor([action],dtype=torch.float64,requires_grad=True)
    result=actuator(actions,measurements,torch.tensor([controller.vehicle_length]),
                    speeds=torch.tensor([speeds],dtype=torch.float64))
    np.testing.assert_allclose(result.detach()[0],controls,atol=2e-6,rtol=2e-6)
    result.sum().backward()
    assert torch.isfinite(actions.grad).all()


def test_actor_training_dispatch_is_native_and_only_last_cnn_block_is_trainable(instance,world_factory):
    from ads.common.environment import PolicyEnvironment
    torch.set_num_threads(1)
    policy=CaRLPolicy.load("ads/carl/artifacts/official.pth")
    names=configure(policy.network)
    cnn = [n for n in names if 'cnn.' in n]
    assert cnn and all(n.startswith(('features_extractor.cnn.18.', 'features_extractor.cnn.19.')) for n in cnn)
    obs,_=PolicyEnvironment("carl",[instance],world_factory).reset()
    native=policy.predict(obs)[0]
    predicted,_=actor(policy.network,policy.tensors(obs))
    np.testing.assert_array_equal(predicted.detach()[0].numpy(),native)


def test_parent_and_supervision_links_are_transitive():
    from ads.carl.repair_materials import components
    def row(i,root,parent=None,anchors=()):
        return dict(root_id=root,instance_id=i,parent=parent,failure_physical_hash='f'+i,
                    safe_physical_hash='s'+i,sequence_exact='q'+i,anchor_exact=anchors)
    rows=[row('a','r1'),row('b','r2',parent='a',anchors=('x',)),row('c','r3',anchors=('x',)),row('d','r4')]
    assert sorted(len(g) for g in components(rows))==[1,3]


def test_execution_loss_updates_student_and_last_cnn_without_changing_teacher_or_early_cnn(instance,world_factory):
    from copy import deepcopy
    from ads.common.environment import PolicyEnvironment
    from ads.carl.repair_objective import loss
    torch.set_num_threads(1)
    policy=CaRLPolicy.load("ads/carl/artifacts/official.pth")
    policy.network.eval()
    teacher=deepcopy(policy.network).requires_grad_(False)
    trainable = configure(policy.network)
    observation,_=PolicyEnvironment("carl",[instance],world_factory).reset()
    features=policy.tensors(observation)
    batch=dict(features=features,target=torch.tensor([[-1.,0.]]),
               length=torch.tensor([float(instance.event.vehicle_dimensions[0,0])]),steps=torch.tensor([5]))
    frozen={k:v.clone() for k,v in policy.network.state_dict().items() if 'cnn.' in k and k not in trainable}
    before,_=loss(policy.network,teacher,batch,correction=True)
    optimizer=torch.optim.AdamW([p for p in policy.network.parameters() if p.requires_grad],lr=1e-5)
    optimizer.zero_grad()
    before.backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.network.parameters() if p.grad is not None)
    optimizer.step()
    after,_=loss(policy.network,teacher,batch,correction=True)
    assert after<before
    assert all(torch.equal(v,policy.network.state_dict()[k]) for k,v in frozen.items())
    assert all(p.grad is None for p in teacher.parameters())


def test_braking_retention_uses_requested_acceleration_and_current_constraint():
    from ads.carl.front_brake_policy import target_acceleration, protects
    measurement=np.zeros(10,np.float32)
    measurement[2]=20.
    official=target_acceleration(np.array([-.8,0.]),measurement)
    candidate=target_acceleration(np.array([-.6,0.]),measurement)
    assert candidate-official>.5
    assert (candidate-official)/6<.5
    assert protects(dict(ttc_s=3.,gap_m=18.,closing_mps=6.),candidate,official)
    assert not protects(dict(ttc_s=12.,gap_m=36.,closing_mps=3.),candidate,official)
    assert not protects(dict(ttc_s=None,gap_m=None,closing_mps=None),candidate,official)


def test_contextual_labels_keep_free_flow_and_block_brake_release_near_front():
    from ads.carl.repair_materials import correction_labels

    free = dict(gap_m=None, closing_mps=None, ttc_s=None)
    closing = dict(gap_m=10., closing_mps=1., ttc_s=10.)
    safe = np.asarray([[0., 0.], [0., 0.], [-.4, 0.], [-.1, .03]])
    official = np.asarray([[-.4, .04], [-.4, .04], [-.1, 0.], [-.1, 0.]])
    measurements = np.zeros((4,10))
    measurements[:,2] = 25.
    labels = correction_labels(safe, official, measurements, [free, closing, closing, closing],
                               np.arange(4)*5, 15)
    assert labels["eligible"].all() and labels["critical_window"].all()
    assert labels["action"].tolist() == ["speed_maintenance", "lane_centering", "active_braking",
                                         "active_lateral_avoidance"]
    assert labels["action_mask"].tolist() == [[True, True], [False, True], [True, True], [True, True]]


def test_axis_mask_blocks_longitudinal_gradient_through_yaw(monkeypatch):
    from ads.carl import repair_objective

    def stub(output, features):
        params = torch.ones_like(output) + output.sigmoid()
        return output, torch.distributions.Beta(params, torch.ones_like(params))

    monkeypatch.setattr(repair_objective, 'actor', stub)
    student = torch.tensor([[.4, .02]], requires_grad=True)
    teacher = torch.tensor([[-.4, .03]])
    measurements = torch.zeros((1,10))
    measurements[:,2] = 25.
    batch = dict(features=dict(measurements=measurements), target=torch.zeros_like(student),
                 length=torch.tensor([5.]), steps=torch.tensor([5]),
                 action_mask=torch.tensor([[False, True]]))
    objective, _ = repair_objective.loss(student, teacher, batch, correction=True)
    objective.backward()
    assert student.grad[0,0] == 0.
    assert student.grad[0,1] != 0.


def test_interaction_projection_initialization_keeps_native_action_bitwise(instance, world_factory):
    from ads.carl.repair_interaction import CaRLStudentPolicy
    from ads.common.environment import PolicyEnvironment

    torch.set_num_threads(1)
    checkpoint = "ads/carl/artifacts/official.pth"
    official = CaRLPolicy.load(checkpoint)
    student = CaRLStudentPolicy.load(checkpoint, interaction=True)
    observation, _ = PolicyEnvironment("carl", [instance], world_factory).reset()
    np.testing.assert_array_equal(student.predict(observation)[0], official.predict(observation)[0])
    assert "interaction_projection.weight" in configure(student.network)


def test_interaction_deployment_checks_checkpoint_and_rule_digests(tmp_path):
    import json

    from ads.carl.front_brake_policy import CaRLFrontBrakePolicy, deployment
    from ads.carl.repair_interaction import CaRLStudentPolicy

    torch.set_num_threads(1)
    checkpoint = tmp_path/'candidate.pth'
    manifest = tmp_path/'deployment.json'
    student = CaRLStudentPolicy.load("ads/carl/artifacts/official.pth", interaction=True)
    torch.save(student.network.state_dict(), checkpoint)
    deployment(checkpoint, manifest, interaction=True)
    loaded = CaRLFrontBrakePolicy.load(manifest)
    torch.testing.assert_close(loaded.candidate.network.interaction_projection.weight,
                               student.network.interaction_projection.weight, atol=0, rtol=0)
    spec = json.loads(manifest.read_text())
    spec['rule']['release_margin_mps2'] = .5
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='deployment changed'):
        CaRLFrontBrakePolicy.load(manifest)


def test_front_braking_deployment_counts_actual_selections_and_resets():
    from types import SimpleNamespace
    from ads.carl.front_brake_policy import CaRLFrontBrakePolicy
    from ads.common.observations import CaRLObservation

    class FixedPolicy:
        device='cpu'
        network=None

        def __init__(self, action):
            self.action=np.asarray(action,np.float32)

        def reset(self, context):
            self.context=context
            self.decision=0
            self.seen=[]

        def predict(self, observation, deterministic=True):
            self.seen.append(self.decision)
            self.decision+=1
            return self.action.copy(),None

    candidate=FixedPolicy((-.1,-.05))
    official=FixedPolicy((-.8,.1))
    policy=CaRLFrontBrakePolicy(candidate,official)
    context=object()
    policy.reset(context)
    states=np.array([[0.,0.,20.,0.,0.,0.],[20.,0.,10.,0.,0.,0.]],np.float32)
    scene=SimpleNamespace(states=states,valid=np.ones(2,bool),dimensions=np.array([[5.,2.],[5.,2.]]))
    measurements=np.zeros(10,np.float32)
    measurements[2]=20.
    observation=CaRLObservation(dict(measurements=measurements),scene)
    np.testing.assert_array_equal(policy.predict(observation)[0],
                                  [official.action[0],candidate.action[1]])
    assert policy.retained_decisions==1 and policy.decision==1
    scene.states[1,0]=200.
    np.testing.assert_array_equal(policy.predict(observation)[0],candidate.action)
    assert policy.retained_decisions==1 and policy.decision==2
    assert candidate.seen==[0,1] and official.seen==[0]
    assert candidate.context is official.context is context
    policy.reset(object())
    assert policy.retained_decisions==policy.decision==0


def test_repair_overlay_retains_only_braking_at_reached_front_constraint():
    from types import SimpleNamespace
    from ads.carl.front_brake_policy import CaRLFrontBrakePolicy, protects
    from ads.common.observations import CaRLObservation

    def policy(action):
        return SimpleNamespace(device='cpu', network=None,
                               predict=lambda *_: (np.asarray(action, np.float32), None))

    states = np.array([[0., 0., 20., 0., 0., 0.], [28., 0., 19.5, 0., 0., 0.]])
    scene = SimpleNamespace(states=states, valid=np.ones(2, bool),
                            dimensions=np.array([[5., 2.], [5., 2.]]))
    measurements = np.zeros(10, np.float32)
    measurements[2] = 20.
    observation = CaRLObservation(dict(measurements=measurements), scene)
    student, official = (-.16, -.05), (-.22, .1)
    wrapper = CaRLFrontBrakePolicy(policy(student), policy(official))
    np.testing.assert_array_equal(wrapper.predict(observation)[0],
                                  np.array([official[0], student[1]], np.float32))
    scene.states[1,2] = 20.5
    np.testing.assert_array_equal(wrapper.predict(observation)[0], np.asarray(student, np.float32))
    assert wrapper.retained_decisions == 1
    assert not protects(dict(ttc_s=5., gap_m=8., closing_mps=2.), -.9, -.7)


def test_action_sampler_balances_maneuvers_and_retains_critical_quota():
    from ads.carl.repair_objective import CaRLActionSampler
    class Data:
        metadata=[dict(instance_id=f'{a}_{r}',scene_id=f'{a}_{r}',frame_id=f,
                       action=a,stage=str(f//10),critical_window=f<20,purpose='repair')
                  for a in ('active_braking','lateral_avoidance_or_centering','speed_maintenance')
                  for r in range(3) for f in range(30)]
        def __getitem__(self,i):
            return self.metadata[i]
    sampler=CaRLActionSampler(Data(),17)
    rows=sampler.draw(32)
    assert all(r['critical_window'] for r in rows[:16])
    assert len({(r['instance_id'],r['frame_id']) for r in rows})==32
    from collections import Counter
    counts=Counter(r['action'] for r in rows)
    assert max(counts.values())-min(counts.values())<=1
    state=sampler.state_dict()
    resumed=CaRLActionSampler(Data(),17,state=state)
    assert resumed.draw(32)==sampler.draw(32)
    with pytest.raises(ValueError,match='Held-out'):
        CaRLActionSampler(Data(),17,protected_roots={'active_braking_0'})
    sparse=Data()
    sparse.metadata=[r for r in sparse.metadata if r['action']!='active_braking'
                     or (r['scene_id']=='active_braking_0' and r['frame_id']<2)]
    sampler=CaRLActionSampler(sparse,18)
    rows=sampler.draw(32)
    assert sampler.repeat_exposures>0 and len(rows)==32
    assert all(r['critical_window'] for r in rows[:16])


@pytest.mark.parametrize("speed,initial_acceleration,action",[(30.,-.4,(-.5,1.)),(0.,-3.2,(-1.,.1)),(99.99,2.,(1.,.02))])
def test_actuator_feedback_matches_unicycle_execution(instance,speed,initial_acceleration,action):
    from hierarchical_world_model.src.core.dynamics import DynamicsConfig,KinematicTrafficDynamics
    dynamics=KinematicTrafficDynamics(DynamicsConfig(speed_max_mps=100.))
    state=torch.tensor([[0.,0.,speed,0.,initial_acceleration,0.]],dtype=torch.float64)
    controller=ContinuousController(instance.event)
    controller.steering=0.
    controller.update_target(action)
    expected=[]
    for _ in range(5):
        request=controller.control(state[0].numpy())
        expected.append(request)
        state=dynamics.step(state,torch.tensor(request)[None],torch.ones(1,dtype=torch.bool),.04)
    m=torch.tensor([[0.,0.,speed,0.,initial_acceleration,0.,0.,0.,0.,0.]],dtype=torch.float64)
    actual=actuator(torch.tensor([action],dtype=torch.float64),m,torch.tensor([controller.vehicle_length]))
    np.testing.assert_allclose(actual[0].numpy(),expected,atol=3e-6,rtol=3e-6)


def test_final_pair_comparison_rejects_different_random_realizations():
    from ads.carl.repair_evaluation import compare
    old=dict(input=dict(instance_id='same',root='same',exogenous_sha256='x'),record=dict(policy_stream_id='a'))
    new=dict(input=old['input'],record=dict(policy_stream_id='b'))
    with pytest.raises(ValueError,match='noise mismatch'):
        compare([old],[new])


def test_native_held_out_observations_cannot_enter_training():
    from ads.carl.repair_samples import Samples
    with pytest.raises(ValueError,match='Native development cannot enter training'):
        Samples([dict(source=dict(purpose='development',token='held_out'))],domain='native')


def test_related_danger_variants_do_not_get_iid_binomial_intervals():
    from ads.carl.repair_evaluation import compare
    before,after=[],[]
    for i in range(2):
        identity=dict(instance_id=str(i),root='shared_root',exogenous_sha256=str(i))
        record=dict(policy_stream_id=str(i),collision=True,offroad=False,collision_or_offroad=True,
                    stalled=False,avoidable_stop=False,progress_m=100.,full_traffic_safe=False)
        before.append(dict(input=identity,record=record))
        after.append(dict(input=identity,record={**record,'collision':bool(i),'collision_or_offroad':bool(i)}))
    summary=compare(before,after)['collision']
    assert summary['independent_roots']==1 and summary['repaired']==1
    assert 'one_sided_upper' not in summary


def test_clean_repair_requires_full_traffic_safety_and_keeps_type_conversions():
    from ads.carl.repair_independent import event_category
    def record(collision=False, offroad=False, full_safe=True):
        return dict(collision=collision,offroad=offroad,collision_or_offroad=collision or offroad,
                    full_traffic_safe=full_safe)
    failed=record(collision=True,full_safe=False)
    safe=record()
    assert event_category(failed,safe)=='repaired'
    assert event_category(failed,record(offroad=True,full_safe=False))=='persistent'
    assert event_category(failed,record(full_safe=False))=='persistent'
    assert event_category(safe,record(offroad=True,full_safe=False))=='regression'
    assert event_category(safe,safe)=='maintained'
