"""Causality, exact reductions and scoped physical controllers of the single-factor upgrades."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from hierarchical_world_model.comparison import deepening_upgrades as study
from hierarchical_world_model.src import deepening_cascade as cascade
from hierarchical_world_model.src import deepening_models as models
from hierarchical_world_model.src import frenet_conformal as fc
from hierarchical_world_model.src import style_autonomous as policy
from hierarchical_world_model.src import style_encoder as style
from hierarchical_world_model.src.takeover import TakeoverController
from hierarchical_world_model.tests.test_takeover import make_tracking_world
from hierarchical_world_model.tests.traffic_context import THETA

LIMITS=(1,2,np.inf)


def sample_world():
    trace = np.zeros((60,3,6))
    trace[:,:,0] = np.arange(60)[:,None]*.4 + [30,15,0]
    trace[:,:,3] = 10
    return SimpleNamespace(frame=0,trace=trace,references=trace.transpose(1,0,2).copy(),
         present=np.ones((60,3),bool),mode="selective",assets=SimpleNamespace(deviation_m=.25,deviation_speed=.25,interaction_distance=50),
         size=np.tile([4.,2.],(3,1)),switched=np.zeros(3,bool),takeovers=[],deviated_frame=-1,
         commands=np.zeros((60,3,2)),scene=SimpleNamespace(paths=[None]*3,classes=np.zeros(3),graph=None),vehicles=[None]*3)


@pytest.mark.parametrize("domain",study.DOMAINS)
@pytest.mark.parametrize("limit",LIMITS)
def test_zero_deviation_induction(domain,limit):
    if domain=="highD":
        obj=TakeoverController(THETA)
        world=make_tracking_world(obj,ego_distance=90.)
        with cascade.gate(domain,study.config(domain),limit):
            for _ in range(10):
                world.advance_response(torch.zeros(1,2))
        assert not obj.events and not obj.owned.any() and obj.hop_depth[:,0].eq(0).all()
        return
    world=sample_world()
    cls,method=(cascade.CausalResponseWorld,"check_takeover") if domain=="rounD" else (cascade.cp.curved.lane.CurvedWorld,"_takeover")
    for q in (None,np.ones(3)):
        with cascade.gate(domain,study.config(domain),limit,q),patch.object(fc,"predict",side_effect=AssertionError):
            for f in range(0,60,5):
                world.frame=f
                getattr(cls,method)(world,world.trace[f],True)
        assert not world.takeovers and world.hop_depth.tolist()==[0,-1,-1]
        assert (world.trigger_source==-1).all()


@pytest.mark.parametrize("limit,expected",[(1,[0,-1,-1,-1]),(2,[0,1,-1,-1]),(np.inf,[0,1,2,-1])])
def test_highway_auxiliary_depth_and_deviation(limit,expected):
    influence=torch.tensor([[[0,1],[2,3]]])
    scores=torch.ones_like(influence,dtype=torch.float)
    depth=torch.tensor([[0,1,2,-1]])
    raw,source,times=cascade.causal_interactions((scores,influence,scores),depth,limit,depth>=0)
    assert source.flatten().tolist()==expected
    assert torch.equal(raw>0,source>=0) and torch.equal(times>0,source>=0)


def test_highway_reference_units():
    current=torch.tensor([[[0.,0.,5.,0.],[1.,2.,3.,4.],[1.,2.,3.,4.]]])
    ref=torch.tensor([[[[1.,2.,5.,1.,0.,0.],[1.,2.,4.75,1.,0.,0.]]]])
    context=SimpleNamespace(current=current,current_valid=torch.ones((1,3),dtype=torch.bool),response_index=0)
    obj=SimpleNamespace(m2_inputs=(ref,),owned=torch.ones((1,2),dtype=torch.bool),hop_depth=torch.tensor([[0,1,1]]))
    assert cascade.high_sources(context,obj,2).tolist()==[[True,False,True]]


def test_single_hop_matches_frozen_gate(monkeypatch):
    cls=cascade.cp.curved.lane.CurvedWorld
    cfg=study.config("inD")
    monkeypatch.setattr(cascade.cp,"curved_decision",lambda w,i,*args:(i==1,i==2,False))
    monkeypatch.setattr(cascade,"predictions",lambda *_:np.zeros((1,40,6)))
    with patch.object(cascade.cp,"predictor",cascade.predictor):
        worlds=[]
        for ctx in (cascade.cp.gate("inD",cfg),cascade.gate("inD",cfg,1)):
            w=sample_world()
            w.trace[0,0,0]+=1
            with ctx:
                cls._takeover(w,w.trace[0],True)
            worlds.append(w)
    assert np.array_equal(worlds[0].switched,worlds[1].switched)
    assert [e["paired"] for e in worlds[1].takeovers]==[True,False]
    assert worlds[1].hop_depth.tolist()==[0,1,1]


def test_cascade_infers_once_from_target_prefix(monkeypatch):
    w=sample_world()
    w.frame=50
    w.trace[51:]=np.nan
    w.trace[50,1,0]+=1
    w.switched[1]=True
    w.hop_depth=np.array([0,1,-1])
    w.trigger_source=np.array([-1,0,-1])
    capture=[]
    def predict(world,domain,ids,rule):
        assert ids.tolist()==[1]
        return np.zeros((1,40,6))
    monkeypatch.setattr(cascade,"predictions",predict)
    monkeypatch.setattr(cascade.cp,"curved_decision",lambda *args:(True,False,False))
    cls=cascade.cp.curved.lane.CurvedWorld
    def act(world):
        return policy.curved.autonomous_command(world.scene,world.trace[50],world.vehicles,2,np.arange(3),world.assets,None)
    monkeypatch.setattr(cls,"step",act)
    model=study.frozen_style("inD")
    monkeypatch.setattr(policy,"encoder_for",study.frozen_style)
    w.assets.dataset="inD"
    w.scene.size=w.size
    monkeypatch.setattr(policy,"replace",lambda assets,**changes:assets)
    w.assets.speed_limit=13.
    w.styles={}
    monkeypatch.setattr(style,"local_limit",lambda *_:13.)
    monkeypatch.setattr(policy.curved,"gap_proposal",lambda *args,**kwargs:(None,np.inf))
    class ReachedController(Exception):
        pass
    def stop(*args,**kwargs):
        raise ReachedController
    monkeypatch.setattr(policy.curved,"autonomous_command",stop)
    hook=model.register_forward_hook(lambda m,args,out:capture.append((args,out)))
    try:
        with cascade.gate("inD",study.config("inD"),2),policy.execute("inD",policy.V2):
            cls._takeover(w,w.trace[50],True)
            assert w.hop_depth.tolist()==[0,1,2] and w.takeovers[0]["source"]==1
            for _ in range(2):
                with pytest.raises(ReachedController):
                    cls.step(w)
    finally:
        hook.remove()
    assert len(capture)==1
    (history,_,gates),(mu,sigma)=capture[0]
    assert history.shape==(10,11) and torch.isfinite(history).all()
    assert gates[2]==0 and mu[5]==model.mu0[0,5] and sigma[5]==model.sd0[0,5]


def test_causal_slow_ticks_and_cold_start():
    frames=np.arange(65)
    ids=np.zeros_like(frames)
    speed=10.+frames*.03
    yaw=frames*.002
    indices=np.array([3,45])
    angles=np.array([.2,.1])
    valid=np.ones(65,bool)
    def extract():
        return models.slow_history(yaw,speed,valid,ids,frames,indices,angles)
    before=extract()
    assert before[0,:,2].tolist()==[0]*7+[1]
    np.testing.assert_allclose(before[1,:,0],(speed*np.cos(yaw-.1))[10:46:5],rtol=1e-6)
    pose=np.column_stack((frames,frames,yaw,speed))
    fast=fc.histories(pose[None,:46],valid[None,:46],angles[1:])
    np.testing.assert_allclose(before[1,-1],fast[0,-1],atol=1e-5)
    speed[46:]=np.nan
    yaw[46:]=np.nan
    assert before.tobytes()==extract().tobytes()


@pytest.mark.parametrize("n",[1,4,7,16])
def test_zero_residual_equivalence(n):
    torch.manual_seed(study.SEED)
    fast=fc.Predictor().eval()
    dual=models.DualScalePredictor().eval()
    dual.load_state_dict(fast.state_dict(),strict=False)
    h,x,slow=torch.randn(n,10,6),torch.randn(n,12),torch.randn(n,8,6)
    for layer in (dual.slow_proj_s,dual.slow_proj_lat):
        assert not layer.weight.any() and not layer.bias.any()
    for a,b in zip(fast(h,x),dual(h,x,slow),strict=True):
        assert torch.equal(a,b)


def test_curvature_reduction_and_sparse_cells():
    values=np.arange(500,dtype=float)
    groups=np.zeros(len(values),int)
    cal=models.CurvatureCalibration(values,groups,1)
    assert (cal.q==fc.quantile(values,1)).all()
    groups[-10:]=2
    groups[:110]=1
    cal=models.CurvatureCalibration(values,groups,1)
    assert cal.q[1]==pytest.approx((110*fc.quantile(values[:110],1)+200*cal.global_q)/310)
    assert cal.q[2]==cal.global_q and cal.cells[2]["sparse_fallback"]
    x=np.zeros((3,12))
    x[:,4]=[0,-.01,.04]
    assert cal.strata(x).tolist()==[0,1,2]


def test_arrivals_zero_and_projected_interval(monkeypatch):
    ring=policy.ring
    actual=np.zeros((8,6))
    actual[:,0]=np.arange(-9,-1)
    actual[:,4:]=[1.,.1]
    other=actual.copy()
    other[:,0]+=4
    prior=actual.copy()
    prior[:,0]-=5
    size=np.array([4.,2.])
    gate=np.zeros(3)
    args=(actual,prior,other,size,size,[(gate,gate,.12)])
    for single in (True,False):
        assert models.conformal_arrival_conflict(*args,0,single)==fc.arrival_conflict(*args,single)
    assert not models.conformal_arrival_conflict(*args,0)
    assert models.conformal_arrival_conflict(*args,3)
    assert not models.conformal_arrival_conflict(*args[:5],[],20)
    monkeypatch.setattr(ring,"FORECAST",np.arange(1,9)*.2)
    monkeypatch.setattr(ring,"merge_conflict_zones",lambda *_:[(1,2,gate,gate)])
    path=SimpleNamespace(to_frenet=lambda *_:[0.],lane=lambda _:1)
    args=(path,path,actual[0],other[0],actual[None],prior[None],other[None],size,size,{1},.3)
    assert np.array_equal(models.ring_conformal_newly_conflicting_arrivals(*args,0),ring.newly_conflicting_arrivals(*args))
    assert models.ring_conformal_newly_conflicting_arrivals(*args,4).all()


@pytest.mark.parametrize("command",[[.5,.4],[-1.,.4]])
def test_round_ramp_scoped(monkeypatch,command):
    w=sample_world()
    w.frame=45
    w.commands[44]=[0.,.1]
    w.switched[2]=True
    w.assets.npc=object()
    monkeypatch.setattr(policy,"ring_delay",lambda *_:(np.inf,np.inf))
    monkeypatch.setattr(policy,"encoder_for",study.frozen_style)
    monkeypatch.setattr(policy.ring,"autonomous",lambda *_:command)
    def step(world):
        return policy.ring.autonomous(None,w.trace[w.frame],2,w.scene,w.assets.npc,.5,w.present[w.frame])
    monkeypatch.setattr(policy.ring.World,"step",step)
    with cascade.round_ramp(),policy.execute("rounD",policy.V2):
        for age in range(6):
            w.frame=45+age
            previous=w.commands[w.frame-1,2]
            value=policy.ring.World.step(w)
            expected=command if age>=4 or command[0]<previous[0]-.5 else previous+(np.asarray(command)-previous)*(age+1)/5
            np.testing.assert_allclose(value,expected)
            w.commands[w.frame,2]=value
    assert policy.ring.World.step is step


def test_seam_gradient_and_social_prior():
    encoder=study.frozen_style("inD")
    history=torch.zeros(4,10,11)
    history[...,0]=1
    history[...,2]=-2
    history[...,4]=1
    context=torch.zeros(4,4)
    mu,sd=encoder(history,context,torch.tensor([[1.,0.,0.]]*4))
    assert (mu[:,5]==encoder.mu0[0,5]).all() and (sd[:,5]==encoder.sd0[0,5]).all()
    theta=encoder.decode(mu,sd,context[:,0].long())
    grad=torch.autograd.grad(models.seam_loss(theta,history),theta)[0]
    assert torch.isfinite(grad).all() and grad[:,:5].abs().sum()>0 and not grad[:,5].any()


def test_high_conflicts_clamps_near_window_end():
    n = 5
    f = 145
    ref = torch.zeros((1, 150, 2, 6))
    ref[0, :, 0, 0] = torch.arange(150, dtype=torch.float) * 0.4
    ref[0, :, 1, 0] = 500.0
    context = SimpleNamespace(
        response_index=f,
        current=torch.tensor([[[0.0, 0.0, 10.0, 0.0], [58.0, 0.0, 10.0, 0.0], [500.0, 0.0, 10.0, 0.0]]]),
        current_valid=torch.ones((1, 3), dtype=torch.bool),
        vehicle_dimensions=torch.tensor([[[4.0, 2.0], [4.0, 2.0], [4.0, 2.0]]]),
        base_actions=torch.zeros((1, 1, 2, 2)),
        cfg=SimpleNamespace(min_acceleration_mps2=-6.0, max_acceleration_mps2=4.0, max_yaw_rate_rps=0.5),
    )
    owned = torch.tensor([[True, False]])
    tracking = SimpleNamespace(longitudinal_frequency=1.0, lateral_frequency=1.0)
    roads = [SimpleNamespace(lane_widths=[3.5])]
    outputs = (torch.zeros((1, 2)), torch.full((1, 2), -1.0), torch.full((1, 2), -1, dtype=torch.long))
    forecasts = [(0, 1, np.zeros((n, 6)))]
    count, hits = cascade.high_conflicts(context, owned, (ref, tracking, roads, None), study.config("highD"), outputs, forecasts)
    assert count == 0 and hits == 0
