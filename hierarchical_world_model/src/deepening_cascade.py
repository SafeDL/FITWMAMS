"""Scoped, causal transfer of the frozen single-source rule to switched vehicles."""

from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from hierarchical_world_model.comparison import conformal_evaluation as cp
from hierarchical_world_model.comparison import deepening_convergence as dc
from hierarchical_world_model.rounD import world as ring
from hierarchical_world_model.rounD.causal_response_validation import (
    CausalResponseWorld,
)
from hierarchical_world_model.src import deepening_models as models
from hierarchical_world_model.src import frenet_conformal as fc
from hierarchical_world_model.src import style_autonomous as policy


@lru_cache(None)
def predictor(domain):
    model = fc.Predictor()
    model.load_state_dict(torch.load(dc.folder(domain)/"predictor.pt",map_location="cpu",weights_only=True))
    return model.eval()


def active_sources(world, values, limit):
    if not hasattr(world,"hop_depth"):
        world.hop_depth = np.full(len(values),-1,int)
        world.hop_depth[0] = 0
        world.trigger_source = np.full(len(values),-1,int)
    f = world.frame
    candidates = world.switched & (world.hop_depth >= 1) & (world.hop_depth < limit)
    candidates[0] = True
    ids = np.flatnonzero(candidates & world.present[f])
    delta = values[ids,:4] - world.references[ids,f,:4]
    mask = (np.linalg.norm(delta[:,:2],axis=1)>=world.assets.deviation_m) | (abs(delta[:,3])>=world.assets.deviation_speed)
    return ids[mask]


def predictions(world, domain, sources, cfg):
    end = world.frame+1
    start = max(0,end-fc.HISTORY)
    poses = world.trace[start:end,:,:4].transpose(1,0,2)
    seen = world.present[start:end].T
    if domain=="rounD" and end<fc.HISTORY:
        past = world.historical[:,end-fc.HISTORY:]
        prefix = np.concatenate((past[...,:3],np.linalg.norm(past[...,3:5],axis=-1,keepdims=True)),axis=-1)
        seen = np.concatenate((np.isfinite(prefix).all(-1)&seen[:,:1],seen),axis=1)
        poses = np.concatenate((prefix,poses),axis=1)
    n = cfg.steps if domain=="rounD" else min(cfg.steps,149-world.frame)
    return fc.predict(predictor(domain),poses,seen,np.zeros(len(poses),int),n,world.size,world.scene.paths,targets=sources)


def source_view(world, values, j):
    """Reindex only the read-only pair geometry for the existing slot-zero guards."""
    if j==0:
        return world, values
    idx = np.arange(len(values))
    idx[[0,j]] = [j,0]
    view = copy(world)
    view.scene = copy(world.scene)
    paths = [world.scene.paths[i] for i in idx]
    if hasattr(world.scene,"physical"):
        view.scene.paths = paths
        view.scene.physical = world.scene.physical[idx]
    else:
        view.scene = SimpleNamespace(paths=paths,graph=world.scene.graph,size=world.size[idx],classes=world.scene.classes[idx])
    view.size = world.size[idx]
    view.references = world.references[idx]
    view.vehicles = [world.vehicles[i] for i in idx]
    view.present = world.present[:world.frame+1,idx]
    view.switched = world.switched[idx]
    view.switched[j] = True
    view.takeovers = []
    view.m2_counts = np.zeros(6,int)
    return view, values[idx]


def local_config(world,values,j,cfg,quantiles):
    if quantiles is None:
        return cfg
    path = world.scene.paths[j]
    pos = path.to_frenet(values[j,:3])[0]
    x = np.zeros(6,np.float32)
    x[4:] = path.curvature(pos+np.array([0.,.8*values[j,3]]))
    return replace(cfg,q=quantiles[models.CurvatureCalibration.strata(x)])


def lane_check(world,values,cfg,domain,actual,joint):
    frame = world.frame
    world.conformal_frame = frame
    world.conformal_prediction = actual[None]
    ids = np.flatnonzero(world.present[frame,1:] & ~world.switched[1:])+1
    distance = np.linalg.norm(values[ids,:2]-values[0,:2],axis=1)
    if not hasattr(world,"m2_counts"):
        world.m2_counts = np.zeros(6,int)
    def arrival(a,p,b,u,v,z,single):
        return models.conformal_arrival_conflict(a,p,b,u,v,z,cfg.q,single)
    with patch.object(fc,"arrival_conflict",arrival) if joint else nullcontext():
        for i in ids[distance<=world.assets.interaction_distance]:
            hit,follow,release = cp.curved_decision(world,i,values,cfg,domain)
            world.m2_counts += [1,0,int(hit),0,0,0]
            if hit or follow or release:
                world.switched[i] = True
                delta = values[0,:4]-world.references[0,frame,:4]
                world.takeovers.append(dict(frame=frame,slot=int(i),paired=hit,support=1.,nominal_support=0.,
                    state_jump_m=0.,following_support=float(follow),release_support=float(release),arrival_support=0.,
                    position_delta_m=np.linalg.norm(delta[:2]),speed_delta_mps=abs(delta[3])))


def ring_check(world,values,cfg,actual,joint,original):
    frames = fc.NODES
    nodes = actual[frames-1]
    takeover = cp.ring_takeover
    def single(w,v,external,config,record,native):
        return takeover(w,v,external,cfg,record,native)
    def arrivals(a,b,ego,npc,poses,*rest):
        return models.ring_conformal_newly_conflicting_arrivals(a,b,ego,npc,nodes[None],*rest,cfg.q)
    with (patch.object(cp,"ring_prediction",lambda *_:(frames,nodes)),
          patch.object(cp,"ring_takeover",single),
          patch.object(ring,"newly_conflicting_arrivals",arrivals) if joint else nullcontext()):
        original(world,values,True)


@contextmanager
def curved_gate(domain,cfg,limit,quantiles):
    annulus = domain=="rounD"
    cls = CausalResponseWorld if annulus else cp.curved.lane.CurvedWorld
    method = "check_takeover" if annulus else "_takeover"
    original = getattr(cls,method)

    def check(world,values,external):
        if not external or world.mode!="selective":
            return original(world,values,external)
        sources = active_sources(world,values,limit)
        if not len(sources):
            return
        if annulus and world.deviated_frame<0:
            world.deviated_frame = world.frame
        targets = np.flatnonzero(world.present[world.frame,1:] & ~world.switched[1:])+1
        reach = 28 if annulus else world.assets.interaction_distance
        if not len(targets) or not (np.linalg.norm(values[sources,None,:2]-values[None,targets,:2],axis=-1)<=reach).any():
            return
        forecast = predictions(world,domain,sources,cfg)
        for j,actual in zip(sources,forecast,strict=True):
            view,states = source_view(world,values,j)
            start = len(view.takeovers)
            rule = local_config(world,values,j,cfg,quantiles)
            if annulus:
                ring_check(view,states,rule,actual,quantiles is not None,original)
            else:
                lane_check(view,states,rule,domain,actual,quantiles is not None)
            if j:
                if not hasattr(world,"m2_counts"):
                    world.m2_counts = np.zeros(6,int)
                world.m2_counts += view.m2_counts
            for event in view.takeovers[start:]:
                i = event["slot"]
                if j:
                    assert i!=j and not world.switched[i]
                    world.switched[i] = True
                    world.takeovers.append(event)
                    if annulus and world.first_conflict_frame<0:
                        world.first_conflict_frame = world.frame
                world.hop_depth[i] = world.hop_depth[j]+1
                world.trigger_source[i] = j
                event.update(source=int(j),hop=int(world.hop_depth[i]))
    with patch.object(cls,method,check):
        yield


@contextmanager
def gate(domain,cfg,limit=1,quantiles=None):
    with (
        patch.object(cp,"predictor",predictor),
        cp.gate(domain,cfg),
        high_gate(cfg,limit) if domain=="highD" else curved_gate(domain,cfg,limit,quantiles),
    ):
        yield


@contextmanager
def round_ramp():
    """Apply the transition to the controller output before physical constraints."""
    original = policy.roundabout

    @contextmanager
    def transition(variant,shift,forced):
        step, native = ring.World.step, ring.autonomous
        current = None
        def run(world,*args,**kwargs):
            nonlocal current
            current = world
            return step(world,*args,**kwargs)

        def smooth(vehicles,values,slot,scene,npc,limit,present):
            action = native(vehicles,values,slot,scene,npc,limit,present)
            world = current
            if slot not in world.styles or npc is not world.styles[slot]["model"]:
                return action
            first = world.styles[slot]["frame"]
            previous = world.commands[world.frame-1,slot] if world.frame else np.zeros(2)
            return policy.ramp(np.asarray(action),previous,world.frame-first)

        with patch.object(ring.World,"step",run), patch.object(ring,"autonomous",smooth), original(variant,shift,forced):
            yield
    with patch.object(policy,"roundabout",transition):
        yield


def high_sources(context,controller,limit):
    """Reference columns are x, y, speed, heading, acceleration, yaw rate."""
    active = torch.zeros_like(context.current_valid)
    active[:,0] = True
    if limit>1 and controller.owned.any():
        ref = controller.m2_inputs[0][:,context.response_index]
        assert ref.shape==(*controller.owned.shape,6)
        current = context.current[:,1:]
        dx = (current[...,:2]-ref[...,:2]).norm(dim=-1)
        dv = (current[...,2:4].norm(dim=-1)-ref[...,2]).abs()
        active[:,1:] = controller.owned & context.current_valid[:,1:] & (controller.hop_depth[:,1:]<limit) & ((dx>=.25)|(dv>=.25))
    return active


def causal_interactions(scores,depth,limit,active):
    raw,influence,event_time = scores
    batch = torch.arange(len(depth),device=depth.device)[:,None,None]
    index = influence.clamp_min(0)
    hops = depth[batch,index]
    keep = (influence==0) | ((influence>0)&active[batch,index]&(hops>=1)&(hops<limit))
    return torch.where(keep,raw,0.),torch.where(keep,influence,-1),torch.where(keep,event_time,-1.)


def high_forecast(context,n,active):
    b,slots = active.shape
    history = context.history[:,-fc.HISTORY:].cpu().numpy().transpose(0,2,1,3)
    seen = context.history_valid[:,-fc.HISTORY:].cpu().numpy().transpose(0,2,1)
    poses = np.stack((history[...,0],history[...,1],np.arctan2(history[...,3],history[...,2]),
                      np.hypot(history[...,2],history[...,3])),-1).reshape(b*slots,-1,4)
    targets = np.flatnonzero(active.cpu().numpy())
    output = fc.predict(predictor("highD"),poses,seen.reshape(b*slots,-1),np.arange(b).repeat(slots),
                        n,context.vehicle_dimensions.cpu().numpy().astype(float).reshape(-1,2),targets=targets)
    return output[targets%slots==0],[(int(k//slots),int(k%slots),v) for k,v in zip(targets,output) if k%slots]


def high_conflicts(context,owned,inputs,cfg,outputs,forecasts):
    score,times,influence = outputs
    ref,tracking,roads,_ = inputs
    f = context.response_index
    states = context.current.cpu().numpy().astype(float)
    dims = context.vehicle_dimensions.cpu().numpy().astype(float)
    base = context.base_actions[:,0].cpu().numpy()
    params = context.cfg
    bounds = params.min_acceleration_mps2,params.max_acceleration_mps2,params.max_yaw_rate_rps
    gains = tracking.longitudinal_frequency,tracking.lateral_frequency
    eligible = (context.current_valid[:,1:]&~owned&~score.bool()).cpu().numpy()
    count = hits = 0
    for b,j,actual in forecasts:
        n = len(actual)
        horizon = n*fc.DT
        indices = np.minimum(np.arange(f+1,f+1+n),ref.shape[1]-1)
        prior = ref[b,indices,j-1].cpu().numpy()[:,[0,1,3]].astype(float)
        assert len(prior)==n
        radius = np.linalg.norm(dims[b,j])/2+cfg.q*actual[:,4:].max()
        for k in np.flatnonzero(eligible[b]):
            i = k+1
            reach = np.linalg.norm(states[b,i,2:4])*horizon+.5*bounds[1]*horizon**2
            near = np.linalg.norm(actual[:,:2]-states[b,i,:2],axis=-1).min()
            if near>reach+radius+np.linalg.norm(dims[b,i])/2+1e-6:
                continue
            commands = np.empty((n,2))
            commands[0] = base[b,k]
            other = cp.straight.integrate(states[b,i],commands,ref[b,f:f+n,k].cpu().numpy(),gains,bounds,
                                          (0.,0.),float(min(roads[b].lane_widths)))[0]
            count+=1
            if fc.conflict(prior,actual,other,dims[b,j],dims[b,i],cfg.q,cfg.eta):
                score[b,k],times[b,k],influence[b,k] = 1.,0.,j
                eligible[b,k] = False
                hits+=1
    return count,hits


@contextmanager
def high_gate(cfg,limit):
    takeover = cp.straight.takeover
    original = takeover.TakeoverController.forward
    native_scores = cp.high_scores
    controller = None

    def predict(context,n):
        controller.active_sources = high_sources(context,controller,limit)
        ego,controller.npc_forecasts = high_forecast(context,n,controller.active_sources)
        return ego

    def scores(context,owned,inputs,config,record,pred_ego=None):
        outputs,count,hits = native_scores(context,owned,inputs,config,record,pred_ego)
        if controller.npc_forecasts:
            extra,added = high_conflicts(context,owned,inputs,cfg,outputs,controller.npc_forecasts)
            count+=extra
            hits+=added
        return outputs,count,hits

    def interactions(*args):
        result = cp.straight.plan.interaction_scores(*args)
        return causal_interactions(result,controller.hop_depth,limit,controller.active_sources)

    def run(obj,context,**kwargs):
        nonlocal controller
        controller = obj
        f = context.response_index
        if not f:
            obj.hop_depth = torch.full_like(context.current_valid,-1,dtype=torch.long)
            obj.trigger_source = obj.hop_depth.clone()
            obj.hop_depth[:,0] = 0
            obj.events = []
            obj.active_sources = context.current_valid.clone()
            obj.npc_forecasts = []
        output = original(obj,context,**kwargs)
        for b,k in (obj.admission_frame==f).nonzero().tolist():
            j = int(obj.admission_influencer[b,k])
            assert j>=0 and obj.owned[b,k] and obj.active_sources[b,j]
            hop = int(obj.hop_depth[b,j])+1
            assert 1<=hop<=limit
            obj.hop_depth[b,k+1]=hop
            obj.trigger_source[b,k+1]=j
            obj.events.append(dict(batch=b,frame=f,slot=k+1,source=j,hop=hop,paired=int(obj.admission_reason[b,k]) in (1,2)))
        return output

    with (patch.object(cp,"_high_ego_prediction",predict),patch.object(cp,"high_scores",scores),
          patch.object(takeover,"interaction_scores",interactions),patch.object(takeover.TakeoverController,"forward",run)):
        yield


def high_events(trace,controller):
    events = []
    for event in controller.events:
        slot = event["slot"]
        assert event["batch"]==0 and int(controller.admission_frame[0,slot-1])==event["frame"]
        audit = controller.styles[0,slot-1]["audit"]
        events.append(dict(**event,e_soc=audit[0],drift=max(abs(audit[1]-audit[2]),audit[3])))
    assert len(controller.overlaps)==len(trace["commands"])
    return events,any(controller.overlaps)
