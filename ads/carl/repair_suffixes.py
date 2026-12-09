"""One round of safe reached-state suffixes, only on existing keep training roots."""

import time
from dataclasses import asdict,replace
from types import SimpleNamespace

import numpy as np
import torch

from ads.carl.policy import CaRLPolicy
from ads.carl.repair_interaction import corridor_context
from ads.carl.repair_keep import anchor_context, requested_accelerations
from ads.carl.repair_protocol import KEEP,OUTPUT,SEED,SUBSETS,WORK,read,reference,save_once,settings,verify
from ads.carl.repair_train import training_report
from ads.carl.witness import execute_commands,save_commands
from ads.common.environment import PolicyEnvironment
from ads.common.evaluation import EpisodeResult,summarise_trace
from ads.common.expert import CandidateController,TeacherEnvironment
from ads.common.instances import GeneratedInstance,json_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.reporting import write_json
from ads.common.witness import _finish,solve
from ads.diffusion_planner.reached_states import capture,restore,ReachedCalls
from ads.common.world import FrozenWorldFactory
from tools.evt import GPDTailModel


def collect(instance,policy,factory,evt,snapshot_path):
    context=PolicyRandomContext("carl",SEED,"search",instance.instance_hash)
    policy.reset(context)
    env=PolicyEnvironment("carl",[instance],factory,purpose="repair",random_events=False)
    observation,info=env.reset()
    terminated,truncated,reward=env.initial_failure,False,0.
    snapshots={}
    constraints={}
    start=time.perf_counter()
    while not(terminated or truncated):
        frame=int(env.world.reference_index)
        snapshots[frame]=capture(env,policy)
        event = instance.event
        constraint, _ = corridor_context(event.valid, event.vehicle_dimensions, env._states())
        constraints[frame]=constraint
        action,_=policy.predict(observation)
        observation,value,terminated,truncated,info=env.step(action)
        reward+=value
    result=summarise_trace(instance,env.physics_states,env.physics_controls,env.physics_diagnostics,info,
                             evt_model=evt,reward=reward,elapsed_s=time.perf_counter()-start)
    eligible=[f for f,c in constraints.items() if 5<=f<=len(result.states)-26 and following_constraint(c)]
    frame=(max(eligible) if result.failure else min(eligible)) if eligible else None
    result.record.update(policy_stream_id=context.identity,policy_random_mode=context.mode,training_query_frame=frame)
    if frame is not None:
        torch.save(snapshots[frame],snapshot_path)
        result.record["snapshot"]=reference(snapshot_path)
        result.record["query_constraint"]=constraints[frame]
    return result


def following_constraint(context):
    gap, closing, ttc = (context[key] for key in ('gap_m', 'closing_mps', 'ttc_s'))
    return gap is not None and ((gap < 35. and closing > .3) or (ttc is not None and ttc <= 8.))


def expert_suffix(instance,factory,snapshot,candidate):
    env=TeacherEnvironment(instance,factory,candidate)
    env.reset()
    # Only the observation/controller interface changes; all world/history/prefix state is restored.
    compatible={**snapshot,"algorithm":"diffusion_planner"}
    restore(env,compatible)
    controller=CandidateController(instance.event,candidate)
    ego=env._states()[0]
    controller.start_y=float(ego[1])
    controller.initial_speed=float(np.linalg.norm(ego[2:4]))
    env.controller=controller
    terminated,truncated,reward=False,False,0.
    info={}
    while not(terminated or truncated):
        _,value,terminated,truncated,info=env.step(0)
        reward+=value
    return _finish(instance,env,candidate,terminated,info,reward,allow_stop=True)


def one(row,policy,factory,evt,model):
    instance=GeneratedInstance.load(verify(row["instance"]))
    directory=WORK/"suffixes"/instance.instance_hash
    directory.mkdir(parents=True,exist_ok=True)
    target=directory/"report.json"
    if target.exists():
        report=read(target)
        if report["model"]!=model:
            raise ValueError("Reached-state round belongs to another initial student")
        return report
    calls=ReachedCalls(directory,instance,128)
    result=calls.call("ads",lambda stem:collect(instance,policy,factory,evt,directory/"snapshot.pth"))
    frame=result.record["training_query_frame"]
    report=dict(instance_id=instance.instance_hash,root=instance.root_sample_id,instance=row["instance"],
                 model=model,learner=result.record,qualified=False)
    if frame is not None:
        snapshot=torch.load(verify(result.record["snapshot"]),map_location="cpu",weights_only=False)
        def replay(stem):
            env=PolicyEnvironment("carl",[instance],factory,purpose="repair",random_events=False)
            env.reset()
            obs=restore(env,snapshot,policy)
            env.step(policy.predict(obs)[0])
            states=np.asarray(env.physics_states,np.float32)
            controls=np.asarray(env.physics_controls,np.float32)
            np.testing.assert_array_equal(states,result.states[:len(states)])
            np.testing.assert_array_equal(controls,result.controls[:len(controls)])
            return EpisodeResult(instance,dict(snapshot_replay_bitwise_equal=True),states,controls,env.physics_diagnostics)
        calls.call("ads",replay,start=frame,request=dict(snapshot=result.record["snapshot"]))
        virtual=SimpleNamespace(event=replace(instance.event,initial_states=np.asarray(snapshot["runtime"]["physics_states"][-1])))
        saved={}
        def track(witness):
            def execute(stem):
                result=execute_commands(instance,factory,witness.execution.candidate,snapshot=snapshot)
                if result.success:
                    labels=save_commands(directory/"labels.npz",result.samples)
                    saved.update(tensors=labels,frame_ids=[s["frame_id"] for s in result.samples])
                return result
            return calls.call("tracking",execute,start=frame,request=asdict(witness.execution.candidate))
        solution=solve(virtual,failed=result.failure,require_labels=True,
             execute=lambda candidate:calls.call("witness",lambda stem:expert_suffix(instance,factory,snapshot,candidate),
                                                  start=frame,request=asdict(candidate)),track=track,cap=128)
        report.update(status=solution.status,qualified=solution.qualified,query_frame=frame)
        if solution.qualified:
            # Resume may have loaded the settled tracker without invoking its callback.
            if not saved:
                tensors=directory/"labels.npz"
                with np.load(tensors) as z:
                    saved=dict(tensors=reference(tensors),frame_ids=z["frame_id"].tolist())
            front, interaction = anchor_context(instance.event, solution.tracking.states, saved['frame_ids'])
            with np.load(verify(saved['tensors'])) as data:
                requested = requested_accelerations(data['Y'], data['X/measurements'])
            eligible = np.asarray([following_constraint(context) for context in front]) & (requested <= -.4)
            labels_path = directory/'contextual_labels.npz'
            np.savez_compressed(labels_path, interaction=interaction, eligible=eligible)
            saved['anchor_labels'] = reference(labels_path)
            report.update(**saved, anchors=int(eligible.sum()), qualified=bool(eligible.any()),
                          full_window_safe=True)
            if not report['qualified']:
                report['status'] = 'safe_suffix_without_following_braking_anchors'
    report["resources"]=calls.verify()
    write_json(target,report)
    return report


def run():
    torch.set_num_threads(1)
    initial=read(training_report(SUBSETS[1], "initial", False))
    model=initial["candidate"]
    policy=CaRLPolicy.load(verify(model),device="cuda")
    cfg=settings()
    factory=FrozenWorldFactory(cfg["world_config"],device="cpu")
    evt=GPDTailModel.from_dict(read(cfg["evt_model"]))
    pool=read(KEEP)["training"]
    pool=sorted(pool,key=lambda r:json_hash([SEED,r["root"]]))
    # Fixed existing training roots; selection never reads development/final outcomes.
    chosen=[]
    seen=set()
    for row in pool:
        if row['root'] in seen:
            continue
        instance=GeneratedInstance.load(verify(row["instance"]))
        event = instance.event
        context, _ = corridor_context(event.valid, event.vehicle_dimensions, event.initial_states)
        if context["gap_m"] is not None and context["gap_m"]<35.:
            chosen.append(row)
            seen.add(row['root'])
        if len(chosen)==256:break
    if len(chosen) < 256:
        raise ValueError("The reached-state round requires 256 keep training roots")
    save_once(OUTPUT/"suffixes/protocol.json",dict(model=model,rounds=1,roots=[r["root"] for r in chosen],
               selection="seeded keep-training roots with a visible initial front gap below 35 m",per_case_call_cap=128))
    rows=[]
    for i,row in enumerate(chosen,1):
        rows.append(one(row,policy,factory,evt,model))
        print(f"suffixes {i}/{len(chosen)}, qualified={sum(r['qualified'] for r in rows)}",flush=True)
    safe=[r for r in rows if r["qualified"]]
    if sum(r["anchors"] for r in safe)<8:
        raise ValueError("Insufficient verified reached-state suffix anchors for the fixed eight-sample quota")
    save_once(OUTPUT/"suffixes/materials.json",dict(model=model,rounds=1,entries=safe,reports=rows))


if __name__=="__main__":
    run()
