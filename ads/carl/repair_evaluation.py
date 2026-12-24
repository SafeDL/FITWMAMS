"""Resumable CaRL execution and paired outcome comparisons."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ads.carl.policy import CaRLPolicy
from ads.carl.repair_protocol import OUTPUT, SEED, read, reference, settings, verify
from ads.common.evaluation import WorldEvaluator
from ads.common.instances import GeneratedInstance, UsageLedger, array_hash
from ads.common.reporting import write_json
from ads.common.world import FrozenWorldFactory
from ads.failure_search.paired_statistics import binary_summary
from hierarchical_world_model.src.qualification import execution_qualification
from tools.evt import GPDTailModel


def initialize(model_path,purpose):
    global policy,factory,evt,current_model,current_purpose,ledger
    torch.set_num_threads(1)
    cfg=settings()
    current_model=reference(model_path)
    current_purpose=purpose
    if purpose=='final_test':
        frozen=read(OUTPUT/'independent/freeze.json')
        if current_model not in frozen['models'].values():raise ValueError('Final policy is outside the frozen model matrix')
        for ref in [*frozen['sources'],*frozen['world']['files']]:verify(ref)
    if Path(model_path).suffix == '.json':
        from ads.carl.front_brake_policy import CaRLFrontBrakePolicy
        policy=CaRLFrontBrakePolicy.load(model_path,device='cuda')
    else:
        policy=CaRLPolicy.load(model_path,device="cuda")
    factory=FrozenWorldFactory(cfg["world_config"],device="cpu")
    evt=GPDTailModel.from_dict(read(cfg["evt_model"]))
    ledger=UsageLedger(OUTPUT/("independent" if purpose=="final_test" else "development")/"usage.sqlite")


def execute(job):
    identity,directory=job
    path=Path(directory)/(identity["instance_id"]+".json")
    if path.exists():
        row=read(path)
        if row["model"]!=current_model or row["input"]!=identity:
            raise ValueError("Cached outcome belongs to another model/input")
        verify(row["trace"])
        return row
    verify(dict(path=identity["path"],sha256=identity["file_sha256"]))
    instance=GeneratedInstance.load(identity["path"])
    if (instance.instance_hash!=identity["instance_id"] or instance.root_sample_id!=identity["root"]
            or array_hash(instance.event.exogenous_state.as_dict(),{})!=identity["exogenous_sha256"]):
        raise ValueError("Instance identity or exogenous realization changed")
    result=WorldEvaluator(policy,"carl",factory,evt,purpose=current_purpose,seed=SEED,ledger=ledger)(instance)
    record=result.record
    q=execution_qualification(instance.event,result.states,result.diagnostics)
    if not record["numerical_valid"] or not record["environment_valid"]:
        raise ValueError("Invalid evaluation execution")
    if not record["safety_failure"] and record["physics_steps"]!=len(instance.event.soft_reference):
        raise ValueError("Incomplete safe execution")
    record.update(collision_or_offroad=bool(record["collision"] or record["offroad"]),full_traffic_safe=q["qualified"],
                  policy_decisions=int(policy.decision),
                  front_brake_retained_decisions=int(getattr(policy,'retained_decisions',0)))
    path.parent.mkdir(parents=True,exist_ok=True)
    trace=path.with_suffix(".npz")
    arrays=dict(states=result.states,controls=result.controls)
    if result.diagnostics:
        arrays.update({"diagnostic_"+k:np.stack([d[k] for d in result.diagnostics]) for k in result.diagnostics[0]})
    np.savez_compressed(trace,**arrays)
    row=dict(input=identity,model=current_model,record=record,trace=reference(trace),qualification=q)
    write_json(path,row)
    return row


def evaluate(identities,model,directory,*,purpose,workers=8):
    rows=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize,initargs=(str(model),purpose)) as pool:
        for i,row in enumerate(pool.map(execute,[(r,str(directory)) for r in identities],chunksize=1),1):
            rows.append(row)
            if i%128==0 or i==len(identities):
                print(f"{directory}: {i}/{len(identities)}, collisions={sum(r['record']['collision'] for r in rows)}",flush=True)
    return rows


def compare(before,after):
    if len(before)!=len(after) or not before:
        raise ValueError("Missing policy pairs")
    for a,b in zip(before,after,strict=True):
        if a["input"]!=b["input"] or a["record"]["policy_stream_id"]!=b["record"]["policy_stream_id"]:
            raise ValueError("Paired initial instance/noise mismatch")
    roots={r['input']['root'] for r in before}
    metrics={}
    for k in ("collision","offroad","collision_or_offroad","stalled","avoidable_stop"):
        old=np.array([r['record'][k] for r in before],bool)
        new=np.array([r['record'][k] for r in after],bool)
        if len(roots)==len(before):
            metrics[k]=binary_summary(old,new)
            summary=metrics[k]
            summary.update(persistent=summary["before"]-summary["repaired"],
                           both_safe=len(old)-summary["before"]-summary["added"],
                           relative_reduction=(summary["before"]-summary["after"])/summary["before"]
                           if summary["before"] else None)
        else:
            # Search variants share roots. They are descriptive known-danger
            # cases, not additional IID units for a binomial confidence bound.
            metrics[k]=dict(n_related_instances=len(before),independent_roots=len(roots),
                before=int(old.sum()),after=int(new.sum()),added=int((~old&new).sum()),repaired=int((old&~new).sum()),
                difference_after_minus_before=float(new.mean()-old.mean()),inference='descriptive_related_variants')
    safe=[(a,b) for a,b in zip(before,after,strict=True) if a['record']['full_traffic_safe']]
    metrics['safe_progress_instances']=len(safe)
    metrics["safe_progress_median_delta_m"]=float(np.median([b["record"]["progress_m"]-a["record"]["progress_m"] for a,b in safe])) if safe else None
    tags = sorted({row['record'].get('interaction_type', 'unknown')
                   for row in (*before, *after) if row['record']['collision']} | {'front_tracking'})
    strata = {}
    for tag in tags:
        flags = [[r['record']['collision'] and r['record'].get('interaction_type','unknown') == tag
                  for r in rows] for rows in (before, after)]
        old, new = np.asarray(flags, dtype=bool)
        strata[tag] = dict(before=int(old.sum()), after=int(new.sum()),
                           added=int((~old & new).sum()), repaired=int((old & ~new).sum()))
    metrics['collision_by_interaction'] = strata
    return metrics


def dangerous_identities(subset):
    split=read(OUTPUT/"materials/annotated_split.json")
    result=[]
    for row in read(verify(split["banks"][subset+"/validation"]))["entries"]:
        result.append(dict(instance_id=row["instance_id"],root=row["root_id"],path=row["instance_path"],
                            file_sha256=row["instance_sha256"],exogenous_sha256=row["exogenous_sha256"]))
    return result


