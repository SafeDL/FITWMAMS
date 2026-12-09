"""Frozen-world migration equivalence and outcome-blind identity isolation."""

import ast
import json
import os
import sqlite3
import subprocess
import hashlib
from pathlib import Path

import numpy as np
import torch

from ads.carl.policy import CaRLPolicy
from ads.carl.repair_protocol import ARCHIVE,HIGH_D_RESULTS,INPUTS,KEEP,OFFICIAL,OUTPUT,SEED,WORK,read,reference,save_once,settings,verify
from ads.common.evaluation import WorldEvaluator
from ads.common.instances import GeneratedInstance,array_hash,json_hash
from ads.common.world import FrozenWorldFactory
from ads.search.paired_audit import checked_trace
from tools.evt import GPDTailModel


def world():
    import pandas as pd
    torch.set_num_threads(1)
    snapshot=ARCHIVE/"search/source_snapshot"
    import yaml
    archived_config=subprocess.check_output(["git","show","HEAD:hierarchical_world_model/config.yaml"])
    expected=read(ARCHIVE/"cohorts/sealed.json")["world_assets"]["tail_generated"]["world_config"]
    if hashlib.sha256(archived_config).hexdigest()!=expected:
        raise ValueError("Git config is not the archived frozen config")
    old_config=yaml.safe_load(archived_config)
    current_config=yaml.safe_load(Path("hierarchical_world_model/config.yaml").read_text())
    if {k:v for k,v in old_config.items() if k!="paths"}!={k:v for k,v in current_config.items() if k!="paths"}:
        raise ValueError("World parameters changed beyond filesystem locations")
    changed_paths={k for k in old_config["paths"] if old_config["paths"][k]!=current_config["paths"][k]}
    if changed_paths!={"sequence_cache_dir","source_schema"}:
        raise ValueError("Unexpected world asset path amendments")
    save_once(OUTPUT/"diagnostics/world_config_compatibility.json",dict(
        archived_sha256=expected,current=reference("hierarchical_world_model/config.yaml"),
        unchanged_nonpath_parameters=True,changed_paths=sorted(changed_paths)))
    names=["ads/common/"+n+".py" for n in ("control","environment","world","observations","safety","randomness","expert")]
    names += ["ads/carl/policy.py","ads/carl/witness.py"]
    names += ["hierarchical_world_model/src/"+n+".py" for n in ("highway","takeover","tracking","reaction_controller","core/dynamics")]
    sources={}
    for name in names:
        old,current=snapshot/name,Path(name)
        text=old.read_text().replace("process_highD","process_dataset")
        current_ast=ast.parse(current.read_text())
        if name=='ads/common/observations.py':
            current_ast.body=[node for node in current_ast.body
                              if not isinstance(node,ast.ClassDef) or node.name!='CaRLObservation']
            class NativeTensors(ast.NodeTransformer):
                def visit_Call(self,node):
                    self.generic_visit(node)
                    if isinstance(node.func,ast.Name) and node.func.id=='CaRLObservation':
                        return node.args[0]
                    return node
            current_ast=NativeTensors().visit(current_ast)
        if ast.dump(ast.parse(text))!=ast.dump(current_ast):
            raise ValueError(f"Frozen execution logic differs: {name}")
        sources[name]=dict(archived=reference(old),current=reference(current),
                          native_tensor_and_execution_logic_equal=True,
                          metadata_amendment='Current CausalScene attribute only; actor dictionary arrays unchanged'
                          if name=='ads/common/observations.py' else None)
    cfg=settings()
    evaluator=WorldEvaluator(CaRLPolicy.load(OFFICIAL,device="cuda"),"carl",
          FrozenWorldFactory(cfg["world_config"],device="cpu"),GPDTailModel.from_dict(read(cfg["evt_model"])),purpose="search",seed=SEED)
    records=pd.read_csv(ARCHIVE/"carl/comparison/outputs.csv")
    chosen=records[records.method=="allocated"].sort_values("source_attempt").groupby("repetition").head(4)
    proofs=[]
    for row in chosen.itertuples():
        stem=Path(row.source_attempt)
        instance=GeneratedInstance.load(stem/"instance.npz")
        _,states,controls,_=checked_trace(stem,"original",instance)
        actual=evaluator(instance)
        np.testing.assert_array_equal(actual.states,states)
        np.testing.assert_array_equal(actual.controls,controls)
        proofs.append(dict(instance_id=instance.instance_hash,all_states_bitwise_equal=True,ego_controls_bitwise_equal=True))
    save_once(OUTPUT/"diagnostics/world_compatibility.json",dict(
        sources=sources,replay_proofs=proofs,official=reference(OFFICIAL),
        shared_evaluation_amendment="Only artifact path/identity validation changed in load_shared_components; fitted parameters unchanged",
        config_amendment="Only sequence cache/schema filesystem locations changed; dynamics/tracking/takeover settings unchanged",
        identity_note="Archive world/source digests preserved; current migration digests recorded separately"))


def final_identities():
    seal=read(OUTPUT/"cohorts/sealed.json")
    rows=[r for ref in seal["purpose_manifests"]["final_test"].values() for r in read(verify(ref))]
    tokens={k:{r[k] for r in rows} for k in ("instance_id","root","exogenous_sha256")}
    if len(rows)!=10000 or any(len(v)!=10000 for v in tokens.values()):
        raise ValueError("Final panels are not 10,000 independent inputs")
    return rows,tokens


def isolation(*,include_materials=True):
    final,protected=final_identities()
    counts={}
    def check(row):
        if (row["instance_id"] in protected["instance_id"] or row.get("parent") in protected["instance_id"]
                or row["root"] in protected["root"] or row["exogenous_sha256"] in protected["exogenous_sha256"]):
            raise ValueError(f"Final holdout overlaps a historical/training input: {row['instance_id']}")
    # All historical policies/roles, with the new final ledger excluded on resumptions.
    ledgers=[]
    generation_registrations=[]
    for directory,children,files in os.walk(HIGH_D_RESULTS):
        children[:]=[n for n in children if n not in ("attempts","source_snapshot","instances","executions","samples")]
        if "usage.sqlite" not in files or Path(directory)==OUTPUT/"independent":continue
        p=Path(directory)/"usage.sqlite"
        with sqlite3.connect(f"{p.resolve().as_uri()}?mode=ro",uri=True) as db:
            for identity,group in db.execute('SELECT identity,group_name FROM usage'):
                overlaps=((identity.startswith('root:') and identity[5:] in protected['root'])
                          or (identity.startswith('instance:') and identity[9:] in protected['instance_id']))
                if overlaps:
                    raise ValueError(f'Final identity already used in a historical ledger: {p} {identity}')
        ledgers.append(reference(p))
    generation=WORK/'cohorts/usage.sqlite'
    expected={('root:'+r['root'],'test') for r in final}|{('instance:'+r['instance_id'],'test') for r in final}
    with sqlite3.connect(f"{generation.resolve().as_uri()}?mode=ro",uri=True) as db:
        registered=set(db.execute('SELECT identity,group_name FROM usage'))
        roles=set(db.execute('SELECT root,purpose FROM roles'))
    if registered!=expected or roles!={(r['root'],'final_test') for r in final}:
        raise ValueError('Generation registrations differ from the 10,000 sealed roots and instances')
    generation_registrations.append(dict(ledger=reference(generation),identity_rows=len(registered),
        interpretation='InstanceStore generation registration; policy execution ledger is separate'))
    journals=list(ARCHIVE.glob("*/repeat_*/*/search/attempts.jsonl"))
    prior=HIGH_D_RESULTS / "training_inputs"
    journals+=list(prior.glob("full_budget_search/repeat_*/search/attempts.jsonl"))
    journals+=list(OUTPUT.glob("acquisition/root_conditioned/*/repeat_*/search/attempts.jsonl"))
    journals+=list(OUTPUT.glob("cost_matched_search/carl/repeat_*/*/search/attempts.jsonl"))
    journals+=list(OUTPUT.glob("root_conditioned_search/carl/repeat_*/*/search/attempts.jsonl"))
    for journal in journals:
        count=0
        for line in journal.read_text().splitlines():
            a=json.loads(line)
            if not a.get("instance_id"):continue
            p=journal.parent/"attempts"/f"{a['attempt']:06d}"/"instance.npz"
            instance=GeneratedInstance.load(p)
            check(dict(instance_id=instance.instance_hash,parent=instance.parent_id,root=instance.root_sample_id,
                        exogenous_sha256=array_hash(instance.event.exogenous_state.as_dict(),{})))
            count+=1
        counts[str(journal)]=count
    # The original guided archive and older retention populations are part of
    # search/training history too, even when their roots have different asset tags.
    history=prior / "baseline_corrections/sources.json"
    early=read(history)
    for path in early['paths'].values():
        instance=GeneratedInstance.load(path)
        check(dict(instance_id=instance.instance_hash,parent=instance.parent_id,root=instance.root_sample_id,
                   exogenous_sha256=array_hash(instance.event.exogenous_state.as_dict(),{})))
    counts['historical_guided_search']=len(early['paths'])
    inventory=HIGH_D_RESULTS / "diffusion_planner/repair/materials/keep_inventory.json"
    older_keep=read(inventory)
    for r in older_keep['rows']:
        check(dict(instance_id=r['instance'],parent=r['parent'],root=r['root'],exogenous_sha256=r['exogenous']))
    counts['historical_keep_inventory']=len(older_keep['rows'])
    original_keep=read(prior/'full_budget_materials/successful_keep.json')
    for path,digest in original_keep['identity_manifests'].items():
        rows=read(verify(dict(path=path,sha256=digest)))
        for row in rows:check(row)
        counts[path]=len(rows)
    # Include later Diffusion Planner development/final inputs. Merely reading
    # the identities is outcome blind and never executes the CaRL final panel.
    seal_paths=[ARCHIVE/'cohorts/sealed.json',
                *(HIGH_D_RESULTS / "diffusion_planner/repair").rglob('sealed.json')]
    for seal_path in seal_paths:
        other=read(seal_path)
        for role in other.get('purpose_manifests',{}).values():
            for ref in role.values():
                rows=read(verify(ref))
                for row in rows:check(row)
                counts[ref['path']]=len(rows)
    if include_materials:
        keep=read(KEEP)
        keep_exo=set()
        keep_rows=[read(p) for p in (INPUTS/'keep/executions').glob('*.json')]
        if len(keep_rows)!=keep['candidate_inputs']:
            raise ValueError('Keep execution history is incomplete')
        for row in keep_rows:
            instance=GeneratedInstance.load(verify(row["instance"]))
            external=array_hash(instance.event.exogenous_state.as_dict(),{})
            if row['qualified']:keep_exo.add(external)
            check(dict(instance_id=instance.instance_hash,parent=instance.parent_id,root=instance.root_sample_id,
                        exogenous_sha256=external))
        counts['all_keep_candidate_executions']=len(keep_rows)
        counts["qualified_keep"]=keep["safe_instances"]
        if len([r for r in keep_rows if r['qualified']])!=keep['safe_instances']:
            raise ValueError('Keep bank omits or invents safe executions')
        # Prove keep roots and complete realizations are also separate from both correction banks and dev inputs.
        split=read(OUTPUT/"materials/split.json")
        roots={r["root_id"] for ref in split["banks"].values() for r in read(verify(ref))["entries"]}
        correction_exo={r["exogenous_sha256"] for ref in split["banks"].values() for r in read(verify(ref))["entries"]}
        if any(r["root"] in roots for r in (*keep["training"],*keep["validation"])):
            raise ValueError("Keep roots intersect correction banks")
        if keep_exo & correction_exo:
            raise ValueError("Keep exogenous realizations intersect correction banks")
        for ref in read(ARCHIVE/"cohorts/sealed.json")["purpose_manifests"]["development"].values():
            for row in read(verify(ref)):
                check(row)
                if row["root"] in {r["root"] for r in (*keep["training"],*keep["validation"])} or row["exogenous_sha256"] in keep_exo:
                    raise ValueError("Keep material intersects development inputs")
    report=dict(final_instances=len(final),final_roots=len(protected["root"]),final_exogenous=len(protected["exogenous_sha256"]),
                 shared=0,history_inputs=counts,usage_ledgers=ledgers,source_generation_registrations=generation_registrations,
                 cohorts=reference(OUTPUT/"cohorts/sealed.json"))
    return report


def executions():
    """Recompute qualification for every final trace without any policy calls."""
    from collections import Counter
    from ads.carl.repair_independent import ARMS, DIRECTORY, EXECUTIONS
    from ads.common.randomness import PolicyRandomContext
    from ads.common.physical_identity import physical_hash
    from hierarchical_world_model.src.qualification import execution_qualification
    freeze=read(DIRECTORY/'freeze.json')
    for ref in [*freeze['sources'], *freeze['world']['files'], *freeze['models'].values()]:
        verify(ref)
    seal=read(verify(freeze['cohorts']))
    split=read(OUTPUT/'materials/annotated_split.json')
    fitted_physical={}
    for ref in split['banks'].values():
        for row in read(verify(ref))['entries']:
            for key in ('failure_physical_hash','safe_physical_hash','expert_safe_physical_hash'):
                fitted_physical[row[key]]=row['instance_id']
    for domain in ('keep','suffix'):
        index=read(OUTPUT/'materials'/(domain+'_isolation.json'))
        fitted_physical.update({h:i for i,h in index['physical_hashes'].items()})
    counts={}
    physical_overlaps=[]
    for kind, manifest in seal['purpose_manifests']['final_test'].items():
        identities=read(verify(manifest))
        panel={arm:Counter() for arm in ARMS}
        for index,identity in enumerate(identities,1):
            verify(dict(path=identity['path'],sha256=identity['file_sha256']))
            instance=GeneratedInstance.load(identity['path'])
            expected_stream=PolicyRandomContext('carl',SEED,'final_test',identity['instance_id']).identity
            for arm in ARMS:
                row=read(EXECUTIONS/kind/arm/(identity['instance_id']+'.json'))
                if row['input']!=identity or row['model']!=freeze['models'][arm]:
                    raise ValueError('Trace has a different input or policy')
                record=row['record']
                if record['policy_stream_id']!=expected_stream or record['assets_hash']!=json_hash(instance.assets):
                    raise ValueError('Trace has a different random stream or world')
                with np.load(verify(row['trace'])) as data:
                    states,controls=data['states'],data['controls']
                    np.testing.assert_array_equal(states[0],instance.event.initial_states)
                    steps=len(controls)
                    if (len(states)!=steps+1 or steps!=record['physics_steps'] or steps>149
                            or not np.isfinite(states).all() or not np.isfinite(controls).all()
                            or (np.abs(controls[:,1])>.60001).any()
                            or (controls[:,0]<-8.00001).any() or (controls[:,0]>4.00001).any()):
                        raise ValueError('Invalid physical trajectory or request bounds')
                    if steps<149 and not record['safety_failure']:
                        raise ValueError('Safe trace terminated before the complete window')
                    decisions=record['policy_decisions']
                    retained=record['front_brake_retained_decisions']
                    if decisions!=(steps+4)//5 or not 0<=retained<=decisions or (arm=='official' and retained):
                        raise ValueError('Decision or braking-retention counters differ from the execution window')
                    diagnostic={key:data['diagnostic_'+key] for key in ('crashed','offroad')}
                    if any(len(a)!=steps for a in diagnostic.values()):
                        raise ValueError('Missing per-step backend flags')
                    qualification=execution_qualification(instance.event,states,[diagnostic])
                    if qualification!=row['qualification'] or qualification['qualified']!=record['full_traffic_safe']:
                        raise ValueError('Stored full-traffic qualification differs from actual trace')
                    if not np.isclose(record['progress_m'],states[-1,0,0]-states[0,0,0],atol=1e-4,rtol=1e-6):
                        raise ValueError('Progress differs from the executed states')
                    actual=physical_hash(instance,states,controls)
                    if actual in fitted_physical:
                        physical_overlaps.append(dict(panel=kind,policy=arm,instance_id=instance.instance_hash,
                                                      physical_hash=actual,material_instance=fitted_physical[actual]))
                panel[arm].update(executions=1,complete_window=int(steps==149),
                                  early_terminated_failure=int(steps<149),full_traffic_safe=int(record['full_traffic_safe']))
            if index%512==0:
                print(f'Trace audit {kind}: {index}/5000 four-policy pairs',flush=True)
        counts.update({kind+'/'+arm:dict(value) for arm,value in panel.items()})
    body=dict(status='passed' if not physical_overlaps else 'independence_violation',
              freeze=reference(DIRECTORY/'freeze.json'),executions=40000,
              material_physical_overlaps=physical_overlaps,
              invalid_executions=0,new_policy_or_simulation_calls=0,per_panel=counts,
              checks=['input_bytes','same_initial_states','policy_and_world_identity','policy_random_stream',
                      'finite_states_and_bounded_requests','complete_safe_windows','all_traffic_geometry_and_backend_flags',
                      'actual_progress','decision_and_braking_retention_counters'])
    save_once(DIRECTORY/'execution_audit.json',body)
    return body


def material_isolation(domain):
    """Check keep/suffix identities and exact supervision against all three banks."""
    from collections import defaultdict
    from ads.common.physical_identity import physical_hash
    split=read(OUTPUT/'materials/annotated_split.json')
    correction=[r for ref in split['banks'].values() for r in read(verify(ref))['entries']]
    ids={r['instance_id'] for r in correction}|{r['parent'] for r in correction if r.get('parent')}
    roots={r['root_id'] for r in correction}
    exo={r['exogenous_sha256'] for r in correction}
    safe={r['safe_physical_hash'] for r in correction}|{r['expert_safe_physical_hash'] for r in correction}
    failure={r['failure_physical_hash'] for r in correction}
    prefix=defaultdict(set)
    for row in correction:
        with np.load(verify(row['tensors'])) as data:
            for i,(measurements,action) in enumerate(zip(data['X/measurements'],data['Y'],strict=True)):
                key=array_hash(dict(measurements=measurements,action=action),{})
                prefix[key].add(row['anchor_exact'][i])
    if domain=='keep':
        source=KEEP
        bank=read(source)
        entries=[*bank['training'],*bank['validation']]
    elif domain=='suffix':
        source=OUTPUT/'suffixes/materials.json'
        entries=read(source)['entries']
    else:
        raise ValueError('Expected keep or suffix')
    anchors=refinements=0
    physical={}
    for index,row in enumerate(entries,1):
        instance=GeneratedInstance.load(verify(row['instance']))
        external=array_hash(instance.event.exogenous_state.as_dict(),{})
        if (instance.instance_hash in ids or instance.parent_id in ids
                or instance.root_sample_id in roots or external in exo):
            raise ValueError('Common retention material overlaps a correction bank identity')
        with np.load(verify(row['tensors'])) as data:
            if domain=='keep':
                actual=physical_hash(instance,data['states'],data['controls'])
            else:
                trace=WORK/'suffixes'/instance.instance_hash/f"call_{row['resources']['call_count']-1:03d}.json"
                metadata=read(trace)
                with np.load(verify(dict(path=metadata['path'],sha256=metadata['sha256']))) as z:
                    actual=physical_hash(instance,z['states'],z['controls'])
            if actual in safe or actual in failure:
                raise ValueError('Common material duplicates a correction physical trajectory')
            physical[row['instance_id']]=actual
            bev=None
            for i,(measurements,action) in enumerate(zip(data['X/measurements'],data['Y'],strict=True)):
                anchors+=1
                key=array_hash(dict(measurements=measurements,action=action),{})
                if key not in prefix:
                    continue
                refinements+=1
                if bev is None:
                    bev=data['X/bev_semantics']
                exact=array_hash(dict(bev_semantics=bev[i],measurements=measurements,action=action),{})
                if exact in prefix[key]:
                    raise ValueError('Common material duplicates an exact correction anchor')
        if index%512==0:
            print(f'{domain} material isolation {index}/{len(entries)}',flush=True)
    body=dict(source=reference(source),split=reference(OUTPUT/'materials/annotated_split.json'),
              instances=len(entries),anchors_checked=anchors,full_anchor_refinements=refinements,
              physical_hashes=physical,
              shared_root_instance_parent_physical_exogenous=0,exact_anchor_overlap=0,exact_sequence_overlap=0,
              exact_anchor_method='Measurements and action are necessary exact-anchor components; compare the full BEV too whenever that prefix matches.',
              exact_sequence_method='No shared exact anchor implies no shared nonempty exact sequence.',
              new_policy_or_simulation_calls=0)
    save_once(OUTPUT/'materials'/(domain+'_isolation.json'),body)
    return body


if __name__=="__main__":
    world()
