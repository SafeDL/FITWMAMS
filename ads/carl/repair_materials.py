"""Verify archived three-way evidence and isolate seven linked identities."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ads.carl.repair_protocol import ACQUISITION, OFFICIAL, OUTPUT, SEARCH, SEED, SUBSETS, WORK, read, reference, save_once, verify
from ads.common.instances import GeneratedInstance, array_hash, file_hash, json_hash
from ads.common.physical_identity import physical_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.witness import valid_search_execution
from ads.search.paired_audit import checked_trace
from ads.search.repair_comparison_materials import command_entry
from hierarchical_world_model.src.qualification import execution_qualification
from tools.artifact_paths import relocate_artifact_references, resolve_artifact_path


def externalize_search():
    """Move settled raw search archives to DATA, retaining frozen metadata bytes."""
    from ads.common.reporting import write_json
    from tools.artifact_paths import MIGRATION_MANIFEST
    trees=[*OUTPUT.glob('cost_matched_search/carl/repeat_*/*/search'),
           *SEARCH.glob('carl/repeat_*/*/search'),
           *OUTPUT.glob('acquisition/root_conditioned/**/search')]
    manifest=read(MIGRATION_MANIFEST)
    mappings=manifest.setdefault('path_mappings',[])
    existing={r['source']:r['destination'] for r in mappings}
    transfers=[]
    retained=[]
    for tree in sorted(set(trees)):
        raw=tree/'attempts'
        if not raw.exists():
            continue
        report=tree.parent/'report.json'
        if not report.exists():
            report=tree.parent/'pause.json'
        if not report.exists():
            raise ValueError('Only committed, audited search archives may be moved')
        evidence=read(report)
        if evidence.get('status')=='closed_material_feasibility_diagnostic_with_unresolved_reservation':
            for name in ('state','resource_header','calls'):
                verify(evidence[name])
            retained.append(dict(search=str(tree),closure=reference(report),
                                 reason='Unsettled reservations remain fully charged; raw diagnostic evidence is retained.'))
            continue
        if evidence['audit']['status']!='passed':
            raise ValueError('Only committed, audited search archives may be moved')
        state=read(tree/'state.json')
        if state['resources']['pending'] is not None or state['status']=='running':
            raise ValueError('An active or reserved call still owns this raw archive')
        relative=raw.relative_to(OUTPUT)
        canonical=str(WORK / 'search_artifacts' / relative)
        destination=resolve_artifact_path(canonical)
        if not destination.is_relative_to(WORK) or destination==raw or raw in destination.parents:
            raise ValueError('Raw search destination is outside the declared DATA work directory')
        if str(raw.resolve()) in existing and existing[str(raw.resolve())]!=canonical:
            raise ValueError('Conflicting search archive location')
        if any(path.is_symlink() for path in raw.rglob('*')):
            raise ValueError('Raw search archive contains a compatibility link')
        shutil.copytree(raw,destination,dirs_exist_ok=True)
        count=size=0
        for source in raw.rglob('*'):
            if source.is_symlink():
                raise ValueError('Raw search archive contains a compatibility link')
            if source.is_file():
                target=destination/source.relative_to(raw)
                if hashlib.sha256(source.read_bytes()).digest()!=hashlib.sha256(target.read_bytes()).digest():
                    raise ValueError('Search archive copy changed file bytes')
                count+=1
                size+=source.stat().st_size
        expected={str(p.relative_to(raw)) for p in raw.rglob('*') if p.is_file()}
        actual={str(p.relative_to(destination)) for p in destination.rglob('*') if p.is_file()}
        if actual!=expected:
            raise ValueError('Search archive destination has missing or unrelated extra files')
        transfers.append(dict(source=str(raw.resolve()),destination=canonical,files=count,bytes=size,
                              verification='All regular file bytes matched before source removal'))
    manifest=read(MIGRATION_MANIFEST)
    mappings=manifest.setdefault('path_mappings',[])
    existing={r['source']:r['destination'] for r in mappings}
    for transfer in transfers:
        if transfer['source'] in existing and existing[transfer['source']]!=transfer['destination']:
            raise ValueError('Search archive mapping changed during the verified copy')
        if transfer['source'] not in existing:
            mappings.append(dict(source=transfer['source'],destination=transfer['destination']))
    # Persist path resolution before removing originals. Frozen JSON/CSV are
    # unchanged; generic readers resolve their recorded paths at runtime.
    temporary=MIGRATION_MANIFEST.with_suffix('.tmp')
    write_json(temporary,manifest)
    temporary.replace(MIGRATION_MANIFEST)
    for transfer in transfers:
        shutil.rmtree(transfer['source'])
    target=OUTPUT/'materials/storage.json'
    if not target.exists():
        save_once(target,dict(status='verified',transfers=transfers,retained_unsettled_diagnostics=retained,
                              frozen_metadata_unchanged=True,compatibility_symlinks=0,
                              new_policy_or_simulation_calls=0))
    return read(target)


def coverage():
    """Report fixed behavior rules and root coverage at the common paid cutoff."""
    directory=SEARCH/'carl/comparison'
    outputs=pd.read_csv(directory/'outputs.csv')
    cache={}
    records=[]
    groups={(repeat,method):outputs[(outputs.repetition==repeat)&(outputs.method==method)]
            for repeat in range(3) for method in ('uniform','allocated')}
    for (repeat,method), group in groups.items():
        families=set()
        compound=0
        root_counts=group.root_id.value_counts()
        for row in group.itertuples():
            path=Path(row.source_attempt).parent.parent/'attempts.jsonl'
            if path not in cache:
                cache[path]=[json.loads(line) for line in path.read_text().splitlines()]
            behavior=cache[path][row.attempt]['behavior']
            if behavior['cell']!=row.cell or behavior['known']!=row.known:
                raise ValueError('Common-cost behavior identity differs from the saved rule result')
            families.update(set(behavior['families'])-{'compound_event_sequence'})
            compound+=int('compound_event_sequence' in behavior['families'])
        records.append(dict(repetition=int(repeat),method=method,qualified=len(group),
                            independent_roots=int(group.root_id.nunique()),
                            largest_root_outputs=int(root_counts.max()) if len(root_counts) else 0,
                            largest_root_fraction=float(root_counts.max()/len(group)) if len(group) else 0.,
                            known_contexts=int(group.loc[group.known.eq(True),'cell'].nunique()),
                            base_behavior_families=len(families),families=' | '.join(sorted(families)),
                            compound_outputs=compound))
    path=directory/'behavior_coverage.csv'
    pd.DataFrame(records).to_csv(path,index=False)
    return reference(path)


def search_diagnostics(directory):
    """Reconstruct parent roles and new-root conversion at the paid cutoffs."""
    directory=Path(directory)
    report=read(directory/'report.json')
    outputs=pd.read_csv(directory/'outputs.csv')
    if file_hash(directory/'outputs.csv')!=report['outputs_sha256']:
        raise ValueError('Common-cost outputs changed before root diagnostics')
    roots_table=[]
    summaries=[]
    for pair in report['pairs']:
        repeat=pair['repetition']
        for method,arm in pair['arms'].items():
            tree=directory.parent/f'repeat_{repeat}'/method/'search'
            attempts=[json.loads(line) for line in (tree/'attempts.jsonl').read_text().splitlines()][:arm['attempts']]
            selected=outputs[(outputs.repetition==repeat)&(outputs.method==method)]
            selected={int(r.attempt):r.root_id for r in selected.itertuples()}
            identities,scores,roots={},{},{}
            totals=defaultdict(float)
            for row in attempts:
                if row['status'] == 'interrupted_before_ads_result':
                    totals['interrupted_attempts'] += 1
                    continue
                identity,parent=row.get('instance_id'),row['parent']
                root=identities.get(parent)
                if identity:
                    with np.load(resolve_artifact_path(tree/'attempts'/f"{row['attempt']:06d}"/'instance.npz'),
                                 allow_pickle=False) as data:
                        metadata=json.loads(str(data['metadata']))
                    if metadata['instance_hash']!=identity or metadata['parent_id']!=parent:
                        raise ValueError('Root diagnostic differs from the saved input identity')
                    if parent and metadata['root_sample_id']!=identities[parent]:
                        raise ValueError('Mutation changed its independent root')
                    root=metadata['root_sample_id']
                    identities[identity]=root
                    roots.setdefault(root,dict(repetition=repeat,method=method,root_id=root,
                        first_attempt=row['attempt'],prior_ads=0,progress_parent_ads=0,
                        terminal_probe_ads=0,failed_parent_ads=0,qualified_executions=0,
                        unique_outputs=0,first_output_attempt=None,first_output_role=None,
                        probe_progress_admissions=0,probe_positive_progress=0,uncredited_probe_progress=0))
                phase=row.get('operator_feedback',{}).get('phase')
                role=('prior' if parent is None else 'terminal_probe'
                      if row.get('operator_feedback',{}).get('probe_parent') or (phase=='terminal' and scores[parent]<1) else 'failed_parent'
                      if scores[parent]==1 else 'progress_parent')
                totals[role+'_attempts']+=1
                totals[role+'_complete_wall_s']+=row['complete_attempt_wall_s']
                if 'original' in row:
                    totals[role+'_ads']+=1
                    roots[root][role+'_ads']+=1
                q=row.get('qualification',{})
                frontier=q.get('valid') and q.get('safe') and (not q.get('failed') or q.get('labels') is True)
                score=(1. if q.get('failed') else row['original']['event_risk']/(1+row['original']['event_risk'])) if frontier else None
                if role=='terminal_probe' and frontier and score>=scores[parent]:
                    totals['probe_local_admissions']+=1
                    if score<1:
                        roots[root]['probe_progress_admissions']+=1
                        if score>scores[parent]:
                            totals['probe_positive_progress']+=1
                            roots[root]['probe_positive_progress']+=1
                        if score>scores[parent] and not row['operator_feedback']['risk_chain_accepted']:
                            totals['uncredited_probe_progress']+=1
                            totals['uncredited_weak_credit']+=.1*(score-scores[parent])
                            roots[root]['uncredited_probe_progress']+=1
                if frontier and q['failed']:
                    totals['qualified_executions']+=1
                    roots[root]['qualified_executions']+=1
                    if roots[root]['first_output_attempt'] is None:
                        roots[root].update(first_output_attempt=row['attempt'],first_output_role=role)
                if row['attempt'] in selected:
                    if selected[row['attempt']]!=root:
                        raise ValueError('Output root differs from the input metadata')
                    roots[root]['unique_outputs']+=1
                if frontier:
                    scores[identity]=score
            values=list(roots.values())
            if (sum(totals[k+'_ads'] for k in ('prior','progress_parent','terminal_probe','failed_parent'))!=arm['ads']
                    or totals['qualified_executions']!=arm['failures_with_verified_labels']
                    or sum(r['unique_outputs'] for r in values)!=arm['qualified']):
                raise ValueError('Root diagnostic does not reconstruct the frozen paid prefix')
            population=attempts[-1].get('risk_subset',{})
            eligibility=None
            if population.get('exploration_slots'):
                contexts=population['contexts']
                failed={contexts[i][0] for i in population['failure_order']}
                nonfailed=[(root,float(score)) for root,score in contexts.values() if score<1 and root not in failed]
                best={}
                for root,score in nonfailed:
                    best[root]=max(best.get(root,0.),score)
                if best:
                    instance_cutoff=min(.5,float(np.quantile([score for _,score in nonfailed],.75)))
                    root_cutoff=min(.5,float(np.quantile(list(best.values()),.75)))
                    counts={name:{root for root,score in best.items() if score>=cutoff}
                            for name,cutoff in (('instance_weighted',instance_cutoff),('root_weighted',root_cutoff))}
                    eligibility=dict(nonfailed_roots=len(best),nonfailed_contexts=len(nonfailed),
                        instance_weighted_cutoff=instance_cutoff,root_weighted_cutoff=root_cutoff,
                        eligible_roots={name:len(roots) for name,roots in counts.items()},
                        never_visited_eligible_roots={name:sum(not population['parent_visits'].get(root,0) for root in roots)
                                                      for name,roots in counts.items()},
                        scope='Alternative eligibility calculations on the same saved end-of-prefix states; no alternative executions.')
            summaries.append(dict(repetition=repeat,method=method,totals=dict(totals),
                observed_roots=len(values),output_roots=sum(r['unique_outputs']>0 for r in values),
                probe_roots=sum(r['terminal_probe_ads']>0 for r in values),
                first_output_roles={role:sum(r['first_output_role']==role for r in values)
                    for role in ('prior','progress_parent','terminal_probe','failed_parent')},
                probe_eligibility=eligibility,attempts=reference(tree/'attempts.jsonl')))
            roots_table.extend(values)
    path=directory/'root_search_diagnostics.csv'
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(roots_table[0]))
        writer.writeheader()
        writer.writerows(sorted(roots_table,key=lambda r:(r['repetition'],r['method'],r['root_id'])))
    body=dict(common_cost_report=reference(directory/'report.json'),root_table=reference(path),summaries=summaries,
              scope='Saved common-cost prefixes only; qualified executions include physical repeats, unique outputs do not.',
              probe_definition='Nonfailed qualified parent while the recorded global operator phase is terminal.',
              new_policy_or_simulator_calls=0)
    from ads.common.reporting import write_json
    write_json(directory/'root_search_diagnostics.json',body)
    return body


def linked_tokens(row):
    tokens = [(key, row[key]) for key in ("root_id", "instance_id", "failure_physical_hash",
                                         "safe_physical_hash", "sequence_exact")]
    if row.get("parent"):
        tokens.append(("instance_id", row["parent"]))
    if row.get('expert_safe_physical_hash'):
        tokens.append(('safe_physical_hash',row['expert_safe_physical_hash']))
    tokens.extend(("anchor_exact", a) for a in row["anchor_exact"])
    if row.get("exogenous_sha256"):
        tokens.append(("exogenous_sha256", row["exogenous_sha256"]))
    return tokens


def components(rows):
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owner = {}
    for i,row in enumerate(rows):
        for token in linked_tokens(row):
            a,b = find(i),find(owner.setdefault(token,i))
            parent[max(a,b)] = min(a,b)
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        groups[find(i)].append(row)
    return list(groups.values())


@lru_cache(maxsize=1)
def official_identity():
    import torch
    if file_hash(OFFICIAL)!=read(OFFICIAL.with_suffix('.json'))['sha256']:
        raise ValueError("Published official CaRL weights changed")
    state=torch.load(OFFICIAL,map_location='cpu',weights_only=True)
    return array_hash({k:v.numpy() for k,v in state.items()}, {})


def verify_entry(stem, attempt, subset):
    config=read(stem.parent.parent/'configuration.json')
    contract=config['evaluation_contract']
    if (contract['algorithm']!='carl' or contract['model_state_sha256']!=official_identity()
            or contract['seed']!=SEED or contract['purpose']!='search'):
        raise ValueError("Correction search did not use the frozen official CaRL policy/stream")
    stem = resolve_artifact_path(stem)
    row = command_entry(stem, relocate_artifact_references(attempt))
    instance = GeneratedInstance.load(row["instance_path"])
    if len(instance.event.soft_reference) != 149:
        raise ValueError("CaRL correction materials require the frozen 149-step window")
    original,states,controls,diagnostics = checked_trace(stem, "original", instance)
    if original['record']['policy_stream_id']!=PolicyRandomContext('carl',SEED,'search',instance.instance_hash).identity:
        raise ValueError("Official failure stream does not match the concrete input")
    if not (original["record"]["collision"] and original["record"]["numerical_valid"]
            and valid_search_execution(instance, states, diagnostics, True)):
        raise ValueError("Official collision lacks current full-window qualification")
    failure = physical_hash(instance, states, controls)
    for name in ("witness", "tracking"):
        with np.load(row[name]["path"]) as z:
            q = execution_qualification(instance.event, z["states"],
                                         [{k: z["diagnostic_"+k] for k in ("crashed", "offroad")}])
            if not q["qualified"] or len(z["controls"]) != len(instance.event.soft_reference):
                raise ValueError("Demonstration is not safe over the whole window")
            if name=='witness':
                row['expert_safe_physical_hash']=physical_hash(instance,z['states'],z['controls'])
    row.update(parent=instance.parent_id, subset=subset, failure_physical_hash=failure,
               exogenous_sha256=array_hash(instance.event.exogenous_state.as_dict(), {}), qualified=True)
    return row


def matched(*, archive=True):
    if archive:
        externalize_search()
        coverage()
    directory = SEARCH / 'carl/comparison'
    if archive:
        search_diagnostics(directory)
    ref = read(directory / 'report.json')
    path = directory / 'outputs.csv'
    if file_hash(path) != ref["outputs_sha256"]:
        raise ValueError("Common-cost endpoint changed")
    destination = OUTPUT / "materials/matched_verified.json"
    if destination.exists():
        rows = read(destination)
        if len(rows) != sum(arm["arms"]["allocated"]["qualified"] for arm in ref["pairs"]):
            raise ValueError("Verified matched material count differs from the common-cost outputs")
        return rows
    caches, rows = {},[]
    for record in pd.read_csv(path).itertuples():
        if record.method != "allocated":
            continue
        stem = Path(record.source_attempt)
        journal = stem.parent.parent / "attempts.jsonl"
        if journal not in caches:
            caches[journal] = [json.loads(line) for line in journal.read_text().splitlines()]
        row = verify_entry(stem, caches[journal][record.attempt], SUBSETS[2])
        if row["failure_physical_hash"] != record.physical_hash:
            raise ValueError("Original physical failure changed")
        rows.append(row)
        if len(rows)%128==0:
            print(f"matched verified {len(rows)}",flush=True)
    save_once(destination, rows)
    return rows


def acquired(source_kind):
    destination = OUTPUT / 'materials' / (source_kind + '_verified.json')
    cached = read(destination) if destination.exists() else None
    expected = 0
    rows=[]
    for repeat in range(3):
        tree = ACQUISITION / source_kind / f"repeat_{repeat}" / 'search'
        report = read(tree.parent / "report.json")
        if (report['audit']['status'] != 'passed'
                or report['resources']['ads_executions'] != (1667, 1667, 1666)[repeat]):
            raise ValueError(f"Unaudited or incomplete {source_kind} acquisition")
        for line in (tree/"attempts.jsonl").read_text().splitlines():
            a=json.loads(line)
            q=a.get("qualification",{})
            if q.get("valid") and q.get("failed") and q.get("safe") and q.get("labels"):
                expected += 1
                if cached is None:
                    subset = SUBSETS[1] if source_kind == 'expanded' else SUBSETS[0]
                    rows.append(verify_entry(tree/"attempts"/f"{a['attempt']:06d}", a, subset))
    if cached is not None:
        if len(cached) != expected or not all(r['qualified'] for r in cached):
            raise ValueError(f"Verified {source_kind} material differs from the acquisition")
        return cached
    save_once(destination, rows)
    return rows


def assemble():
    rows=[row for name in ('guided','expanded','matched')
          for row in read(OUTPUT/'materials'/(name+'_verified.json'))]
    groups=components(rows)
    excluded=[]
    assigned=defaultdict(list)
    for subset in SUBSETS:
        own=[]
        for g in groups:
            sources={r["subset"] for r in g}
            if len(sources)>1:
                excluded.extend(r["instance_id"] for r in g if r["subset"]==subset)
            elif sources=={subset}:
                own.append(g)
        own.sort(key=lambda g:json_hash([SEED, sorted({r["root_id"] for r in g})]))
        if len(own)<2:
            raise ValueError("No independent train/known-danger split")
        held=max(1,round(.2*len(own)))
        for i,g in enumerate(own):
            role="validation" if i<held else "training"
            failures,sequences=set(),set()
            for r in g:
                # Exact supervision and physical duplicate removal is within each linked component.
                if r["failure_physical_hash"] not in failures and r["sequence_exact"] not in sequences:
                    assigned[subset+"/"+role].append(r)
                    failures.add(r["failure_physical_hash"])
                    sequences.add(r["sequence_exact"])
    tokens={k:{t for r in v for t in linked_tokens(r)} for k,v in assigned.items()}
    exogenous={k:{r['exogenous_sha256'] for r in v} for k,v in assigned.items()}
    for a in tokens:
        for b in tokens:
            if a!=b and tokens[a]&tokens[b]:
                raise ValueError("Seven-identity leakage between repair banks")
            if a!=b and exogenous[a]&exogenous[b]:
                raise ValueError("Complete exogenous realization overlaps between repair banks")
    manifests={}
    for key,entries in assigned.items():
        p=OUTPUT/"materials"/(key+".json")
        save_once(p,dict(entries=entries))
        manifests[key]=reference(p)
    report=dict(seed=SEED, banks=manifests, connected_components=len(groups),
                excluded_cross_subset_components=excluded, identity_overlap=0,exogenous_overlap=0,
                counts={k:dict(instances=len(v),roots=len({r["root_id"] for r in v})) for k,v in assigned.items()},
                linked_identities=["root","instance","parent","failure","safe","exact_sequence","exact_anchor"])
    requirements = {}
    for subset in SUBSETS:
        train = assigned[subset+'/training']
        val = assigned[subset+'/validation']
        requirements[subset] = dict(disjoint_training_and_validation=bool(train and val),
                                    full_window_qualified=all(r['qualified'] for r in (*train, *val)))
    report['requirements'] = requirements
    report['requirements_passed'] = all(all(r.values()) for r in requirements.values())
    save_once(OUTPUT/"materials/split.json",report)


def correction_labels(safe, official, measurements, front, frames, critical_frame):
    from ads.carl.repair_keep import requested_accelerations

    a_safe = requested_accelerations(safe, measurements)
    a_off = requested_accelerations(official, measurements)
    delta = a_safe - a_off
    steer_delta = np.abs(safe[:, 1] - official[:, 1])
    unconstrained = np.asarray([
        c['gap_m'] is None or (c['gap_m'] >= 25. and c['closing_mps'] <= 0.) for c in front
    ])
    constrained = np.asarray([
        (c['gap_m'] is not None and c['gap_m'] < 25.)
        or (c['ttc_s'] is not None and c['ttc_s'] <= 8.) for c in front
    ])
    braking = constrained & (a_safe <= -.5) & (delta < -.3)
    lateral = (np.abs(safe[:, 1]) >= .02) & (steer_delta >= .015)
    speed = unconstrained & (delta > .4)
    centering = (np.abs(official[:, 1]) >= .025) & (np.abs(safe[:, 1]) < .01)
    action = np.select([braking, lateral, speed, centering],
                       ['active_braking', 'active_lateral_avoidance', 'speed_maintenance',
                        'lane_centering'], default='unclassified')
    # Grey-zone closing contexts also receive no longitudinal release label.
    longitudinal = (delta <= 0.) | unconstrained
    mask = np.column_stack((longitudinal, np.ones(len(safe), dtype=bool)))
    divergent = (longitudinal & (np.abs(delta) >= .4)) | (steer_delta >= .015)
    eligible = (frames <= critical_frame) & divergent & (action != 'unclassified')
    return dict(eligible=eligible, critical_window=eligible & (frames >= max(0, critical_frame-35)),
                action=action, action_mask=mask, official_action=official, safe_action=safe)


def annotate():
    """Label action differences at the same safe-demo causal observation."""
    import torch
    from ads.carl.policy import CaRLPolicy
    from ads.carl.repair_keep import anchor_context
    from ads.carl.repair_objective import actor
    torch.set_num_threads(1)
    policy = CaRLPolicy.load(OFFICIAL, device='cuda')
    policy.network.eval()
    split_path = OUTPUT/'materials/split.json'
    split = read(split_path)
    reports = {}
    for key, ref in split['banks'].items():
        bank_path = verify(ref)
        bank = read(bank_path)
        totals = defaultdict(int)
        active_roots,active_instances=set(),set()
        for j, row in enumerate(bank['entries']):
            destination = WORK/'materials/contextual_labels'/(row['instance_id']+'.npz')
            if not destination.exists():
                with np.load(verify(row['tensors'])) as data:
                    features={k[2:]:torch.as_tensor(data[k],device='cuda') for k in data.files if k.startswith('X/')}
                    safe, measurements = data['Y'], data['X/measurements']
                with torch.no_grad():
                    official = actor(policy.network,features)[0].cpu().numpy()
                frames=np.asarray(row['frame_ids'])
                instance = GeneratedInstance.load(row['instance_path'])
                with np.load(verify(row['tracking'])) as trace:
                    front, interaction = anchor_context(instance.event, trace['states'], frames)
                labels = correction_labels(safe, official, measurements, front, frames, row['critical_frame'])
                destination.parent.mkdir(parents=True,exist_ok=True)
                temporary = destination.with_suffix('.tmp.npz')
                np.savez_compressed(temporary, **labels, interaction=interaction)
                temporary.replace(destination)
            row['anchor_labels']=reference(destination)
            with np.load(destination) as data:
                totals['eligible']+=int(data['eligible'].sum())
                totals['critical']+=int(data['critical_window'].sum())
                totals['masked_longitudinal'] += int((data['eligible'] & ~data['action_mask'][:, 0]).sum())
                if data['eligible'].any():
                    active_roots.add(row['root_id'])
                    active_instances.add(row['instance_id'])
                for name in np.unique(data['action']):
                    totals[str(name)]+=int(((data['action']==name)&data['eligible']).sum())
            if (j+1)%128==0:
                print(f'{key}: action annotations {j+1}/{len(bank["entries"])}',flush=True)
        # A distinct manifest binds annotations without rewriting the verified raw bank.
        target=bank_path.with_name(bank_path.stem+'_annotated.json')
        save_once(target,bank)
        split['banks'][key]=reference(target)
        reports[key]=dict(totals,eligible_roots=len(active_roots),eligible_instances=len(active_instances))
    split['action_annotations']=dict(reference='official on the same safe-demonstration causal observation',
                                    critical_window_physics_steps=35, counts=reports)
    for subset in SUBSETS:
        training = reports[subset+'/training']
        split['requirements'][subset]['samplable_training'] = training['eligible'] >= 32 and training['critical'] > 0
    split['requirements_passed']=all(all(row.values()) for row in split['requirements'].values())
    save_once(OUTPUT/'materials/annotated_split.json',split)


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("action",choices=("matched","expanded","guided","assemble","annotate"))
    action=parser.parse_args().action
    if action in ('guided','expanded'):
        acquired(action)
    else:
        globals()[action]()
