"""Offline 250-step student training with native/keep displacement constraints."""

import argparse
from copy import copy

import numpy as np
import torch

from ads.carl.policy import CaRLPolicy
from ads.carl.repair_interaction import CaRLStudentPolicy
from ads.carl.repair_objective import CaRLActionSampler,actor,configure,loss
from ads.carl.repair_protocol import (KEEP,OFFICIAL,OUTPUT,SEED,SUBSETS,WORK,read,reference,save_once,verify)
from ads.carl.repair_samples import Samples,collate,native
from ads.common.instances import json_hash
from ads.diffusion_planner.constraints import constrain_step,flatten_gradients
from ads.diffusion_planner.sampling import BalancedSampler


def variant_name(interaction, balanced_retention=False, road_edge=False, relative_steering=False):
    feature = "interaction_projection" if interaction else "native_features"
    if relative_steering:
        return f"{feature}_relative_steering_retention"
    if road_edge:
        return f"{feature}_road_edge_retention"
    return f"{feature}_balanced_retention" if balanced_retention else feature


def training_report(subset, stage, interaction, balanced_retention=False, road_edge=False,
                    relative_steering=False):
    variant = variant_name(interaction, balanced_retention, road_edge, relative_steering)
    return OUTPUT / "training" / stage / variant / (subset + ".json")


def train(subset, *, stage="initial", interaction=False, balanced_retention=False,
          road_edge=False, relative_steering=False):
    report_path = training_report(subset, stage, interaction, balanced_retention, road_edge,
                                  relative_steering)
    if report_path.exists():
        report = read(report_path)
        verify(report["candidate"])
        verify(report["contract"])
        return report
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    split=read(OUTPUT/"materials/annotated_split.json")
    if not split['requirements_passed']:
        raise ValueError('Qualified and samplable correction material is required')
    keep=read(KEEP)
    corrections=read(verify(split["banks"][subset+"/training"]))["entries"]
    protected={r["root_id"] for k,ref in split["banks"].items() if k.endswith("validation")
               for r in read(verify(ref))["entries"]}
    protected.update(r["root"] for r in keep["validation"])
    material=dict(native=native(),keep=Samples(keep["training"],domain="keep"))
    critical_quotas = {"braking_keep": 6, "lateral_keep": 6}
    keep_edge_keys = set()
    if road_edge:
        if not balanced_retention:
            raise ValueError("Road-edge retention uses the balanced highD keep recipe")
        from ads.carl.repair_keep import road_edge_retention
        keep_edge_keys = road_edge_retention()
        critical_quotas.update(lateral_keep=3, road_edge_keep=3)

    def road_edge_anchor(row):
        return (row["instance_id"], row["frame_id"]) in keep_edge_keys

    if balanced_retention:
        keep_samples = material.pop("keep")
        strata = [
            ("general_keep", lambda row: not row["critical_window"]),
            ("braking_keep", lambda row: row["following_braking"] and not row["lateral_avoidance"]),
            ("lateral_keep", lambda row: row["lateral_avoidance"] and not road_edge_anchor(row)),
        ]
        if road_edge:
            strata.append(("road_edge_keep", road_edge_anchor))
        for name, selected in strata:
            view = copy(keep_samples)
            view.metadata = [row for row in keep_samples.metadata if selected(row)]
            if not view.metadata:
                raise ValueError(f"Missing {name} material")
            material[name] = view
    if corrections:
        material["correction"]=Samples(corrections,domain="correction")
    suffix=OUTPUT/"suffixes/materials.json"
    if stage!="initial":
        material["suffix"]=Samples(read(suffix)["entries"],domain="suffix")
    quotas=dict(native=64,general_keep=12,critical_keep=12,
                reached_suffix=8 if stage=="final" else 0,correction=32 if corrections else 0)
    directory=WORK/"training"/stage/variant_name(interaction, balanced_retention, road_edge,
                                                relative_steering)/subset
    directory.mkdir(parents=True,exist_ok=True)
    contract=dict(seed=SEED,subset=subset,stage=stage,steps=250,learning_rate=1e-5,
                  correction_weight=.25,official=reference(OFFICIAL),split=reference(OUTPUT/"materials/annotated_split.json"),
                  correction_enabled=bool(corrections),
                  keep=reference(KEEP),cnn_last=True,interaction_projection=interaction,
                  final_learning_rate=1e-6, retention_normal='pure_native_and_pure_critical_keep',
                  quotas=quotas,
                  objective=reference(__import__('ads.carl.repair_objective',fromlist=['']).__file__))
    if stage!="initial":
        contract["suffix"]=reference(suffix)
    release_weight = .5 if road_edge else .25
    if balanced_retention:
        contract["balanced_retention"] = dict(
            **critical_quotas, critical_keep_weight=.75, suffix_weight=.125,
            suffix_axes=[True, False], extra_speed_maintenance_weight=release_weight,
            normalization="extra speed loss weighted by the fraction of speed anchors in the existing correction batch")
    if road_edge:
        contract['road_edge_keep'] = reference(OUTPUT/'keep/road_edge_retention.json')
    if relative_steering:
        if not road_edge:
            raise ValueError("Relative steering retention requires the road-edge keep recipe")
        contract['relative_steering_keep'] = dict(weight=.25, minimum_official_magnitude=.025)
    save_once(directory/"contract.json",contract)
    policy=CaRLStudentPolicy.load(OFFICIAL,device="cuda",interaction=interaction)
    policy.network.eval()
    teacher=CaRLPolicy.load(OFFICIAL,device="cuda").network.eval().requires_grad_(False)
    names=configure(policy.network)
    parameters=[p for p in policy.network.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=contract["learning_rate"],weight_decay=.01)

    def group_loss(group, batch):
        correction = group in ("suffix", "correction", "speed_maintenance")
        value, metrics = loss(policy.network, teacher, batch, correction=correction)
        if relative_steering and group == "critical_keep":
            action, _ = actor(policy.network, batch['features'])
            with torch.no_grad():
                official, _ = actor(teacher, batch['features'])
            selected = official[:, 1].abs() >= .025
            relative = (action[:, 1] - official[:, 1]) / official[:, 1].abs().clamp_min(.025)
            penalty = (relative.square() * selected).sum() / selected.sum().clamp_min(1)
            value = value + .25 * penalty
            metrics["relative_steering"] = float(penalty.detach())
        return value, metrics

    source_seeds={k:SEED+i for i,k in enumerate((
        "native","keep","correction","suffix","general_keep","braking_keep","lateral_keep","road_edge_keep"))}
    samplers={k:(CaRLActionSampler(v,source_seeds[k],protected_roots=protected) if k=='correction'
                 else BalancedSampler(v,source_seeds[k],protected_roots=protected,key_windows=(k=="keep")))
              for k,v in material.items()}
    if not balanced_retention and not all(samplers["keep"].pools.values()):
        raise ValueError("Both critical and general keep strata must have anchors")
    path=directory/"partial.pth"
    history=[]
    start=0
    if path.exists():
        state=torch.load(path,map_location="cuda",weights_only=False)
        if state["contract"]!=contract:
            raise ValueError("Checkpoint contract changed")
        policy.network.load_state_dict(state["network"],strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start=state["steps"]
        history=state["history"]
        samplers={k:(CaRLActionSampler(v,source_seeds[k],protected_roots=protected,state=state['samplers'][k])
                     if k=='correction' else BalancedSampler(v,source_seeds[k],protected_roots=protected,key_windows=(k=="keep"),state=state["samplers"][k]))
                  for k,v in material.items()}
    for step in range(start,250):
        learning_rate=1e-5+(1e-6-1e-5)*step/249
        for group in optimizer.param_groups:
            group['lr']=learning_rate
        batches={}
        critical_rows=[]
        for k,sampler in samplers.items():
            if k=="keep":
                # Explicit quotas; do not let an absent critical pool silently fall back.
                for group, pool in (("general_keep", "other"), ("critical_keep", "critical")):
                    rows = [sampler._draw_pool(pool) for _ in range(quotas[group])]
                    batches[group] = collate(rows, "cuda")
                continue
            elif k=='correction':
                rows=sampler.draw(quotas[k])
                if balanced_retention:
                    release = [row for row in rows if row["action"] == "speed_maintenance"]
                    if release:
                        batches["speed_maintenance"] = collate(release, "cuda")
            elif k in critical_quotas:
                critical_rows.extend(sampler._draw_pool("all") for _ in range(critical_quotas[k]))
                continue
            else:
                quota = quotas["reached_suffix" if k == "suffix" else k]
                rows=[sampler._draw_pool("all") for _ in range(quota)]
            batches[k]=collate(rows,"cuda")
        if balanced_retention:
            batches["critical_keep"] = collate(critical_rows, "cuda")
            if "suffix" in batches:
                batches["suffix"]["action_mask"][:, 1] = False
        before=torch.cat([p.detach().reshape(-1) for p in parameters]).clone()
        gradients=[]
        reports={}
        # Gradients of both retention objectives at the actual pre-step student.
        for group in ("native","critical_keep"):
            optimizer.zero_grad(set_to_none=True)
            objective,details=group_loss(group,batches[group])
            objective.backward()
            gradients.append(flatten_gradients(parameters).clone())
            reports[group]=details
        optimizer.zero_grad(set_to_none=True)
        total=0
        weights = dict(native=1., general_keep=.375 if stage == "final" else .5,
                       critical_keep=.375 if stage == "final" else .5, suffix=.25, correction=.25)
        if balanced_retention:
            weights.update(critical_keep=.75, suffix=.125)
            if "speed_maintenance" in batches:
                weights["speed_maintenance"] = release_weight * len(batches["speed_maintenance"]["target"]) / quotas["correction"]
        for group, coefficient in weights.items():
            if group not in batches:
                continue
            objective,details=group_loss(group,batches[group])
            (coefficient*objective).backward()
            total+=float(objective.detach())*coefficient
            reports[group]=details
        torch.nn.utils.clip_grad_norm_(parameters,1.)
        optimizer.step()
        projection=constrain_step(parameters,before,gradients)
        history.append(dict(step=step+1,loss=total,learning_rate=learning_rate,groups=reports,projection=projection))
        if (step+1)%25==0:
            state=dict(contract=contract,network=policy.network.state_dict(),optimizer=optimizer.state_dict(),
                       steps=step+1,history=history,samplers={k:s.state_dict() for k,s in samplers.items()})
            temporary=path.with_suffix(".tmp")
            torch.save(state,temporary)
            temporary.replace(path)
            print(f"{subset} {stage} {step+1}/250 loss={total:.5f}",flush=True)
    output=directory/"candidate.pth"
    if interaction:
        temporary = output.with_suffix(".tmp")
        torch.save(policy.network.state_dict(), temporary)
        temporary.replace(output)
    else:
        policy.export_native(output)
    restored=CaRLStudentPolicy.load(output)
    if any(not torch.equal(p.cpu(),restored.network.state_dict()[k]) for k,p in policy.network.state_dict().items()):
        raise ValueError("Native export is not the exact end-stage student")
    official=CaRLPolicy.load(OFFICIAL)
    unchanged=[k for k in official.network.state_dict() if k not in names]
    if any(not torch.equal(official.network.state_dict()[k],restored.network.state_dict()[k]) for k in unchanged):
        raise ValueError("Frozen official parameters changed")
    report=dict(contract=reference(directory/"contract.json"),candidate=reference(output),steps=250,
                strict_load=True,native_strict_load=not interaction,trainable=names,losses=history,
                exposures={k:sum(s.visits.values()) for k,s in samplers.items()},
                retention_samplers={k:json_hash(s.state_dict()) for k,s in samplers.items() if k!="correction"})
    if balanced_retention:
        report["exposures"]["keep"] = sum(report["exposures"][name] for name in
                                          ("general_keep", *critical_quotas))
    if stage == 'final':
        from ads.carl.front_brake_policy import deployment
        report['deployment'] = deployment(output, directory/'deployment.json', interaction=interaction)
    if 'correction' in material:
        from collections import Counter
        sampler = samplers['correction']
        counts, roots = Counter(), Counter()
        for index, count in sampler.visits.items():
            metadata = material['correction'].metadata[index]
            counts[metadata['action']] += count
            roots[metadata['scene_id']] += count
        report['correction_sampling'] = dict(action_visits=dict(counts),root_visits=dict(roots),
                                            within_batch_repeat_exposures=sampler.repeat_exposures,
                                            eligible_anchors=len(material['correction']),
                                            critical_exposures=sum(n for i,n in sampler.visits.items()
                                                if material['correction'].metadata[i]['critical_window']))
    save_once(report_path,report)
    path.unlink(missing_ok=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--subset",choices=SUBSETS,required=True)
    parser.add_argument("--stage",choices=("initial","final"),default="initial")
    parser.add_argument("--interaction-projection",action="store_true")
    a=parser.parse_args()
    train(a.subset,stage=a.stage,interaction=a.interaction_projection)
