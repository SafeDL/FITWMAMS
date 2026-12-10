"""Describe paired safety by the common reference maneuver and receiving-lane context."""

import argparse
import json

import numpy as np
import pandas as pd

from ads.common.native_policy_evaluation import ARMS, entries
from ads.common.new_ads_admission import RUNS
from ads.common.new_ads_cases import freeze
from hierarchical_world_model.exid_ind.curved_world import tangent
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run
from process_dataset.exid_ind.curved_slots import decode_route
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import sha256
from tools.dataset_paths import MAPPED_EXIT_WORLD


def maneuver(scene, ref, context, route_label):
    path = scene.paths[0]
    _, changes = decode_route(scene.route_keys[0])
    first, last = np.searchsorted(path.lane_end, ref[0,[0,-1],4], side="right").clip(0,len(path.lane_end)-1)
    change = route_label in ("merge","exit") or any(v >= 0 for v in changes[first:last])
    if change:
        return "ego_merge_exit_or_lane_change", None
    if len(scene.size) == 1:
        return ("unknown_or_omitted" if context == "unknown_or_omitted" else "free_flow"), None
    frame = np.arange(ref.shape[1])
    active = (frame >= scene.activity[1:,0,None]) & (frame <= scene.activity[1:,1,None])
    delta = ref[1:,:,:2] - ref[0,:,:2]
    along = (delta*tangent(ref[0,:,2])).sum(axis=-1)
    lateral = np.abs((delta*tangent(ref[0,:,2]+np.pi/2)).sum(axis=-1))
    aligned = np.abs(wrap(ref[1:,:,2] - ref[0,:,2])) < .35
    near = (along > 0.) & (along < 2.2*ref[0,:,3] + 6.) & aligned
    band = (scene.size[0,1]+scene.size[1:,1,None])/2 + .75
    lead = active & near & (lateral < band)
    outside = active & near & (lateral >= band)
    # Five visible frames on both sides of a change distinguish lateral movement
    # from a neighbor entering/leaving the scene or simply opening a larger headway.
    five = np.lib.stride_tricks.sliding_window_view
    sustained = five(lead,5,axis=1).all(axis=-1)
    clear = five(outside,5,axis=1).all(axis=-1)
    onset = np.any(clear[:,:-5] & sustained[:,5:],axis=0)
    release = np.any(sustained[:,:-5] & clear[:,5:],axis=0)
    detected = np.flatnonzero(onset | release)
    if len(detected):
        k = detected[0]
        return ("neighbor_cut_in" if onset[k] else "corridor_release"), int(k+5)
    if sustained.any():
        return "following", int(np.nonzero(sustained)[1].min())
    if context == "unknown_or_omitted" or not active[:,0].all():
        return "unknown_or_omitted", None
    return "free_flow", None


def summarize(dataset, stage, purpose, *, root=None, all_recorded=False):
    root = root or domain_run(dataset, RUNS[dataset])
    directory = root/stage/"development" if purpose == "development" else root/"independent"
    tables = [pd.read_csv(directory/(arm+".csv")).set_index("instance_id",verify_integrity=True) for arm in ARMS]
    paired = json.loads((directory/"paired_results.json").read_text())
    if any(sha256(directory/(arm+".csv")) != paired["tables"][arm] for arm in ARMS):
        raise ValueError("Paired tables differ")
    obs = Observations(dataset,domain_run(dataset,MAPPED_EXIT_WORLD))
    rows = []
    for meta, scene, ref, _ in entries(obs,purpose,root=root,all_recorded=all_recorded):
        rid = meta["instance_id"]
        row = tables[0].loc[rid]
        if (row.root_sha256,row.exogenous_sha256) != (meta["root_sha256"],meta["exogenous_sha256"]):
            raise ValueError("Reference identity differs")
        label, frame = maneuver(scene,ref,row.neighbor_context,row.maneuver)
        rows.append({"instance_id":rid,"source":row.source,"reference_maneuver":label,
                     "reference_change_frame":frame,"target_lane_context":row.target_lane_context})
    table = pd.DataFrame(rows).set_index("instance_id",verify_integrity=True)
    if set(table.index) != set(tables[0].index):
        raise ValueError("Interaction labels incomplete")
    table.to_csv(directory/"reference_maneuvers.csv")
    results = []
    for keys, group in table.groupby(["source","reference_maneuver","target_lane_context"]):
        for name, prior in zip(ARMS[:2],tables[:2],strict=True):
            a, b = prior.loc[group.index],tables[2].loc[group.index]
            record = dict(zip(["layer","reference_maneuver","target_lane_context"],keys), reference=name,n=len(group))
            for k in ("violation","collision","offroad"):
                record.update({k+"_removed":int((a[k]&~b[k]).sum()),k+"_added":int((~a[k]&b[k]).sum()),
                               k+"_both":int((a[k]&b[k]).sum()),k+"_neither":int((~a[k]&~b[k]).sum())})
            results.append(record)
    pd.DataFrame(results).to_csv(directory/"interaction_by_target_context.csv",index=False)
    freeze(directory/"reference_maneuver_receipt.json",{"scope":"Common frozen reference, descriptive only, no ADS observations or labels changed",
           "priority":["ego route change","first sustained lateral entry or release","following","unknown or free flow"],
           "counts":table.reference_maneuver.value_counts().to_dict(),"paired_sha256":sha256(directory/"paired_results.json"),
           "maneuvers_sha256":sha256(directory/"reference_maneuvers.csv"),"strata_sha256":sha256(directory/"interaction_by_target_context.csv")})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=RUNS)
    parser.add_argument("--stage",choices=("repair","targeted_repair"),default="repair")
    parser.add_argument("--purpose",choices=("development","final_test"),default="development")
    args=parser.parse_args()
    summarize(args.dataset,args.stage,args.purpose)
