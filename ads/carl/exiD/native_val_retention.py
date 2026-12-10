"""Compare 1.5 s open-loop accuracy on recording-held-out regular Val inputs."""

import argparse
import json

import numpy as np
import pandas as pd

from ads.common.lanelet_native import due
from ads.common.native_policy_evaluation import ARMS, weights_for
from ads.common.new_ads_adaptation_data import recorded_inputs
from ads.common.new_ads_admission import RUNS, make_adapter, world_assets
from ads.common.new_ads_cases import TASKS, choose, freeze
from ads.common.randomness import PolicyRandomContext
from hierarchical_world_model.exid_ind.curved_world import DT
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run
from process_dataset.shared.recording_split import SEED, sha256
from tools.dataset_paths import MAPPED_EXIT_WORLD


def cohort(dataset, root, observations, output):
    admission = root/"applicability/val_cohort.json"
    data = json.loads(admission.read_text())
    prior = {r["instance_id"] for r in data["selected"]}
    inventory = root/"applicability/eligible_val_inventory.csv"
    if sha256(inventory) != data["eligible_val_inventory_sha256"]:
        raise ValueError("Val inventory changed")
    rows = pd.read_csv(inventory)
    eligible = rows.loc[~rows.instance_id.isin(prior)].to_dict("records")
    selected = [r for task in TASKS[dataset] for r in choose(eligible, task)]
    if any(observations.split["recordings"][str(r["recording_id"])]["split"] != "val" for r in selected):
        raise ValueError("Retention requires Val recordings")
    freeze(output/"retention_cohort.json", {"selection": "site/variant-balanced held-out Val identities, excluding admission",
                                          "inventory_sha256": sha256(inventory), "selected": selected})
    return selected


def predict(adapter, inputs, assets):
    world = inputs.world
    times = np.arange(1,16)*.1
    from ads.carl.native_base_adaptation import held_step
    xy = [world.trace[0,0,:2].copy()]
    state = world.trace[0,0].copy()
    for frame in range(38):
        world.frame = frame
        if due(frame):
            # All network observations use the logged state and past actions.
            # The offline rollout integrates those requests with no pose feedback.
            command = adapter.decide(inputs.build())
        state = held_step(state, command.acceleration, command.rate, world.size[0,0], assets)
        xy.append(state[:2].copy())
    grid = np.arange(len(xy))*DT
    return np.column_stack([np.interp(times,grid, np.array(xy)[:,i]) for i in (0,1)]), ""


def evaluate(dataset, stage, device):
    root = domain_run(dataset, RUNS[dataset])
    obs = Observations(dataset, domain_run(dataset, MAPPED_EXIT_WORLD))
    dest = root/stage/"development"
    assets = world_assets(obs)
    selected = sorted(cohort(dataset,root,obs,dest), key=lambda r:(r["recording_id"],r["slot_index"]))
    rows = []
    weights = {}
    for arm in ARMS:
        weights[arm] = weights_for(root,dataset,stage,arm)
        adapter = make_adapter(dataset,device,checkpoint=weights[arm])
        for row in selected:
            inputs = recorded_inputs(obs,row,with_logged_past=True)
            adapter.reset(inputs,PolicyRandomContext(adapter.algorithm, SEED, "development",row["instance_id"]))
            forecast,error = predict(adapter,inputs,assets)
            trace = inputs.world.trace[:,0]
            xy = np.column_stack([np.interp(np.arange(1,16)*.1, np.arange(len(trace))*DT,trace[:,i]) for i in (0,1)])
            rows.append({"arm":arm,"instance_id":row["instance_id"],"task":row["task"],"recording_id":row["recording_id"],
                         "fallback":error,"ade_1_5s_m":np.linalg.norm(forecast-xy,axis=1).mean()})
    df = pd.DataFrame(rows)
    df.to_csv(dest/"val_retention.csv",index=False)
    paired = df.pivot(index="instance_id",columns="arm",values="ade_1_5s_m")
    freeze(dest/"val_retention.json",{"dataset":dataset,"windows":len(selected),"weights":{a:sha256(w) for a,w in weights.items()},
                                     "source":"recorded Val; 15 sampled center positions, t=0.1 to 1.5 s",
                                     "method":"native initial predicted trajectory" if dataset=="inD" else
                                     "integrated deterministic action sequence from factual observations",
                                     "ade_m":paired.mean().to_dict(),"change_m":paired.sub(paired.Base,axis=0).mean().to_dict(),
                                     "csv_sha256":sha256(dest/"val_retention.csv")})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=RUNS)
    parser.add_argument("--stage", default="repair",choices=("repair","targeted_repair"))
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    evaluate(args.dataset,args.stage,args.device)
