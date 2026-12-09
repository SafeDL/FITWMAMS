"""Generate fresh outcome-blind panels after the four fitted policies are fixed."""

import fcntl

import torch

from ads.carl.repair_protocol import (KINDS, OUTPUT, SEED, SUBSETS, WORK, read,
                                      reference, save_once, settings, verify, verify_world)
from ads.carl.repair_train import training_report
from ads.common.instances import GeneratedInstance, array_hash, file_hash
from ads.diffusion_planner.capability_materials import generate_pool


def generate():
    torch.set_num_threads(1)
    recipe = read(OUTPUT/'development/recipe_freeze.json')
    gate = read(verify(recipe['development']))
    if not gate['passed']:
        raise ValueError('Development gate must pass before new final inputs are generated')
    for ref in recipe['sources']:
        verify(ref)
    models = {arm: read(training_report(arm, "final", recipe['interaction_projection'],
                                       recipe['balanced_retention'], recipe['road_edge_retention'],
                                       recipe['relative_steering_retention']))['deployment']
              for arm in SUBSETS}
    for ref in models.values():
        verify(ref)
    world = verify_world()
    contract = dict(master_seed=SEED, run='carl_three_source_repair', count_per_panel=5000,
                    fitted_models=models, recipe_freeze=reference(OUTPUT/'development/recipe_freeze.json'),
                    world=world, outcome_queries=0)
    save_once(OUTPUT/'cohorts/contract.json', contract)
    directory=WORK/'cohorts'
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifests={}
        used={key:set() for key in ('instance_id','root','exogenous_sha256')}
        for kind in KINDS:
            paths, assets=generate_pool(settings(),directory,name=kind,kind=kind,
                                        purpose='final_test',count=5000)
            if assets != world['assets'][kind] or len(paths)!=5000:
                raise ValueError('New cohort differs from the frozen world')
            rows=[]
            for path in paths:
                instance=GeneratedInstance.load(path)
                row=dict(instance_id=instance.instance_hash,root=instance.root_sample_id,
                         exogenous_sha256=array_hash(instance.event.exogenous_state.as_dict(),{}),
                         path=str(path),file_sha256=file_hash(path))
                if instance.parent_id is not None or any(row[k] in used[k] for k in used):
                    raise ValueError('New panel contains related or duplicate instances')
                for key in used:
                    used[key].add(row[key])
                rows.append(row)
            path=OUTPUT/'cohorts'/(kind+'_identities.json')
            save_once(path,rows)
            manifests[kind]=reference(path)
        save_once(OUTPUT/'cohorts/sealed.json',dict(contract=reference(OUTPUT/'cohorts/contract.json'),
                  purpose_manifests={'final_test':manifests},policies_executed=0,
                  world_assets=world['assets']))
        from ads.carl.repair_audit import isolation
        save_once(OUTPUT/'independent/isolation.json',isolation())


if __name__ == '__main__':
    generate()
