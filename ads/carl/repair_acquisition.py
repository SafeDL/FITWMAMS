"""Three independent adaptive acquisitions, 5,000 ADS calls in total."""

import argparse
import csv
import fcntl
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import torch

from ads.carl.repair_protocol import (ACQUISITION, ARCHIVE, OFFICIAL, OUTPUT, SEARCH, SEED, read,
                                      reference, save_once, settings)
from ads.common.evaluation import WorldEvaluator
from ads.common.instances import GeneratedSource, file_hash
from ads.common.randomness import named_stream
from ads.common.setup import load_policy, load_world
from ads.search.paired_audit import audit
from ads.search.paired_engine import PairedConfig, PairedSearch
from ads.search.paired_state import BudgetExceeded, GainConfig, ResourceCaps

GAINS = GainConfig(saturation=32, quantity=1., behavior=1., supervision=.5, root_cell_decay=True)


def search_config(seed):
    return PairedConfig(method="risk_subset", initial_samples=64, elite_fraction=.25,
                        semantic_trial=True, operator_feedback=True, terminal_expansion=True,
                        root_exploration_slots=4, probe_parent_feedback=True, standard_joint_fraction=.2,
                        seed=seed, allow_safe_stop=True, generation_physics_limit=149)


def comparison():
    """New equal-complete-cost pairs; historical search remains read-only."""
    from ads.search.paired_runtime import snapshot_sources
    from ads.search.repair_comparison_search import run_job, SETTINGS
    from ads.search.repair_comparison_materials import compare
    directory = SEARCH
    completed=directory/'carl/comparison/report.json'
    if completed.exists():
        report=read(completed)
        if (report['status']!='complete'
                or file_hash(completed.with_name('outputs.csv'))!=report['outputs_sha256']
                or file_hash(completed.with_name('trajectory_geometry.json'))!=report['geometric_coverage_sha256']):
            raise ValueError('Completed formal comparison evidence changed')
        return report
    path = directory / "search_protocol.json"
    if not path.exists():
        _, _, _, assets = load_world(settings())
        jobs = []
        prior = read(ARCHIVE / "search_protocol.json")
        for old in prior['jobs']:
            if old['algorithm'] != 'carl':
                continue
            repeat, method = old['repetition'], old['method']
            job = dict(old)
            seed = named_stream('carl_three_source_repair', f'root_conditioned_comparison_chain_{repeat}')
            cfg = search_config(seed) if method == 'allocated' else PairedConfig(**{**old['config'], 'seed': seed})
            job.update(config=asdict(cfg), stream=named_stream('carl_three_source_repair', f'root_conditioned_comparison_world_{repeat}'))
            if method == 'allocated':
                job['gains'] = asdict(GAINS)
            jobs.append(job)
        save_once(path, dict(schema='carl_three_source_equal_cost_search', master_seed=SEED,
                            settings_sha256=file_hash(SETTINGS), world=assets,
                            policies={'carl':file_hash(OFFICIAL)},
                            search_sources=snapshot_sources(directory/'search'), jobs=jobs,
                            comparison_rule='Same frozen complete-cost cutoff and hard caps within each pair; all costs retained.'))
    for job in read(path)['jobs']:
        (directory/job['name']).mkdir(parents=True, exist_ok=True)
        if not (directory/job['name']/'report.json').exists():
            run_job(directory, job['name'])
    return compare(directory, 'carl')


def run(repeat, *, source_kind="expanded", concurrent_acquisitions=1):
    torch.set_num_threads(1)
    cfg = settings()
    sampler, factory, evt, assets = load_world(cfg)
    old = read(ARCHIVE / "cohorts/sealed.json")["world_assets"]["tail_generated"]
    changed = {k for k in old if assets[k] != old[k]}
    if changed - {"world_config", "world_implementation"}:
        raise ValueError("Frozen generator assets changed")
    config = search_config(named_stream("carl_three_source_repair", f"root_conditioned_{source_kind}_chain_{repeat}"))
    if source_kind == 'guided':
        config = replace(config, method='paired', operator_feedback=False,
                         semantic_trial=False, terminal_expansion=False, root_exploration_slots=0,
                         probe_parent_feedback=False)
    count = (1667, 1667, 1666)[repeat]
    caps = ResourceCaps(generation_attempts=100000, ads_executions=count,
                        verification_executions=count * 128, physics_steps=count * 129 * 149)
    stream = named_stream("carl_three_source_repair", f"root_conditioned_{source_kind}_world_{repeat}")
    directory = ACQUISITION / source_kind / f"repeat_{repeat}"
    if (directory/'report.json').exists():
        report=read(directory/'report.json')
        if report['audit']['status']!='passed' or report['resources']['ads_executions']!=count:
            raise ValueError('Acquisition ended without its declared ADS quota and audit')
        return report
    directory.mkdir(parents=True, exist_ok=True)
    protocol = directory / "protocol.json"
    save_once(protocol, dict(seed=SEED, repeat=repeat, source_kind=source_kind, ads_calls=count, config=asdict(config), gains=asdict(GAINS),
                             maximum_concurrent_acquisitions=concurrent_acquisitions,
                             caps=asdict(caps), world=assets, official=reference(OFFICIAL),
                             stream=stream, minimum_prior_exploration=.2,
                             archived_world=old, changed_world_digests=sorted(changed)))
    source = GeneratedSource(sampler, assets, master_seed=SEED, purpose="search", stream=stream)
    evaluator = WorldEvaluator(load_policy("carl", OFFICIAL, device="cuda"), "carl", factory, evt,
                               purpose="search", seed=SEED, dependency_scope="full")
    tree = directory / "search"
    search = PairedSearch(source, evaluator, factory, tree, caps, config=config,
                          gain_config=GAINS,
                          resume=(tree / "configuration.json").exists(),
                          protocol_sha256=file_hash(protocol))
    while search.resources.used["ads_executions"] < count:
        try:
            row = search.step()
        except BudgetExceeded as error:
            raise RuntimeError(f"Expanded acquisition ended before its ADS quota: {error}") from error
        n = search.resources.used["ads_executions"]
        if "original" in row and n % 64 == 0:
            print(f"{source_kind} repeat {repeat}: ADS={n}/{count}, qualified={len(search.archive.outputs)}", flush=True)
    search._checkpoint("budget_complete")
    report=dict(resources=dict(search.resources.used),audit=audit(tree),qualified=len(search.archive.outputs))
    save_once(directory/'report.json',report)
    return report


def acquire_job(job):
    source_kind,repeat=job
    return run(repeat,source_kind=source_kind,concurrent_acquisitions=3)


def matched_feasibility():
    """Record the available matched roots before qualification and splitting."""
    directory=SEARCH/'carl/comparison'
    report=read(directory/'report.json')
    path=directory/'outputs.csv'
    if report['status']!='complete' or file_hash(path)!=report['outputs_sha256']:
        raise ValueError('Common-cost matched material is not complete and frozen')
    with path.open(newline='') as stream:
        rows=[r for r in csv.DictReader(stream) if r['method']=='allocated']
    roots=sorted({r['root_id'] for r in rows})
    body=dict(subset='carl_adaptive_matched_tail',qualified_outputs=len(rows),
              available_roots=len(roots),roots=roots,
              interpretation='Final material eligibility is determined by qualification, linked isolation and samplable training anchors.',
              comparison=reference(directory/'report.json'),outputs=reference(path),
              new_policy_or_simulator_calls=0)
    save_once(directory/'material_feasibility.json',body)
    return body


def run_all():
    """Continue the fixed stages; do not open final panels after a failed gate."""
    # A running formal comparison owns this same lock. Its completed records
    # are reused after it releases the lock; no paid attempt is duplicated.
    with (OUTPUT/'root_conditioned_comparison.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        comparison()
    matched_feasibility()
    jobs=[(kind,repeat) for kind in ('expanded','guided') for repeat in range(3)]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        for job,report in zip(jobs,pool.map(acquire_job,jobs),strict=True):
            print('Acquisition complete',job,report['qualified'],flush=True)
    from ads.carl.repair_materials import acquired, annotate, assemble, matched
    matched()
    acquired('expanded')
    acquired('guided')
    assemble()
    annotate()
    if not read(OUTPUT/'materials/annotated_split.json')['requirements_passed']:
        print('Qualified material does not meet the split and sampling requirements.',flush=True)
        return
    from ads.carl.repair_keep import run as keep
    if not (OUTPUT/'keep/contextual_materials.json').exists():
        keep()
    from ads.carl.repair_development import run as develop
    gate=develop()
    if gate['passed']:
        from ads.carl.repair_independent import run as independent
        independent()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--repeat", type=int, default=0, choices=range(3))
    parser.add_argument("--source", choices=("all", "comparison", "expanded", "guided"), default="all")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock_name = 'root_conditioned_comparison.lock' if args.source=='comparison' else f"root_conditioned_{args.source}_{args.repeat}.lock"
    with (OUTPUT / lock_name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.source == 'all':
            run_all()
        elif args.source == 'comparison':
            comparison()
        else:
            run(args.repeat, source_kind=args.source)
