"""Frozen CaRL correction materials, world assets and working paths."""

from ads.common.setup import REPO_ROOT
from ads.diffusion_planner.repair_cohorts import (
    cohort_settings,
    read,
    reference,
    save_once,
    verify,
)

__all__ = (
    "ACQUISITION", "ARCHIVE", "HIGH_D_RESULTS", "INPUTS", "KEEP", "KINDS",
    "OFFICIAL", "OUTPUT", "REPO_ROOT", "SEARCH", "SEED", "SUBSETS",
    "SUBSET_METADATA", "WORK", "cohort_settings", "development", "native_manifest",
    "read", "reference", "save_once", "settings", "verify", "verify_world",
)

SEED = 20260926
HIGH_D_RESULTS = REPO_ROOT / "results/ads/highD"
OUTPUT = HIGH_D_RESULTS / "carl/repair"
INPUTS = OUTPUT / "inputs"
SEARCH = OUTPUT / "root_conditioned_search"
ACQUISITION = OUTPUT / "acquisition/root_conditioned"
ARCHIVE = REPO_ROOT / "results/ads/highD/failure_search"
WORK = REPO_ROOT / "results/ads/highD/carl/repair/execution"
OFFICIAL = REPO_ROOT / "ads/carl/artifacts/official.pth"
KEEP = OUTPUT / "keep/contextual_materials.json"
SUBSETS = ("carl_guided_tail", "carl_adaptive_expanded_tail", "carl_adaptive_matched_tail")
SUBSET_METADATA = {
    "carl_guided_tail": {
        "scientific_id": "baseline_subset",
        "title_zh": "子集 1（基础子集搜索集）",
        "title_en": "Subset 1 (baseline subset search)",
    },
    "carl_adaptive_expanded_tail": {
        "scientific_id": "full_budget_adaptive",
        "title_zh": "子集 2（满预算自适应搜索集）",
        "title_en": "Subset 2 (full-budget adaptive search)",
    },
    "carl_adaptive_matched_tail": {
        "scientific_id": "equal_cost_adaptive",
        "title_zh": "子集 3（等预算自适应搜索集）",
        "title_en": "Subset 3 (equal-cost adaptive search)",
    },
}
KINDS = ("tail_generated", "natural_generated")


def settings():
    return cohort_settings("carl_three_source_repair")


def development(kind):
    ref = read(ARCHIVE / "cohorts/sealed.json")["purpose_manifests"]["development"][kind]
    return read(verify(ref))


def native_manifest():
    ref = read(ARCHIVE / "repair_protocol.json")["carl_plan"]["prepared_native"]
    # Read this already-extracted material; never re-extract or use native development for fitting.
    return verify(ref)


def verify_world():
    """Check actual current assets, independently of hashes carried by an input."""
    import torch
    import yaml

    from ads.common.setup import load_world
    from hierarchical_world_model.src.composition import DEFAULT_WORLD_SELECTION
    from hierarchical_world_model.src.shared_evaluation import MOBIL_PATH
    from hierarchical_world_model.src.stochastic_drivers.idm_population import (
        MODEL_PATH as DRIVER,
    )
    from hierarchical_world_model.src.stochastic_drivers.lane_trajectory import (
        MODEL_PATH as LANE,
    )
    cfg=settings()
    seal=read(ARCHIVE/'cohorts/sealed.json')
    current={}
    for kind in KINDS:
        sampler,_,_,actual=load_world(cfg,distribution=kind)
        expected=seal['world_assets'][kind]
        if {key for key in expected if expected[key]!=actual[key]}-{'world_config','world_implementation'}:
            raise ValueError('Current world assets differ from the frozen source cohort')
        acquisition=read(SEARCH/'search_protocol.json')['world']
        for key in ('world_config','world_implementation'):
            if actual[key]!=acquisition[key]:raise ValueError('Execution/generation code changed during acquisition')
        current[kind]=actual
        del sampler
        torch.cuda.empty_cache()
    if read(DEFAULT_WORLD_SELECTION)['mobil']!=read(MOBIL_PATH)['mobil']:
        raise ValueError('NPC response parameters differ from the frozen world selection')
    world_path=REPO_ROOT/cfg['world_config']
    world=yaml.safe_load(world_path.read_text())
    paths=[world_path,DEFAULT_WORLD_SELECTION,MOBIL_PATH,DRIVER,LANE,REPO_ROOT/cfg['evt_model'],
           REPO_ROOT/cfg['evaluation']['natural_flow_checkpoint'],
           REPO_ROOT/world['takeover']['error_trajectories_path']]
    paths.extend(REPO_ROOT/world['paths'][key] for key in ('flow_checkpoint','diffusion_checkpoint','diffusion_contract'))
    return dict(assets=current,files=[reference(p) for p in paths])
