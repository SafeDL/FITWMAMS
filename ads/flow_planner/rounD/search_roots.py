"""Qualify generated search roots with the frozen world and the physical-step budget."""

import numpy as np

from ads.common.instances import file_hash
from ads.flow_planner.rounD import audit, witness_gate
from ads.flow_planner.rounD.experiment_paths import OUTPUT, ROOT
from diffusion.rounD.ablation import conditioned_residual
from hierarchical_world_model.rounD.handover_calibration import anchored_reference
from hierarchical_world_model.rounD.qualification import (
    background_metrics,
    background_world,
    certified_early_collision,
    early_focal_support,
    initial_violations,
)
from hierarchical_world_model.rounD.world_evaluation import graph
from normalizing_flow.rounD.conditions import Scene
from process_dataset.rounD.config import N

STEPS = N - 1
SHARED_COUNT = 80
SEARCH = OUTPUT / "search"


def verify_gates():
    audit.verify()
    witness_gate.verify()
    return {str(path.relative_to(ROOT)): file_hash(path) for path in (audit.GATE, witness_gate.GATE)}


def check_preview(job):
    routes, anchors, physical, activity, residual, control, decoder, limit = job
    scene = Scene(routes, anchors, physical, graph(), activity)
    reference = anchored_reference(scene, residual, control, decoder)
    reasons = initial_violations(scene)
    if not np.isfinite(reference[1:]).all():
        reasons.append("nonfinite_background_reference")
    if reasons:
        return reference, {"qualified": False, "physical_steps": 0, "reasons": reasons}
    world = background_world(scene, reference, control)
    while world.frame < min(limit, STEPS):
        world.step()
    if world.frame < STEPS:
        return reference, {"qualified": False, "physical_steps": world.frame, "reasons": ["budget_censored_qualification"]}
    early = early_focal_support(scene, world.trace, world.present, control, 5)
    if not early["first_window_feasible"]:
        reasons.append("ego_first_window_no_feasible_probe")
    bound = certified_early_collision(scene, world.trace, world.present, control, 20)
    if bound is not None:
        reasons.append("certified_nominal_short_contact")
    metrics = background_metrics(world)
    for key in ("background_offroad", "background_collision", "background_predicted_impact"):
        if metrics[key]:
            reasons.append(key)
    return reference, {"qualified": not reasons, "physical_steps": world.frame, "reasons": reasons,
                       "nominal_bound_frame": bound}


def previews(entries, model, pool, control, decoder, limits=None):
    if not entries:
        return []
    ids, scenes = zip(*entries, strict=True)
    residual = conditioned_residual(model, scenes, ids)
    limits = [STEPS] * len(entries) if limits is None else limits
    jobs = [(scene.routes, scene.anchors, scene.physical, scene.activity, latent, control, decoder, limit)
            for scene, latent, limit in zip(scenes, residual, limits, strict=True)]
    return list(pool.map(check_preview, jobs, chunksize=2))
