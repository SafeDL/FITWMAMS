"""Frozen factual and controlled evaluation of the Val-selected interaction model."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from diffusion.rounD.ablation import OUTPUT as DIFFUSION_RESULTS
from diffusion.rounD.ablation import conditioned_residual
from diffusion.rounD.reference import References
from hierarchical_world_model.rounD.handover_calibration import (
    OUTPUT,
    anchored_reference,
)
from hierarchical_world_model.rounD.interaction_evaluation import (
    MODES,
    compare_fact,
    extra_negative,
    known_context,
    measured_geometry,
    paired_stimulus,
    recorded_motion,
    simulate,
)
from hierarchical_world_model.rounD.interaction_handover import InteractionRule
from hierarchical_world_model.rounD.interaction_rule_evaluation import execute
from hierarchical_world_model.rounD.world import Control, WorldAssets
from hierarchical_world_model.rounD.world_evaluation import (
    assets,
    graph,
    initial_stimuli,
    verify_frozen,
)
from normalizing_flow.rounD.conditions import observation, observed_frames, read_events
from process_dataset.rounD.config import HISTORY, RESULTS, SEED, WORK
from tools.artifact_paths import PROJECT_ROOT as ROOT
from tools.artifact_paths import read_experiment_json

EVIDENCE = OUTPUT / "causal_response_fixed"
FREEZE = RESULTS / "world_assets/interaction_frozen.json"


@lru_cache(maxsize=1)
def configuration():
    locked = json.loads(FREEZE.read_text())
    control = Control(**locked["control"])
    return control, tuple(locked["thresholds"]), InteractionRule(**locked["interaction_rule"]), tuple(locked["decoder"])


def freeze_or_verify():
    """Record the selection before loading or executing any Test window."""
    source = OUTPUT / "interaction_rule_val_protocol.json"
    selection = json.loads(source.read_text())
    name = selection["selected"]
    if not name:
        raise ValueError("Val did not select an interaction rule")
    decoder_path = DIFFUSION_RESULTS / "anchored_test_freeze.json"
    decoder = json.loads(decoder_path.read_text())
    if (selection["decoder_manifest_sha256"] != file_hash(decoder_path) or
            selection["npc_sha256"] != file_hash(WORK / "npc_calibration.npz")):
        raise ValueError("The Val selection dependencies have changed")
    base, _ = verify_frozen()
    inputs = [source, OUTPUT / "interaction_rule_val_candidates.csv", decoder_path,
              RESULTS / "world_assets/frozen.json", DIFFUSION_RESULTS / "reference_diffusion.pt", WORK / "npc_calibration.npz"]
    code = [ROOT / name for name in (
        "hierarchical_world_model/rounD/interaction_handover.py", "hierarchical_world_model/rounD/interaction_rule_evaluation.py",
        "hierarchical_world_model/rounD/fixed_interaction_evaluation.py", "hierarchical_world_model/rounD/handover_calibration.py",
        "diffusion/rounD/anchored_ablation.py",
    )]
    item = selection["arms"][name]
    manifest = {"seed": SEED, "selected_on_val": name, "thresholds": item["thresholds"], "control": base["control"],
                "interaction_rule": {"response_comparison": item["paired_priority_response"]},
                "decoder": decoder["arms"][decoder["selected"]], "decoder_name": decoder["selected"],
                "test_use": "fixed regression on the original previously diagnosed Test recordings",
                "hashes": {str(path.relative_to(ROOT)): file_hash(path) for path in inputs + code}}
    if FREEZE.is_file():
        if read_experiment_json(FREEZE) != manifest:
            raise ValueError("Frozen world evaluation interaction configuration has changed")
    else:
        write_json(FREEZE, manifest)
    return file_hash(FREEZE)


def case(job):
    row, residual = job
    control, thresholds, rule, decoder = configuration()
    scene, state, _ = observation(row, graph())
    reference = anchored_reference(scene, residual, control, decoder)
    truth = recorded_motion(state, scene)
    observed = observed_frames(row)[:len(scene.routes), HISTORY:].T
    installed = assets(control, thresholds)
    nominal = WorldAssets(np.zeros_like(installed.errors), installed.npc, control, *thresholds)
    candidates = initial_stimuli(row, scene, reference)
    scripts = [(kind, kind, frame, slot) for kind, (frame, slot) in candidates.items()]
    negative = extra_negative(scene, truth, observed, candidates)
    if negative:
        scripts.append(("spatial_negative", *negative))
    identity = {"event_id": row.event_id, "recording_id": row.recording_id, "topology": row.topology}
    start_context = known_context(row, scene, truth, observed, 0)
    contexts = {frame: known_context(row, scene, truth, observed, frame) for _, _, frame, _ in scripts}
    facts, trials = [], []
    for name, mode in MODES.items():
        active = nominal if mode == "nominal" else installed
        effective = "selective" if mode == "nominal" else mode
        local_rule = rule if effective == "selective" else None
        world = None if mode == "logged" else execute(scene, reference, state, active, effective, local_rule)
        trace, present = (truth, observed) if world is None else (world.trace, world.present)
        facts.append(dict(identity, mode=name, **start_context, **compare_fact(scene, reference, truth, observed, trace, present, world)))
        if mode == "logged" and scripts:
            solo = simulate(scene, reference, state, installed, "reference", log_only_focal=True)
            trace = truth.copy()
            trace[:, 0] = solo.trace[:, 0]
        scripted = {}
        for label, kind, begin, target in scripts:
            key = kind, begin
            if key not in scripted:
                if mode == "logged":
                    solo = simulate(scene, reference, state, installed, "reference", script=key, log_only_focal=True)
                    combined = truth.copy()
                    combined[:, 0] = solo.trace[:, 0]
                    scripted[key] = combined, observed, measured_geometry(scene, combined, observed), None
                else:
                    treated = execute(scene, reference, state, active, effective, local_rule, key)
                    scripted[key] = treated.trace, treated.present, treated.summary(), treated
            adv, adv_present, outcome, treated = scripted[key]
            signal = paired_stimulus(label, scene, adv, adv_present, trace, present, begin, target,
                                     outcome, treated, world, active)
            triggered = [e for e in getattr(treated, "takeovers", ()) if e["slot"] == target]
            rejected = [e for e in getattr(treated, "deferred", ()) if e["slot"] == target and e["frame"] >= begin]
            target_role = triggered[0].get("relational_role") if triggered else None
            trials.append(dict(identity, mode=name, script=kind, **contexts[begin], **signal,
                               target_relational_role=target_role, target_deferred_count=len(rejected),
                               target_unrelated_deferred_count=sum(e["relational_role"] is None for e in rejected)))
    return facts, trials


def write_batch(path, identity, output):
    facts, trials = [], []
    for a, b in output:
        facts.extend(a)
        trials.extend(b)
    def clean(rows):
        for row in rows:
            for key, value in row.items():
                if isinstance(value, np.generic):
                    value = value.item()
                row[key] = None if isinstance(value, float) and not np.isfinite(value) else value

    clean(facts)
    clean(trials)
    write_json(path, {"freeze_sha256": identity, "facts": facts, "trials": trials})
    return facts, trials


def run(device, workers):
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select FITWMAMS_ROUND_RUN=traffic_world")
    identity = freeze_or_verify()
    cache = WORK / "interaction_fixed_batches"
    cache.mkdir(exist_ok=True)
    if (EVIDENCE / "paired_interaction_audit.json").is_file():
        from hierarchical_world_model.rounD.followup_interaction_regression import (
            freeze,
        )

        freeze()
        return
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    rows = read_events().query('split == "test"')
    records = [SimpleNamespace(**row) for row in rows.to_dict("records")]
    facts, trials = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        model = References(device)
        for start in range(0, len(records), 64):
            batch = records[start:start + 64]
            shard = cache / f"{start:05d}.json"
            if shard.is_file():
                partial = json.loads(shard.read_text())
                if partial["freeze_sha256"] != identity or len(partial["facts"]) != len(batch) * len(MODES):
                    raise ValueError(f"Batch {shard} disagrees with the frozen evaluation")
                a, b = partial["facts"], partial["trials"]
            else:
                residuals = conditioned_residual(model, [observation(row, graph())[0] for row in batch],
                                                 [row.event_id for row in batch])
                a, b = write_batch(shard, identity, pool.map(case, zip(batch, residuals, strict=True), chunksize=2))
            facts.extend(a)
            trials.extend(b)
            if start == 0 or (start // 64 + 1) % 4 == 0 or start + 64 >= len(records):
                print(f"Frozen interaction regression: {min(start + 64, len(records))}/{len(records)}", flush=True)
    pd.DataFrame(facts).to_csv(EVIDENCE / "four_modes_factual.csv", index=False)
    pd.DataFrame(trials).to_csv(EVIDENCE / "four_modes_controlled.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=24)
    opts = parser.parse_args()
    run(opts.device, opts.workers)
