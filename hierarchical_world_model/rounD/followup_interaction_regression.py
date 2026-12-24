"""Freeze a Val-selected causal action rule and replay the two changed arms."""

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
from diffusion.rounD.ablation import conditioned_residual
from diffusion.rounD.reference import References
from hierarchical_world_model.rounD.causal_response_validation import execute
from hierarchical_world_model.rounD.fixed_interaction_evaluation import (
    EVIDENCE,
    configuration,
    freeze_or_verify,
    write_batch,
)
from hierarchical_world_model.rounD.handover_calibration import (
    OUTPUT,
    anchored_reference,
)
from hierarchical_world_model.rounD.interaction_evaluation import (
    compare_fact,
    contrast,
    paired_stimulus,
    recorded_motion,
    summarize_factual,
    summarize_stimuli,
)
from hierarchical_world_model.rounD.interaction_evidence import (
    ABLATION,
    CANDIDATE,
    KEYS,
    handover_readout,
    no_prior_contact,
    paired_collision,
)
from hierarchical_world_model.rounD.interaction_support import first_switch
from hierarchical_world_model.rounD.world import WorldAssets
from hierarchical_world_model.rounD.world_evaluation import assets, graph
from normalizing_flow.rounD.conditions import observation, observed_frames, read_events
from process_dataset.rounD.config import HISTORY, RESULTS, WORK
from tools.artifact_paths import PROJECT_ROOT as ROOT
from tools.artifact_paths import relocated_source_digest

PROTOCOL = OUTPUT / "causal_response_val_protocol.json"
FROZEN = RESULTS / "world_assets/causal_response_frozen.json"
DESTINATION = OUTPUT / "causal_response_fixed"
MODES = (CANDIDATE, ABLATION)


def freeze():
    prior = freeze_or_verify()
    val = json.loads(PROTOCOL.read_text())
    selection = val["selected"]
    if selection is None:
        raise ValueError("Val did not find an eligible causal action rule")
    source_files = [ROOT / f"hierarchical_world_model/rounD/{name}.py" for name in (
        "interaction_support", "causal_response_validation", "followup_interaction_regression")]
    summary = OUTPUT / "causal_response_val_summary.csv"
    if val["base_freeze_sha256"] != prior or file_hash(summary) != val["val_summary_sha256"]:
        raise ValueError("World freeze or Val comparison changed")
    roles_source = json.loads((OUTPUT / "interaction_support_val_protocol.json").read_text())
    if (relocated_source_digest(source_files[1], val["code_sha256"]) != file_hash(source_files[1])
            or relocated_source_digest(source_files[0], roles_source["code_sha256"]) != file_hash(source_files[0])):
        raise ValueError("Val-tested rule source has changed")
    receipt = EVIDENCE / "paired_interaction_audit.json"
    controls = json.loads(receipt.read_text())
    published = json.loads(FROZEN.read_text())
    if (controls["freeze_sha256"] != file_hash(FROZEN) or published["base_world_sha256"] != prior
            or published["selection_from_val"] != selection):
        raise ValueError("Stored controls differ from the frozen follow-up")
    for name, digest in controls["source_sha256"].items():
        if file_hash(EVIDENCE / name) != digest:
            raise ValueError(f"The published control data changed: {name}")
    return file_hash(FROZEN)


@lru_cache(maxsize=1)
def selected_roles():
    return json.loads(FROZEN.read_text())["selection_from_val"] == "all_roles_actor_effect"


def case(job):
    event, residual, factual_context, trials = job
    control, thresholds, rule, decoder = configuration()
    scene, state, _ = observation(event, graph())
    reference = anchored_reference(scene, residual, control, decoder)
    truth = recorded_motion(state, scene)
    observed = observed_frames(event)[:len(scene.routes), HISTORY:].T
    installed = assets(control, thresholds)
    nominal = WorldAssets(np.zeros_like(installed.errors), installed.npc, control, *thresholds)
    facts, responses = [], []
    for mode, model in zip(MODES, (installed, nominal), strict=True):
        baseline = execute(scene, reference, state, model, rule, selected_roles())
        facts.append(dict(factual_context, mode=mode, **compare_fact(scene, reference, truth, observed,
                          baseline.trace, baseline.present, baseline)))
        scripts = {}
        for trial in trials:
            key = trial["script"], trial["stimulus_frame"]
            begin, slot = key[1], trial["target_slot"]
            if key not in scripts:
                scripts[key] = execute(scene, reference, state, model, rule, selected_roles(), script=key)
            world = scripts[key]
            signal = paired_stimulus(trial["stimulus"], scene, world.trace, world.present, baseline.trace, baseline.present,
                                     begin, slot, world.summary(), world, baseline, model)
            accepted = next((x for x in world.takeovers if x["slot"] == slot), {})
            withheld = [x for x in world.deferred if x["slot"] == slot and x["frame"] >= begin]
            responses.append(dict(trial | signal, mode=mode, target_relational_role=accepted.get("relational_role"),
                                  target_deferred_count=len(withheld), target_unrelated_deferred_count=sum(x["relational_role"] is None for x in withheld),
                                  baseline_handover_frame=first_switch(baseline, slot, begin)))
    return facts, responses


def run(device, workers):
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select FITWMAMS_ROUND_RUN=traffic_world")
    identity = freeze()
    factual = pd.read_csv(EVIDENCE / "four_modes_factual.csv")
    controlled = pd.read_csv(EVIDENCE / "four_modes_controlled.csv")
    metadata = ["event_id", "recording_id", "topology", "maneuver", "context", "observed_front", "observed_rear",
                "observed_circulating_conflict", "omitted_or_not_entered"]
    factual_context = factual.query('mode == "always_reference"')[metadata].set_index("event_id", drop=False).to_dict("index")
    trial_columns = [*metadata, "script", "stimulus", "stimulus_frame", "target_slot"]
    trials = {k: group.to_dict("records") for k, group in controlled.query('mode == "always_reference"')[trial_columns].groupby("event_id")}
    records = [SimpleNamespace(**item) for item in read_events().query('split == "test"').to_dict("records")]
    cache = WORK / "causal_response_fixed_batches"
    cache.mkdir(exist_ok=True)
    DESTINATION.mkdir(exist_ok=True)
    facts, responses = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        model = References(device)
        for start in range(0, len(records), 64):
            batch = records[start:start + 64]
            shard = cache / f"{start:05d}.json"
            if shard.is_file():
                data = json.loads(shard.read_text())
                if data["freeze_sha256"] != identity or len(data["facts"]) != len(batch) * len(MODES):
                    raise ValueError(f"Incompatible fixed regression batch {shard}")
                a, b = data["facts"], data["trials"]
            else:
                residuals = conditioned_residual(model, [observation(row, graph())[0] for row in batch], [row.event_id for row in batch])
                jobs = [(row, residual, factual_context[row.event_id], trials.get(row.event_id, []))
                        for row, residual in zip(batch, residuals, strict=True)]
                a, b = write_batch(shard, identity, pool.map(case, jobs, chunksize=2))
            facts.extend(a)
            responses.extend(b)
            if start % 256 == 0 or start + 64 >= len(records):
                print(f"Frozen causal action regression: {min(start + 64, len(records))}/{len(records)}", flush=True)
    factual = pd.concat([factual[~factual["mode"].isin(MODES)], pd.DataFrame(facts)], ignore_index=True)
    controlled = pd.concat([controlled[~controlled["mode"].isin(MODES)], pd.DataFrame(responses)], ignore_index=True)
    if not factual.groupby("mode").event_id.nunique().eq(3154).all() or not controlled.groupby(["stimulus", *KEYS])["mode"].nunique().eq(5).all():
        raise ValueError("Fixed regression is missing matched control rows")
    if not controlled.prefix_max_state_difference.eq(0.).all() or controlled.position_step_excess_m.gt(1.e-5).any():
        raise ValueError("Paired prefix or handover state continuity check failed")
    factual.to_csv(DESTINATION / "four_modes_factual.csv", index=False)
    controlled.to_csv(DESTINATION / "four_modes_controlled.csv", index=False)
    for name, frame, summarize, grouping in (("factual", factual, summarize_factual, ["mode"]),
                                             ("controlled", controlled, summarize_stimuli, ["stimulus", "mode"])):
        view = summarize(frame, grouping)
        view.to_csv(DESTINATION / f"{name}_summary.csv", index=False)
        summarize(frame, [*grouping, "maneuver", "context"]).to_csv(DESTINATION / f"{name}_by_context.csv", index=False)
        print(view.to_string(index=False), flush=True)
    contrast(controlled).to_csv(DESTINATION / "paired_controlled_effects.csv", index=False)
    clean = no_prior_contact(factual)
    by_stimulus = {}
    for name, group in controlled.groupby("stimulus"):
        subset = group[group.event_id.isin(clean)]
        by_stimulus[name] = {"full": paired_collision(group), "clean_factual_support": paired_collision(subset),
                             "ablation": paired_collision(group, ABLATION), "handover": handover_readout(group)}
    negative = controlled.query('stimulus == "spatial_negative" and mode == @CANDIDATE')
    added = negative.handover_frame.ge(negative.stimulus_frame) & negative.baseline_handover_frame.lt(0)
    write_json(DESTINATION / "paired_interaction_audit.json", {"freeze_sha256": identity, "verified_paired_prefix": True,
               "stimuli": by_stimulus, "negative_windows": len(negative), "spatial_added_handover": int(added.sum()),
               "spatial_added_without_visible_change": int((added & negative.visible_constraint_change_frame.lt(0)).sum()),
               "source_sha256": {p.name: file_hash(p) for p in DESTINATION.glob("four_modes_*.csv")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=24)
    options = parser.parse_args()
    run(options.device, options.workers)
