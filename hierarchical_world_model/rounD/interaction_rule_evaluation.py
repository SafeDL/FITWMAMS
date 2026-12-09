"""Compare causal role and response checks on rounD validation recordings."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import pandas as pd

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from diffusion.rounD.ablation import OUTPUT as DIFFUSION_RESULTS, conditioned_residual
from diffusion.rounD.reference import References
from hierarchical_world_model.rounD.handover_calibration import OUTPUT, anchored_reference, target_outcome, validation_summary
from hierarchical_world_model.rounD.interaction_evaluation import extra_negative, recorded_motion, script_command
from hierarchical_world_model.rounD.interaction_handover import InteractionRule, InteractionWorld
from hierarchical_world_model.rounD.world import Control, World
from hierarchical_world_model.rounD.world_evaluation import assets, graph, initial_stimuli
from normalizing_flow.rounD.conditions import observation, observed_frames, read_events
from normalizing_flow.rounD.staged_flow import BASELINES
from process_dataset.rounD.config import RESULTS, HISTORY, N, SEED, WORK

ORIGINAL = (1.85, 2.5)
EARLIER = (1.25, 1.75)
ARMS = {"always_reference": (ORIGINAL, None), "original": (ORIGINAL, None),
        "directed_roles": (ORIGINAL, InteractionRule(False)),
        "paired_response": (ORIGINAL, InteractionRule(True)),
        "paired_response_earlier": (EARLIER, InteractionRule(True))}

from tools.dataset_paths import world_component


DIFFUSION_RESULTS = world_component(RESULTS, "diffusion")


def execute(scene, reference, state, installed, mode, rule, script=None):
    if rule is None:
        world = World(scene, reference, installed, mode=mode, historical=state)
    else:
        world = InteractionWorld(scene, reference, installed, rule=rule, mode=mode, historical=state)
    for frame in range(N - 1):
        command = script_command(*script, frame, world, reference, installed.control) if script else None
        world.step(command, external=True)
    return world


def case(job):
    event, residual, control, decoder = job
    scene, state, _ = observation(event, graph())
    reference = anchored_reference(scene, residual, control, decoder)
    stimuli = initial_stimuli(event, scene, reference)
    trials = [(kind, kind, frame, slot) for kind, (frame, slot) in stimuli.items()]
    observed = observed_frames(event)[:len(scene.routes), HISTORY:].T
    negative = extra_negative(scene, recorded_motion(state, scene), observed, stimuli)
    if negative:
        trials.append(("spatial_negative", *negative))
    factual, responses = [], []
    for arm, (thresholds, rule) in ARMS.items():
        model = assets(control, thresholds)
        mode = "reference" if arm == "always_reference" else "selective"
        world = execute(scene, reference, state, model, mode, rule)
        identity = {"event_id": event.event_id, "recording_id": int(event.recording_id), "arm": arm}
        factual.append(dict(identity, retained=int((~world.switched[1:]).sum()), actors=len(scene.routes) - 1))
        for label, script, frame, slot in trials:
            sim = execute(scene, reference, state, model, mode, rule, (script, frame))
            decisions = [e for e in sim.takeovers if e["slot"] == slot and e["frame"] >= frame]
            deferred = [e for e in getattr(sim, "deferred", ()) if e["slot"] == slot and e["frame"] >= frame]
            responses.append(dict(identity, stimulus=label, target_slot=slot, stimulus_frame=frame,
                                  collision=target_outcome(sim, slot, frame), handover_after_stimulus=bool(decisions),
                                  first_handover=decisions[0]["frame"] if decisions else -1,
                                  supported_deferred=len(deferred),
                                  deferred_without_role=sum(x["relational_role"] is None for x in deferred),
                                  deferred_priority=sum(x["relational_role"] == "circulating_priority" for x in deferred)))
    return factual, responses


def run(device, workers):
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select FITWMAMS_ROUND_RUN=traffic_world")
    decoder_path = DIFFUSION_RESULTS / "anchored_test_freeze.json"
    freeze = json.loads(decoder_path.read_text())
    decoder = freeze["arms"][freeze["selected"]]
    if freeze["weight_sha256"] != file_hash(DIFFUSION_RESULTS / "reference_diffusion.pt"):
        raise ValueError("Residual weights changed after Val calibration")
    control_path = BASELINES / "reference_tracking.json"
    control = Control(**json.loads(control_path.read_text())["control"])
    rows = read_events().query('split == "val"').groupby(["recording_id", "topology"], group_keys=False).sample(
        frac=.20, random_state=SEED).sort_index()
    recorded = [SimpleNamespace(**row) for row in rows.to_dict("records")]
    factual, responses = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        model = References(device)
        for offset in range(0, len(recorded), 64):
            batch = recorded[offset:offset + 64]
            residuals = conditioned_residual(model, [observation(row, graph())[0] for row in batch], [row.event_id for row in batch])
            for facts, trials in pool.map(case, [(row, noise, control, decoder) for row, noise in zip(batch, residuals, strict=True)], chunksize=2):
                factual.extend(facts)
                responses.extend(trials)
            print(f"Val causal role and response checks: {min(offset + 64, len(recorded))}/{len(recorded)}", flush=True)
    factual, responses = pd.DataFrame(factual), pd.DataFrame(responses)
    detail, candidates = validation_summary(factual, responses)
    factual.to_csv(OUTPUT / "interaction_rule_val_factual.csv", index=False)
    responses.to_csv(OUTPUT / "interaction_rule_val_responses.csv", index=False)
    detail.to_csv(OUTPUT / "interaction_rule_val_by_stimulus.csv", index=False)
    candidates.to_csv(OUTPUT / "interaction_rule_val_candidates.csv", index=False)
    viable = candidates.loc[candidates.arm.isin(["directed_roles", "paired_response", "paired_response_earlier"]) &
                            candidates.entry_acceleration.le(0.) & candidates.circulating_brake.lt(0.)]
    selected = None if viable.empty else viable.sort_values(["negative_handover_rate", "factual_retention", "circulating_brake"],
                                                            ascending=[True, False, True]).iloc[0].arm
    write_json(OUTPUT / "interaction_rule_val_protocol.json", {"seed": SEED, "windows": len(rows), "val_recordings": sorted(rows.recording_id.unique().tolist()),
          "selected": selected, "decoder_manifest_sha256": file_hash(decoder_path), "npc_sha256": file_hash(WORK / "npc_calibration.npz"),
          "arms": {name: {"thresholds": vals[0], "pair_roles": vals[1] is not None,
                           "paired_priority_response": bool(vals[1] and vals[1].response_comparison)} for name, vals in ARMS.items()},
          "selection": "Val only; require no entry contact increase and a reduction under in-ring braking, then rank negative handovers, factual retention, and braking benefit."})
    print(candidates.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=22)
    opts = parser.parse_args()
    run(opts.device, opts.workers)
