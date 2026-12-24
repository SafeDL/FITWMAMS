"""Check on Val whether an NPC action changes when the observed ego is removed."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import pandas as pd

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from diffusion.rounD.ablation import conditioned_residual
from diffusion.rounD.reference import References
from hierarchical_world_model.rounD.fixed_interaction_evaluation import (
    configuration,
    freeze_or_verify,
)
from hierarchical_world_model.rounD.handover_calibration import (
    OUTPUT,
    anchored_reference,
    target_outcome,
    validation_summary,
)
from hierarchical_world_model.rounD.interaction_evaluation import (
    extra_negative,
    recorded_motion,
    script_command,
)
from hierarchical_world_model.rounD.interaction_support import (
    MechanismSupportedWorld,
    first_switch,
)
from hierarchical_world_model.rounD.world import DT, autonomous
from hierarchical_world_model.rounD.world_evaluation import (
    assets,
    graph,
    initial_stimuli,
)
from normalizing_flow.rounD.conditions import observation, observed_frames, read_events
from process_dataset.rounD.config import HISTORY, SEED, N


class CausalResponseWorld(MechanismSupportedWorld):
    def __init__(self, scene, reference, model, *, rule, historical, all_roles):
        super().__init__(scene, reference, model, rule=rule, historical=historical, support="direct_contact")
        self.all_roles = all_roles

    def ego_changes_response(self, values, slot):
        settings = self.assets.control
        lower = max(-settings.brake_limit, -values[slot, 3] / DT)
        present = self.present[self.frame]
        without_ego = present.copy()
        without_ego[0] = False
        action = []
        for visible in (present, without_ego):
            acceleration, _ = autonomous(self.vehicles, values, slot, self.scene, self.assets.npc,
                                         settings.steering_limit, visible)
            action.append(min(settings.accel_limit, max(lower, acceleration)))
        return abs(action[0] - action[1]) > 1e-6

    def check_takeover(self, values, external):
        start = len(self.takeovers)
        first = self.first_conflict_frame
        super().check_takeover(values, external)
        accepted = []
        for candidate in self.takeovers[start:]:
            slot = candidate["slot"]
            requires_action_effect = self.all_roles or candidate["relational_role"] == "circulating_priority"
            if requires_action_effect and not self.ego_changes_response(values, slot):
                self.switched[slot] = False
                self.deferred.append(dict(candidate, no_ego_action_effect=True))
            else:
                accepted.append(candidate)
        self.takeovers[start:] = accepted
        if not accepted:
            self.first_conflict_frame = first


def execute(scene, reference, state, model, rule, all_roles, script=None):
    world = CausalResponseWorld(scene, reference, model, rule=rule, historical=state, all_roles=all_roles)
    for frame in range(N - 1):
        command = script_command(*script, frame, world, reference, model.control) if script else None
        world.step(command, external=True)
    return world


def case(job):
    event, residual = job
    control, thresholds, rule, decoder = configuration()
    scene, state, _ = observation(event, graph())
    reference = anchored_reference(scene, residual, control, decoder)
    model = assets(control, thresholds)
    stimuli = initial_stimuli(event, scene, reference)
    trials = [(kind, kind, frame, slot) for kind, (frame, slot) in stimuli.items()]
    observed = observed_frames(event)[:len(scene.routes), HISTORY:].T
    negative = extra_negative(scene, recorded_motion(state, scene), observed, stimuli)
    if negative is not None:
        trials.append(("spatial_negative", *negative))
    factual, responses = [], []
    for arm, all_roles in (("priority_actor_effect", False), ("all_roles_actor_effect", True)):
        base = execute(scene, reference, state, model, rule, all_roles)
        ident = {"event_id": event.event_id, "recording_id": int(event.recording_id), "arm": arm}
        factual.append(dict(ident, retained=int((~base.switched[1:]).sum()), actors=len(scene.routes) - 1))
        staged = {}
        for label, kind, begin, slot in trials:
            key = kind, begin
            if key not in staged:
                staged[key] = execute(scene, reference, state, model, rule, all_roles, script=key)
            world = staged[key]
            after, before = first_switch(world, slot, begin), first_switch(base, slot, begin)
            responses.append(dict(ident, stimulus=label, stimulus_frame=begin, target_slot=slot,
                                  collision=target_outcome(world, slot, begin), handover_after_stimulus=after >= 0,
                                  handover_frame=after, baseline_handover_frame=before))
    return factual, responses


def run(device, workers):
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select FITWMAMS_ROUND_RUN=traffic_world")
    identity = freeze_or_verify()
    control_paths = [OUTPUT / f"interaction_support_val_{name}.csv" for name in ("factual", "pairs")]
    factual_prev, responses_prev = [pd.read_csv(path) for path in control_paths]
    previous = json.loads((OUTPUT / "interaction_support_val_protocol.json").read_text())
    if previous["base_freeze_sha256"] != identity:
        raise ValueError("Full Val control panel used a different world freeze")
    rows = read_events().query('split == "val"')
    events = [SimpleNamespace(**r) for r in rows.to_dict("records")]
    factual, responses = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        model = References(device)
        for start in range(0, len(events), 64):
            batch = events[start:start + 64]
            residuals = conditioned_residual(model, [observation(event, graph())[0] for event in batch],
                                             [event.event_id for event in batch])
            for a, b in pool.map(case, zip(batch, residuals, strict=True), chunksize=2):
                factual.extend(a)
                responses.extend(b)
            if start % 256 == 0 or start + 64 >= len(events):
                print(f"Val observed-ego action attribution: {min(start + 64, len(events))}/{len(events)}", flush=True)
    factual = pd.concat([factual_prev, pd.DataFrame(factual)], ignore_index=True)
    responses = pd.concat([responses_prev, pd.DataFrame(responses)], ignore_index=True)
    keys = ["event_id", "stimulus", "stimulus_frame", "target_slot"]
    if not responses.groupby(keys)["arm"].nunique().eq(factual.arm.nunique()).all():
        raise ValueError("Val interventions are no longer paired across arms")
    detail, summary = validation_summary(factual, responses)
    responses["added_handover"] = responses.handover_frame.ge(0) & responses.baseline_handover_frame.lt(0)
    added = responses.query('stimulus == "spatial_negative"').groupby("arm").added_handover.mean()
    summary = summary.merge(added.rename("added_negative_handover_rate"), left_on="arm", right_index=True)
    eligible = summary.loc[summary.arm.isin(["priority_actor_effect", "all_roles_actor_effect"]) &
                           summary.entry_acceleration.le(0.) & summary.circulating_brake.lt(0.) &
                           summary.spatial_negative.le(0.)]
    chosen = eligible.sort_values(["added_negative_handover_rate", "circulating_brake", "factual_retention"],
                                  ascending=[True, True, False])
    path = OUTPUT / "causal_response_val_summary.csv"
    summary.to_csv(path, index=False)
    detail.to_csv(OUTPUT / "causal_response_val_by_stimulus.csv", index=False)
    responses.to_csv(OUTPUT / "causal_response_val_pairs.csv", index=False)
    factual.to_csv(OUTPUT / "causal_response_val_factual.csv", index=False)
    write_json(OUTPUT / "causal_response_val_protocol.json", {"seed": SEED, "base_freeze_sha256": identity,
               "recordings": sorted(rows.recording_id.unique().tolist()), "windows": len(rows),
               "selected": None if chosen.empty else chosen.iloc[0].arm, "code_sha256": file_hash(__file__),
               "val_summary_sha256": file_hash(path), "previous_val_sha256": {p.name: file_hash(p) for p in control_paths},
               "selection": "Val only; retain ring improvement, no excess target contacts under entry or spatial scripts; then minimize added spatial handovers."})
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=20)
    options = parser.parse_args()
    run(options.device, options.workers)
