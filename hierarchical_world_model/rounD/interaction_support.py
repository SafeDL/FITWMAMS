"""Val diagnostic for whether the empirical trigger supports the identified interaction."""

import argparse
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
from hierarchical_world_model.rounD.interaction_handover import InteractionWorld
from hierarchical_world_model.rounD.world import (
    FORECAST_FRAMES,
    forward,
    reference_future,
)
from hierarchical_world_model.rounD.world_evaluation import (
    assets,
    graph,
    initial_stimuli,
)
from normalizing_flow.rounD.conditions import observation, observed_frames, read_events
from process_dataset.rounD.config import HISTORY, SEED, N
from process_dataset.shared.safety_envelope_risk import oriented_box_gap


class MechanismSupportedWorld(InteractionWorld):
    def __init__(self, scene, reference, model, *, rule, support, historical):
        super().__init__(scene, reference, model, rule=rule, historical=historical)
        self.support = support

    def nominal_new_contact(self, values, slot):
        current = forward(self.scene.paths[0], values[0])
        expected = self.references[0, (self.frame + FORECAST_FRAMES).clip(None, N - 1), :3]
        reference = reference_future(self.references[slot], self.frame, values[slot], self.scene.paths[slot])
        return ((oriented_box_gap(current, self.size[0], reference, self.size[slot]) <= 0).any() and
                not (oriented_box_gap(expected, self.size[0], reference, self.size[slot]) <= 0).any())

    def check_takeover(self, values, external):
        start = len(self.takeovers)
        first = self.first_conflict_frame
        super().check_takeover(values, external)
        accepted = []
        for candidate in self.takeovers[start:]:
            slot = candidate["slot"]
            if candidate["relational_role"] == "following":
                role_support = candidate["following_support"]
            else:
                role_support = candidate["merge_support"]
            if role_support > 0. or (self.support == "direct_contact" and self.nominal_new_contact(values, slot)):
                accepted.append(candidate)
            else:
                self.switched[slot] = False
                self.deferred.append(dict(candidate, missing_mechanism_support=True))
        self.takeovers[start:] = accepted
        if not accepted:
            self.first_conflict_frame = first


def execute(scene, reference, state, model, rule, arm, script=None):
    if arm in ("always_reference", "paired_response"):
        mode = "reference" if arm == "always_reference" else "selective"
        world = InteractionWorld(scene, reference, model, rule=rule, mode=mode, historical=state)
    else:
        world = MechanismSupportedWorld(scene, reference, model, rule=rule, support=arm, historical=state)
    for frame in range(N - 1):
        command = script_command(*script, frame, world, reference, model.control) if script else None
        world.step(command, external=True)
    return world


def first_switch(world, slot, begin):
    return next((x["frame"] for x in world.takeovers if x["slot"] == slot and x["frame"] >= begin), -1)


def case(job):
    event, residual = job
    control, thresholds, rule, decoder = configuration()
    scene, state, _ = observation(event, graph())
    reference = anchored_reference(scene, residual, control, decoder)
    model = assets(control, thresholds)
    stimuli = initial_stimuli(event, scene, reference)
    trials = [(kind, kind, frame, slot) for kind, (frame, slot) in stimuli.items()]
    observed = observed_frames(event)[:len(scene.routes), HISTORY:].T
    neg = extra_negative(scene, recorded_motion(state, scene), observed, stimuli)
    if neg is not None:
        trials.append(("spatial_negative", *neg))
    factual, responses = [], []
    for arm in ("always_reference", "paired_response", "role_support", "direct_contact"):
        baseline = execute(scene, reference, state, model, rule, arm)
        ident = {"event_id": event.event_id, "recording_id": int(event.recording_id), "arm": arm}
        factual.append(dict(ident, retained=int((~baseline.switched[1:]).sum()), actors=len(scene.routes) - 1))
        modified = {}
        for label, kind, begin, slot in trials:
            key = kind, begin
            if key not in modified:
                modified[key] = execute(scene, reference, state, model, rule, arm, key)
            world = modified[key]
            switch = first_switch(world, slot, begin)
            prior = first_switch(baseline, slot, begin)
            responses.append(dict(ident, stimulus=label, stimulus_frame=begin, target_slot=slot,
                                  collision=target_outcome(world, slot, begin), handover_after_stimulus=switch >= 0,
                                  handover_frame=switch, baseline_handover_frame=prior))
    return factual, responses


def run(device, workers):
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select FITWMAMS_ROUND_RUN=traffic_world")
    identity = freeze_or_verify()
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
                print(f"Val interaction support: {min(start + 64, len(events))}/{len(events)}", flush=True)
    factual, responses = pd.DataFrame(factual), pd.DataFrame(responses)
    detail, summary = validation_summary(factual, responses)
    responses["added_handover"] = responses.handover_frame.ge(0) & responses.baseline_handover_frame.lt(0)
    extra = responses.query('stimulus == "spatial_negative"').groupby("arm").added_handover.mean()
    summary = summary.merge(extra.rename("added_negative_handover_rate"), left_on="arm", right_index=True)
    summary.to_csv(OUTPUT / "interaction_support_val_summary.csv", index=False)
    detail.to_csv(OUTPUT / "interaction_support_val_by_stimulus.csv", index=False)
    responses.to_csv(OUTPUT / "interaction_support_val_pairs.csv", index=False)
    factual.to_csv(OUTPUT / "interaction_support_val_factual.csv", index=False)
    write_json(OUTPUT / "interaction_support_val_protocol.json", {"seed": SEED, "recordings": sorted(rows.recording_id.unique().tolist()),
               "windows": len(rows), "base_freeze_sha256": identity, "selected": None,
               "code_sha256": file_hash(__file__),
               "variants": {"role_support": "Require at least one paired error trajectory for the specific following or merging mechanism.",
                            "direct_contact": "Allow nominal added oriented contact alongside paired mechanism-specific support."},
               "stage": "Val diagnostic; frozen Test results are retained independently."})
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=22)
    options = parser.parse_args()
    run(options.device, options.workers)
