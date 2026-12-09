"""Retain the official protective plan when a correction releases needed braking."""

import json
from pathlib import Path
from types import SimpleNamespace

from ads.common.instances import file_hash
from ads.diffusion_planner.policy import DiffusionPlannerPolicy
from ads.diffusion_planner.repair_action_diagnostics import tracker_action
from ads.diffusion_planner.repair_reached_action_diagnostics import front_context
from tools.artifact_paths import resolve_artifact_path


SCHEMA = "diffusion_planner_protective_front_braking_v1"
RULE = {"front_ttc_s": 6.0, "protective_deceleration_mps2": 2.0, "release_margin_mps2": .5}


class FrontBrakePolicy:
    """Choose plans at the same causal observation and planning random stream."""

    def __init__(self, candidate, official):
        self.candidate = candidate
        self.official = official
        self.device = candidate.device
        self.decision = 0

    @classmethod
    def load(cls, path, *, device):
        spec = json.loads(Path(path).read_text())
        if (spec.get("schema") != SCHEMA or spec.get("rule") != RULE
                or file_hash(__file__) != spec["implementation"]["sha256"]):
            raise ValueError("Deployment manifest has a different protective-braking rule")

        def load_component(key):
            ref = spec[key]
            checkpoint = resolve_artifact_path(ref["path"])
            if file_hash(checkpoint) != ref["sha256"]:
                raise ValueError(f"Frozen {key} weights changed")
            return DiffusionPlannerPolicy.load(checkpoint, device=device)

        return cls(load_component("candidate"), load_component("official"))

    def reset(self, context):
        self.candidate.reset(context)
        self.official.reset(context)
        self.decision = 0

    def predict(self, observation, deterministic=True):
        scene = observation["scene"]
        event = SimpleNamespace(initial_states=scene.states, valid=scene.valid,
                                vehicle_dimensions=scene.dimensions, geometry=scene.geometry)
        decision = self.decision
        self.candidate.decision = decision
        proposed = self.candidate.predict(observation, deterministic)
        ttc = front_context(event, scene.states)["ttc_s"]
        if ttc is not None and ttc <= RULE["front_ttc_s"]:
            self.official.decision = decision
            original = self.official.predict(observation, deterministic)
            baseline = tracker_action(event, scene.states[0], original[0])["acceleration"]
            if baseline <= -RULE["protective_deceleration_mps2"]:
                actual = tracker_action(event, scene.states[0], proposed[0])["acceleration"]
                if actual > baseline + RULE["release_margin_mps2"]:
                    proposed = original
        self.decision += 1
        return proposed
