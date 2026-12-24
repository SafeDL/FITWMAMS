"""Frozen CaRL student deployment with a causal longitudinal brake overlay."""

from pathlib import Path

import numpy as np

from ads.carl.policy import CaRLPolicy
from ads.carl.repair_interaction import (
    CONTEXT_SCHEMA,
    CaRLStudentPolicy,
    corridor_context,
)
from ads.carl.repair_protocol import OFFICIAL, read, reference, save_once, verify
from ads.common.control import carl_action_commands
from tools.artifact_paths import relocated_source_digest

SCHEMA = "carl_contextual_repair"
RULE = dict(front_ttc_s=6., front_gap_m=25., closing_mps=.3,
            protective_deceleration_mps2=.6, release_margin_mps2=.15)


def target_acceleration(action, measurements):
    value, _ = carl_action_commands(action, steering=measurements[6],
                                    speed=np.linalg.norm(measurements[2:4]),
                                    acceleration=measurements[4])
    return float(value)


def closing_constraint(context):
    ttc, gap, closing = (context[key] for key in ("ttc_s", "gap_m", "closing_mps"))
    return (ttc is not None and ttc <= RULE["front_ttc_s"]) or (
        gap is not None and gap < RULE["front_gap_m"] and closing > RULE["closing_mps"]
    )


def protects(context, proposed_acceleration, official_acceleration):
    return (closing_constraint(context) and official_acceleration <= -RULE["protective_deceleration_mps2"]
            and proposed_acceleration > official_acceleration + RULE["release_margin_mps2"])


class CaRLFrontBrakePolicy:
    algorithm = "carl"

    def __init__(self, candidate, official):
        self.candidate, self.official = candidate, official
        self.device, self.network = candidate.device, candidate.network
        self.decision = self.retained_decisions = 0

    def reset(self, context):
        self.candidate.reset(context)
        self.official.reset(context)
        self.decision = self.retained_decisions = 0

    @classmethod
    def load(cls, path, *, device="cpu"):
        spec = read(path)
        for name in ("implementation", "context_implementation"):
            source = spec[name]
            source["sha256"] = relocated_source_digest(source["path"], source["sha256"])
        if spec != deployment_spec(spec["candidate"], spec["interaction_projection"]):
            raise ValueError("Frozen CaRL repair deployment changed")
        candidate = CaRLStudentPolicy.load(verify(spec["candidate"]), device=device)
        if hasattr(candidate.network, "interaction_projection") != spec["interaction_projection"]:
            raise ValueError("CaRL checkpoint and deployment projection differ")
        return cls(candidate, CaRLPolicy.load(verify(spec["official"]), device=device))

    def predict(self, observation, deterministic=True):
        scene = observation.scene
        front, _ = corridor_context(scene.valid, scene.dimensions, scene.states)
        self.candidate.decision = self.decision
        candidate, state = self.candidate.predict(observation, deterministic)
        if closing_constraint(front):
            self.official.decision = self.decision
            official, _ = self.official.predict(observation, deterministic)
            measurement = observation["measurements"]
            if protects(front, target_acceleration(candidate, measurement),
                        target_acceleration(official, measurement)):
                candidate = candidate.copy()
                candidate[0] = official[0]
                self.retained_decisions += 1
        self.decision += 1
        return candidate, state


def deployment_spec(candidate, interaction):
    return dict(schema=SCHEMA, rule=RULE, candidate=candidate, official=reference(OFFICIAL),
                interaction_projection=interaction, interaction_features=list(CONTEXT_SCHEMA) if interaction else [],
                implementation=reference(__file__),
                context_implementation=reference(Path(__file__).with_name("repair_interaction.py")))


def deployment(candidate, destination, *, interaction):
    save_once(destination, deployment_spec(reference(candidate), interaction))
    return reference(destination)
