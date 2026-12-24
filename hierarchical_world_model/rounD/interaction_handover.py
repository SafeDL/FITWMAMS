"""Interaction-local checks for the roundabout's empirical handover trigger."""

from dataclasses import dataclass

import numpy as np

from hierarchical_world_model.rounD.world import (
    DT,
    FORECAST,
    INTERVAL,
    World,
    autonomous,
    forward,
    leader_for,
    merge_conflict_zones,
    perturb,
    track_reference,
)
from process_dataset.shared.safety_envelope_risk import oriented_box_gap


@dataclass(frozen=True)
class InteractionRule:
    response_comparison: bool = False


def encounter_roles(scene, values, slot):
    """Identify roles from the two observed states and common directed corridors."""
    ego, other = values[0], values[slot]
    ego_path, other_path = scene.paths[0], scene.paths[slot]
    ego_s = ego_path.to_frenet(ego[:3])[0]
    other_s = other_path.to_frenet(other[:3])[0]
    _, gap = leader_for(other_path, other, ego[None], scene.size[:1], scene.size[slot])
    if gap <= 28.:
        return "following"
    ring = frozenset(scene.graph.circulating)
    for entrant, through, entry_s, ring_s, label in (
        (other_path, ego_path, other_s, ego_s, "yielding"),
        (ego_path, other_path, ego_s, other_s, "circulating_priority"),
    ):
        if through.lane(ring_s) not in ring:
            continue
        for entry_gate, ring_gate, _, _ in merge_conflict_zones(entrant, through, ring):
            if -2. <= entry_gate - entry_s <= 18. and -4. <= ring_gate - ring_s <= 24.:
                return label
    return None


def forecast_after_action(path, state, acceleration):
    """Hold one prospective command through a decision interval, then coast."""
    s, d, yaw = path.to_frenet(state[:3])
    duration = INTERVAL * DT
    driven = np.minimum(FORECAST, duration)
    if acceleration < 0.:
        driven = np.minimum(driven, state[3] / -acceleration)
    travel = state[3] * driven + .5 * acceleration * driven**2
    travel += np.maximum(FORECAST - duration, 0.) * max(0., state[3] + acceleration * duration)
    poses = path.from_frenet(s + travel, d * np.exp(-FORECAST), yaw * np.exp(-2 * FORECAST))
    poses[0] = state[:3]
    return poses


def response_support(ego_samples, size_ego, keep_samples, change_samples, size_npc):
    """Compare the two causal responses on identical empirical error draws."""
    keep = oriented_box_gap(ego_samples, size_ego, keep_samples, size_npc)
    change = oriented_box_gap(ego_samples, size_ego, change_samples, size_npc)
    keep_hit, change_hit = (keep <= 0).any(axis=1), (change <= 0).any(axis=1)
    rescued = int((keep_hit & ~change_hit).sum())
    introduced = int((~keep_hit & change_hit).sum())
    return rescued, introduced


class InteractionWorld(World):
    """Preserve 1/16 triggering and constrain its use to evidenced interaction roles."""

    def __init__(self, scene, references, assets, *, rule, mode="selective", historical=None):
        super().__init__(scene, references, assets, mode=mode, historical=historical)
        self.rule = rule
        self.deferred = []

    def supports_priority_response(self, values, slot):
        npc = values[slot]
        control = self.assets.control
        active = self.present[self.frame]
        action, _ = autonomous(self.vehicles, values, slot, self.scene, self.assets.npc, control.steering_limit, active)
        keep, _ = track_reference(self.vehicles[slot], self.references[slot], self.frame, control)
        limit = max(-control.brake_limit, -npc[3] / DT)
        action, keep = np.clip([action, keep], limit, control.accel_limit)
        opponent = perturb(forward(self.scene.paths[0], values[0]), self.assets.errors[:, 0])
        old, new = [perturb(forecast_after_action(self.scene.paths[slot], npc, value), self.assets.errors[:, 1])
                    for value in (keep, action)]
        rescued, introduced = response_support(opponent, self.size[0], old, new, self.size[slot])
        return rescued > introduced, rescued, introduced

    def check_takeover(self, values, external):
        start = len(self.takeovers)
        previous_conflict = self.first_conflict_frame
        super().check_takeover(values, external)
        if len(self.takeovers) == start:
            return
        accepted = []
        for candidate in self.takeovers[start:]:
            slot = candidate["slot"]
            role = encounter_roles(self.scene, values, slot)
            recovered, introduced = 0, 0
            admissible = role is not None
            if role == "circulating_priority" and self.rule.response_comparison:
                admissible, recovered, introduced = self.supports_priority_response(values, slot)
            candidate.update(relational_role=role, response_recovered_draws=recovered, response_introduced_draws=introduced)
            self.switched[slot] = admissible
            if admissible:
                accepted.append(candidate)
            else:
                self.deferred.append(candidate)
        self.takeovers[start:] = accepted
        if not accepted:
            self.first_conflict_frame = previous_conflict
