"""Pre-contact behavior/context cells; collision direction is never a label."""

import math
from dataclasses import asdict, dataclass
from itertools import pairwise

import numpy as np

from ads.common.instances import json_hash

FAMILIES = (
    "npc_cut_in",
    "lead_vehicle_braking",
    "ego_lane_change_conflict",
    "rear_approach_and_ego_deceleration",
    "lateral_corridor_restriction",
    "compound_event_sequence",
)


@dataclass(frozen=True)
class BehaviorRules:
    version: str = "paired_observed_events_v1_development"
    dt_s: float = 0.04
    sustain_s: float = 0.2
    brake_mps2: float = -1.5
    rear_closing_mps: float = 2.0
    lateral_speed_mps: float = 0.3
    side_clearance_m: float = 10.0
    order_tolerance_s: float = 0.2
    maximum_events: int = 12
    gap_edges_m: tuple = (0.0, 5.0, 15.0, 30.0, 60.0)
    closing_edges_mps: tuple = (-5.0, -1.0, 1.0, 5.0)

    def __post_init__(self):
        if self.dt_s <= 0 or self.sustain_s < self.dt_s or self.brake_mps2 >= 0:
            raise ValueError("invalid behavior timing or braking threshold")
        if self.maximum_events < 1 or self.order_tolerance_s < 0:
            raise ValueError("invalid event limit or ordering tolerance")
        for edges in (self.gap_edges_m, self.closing_edges_mps):
            if not np.isfinite(edges).all() or any(a >= b for a, b in pairwise(edges)):
                raise ValueError("invalid behavior bin edges")


def sustained_onset(mask, width):
    if len(mask) < width:
        return None
    starts = np.flatnonzero(
        np.convolve(np.asarray(mask, int), np.ones(width, int), "valid") == width
    )
    return int(starts[0]) if len(starts) else None


def describe(states, event, *, rules=None, context_complete=False):
    """Caller supplies only the observed prefix strictly preceding first contact.

    Canonical actor roles use initial physical state, not source slot identity.
    All events are retained up to an explicit overflow marker. Unknown context
    remains different from an observed empty corridor.
    """
    rules = BehaviorRules() if rules is None else rules
    states = np.asarray(states)
    if (
        states.ndim != 3
        or states.shape[1:] != (7, 6)
        or not len(states)
        or not np.isfinite(states).all()
    ):
        raise ValueError("expected finite observed (time,7,6) states")
    width = max(1, math.ceil(rules.sustain_s / rules.dt_s - 1e-9))
    geometry = event.geometry
    ego = states[:, 0]
    ego_lane = geometry.nearest_lane(ego[0, :2])
    ego_lanes = np.array([geometry.nearest_lane(s[:2]) for s in ego])
    valid = np.asarray(event.valid, bool)
    actors = sorted(
        map(int, np.flatnonzero(valid[1:]) + 1), key=lambda i: tuple(states[0, i, :4])
    )
    role_by_slot = {}
    role_counts = {}
    for slot in actors:
        initial = states[0, slot]
        side = (
            "same"
            if geometry.nearest_lane(initial[:2]) == ego_lane
            else ("left" if initial[1] > ego[0, 1] else "right")
        )
        gap = float(initial[0] - ego[0, 0])
        half_length = float(
            (event.vehicle_dimensions[0, 0] + event.vehicle_dimensions[slot, 0]) / 2
        )
        relation = (
            "front"
            if gap > half_length
            else "rear"
            if gap < -half_length
            else "alongside"
        )
        base = side + "_" + relation
        role_by_slot[slot] = f"{base}:{role_counts.get(base, 0)}"
        role_counts[base] = role_counts.get(base, 0) + 1
    events, families = [], set()

    def add(mask, name, slot, family):
        frame = sustained_onset(mask, width)
        if frame is not None:
            events.append(
                {"frame": frame, "role": role_by_slot.get(slot, "ego"), "event": name}
            )
            families.add(family)
        return frame

    lateral_change = sustained_onset(ego_lanes != ego_lane, width)
    for slot in actors:
        other = states[:, slot]
        dx, dy = (other[:, :2] - ego[:, :2]).T
        half_width = float(
            (event.vehicle_dimensions[0, 1] + event.vehicle_dimensions[slot, 1]) / 2
        )
        half_length = float(
            (event.vehicle_dimensions[0, 0] + event.vehicle_dimensions[slot, 0]) / 2
        )
        occupied_ego = np.abs(dy) < half_width
        other_initial_lane = geometry.nearest_lane(other[0, :2])
        if other_initial_lane != ego_lane:
            add(
                (np.abs(other[:, 1] - geometry.center_y(ego_lane)) < half_width)
                & (ego_lanes == ego_lane)
                & (dx > -half_length),
                "npc_entry",
                slot,
                "npc_cut_in",
            )
        add(
            (dx > half_length) & occupied_ego & (other[:, 4] <= rules.brake_mps2),
            "lead_braking",
            slot,
            "lead_vehicle_braking",
        )
        add(
            (dx < -half_length)
            & occupied_ego
            & (other[:, 2] - ego[:, 2] > rules.rear_closing_mps)
            & (ego[:, 4] <= rules.brake_mps2),
            "rear_approach_with_ego_braking",
            slot,
            "rear_approach_and_ego_deceleration",
        )
        side = (
            (np.abs(dx) - half_length <= rules.side_clearance_m)
            & (np.abs(dy) >= half_width)
            & (np.abs(dy) <= half_width + 4)
        )
        add(side, "side_restriction", slot, "lateral_corridor_restriction")
        if lateral_change is not None:
            target_lane = ego_lanes[lateral_change]
            other_lanes = np.array([geometry.nearest_lane(s[:2]) for s in other])
            conflict = (other_lanes == target_lane) & (
                np.abs(dx) - half_length <= rules.side_clearance_m
            )
            conflict[:lateral_change] = False
            add(
                conflict,
                "ego_lane_entry_with_neighbor",
                slot,
                "ego_lane_change_conflict",
            )
    events.sort(key=lambda e: (e["frame"], e["role"], e["event"]))
    overflow = len(events) > rules.maximum_events
    retained = events[: rules.maximum_events]
    # Pairwise timing avoids changing the key under arbitrary time-bucket origins.
    order = []
    for i, a in enumerate(retained):
        for j in range(i + 1, len(retained)):
            delta = (retained[j]["frame"] - a["frame"]) * rules.dt_s
            order.append(
                [
                    i,
                    j,
                    "concurrent"
                    if delta <= rules.order_tolerance_s + 1e-9
                    else "before",
                ]
            )
    principal_frame = retained[0]["frame"] if retained else 0
    occupancy, conditions = [], []
    for direction in (-1, 0, 1):
        lane = (
            ego_lane if direction == 0 else geometry.adjacent_lane(ego_lane, direction)
        )
        roles = []
        if lane is None:
            occupancy.append([direction, "road_boundary"])
            continue
        for slot in actors:
            other = states[principal_frame, slot]
            if geometry.nearest_lane(other[:2]) != lane:
                continue
            dx = float(other[0] - ego[principal_frame, 0])
            half_length = float(
                (event.vehicle_dimensions[0, 0] + event.vehicle_dimensions[slot, 0]) / 2
            )
            relation = (
                "front"
                if dx > half_length
                else "rear"
                if dx < -half_length
                else "alongside"
            )
            roles.append(relation)
            closing = float(ego[principal_frame, 2] - other[2]) * (1 if dx >= 0 else -1)
            conditions.append(
                [
                    direction,
                    relation,
                    int(
                        np.searchsorted(
                            rules.gap_edges_m, abs(dx) - half_length, side="right"
                        )
                    ),
                    int(
                        np.searchsorted(rules.closing_edges_mps, closing, side="right")
                    ),
                ]
            )
        occupancy.append(
            [
                direction,
                sorted(roles)
                if roles
                else ("empty" if context_complete else "unknown_or_omitted"),
            ]
        )
    if len(families) > 1:
        families.add("compound_event_sequence")
    key = {
        "events": [[e["role"], e["event"]] for e in retained],
        "order": order,
        "overflow": overflow,
        "occupancy": occupancy,
        "conditions": sorted(conditions),
        "known": bool(families),
        "rules_hash": json_hash(asdict(rules)),
    }
    return {
        "cell": json_hash(key),
        "known": bool(families),
        "families": sorted(families),
        "events": events,
        "canonical": key,
        "observed_horizon_s": (len(states) - 1) * rules.dt_s,
        "context_complete": context_complete,
    }


def precontact_states(result):
    """Collision labels select the truncation boundary, never the event class."""
    for tick, row in enumerate(result.diagnostics):
        pairs = np.asarray(row.get("collision_pairs", np.zeros((7, 7), bool)))
        crashed = np.asarray(row.get("crashed", np.zeros(7, bool)))
        if pairs[0].any() or crashed[0]:
            return result.states[: tick + 1]
    return (
        result.states[:-1] if result.record.get("collision", False) else result.states
    )
