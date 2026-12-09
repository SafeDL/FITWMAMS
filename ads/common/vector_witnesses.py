"""Verify vector-planner counterfactuals from the same reached physical prefix."""

import numpy as np

from ads.common.cross_domain_gate_a import assess_world
from ads.common.lanelet_planner import DECISION_FRAMES
from ads.common.lanelet_witness import RESPONSE_FAMILIES, execute, validate_duplicate, verified_world
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from hierarchical_world_model.src.curved_world import tangent
from process_dataset.src.curved_slots import FRAMES
from process_dataset.src.geometry import wrap


def rear_closing(world, frame):
    """Visible overlapping longitudinal corridor and positive rear closing speed."""
    state = world.trace[frame]
    forward = tangent(state[0, 2])
    normal = np.array([-forward[1], forward[0]])
    rows = []
    for i in np.flatnonzero(world.present[frame, 1:]) + 1:
        delta = state[i, :2] - state[0, :2]
        rear_distance = -float(delta @ forward)
        closing = float(state[i, 3] * np.cos(state[i, 2] - state[0, 2]) - state[0, 3])
        if (0 < rear_distance <= world.assets.interaction_distance and closing > 0
                and abs(wrap(state[i, 2] - state[0, 2])) < np.pi / 6
                and abs(delta @ normal) <= (world.size[i, 1] + world.size[0, 1]) / 2):
            rows.append({"slot": int(i), "distance_m": rear_distance, "closing_mps": closing})
    return rows


def find_witnesses(entry, assets, failed, budget):
    """Charge both the first roll and its exact, same-stream verification."""
    attempts, spent = [], 0
    terminal = failed.first_violation
    starts = [max(0, (terminal - gap) // DECISION_FRAMES * DECISION_FRAMES) for gap in (15, 40, 70)]
    for start in dict.fromkeys(starts):
        prefix = failed.commands[:start, 0]
        found, failed_yields = {}, []
        pressure = rear_closing(failed, start)
        for name, variants in RESPONSE_FAMILIES.items():
            for response in variants:
                if budget - spent < 2 * (FRAMES - 1):
                    return {}, None, attempts, spent
                world, _ = execute(entry, assets, NativeTracker, prefix, response)
                spent += world.frame
                safe = bool(verified_world(world))
                event = assess_world({}, world)
                log = {"start": start, "family": name, "preferred": response.preferred, "offset": response.offset,
                       "steps": world.frame, "replay_steps": 0, "safe": safe, "collision_sector": event["collision_sector"],
                       "collision_mechanism": event["collision_mechanism"], "rear_closing": pressure}
                attempts.append(log)
                if not safe:
                    if name == "yield":
                        failed_yields.append(event["collision_sector"] == "rear" and event["collision_mechanism"] == "longitudinal_contact")
                    continue
                check, _ = execute(entry, assets, NativeTracker, prefix, response)
                spent += check.frame
                log["replay_steps"] = check.frame
                if not verified_world(check):
                    raise ValueError("Safe witness failed to replay")
                validate_duplicate(failed, start, world, check)
                actions = [{"frame": start, "kind": name, "preferred": response.preferred, "offset": response.offset}]
                found[name] = (start, check, actions)
                break
            if name == "yield" and name not in found:
                if not (pressure and len(failed_yields) == len(variants) and all(failed_yields)):
                    break
        if len(found) == 2:
            yielding, clearing = (found[k][1] for k in ("yield", "clear"))
            end = min(start + 25, yielding.frame, clearing.frame)
            if end > start and (clearing.trace[start+1:end+1, 0, 3] - yielding.trace[start+1:end+1, 0, 3]).mean() > .05:
                return found, "dual_direction_verified", attempts, spent
        elif set(found) == {"clear"}:
            return found, "single_direction_verified", attempts, spent
    return {}, None, attempts, spent
