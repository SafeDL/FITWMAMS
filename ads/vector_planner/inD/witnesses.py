"""Re-execute bounded causal actions from the same physical intersection prefix."""

import numpy as np

from ads.common.cross_domain_gate_a import assess_world
from ads.common.lanelet_planner import DECISION_FRAMES
from ads.common.lanelet_witness import (
    RESPONSE_FAMILIES,
    execute,
    safe_background,
    validate_duplicate,
    verified_world,
)
from ads.common.vector_witnesses import rear_closing
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from process_dataset.exid_ind.curved_slots import FRAMES


def find(entry, assets, failed, budget):
    spent, attempts = 0, []
    starts = dict.fromkeys(
        max(0, failed.first_violation - gap) // DECISION_FRAMES * DECISION_FRAMES for gap in (15, 40, 70)
    )
    for frame in starts:
        prefix = failed.commands[:frame, 0]
        visible_rear = rear_closing(failed, frame)
        threatening = {r["slot"] for r in visible_rear}
        found = {}
        exhausted = {}
        for family, variants in RESPONSE_FAMILIES.items():
            exhausted[family] = True
            for response in variants:
                if budget - spent < 2 * (FRAMES - 1):
                    return {}, None, attempts, spent
                trial, _ = execute(entry, assets, NativeTracker, prefix, response)
                spent += trial.frame
                if (
                    not np.array_equal(trial.trace[: frame + 1], failed.trace[: frame + 1])
                    or not np.array_equal(trial.present[: frame + 1], failed.present[: frame + 1])
                    or not np.array_equal(trial.commands[:frame], failed.commands[:frame])
                ):
                    raise ValueError("Witness left its reached prefix")
                safe = bool(verified_world(trial))
                metrics = assess_world({}, trial)
                row = {
                    "start": frame,
                    "family": family,
                    "preferred": response.preferred,
                    "offset": response.offset,
                    "steps": trial.frame,
                    "safe": safe,
                    "replay_steps": 0,
                    "rear_closing": visible_rear,
                    "collision_sector": metrics["collision_sector"],
                    "collision_mechanism": metrics["collision_mechanism"],
                    "matched_rear_contact": bool(
                        metrics["collision_sector"] == "rear"
                        and metrics["collision_mechanism"] == "longitudinal_contact"
                        and any(i == 0 and j in threatening for i, j in trial.collision_pairs)
                    ),
                    "ego_violation": trial.first_violation is not None,
                    "background_clean": bool(safe_background(trial)),
                }
                attempts.append(row)
                if not safe:
                    exhausted[family] &= row["ego_violation"] and row["background_clean"]
                    continue
                check, _ = execute(entry, assets, NativeTracker, prefix, response)
                spent += check.frame
                row["replay_steps"] = check.frame
                if not verified_world(check) or trial.frame != check.frame:
                    raise ValueError("Successful correction failed deterministic re-execution")
                validate_duplicate(failed, frame, trial, check)
                found[family] = (
                    frame,
                    check,
                    [dict(frame=frame, kind=family, preferred=response.preferred, offset=response.offset)],
                )
                break
        if len(found) == 2:
            yield_world, clear_world = (found[x][1] for x in ("yield", "clear"))
            end = min(frame + 25, yield_world.frame, clear_world.frame)
            if (
                end > frame
                and np.mean(
                    clear_world.trace[frame + 1 : end + 1, 0, 3]
                    - yield_world.trace[frame + 1 : end + 1, 0, 3]
                )
                > 0.05
            ):
                return found, "dual_direction_verified", attempts, spent
        if len(found) == 1 and exhausted[next(iter(set(RESPONSE_FAMILIES) - found.keys()))]:
            return found, "single_direction_verified", attempts, spent
    return {}, None, attempts, spent
