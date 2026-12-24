"""Verify causal exiD remedies using CaRL's own action coordinates and execution clock."""

from types import SimpleNamespace

import numpy as np

from ads.common.control import CARL_CONTROL_DT, CARL_MAX_STEERING, carl_action_commands
from ads.common.lanelet_native import due
from ads.common.lanelet_witness import (
    RESPONSE_FAMILIES,
    command_plan,
    safe_background,
    validate_duplicate,
    verified_world,
)
from ads.common.new_ads_admission import physical_command
from ads.common.nuplan.features import rear_offset
from ads.common.vector_witnesses import rear_closing
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from hierarchical_world_model.exid_ind.curved_world import (
    DT,
    FRAMES,
    CurvedWorld,
    tangent,
)
from process_dataset.shared.geometry import wrap


def rear_contact(world, threats):
    """Match the approaching rear actor at intervention to the colliding actor."""
    frame = world.frame
    ego = world.trace[frame, 0]
    forward = tangent(ego[2])
    normal = np.array([-forward[1], forward[0]])
    for slot in (s for i, s in world.collision_pairs if i == 0 and s in threats):
        actor = world.trace[frame, slot]
        delta = actor[:2] - ego[:2]
        along = delta @ forward
        if (along < 0. and -along >= abs(delta @ normal)
                and abs(wrap(actor[2] - ego[2])) <= np.pi / 6):
            return True
    return False


def execute_response(entry, assets, prefix, response):
    _, scene, reference, _ = entry
    world = CurvedWorld(scene, reference, assets)
    offset = rear_offset(scene.size)
    records = []
    while (
        not world.complete and world.first_violation is None and safe_background(world)
    ):
        frame = world.frame
        if frame < len(prefix):
            world.step(prefix[frame], external=True)
            continue
        if due(frame):
            state = world.trace[frame, 0]
            pose = {
                "position": state[:2],
                "heading": state[2],
                "offset": offset,
                "state": np.r_[state[:2], max(0.001, state[3]) * tangent(state[2])],
            }
            plan = command_plan(world, pose, response)
            acceleration, next_angle = NativeTracker(plan, pose, frame).command(world)
            rate = (next_angle - state[5]) / DT
            action = np.clip(
                [
                    acceleration / (2.4 if acceleration >= 0 else 3.2),
                    (state[5] + CARL_CONTROL_DT * rate) / CARL_MAX_STEERING,
                ],
                -1.0,
                1.0,
            )
            actual, actual_rate = carl_action_commands(
                action, steering=state[5], speed=state[3], acceleration=state[4]
            )
            target = SimpleNamespace(acceleration=actual, rate=actual_rate)
            records.append(
                {
                    "frame": frame,
                    "action": action.tolist(),
                    "acceleration": actual,
                    "rate": actual_rate,
                    "fallback": "",
                }
            )
        world.step(physical_command(world, target), external=True)
    return world, records


def verify(entry, assets, failed, budget):
    terminal = failed.first_violation
    starts = dict.fromkeys(
        max(f for f in range(max(0, terminal - gap) + 1) if due(f))
        for gap in (15, 40, 70)
    )
    spent, attempts = 0, []
    for start in starts:
        prefix = failed.commands[:start, 0]
        threats = rear_closing(failed, start)
        rear_slots = {item["slot"] for item in threats}
        found, rear_failures = {}, []
        for family, variants in RESPONSE_FAMILIES.items():
            for response in variants:
                if budget - spent < 2 * (FRAMES - 1):
                    return {}, None, attempts, spent
                trial, actions = execute_response(entry, assets, prefix, response)
                spent += trial.frame
                safe = bool(verified_world(trial))
                rear_hit = rear_contact(trial, rear_slots)
                record = {
                    "start": start,
                    "family": family,
                    "preferred": response.preferred,
                    "offset": response.offset,
                    "safe": safe,
                    "steps": trial.frame,
                    "replay_steps": 0,
                    "rear_closing": threats,
                    "rear_contact": rear_hit,
                }
                attempts.append(record)
                if not safe:
                    if family == "yield":
                        rear_failures.append(
                            rear_hit and safe_background(trial) and not trial.offroad[0]
                        )
                    continue
                replay, replayed = execute_response(entry, assets, prefix, response)
                spent += replay.frame
                record["replay_steps"] = replay.frame
                if replayed != actions or not verified_world(replay):
                    raise ValueError(
                        "Closed-loop correction actions or outcomes changed on replay"
                    )
                validate_duplicate(failed, start, trial, replay)
                found[family] = (start, replay, replayed)
                break
            if (
                family == "yield"
                and not found
                and not (
                    rear_slots
                    and len(rear_failures) == len(variants)
                    and all(rear_failures)
                )
            ):
                break
        if set(found) == {"clear"}:
            return found, "single_direction_verified", attempts, spent
        if set(found) == {"yield", "clear"}:
            first, second = (found[key][1] for key in ("yield", "clear"))
            end = min(start + 25, first.frame, second.frame)
            if (
                end > start
                and np.mean(
                    second.trace[start + 1 : end + 1, 0, 3]
                    - first.trace[start + 1 : end + 1, 0, 3]
                )
                > 0.05
            ):
                return found, "dual_direction_verified", attempts, spent
    return {}, None, attempts, spent
