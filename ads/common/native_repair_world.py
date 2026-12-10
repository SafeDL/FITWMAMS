"""Frozen native ADS execution and same-prefix, two-direction witness replay."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ads.common.control import CARL_MAX_STEERING, carl_action_commands
from ads.common.lanelet_native import WorldInput, due
from ads.common.lanelet_witness import RESPONSE_FAMILIES, command_plan, validate_duplicate, verified_world
from ads.common.new_ads_admission import physical_command
from ads.common.randomness import PolicyRandomContext
from hierarchical_world_model.exid_ind.curved_world import CurvedWorld, FRAMES
from process_dataset.shared.recording_split import SEED, sha256


def runtime_hash(dataset):
    if dataset != "exiD":
        raise ValueError(f"Unsupported native CaRL runtime for {dataset}")
    return sha256(Path(__file__))


def witness_target(adapter, inputs, observed, response):
    world = inputs.world
    state = world.trace[world.frame, 0]
    offset = inputs.vehicle.rear_axle_to_center
    plan = command_plan(world, {"offset": offset, "position": state[:2], "heading": state[2]}, response)
    # Convert the causal motion reference into the same two normalized native
    # action coordinates as the CaRL actor. Hold the request at its 10 Hz clock.
    center = plan[:, :2] + offset * np.stack((np.cos(plan[:, 2]) - 1., np.sin(plan[:, 2])), axis=-1)
    speed = np.linalg.norm(np.diff(center[:6], axis=0), axis=-1).mean() / .1
    accel = (speed - state[3]) / .35
    x, y = center[4]
    curve = 2 * y / max(1., x*x + y*y)
    steering = np.arctan(curve * world.size[0, 0])
    action = np.clip([accel / (2.4 if accel >= 0 else 3.2), steering / CARL_MAX_STEERING], -1., 1.)
    acceleration, rate = carl_action_commands(action, steering=state[5], speed=state[3], acceleration=state[4])
    return SimpleNamespace(acceleration=acceleration, rate=rate, error="", actor=action.tolist())


def execute(entry, assets, adapter, *, mode="development", limit=FRAMES-1, prefix=None, response=None):
    meta, scene, reference, past = entry
    if adapter.algorithm != "carl":
        raise ValueError(f"Unsupported native policy {adapter.algorithm}")
    world = CurvedWorld(scene, reference, assets)
    inputs = WorldInput(world, past)
    adapter.reset(inputs, PolicyRandomContext(adapter.algorithm, SEED, mode, meta["instance_id"]))
    decisions = []
    while not world.complete and world.first_violation is None and world.frame < limit:
        f = world.frame
        if prefix is not None and f < len(prefix):
            world.step(prefix[f], external=True)
            continue
        if due(f):
            obs = inputs.build(history=adapter.history)
            target = adapter.decide(obs) if response is None else witness_target(adapter, inputs, obs, response)
            decisions.append({"frame": f, "action": target.actor, "fallback": target.error,
                              "acceleration": float(target.acceleration), "rate": float(target.rate)})
        world.step(physical_command(world, target), external=True)
    return world, decisions


def both_witnesses(entry, assets, adapter, failed, budget):
    """Keep both directions only when independently safe from one reached state."""
    attempts, spent = [], 0
    terminal = failed.first_violation
    starts = [max(f for f in range(max(0, terminal-gap) + 1) if due(f)) for gap in (15, 40, 70)]
    for start in dict.fromkeys(starts):
        prefix = failed.commands[:start, 0]
        witnesses = {}
        for family, variants in RESPONSE_FAMILIES.items():
            for response in variants:
                if budget - spent < 2 * (FRAMES-1):
                    return {}, attempts, spent
                trial, records = execute(entry, assets, adapter, prefix=prefix, response=response)
                spent += trial.frame
                verified = verified_world(trial)
                attempts.append({"start": start, "family": family, "preferred": response.preferred,
                                 "offset": response.offset, "steps": trial.frame, "verified_steps": 0, "safe": verified})
                if verified:
                    check, replayed = execute(entry, assets, adapter, prefix=prefix, response=response)
                    spent += check.frame
                    attempts[-1]["verified_steps"] = check.frame
                    validate_duplicate(failed, start, trial, check)
                    if replayed != records or not verified_world(check):
                        raise ValueError("Witness action or safety outcome failed to reproduce")
                    witnesses[family] = (start, check, replayed)
                    break
            if family not in witnesses:
                break
        if len(witnesses) == 2:
            y, c = (witnesses[key][1] for key in ("yield", "clear"))
            end = min(start + 25, y.frame, c.frame)
            if end > start and np.mean(c.trace[start+1:end+1, 0, 3] - y.trace[start+1:end+1, 0, 3]) > .05:
                return witnesses, attempts, spent
    return {}, attempts, spent
