"""Paired Val script tests. All selections use logged context, never rollout outcomes."""

import argparse
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
import torch

from hierarchical_world_model.src.core.utils import load_yaml
from hierarchical_world_model.src.evaluation import bridge
from hierarchical_world_model.src.shared_evaluation import (
    highway_rollout,
    scene_randomness,
)
from hierarchical_world_model.src.takeover import AlwaysAutonomous
from hierarchical_world_model.src.tracking import TrackingConfig
from tools.artifact_paths import PROJECT_ROOT

ROOT = PROJECT_ROOT / "results/hierarchical_world_model"
SEED = 20260926
START = 25
MODES = ("reference", "autonomous", "selective")
KINDS = ("free", "following", "cut_in", "release")
CONTEXTS = ("none", "front", "rear", "both", "unknown")
QUOTA = 3


@dataclass
class Trace:
    states: np.ndarray  # x, y, yaw, speed
    active: np.ndarray
    action: np.ndarray
    owned: np.ndarray
    contact: np.ndarray
    offroad: np.ndarray
    full_state: np.ndarray


def strata(state, visible, unknown):
    ego = state[0]
    dx, dy = (state[1:, :2] - ego[:2]).T
    c, s = np.cos(ego[2]), np.sin(ego[2])
    x, y = dx * c + dy * s, dy * c - dx * s
    near = visible[1:] & (abs(x) < 60)
    same = near & (abs(y) < 1.8)
    for offset in (0.0, -3.5, 3.5):
        target = near & (abs(y - offset) < 1.8)
        front, rear = (target & (x > 0)).any(), (target & (x <= 0)).any()
        context = "unknown" if unknown else CONTEXTS[int(front) + 2 * int(rear)]
        if not offset:
            yield ("following" if front else "free"), context, offset
        elif rear:
            yield "cut_in", context, offset
        elif (same & (x < 0)).any():
            yield "release", context, offset


def first(mask, start=0):
    frames = np.flatnonzero(mask[start:])
    return start + int(frames[0]) if len(frames) else None


def compare(key, mode, base, change, sizes):
    for field in ("full_state", "active", "action", "owned", "contact", "offroad"):
        end = START + int(field in ("full_state", "active"))
        if not np.array_equal(
            getattr(base, field)[:end], getattr(change, field)[:end], equal_nan=True
        ):
            raise ValueError(f"Prefix mismatch {key} {mode} {field}")
    baseline_exit = first(base.offroad.any(axis=1))
    branch_exit = first(change.offroad.any(axis=1))
    contact = first(change.contact)
    stop = first(base.contact | change.contact)
    end = 149 if stop is None else stop
    rows = []
    for i in range(1, len(sizes)):
        a, b = base.states, change.states
        valid = (base.active[:, [0, i]] & change.active[:, [0, i]]).all(1)
        valid[end:] = False
        valid[:START] = False
        # Relative position in the focal NPC frame and closing speed along its heading.
        features = []
        for states in (a, b):
            ego, npc = states[:, 0], states[:, i]
            dx, dy = (ego[:, :2] - npc[:, :2]).T
            c, s = np.cos(npc[:, 2]), np.sin(npc[:, 2])
            features.append(
                (
                    dx * c + dy * s,
                    dy * c - dx * s,
                    npc[:, 3] - ego[:, 3] * np.cos(ego[:, 2] - npc[:, 2]),
                )
            )
        local = np.logical_or.reduce(
            [
                (abs(u) < 50) & (abs(v) < (sizes[0, 1] + sizes[i, 1]) / 2 + 1.0)
                for u, v, _ in features
            ]
        )
        delta = np.abs(np.subtract(features[0], features[1]))
        effect = (
            valid & local & ((delta[0] > 0.5) | (delta[1] > 0.25) | (delta[2] > 0.5))
        )
        far = valid.any() and all(
            (np.hypot(u, v)[valid] > 60).all() for u, v, _ in features
        )
        separated = (
            valid.sum() >= 25
            and not (local & valid).any()
            and all((np.hypot(u, v)[valid] > 20).all() for u, v, _ in features)
        )
        group = (
            "local_changed"
            if effect.any()
            else "far"
            if far
            else "separated"
            if separated
            else "other"
            if valid.any()
            else "unobserved"
        )
        own, old = change.owned[:, i - 1], base.owned[:, i - 1]
        action = np.abs(change.action[:, i - 1] - base.action[:, i - 1])
        detected = valid[:-1] & ((action[:, 0] > 0.2) | (action[:, 1] > 0.01))
        continuous = (
            change.active[1:, i] & change.active[:-1, i] & (np.arange(149) < end)
        )
        step = np.linalg.norm(np.diff(b[:, i, :2], axis=0), axis=1)
        residual = abs(step - b[:-1, i, 3] * 0.04)
        dv = abs(np.diff(b[:, i, 3])) / 0.04
        at_switch = continuous & own & ~np.r_[False, own[:-1]]
        if not np.isfinite(b[change.active]).all():
            raise ValueError(f"Nonfinite states {key}")
        rows.append(
            dict(
                **key,
                mode=mode,
                slot=i,
                group=group,
                prefix_equal=True,
                stimulus=START,
                prefix_frames=START + 1,
                constraint=first(effect),
                ownership=first(own),
                extra_ownership=first(valid[:-1] & own & ~old),
                action=first(detected),
                first_contact=contact,
                first_offroad=branch_exit,
                baseline_first_offroad=baseline_exit,
                baseline_ego_offroad=bool(base.offroad[:, 0].any()),
                baseline_npc_offroad=bool(base.offroad[:, i].any()),
                exit_by_contact=contact is not None
                and branch_exit is not None
                and branch_exit <= contact,
                baseline_contact=first(base.contact),
                offroad=bool(change.offroad[:, i].any()),
                ego_offroad=bool(change.offroad[:, 0].any()),
                post_frames=int(valid.sum()),
                max_step_error_m=residual[continuous].max(initial=0),
                max_abs_accel=dv[continuous].max(initial=0),
                switch_error_m=residual[at_switch].max() if at_switch.any() else None,
                switch_accel=dv[at_switch].max() if at_switch.any() else None,
            )
        )
    return rows


def high_cases():
    cfg = load_yaml(PROJECT_ROOT / "hierarchical_world_model/config.yaml")
    bridge.initialize_worker(cfg, "val")
    _, arrays, rows, *_ = bridge._DATA
    omitted = (
        pd.read_csv(
            PROJECT_ROOT / "results/evt/highD/natural_segments.csv",
            usecols=["segment_id", "num_untracked_candidates"],
        )
        .set_index("segment_id")
        .num_untracked_candidates
    )
    for index in np.random.default_rng(SEED).permutation(len(rows)):
        row = rows[index]
        log = arrays["agent_states"][row, 24:174]
        active = arrays["agent_valid"][row, 24:174]
        slots = np.flatnonzero(active[0])
        if len(slots) < 2 or not active[:, 0].all():
            continue
        states = straight_states(log[:, slots])
        unknown = (
            omitted.at[str(arrays["sequence_id"][row])] > 0
            or (active.any(0) & ~active[0]).any()
            or not active[START, slots].all()
        )
        yield (
            str(arrays["sequence_id"][row]),
            states,
            active[:, slots],
            unknown,
            (index, slots),
        )


def straight_states(log):
    vx, vy = log[..., 2], log[..., 3]
    return np.stack(
        [log[..., 0], log[..., 1], np.arctan2(vy, vx), np.hypot(vx, vy)], axis=-1
    )


def straight_jobs(roster, cases, audit=None):
    from hierarchical_world_model.highD.evaluate_bridge_interventions import (
        controls_for_case,
    )

    cfg, arrays, indices, plans, population, fit = bridge._DATA
    ids = np.array([item[0] for item in cases])
    rows = indices[ids]
    draws = scene_randomness(arrays["sequence_id"][rows], seed=SEED)
    outputs = []
    for mode in MODES if audit is None else audit.modes:
        twins = []
        for active in (False, True):
            controller = None
            if mode in ("selective", "nominal"):
                controller = bridge.make_controller(cfg, draws, population, fit)
                if audit is not None:
                    audit.instrument(controller, mode, active, cases, roster)
            if mode == "autonomous":
                controller = AlwaysAutonomous(
                    bridge.sample_theta(population, draws.driver_latent),
                    maneuver_latent=draws.maneuver_latent,
                    takeover_config=bridge.TakeoverConfig(**cfg["takeover"]),
                    **bridge.calibrated_mobil_parameters(fit["mobil"]),
                )
            commands = []
            for item, row in zip(roster, rows, strict=True):
                kind = {
                    "free": "acceleration",
                    "following": "braking",
                    "release": "corridor_release",
                    "cut_in": "cut_in",
                }[item["maneuver"]]
                spec = {
                    "kind": kind if active else "neutral",
                    "onset_frame": START,
                    "row": row,
                    "source_y": 0.0,
                    "target_y": item["offset_m"],
                    "brake_dose": 5,
                }
                commands.append(controls_for_case(spec, arrays))
            result = highway_rollout(
                arrays,
                rows,
                plans[ids],
                draws,
                controller=controller,
                ads_controls=np.stack(commands),
                tracking_config=TrackingConfig(**cfg["tracking"]),
            )
            for_roll = []
            for j, (_, slots) in enumerate(cases):
                log = np.vstack(
                    [result["initial_states"][j, None], result["states"][j]]
                )
                owned = result.get(
                    "takeover_owned", np.zeros((len(rows), 149, 6), bool)
                )[j]
                for_roll.append(
                    Trace(
                        straight_states(log[:, slots]),
                        np.ones((150, len(slots)), bool),
                        result["actions"][j][:, slots[1:] - 1],
                        owned[:, slots[1:] - 1],
                        result["pairs"][j].any((1, 2)) | result["crashed"][j].any(1),
                        result["offroad"][j][:, slots],
                        log,
                    )
                )
            twins.append(for_roll)
        for j, (key, (_, slots)) in enumerate(zip(roster, cases, strict=True)):
            if audit is not None:
                audit.record(
                    key,
                    mode,
                    twins[0][j],
                    twins[1][j],
                    arrays["vehicle_dimensions"][rows[j], slots],
                )
            outputs.extend(
                compare(
                    key,
                    mode,
                    twins[0][j],
                    twins[1][j],
                    arrays["vehicle_dimensions"][rows[j], slots],
                )
            )
    return outputs


def curved_cases(domain):
    if domain == "rounD":
        from hierarchical_world_model.rounD import causal_response_validation as r

        rows = r.read_events().query("split == 'val'").sample(frac=1, random_state=SEED)
        for row in rows.head(512).itertuples(index=False):
            scene, state, _ = r.observation(row, r.graph())
            log = r.recorded_motion(state, scene)
            valid = r.observed_frames(row)[
                : len(scene.routes), r.HISTORY : r.HISTORY + 150
            ].T
            yield row.event_id, log, valid, row.omitted_context, (scene, state)
    else:
        from hierarchical_world_model.exid_ind import curved_evaluation as c

        obs = c.Observations(domain, c.domain_run(domain, c.MAPPED_EXIT_WORLD))
        rows = obs.windows.query("slot_index >= 0 and split == 'val'").sample(
            frac=1, random_state=SEED
        )
        for row in rows.head(512).itertuples(index=False):
            scene, states, _ = obs.scene(row.recording_id, row.slot_index)
            unknown = (
                row.omitted_count
                or row.vru_omitted_context
                or "unknown" in row.neighbor_context
            )
            yield (
                c.scene_identity(row),
                c.measured_replay(scene, states),
                c.occupancy_mask(scene),
                unknown,
                (scene, obs),
            )


def curved_jobs(domain, roster, cases, audit=None):
    if domain == "rounD":
        from hierarchical_world_model.rounD import causal_response_validation as r
        from hierarchical_world_model.rounD.followup_interaction_regression import (
            selected_roles,
        )
        from hierarchical_world_model.rounD.world import World, track_reference

        control, thresholds, rule, decoder = r.configuration()
        model = r.assets(control, thresholds)
        residuals = r.conditioned_residual(
            r.References("cuda"), [s for s, _ in cases], [v["window"] for v in roster]
        )
        refs = [
            r.anchored_reference(s, z, control, decoder)
            for (s, _), z in zip(cases, residuals, strict=True)
        ]
    else:
        from ads.common.new_ads_admission import world_assets
        from hierarchical_world_model.exid_ind.curved_evaluation import (
            CurvedWorld,
            ReferenceSampler,
            track_reference,
        )

        obs = cases[0][1]
        model = world_assets(obs)
        control = model.control
        seeds = [
            SEED + rec * 10**8 + ego * 10**4 + f
            for rec, ego, f in (map(int, v["window"].split(":")) for v in roster)
        ]
        refs = ReferenceSampler(obs, torch.device("cuda")).draw(
            [s for s, _ in cases], seeds
        )
    outputs = []
    for key, (scene, state), ref in zip(roster, cases, refs, strict=True):
        for mode in MODES if audit is None else audit.modes:
            twins = []
            for branch in (False, True):
                assets = audit.nominal(model) if mode == "nominal" else model
                if domain != "rounD":
                    world = CurvedWorld(
                        scene,
                        ref,
                        assets,
                        mode="selective" if mode == "nominal" else mode,
                    )
                elif mode in ("selective", "nominal"):
                    world = r.CausalResponseWorld(
                        scene,
                        ref,
                        assets,
                        rule=rule,
                        historical=state,
                        all_roles=selected_roles(),
                    )
                else:
                    world = World(scene, ref, model, mode=mode, historical=state)
                owned, contact, offroad = [], [], []
                for f in range(149):
                    command = None
                    if branch and START <= f < START + 30:
                        a, steer = track_reference(
                            world.vehicles[0], ref[0], f, control
                        )
                        if key["offset_m"]:
                            steer += (
                                np.sign(key["offset_m"])
                                * 0.12
                                * (1 if f < START + 15 else -1)
                            )
                        else:
                            a = -5.2 if key["maneuver"] == "following" else 3.0
                        command = a, steer
                    if audit is not None and mode == "selective":
                        audit.shadow(key, branch, world)
                    world.step(command, external=True)
                    owned.append(world.switched[1:].copy())
                    contact.append(bool(world.collision_pairs))
                    offroad.append(world.offroad.copy())
                twins.append(
                    Trace(
                        world.trace,
                        world.present,
                        world.commands[:, 1:],
                        np.array(owned),
                        np.array(contact),
                        np.array(offroad),
                        world.trace,
                    )
                )
            if audit is not None:
                audit.record(key, mode, *twins, scene.size)
            outputs.extend(compare(key, mode, *twins, scene.size))
    return outputs


def run(domain):
    torch.set_num_threads(1)
    out = ROOT / domain / "branches"
    out.mkdir(exist_ok=True)
    roster, cases, logs = [], [], []
    counts = dict.fromkeys(product(KINDS, CONTEXTS), 0)
    source = high_cases() if domain == "highD" else curved_cases(domain)
    for uid, log, valid, unknown, data in source:
        if log.shape[1] < 2 or not valid[START, 0]:
            continue
        for kind, context, offset in strata(
            log[START], valid[START], unknown or not valid[START].all()
        ):
            if counts[kind, context] >= QUOTA:
                continue
            key = {
                "dataset": domain,
                "window": uid,
                "maneuver": kind,
                "context": context,
                "offset_m": offset,
            }
            roster.append(key)
            cases.append(data)
            counts[kind, context] += 1
            for i in range(1, log.shape[1]):
                logs.append(
                    dict(
                        **key,
                        mode="log",
                        slot=i,
                        observed_frames=valid[:, i].sum(),
                        visible_at_branch=valid[START, i],
                        logged_speed_mps=log[START, i, 3] if valid[START, i] else None,
                        logged_range_m=np.linalg.norm(
                            log[START, i, :2] - log[START, 0, :2]
                        )
                        if valid[START, i]
                        else None,
                    )
                )
            break
    print(domain, counts, flush=True)
    pd.DataFrame(roster).to_csv(out / "roster.csv", index=False)
    pd.DataFrame(
        [{"maneuver": k, "context": c, "windows": n} for (k, c), n in counts.items()]
    ).to_csv(out / "strata.csv", index=False)
    rows = (
        straight_jobs(roster, cases)
        if domain == "highD"
        else curved_jobs(domain, roster, cases)
    )
    table = pd.DataFrame(rows)
    pd.concat([pd.DataFrame(logs), table], ignore_index=True).to_csv(
        out / "actors.csv", index=False
    )
    summary = table.groupby(["mode", "group"]).agg(
        actors=("slot", "size"),
        windows=("window", "nunique"),
        changed=("constraint", "count"),
        extra_owned=("extra_ownership", "count"),
        detected=("action", "count"),
        max_step_error_m=("max_step_error_m", "max"),
        max_accel=("max_abs_accel", "max"),
        switch_error_m=("switch_error_m", "max"),
        switch_accel=("switch_accel", "max"),
    )
    summary.to_csv(out / "response.csv")
    table.groupby(["mode", "maneuver", "context", "group"]).agg(
        windows=("window", "nunique"),
        actors=("slot", "size"),
        changes=("constraint", "count"),
        extra_owned=("extra_ownership", "count"),
        detected=("action", "count"),
    ).to_csv(out / "by_context.csv")
    for field in ["baseline_contact", "first_contact", "ego_offroad"]:
        table[field] = table[field].notna() if "contact" in field else table[field]
    table.groupby(["mode", "window"]).agg(
        baseline_contact=("baseline_contact", "max"),
        baseline_ego_offroad=("baseline_ego_offroad", "max"),
        baseline_npc_offroad=("baseline_npc_offroad", "max"),
        exit_by_contact=("exit_by_contact", "max"),
        contact=("first_contact", "max"),
        ego_offroad=("ego_offroad", "max"),
        npc_offroad=("offroad", "max"),
        prefix_equal=("prefix_equal", "all"),
        with_extra_ownership=("extra_ownership", "count"),
    ).to_csv(out / "windows.csv")
    print(summary.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=["highD", "exiD", "rounD", "inD"])
    run(parser.parse_args().domain)
