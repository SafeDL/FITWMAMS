"""Val-only whole-error versus zero-error handover with paired, causal shadow checks."""

import argparse
from copy import copy
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from shapely.geometry import LineString

from hierarchical_world_model.comparison import branches as b
from hierarchical_world_model.exid_ind import curved_world as cw
from hierarchical_world_model.src.error_trajectories import ErrorTrajectoryBank
from process_dataset.shared.safety_envelope_risk import oriented_box_gap


def curved_signals(world, record):
    """Decompose overlapping gates before their OR. Check against native support."""
    f, i = world.frame, record["slot"]
    ego, actor = world.trace[f, [0, i]]
    first, second = world.scene.paths[0], world.scene.paths[i]
    err = world.assets.errors
    real = cw.perturb(cw.forward(first, ego), err[:, 0])
    nominal = cw.perturb(
        world.references[0, np.minimum(f + cw.FORECAST_FRAMES, 149), :3], err[:, 0]
    )
    other = cw.perturb(
        cw.reference_future(world.references[i], f, actor, second), err[:, 1]
    )
    size_a, size_b = world.size[[0, i]]
    hit, prior = [
        oriented_box_gap(x, size_a, other, size_b) <= 0 for x in (real, nominal)
    ]
    if "merge_support" in record:
        collision = hit.any(1) & ~prior.any(1)
        following = record["following_support"]
    else:
        collision = (hit & ~prior).any(1)
        axis = cw.tangent(other[..., 2])
        normal = np.stack((-axis[..., 1], axis[..., 0]), axis=-1)
        delta, old = [x[..., :2] - other[..., :2] for x in (real, nominal)]
        longitudinal = (delta * axis).sum(-1)
        lat_limit = (size_a[1] + size_b[1]) / 2 + 0.12
        pressure = (
            (longitudinal > 0)
            & (longitudinal < (size_a[0] + size_b[0]) / 2 + 0.38 * actor[3] + 0.8)
            & (abs((delta * normal).sum(-1)) < lat_limit)
            & (
                ((old * axis).sum(-1) > longitudinal + 0.7)
                | (abs((old * normal).sum(-1)) >= lat_limit)
            )
            & (abs(cw.wrap(real[..., 2] - other[..., 2])) < 0.62)
        ).any(1)
        arrival, release = cw.changed_conflict(
            world.scene, world.assets, i, ego, actor, real, nominal, other
        )
        if (pressure | collision | arrival | release).mean() != record["support"]:
            raise ValueError("Trigger reconstruction mismatch")
        following = pressure.mean()
    return {
        "trigger": True,
        "support": record["support"],
        "conflict": collision.mean(),
        "following": following,
        "release": record.get("release_support", 0.0),
        "arrival": record.get("arrival_support", 0.0),
        "merge": record.get("merge_support", 0.0),
        "role": record.get("relational_role", ""),
        "influencer": 0,
    }


class Audit:
    modes = ("reference", "selective", "nominal")

    def __init__(self, domain, scenes):
        self.domain = domain
        self.scenes = scenes
        self.traces = {}
        self.scores = {}

    @staticmethod
    def nominal(model):
        if not model.errors.any() or model.errors.shape[:2] != (16, 2):
            raise ValueError("Expected full paired empirical error paths")
        return replace(model, errors=np.zeros_like(model.errors))

    def instrument(self, controller, mode, branch, cases, roster):
        bank = controller.error_bank
        if not bank.samples.any() or bank.samples.shape[1:3] != (2, 16):
            raise ValueError("Empirical trajectory bank missing")
        zero = ErrorTrajectoryBank.nominal(bank.samples.shape[-2])
        if mode == "nominal":
            controller.error_bank = zero
            return
        original = controller._admission

        def observe(context):
            for arm, errors in (("nom", zero), ("emp", bank)):
                controller.error_bank = errors
                decision = original(context)
                entered, scores, _, neighbour = decision
                for j, (_, slots) in enumerate(cases):
                    for i, slot in enumerate(slots[1:], 1):
                        k = j, slot - 1
                        if controller.owned[k] or not context.current_valid[j, slot]:
                            continue
                        reason = int(controller.interaction_reason[k])
                        self.scores[
                            roster[j]["window"], branch, context.response_index, i, arm
                        ] = {
                            "trigger": bool(entered[k]),
                            "support": float(scores[k]),
                            "conflict": float(scores[k]),
                            "following": int(reason == 4),
                            "release": int(reason == 5),
                            "following_s": float(controller.interaction_raw[k][0]),
                            "release_per_s": float(controller.interaction_raw[k][1]),
                            "influencer": int(neighbour[k]),
                        }
            return decision

        controller._admission = observe

    def shadow(self, key, branch, world):
        f = world.frame
        if f % cw.INTERVAL:
            return
        for arm, assets in (("emp", world.assets), ("nom", self.nominal(world.assets))):
            probe = copy(world)
            probe.assets = assets
            probe.switched = world.switched.copy()
            probe.takeovers, probe.deferred = [], []
            gate = probe.check_takeover if self.domain == "rounD" else probe._takeover
            gate(probe.trace[f], True)
            accepted = {
                row["slot"]: curved_signals(probe, row) for row in probe.takeovers
            }
            for i in np.flatnonzero(world.present[f, 1:] & ~world.switched[1:]) + 1:
                self.scores[key["window"], branch, f, i, arm] = accepted.get(
                    i, {"trigger": False, "support": 0.0}
                )

    def record(self, key, mode, neutral, script, sizes):
        window = key["window"]
        if mode == "reference":
            self.traces[window] = {
                "key": key,
                "sizes": sizes,
                "cohort": cohort(neutral, script, sizes, self.scenes.get(window)),
            }
        self.traces[window][mode] = neutral, script

    def frames(self, uid, branch, i, emp, nom):
        shared = True
        for f in range(149):
            common = {}
            for arm in ("emp", "nom"):
                row = self.scores.get((uid, branch, f, i, arm))
                if row is not None:
                    common.update({arm + "_" + k: v for k, v in row.items()})
            onset = emp.owned[f, i - 1] and not (f and emp.owned[f - 1, i - 1])
            if onset != bool(common.get("emp_trigger")):
                raise ValueError(f"Wrong empirical shadow: {uid} {f} {i}")
            if (
                shared
                and (not f or not nom.owned[f - 1, i - 1])
                and nom.owned[f, i - 1] != bool(common.get("nom_trigger"))
            ):
                raise ValueError(f"Wrong nominal shadow: {uid} {f} {i}")
            yield dict(
                window=uid,
                script=branch,
                slot=i,
                frame=f,
                same_arm_prefix=shared,
                visible=emp.active[f, i],
                evaluated=bool(common),
                **common,
            )
            shared = (
                shared
                and np.array_equal(
                    emp.full_state[f + 1], nom.full_state[f + 1], equal_nan=True
                )
                and (
                    np.array_equal(emp.owned[f], nom.owned[f])
                    and np.array_equal(emp.active[f + 1], nom.active[f + 1])
                )
            )


def clearance(trace, i, sizes):
    """Short, constant-velocity projection of the visible ego into the NPC forward corridor."""
    ego, npc = trace.states[:-1, 0, :4], trace.states[:-1, i, :4]
    axis = cw.tangent(npc[:, 2])
    normal = np.stack((-axis[:, 1], axis[:, 0]), axis=-1)
    dv = ego[:, 3:] * cw.tangent(ego[:, 2]) - npc[:, 3:] * axis
    delta = (ego[:, :2] - npc[:, :2])[:, None] + dv[:, None] * np.arange(0, 1.51, 0.1)[
        None, :, None
    ]
    x = (delta * axis[:, None]).sum(-1)
    y = abs((delta * normal[:, None]).sum(-1))
    half = sizes[[0, i]].sum(0) / 2
    return np.where((x > 0) & (x < 50) & (y < half[1] + 1), x - half[0], 50.0).min(1)


def cohort(neutral, script, sizes, scene=None):
    """Freeze risk direction and denominator using only always-reference twins."""
    rows = {}
    for i in range(1, len(sizes)):
        visible = (neutral.active[:, [0, i]] & script.active[:, [0, i]]).all(1)[:-1]
        before, after = [clearance(t, i, sizes) for t in (neutral, script)]
        delta = after - before
        constraint = b.first(visible & (abs(delta) > 0.5), b.START)
        distances = [
            np.linalg.norm(
                t.states[b.START :, 0, :2][:, None] - t.states[b.START :, i, :2][None],
                axis=-1,
            ).min()
            for t in (neutral, script)
        ]
        path_gap = (
            None
            if scene is None
            else LineString(scene.paths[0].points).distance(
                LineString(scene.paths[i].points)
            )
        )
        separated = (
            visible[b.START :].all() and min(distances) > 20 and constraint is None
        )
        unrelated = (
            separated
            and path_gap is not None
            and path_gap > np.linalg.norm(sizes[[0, i]], axis=1).sum() / 2
        )
        group = (
            "not_visible"
            if not visible[b.START]
            else "related"
            if constraint is not None
            else "background"
            if unrelated
            else "undetermined"
        )
        rows[i] = {
            "group": group,
            "change": constraint,
            "separated": separated,
            "route_gap_m": path_gap,
            "min_path_distance_m": min(distances) if visible[b.START :].all() else None,
            "direction": np.sign(delta[constraint]) if constraint is not None else 0,
            "gap_change_m": delta[constraint] if constraint is not None else None,
        }
    return rows


def cut(mask):
    return int(np.flatnonzero(np.r_[mask, True])[0])


def geometry_stop(trace, sizes):
    i, j = np.triu_indices(len(sizes), 1)
    gap = oriented_box_gap(
        trace.states[:, i, :3], sizes[i], trace.states[:, j, :3], sizes[j]
    )
    overlap = ((gap <= 0) & trace.active[:, i] & trace.active[:, j]).any(1)
    # A command at step f must complete before the first geometric contact.
    return min(cut(trace.contact | trace.offroad.any(1)), max(0, cut(overlap) - 1))


def exit_audit(scene, traces, log):
    from hierarchical_world_model.exid_ind.curved_evaluation import replay_ego_corridor

    def departure(poses):
        allowed, _ = replay_ego_corridor(
            scene.graph, scene.paths[0], poses[:, 0, :3], scene.size[0]
        )
        return b.first(~allowed)

    neutral, script = traces["selective"]
    ref, changed = traces["reference"]
    logged = departure(log)
    first = departure(script.states)
    prior = departure(neutral.states)
    shared = first is not None and np.array_equal(
        script.states[: first + 1, 0], changed.states[: first + 1, 0]
    )
    if first is None:
        label = "no_exit"
    elif first <= b.START:
        label = "before_script"
    elif (
        not shared
        or departure(changed.states) != first
        or script.contact[: first - 1].any()
    ):
        label = "unresolved"
    elif prior is None:
        label = "script_only"
    elif prior == first:
        label = "same_time"
    elif prior > first:
        label = "advanced"
    else:
        label = "delayed"
    return dict(
        **traces["key"],
        logged=logged,
        neutral=prior,
        script=first,
        reference_neutral=departure(ref.states),
        reference_script=departure(changed.states),
        same_ego_until_exit=shared,
        cause=label,
        script_contact_step=b.first(script.contact),
        neutral_contact_step=b.first(neutral.contact),
    )


def assess(traces, logs):
    key, fixed = traces["key"], traces["cohort"]
    twins = [t for name in ("selective", "nominal") for t in traces[name]]
    common = min(geometry_stop(t, traces["sizes"]) for t in twins)
    log, valid = logs[key["window"]]
    actors, windows = [], []
    reference, scripted = traces["reference"]
    for mode in ("selective", "nominal"):
        neutral, change = traces[mode]
        error = np.linalg.norm(neutral.states[:, 1:, :2] - log[:, 1:, :2], axis=-1)
        deviation = np.linalg.norm(
            neutral.states[:, 1:, :2] - reference.states[:, 1:, :2], axis=-1
        )
        mask = valid[:, 1:] & reference.active[:, 1:]
        for t in twins[::2]:
            mask &= t.active[:, 1:]
        mask[0] = False
        if not np.isfinite(error[mask]).all():
            raise ValueError("Nonfinite observed error")
        exit_step = b.first(change.offroad[:, 0])
        stop = 150 if exit_step is None else exit_step + 2
        same_ego = np.array_equal(scripted.states[:stop, 0], change.states[:stop, 0])
        same_exit = b.first(scripted.offroad[:, 0]) == exit_step
        cause = "none"
        if exit_step is not None:
            if neutral.offroad[:, 0].any() or reference.offroad[:, 0].any():
                cause = "baseline_exit"
            elif (
                same_ego
                and same_exit
                and not (scripted.contact | change.contact)[:exit_step].any()
            ):
                cause = "script_reproduced"
            else:
                cause = "unresolved"
        windows.append(
            dict(
                **key,
                arm=mode,
                prefix_equal=True,
                npc_frames=mask.sum(),
                ade_m=error[mask].mean() if mask.any() else None,
                reference_ade_m=deviation[mask].mean() if mask.any() else None,
                common_stop=common,
                neutral_contact=b.first(neutral.contact),
                script_contact=b.first(change.contact),
                neutral_exit=b.first(neutral.offroad[:, 0]),
                script_exit=exit_step,
                reference_exit=b.first(scripted.offroad[:, 0]),
                same_ego_until_exit=same_ego,
                exit_cause=cause,
                npc_exit=b.first(change.offroad[:, 1:].any(1)),
            )
        )
        for i, entry in fixed.items():
            j = i - 1
            visible = np.logical_and.reduce(
                [t.active[:-1, [0, i]].all(1) for t in twins]
            )
            end = min(common, b.START + cut(~visible[b.START :]))
            command = change.action[:, j, 0] - neutral.action[:, j, 0]
            delta = np.diff(change.states[:, i, 3] - neutral.states[:, i, 3]) / 0.04
            timing = np.arange(149)
            allowed = (timing >= b.START) & (timing < end)
            action = b.first(
                (abs(delta) > 0.2)
                & (abs(command) > 0.2)
                & (delta * command > 0)
                & allowed
            )
            added = b.first(change.owned[:, j] & ~neutral.owned[:, j] & allowed)
            f = entry["change"]
            if f is None or entry["group"] != "related":
                result = "outside"
            elif f >= end:
                result = "censored_before_change"
            elif action is None:
                result = "censored_without_action" if end < 149 else "no_action"
            elif action < f:
                result = "early"
            elif delta[action] * entry["direction"] > 0:
                result = "consistent"
            else:
                result = "opposite"
            actors.append(
                dict(
                    **key,
                    arm=mode,
                    slot=i,
                    **entry,
                    stop=end,
                    censored=end < 149,
                    action=action,
                    command_delta=command[action] if action is not None else None,
                    delta_accel=delta[action] if action is not None else None,
                    extra_ownership=added,
                    response=result,
                    responded=result == "consistent",
                )
            )
    return actors, windows


def run(domain):
    torch.set_num_threads(1)
    root = b.ROOT / domain / "branches"
    roster = pd.read_csv(root / "roster.csv").to_dict("records")
    wanted = {r["window"] for r in roster}
    logs, inputs = {}, {}
    source = b.high_cases() if domain == "highD" else b.curved_cases(domain)
    for uid, log, valid, _, data in source:
        if uid in wanted:
            inputs[uid] = data
            logs[uid] = log, valid
            if len(inputs) == len(wanted):
                break
    cases = [inputs[key["window"]] for key in roster]
    audit = Audit(
        domain,
        {} if domain == "highD" else {uid: data[0] for uid, data in inputs.items()},
    )
    rows = (
        b.straight_jobs(roster, cases, audit)
        if domain == "highD"
        else b.curved_jobs(domain, roster, cases, audit)
    )
    raw = pd.DataFrame(rows)
    old = pd.read_csv(root / "actors.csv").query("mode == 'selective'")
    cols = [
        "window",
        "slot",
        "constraint",
        "extra_ownership",
        "action",
        "first_contact",
        "first_offroad",
    ]
    pd.testing.assert_frame_equal(
        raw.query("mode == 'selective'")[cols].reset_index(drop=True),
        old[cols].reset_index(drop=True),
        check_dtype=False,
    )
    frames, actors, windows = [], [], []
    for uid, data in audit.traces.items():
        for branch in (False, True):
            for i in data["cohort"]:
                frames.extend(
                    audit.frames(
                        uid,
                        branch,
                        i,
                        data["selective"][branch],
                        data["nominal"][branch],
                    )
                )
        people, cases = assess(data, logs)
        actors.extend(people)
        windows.extend(cases)
    shadow = pd.DataFrame(frames)
    extra = old[old.extra_ownership.notna()].copy()
    extra["timing"] = np.select(
        [extra.constraint.isna(), extra.extra_ownership < extra.constraint],
        ["absent", "early"],
        "after_or_at",
    )
    evidence = extra.merge(
        shadow.query("script and emp_trigger == True"),
        left_on=["window", "slot", "extra_ownership"],
        right_on=["window", "slot", "frame"],
        how="left",
        validate="one_to_one",
    )
    if evidence.frame.isna().any():
        raise ValueError("Missing paired trigger")
    out = root / "nominal"
    out.mkdir(exist_ok=True)
    shadow.to_csv(
        out / "shadow.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    evidence["error_required_here"] = ~evidence.nom_trigger.astype(bool)
    evidence["triggers"] = [
        "|".join(
            k
            for k in ("conflict", "following", "merge", "arrival", "release")
            if row.get("emp_" + k, 0) > 0
        )
        for row in evidence.to_dict("records")
    ]
    if evidence.triggers.eq("").any():
        raise ValueError("No positive support for an extra handover")
    evidence.to_csv(out / "attribution.csv", index=False)
    if domain == "inD":
        exits = [
            exit_audit(inputs[uid][0], data, logs[uid][0])
            for uid, data in audit.traces.items()
        ]
        pd.DataFrame(exits).to_csv(out / "ego_exits.csv", index=False)
    raw[raw["mode"] != "reference"].to_csv(out / "dynamics.csv", index=False)
    pd.DataFrame(windows).to_csv(out / "windows.csv", index=False)
    table = pd.DataFrame(actors)
    table.to_csv(out / "actors.csv", index=False)
    print(
        domain,
        len(windows),
        len(evidence),
        table.groupby(["arm", "response"]).size(),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["highD", "exiD", "rounD", "inD"])
    run(parser.parse_args().domain)
