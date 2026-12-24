"""Mode-consistent Base, original repaired weights, and witness search for lanelet panels."""

from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from copy import copy
import sys

import numpy as np
import pandas as pd

from ads.carl.exiD import highway_witness as hw
from ads.common import lanelet_witness as lw, native_repair_world as native
from ads.common.control import nuplan_center_path
from ads.comparison import route_execution as original
from ads.comparison.lane_panels import locations, panels, read, freeze, sha256
from ads.vector_planner.inD import world as vector
from hierarchical_world_model.comparison.path_control import lane_mode, MODES
from hierarchical_world_model.comparison.response_test import thresholds
from hierarchical_world_model.comparison.nominal import clearance


def weights(d):
    if d == "exiD":
        m = original.highway_base
        return [
            m.arm_weight(m.ROOT, "repair", arm) for arm in original.repair.ARMS[::2]
        ]
    m = original.development
    data = read(m.OUTPUT / "release.json")
    return [
        m.candidate(data["seed"], data["selected_update"], arm)
        for arm in original.repair.ARMS[::2]
    ]


@lru_cache(None)
def policy(d, arm, device="cuda"):
    path = weights(d)[int(arm != "Base")]
    return (
        original.CaRLLanelet(device, checkpoint=path)
        if d == "exiD"
        else original.conditional.load_policy(device, path)
    )


def execute(d, entry, assets, model):
    if d == "inD":
        return vector.rollout([entry], assets, model)[0]
    w, acts = native.execute(entry, assets, model)
    assert not any(x["fallback"] for x in acts)
    return w


def preview(failed, start, response, steps):
    world = copy(failed)
    world.frame = start
    state = world.trace[start]
    ego = state[0]
    pose = dict(
        position=ego[:2],
        heading=ego[2],
        offset=hw.rear_offset(world.size),
        state=np.r_[ego[:2], max(0.001, ego[3]) * hw.tangent(ego[2])],
    )
    plan = hw.command_plan(world, pose, response)
    times = np.r_[0.0, lw.PLAN_TIMES]
    center = nuplan_center_path(plan, pose["state"], pose["offset"])
    path = np.column_stack([center, ego[2] + np.unwrap(np.r_[0.0, plan[:, 2]])])
    t = np.arange(1, steps + 1) * 0.04
    if t[-1] > times[-1] or not np.isfinite(path).all():
        return None
    own = np.stack([np.interp(t, times, col) for col in path.T], axis=-1)
    if not world.scene.graph.on_road(own, world.size[0]).all():
        return False
    for i in np.flatnonzero(world.present[start, 1:]) + 1:
        other = state[i]
        rival = np.tile(other[:3], (steps, 1))
        rival[:, :2] += other[3] * hw.tangent(other[2]) * t[:, None]
        if (lw.oriented_box_gap(own, world.size[0], rival, world.size[i]) <= 0).any():
            return False
    return True


def audit(entry, assets, failed):
    start = max(f for f in range(max(0, failed.first_violation - 15) + 1) if hw.due(f))
    steps = min(37, 149 - start)
    plans = [
        (k, v[0], preview(failed, start, v[0], steps))
        for k, v in hw.RESPONSE_FAMILIES.items()
    ]
    for family, response, accepted in plans:
        prefix = failed.commands[:start, 0]
        trial, actions = hw.execute_response(entry, assets, prefix, response)
        assert np.array_equal(
            trial.trace[: start + 1], failed.trace[: start + 1]
        ) and np.array_equal(trial.commands[:start], failed.commands[:start])
        safe = bool(hw.verified_world(trial))
        repeat = 0
        if safe:
            replay, again = hw.execute_response(entry, assets, prefix, response)
            hw.validate_duplicate(failed, start, trial, replay)
            assert actions == again and hw.verified_world(replay)
            repeat = replay.frame
        stop = start + steps
        success = trial.frame > stop or (
            trial.frame == stop
            and trial.first_violation is None
            and hw.safe_background(trial)
        )
        yield dict(
            instance=entry[0]["instance_id"],
            family=family,
            start=start,
            preview_steps=steps,
            open_pass=accepted,
            preview_pass=success,
            full_pass=safe,
            steps=trial.frame,
            replay_steps=repeat,
            background=not hw.safe_background(trial),
            truncated=trial.frame < 149
            and trial.first_violation is None
            and hw.safe_background(trial),
        )


def qualify(d, entry, assets, w, row):
    eligible = row["violation"] and row["world_valid_prefix"] and w.frame > 1
    trials = []
    spent = 0
    found = {}
    kind = None
    if eligible:
        check = (
            hw.verify
            if d == "exiD"
            else original.witnesses.find
            if row["collision"]
            else original.search.geometry_witness
        )
        found, kind, trials, spent = check(entry, assets, w, 2400)
    reproduced = any(a["safe"] and a["replay_steps"] for a in trials)
    assert spent == sum(a["steps"] + a["replay_steps"] for a in trials) <= 2400 and (
        not found or reproduced
    )
    reason = kind or (
        "no_failure"
        if not row["violation"]
        else "invalid_prefix"
        if w.frame <= 1
        else "background_anomaly"
        if not eligible
        else "budget_censored"
        if 2400 - spent < 298
        else "insufficient_directions"
        if reproduced
        else "unverified"
    )
    return dict(
        eligible=eligible,
        verified=bool(found),
        reproduced=reproduced,
        reason=reason,
        attempts=len(trials),
        witness_steps=spent,
        start=min((v[0] for v in found.values()), default=None),
    )


def changed(reference, other, count):
    flags = np.zeros(count, bool)
    from types import SimpleNamespace

    for i in range(1, len(other.size)):
        valid = (reference.present[:count, [0, i]] & other.present[:count, [0, i]]).all(
            1
        )
        a, b = [
            clearance(SimpleNamespace(states=w.trace[: count + 1]), i, w.size)
            for w in (reference, other)
        ]
        flags |= valid & (abs(a - b) > 0.5)
    return int(np.flatnonzero(np.r_[flags, True])[0])


def alignment(worlds):
    ref = worlds["R"]
    common = min(w.frame for w in worlds.values())
    end = min(changed(ref, w, common) for w in worlds.values())
    for mode, w in worlds.items():
        delta = np.linalg.norm(
            w.trace[: common + 1, 1:, :2]
            - w.references[1:, : common + 1, :2].transpose(1, 0, 2),
            axis=-1,
        )
        valid = np.logical_and.reduce(
            [q.present[: common + 1, 1:] for q in worlds.values()]
        )
        diff = (w.commands[:common, 1:] != ref.commands[:common, 1:]).any(2) & valid[
            :-1
        ]
        first = np.flatnonzero(diff.any(1))
        jumps = np.abs(np.diff(w.trace[: common + 1, 1:, 3], axis=0))
        yield dict(
            mode=mode,
            common=common,
            pre_change=end,
            first_action=int(first[0]) if len(first) else None,
            max_dv=jumps[valid[:-1] & valid[1:]].max(initial=0),
            deviation=delta[valid].mean() if valid.any() else None,
            pre_deviation=delta[:end][valid[:end]].mean()
            if valid[:end].any()
            else None,
        )


def run_one(i):
    path = dest / "batches" / f"{i:04}.pkl"
    if path.exists():
        return
    entry = cases[i]
    key = entry[0]["instance_id"]
    records = []
    checks = []
    bases = {}
    for mode in MODES[:5]:
        with lane_mode(mode, threshold, native, hw, lw, vector):
            for arm in ["Base", "Repaired"] if mode in ("Emp", "Det") else ["Base"]:
                model = policy(domain, arm)
                t = perf_counter()
                world = execute(domain, entry, assets, model)
                seconds = perf_counter() - t
                row = original.assess_final_world({}, world, domain)
                data = {}
                if arm == "Base":
                    bases[mode] = world
                    if (
                        domain == "exiD"
                        and mode == "Emp"
                        and row["violation"]
                        and row["world_valid_prefix"]
                        and world.frame > 1
                    ):
                        checks.extend(audit(entry, assets, world))
                    data = qualify(domain, entry, assets, world, row)
                records.append(
                    dict(
                        instance=key,
                        root=entry[0]["root_sha256"],
                        mode=mode,
                        arm=arm,
                        seconds=seconds,
                        **row,
                        **data,
                    )
                )
    tmp = path.with_suffix(".tmp")
    pd.to_pickle(
        (records, checks, [dict(instance=key, **r) for r in alignment(bases)]), tmp
    )
    tmp.replace(path)


def run(d, workers):
    global domain, cases, assets, dest, threshold
    domain = d
    dest = locations(d) / "mechanism"
    threshold = thresholds(d)[0]
    assert read(dest / "panel.json")["inputs"] == sha256(dest / "enrollment.json")
    obs = original.data.Observations(
        d, original.highway_base.WORLD if d == "exiD" else original.data.WORLD
    )
    assets = original.world_assets(obs)
    cases = list(panels.entries(obs, dest, "tail"))
    assert len(cases) == len(set(e[0]["root_sha256"] for e in cases)) == 1024
    freeze(
        dest / "execution.json",
        dict(
            arms=list(MODES[:5]),
            det_m=threshold,
            weights=[sha256(p) for p in weights(d)],
            panel=sha256(dest / "panel.json"),
            runner=sha256(Path(__file__)),
            shield=False,
            budget=2400,
        ),
    )
    (dest / "batches").mkdir(exist_ok=True)
    with get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_one, range(len(cases))), 1):
            if i % 16 == 0:
                print(d, i, flush=True)
    batches = [
        pd.read_pickle(dest / "batches" / f"{i:04}.pkl") for i in range(len(cases))
    ]
    for i, name in enumerate(("outcomes", "open_loop", "alignment")):
        df = pd.DataFrame([x for batch in batches for x in batch[i]])
        if not df.empty:
            df.to_csv(dest / (name + ".csv.gz"), index=False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
