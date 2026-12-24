"""Development ablation of the nominal ego reference up to its first interior knot."""

import argparse
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import CubicHermiteSpline

from ads.comparison import lane_mechanism as lane
from ads.comparison import prior_controls as controls
from ads.comparison.curved_intake import ring
from ads.comparison.protocol import SEED
from ads.comparison.search_support import ROOTS
from hierarchical_world_model.comparison import branches
from hierarchical_world_model.rounD.world import tangent, track_reference
from process_dataset.shared.contact_time import distance, ttc

FRAMES = 150
KNOT = 50
DT = 0.04


def constrain(scene, plan, control):
    """Keep the decoded endpoint, route, NPC residuals and all later frames fixed."""
    origin = plan[0]
    if tuple(scene.activity[0]) != (0, 149):
        return plan, "short_ego"
    route = scene.paths[0]
    times = np.arange(KNOT + 1) * DT
    xy = origin[: KNOT + 1, :2]
    # Use the observed initial tangent and the unmodified outgoing secant.
    slope = [origin[0, 3] * tangent(origin[0, 2]), (origin[KNOT + 1, :2] - xy[-1]) / DT]
    curve = CubicHermiteSpline(times[[0, -1]], xy[[0, -1]], slope)
    position = curve(times)
    velocity = curve(times, 1)
    speed = np.linalg.norm(velocity, axis=1)
    accel = np.diff(np.r_[speed[:-1], origin[KNOT, 3]]) / DT
    if (accel > control.accel_limit).any() or (accel < -control.brake_limit).any():
        return plan, "acceleration"
    yaw = np.where(
        speed > 0.45, np.arctan2(velocity[:, 1], velocity[:, 0]), origin[: KNOT + 1, 2]
    )
    pose = np.column_stack([position, yaw])
    sd = route.to_frenet(pose)
    if (np.diff(sd[:, 0]) < -1e-5).any() or (sd[:, 0] > route.s[-1] + 1e-5).any():
        return plan, "route"
    if not scene.graph.on_road(pose[1:-1], scene.size[0]).all():
        return plan, "corridor"
    result = plan.copy()
    result[0, 1:KNOT] = np.column_stack([pose, speed, sd[:, :2]])[1:-1]
    assert np.array_equal(plan[:, [0, 50, 100, 149]], result[:, [0, 50, 100, 149]])
    assert np.array_equal(plan[1:], result[1:])
    return result, "changed"


def neighbors(state, active, size):
    indices = np.flatnonzero(active[1:]) + 1
    if not len(indices):
        return {"visible": 0}
    values = np.column_stack([state[:, :3], state[:, 3, None] * tangent(state[:, 2])])
    args = (values[0], values[indices], size[0], size[indices])
    gap = distance(*args)
    collision = ttc(*args)
    return {
        "visible": len(indices),
        "nearest": int(indices[gap.argmin()]),
        "min_gap": gap.min(),
        "ttc_slot": int(indices[collision.argmin()])
        if np.isfinite(collision.min())
        else None,
        "ttc": collision.min(),
    }


def describe(w, plan, tag):
    n = w.frame
    summary = {
        **tag,
        "steps": n,
        "violation": w.first_violation is not None,
        "collision": any(i == 0 for i, _ in w.collision_pairs),
        "offroad": bool(w.offroad[0]),
        "invalid": bool(
            w.offroad[1:].any() or any(i > 0 for i, _ in w.collision_pairs)
        ),
        "takeovers": len(w.takeovers),
        "first_handover": min((e["frame"] for e in w.takeovers), default=None),
        **neighbors(w.trace[0], w.present[0], w.size),
    }
    timing = {e["slot"]: e["frame"] for e in w.takeovers}
    actors = []
    for i in range(len(w.size)):
        mask = w.present[: n + 1, i]
        frames = np.flatnonzero(mask)
        entry = timing.get(i)
        row = {
            **tag,
            "slot": i,
            "observed": mask.sum(),
            "takeover": entry,
            "collision_with_ego": (0, i) in w.collision_pairs,
            "route_end_m": w.scene.paths[i].s[-1],
        }
        if len(frames):
            first, last = frames[[0, -1]]
            row.update(
                first=first,
                last=last,
                speed=plan[i, first, 3],
                route_end=bool(plan[i, last, 4] >= row["route_end_m"] - 1e-4),
            )
            for name, x in (("ref", plan[i]), ("actual", w.trace[:, i])):
                for prefix, a, b in (
                    ("first", first, first + 1),
                    ("next", first + 1, first + 5),
                    ("early", first, first + 5),
                    ("window", first, last),
                    ("handover", entry - 1, entry + 1)
                    if entry is not None
                    else ("handover", -1, -1),
                ):
                    if a < first or b > last or b <= a or not mask[a : b + 1].all():
                        continue
                    part = x[a : b + 1]
                    vel = np.diff(part[:, :2], axis=0) / DT
                    row[f"{name}_{prefix}_a"] = (part[-1, 3] - part[0, 3]) / (
                        (b - a) * DT
                    )
                    row[f"{name}_{prefix}_speed_error"] = np.abs(
                        np.linalg.norm(vel, axis=1) - part[:-1, 3]
                    ).mean()
                    row[f"{name}_{prefix}_tangent_error"] = np.linalg.norm(
                        vel - part[:-1, 3, None] * tangent(part[:-1, 2]), axis=1
                    ).mean()
            row["ade_to_reference"] = np.linalg.norm(
                w.trace[frames, i, :2] - plan[i, frames, :2], axis=1
            ).mean()
            if first == 0 and last >= 5:
                row["command_a"] = w.commands[:5, i, 0].mean()
                row["speed_delta_5"] = abs(w.trace[5, i, 3] - plan[i, 5, 3])
            if entry is not None:
                row.update(
                    {
                        "at_switch_" + k: v
                        for k, v in neighbors(
                            w.trace[entry], w.present[entry], w.size
                        ).items()
                    }
                )
        actors.append(row)
    return summary, actors


def script(scene, ref, history, key, stimulus):
    world = (
        ring.traffic.initial.make_world(scene, ref, assets, history=history)
        if domain == "rounD"
        else lane.native.CurvedWorld(scene, ref, assets)
    )
    owned, contact, offroad = [], [], []
    for f in range(149):
        command = None
        if stimulus and branches.START <= f < branches.START + 30:
            a, steer = track_reference(world.vehicles[0], ref[0], f, assets.control)
            if key["offset_m"]:
                steer += (
                    np.sign(key["offset_m"])
                    * 0.12
                    * (1 if f < branches.START + 15 else -1)
                )
            else:
                a = -5.2 if key["maneuver"] == "following" else 3.0
            command = a, steer
        world.step(command, external=True)
        owned.append(world.switched[1:].copy())
        contact.append(bool(world.collision_pairs))
        offroad.append(world.offroad.copy())
    return world, branches.Trace(
        world.trace,
        world.present,
        world.commands[:, 1:],
        np.asarray(owned),
        np.asarray(contact),
        np.asarray(offroad),
        world.trace,
    )


def pair(i):
    key, scene, plan, history = jobs[i]
    candidate, reason = constrain(scene, plan, assets.control)
    results, actors, effects = [], [], []
    for name, ref in (("current", plan), ("tangent", candidate)):
        tag = {**key, "decoder": name, "feasibility": reason}
        traces = []
        for stimulus in (False, True):
            world, trace = script(scene, ref, history, key, stimulus)
            row, slots = describe(
                world, ref, {**tag, "policy": "script" if stimulus else "neutral"}
            )
            results.append(row)
            actors.extend(slots)
            traces.append(trace)
        effects.extend(branches.compare(tag, "selective", *traces, scene.size))
    return results, actors, effects


def val_jobs(d):
    roster = pd.read_csv(branches.ROOT / d / "branches/roster.csv").to_dict("records")
    wanted = {x["window"] for x in roster}
    cases = {uid: v for uid, _, _, _, v in branches.curved_cases(d) if uid in wanted}
    assert set(cases) == wanted
    scenes = [cases[x["window"]][0] for x in roster]
    if d == "rounD":
        from hierarchical_world_model.rounD import causal_response_validation as r

        control, _, _, decoder = r.configuration()
        residual = r.conditioned_residual(
            r.References("cuda"), scenes, [x["window"] for x in roster]
        )
        refs = [
            r.anchored_reference(s, z, control, decoder)
            for s, z in zip(scenes, residual, strict=True)
        ]
    else:
        obs = next(iter(cases.values()))[1]
        seeds = [
            SEED + rec * 10**8 + ego * 10**4 + f
            for rec, ego, f in (map(int, x["window"].split(":")) for x in roster)
        ]
        refs = controls.curves.search.ReferenceSampler(obs, "cuda").draw(scenes, seeds)
    return [
        ({**x, "source": "val"}, s, p, cases[x["window"]][1] if d == "rounD" else None)
        for x, s, p in zip(roster, scenes, refs, strict=True)
    ]


def prepare(d, source):
    global domain, jobs, assets
    domain = d
    if d == "rounD":
        assets = ring.base.world_setup()[0]
        obs = None
    else:
        obs = lane.original.data.Observations(d, lane.original.highway_base.WORLD)
        assets = lane.original.world_assets(obs)
    if source == "val":
        jobs = val_jobs(d)
    else:
        _, cases = controls.load(d, source)
        jobs = []
        for uid, payload in list(cases.items())[:36]:
            _, scene, ref = controls.decode(d, payload, obs)[:3]
            visible = scene.activity[:, 0] == 0
            kind, context, offset = next(
                branches.strata(ref[:, 0], visible, not visible.all())
            )
            key = {
                "dataset": d,
                "window": uid,
                "source": source,
                "maneuver": kind,
                "context": context,
                "offset_m": offset,
            }
            jobs.append((key, scene, ref, None))


def run(d, source):
    prepare(d, source)
    folder = ROOTS[d] / "discovery/tangent" / source
    folder.mkdir(exist_ok=True, parents=True)
    # Forking after GPU inference is unsafe. These workers use only CPU dynamics.
    with get_context("fork").Pool(3) as pool:
        rows = list(pool.imap(pair, range(len(jobs))))
    for i, name in enumerate(("windows", "actors", "effects")):
        table = pd.DataFrame([r for part in rows for r in part[i]])
        path = folder / f"{name}.csv.gz"
        if path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False)
        else:
            table.to_csv(path, index=False, mode="x")
        print(d, source, name, len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("d", choices=("rounD", "exiD"))
    p.add_argument("source", choices=("val", "natural", "tail"))
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
