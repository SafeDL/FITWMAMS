"""Frame-zero candidate library and paired Emp/Det qualification."""

from dataclasses import asdict
from itertools import chain
from time import perf_counter

import numpy as np

from ads.common.expert import TeacherEnvironment, execution_qualification
from ads.common.vector_witnesses import rear_closing
from ads.comparison import end_risk
from ads.comparison import lane_mechanism as lane
from ads.comparison.highD import traffic_modes as high
from ads.flow_planner.rounD import observed_witness as ring
from ads.flow_planner.rounD import traffic_modes as traffic
from ads.flow_planner.rounD.exit_audit import instrument
from ads.vector_planner.inD.search import GEOMETRY_ACCEL

MODES = ("Emp", "Det")
HORIZON = 149
CAP = 4 * HORIZON * 15


def library(domain, entry):
    if domain == "highD":
        return list(dict.fromkeys(high.candidates(entry.event)))
    if domain == "rounD":
        return [
            ring.YIELD[0],
            ring.PACE[0],
            ring.GAP_YIELD,
            ring.GAP_PACE,
            *ring.TRACK,
            *ring.YIELD[1:],
            *ring.PACE[1:],
            *ring.ESCAPE,
        ]
    choices = list(
        chain.from_iterable(zip(*lane.lw.RESPONSE_FAMILIES.values(), strict=True))
    )
    if domain == "inD":
        choices.extend(lane.lw.Response("geometry", a) for a in GEOMETRY_ACCEL)
    return choices


def straight(item, mode, threshold, candidate):
    event = item.event
    env = TeacherEnvironment(item, high.Factory(mode, threshold), candidate)
    env.reset()
    assert not env.initial_failure
    while True:
        _, _, done, stop, info = env.step(0)
        if done or stop:
            break
    states = np.asarray(env.physics_states)
    size = event.vehicle_dimensions
    pose = end_risk.convert(states, True)
    visible = np.broadcast_to(event.valid, pose.shape[:2])
    p = pose[[max(0, len(states) - 6), -1], 0]
    lower, upper = event.geometry.lateral_bounds
    margins = (
        np.minimum(p[:, 1] - lower, upper - p[:, 1])
        - (abs(np.sin(p[:, 2])) * size[0, 0] + abs(np.cos(p[:, 2])) * size[0, 1]) / 2
    )
    diagnostics = env.physics_diagnostics
    contacts = np.flatnonzero(diagnostics[-1]["crashed"][1:]) + 1
    risk = end_risk.diagnostic(
        pose, visible, size, list(contacts), info["collision"], done, margins
    )
    valid = execution_qualification(event, states, diagnostics)
    return (
        dict(
            safe=valid["qualified"] and not done and not info["stalled"],
            collision=bool(info["collision"]),
            offroad=bool(info["offroad"]),
            background=any(
                d["offroad"][1:].any() or d["collision_pairs"][1:, 1:].any()
                for d in diagnostics
            ),
            rear_hit=False,
            progress_m=info["progress_m"],
            speed_1s=None,
            reason="|".join(valid["reasons"]),
        ),
        risk,
        dict(
            states=states,
            visible=visible,
            commands=np.asarray(env.physics_controls),
            handover=np.stack([d["takeover_started"] for d in diagnostics]),
        ),
    )


def curved(domain, entry, assets, mode, threshold, candidate):
    if domain == "rounD":

        def create(scene, ref, assets):
            w = traffic.curved(mode, threshold, scene, ref, assets, roundabout=True)
            return ring.CausalResponseWorld(instrument(w, include=True))

        wrapped, _ = ring.execute(
            entry[1],
            entry[2],
            assets,
            candidate,
            [],
            create,
            lambda w: traffic.initial.observe(w.actual),
        )
        w = wrapped.actual
        safe = ring.safe(w)
        rear = False
        progress = w.summary()["progress_m"]
    else:
        with lane.lane_mode(mode, threshold, lane.hw, lane.lw):
            if domain == "exiD":
                w, _ = lane.hw.execute_response(entry, assets, [], candidate)
            else:
                w, _ = lane.lw.execute(
                    entry, assets, lane.hw.NativeTracker, [], candidate
                )
        safe = lane.hw.verified_world(w)
        rear = lane.hw.rear_contact(w, {r["slot"] for r in rear_closing(w, 0)})
        s = w.scene.paths[0].to_frenet(w.trace[[0, w.frame], 0, :3])[:, 0]
        progress = s[1] - s[0]
    collision = any(i == 0 for i, j in w.collision_pairs)
    offroad = bool(w.offroad[0])
    background = not lane.hw.safe_background(w)
    risk = end_risk.curve(
        w, dict(collision=collision, violation=collision or offroad), entry[0]
    )
    k = w.frame
    assert 0 < k <= HORIZON
    return (
        dict(
            safe=bool(safe),
            collision=collision,
            offroad=offroad,
            background=background,
            rear_hit=rear,
            progress_m=progress,
            speed_1s=w.trace[1 : min(k, 25) + 1, 0, 3].mean(),
            reason="",
        ),
        risk,
        dict(
            states=w.trace[: k + 1],
            visible=w.present[: k + 1],
            commands=w.commands[:k],
            handover=np.asarray(
                [(e["frame"], e["slot"]) for e in w.takeovers], dtype=int
            ),
        ),
    )


def trial(domain, entry, assets, mode, threshold, candidate):
    if domain == "highD":
        result, risk, trace = straight(entry, mode, threshold, candidate)
    else:
        result, risk, trace = curved(domain, entry, assets, mode, threshold, candidate)
    steps = len(trace["commands"])
    assert steps == risk["steps"] and np.isfinite(trace["states"]).all()
    result.update(
        {
            k: risk[k]
            for k in (
                "steps",
                "partners",
                "end_risk",
                "missing",
                "stall",
                "gap",
                "ttc",
                "legal_exit",
            )
        }
    )
    result["usable"] = bool(
        result["safe"]
        and not any(risk[k] for k in ("end_risk", "missing", "stall"))
        and result["progress_m"] > 0
        and steps == HORIZON
    )
    return result, trace


def eligible(domain, rows, collision):
    """Return qualifying IDs in proposal order, never combining different worlds."""
    usable = [r for r in rows if r["usable"] and r["reproduced"]]
    if domain not in ("inD", "exiD"):
        return {r["candidate"]: "single" for r in usable}
    if domain == "inD" and not collision:
        return {r["candidate"]: "geometry" for r in usable if r["family"] == "geometry"}
    good = {}
    for a in usable:
        if a["family"] == "geometry":
            continue
        opposite = "yield" if a["family"] == "clear" else "clear"
        rivals = [r for r in rows if r["family"] == opposite]
        sign = 1 if a["family"] == "clear" else -1
        if any(
            r["usable"]
            and r["reproduced"]
            and sign * (a["speed_1s"] - r["speed_1s"]) > 0.05
            for r in rivals
        ):
            good[a["candidate"]] = "dual"
        elif len(rivals) == len(lane.lw.RESPONSE_FAMILIES[opposite]):
            if domain == "exiD":
                if opposite == "yield" and all(
                    r["rear_hit"] and not r["offroad"] and not r["background"]
                    for r in rivals
                ):
                    good[a["candidate"]] = "rear_exhausted"
            elif all(
                (r["collision"] or r["offroad"]) and not r["background"] for r in rivals
            ):
                good[a["candidate"]] = "opposite_exhausted"
    return good


def diagnose(domain, entry, assets, threshold, collisions, *, budget=CAP):
    start = perf_counter()
    options = library(domain, entry)
    rows, traces = [], {}
    passed = {m: {} for m in MODES}
    spent = 0
    assert len(options) <= 15
    for i, candidate in enumerate(options):
        if budget - spent < 4 * HORIZON:
            break
        params = asdict(candidate)
        family = params.get("kind", params.get("family", "lane_speed"))
        first = {}
        for repeat in (1, 2):
            for m in MODES:
                key = (i, m)
                if repeat == 2 and not first[m]["safe"]:
                    continue
                result, trace = trial(domain, entry, assets, m, threshold, candidate)
                if repeat == 1:
                    if traces:
                        np.testing.assert_array_equal(
                            trace["states"][0], traces[0, "Emp"]["states"][0]
                        )
                        np.testing.assert_array_equal(
                            trace["visible"][0], traces[0, "Emp"]["visible"][0]
                        )
                    traces[key] = trace
                else:
                    for name, v in trace.items():
                        np.testing.assert_array_equal(v, traces[key][name])
                    assert result["safe"] and result["usable"] == first[m]["usable"]
                    first[m]["reproduced"] = True
                spent += result["steps"]
                row = dict(
                    mode=m,
                    candidate=i,
                    family=family,
                    parameters=repr(candidate),
                    start=0,
                    repeat=repeat,
                    reproduced=repeat == 2,
                    cumulative=spent,
                    elapsed_s=perf_counter() - start,
                    **result,
                )
                if repeat == 1:
                    first[m] = row
                rows.append(row)
        for m in MODES:
            passed[m] = eligible(
                domain,
                [r for r in rows if r["mode"] == m and r["repeat"] == 1],
                collisions[m],
            )
        common = passed["Emp"].keys() & passed["Det"].keys()
        if common:
            break
    for row in rows:
        row["direction"] = passed[row["mode"]].get(row["candidate"], "")
    hits = sorted(passed["Emp"].keys() & passed["Det"].keys())
    complete = len(rows) > 0 and rows[-1]["candidate"] == len(options) - 1
    summary = dict(
        emp=next(iter(passed["Emp"]), -1),
        det=next(iter(passed["Det"]), -1),
        common=hits[0] if hits else -1,
        exhausted=complete,
        censored=not hits and not complete,
        attempts=len(rows),
        steps=spent,
        elapsed_s=perf_counter() - start,
    )
    return summary, rows, traces
