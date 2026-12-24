"""Full fixed Test roster. Each task keeps both physical traces until paired censoring."""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ads.comparison.protocol import sha256
from hierarchical_world_model.comparison import nominal as n
from hierarchical_world_model.comparison import path_control as ctrl
from hierarchical_world_model.comparison import working_points as w
from hierarchical_world_model.comparison.branches import START, first


class LoggedRoute(ctrl.StraightRoute):
    # No free lane choices to record in the highD bridge.
    _autonomous_lane_target_y = None
    _autonomous_lane_active = None


def thresholds(d):
    df = pd.read_csv(w.folder(d) / "thresholds.csv")
    return tuple(df.loc[df[k], "threshold"].item() for k in ("selected", "sensitivity"))


def settings(d):
    t, s = thresholds(d)
    return [(m, t) for m in ctrl.MODES] + ([("Det_s", s)] if t != s else [])


def curve(job, scene, m, active, t):
    module = ctrl.ring if job["domain"] == "rounD" else ctrl.lane
    original = module.constrained_tracking
    changes = []

    def audit(graph, values, sizes, commands, slots, config):
        before = commands.copy()
        original(graph, values, sizes, commands, slots, config)
        changes.append(np.any(before[1:] != commands[1:], axis=1))

    with patch.object(module, "constrained_tracking", audit):
        trace = w.curve_run(job, scene, m, active, t)
    trace.adjusted = np.array(changes)
    return trace


def describe(tr, log, visible, size, mode):
    valid = visible[:, 1:].copy()
    valid[0] = False
    mask = valid & tr.active[:, 1:]
    err = np.linalg.norm(tr.states[:, 1:, :2] - log[:, 1:, :2], axis=-1)
    assert np.isfinite(err[mask]).all()
    final = (len(mask) - 1) - mask[::-1].argmax(axis=0)
    fde = err[final, np.arange(mask.shape[1])][mask.any(0)]
    active = tr.active[:-1, 1:]
    delta = np.abs(np.diff(tr.states[:, 1:, 3], axis=0))
    both = active & tr.active[1:, 1:]
    dv = delta[both].max(initial=0)
    ds = np.abs(np.diff(tr.action[:, :, 1], axis=0))[active[1:] & active[:-1]].max(
        initial=0
    )
    return dict(
        available=valid.sum(),
        valid=mask.sum(),
        npc=active.any(0).sum(),
        ade=err[mask].mean() if mask.any() else None,
        fde=fde.mean() if len(fde) else None,
        stop=n.geometry_stop(tr, size),
        contact=tr.contact.any(),
        background=tr.background.any(),
        ego_exit=tr.offroad[:, 0].any(),
        npc_exit=tr.offroad[:, 1:].any(),
        max_dv=dv,
        max_dsteer=ds,
        switches=w.counts(tr)[0] if mode in ("Emp", "Det", "Det_s", "Nom") else None,
        controlled=active.sum(),
        adjusted=(tr.adjusted & active).sum(),
        **dict(
            zip(
                [
                    "route_controls",
                    "leader",
                    "terminal",
                    "projection_gt5",
                    "accel_clip",
                    "steer_limit",
                ],
                tr.stats,
                strict=True,
            )
        ),
    )


def actor(base, script, stop, i, entry):
    mask = (base.active[:-1, [0, i]] & script.active[:-1, [0, i]]).all(1)
    end = min(stop, START + n.cut(~mask[START:]))
    cmd = script.action[:, i - 1, 0] - base.action[:, i - 1, 0]
    delta = np.diff(script.states[:, i, 3] - base.states[:, i, 3]) / 0.04
    hit = (abs(delta) > 0.2) & (abs(cmd) > 0.2) & (delta * cmd > 0) & mask
    at = first(hit, START)
    f = entry["change"]
    consistent = (
        first(hit & (delta * entry["direction"] > 0), f) if f is not None else None
    )
    return dict(
        stop=end,
        action=at,
        consistent=consistent,
        extra=first(script.owned[:, i - 1] & ~base.owned[:, i - 1], START),
        onset=first(script.owned[:, i - 1]),
        command=cmd[at] if at is not None else None,
        accel=delta[at] if at is not None else None,
    )


def assess(job, scene, pairs):
    if scene is None:
        _, aa, rr, *_ = w.bridge._DATA
        r = rr[job["index"]]
        slots = job["slots"]
        log = ctrl.straight(aa["agent_states"][r, 24:174][:, slots])
        visible = aa["agent_valid"][r, 24:174][:, slots]
        size = aa["vehicle_dimensions"][r, slots]
    else:
        log, visible, size = job["log"], job["visible"], scene.size
    stim = job["stim"]
    kind, context, offset = stim or (None, None, None)
    key = dict(
        window=job["window"],
        recording=job["recording_id"],
        kind=kind,
        context=context,
        offset=offset,
    )
    fixed = n.cohort(*pairs["R"], size, scene) if stim else {}
    windows = []
    actors = []
    for mode, twins in pairs.items():
        stops = []
        for k, tr in enumerate(twins):
            if k and not stim:
                continue
            row = describe(tr, log, visible, size, mode)
            stops.append(row["stop"])
            windows.append(dict(**key, mode=mode, script=k, **row))
        if not stim:
            continue
        for field in ("full_state", "active", "action", "owned", "contact", "offroad"):
            end = START + int(field in ("full_state", "active"))
            if not np.array_equal(
                *(getattr(tr, field)[:end] for tr in twins), equal_nan=True
            ):
                raise ValueError((key, mode, field))
        for i, entry in fixed.items():
            actors.append(
                dict(
                    **key,
                    mode=mode,
                    slot=i,
                    **entry,
                    **actor(*twins, min(stops), i, entry),
                )
            )
    return windows, actors


def block(task):
    domain, folder, idx, modes, jobs = task
    dest = folder / f"{idx:06}.pkl"
    if dest.exists():
        return
    if domain == "highD":
        data = [{} for _ in jobs]
        with patch.object(ctrl, "StraightRoute", LoggedRoute):
            for mode, t in modes:
                for item, base, script in zip(
                    data,
                    *(
                        w.high_run(jobs, mode.split("_")[0], s, t)
                        for s in [False, True]
                    ),
                    strict=True,
                ):
                    item[mode] = (base, script)
        results = [assess(job, None, x) for job, x in zip(jobs, data, strict=True)]
    else:
        results = []
        for job in jobs:
            scene = w.restore(job)
            pairs = {
                mode: tuple(
                    curve(job, scene, mode.split("_")[0], s, t)
                    for s in range(1 + int(bool(job["stim"])))
                )
                for mode, t in modes
            }
            results.append(assess(job, scene, pairs))
    tmp = dest.with_suffix(".pending")
    pd.to_pickle(results, tmp)
    tmp.replace(dest)


def run(d, workers):
    high = d == "highD"
    modes = settings(d)
    size = 48 if high else 6
    folder = w.folder(d)
    cache = Path("/tmp") / ("response_" + d + "_" + sha256(Path(__file__))[:12])
    cache.mkdir(exist_ok=True)
    if high:
        source = iter(list(w.high_inputs("test")))
    else:
        source = w.curve_inputs(d, "test")
    count = 0
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(int, range(workers)))
        pending = []
        while jobs := list(islice(source, size)):
            pending.append(pool.submit(block, (d, cache, count, modes, jobs)))
            count += 1
            if len(pending) >= workers * 3:
                pending.pop(0).result()
            if count % 10 == 0:
                print(d, count * size, flush=True)
        for p in pending:
            p.result()
    for k, tag in enumerate(["windows", "actors"]):
        frames = []
        for i in range(count):
            vals = pd.read_pickle(cache / f"{i:06}.pkl")
            frames.append(pd.DataFrame([r for v in vals for r in v[k]]))
        frame = pd.concat(frames, ignore_index=True)
        assert not frame.duplicated(["window", "mode", "slot" if k else "script"]).any()
        frame.to_csv(folder / (tag + ".csv.gz"), index=False)
        print(d, tag, len(frame), frame.window.nunique(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
