"""Outcome-blind stimulus roster, native paired rollouts and Val-only conflict thresholds."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ads.common.new_ads_cases import freeze
from ads.comparison.protocol import seed, sha256
from hierarchical_world_model.comparison import branches as b
from hierarchical_world_model.comparison import path_control as control
from hierarchical_world_model.src.error_trajectories import ErrorTrajectoryBank
from hierarchical_world_model.src.evaluation import bridge
from hierarchical_world_model.src.scene_geometry import SceneGeometry
from hierarchical_world_model.src.takeover import TakeoverController


def folder(domain):
    return b.ROOT / domain / "response"


def choose(identity, log, visible, unknown, size, road):
    if len(size) < 2 or not visible[25:51, 0].all() or not visible[25, 1:].any():
        return None
    proposals = list(b.strata(log[25], visible[25], unknown or not visible[25].all()))
    lateral = []
    for kind, context, offset in proposals[1:]:
        pose = log[25, 0, :3].copy()
        pose[:2] += offset * np.array([-np.sin(pose[2]), np.cos(pose[2])])
        if road(pose):
            lateral.append((kind, context, offset))
    choices = lateral or proposals[:1]
    return choices[seed("script", identity) % len(choices)]


def high_inputs(split):
    cfg = b.load_yaml(b.PROJECT_ROOT / "hierarchical_world_model/config.yaml")
    bridge.initialize_worker(cfg, split)
    _, aa, rr, *_ = bridge._DATA
    omitted = (
        pd.read_csv(
            b.PROJECT_ROOT / "results/evt/highD/natural_segments.csv",
            usecols=["segment_id", "num_untracked_candidates"],
        )
        .set_index("segment_id")
        .num_untracked_candidates
    )
    for index in np.random.default_rng(seed("highD", split)).permutation(len(rr)):
        r = rr[index]
        v = aa["agent_valid"][r, 24:174]
        slots = np.flatnonzero(v[0])
        if len(slots) < 2:
            continue
        key = str(aa["sequence_id"][r])
        log = control.straight(aa["agent_states"][r, 24:174][:, slots])
        size = aa["vehicle_dimensions"][r, slots]
        g = SceneGeometry.from_map_polylines(
            aa["map_polylines"][r], aa["map_polyline_valid"][r]
        )
        stim = choose(
            key,
            log,
            v[:, slots],
            omitted.at[key] > 0 or (v.any(0) & ~v[0]).any(),
            size,
            lambda p: not g.offroad(p[:2], vehicle_width_m=size[0, 1]),
        )
        yield dict(
            window=key,
            recording_id=int(key.split("_")[1]),
            index=index,
            slots=slots,
            stim=stim,
        )


def high_run(items, mode, active, threshold):
    from hierarchical_world_model.highD.evaluate_bridge_interventions import (
        controls_for_case,
    )

    cfg, aa, rr, plans, pop, fit = bridge._DATA
    ids = [it["index"] for it in items]
    rows = rr[ids]
    draws = b.scene_randomness(aa["sequence_id"][rows], seed=b.SEED)
    theta = bridge.sample_theta(pop, draws.driver_latent)
    controller = None
    if mode == "Route-IDM":
        controller = control.StraightRoute(theta)
    elif mode != "R":
        cls = b.AlwaysAutonomous if mode == "A" else TakeoverController
        controller = cls(
            theta,
            takeover_config=bridge.TakeoverConfig(**cfg["takeover"]),
            maneuver_latent=draws.maneuver_latent,
            **bridge.calibrated_mobil_parameters(fit["mobil"]),
        )
        if mode == "Det":
            control.deterministic(controller, threshold)
        if mode == "Nom":
            controller.error_bank = ErrorTrajectoryBank.nominal(
                controller.error_bank.samples.shape[-2]
            )
    commands = []
    for it, r in zip(items, rows, strict=True):
        kind, _, dy = it["stim"] or ("free", "unknown", 0)
        action = dict(
            free="acceleration",
            following="braking",
            cut_in="cut_in",
            release="corridor_release",
        )[kind]
        commands.append(
            controls_for_case(
                dict(
                    kind=action if active and it["stim"] else "neutral",
                    onset_frame=25,
                    row=r,
                    source_y=0.0,
                    target_y=dy,
                    brake_dose=5,
                ),
                aa,
            )
        )
    res = b.highway_rollout(
        aa,
        rows,
        plans[ids],
        draws,
        controller=controller,
        ads_controls=np.stack(commands),
        tracking_config=b.TrackingConfig(**cfg["tracking"]),
    )
    out = []
    for i, item in enumerate(items):
        slots = item["slots"]
        state = np.vstack([res["initial_states"][i, None], res["states"][i]])[:, slots]
        owned = res.get("takeover_owned", np.zeros((len(items), 149, 6), bool))[i][
            :, slots[1:] - 1
        ]
        trace = b.Trace(
            control.straight(state),
            np.ones(state.shape[:2], bool),
            res["actions"][i][:, slots[1:] - 1],
            owned,
            res["pairs"][i].any((1, 2)) | res["crashed"][i].any(1),
            res["offroad"][i][:, slots],
            state,
        )
        trace.background = res["pairs"][i, :, 1:, 1:].any((1, 2))
        trace.stats = controller.stats[i] if mode == "Route-IDM" else np.zeros(6)
        trace.adjusted = np.any(
            res["actions"][i][:, slots[1:] - 1]
            != res["base_actions"][i][:, slots[1:] - 1],
            axis=2,
        )
        out.append(trace)
    return out


def curve_inputs(domain, split):
    if domain == "rounD":
        from hierarchical_world_model.rounD import causal_response_validation as m

        model = m.References("cuda")
        settings, thresholds, _, decoder = m.configuration()
        assets = m.assets(settings, thresholds)
        rows = m.read_events().query("split==@split")
    else:
        from ads.common.new_ads_admission import world_assets
        from hierarchical_world_model.exid_ind import curved_evaluation as m

        obs = m.Observations(domain, m.domain_run(domain, m.MAPPED_EXIT_WORLD))
        assets = world_assets(obs)
        model = m.ReferenceSampler(obs, torch.device("cuda"))
        rows = obs.windows.query("slot_index>=0 and split==@split")
    if split == "val":
        rows = rows.sample(frac=1, random_state=seed(domain, split))
    for begin in range(0, len(rows), 64):
        group = list(rows.iloc[begin : begin + 64].itertuples(index=False))
        if domain == "rounD":
            batch = [m.observation(r, m.graph()) for r in group]
            raw = m.conditioned_residual(
                model, [s for s, _, _ in batch], [r.event_id for r in group]
            )
            plans = [
                m.anchored_reference(s, z, settings, decoder)
                for (s, _, _), z in zip(batch, raw, strict=True)
            ]
        else:
            batch = [obs.scene(r.recording_id, r.slot_index) for r in group]
            plans = model.draw(
                [s for s, _, _ in batch],
                [
                    b.SEED + r.recording_id * 10**8 + r.ego_id * 10**4 + r.frame
                    for r in group
                ],
            )
        for r, (scene, state, _), ref in zip(group, batch, plans, strict=True):
            if domain == "rounD":
                key = r.event_id
                log = m.recorded_motion(state, scene)
                visible = m.observed_frames(r)[
                    : len(scene.routes), m.HISTORY : m.HISTORY + 150
                ].T.astype(bool)
                unknown = bool(r.omitted_context)
                packed = key
                history = state
            else:
                key = m.scene_identity(r)
                log = m.measured_replay(scene, state)
                visible = m.occupancy_mask(scene)
                unknown = bool(
                    r.omitted_count
                    or r.vru_omitted_context
                    or "unknown" in r.neighbor_context
                )
                packed = (scene.graph.spec, m.encode_scene(scene))
                history = None
            stimulus = choose(
                key,
                log,
                visible,
                unknown,
                scene.size,
                lambda p: bool(scene.graph.on_road(p[None], scene.size[0])[0]),
            )
            yield dict(
                domain=domain,
                window=key,
                recording_id=r.recording_id,
                packed=packed,
                ref=ref,
                assets=assets,
                log=log,
                visible=visible,
                stim=stimulus,
                history=history,
            )


def restore(job):
    if job["domain"] == "rounD":
        from hierarchical_world_model.rounD import causal_response_validation as r
        from normalizing_flow.rounD.conditions import read_events

        if not hasattr(restore, "events"):
            restore.events = read_events().set_index("event_id")
        key = job["window"]
        return r.observation(
            SimpleNamespace(event_id=key, **restore.events.loc[key].to_dict()),
            r.graph(),
        )[0]
    from hierarchical_world_model.exid_ind import curved_evaluation as m

    spec, packed = job["packed"]
    return m.restore_scene(m.load_graph(spec), packed)


def curve_run(job, scene, mode, active, threshold):
    annulus = job["domain"] == "rounD"
    assets = job["assets"]
    w = control.curved(
        mode,
        threshold,
        scene,
        job["ref"],
        assets,
        historical=job["history"],
        roundabout=annulus,
    )
    ref = job["ref"][0]
    if not annulus:
        actual = job["log"][:, 0]
        ref = np.column_stack(
            [actual[:, :4], scene.paths[0].to_frenet(actual[:, :3])[:, 0]]
        )
    owned, contacts, background, offroad = [], [], [], []
    for f in range(149):
        script = active and job["stim"] and 25 <= f < 55
        command = None
        if script or not annulus:
            a, steer = control.ring.track_reference(
                w.vehicles[0], ref, f, assets.control
            )
            if script:
                kind, _, offset = job["stim"]
                if offset:
                    steer += np.sign(offset) * 0.12 * (1 if f < 40 else -1)
                else:
                    a = -5.2 if kind == "following" else 3.0
            command = a, steer
        w.step(command, external=True)
        owned.append(w.switched[1:].copy())
        contacts.append(bool(w.collision_pairs))
        background.append(any(i > 0 for i, j in w.collision_pairs))
        offroad.append(w.offroad.copy())
    trace = b.Trace(
        w.trace,
        w.present,
        w.commands[:, 1:],
        np.array(owned),
        np.array(contacts),
        np.array(offroad),
        w.trace,
    )
    trace.background = np.array(background)
    trace.stats = getattr(w, "route_stats", np.zeros(6))
    return trace


def counts(trace):
    valid = trace.active[:-1, 1:].any(0)
    return int((trace.owned.any(0) & valid).sum()), int(valid.sum())


def candidates():
    return [("Emp", None)] + [("Det", t) for t in control.GRID]


def curves(job):
    scene = restore(job)
    return [
        dict(
            mode=m,
            threshold=t,
            script=s,
            window=job["window"],
            recording=job["recording_id"],
            switched=x,
            eligible=n,
        )
        for m, t in candidates()
        for s in (False, True)
        for x, n in [counts(curve_run(job, scene, m, s, t))]
    ]


def calibrate(domain):
    output = folder(domain)
    output.mkdir(parents=True, exist_ok=True)
    freeze(
        output / "calibration.json",
        dict(
            val=64,
            grid=list(control.GRID),
            seed=seed(domain, "val"),
            source=sha256(Path(__file__)),
            control=sha256(Path(control.__file__)),
            tie=[
                "absolute neutral residual",
                "absolute stimulus residual",
                "smaller threshold",
            ],
        ),
    )
    results = []
    if domain == "highD":
        from itertools import islice

        items = list(islice((r for r in high_inputs("val") if r["stim"]), 64))
        for m, t in candidates():
            for active in [False, True]:
                for item, tr in zip(items, high_run(items, m, active, t), strict=True):
                    x, n = counts(tr)
                    results.append(
                        dict(
                            mode=m,
                            threshold=t,
                            script=active,
                            window=item["window"],
                            recording=item["recording_id"],
                            switched=x,
                            eligible=n,
                        )
                    )
    else:
        from itertools import islice

        with ProcessPoolExecutor(6) as pool:
            list(pool.map(int, range(6)))
            items = list(
                islice((r for r in curve_inputs(domain, "val") if r["stim"]), 64)
            )
            for j, part in enumerate(pool.map(curves, items)):
                results.extend(part)
                if j % 8 == 0:
                    print(domain, j, flush=True)
    frame = pd.DataFrame(results)
    assert len(frame) == 64 * 2 * len(candidates())
    frame.to_csv(output / "calibration_windows.csv", index=False)
    rows = []
    for m, t in candidates():
        data = frame[frame["mode"] == m] if m == "Emp" else frame[frame.threshold.eq(t)]
        r = dict(mode=m, threshold=t)
        for s, tag in enumerate(["neutral", "script"]):
            g = data[data.script == bool(s)]
            r[tag] = g.switched.sum() / g.eligible.sum()
            r[tag + "_residual"] = r[tag] - (rows[0][tag] if rows else r[tag])
        rows.append(r)
    choice = min(
        rows[1:],
        key=lambda r: (
            abs(r["neutral_residual"]),
            abs(r["script_residual"]),
            r["threshold"],
        ),
    )
    alternative = min(
        rows[1:], key=lambda r: (abs(r["script_residual"]), r["threshold"])
    )
    for r in rows:
        r.update(selected=r is choice, sensitivity=r is alternative)
    pd.DataFrame(rows).to_csv(output / "thresholds.csv", index=False)
    print(domain, choice, alternative, flush=True)


if __name__ == "__main__":
    calibrate(sys.argv[1])
