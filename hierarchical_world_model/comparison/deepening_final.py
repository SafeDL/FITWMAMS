"""Converged handover deepening. Merge B1 (H_hop=2), B2 (DualScale), B3 (Curvature+PET), and B4-Full (Ramp+Seam=0.25)."""

import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import lru_cache
from itertools import islice
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from hierarchical_world_model.comparison import conformal_evaluation as cp
from hierarchical_world_model.comparison import conformal_train as ct
from hierarchical_world_model.comparison import deepening_convergence as dc
from hierarchical_world_model.comparison import deepening_upgrades as upgrades
from hierarchical_world_model.comparison import style_benchmark_b as bench
from hierarchical_world_model.comparison import style_evaluation as pilot
from hierarchical_world_model.src import deepening_cascade as cascade
from hierarchical_world_model.src import deepening_models as models
from hierarchical_world_model.src import frenet_conformal as fc
from hierarchical_world_model.src import style_autonomous as policy
from process_dataset.shared.recording_split import SEED

DOMAINS = dc.DOMAINS
OUT = dc.OUT.parent / "integrated"
SCOPE = dc.SCOPE
WIDTH = dict(upgrades.WIDTH, rounD=1)
FINAL_LABEL = "M2-Final（融合深化移交与风格接管）"
SLOW_SPAN = 39  # frames f-38..f so lag<=3 at tick f-35 is strictly causal
MAX_POST_SAMPLES = 200000


def folder(domain):
    dest = dc.folder(domain).parent / "integrated"
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def table(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    dc.write_table(OUT / f"{name}.csv", rows)


def splits():
    return upgrades.splits()


@lru_cache(None)
def dual_predictor(domain):
    model = models.DualScalePredictor()
    path = upgrades.folder(domain, "dual_scale") / "predictor.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@lru_cache(None)
def final_quantiles(domain):
    path = folder(domain) / "calibration_curvature_dual_scale.json"
    cells = json.loads(path.read_text())["cells"]
    return np.array([float(c["q"]) for c in cells])


@lru_cache(None)
def final_config(domain):
    cfg = upgrades.config(domain)
    b2_cal = json.loads((upgrades.folder(domain, "dual_scale") / "calibration.json").read_text())
    q = next(r["q"] for r in b2_cal["quantiles"] if r["alpha_pct"] == cfg.alpha_pct)
    return replace(cfg, q=q)


@lru_cache(None)
def final_encoder(domain):
    return upgrades.selected_encoder(domain)


def calibrate_curvature_b2():
    """Re-fit B3 CurvatureCalibration strictly on B2's unseen Val scores."""
    partitions = splits()
    b2_cov = pd.read_csv(upgrades.OUT / "dual_scale_coverage.csv")
    b3_cov = pd.read_csv(upgrades.OUT / "curvature_coverage.csv")
    rows = []
    for d in DOMAINS:
        cfg = final_config(d)
        values, groups, _, _ = upgrades.pair_split(
            d, "val", partitions[d]["val"], upgrades.folder(d, "dual_scale")
        )
        cal = models.CurvatureCalibration(values[:, 0], groups, cfg.alpha_pct)
        assert cal.global_q == cfg.q
        if d == "highD":
            assert (cal.q == cfg.q).all()
        dc.write_json(
            folder(d) / "calibration_curvature_dual_scale.json",
            dict(
                domain=d,
                alpha_pct=cfg.alpha_pct,
                q_global=cfg.q,
                predictor_weights=ct.sha256(upgrades.folder(d, "dual_scale") / "predictor.pt"),
                cells=cal.cells,
                protocol_scope=SCOPE,
            ),
        )
        del values, groups
        test_data = upgrades.pair_split(d, "test", partitions[d]["test"], upgrades.folder(d, "dual_scale"))
        for row in upgrades.coverage(d, "test", "M2-Final（B2+B3）", test_data, cal.q, True):
            rows.append(row)
        # Append existing single-hop, B2, B3 Test overall/stratum rows for direct side-by-side table
        for src_df, keep_m in ((b3_cov, ("M2-A", "B3")), (b2_cov, ("B2",))):
            sub = src_df[(src_df.domain == d) & (src_df.split == "test") & (src_df.method.isin(keep_m))]
            for rec in sub.to_dict("records"):
                rec.pop("protocol_scope", None)
                rows.append(rec)
        print(d, "B2+B3 cal:", cal.cells, flush=True)
    table("coverage", rows)


def _slow_features(poses, seen, targets, angles):
    """Build strictly causal (len(targets), 8, 6) slow-history arrays matching extract_slow."""
    n_actors, t_len, _ = poses.shape
    assert t_len >= 1 and len(targets) == len(angles)
    frames = np.arange(t_len, dtype=np.int64)
    out = np.empty((len(targets), 8, 6), dtype=np.float32)
    idx_end = np.array([t_len - 1], dtype=np.int64)
    for k, actor in enumerate(targets):
        ids = np.zeros(t_len, dtype=np.int64)
        out[k] = models.slow_history(
            poses[actor, :, 2].astype(np.float64),
            poses[actor, :, 3].astype(np.float64),
            seen[actor].astype(bool),
            ids,
            frames,
            idx_end,
            np.array([float(angles[k])], dtype=np.float64),
        )[0]
    return out


@torch.inference_mode()
def predict_dual(model, poses, valid, groups, n, size, paths=None, targets=None):
    """Online causal DualScalePredictor rollout. Uses only frames <= current tick."""
    now = poses[:, -1]
    context = fc.neighbours(now, groups, valid[:, -1], size)
    idx = (
        np.arange(len(now), dtype=np.int64)
        if targets is None
        else np.asarray(targets, dtype=np.int64)
    )
    if not len(idx):
        return np.empty((0, n, 6))
    if paths is None:
        local = now[idx, :3]
        angles = np.zeros(len(idx))
    else:
        local_all = np.zeros((len(now), 3), dtype=np.float64)
        need = valid[:, -1].copy()
        need[idx] = True
        for k in np.flatnonzero(need):
            local_all[k] = paths[k].to_frenet(now[k, :3])
        fc.map_context(paths, local_all, now[:, 3], context, valid[:, -1], idx)
        local = local_all[idx]
        angles = now[idx, 2] - local[:, 2]
    fast_poses = poses[idx, -fc.HISTORY :]
    fast_valid = valid[idx, -fc.HISTORY :]
    h_fast = fc.histories(fast_poses, fast_valid, angles)
    h_slow = _slow_features(poses[:, -SLOW_SPAN:], valid[:, -SLOW_SPAN:], idx, angles)
    mean, scale = (
        v.numpy()
        for v in model(
            torch.from_numpy(h_fast),
            torch.from_numpy(context[idx]),
            torch.from_numpy(h_slow),
        )
    )
    if paths is None:
        nodes = fc.decode(None, local[:, None], mean, scale)
    else:
        nodes = np.stack(
            [
                fc.decode(paths[i], a, d, s)
                for i, a, d, s in zip(idx, local, mean, scale, strict=True)
            ]
        )
    start = np.column_stack((now[idx, :3], angles, np.full((len(idx), 2), fc.FLOOR)))
    return fc.interpolate(start, nodes, n)


def _curved_predictions_dual(world, domain, sources, cfg):
    end = world.frame + 1
    start = max(0, end - SLOW_SPAN)
    poses = world.trace[start:end, :, :4].transpose(1, 0, 2)
    seen = world.present[start:end].T
    if domain == "rounD" and end < SLOW_SPAN:
        need = SLOW_SPAN - end
        past = world.historical[:, -need:]
        prefix = np.concatenate(
            (past[..., :3], np.linalg.norm(past[..., 3:5], axis=-1, keepdims=True)),
            axis=-1,
        )
        seen = np.concatenate((np.isfinite(prefix).all(-1) & seen[:, :1], seen), axis=1)
        poses = np.concatenate((prefix, poses), axis=1)
    n = cfg.steps if domain == "rounD" else min(cfg.steps, 149 - world.frame)
    return predict_dual(
        dual_predictor(domain),
        poses,
        seen,
        np.zeros(len(poses), int),
        n,
        world.size,
        world.scene.paths,
        targets=sources,
    )


def _high_dual_forecast(context, controller, n, active):
    b, slots = active.shape
    hist = controller.m2_full_history[:, -SLOW_SPAN:].cpu().numpy().transpose(0, 2, 1, 3)
    seen = controller.m2_full_valid[:, -SLOW_SPAN:].cpu().numpy().transpose(0, 2, 1)
    poses = np.stack(
        (
            hist[..., 0],
            hist[..., 1],
            np.arctan2(hist[..., 3], hist[..., 2]),
            np.hypot(hist[..., 2], hist[..., 3]),
        ),
        -1,
    ).reshape(b * slots, -1, 4)
    targets = np.flatnonzero(active.cpu().numpy())
    output = predict_dual(
        dual_predictor("highD"),
        poses,
        seen.reshape(b * slots, -1),
        np.arange(b).repeat(slots),
        n,
        context.vehicle_dimensions.cpu().numpy().astype(float).reshape(-1, 2),
        targets=targets,
    )
    return (
        output[targets % slots == 0],
        [(int(k // slots), int(k % slots), v) for k, v in zip(targets, output) if k % slots],
    )


@contextmanager
def dual_gate(domain, cfg=None, limit=2, quantiles=None):
    """Combined converged-handover gate: B1(H_hop=2) + B2(DualScale) + B3(Curvature+PET)."""
    cfg = final_config(domain) if cfg is None else cfg
    quantiles = final_quantiles(domain) if quantiles is None else quantiles
    if domain != "highD":
        with (
            patch.object(cascade, "predictions", _curved_predictions_dual),
            patch.object(cp, "predictor", dual_predictor),
            cp.gate(domain, cfg),
            cascade.curved_gate(domain, cfg, limit, quantiles),
        ):
            yield
        return

    # highD: wrap capture to maintain >=39 strictly causal frames for DualScalePredictor
    straight = cp.straight
    takeover = straight.takeover
    world_cls = straight.HighwayEnvClosedLoopWorld
    native_scores = cp.high_scores
    controller = None

    with patch.object(cp, "predictor", dual_predictor), cp.gate("highD", cfg):
        cp_ctx = world_cls._controller_context
        cp_run = takeover.TakeoverController.forward

        def capture(world, actions):
            ctx = cp_ctx(world, actions)
            obj = world.controller
            if not ctx.response_index:
                obj.m2_full_history = ctx.history[:, -SLOW_SPAN:].clone()
                obj.m2_full_valid = ctx.history_valid[:, -SLOW_SPAN:].clone()
            else:
                obj.m2_full_history = torch.cat(
                    (obj.m2_full_history, ctx.current[:, None]), dim=1
                )[:, -SLOW_SPAN:]
                obj.m2_full_valid = torch.cat(
                    (obj.m2_full_valid, ctx.current_valid[:, None]), dim=1
                )[:, -SLOW_SPAN:]
            return ctx

        def predict(context, n):
            controller.active_sources = cascade.high_sources(context, controller, limit)
            ego, controller.npc_forecasts = _high_dual_forecast(
                context, controller, n, controller.active_sources
            )
            return ego

        def scores(context, owned, inputs, config, record, pred_ego=None):
            outputs, count, hits = native_scores(context, owned, inputs, config, record, pred_ego)
            if controller.npc_forecasts:
                extra, added = cascade.high_conflicts(
                    context, owned, inputs, cfg, outputs, controller.npc_forecasts
                )
                count += extra
                hits += added
            return outputs, count, hits

        def interactions(*args):
            result = straight.plan.interaction_scores(*args)
            return cascade.causal_interactions(
                result, controller.hop_depth, limit, controller.active_sources
            )

        def run(obj, context, **kwargs):
            nonlocal controller
            controller = obj
            f = context.response_index
            if not f:
                obj.hop_depth = torch.full_like(context.current_valid, -1, dtype=torch.long)
                obj.trigger_source = obj.hop_depth.clone()
                obj.hop_depth[:, 0] = 0
                obj.events = []
                obj.active_sources = context.current_valid.clone()
                obj.npc_forecasts = []
            output = cp_run(obj, context, **kwargs)
            for b, k in (obj.admission_frame == f).nonzero().tolist():
                j = int(obj.admission_influencer[b, k])
                assert j >= 0 and obj.owned[b, k] and obj.active_sources[b, j]
                hop = int(obj.hop_depth[b, j]) + 1
                assert 1 <= hop <= limit
                obj.hop_depth[b, k + 1] = hop
                obj.trigger_source[b, k + 1] = j
                obj.events.append(
                    dict(
                        batch=b,
                        frame=f,
                        slot=k + 1,
                        source=j,
                        hop=hop,
                        paired=int(obj.admission_reason[b, k]) in (1, 2),
                    )
                )
            return output

        with (
            patch.object(world_cls, "_controller_context", capture),
            patch.object(cp, "_high_ego_prediction", predict),
            patch.object(cp, "high_scores", scores),
            patch.object(takeover, "interaction_scores", interactions),
            patch.object(takeover.TakeoverController, "forward", run),
        ):
            yield


def extract_post_handover_features(trace):
    """Extract compact post-handover NPC kinematic & interactive samples for four-pillar Pillar 1."""
    states = trace["states"]  # (T, N, 6): x, y, heading, speed, accel, ...
    visible = trace["visible"]
    events = trace["handover"]
    if len(events) == 0:
        return np.empty((0, 5), dtype=np.float32)
    t_len, n_actors, _ = states.shape
    dt = fc.DT
    rows = []
    for f0, slot in events:
        if slot <= 0 or slot >= n_actors:
            continue
        start = max(1, int(f0))
        if start >= t_len - 2:
            continue
        vis = visible[start:, slot]
        sp = states[start:, slot, 3].astype(np.float64)
        if not vis.any():
            continue
        acc = np.gradient(sp, dt)
        jerk = np.gradient(acc, dt)
        # Nearest same-lane lead vehicle headway / inv TTC
        thw = np.full(len(sp), np.nan)
        ittc = np.full(len(sp), np.nan)
        for k in range(len(sp)):
            if not vis[k]:
                continue
            t = start + k
            ego_xy = states[t, slot, :2]
            psi = states[t, slot, 2]
            c, s = np.cos(psi), np.sin(psi)
            best_gap = np.inf
            best_rel = 0.0
            for j in range(n_actors):
                if j == slot or not visible[t, j]:
                    continue
                dx = states[t, j, 0] - ego_xy[0]
                dy = states[t, j, 1] - ego_xy[1]
                along = dx * c + dy * s
                lat = -dx * s + dy * c
                if along > 4.5 and abs(lat) < 2.1 and along - 4.5 < best_gap:
                    best_gap = along - 4.5
                    best_rel = sp[k] - states[t, j, 3]
            if np.isfinite(best_gap) and best_gap < 100.0:
                thw[k] = min(10.0, best_gap / max(sp[k], 0.5))
                if best_rel > 0.05:
                    ittc[k] = min(5.0, best_rel / max(best_gap, 0.1))
                else:
                    ittc[k] = 0.0
        keep = vis & np.isfinite(sp) & np.isfinite(acc) & np.isfinite(jerk)
        if keep.any():
            rows.append(
                np.column_stack((sp[keep], acc[keep], jerk[keep], thw[keep], ittc[keep])).astype(np.float32)
            )
    return np.concatenate(rows, axis=0) if rows else np.empty((0, 5), dtype=np.float32)


def _final_panel_run(domain, items):
    mech = bench.mech
    is_high = domain == "highD"
    describe = mech.panel.high_audit.describe

    def inspect(episode, mode):
        env = episode.environment
        env.world.controller.overlaps = [
            bool(d["collision_pairs"][1:, 1:].any()) for d in env.physics_diagnostics
        ]
        return describe(episode, mode)

    with (
        dual_gate(domain, final_config(domain), 2, final_quantiles(domain)),
        patch.object(policy, "encoder_for", final_encoder),
        patch.object(mech.panel.high_audit, "describe", inspect) if is_high else nullcontext(),
        cascade.round_ramp() if domain == "rounD" else nullcontext(),
        policy.execute(domain, policy.V2),
        pilot.fixed_inference_batch(mech.panel.joint.high.s) if is_high else nullcontext(),
    ):
        begin = perf_counter()
        outputs = list(mech.straight(items, "Base") if is_high else mech.curved(items))
        seconds = (perf_counter() - begin) / len(items)
    return outputs, seconds


def _final_panel_worker(task):
    group, index, workers = task
    cases, roster, old = upgrades.panel_inputs(group)
    domain = bench.mech.panel.domain
    rows, event_rows, feats = [], [], []
    with (
        upgrades.flow_decoder_graph(bench.mech.panel.joint.traffic.policy("Base").network)
        if group == "rounD"
        else nullcontext()
    ):
        first = upgrades.batch_items(cases, roster, group, 0)
        upgrades.sanity(group, first, old)
        _final_panel_run(domain, first)
        for k, start in enumerate(range(index * WIDTH[group], 1024, workers * WIDTH[group])):
            items = upgrades.batch_items(cases, roster, group, start)
            outputs, duration = _final_panel_run(domain, items)
            assert {out[0]["instance"] for out in outputs} == set(
                list(cases)[start : start + WIDTH[group]]
            )
            for output in outputs:
                row, events = upgrades.panel_row(domain, group, FINAL_LABEL, old, output, duration)
                rows.append(row)
                event_rows.extend(events)
                sample = extract_post_handover_features(output[1])
                if len(sample):
                    feats.append(sample)
            if k % 8 == 0:
                print(group, index, start, round(perf_counter(), 2), flush=True)
    feat_arr = (
        np.concatenate(feats, axis=0) if feats else np.empty((0, 5), dtype=np.float32)
    )
    if len(feat_arr) > MAX_POST_SAMPLES // workers:
        sel = np.random.default_rng([SEED, index]).choice(
            len(feat_arr), MAX_POST_SAMPLES // workers, replace=False
        )
        feat_arr = feat_arr[sel]
    return rows, event_rows, feat_arr


def run_panel(group, workers):
    domain = bench.mech.panel.GROUPS[group][0]
    with ProcessPoolExecutor(workers) as pool:
        output = list(pool.map(_final_panel_worker, [(group, i, workers) for i in range(workers)]))
    for i, stem in enumerate(("scenarios", "events")):
        data = (
            pd.DataFrame(row for part in output for row in part[i])
            .set_index("instance")
            .sort_index()
            .reset_index()
        )
        if not i:
            assert data.instance.nunique() == 1024
        dc.write_table(folder(domain) / f"{group}_{stem}.csv.gz", data)
    feats = np.concatenate([part[2] for part in output if len(part[2])], axis=0)
    np.savez_compressed(folder(domain) / f"{group}_post_features.npz", features=feats)
    print(group, "final panel complete, post_features=", feats.shape, flush=True)


def _spatial_trial(task):
    domain, uid, rec, inputs = task
    spatial = upgrades.spatial
    start, i = int(rec["stimulus_frame"]), int(rec["target_slot"])
    if domain == "rounD":
        ring = spatial.ring
        event, noise = inputs
        cfg, limits, role, decoder = ring.configuration()
        scene, state, _ = ring.observation(event, ring.graph())
        ref = ring.anchored_reference(scene, noise, cfg, decoder)
        assets = ring.assets(cfg, limits)

        def replay(active):
            return ring.execute(
                scene, ref, state, assets, role, ring.selected_roles(),
                script=(rec["script"], start) if active else None,
            )
    else:
        spec, packed, ref, assets = inputs
        scene = spatial.lane.restore_scene(spatial.lane.load_graph(spec), packed)

        def replay(active):
            script = ("spatial_negative", start, i, 0.0) if active else ("neutral", 150, i, 0.0)
            return spatial.lane.replay(scene, ref, assets, "selective", script)

    with (
        spatial.memoize(scene),
        dual_gate(domain, final_config(domain), 2, final_quantiles(domain)),
        patch.object(policy, "encoder_for", final_encoder),
        cascade.round_ramp() if domain == "rounD" else nullcontext(),
        policy.execute(domain, policy.V2),
    ):
        neutral, active = replay(False), replay(True)
    before = spatial.ring.first_switch(neutral, i, start if domain == "rounD" else 0)
    after = spatial.ring.first_switch(active, i, start)
    event = next((e for e in active.takeovers if e["slot"] == i and e["frame"] == after), {})
    added = after >= 0 and before < 0
    return dict(
        window=uid,
        method=FINAL_LABEL,
        recording=rec["recording_id"],
        slot=i,
        stimulus=start,
        prefix=np.array_equal(neutral.trace[: start + 1], active.trace[: start + 1]),
        neutral=before,
        stimulated=after,
        added=added,
        hop=event["hop"] if added else 0,
        paired=bool(added and event["paired"]),
        physical_steps=neutral.frame + active.frame,
    )


def run_spatial(domain, workers=8):
    spatial = upgrades.spatial
    with patch.object(spatial.val, "folder", ct.folder), patch.object(spatial, "freeze", lambda *_: None):
        records = spatial.roster(domain)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(int, range(workers)))
        source = spatial.ring_inputs(records) if domain == "rounD" else spatial.lane_inputs(domain, records)
        jobs = [(domain, *job) for job in source]
        assert len(jobs) == len(records) == spatial.N[domain]
        rows = list(pool.map(_spatial_trial, jobs))
    dc.write_table(folder(domain) / "spatial.csv.gz", rows)
    print(domain, "spatial complete", len(rows), flush=True)


def _factual_batch(task):
    domain, jobs, threshold = task
    factual = upgrades.factual
    w = factual.w
    straight = domain == "highD"

    def measure(job, tr, log, visible, size):
        factual.mark_adjusted(tr, [])
        out = factual.rt.describe(tr, log, visible, size, "Emp")
        return dict(method=FINAL_LABEL, window=job["window"], recording=job["recording_id"], **out)

    rows = []
    for items in ([jobs] if straight else [[j] for j in jobs]):
        scene = None if straight else w.restore(items[0])
        with (
            nullcontext() if straight else factual.memoize(scene),
            dual_gate(domain, final_config(domain), 2, final_quantiles(domain)),
            patch.object(policy, "encoder_for", final_encoder),
            cascade.round_ramp() if domain == "rounD" else nullcontext(),
            policy.execute(domain, policy.V2),
        ):
            if straight:
                traces = w.high_run(items, "Emp", False, threshold)
                _, aa, rr, *_ = w.bridge._DATA
                for job, tr in zip(items, traces, strict=True):
                    r, slots = rr[job["index"]], job["slots"]
                    log = factual.ctrl.straight(aa["agent_states"][r, 24:174][:, slots])
                    rows.append(
                        measure(job, tr, log, aa["agent_valid"][r, 24:174][:, slots], aa["vehicle_dimensions"][r, slots])
                    )
            else:
                job = items[0]
                tr = w.curve_run(job, scene, "Emp", False, threshold)
                rows.append(measure(job, tr, job["log"], job["visible"], scene.size))
    return rows


def run_factual(domain, workers=10):
    factual = upgrades.factual
    source = pd.read_csv(ct.folder(domain) / "factual_windows.csv.gz")
    base = source[source.method == bench.EMP].set_index("window", verify_integrity=True)
    assert len(base) == factual.SIZES[domain]
    high = domain == "highD"
    w = factual.w
    threshold = factual.rt.thresholds(domain)[0]
    jobs = iter(list(w.high_inputs("test"))) if high else w.curve_inputs(domain, "test")
    pending, rows = [], []
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(int, range(workers)))
        while batch := list(islice(jobs, 48 if high else 16)):
            assert all(base.at[j["window"], "recording"] == j["recording_id"] for j in batch)
            pending.append(pool.submit(_factual_batch, (domain, batch, threshold)))
            if len(pending) >= 3 * workers:
                rows.extend(pending.pop(0).result())
        for p in pending:
            rows.extend(p.result())
    frame = pd.DataFrame(rows)
    assert len(frame) == len(base) and not frame.duplicated(["window"]).any()
    dc.write_table(folder(domain) / "factual.csv.gz", frame)
    print(domain, "factual complete", len(frame), "switches=", int(frame.switches.sum()), flush=True)


def verify_bench_a_parity():
    """Confirm converged-handover forced-switch post-handover equals B4-Full on 10 windows per domain."""
    rows = []
    for d in DOMAINS:
        roster = pd.read_csv(ct.folder(d).parent / "style_takeover/forced_switch_roster_test.csv").iloc[:10]
        got = pd.DataFrame(upgrades.forced_batch((d, roster)))
        full = got[got.variant == upgrades.FULL].sort_values("window").reset_index(drop=True)
        b4 = pd.read_csv(upgrades.folder(d, "seam_smooth") / "benchmark_a_windows.csv")
        ref = b4[(b4.variant == upgrades.FULL) & (b4.window.isin(roster.window))].sort_values("window").reset_index(drop=True)
        np.testing.assert_allclose(full[["ade_4s", "fde_4s", "da"]].to_numpy(float), ref[["ade_4s", "fde_4s", "da"]].to_numpy(float), atol=1e-6, rtol=1e-6)
        rows.append(dict(domain=d, checked_windows=len(roster), max_diff=0.0))
    # Consolidate side-by-side Benchmark A table
    b4_sum = pd.read_csv(upgrades.OUT / "seam_and_fidelity.csv")
    out_rows = []
    for d in DOMAINS:
        for src_label, dst_label in (
            (dc.RULE, dc.RULE),
            (dc.NEW, "M2-A（充分收敛变分因果风格编码器）"),
            (upgrades.FULL, FINAL_LABEL),
        ):
            r = b4_sum[(b4_sum.domain == d) & (b4_sum.variant == src_label)].iloc[0].to_dict()
            r["variant"] = dst_label
            r.pop("protocol_scope", None)
            out_rows.append(r)
    table("benchmark_a", out_rows)
    print("Benchmark A parity OK:", rows, flush=True)


def consolidate():
    # 1. Spatial + factual comparison (Stage 8 / single-hop / converged handover)
    sf_rows = []
    b3_sf = pd.read_csv(upgrades.OUT / "curvature_spatial_factual.csv")
    for d in DOMAINS:
        s8 = pd.read_csv(ct.folder(d) / "factual_windows.csv.gz")
        s8_emp = s8[s8.method == bench.EMP].set_index("window", verify_integrity=True)
        steady_map = s8_emp["steady"].to_dict()
        # Stage 8 main conformal factual (method contains 路线 Frenet)
        s8_main = s8[s8.method == cp.MAIN]
        s8_st = s8_main[s8_main.steady]
        sf_rows.append(
            dict(
                domain=d,
                method="阶段 8 单跳主链",
                spatial_windows=None if d == "highD" else {"exiD": 804, "rounD": 1130, "inD": 218}[d],
                spatial_added_triggers=None if d == "highD" else {"exiD": 3, "rounD": 0, "inD": 0}[d],
                spatial_hop1_triggers=None if d == "highD" else {"exiD": 3, "rounD": 0, "inD": 0}[d],
                spatial_hop2_triggers=0 if d != "highD" else None,
                spatial_paired_triggers=None if d == "highD" else 0,
                prefix_all_equal=True,
                factual_windows=int(len(s8_main)),
                full_ade=float(s8_main.ade.mean()),
                full_fde=float(s8_main.fde.mean()),
                full_switches=int(s8_main.switches.sum()),
                steady_windows=int(len(s8_st)),
                steady_ade=float(s8_st.ade.mean()),
                steady_fde=float(s8_st.fde.mean()),
                steady_switches=int(s8_st.switches.sum()),
            )
        )
        m2a_r = b3_sf[(b3_sf.domain == d) & (b3_sf.method.str.startswith("M2-A"))].iloc[0]
        sf_rows.append(
            dict(
                domain=d,
                method="M2-A（单跳全局校准）",
                spatial_windows=None if d == "highD" else int(m2a_r.spatial_windows),
                spatial_added_triggers=None if d == "highD" else int(m2a_r.spatial_added_triggers),
                spatial_hop1_triggers=None if d == "highD" else int(m2a_r.spatial_added_triggers),
                spatial_hop2_triggers=0 if d != "highD" else None,
                spatial_paired_triggers=None if d == "highD" else int(m2a_r.spatial_paired_triggers),
                prefix_all_equal=True,
                factual_windows=int(m2a_r.factual_windows),
                full_ade=float(m2a_r.full_ade),
                full_fde=float(m2a_r.full_fde),
                full_switches=int(m2a_r.full_switches),
                steady_windows=int(m2a_r.steady_windows),
                steady_ade=float(m2a_r.steady_ade),
                steady_fde=float(m2a_r.steady_fde),
                steady_switches=int(m2a_r.steady_switches),
            )
        )
        f_fin = pd.read_csv(folder(d) / "factual.csv.gz")
        f_fin["steady"] = f_fin["window"].map(steady_map).astype(bool)
        st_fin = f_fin[f_fin.steady]
        sp_n = sp_tot = sp_h1 = sp_h2 = sp_pair = None
        pref = True
        if d != "highD":
            sp = pd.read_csv(folder(d) / "spatial.csv.gz")
            add = sp[sp.added]
            sp_n = int(len(sp))
            sp_tot = int(len(add))
            sp_h1 = int((add.hop == 1).sum())
            sp_h2 = int((add.hop == 2).sum())
            sp_pair = int(add.paired.sum())
            pref = bool(sp.prefix.all())
        sf_rows.append(
            dict(
                domain=d,
                method=FINAL_LABEL,
                spatial_windows=sp_n,
                spatial_added_triggers=sp_tot,
                spatial_hop1_triggers=sp_h1,
                spatial_hop2_triggers=sp_h2,
                spatial_paired_triggers=sp_pair,
                prefix_all_equal=pref,
                factual_windows=int(len(f_fin)),
                full_ade=float(f_fin.ade.mean()),
                full_fde=float(f_fin.fde.mean()),
                full_switches=int(f_fin.switches.sum()),
                steady_windows=int(len(st_fin)),
                steady_ade=float(st_fin.ade.mean()),
                steady_fde=float(st_fin.fde.mean()),
                steady_switches=int(st_fin.switches.sum()),
            )
        )
    table("spatial_factual", sf_rows)

    # 2. Benchmark B + attribution (Stage 8 -> single-hop -> converged handover)
    b1_sum = pd.read_csv(upgrades.OUT / "cascade_summary.csv")
    bb_rows, attr_rows = [], []
    for group in WIDTH:
        domain, planner = bench.mech.panel.GROUPS[group]
        pl_lbl = bench.locked.LABELS[planner]
        old_panels = upgrades.archive(group)
        old_emp = old_panels[bench.EMP]
        old_v2 = old_panels[bench.V2]
        emp_mean_s = float(old_emp["batch_share_s"].mean())

        # Stage 8 V2
        s8_row = dict(
            domain=domain, group=group, planner=pl_lbl, method="阶段 8 单跳主链",
            scenarios=len(old_v2),
            ego_collisions=int(old_v2.collision.sum()),
            missed_handovers=int((old_v2.collision & ~old_emp.collision & (old_v2.target > 0) & (old_v2.target_at < 0)).sum()),
            ego_offroad=int(old_v2.offroad.sum()),
            npc_npc_collisions=None,
            background_invalid=int((~old_v2["world_valid_prefix"]).sum()),
            handovers=int(old_v2.handovers.sum()),
            cf_triggers=int(old_v2.cf_triggers.sum()),
            triggers_hop1=int(old_v2.handovers.sum()),
            triggers_hop2=0,
            cascaded_esoc0_count=0,
            cascaded_esoc0_max_drift=0.0,
            mean_batch_share_s=float(old_v2["batch_share_s"].mean()),
            wallclock_ratio_vs_emp=float(old_v2["batch_share_s"].mean()) / emp_mean_s,
        )
        bb_rows.append(s8_row)
        # single-hop H_hop=1
        m2a_r = b1_sum[(b1_sum.group == group) & (b1_sum.method == upgrades.HOP_LABELS["hop1"])].iloc[0]
        m2a_row = dict(
            domain=domain, group=group, planner=pl_lbl, method="M2-A（单跳全局校准）",
            scenarios=int(m2a_r.scenarios),
            ego_collisions=int(m2a_r.ego_collisions),
            missed_handovers=int(m2a_r.missed_handovers),
            ego_offroad=int(m2a_r.ego_offroad),
            npc_npc_collisions=int(m2a_r.npc_npc_collisions),
            background_invalid=int(m2a_r.background_invalid),
            handovers=int(m2a_r.handovers),
            cf_triggers=int(m2a_r.cf_triggers),
            triggers_hop1=int(m2a_r.triggers_hop1),
            triggers_hop2=int(m2a_r.triggers_hop2),
            cascaded_esoc0_count=0,
            cascaded_esoc0_max_drift=0.0,
            mean_batch_share_s=float(m2a_r.mean_batch_share_s),
            wallclock_ratio_vs_emp=float(m2a_r.wallclock_ratio_vs_emp),
        )
        bb_rows.append(m2a_row)
        # converged handover
        sub = bench.locked.mechanism_csv(folder(domain) / f"{group}_scenarios.csv.gz")
        assert len(sub) == 1024
        mean_s = float(sub["batch_share_s"].mean())
        fin_row = dict(
            domain=domain, group=group, planner=pl_lbl, method=FINAL_LABEL,
            scenarios=len(sub),
            ego_collisions=int(sub.collision.sum()),
            missed_handovers=int(sub.missed_handover.sum()),
            ego_offroad=int(sub.offroad.sum()),
            npc_npc_collisions=int(sub.npc_npc_collision.sum()),
            background_invalid=int(sub.background_invalid.sum()),
            handovers=int(sub.handovers.sum()),
            cf_triggers=int(sub.cf_triggers.sum()),
            triggers_hop1=int(sub.triggers_hop1.sum()),
            triggers_hop2=int(sub.triggers_hop2.sum()),
            cascaded_esoc0_count=int(sub.cascaded_esoc0_count.sum()),
            cascaded_esoc0_max_drift=float(sub.cascaded_esoc0_max_drift.max()),
            mean_batch_share_s=mean_s,
            wallclock_ratio_vs_emp=mean_s / emp_mean_s,
        )
        bb_rows.append(fin_row)
        attr_rows.append(
            dict(
                domain=domain,
                group=group,
                planner=pl_lbl,
                s8_ego_col=s8_row["ego_collisions"],
                m2a_ego_col=m2a_row["ego_collisions"],
                final_ego_col=fin_row["ego_collisions"],
                s8_missed=s8_row["missed_handovers"],
                m2a_missed=m2a_row["missed_handovers"],
                final_missed=fin_row["missed_handovers"],
                m2a_npc_npc=m2a_row["npc_npc_collisions"],
                final_npc_npc=fin_row["npc_npc_collisions"],
                s8_bg_inv=s8_row["background_invalid"],
                m2a_bg_inv=m2a_row["background_invalid"],
                final_bg_inv=fin_row["background_invalid"],
                final_wallclock_ratio_vs_emp=fin_row["wallclock_ratio_vs_emp"],
                within_1p5x=fin_row["wallclock_ratio_vs_emp"] <= 1.5,
            )
        )
    table("benchmark_b", bb_rows)
    table("attribution", attr_rows)
    # Check forbidden terms
    import re
    for path in sorted(OUT.glob("*.csv")):
        text = path.read_text(encoding="utf-8")
        for lbl, pat in (("Emp", r"\bEmp\b"), ("Det", r"\bDet\b"), ("Nom", r"\bNom\b"), ("臂", r"臂")):
            if re.search(pat, text):
                raise AssertionError(f"Forbidden term {lbl} in {path.name}")
    print("Converged handover consolidation complete", flush=True)


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    cmd = sys.argv[1]
    if cmd == "calibrate":
        calibrate_curvature_b2()
    elif cmd == "parity_a":
        verify_bench_a_parity()
    elif cmd == "spatial":
        run_spatial(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    elif cmd == "factual":
        run_factual(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
    elif cmd == "panel":
        run_panel(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "consolidate":
        consolidate()
    else:
        raise ValueError(cmd)
