"""International four-pillar indirect verification (WOSAC, NuPlan-R, SimNet/ProSim aligned).

Pillar 1: Distributional realism (5-dim marginal JSD + WOSAC-style composite negative log-likelihood)
          on Benchmark A 4 s continuations and Benchmark B post-handover autonomous sub-segments.
Pillar 2: Ground-truth continuation synthesis summary (38,511 factual + 4x500 Benchmark A).
Pillar 3: Positive stepped Ego (slot 0) stimulus monotonicity (braking & lateral cut-in) with
          1-hop / 2-hop accounting and zero-stimulus identity verification.
Pillar 4: Zero-retrain downstream planner ranking stability (Kendall tau, Spearman rho) across
          4 world modes reusing existing results/ads/ checkpoints.
"""

import math
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, spearmanr

from ads.comparison import paired_mechanism as pm
from hierarchical_world_model.comparison import deepening_convergence as dc
from hierarchical_world_model.comparison import deepening_external as ext_study
from hierarchical_world_model.comparison import deepening_final as fin
from hierarchical_world_model.comparison import deepening_upgrades as upgrades
from hierarchical_world_model.comparison import style_benchmark_b as bench
from hierarchical_world_model.comparison import style_evaluation as pilot
from hierarchical_world_model.exid_ind import curved_world as curved
from hierarchical_world_model.rounD import world as ring
from hierarchical_world_model.src import deepening_cascade as cascade
from hierarchical_world_model.src import deepening_external_npc as ext
from hierarchical_world_model.src import frenet_conformal as fc
from hierarchical_world_model.src import style_autonomous as policy

DOMAINS = dc.DOMAINS
OUT = dc.OUT.parent / "four_pillars"
SCOPE = dc.SCOPE

MODE_REPLAY = "全程参考轨迹跟踪"
MODE_AUTO = "全程自主背景交通"
MODE_LITSIM = "类 LitSim 确定性冲突触发移交"
MODE_FINAL_H1 = "M2-Final（单跳对照 H_hop=1）"
MODE_FINAL = fin.FINAL_LABEL
CONVERGED_STYLE = "M2-A（充分收敛变分因果风格编码器）"
EXTERNAL_METHODS = (ext_study.BC_LABEL, ext_study.DIFF_LABEL)

FEATURE_NAMES = ("speed", "acceleration", "jerk", "time_headway", "inverse_ttc")
FEATURE_RANGES = ((0.0, 40.0), (-8.0, 6.0), (-20.0, 20.0), (0.0, 10.0), (0.0, 5.0))
HIST_BINS = 30
BRAKE_LEVELS = (0.0, -1.5, -3.0, -4.5, -6.0)
LAT_LEVELS = (0.0, 0.4, 0.8, 1.2, 1.6)
STIMULUS_WORLDS = (
    (MODE_REPLAY, "replay"),
    (MODE_LITSIM, "litsim"),
    (MODE_FINAL_H1, "h1"),
    (MODE_FINAL, "h2"),
)


def folder(domain):
    dest = dc.folder(domain).parent / "four_pillars"
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def table(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    dc.write_table(OUT / f"{name}.csv", rows)


def distribution_metrics(ref_feats, sim_feats, *, bins=HIST_BINS, laplace=1.0):
    """Compute per-feature base-2 JSD in [0, 1] and WOSAC-style Laplace-smoothed NLL."""
    jsds = {}
    nlls = {}
    for k, (name, (lo, hi)) in enumerate(zip(FEATURE_NAMES, FEATURE_RANGES, strict=True)):
        r = ref_feats[:, k]
        s = sim_feats[:, k]
        r = r[np.isfinite(r)]
        s = s[np.isfinite(s)]
        if len(r) < 10 or len(s) < 10:
            jsds[f"jsd_{name}"] = np.nan
            nlls[f"nll_{name}"] = np.nan
            continue
        r = np.clip(r, lo, hi)
        s = np.clip(s, lo, hi)
        hr, edges = np.histogram(r, bins=bins, range=(lo, hi))
        hs, _ = np.histogram(s, bins=edges)
        pr = (hr + laplace) / (hr.sum() + laplace * bins)
        ps = (hs + laplace) / (hs.sum() + laplace * bins)
        m = 0.5 * (pr + ps)
        # Base-2 Jensen-Shannon divergence bounded in [0, 1]
        kl_r = np.sum(pr * np.log2(pr / m))
        kl_s = np.sum(ps * np.log2(ps / m))
        jsds[f"jsd_{name}"] = float(np.clip(0.5 * (kl_r + kl_s), 0.0, 1.0))
        # WOSAC-style marginal negative log-likelihood under smoothed empirical reference
        nlls[f"nll_{name}"] = float(-np.sum(ps * np.log(pr)))
    mean_jsd = float(np.nanmean(list(jsds.values())))
    mean_nll = float(np.nanmean(list(nlls.values())))
    return dict(**jsds, mean_jsd_5d=mean_jsd, **nlls, wosac_nll_5d=mean_nll)


def rank_metrics(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return np.nan, np.nan
    x, y = x[mask], y[mask]
    if np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return (1.0, 1.0) if np.allclose(x, y) else (np.nan, np.nan)
    kt = float(kendalltau(x, y).statistic)
    sr = float(spearmanr(x, y).statistic)
    return kt, sr


# ---------------- Pillar 1: Capture Bench A 5-dim features & compute realism ----------------

def _forced_features_worker(task):
    domain, jobs, method_key = task
    straight = domain == "highD"
    captured = []
    name = "high_batch" if straight else "curved_batch"
    simulate = getattr(pilot, name)

    def ctx():
        if method_key == "rule":
            return nullcontext()
        if method_key == "converged":
            return patch.object(policy, "encoder_for", lambda d: dc.evaluation_encoder(d, dc.NEW))
        if method_key == "final":
            return patch.object(policy, "encoder_for", fin.final_encoder)
        if method_key in ("bc", "diffusion"):
            return ext.execute_external(domain, method_key, lambda d: ext_study.load_model(d, method_key))
        raise ValueError(method_key)

    variant = policy.V1 if method_key in ("rule", "bc", "diffusion") else policy.V2
    ramp_ctx = cascade.round_ramp() if (domain == "rounD" and method_key == "final") else nullcontext()
    with ctx(), ramp_ctx, patch.object(pilot, "variants", lambda _: (variant,)):
        outputs = (
            simulate(jobs, "test", variants=(variant,))
            if straight
            else simulate(jobs, "test", domain)
        )
        for batch, actual, states, *_ in outputs:
            assert actual == variant
            job = jobs.iloc[batch]
            idx = job.index_id if straight else (job.record, job.index_id)
            _, valid, _, _ = pilot.case(domain, "test", idx)
            f = ext_study.benchmark_features(states, valid, int(job.slot))
            if len(f):
                captured.append(f)
    return np.concatenate(captured, axis=0) if captured else np.empty((0, 5), dtype=np.float32)


def _capture_domain_bench_a_features(domain, workers=8, *, external_only=False):
    roster = dc.benchmark_roster(domain, dc.recording_split(domain))
    dest = folder(domain)
    gt = ext_study.benchmark_reference(domain, roster, require_cached=external_only)
    if external_only and gt.shape != (len(roster) * 100, len(FEATURE_NAMES)):
        raise ValueError(f"Unexpected Benchmark A reference shape for {domain}: {gt.shape}")

    results = {}
    for key, label in (
        ("rule", dc.RULE),
        ("converged", CONVERGED_STYLE),
        ("final", MODE_FINAL),
        ("bc", ext_study.BC_LABEL),
        ("diffusion", ext_study.DIFF_LABEL),
    ):
        path = dest / f"bench_a_{key}_features.npz"
        if external_only and label not in EXTERNAL_METHODS:
            # Frozen controls must already cover the same windows. Never regenerate them here.
            with np.load(path) as cached:
                if cached["features"].shape != gt.shape:
                    raise ValueError(f"Frozen Benchmark A sample mismatch in {path}")
            continue
        tasks = [(domain, batch, key) for batch in dc.benchmark_batches(domain, roster)]
        with ProcessPoolExecutor(workers) as pool:
            chunks = [c for c in pool.map(_forced_features_worker, tasks) if len(c)]
        arr = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 5), dtype=np.float32)
        if external_only and arr.shape != gt.shape:
            raise ValueError(f"Incomplete Benchmark A features for {domain} {key}: {arr.shape}")
        np.savez_compressed(path, features=arr)
        results[label] = arr
        print(domain, "bench_a features", key, arr.shape, flush=True)
    return gt, results


def _capture_rule_post_features(group):
    """Capture Benchmark B post-handover features for the rule-based microscopic driver baseline (256-scenario deterministic sample)."""
    cases, roster, _ = upgrades.panel_inputs(group)
    domain = bench.mech.panel.GROUPS[group][0]
    limit_n = 256
    feats = []
    with (
        upgrades.flow_decoder_graph(bench.mech.panel.joint.traffic.policy("Base").network)
        if group == "rounD"
        else nullcontext()
    ):
        for start in range(0, limit_n, upgrades.WIDTH[group]):
            items = upgrades.batch_items(cases, roster, group, start)
            outputs, _ = upgrades.panel_run(domain, items, dc.RULE)
            for _, trace, _, _ in outputs:
                s = fin.extract_post_handover_features(trace)
                if len(s):
                    feats.append(s)
    arr = np.concatenate(feats, axis=0) if feats else np.empty((0, 5), dtype=np.float32)
    np.savez_compressed(folder(domain) / f"{group}_rule_post_features.npz", features=arr)
    print(group, "rule post_features", arr.shape, flush=True)


def _pillar12_tables(*, external_only):
    # Pillar 1A: Benchmark A 4s realism
    p1a_rows = []
    references = {}
    m2c_a = pd.read_csv(ext_study.OUT / "benchmark_a.csv")
    m2a_a = None if external_only else pd.read_csv(upgrades.OUT / "seam_and_fidelity.csv")
    for d in DOMAINS:
        gt, feats_map = _capture_domain_bench_a_features(d, workers=8, external_only=external_only)
        references[d] = gt
        for label, arr in feats_map.items():
            metrics = distribution_metrics(gt, arr)
            if label == CONVERGED_STYLE:
                src_r = m2a_a[(m2a_a.domain == d) & (m2a_a.variant == dc.NEW)].iloc[0]
            else:
                src_r = m2c_a[(m2c_a.domain == d) & (m2c_a.variant == label)].iloc[0]
            col_r = float(src_r.collision_rate)
            off_r = float(src_r.offroad_rate)
            p1a_rows.append(
                dict(
                    domain=d,
                    method=label,
                    ref_samples=len(gt),
                    sim_samples=len(arr),
                    **metrics,
                    collision_rate=col_r,
                    offroad_rate=off_r,
                    wosac_composite=float(math.exp(-metrics["wosac_nll_5d"]) - 0.5 * (col_r + off_r)),
                )
            )

    # Pillar 1B: Benchmark B post-handover autonomous sub-segment realism
    p1b_rows = []
    for group in upgrades.WIDTH:
        domain, planner = bench.mech.panel.GROUPS[group]
        pl_lbl = bench.locked.LABELS[planner]
        gt = references[domain]
        sources = []
        if not external_only:
            integrated = fin.folder(domain)
            sources = [
                (dc.RULE, folder(domain) / f"{group}_rule_post_features.npz", None),
                (MODE_FINAL, integrated / f"{group}_post_features.npz", integrated / f"{group}_scenarios.csv.gz"),
            ]
        external = ext_study.folder(domain)
        sources.append(
            (ext_study.BC_LABEL, external / f"{group}_bc_post_features.npz", external / f"{group}_bc_scenarios.csv.gz")
        )
        if group in ("exiD", "rounD"):
            sources.append(
                (ext_study.DIFF_LABEL, external / f"{group}_diffusion_post_features.npz", external / f"{group}_diffusion_probe.csv.gz")
            )
        for label, fpath, spath in sources:
            if not external_only and not fpath.exists():
                continue
            with np.load(fpath) as cached:
                arr = cached["features"]
            metrics = distribution_metrics(gt, arr)
            col_r = off_r = np.nan
            if spath is not None and (external_only or spath.exists()):
                sdf = pd.read_csv(spath)
                if external_only and len(sdf) != (1024 if label == ext_study.BC_LABEL else 128):
                    raise ValueError(f"Unexpected Benchmark B scenario count in {spath}")
                col_r = float(sdf.collision.mean())
                off_r = float(sdf.offroad.mean())
            p1b_rows.append(
                dict(
                    domain=domain,
                    group=group,
                    planner=pl_lbl,
                    method=label,
                    ref_samples=len(gt),
                    sim_samples=len(arr),
                    **metrics,
                    scenario_collision_rate=col_r,
                    scenario_offroad_rate=off_r,
                )
            )

    # Pillar 2: Consolidated continuation summary (38,511 factual + 4x500 Benchmark A)
    p2_rows = []
    sf = None if external_only else pd.read_csv(fin.OUT / "spatial_factual.csv")
    ba_m2a = None if external_only else pd.read_csv(dc.OUT / "style_benchmark_a_comparison.csv")
    for d in DOMAINS:
        for lbl, df, vcol in (
            (dc.RULE, m2c_a, dc.RULE),
            (ext_study.BC_LABEL, m2c_a, ext_study.BC_LABEL),
            (ext_study.DIFF_LABEL, m2c_a, ext_study.DIFF_LABEL),
            ("阶段 8", ba_m2a, dc.OLD),
            ("M2-A（保留门控）", ba_m2a, dc.NEW),
            (dc.NO_GATE, ba_m2a, dc.NO_GATE),
            (MODE_FINAL, m2c_a, MODE_FINAL),
        ):
            if external_only and lbl not in EXTERNAL_METHODS:
                continue
            r = df[(df.domain == d) & (df.variant == vcol)].iloc[0]
            f_row = None
            if lbl in ("阶段 8", MODE_FINAL):
                key = "阶段 8 单跳主链" if lbl == "阶段 8" else MODE_FINAL
                f_row = sf[(sf.domain == d) & (sf.method == key)].iloc[0]
            elif lbl == "M2-A（保留门控）":
                f_row = sf[(sf.domain == d) & (sf.method.str.startswith("M2-A"))].iloc[0]
            p2_rows.append(
                dict(
                    domain=d,
                    method=lbl,
                    bench_a_ade_2s=float(r.ade_2s),
                    bench_a_fde_2s=float(r.fde_2s),
                    bench_a_ade_4s=float(r.ade_4s),
                    bench_a_fde_4s=float(r.fde_4s),
                    bench_a_yield_acc=float(r.yield_order_acc),
                    bench_a_collision_rate=float(r.collision_rate),
                    bench_a_offroad_rate=float(r.offroad_rate),
                    factual_full_ade=float(f_row.full_ade) if f_row is not None else np.nan,
                    factual_steady_ade=float(f_row.steady_ade) if f_row is not None else np.nan,
                    factual_switches=int(f_row.full_switches) if f_row is not None else np.nan,
                )
            )
    return {
        "pillar1_benchmark_a_realism": p1a_rows,
        "pillar1_post_handover_realism": p1b_rows,
        "pillar2_continuation_summary": p2_rows,
    }


def run_pillar1_and_2():
    for name, rows in _pillar12_tables(external_only=False).items():
        table(name, rows)
    print("PILLAR 1 & 2 COMPLETE", flush=True)


def _replace_external_rows(path, rows):
    # Keep original decimal strings and blank cells of every frozen row.
    original = pd.read_csv(path, dtype=str, keep_default_na=False)
    updates = pd.DataFrame(rows).assign(protocol_scope=SCOPE).fillna("").astype(str)
    keys = [key for key in ("domain", "group", "planner", "method") if key in original]
    original = original.set_index(keys, verify_integrity=True)
    updates = updates.set_index(keys, verify_integrity=True)
    mask = original.index.get_level_values("method").isin(EXTERNAL_METHODS)
    if not updates.index.sort_values().equals(original.index[mask].sort_values()):
        raise ValueError(f"External method keys changed in {path}")
    if not updates.columns.equals(original.columns):
        raise ValueError(f"Unexpected columns in {path}")
    result = original.copy()
    result.loc[updates.index] = updates
    if not result.index.equals(original.index) or not result[~mask].equals(original[~mask]):
        raise ValueError(f"Frozen rows or roster changed in {path}")
    return result.reset_index()


def refresh_external_p12():
    """Recompute only the two learned external baselines, validating all tables before writing."""
    pending = {}
    for name, rows in _pillar12_tables(external_only=True).items():
        path = OUT / f"{name}.csv"
        pending[path] = _replace_external_rows(path, rows)
    for path, frame in pending.items():
        frame.to_csv(path, index=False)
        print("Refreshed", path.name, len(frame), "rows total", flush=True)


# ---------------- Pillar 3: Stepped Positive Ego-Stimulus Monotonicity ----------------

def _ego_stimulus_cmd(domain, world_or_state, frame, anchor, stim_type, level, sign=1.0):
    """Physical Ego (slot 0) command for braking or smooth cosine lateral cut-in over 30 ticks."""
    rel = frame - anchor
    if rel < 0 or rel >= 30:
        return None
    if stim_type == "brake":
        return float(level), 0.0
    # Smooth cosine-ramp lateral velocity pulse over 1.2 s (30 ticks) whose integral equals level (m)
    # d(t) = sign * level * 0.5 * (1 - cos(pi * t / T))
    # dd(t) = sign * level * (pi / (2T)) * sin(pi * t / T)
    # ddd(t) = sign * level * (pi^2 / (2T^2)) * cos(pi * t / T)
    T = 30 * fc.DT
    t = (rel + 0.5) * fc.DT
    d_acc = sign * float(level) * (math.pi ** 2 / (2.0 * T * T)) * math.cos(math.pi * t / T)
    return 0.0, d_acc


def _run_pillar3_curved(domain, n_cases=64):
    """Stepped Ego braking/cut-in sweep on exiD/inD/rounD (64 deterministic Test scenarios)."""
    group = domain
    cases, roster, _ = upgrades.panel_inputs(group)
    items = [upgrades.batch_items(cases, roster, group, idx)[0] for idx in range(n_cases)]
    rows = []
    anchor = 40
    for stim_type, levels in (("brake", BRAKE_LEVELS), ("lateral_cutin", LAT_LEVELS)):
        for level in levels:
            for mode_lbl, mode_key in STIMULUS_WORLDS:
                hop1_hits = hop2_hits = yield_ok = ghost_col = 0
                decel_list, clear_list = [], []
                fac_mode = "R" if mode_key == "replay" else ("Det" if mode_key == "litsim" else "Emp")
                threshold = pm.panel.threshold
                if mode_key in ("h1", "h2"):
                    hop_lim = 1 if mode_key == "h1" else 2
                    gate_ctx = fin.dual_gate(domain, fin.final_config(domain), hop_lim, fin.final_quantiles(domain))
                    enc_ctx = patch.object(policy, "encoder_for", fin.final_encoder)
                    exec_ctx = cascade.round_ramp() if domain == "rounD" else nullcontext()
                    pol_ctx = policy.execute(domain, policy.V2)
                else:
                    gate_ctx = nullcontext()
                    enc_ctx = nullcontext()
                    exec_ctx = nullcontext()
                    pol_ctx = nullcontext()
                with gate_ctx, enc_ctx, exec_ctx, pol_ctx:
                    for item in items:
                        scene, ref = item[1], item[2]
                        world = pm.panel.joint.traffic.curved(
                            fac_mode,
                            threshold,
                            scene,
                            ref,
                            pm.panel.assets,
                            roundabout=(domain == "rounD"),
                        )
                        ctrl = world.assets.control if domain == "rounD" else world.control
                        tracker = ring.track_reference if domain == "rounD" else curved.track_reference
                        t_end = world.trace.shape[0] - 1
                        sign = 1.0
                        if stim_type == "lateral_cutin" and level != 0.0:
                            a_idx = min(anchor, t_end)
                            present_npc = np.flatnonzero(world.present[a_idx, 1:]) + 1
                            if len(present_npc):
                                ego_p = world.trace[a_idx, 0, :3]
                                diffs = world.trace[a_idx, present_npc, :2] - ego_p[:2]
                                nearest = present_npc[np.argmin(np.linalg.norm(diffs, axis=1))]
                                dxy = world.trace[a_idx, nearest, :2] - ego_p[:2]
                                lat = -np.sin(ego_p[2]) * dxy[0] + np.cos(ego_p[2]) * dxy[1]
                                sign = 1.0 if lat >= 0.0 else -1.0
                        for f in range(t_end):
                            if not world.present[f, 0]:
                                break
                            stim = None if level == 0.0 else _ego_stimulus_cmd(domain, world.trace[f, 0], f, anchor, stim_type, level, sign)
                            if stim is None:
                                world.step(None, external=True)
                            else:
                                acc_cmd, steer_cmd = tracker(world.vehicles[0], world.references[0], f, ctrl)
                                v_cur = float(world.trace[f, 0, 3])
                                a_s, d_acc = stim
                                if stim_type == "brake":
                                    acc_cmd = float(np.clip(a_s, max(-ctrl.brake_limit, -v_cur / fc.DT), ctrl.accel_limit))
                                else:
                                    v_eff = max(v_cur, 2.0)
                                    yaw = float(np.clip(d_acc / v_eff, -0.8, 0.8))
                                    L = float(world.size[0, 0])
                                    sine = np.clip(yaw * L / (2.0 * v_eff), -0.85, 0.85)
                                    steer_cmd = float(np.clip(np.arctan(2.0 * np.tan(np.arcsin(sine))), -ctrl.steering_limit, ctrl.steering_limit))
                                world.step((acc_cmd, steer_cmd), external=True)
                            if not world.present[f + 1, 0]:
                                break
                        # Collect metrics
                        if mode_key == "replay":
                            has_h1 = has_h2 = False
                        elif mode_key == "litsim":
                            has_h1 = bool(world.switched[1:].any())
                            has_h2 = False
                        else:
                            takeovers = getattr(world, "takeovers", [])
                            has_h1 = any(e.get("hop", 1) == 1 for e in takeovers)
                            has_h2 = any(e.get("hop", 1) >= 2 for e in takeovers)
                        hop1_hits += int(has_h1)
                        hop2_hits += int(has_h2)
                        ego_cols = [j for i, j in world.collision_pairs if i == 0] + [i for i, j in world.collision_pairs if j == 0]
                        ghost = any(not world.switched[j] for j in ego_cols)
                        ghost_col += int(ghost)
                        min_c = np.inf
                        max_dec = 0.0
                        end_f = min(world.frame + 1, world.trace.shape[0])
                        for f in range(anchor, end_f):
                            if not world.present[f, 0]:
                                continue
                            npcs = np.flatnonzero(world.present[f, 1:]) + 1
                            if len(npcs):
                                d_xy = np.linalg.norm(world.trace[f, npcs, :2] - world.trace[f, 0, :2], axis=1) - 0.5 * (world.size[0, 0] + world.size[npcs, 0])
                                min_c = min(min_c, float(d_xy.min()))
                        for j in np.flatnonzero(world.switched[1:]) + 1:
                            if end_f > anchor:
                                vis = world.present[anchor:end_f, j]
                                if vis.sum() >= 3:
                                    sp = world.trace[anchor:end_f, j, 3][vis]
                                    dec = float(np.min(np.diff(sp) / fc.DT))
                                    max_dec = max(max_dec, -dec)
                        decel_list.append(max_dec)
                        clear_list.append(min_c if np.isfinite(min_c) else 30.0)
                        yield_ok += int(not ego_cols and (min_c > 0.05 if np.isfinite(min_c) else True))
                n = len(items)
                rows.append(
                    dict(
                        domain=domain,
                        stimulus_type=stim_type,
                        level=float(level),
                        mode=mode_lbl,
                        scenarios=n,
                        handover_rate_hop1=hop1_hits / n,
                        handover_rate_hop2=hop2_hits / n,
                        mean_max_decel_mps2=float(np.mean(decel_list)),
                        yield_completion_rate=yield_ok / n,
                        min_clearance_m=float(np.mean(clear_list)),
                        ghost_collision_rate=ghost_col / n,
                    )
                )
    return rows


def _run_pillar3_highd(n_cases=64):
    """Stepped Ego braking/cut-in sweep on highD (64 deterministic Test scenarios)."""
    group = "carl"
    cases, roster, _ = upgrades.panel_inputs(group)
    items = [upgrades.batch_items(cases, roster, group, i)[0] for i in range(n_cases)]
    high = pm.panel.joint.high
    threshold = pm.panel.threshold
    rows = []
    anchor = 40
    for stim_type, levels in (("brake", BRAKE_LEVELS), ("lateral_cutin", LAT_LEVELS)):
        for level in levels:
            for mode_lbl, mode_key in STIMULUS_WORLDS:
                hop1_hits = hop2_hits = yield_ok = ghost_col = 0
                decel_list, clear_list = [], []
                if mode_key in ("h1", "h2"):
                    hop_lim = 1 if mode_key == "h1" else 2
                    gate_ctx = fin.dual_gate("highD", fin.final_config("highD"), hop_lim, fin.final_quantiles("highD"))
                    exec_ctx = patch.object(policy, "encoder_for", fin.final_encoder)
                    pol_ctx = policy.execute("highD", policy.V2)
                else:
                    gate_ctx = nullcontext()
                    exec_ctx = nullcontext()
                    pol_ctx = nullcontext()
                fac_mode = "R" if mode_key == "replay" else ("Det" if mode_key == "litsim" else "Emp")
                factory = high.Factory(fac_mode, threshold)

                with gate_ctx, exec_ctx, pol_ctx:
                    for it in items:
                        env = high.s.PolicyEnvironment("carl", [it], factory, purpose=high.PURPOSE, random_events=False)
                        env.reset()
                        w = env.world
                        t_end = min(w.reference.shape[1] - 1, w.policy_response_innovations.shape[1])
                        sign = 1.0
                        if stim_type == "lateral_cutin" and level != 0.0:
                            c_np = w.states[0].cpu().numpy()
                            v_np = w.valid[0].cpu().numpy()
                            npcs = np.flatnonzero(v_np[1:]) + 1
                            if len(npcs):
                                j = npcs[np.argmin(np.linalg.norm(c_np[npcs, :2] - c_np[0, :2], axis=1))]
                                sign = 1.0 if c_np[j, 1] >= c_np[0, 1] else -1.0
                        min_c = np.inf
                        max_dec = 0.0
                        hit_any = False
                        ghost = False
                        any_owned = False
                        prev_npc_spd = None
                        for f in range(t_end):
                            cur_spd = float(w.states[0, 0, 2:4].norm())
                            stim = None if level == 0.0 else _ego_stimulus_cmd("highD", None, f, anchor, stim_type, level, sign)
                            if stim is None:
                                acc, yaw = 0.0, 0.0
                            else:
                                a_s, d_acc = stim
                                if stim_type == "brake":
                                    acc = float(np.clip(a_s, max(-6.0, -cur_spd / fc.DT), 4.0))
                                    yaw = 0.0
                                else:
                                    acc = 0.0
                                    yaw = float(np.clip(d_acc / max(cur_spd, 2.0), -0.5, 0.5))
                            ego_act = torch.tensor([[acc, yaw]], dtype=w.states.dtype, device=w.states.device)
                            step_out = w.advance_response(ego_act)
                            c_np = w.states[0].cpu().numpy()
                            v_np = w.valid[0].cpu().numpy()
                            cur_npc_spd = np.hypot(c_np[1:, 2], c_np[1:, 3])
                            cp_mat = step_out["collision_pairs"][0].cpu().numpy()
                            owned_raw = step_out["takeover_owned"]
                            owned_now = (
                                owned_raw[0].cpu().numpy().astype(bool)
                                if owned_raw is not None
                                else np.zeros(cp_mat.shape[0] - 1, dtype=bool)
                            )
                            if owned_now.any():
                                any_owned = True
                            ego_hit_cols = np.flatnonzero(cp_mat[0, 1:])
                            if len(ego_hit_cols):
                                hit_any = True
                                if any(not owned_now[k_npc] for k_npc in ego_hit_cols):
                                    ghost = True
                            off_now = bool(step_out["offroad"][0, 0].item())
                            if f >= anchor and v_np[0]:
                                npcs = np.flatnonzero(v_np[1:]) + 1
                                if len(npcs):
                                    d_xy = np.linalg.norm(c_np[npcs, :2] - c_np[0, :2], axis=1) - 4.5
                                    min_c = min(min_c, float(d_xy.min()))
                                if prev_npc_spd is not None and owned_now.any():
                                    sw = owned_now & v_np[1:]
                                    if sw.any():
                                        dec_now = float(np.max((prev_npc_spd[sw] - cur_npc_spd[sw]) / fc.DT))
                                        max_dec = max(max_dec, dec_now)
                            prev_npc_spd = cur_npc_spd
                            if hit_any or off_now:
                                break
                        if mode_key == "litsim":
                            hop1_hits += int(any_owned)
                        elif mode_key in ("h1", "h2"):
                            evs = getattr(w.controller, "events", []) if w.controller is not None else []
                            hop1_hits += int(any(e["hop"] == 1 for e in evs))
                            hop2_hits += int(any(e["hop"] >= 2 for e in evs))
                        decel_list.append(max_dec)
                        clear_list.append(min_c if np.isfinite(min_c) else 30.0)
                        yield_ok += int(not hit_any and (min_c > 0.05 if np.isfinite(min_c) else True))
                        ghost_col += int(ghost)
                n = len(items)
                rows.append(
                    dict(
                        domain="highD",
                        stimulus_type=stim_type,
                        level=float(level),
                        mode=mode_lbl,
                        scenarios=n,
                        handover_rate_hop1=hop1_hits / n,
                        handover_rate_hop2=hop2_hits / n,
                        mean_max_decel_mps2=float(np.mean(decel_list)),
                        yield_completion_rate=yield_ok / n,
                        min_clearance_m=float(np.mean(clear_list)),
                        ghost_collision_rate=ghost_col / n,
                    )
                )
    return rows


def consolidate_pillar3():
    frames = [pd.read_csv(folder(d) / "pillar3_stepped.csv") for d in DOMAINS]
    df = pd.concat(frames, ignore_index=True)
    table("pillar3_stepped_monotonicity", df.drop(columns=["protocol_scope"]).to_dict("records"))
    sum_rows = []
    for (d, stype, mode), sub in df.groupby(["domain", "stimulus_type", "mode"], sort=False):
        sub = sub.assign(mag=sub.level.abs()).sort_values("mag")
        _, rho_h1 = rank_metrics(sub.mag, sub.handover_rate_hop1)
        _, rho_h2 = rank_metrics(sub.mag, sub.handover_rate_hop2)
        _, rho_cl = rank_metrics(sub.mag, sub.min_clearance_m)
        zero = sub[sub.mag == 0.0].iloc[0]
        sum_rows.append(
            dict(
                domain=d,
                stimulus_type=stype,
                mode=mode,
                zero_stim_hop1_rate=float(zero.handover_rate_hop1),
                zero_stim_hop2_rate=float(zero.handover_rate_hop2),
                max_stim_hop1_rate=float(sub.iloc[-1].handover_rate_hop1),
                max_stim_hop2_rate=float(sub.iloc[-1].handover_rate_hop2),
                spearman_rho_hop1=rho_h1,
                spearman_rho_hop2=rho_h2,
                spearman_rho_clearance=rho_cl,
                mean_ghost_collision_rate=float(sub.ghost_collision_rate.mean()),
            )
        )
    table("pillar3_monotonicity_summary", sum_rows)
    print("PILLAR 3 COMPLETE", flush=True)


def run_pillar3(domain=None, n_cases=64):
    targets = (domain,) if domain else DOMAINS
    for d in targets:
        rows = _run_pillar3_highd(n_cases) if d == "highD" else _run_pillar3_curved(d, n_cases)
        dc.write_table(folder(d) / "pillar3_stepped.csv", rows)
        print("PILLAR 3 DOMAIN DONE", d, len(rows), flush=True)
    if domain is None:
        consolidate_pillar3()


# ---------------- Pillar 4: Zero-Retrain Multi-Checkpoint Ranking Stability ----------------

EXID_CHECKPOINTS = (
    ("base", "results/ads/exiD/carl/base_adaptation/base.pth"),
    ("Natural-Keep-Only", "results/ads/exiD/carl/repair/Natural-Keep-Only/weights.pth"),
    ("Pure-Weight Tail-Repaired", "results/ads/exiD/carl/repair/Pure-Weight Tail-Repaired/weights.pth"),
    ("imitation/Action-Only", "results/ads/exiD/carl/imitation/Action-Only/weights.pth"),
    ("imitation/Full", "results/ads/exiD/carl/imitation/Full/weights.pth"),
    ("imitation/Raw-Tail-BC", "results/ads/exiD/carl/imitation/Raw-Tail-BC/weights.pth"),
)

IND_CHECKPOINTS = (
    ("base", "results/ads/inD/vector_planner/base_adaptation/candidate.pth"),
    ("Natural-Keep-400", "results/ads/inD/vector_planner/repair/20260926/Natural-Keep-Only/weights_400.pth"),
    ("Natural-Keep-800", "results/ads/inD/vector_planner/repair/20260926/Natural-Keep-Only/weights_800.pth"),
    ("Tail-Repaired-400", "results/ads/inD/vector_planner/repair/20260926/Pure-Weight Tail-Repaired/weights_400.pth"),
    ("Tail-Repaired-800", "results/ads/inD/vector_planner/repair/20260926/Pure-Weight Tail-Repaired/weights_800.pth"),
)

ROUND_CHECKPOINTS = (
    ("Official", "Official"),
    ("Natural-Keep-Only", "Natural-Keep-Only"),
    ("Tail-Repaired", "Tail-Repaired"),
)

HIGHD_DP_CHECKPOINTS = (
    ("Base", "official"),
    ("conservative", "conservative"),
    ("early", "early"),
    ("recent", "recent"),
    ("Continuation B", "B"),
)

PLANNER_CHECKPOINTS = {
    "diffusion_planner": HIGHD_DP_CHECKPOINTS,
    "exiD": EXID_CHECKPOINTS,
    "rounD": ROUND_CHECKPOINTS,
    "inD": IND_CHECKPOINTS,
}
RANKING_WORLDS = {
    MODE_REPLAY: "R",
    MODE_AUTO: "A",
    MODE_LITSIM: "Det",
    MODE_FINAL: "Final",
}


def _load_p4_policy(group, key):
    if group == "diffusion_planner":
        high = pm.panel.joint.high
        if key == "B":
            from ads.comparison.highD import continuation_modes as cont
            return cont.student()
        return high.policy("diffusion_planner", key, "cuda")
    if group == "exiD":
        return pm.panel.joint.lane.original.CaRLLanelet("cuda", checkpoint=Path(key))
    if group == "inD":
        return pm.panel.joint.lane.original.conditional.load_policy("cuda", Path(key))
    if group == "rounD":
        return pm.panel.joint.traffic.repair.load_policy(key, "cuda")
    raise ValueError(group)


def _p4_rollout_group(group, n_scenarios=256, ckpt_slice=None):
    domain, planner = bench.mech.panel.GROUPS[group]
    pl_lbl = bench.locked.LABELS[planner]
    cases, roster, _ = upgrades.panel_inputs(group)
    keys = list(cases)[:n_scenarios]
    all_ckpts = PLANNER_CHECKPOINTS[group]
    if ckpt_slice is not None:
        idxs = [int(x) for x in ckpt_slice.split(",") if x.strip() != ""]
        ckpts = tuple(all_ckpts[i] for i in idxs)
        out_name = f"{group}_pillar4_shard_{ckpt_slice.replace(',', '_')}.csv"
    else:
        ckpts = all_ckpts
        out_name = f"{group}_pillar4.csv"
    threshold = pm.panel.threshold
    rows = []
    for ck_name, ck_key in ckpts:
        agent = _load_p4_policy(group, ck_key)
        for mode_lbl, mode_key in RANKING_WORLDS.items():
            t0 = perf_counter()
            viol = col = off = bg_inv = npc_col = handovers = 0
            prog = 0.0
            if group == "diffusion_planner":
                high = pm.panel.joint.high
                fac = high.Factory("Emp" if mode_key == "Final" else mode_key, threshold)
                g_ctx = fin.dual_gate("highD", fin.final_config("highD"), 2, fin.final_quantiles("highD")) if mode_key == "Final" else nullcontext()
                e_ctx = patch.object(policy, "encoder_for", fin.final_encoder) if mode_key == "Final" else nullcontext()
                p_ctx = policy.execute("highD", policy.V2) if mode_key == "Final" else nullcontext()
                with g_ctx, e_ctx, p_ctx:
                    for start in range(0, n_scenarios, 16):
                        b_keys = keys[start : start + 16]
                        items = [pm.load(domain, cases[k], roster.at[k, "root"]) for k in b_keys]
                        for ep in high.evaluate(items, "diffusion_planner", agent, fac):
                            diags = ep.environment.physics_diagnostics
                            c = bool(ep.info["collision"])
                            o = bool(ep.info["offroad"])
                            viol += int(c or o)
                            col += int(c)
                            off += int(o)
                            bg_inv += int(any(d["collision_pairs"][1:, 1:].any() or d["offroad"][1:].any() for d in diags))
                            npc_col += int(any(bool(d["collision_pairs"][1:, 1:].any()) for d in diags))
                            prog += float(ep.info["progress_m"])
                            handovers += int(
                                sum(
                                    int(d["takeover_started"].reshape(-1).sum())
                                    for d in diags
                                    if d.get("takeover_started") is not None
                                )
                            )
            elif group == "rounD":
                traffic = pm.panel.joint.traffic
                g_ctx = fin.dual_gate("rounD", fin.final_config("rounD"), 2, fin.final_quantiles("rounD")) if mode_key == "Final" else nullcontext()
                e_ctx = patch.object(policy, "encoder_for", fin.final_encoder) if mode_key == "Final" else nullcontext()
                r_ctx = cascade.round_ramp() if mode_key == "Final" else nullcontext()
                p_ctx = policy.execute("rounD", policy.V2) if mode_key == "Final" else nullcontext()
                m_ctx = pm.panel.monitor("Emp" if mode_key == "Final" else mode_key, threshold)
                graph_ctx = upgrades.flow_decoder_graph(agent.network) if hasattr(agent, "network") else nullcontext()
                with (
                    graph_ctx,
                    m_ctx, g_ctx, e_ctx, r_ctx, p_ctx,
                ):
                    for k in keys:
                        it = pm.load(domain, cases[k], roster.at[k, "root"])
                        world = traffic.initial.run_ads([it], agent)[0]
                        r = traffic.evaluate(it, world, False)
                        viol += int(r["violation"])
                        col += int(r["collision"])
                        off += int(r["offroad"])
                        bg_inv += int(not r["world_valid_prefix"])
                        npc_col += int(any(i > 0 and j > 0 for i, j in world.collision_pairs))
                        prog += float(r["progress_m"])
                        handovers += int(world.switched[1:].sum())
            else:
                lane = pm.panel.joint.lane
                g_ctx = fin.dual_gate(domain, fin.final_config(domain), 2, fin.final_quantiles(domain)) if mode_key == "Final" else nullcontext()
                e_ctx = patch.object(policy, "encoder_for", fin.final_encoder) if mode_key == "Final" else nullcontext()
                p_ctx = policy.execute(domain, policy.V2) if mode_key == "Final" else nullcontext()
                m_ctx = lane.lane_mode("Emp" if mode_key == "Final" else mode_key, threshold, lane.native, lane.hw, lane.lw, lane.vector)
                with m_ctx, g_ctx, e_ctx, p_ctx:
                    for k in keys:
                        it = pm.load(domain, cases[k], roster.at[k, "root"])
                        world = lane.execute(domain, it, pm.panel.assets, agent)
                        r = lane.original.assess_final_world(it[0], world, domain)
                        viol += int(r["violation"])
                        col += int(r["collision"])
                        off += int(r["offroad"])
                        bg_inv += int(not r["world_valid_prefix"])
                        npc_col += int(any(i > 0 and j > 0 for i, j in world.collision_pairs))
                        prog += float(r["progress_m"])
                        handovers += int(world.switched[1:].sum())
            dt_s = perf_counter() - t0
            rows.append(
                dict(
                    domain=domain,
                    group=group,
                    planner=pl_lbl,
                    checkpoint=ck_name,
                    world_mode=mode_lbl,
                    scenarios=n_scenarios,
                    violation_rate=viol / n_scenarios,
                    collision_rate=col / n_scenarios,
                    offroad_rate=off / n_scenarios,
                    collisions=col,
                    offroad=off,
                    violations=viol,
                    mean_progress_m=prog / n_scenarios,
                    npc_npc_collisions=npc_col,
                    background_invalid=bg_inv,
                    handovers=handovers,
                    elapsed_s=dt_s,
                )
            )
            print(group, ck_name, mode_lbl, f"viol={viol} col={col} off={off} npc={npc_col} t={dt_s:.1f}s", flush=True)
        del agent
        torch.cuda.empty_cache()
    dc.write_table(folder(domain) / out_name, rows)
    return rows


def consolidate_pillar4():
    frames = []
    for group, checkpoints in PLANNER_CHECKPOINTS.items():
        domain = bench.mech.panel.GROUPS[group][0]
        dest = folder(domain)
        merged_path = dest / f"{group}_pillar4.csv"
        shards = sorted(dest.glob(f"{group}_pillar4_shard_*.csv"))
        # 复算时保留进度和耗时的完整精度，避免重复读写改变末位。
        paths = shards or [merged_path]
        df_g = pd.concat(
            [pd.read_csv(path, float_precision="round_trip") for path in paths], ignore_index=True
        )
        pairs = pd.MultiIndex.from_frame(df_g[["checkpoint", "world_mode"]])
        if pairs.has_duplicates:
            raise ValueError(f"Duplicate Pillar 4 rows for {group}: {pairs[pairs.duplicated()].tolist()}")
        expected = {(key, mode) for key, _ in checkpoints for mode in RANKING_WORLDS}
        if set(pairs) != expected:
            raise ValueError(f"{group} 检查点与交通世界组合不符，差异为 {expected ^ set(pairs)}")
        if shards:
            dc.write_table(merged_path, df_g)
        frames.append(df_g)
    all_df = pd.concat(frames, ignore_index=True)
    table("pillar4_planner_outcomes", all_df)

    rk_rows = []
    for (domain, group, planner), sub in all_df.groupby(["domain", "group", "planner"], sort=False):
        piv_v = sub.pivot(index="checkpoint", columns="world_mode", values="violation_rate")
        piv_c = sub.pivot(index="checkpoint", columns="world_mode", values="collision_rate")
        for m1, m2 in combinations(RANKING_WORLDS, 2):
            kt_v, sr_v = rank_metrics(piv_v[m1], piv_v[m2])
            kt_c, sr_c = rank_metrics(piv_c[m1], piv_c[m2])
            rk_rows.append(
                dict(
                    domain=domain,
                    group=group,
                    planner=planner,
                    mode_a=m1,
                    mode_b=m2,
                    checkpoints=len(piv_v),
                    kendall_tau_violation=kt_v,
                    spearman_rho_violation=sr_v,
                    kendall_tau_collision=kt_c,
                    spearman_rho_collision=sr_c,
                )
            )
    table("pillar4_ranking_consistency", rk_rows)
    print("PILLAR 4 CONSOLIDATION COMPLETE", flush=True)


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    cmd = sys.argv[1]
    if cmd == "rule_post":
        if len(sys.argv) != 3:
            raise SystemExit("用法: rule_post <group>")
        _capture_rule_post_features(sys.argv[2])
    elif cmd == "pillar12":
        run_pillar1_and_2()
    elif cmd == "refresh_external_p12":
        refresh_external_p12()
    elif cmd == "pillar3":
        run_pillar3(sys.argv[2] if len(sys.argv) > 2 else None, int(sys.argv[3]) if len(sys.argv) > 3 else 64)
    elif cmd == "consolidate_p3":
        consolidate_pillar3()
    elif cmd == "pillar4":
        _p4_rollout_group(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 256,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )
    elif cmd == "consolidate_p4":
        consolidate_pillar4()
    else:
        raise ValueError(cmd)
