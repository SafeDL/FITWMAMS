"""Pure data-driven external NPC training, Benchmark A (4x500), Benchmark B BC-NPC (5x1024), and Diffusion-NPC probe."""

import math
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from hierarchical_world_model.comparison import deepening_convergence as dc
from hierarchical_world_model.comparison import deepening_final as fin
from hierarchical_world_model.comparison import deepening_upgrades as upgrades
from hierarchical_world_model.comparison import style_benchmark_b as bench
from hierarchical_world_model.comparison import style_evaluation as pilot
from hierarchical_world_model.comparison import style_train as st
from hierarchical_world_model.src import deepening_external_npc as ext
from hierarchical_world_model.src import style_autonomous as policy
from process_dataset.shared.recording_split import SEED

DOMAINS = dc.DOMAINS
OUT = dc.OUT.parent / "external_npc"
BC_LABEL = "BC-NPC（抗漂移闭环行为克隆）"
DIFF_LABEL = "Diffusion-NPC（严格因果局部滚动扩散）"


def folder(domain):
    dest = dc.folder(domain).parent / "external_npc"
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def table(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    dc.write_table(OUT / f"{name}.csv", rows)


def _augment_bc_inputs(history, ctx):
    """DART-style Gaussian state perturbation on velocity/gap to curb covariate shift."""
    h = history.clone()
    valid = h[..., 4:5] > 0.5
    h[..., :2].add_(0.10 * torch.randn_like(h[..., :2]) * valid)
    c = ctx.clone()
    c[:, 1].add_(0.02 * torch.randn_like(c[:, 1]))  # v/35
    c[:, 2].add_(0.04 * torch.randn_like(c[:, 2]))  # vd/4
    c[:, 3] = (c[:, 3] + 0.05 * torch.randn_like(c[:, 3])).clamp_min(0.0)
    c[:, 6].add_(0.04 * torch.randn_like(c[:, 6]))
    c[:, 9].add_(0.03 * torch.randn_like(c[:, 9])).clamp_(-1.0, 1.0)
    return h, c


def _highd_offset(log, slot, geometry):
    position = log[49, slot, :2]
    return position[1] - geometry.center_y(geometry.nearest_lane(position))


def _highd_geometry(split, data):
    """Replay frozen window selection and audit every sample before joining on row order."""
    points = st.points
    config = points.b.load_yaml(points.b.PROJECT_ROOT / "hierarchical_world_model/config.yaml")
    source = points.bridge.prepare_experiment_data(config, points.bridge.ROOT)
    arrays = source.bundle.arrays
    for key, rows, cap in (
        ("train", source.train_rows, st.WINDOW_CAP),
        ("val", source.validation_rows, 12000),
    ):
        records = split[key]
        quota = cap // len(records)
        groups = np.array([int(k.split("_")[1]) for k in arrays["sequence_id"][rows]])
        assert set(groups) == set(records)
        samples = data[key]
        labels = samples[-1]
        geometry_rows = []
        for record in records:
            rng = np.random.default_rng([SEED, record])
            seen = set()
            for index in rng.permutation(rows[groups == record]):
                log = points.control.straight(arrays["agent_states"][index, 24:174])
                valid = arrays["agent_valid"][index, 24:174]
                size = arrays["vehicle_dimensions"][index]
                geometry = st.SceneGeometry.from_map_polylines(
                    arrays["map_polylines"][index], arrays["map_polyline_valid"][index]
                )
                low, high = geometry.lateral_bounds
                for slot in rng.permutation(np.flatnonzero(valid.all(0))):
                    identity = tuple(log[:, slot, j].astype("f4").tobytes() for j in (3, 2))
                    if key == "train":
                        identity = (record, *identity)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    y = log[49, slot, 1]
                    half = size[slot, 1] / 2.0
                    i = len(geometry_rows)
                    geometry_rows.append((_highd_offset(log, slot, geometry), low + half - y, high - half - y))

                    # Recover the frozen label origin solely to reproduce and check supervision.
                    # It never enters geometry_rows, even for vehicles changing lanes.
                    origin = low + half - labels[i, 0, 13]
                    center = geometry.center_y(geometry.nearest_lane([log[49, slot, 0], origin]))
                    check = st.example(
                        log, valid, size, None, slot, st.posted_limit(record), center,
                        low + half - center, high - half - center, "highD",
                    )
                    for expected, actual in zip(samples, check, strict=True):
                        assert np.array_equal(expected[i], actual), (key, record, index, slot, i)
                    if len(seen) >= quota:
                        break
                if len(seen) >= quota:
                    break
            assert len(seen) == data[key + "_counts"][record]
        geometry_rows = np.asarray(geometry_rows, dtype=np.float32)
        assert all(len(x) == len(geometry_rows) for x in samples)
        np.testing.assert_allclose(
            geometry_rows[:, 1:], labels[:, 0, 13:15] - labels[:, 0, 12:13], atol=1e-5, rtol=0,
        )
        data[key + "_geometry"] = geometry_rows
        print("highD", key, "aligned", len(geometry_rows), flush=True)


def _build_chunk_samples(data, domain, geometry=None):
    """Only the frame-49 anchor conditions the policy. Later actions are supervision."""
    hist, static, _, labels = data
    actions = ext.normalize_action(ext.action_from_labels(labels))
    current = labels[:, 0]
    offset = None
    if domain == "highD" and geometry is not None:
        # Subtracting two rounded target-relative float32 labels can leave a
        # lane-dependent ULP. Use the audited frame-49 margins in ego coordinates.
        current = current.clone()
        current[:, 12] = 0
        current[:, 13:15] = geometry[:, 1:]
        offset = geometry[:, 0]
    ctx = ext.road_context_from_labels(current, domain, offset_override=offset)
    return hist, static, ctx, actions[:, 0], actions[:, : ext.CHUNK_STEPS]


def _validation_grid(actions):
    """Fixed midpoint of each of four time strata, with common noise across strata."""
    generator = torch.Generator(device=actions.device).manual_seed(SEED)
    noise = torch.randn(actions.shape, device=actions.device, generator=generator)
    times = [
        torch.full((len(actions),), (2 * i + 1) * ext.DIFF_STEPS // 8,
                   device=actions.device, dtype=torch.long)
        for i in range(4)
    ]
    return times, noise


def _cosine_lr(step, limit, base_lr, warmup=150):
    if step <= warmup:
        return base_lr * (0.02 + 0.98 * (step - 1) / max(warmup - 1, 1))
    phase = (step - warmup) / max(limit - warmup, 1)
    return 1e-5 + (base_lr - 1e-5) * 0.5 * (1.0 + math.cos(math.pi * phase))


def train_domain(domain, data, mode):
    assert mode in ("bc", "diffusion")
    dest = folder(domain)
    ckpt = dest / f"{mode}_npc.pt"
    curve_path = dest / f"{mode}_npc_curve.csv"
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    def tensors(key):
        samples = tuple(torch.from_numpy(x).cuda() for x in data[key])
        geometry = torch.from_numpy(data[key + "_geometry"]).cuda() if domain == "highD" else None
        return _build_chunk_samples(samples, domain, geometry)

    tr_h, tr_s, tr_c, tr_a1, tr_ak = tensors("train")
    va_h, va_s, va_c, va_a1, va_ak = tensors("val")
    batch = 512 if domain != "inD" else 256
    base_lr, patience = 2e-3, 10
    if mode == "bc":
        model = ext.BCNPC().cuda()
        min_steps, max_steps = 4000, 6500
    else:
        model = ext.DiffusionNPC().cuda()
        min_steps, max_steps = 5000, 8500
        grid, eps_val = _validation_grid(va_ak)

    n_params = sum(p.numel() for p in model.parameters())
    n = len(tr_h)
    limit = max_steps
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-2)

    best_loss, best_epoch, steps = math.inf, 0, 0
    rows, losses = [], []
    t0 = time.monotonic()
    epoch = 0
    while steps < limit:
        epoch += 1
        model.train()
        tot = 0.0
        seen = 0
        for idx in torch.randperm(n, device="cuda").split(batch):
            steps += 1
            lr = _cosine_lr(min(steps, max_steps), max_steps, base_lr)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            hb, cb = _augment_bc_inputs(tr_h[idx], tr_c[idx])
            if mode == "bc":
                pred = model(hb, tr_s[idx], cb)
                loss = F.smooth_l1_loss(pred, tr_a1[idx])
            else:
                loss = model.training_loss(tr_ak[idx], hb, tr_s[idx], cb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            tot += float(loss.detach()) * len(idx)
            seen += len(idx)
            if steps == limit:
                break

        model.eval()
        with torch.inference_mode():
            if mode == "bc":
                pred = model(va_h, va_s, va_c)
                val_loss = float(F.smooth_l1_loss(pred, va_a1))
            else:
                val_loss = float(torch.stack([
                    model.training_loss(va_ak, va_h, va_s, va_c, noise=eps_val, t=t)
                    for t in grid
                ]).mean())
        if not math.isfinite(val_loss):
            raise ValueError((domain, mode, epoch, val_loss))
        losses.append(val_loss)
        improved = val_loss < best_loss - 1e-4
        if improved:
            best_loss, best_epoch = val_loss, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        rows.append(
            dict(
                domain=domain, model=mode, epoch=epoch, cum_steps=steps, lr=lr,
                train_loss=tot / max(seen, 1), val_loss=val_loss, is_best=improved,
                elapsed_s=time.monotonic() - t0,
            )
        )
        imp, passed = dc.convergence(losses, best_epoch)
        if steps >= min_steps and epoch - best_epoch >= patience and passed:
            break
        if mode == "diffusion" and steps == max_steps and not passed:
            limit += 2500
            print(domain, mode, "extending once to", limit, flush=True)
    dc.write_table(curve_path, rows)
    torch.save(state, ckpt)
    summary = dict(
        domain=domain, model=BC_LABEL if mode == "bc" else DIFF_LABEL,
        params=n_params, batch_size=batch, steps=steps,
        best_epoch=best_epoch, total_epochs=epoch, best_val_loss=best_loss,
        final_train_loss=rows[-1]["train_loss"], last5_rel_improv_pct=float(imp),
        converged_pass=bool(passed), train_windows=n, val_windows=len(va_h),
        train_seconds=time.monotonic() - t0,
    )
    print(summary, flush=True)
    return summary


def train_all():
    partitions = upgrades.splits()
    rows = []
    with ProcessPoolExecutor(16) as pool, ThreadPoolExecutor(1) as loader:
        # Overlap CPU window extraction with the previous domain's audit / GPU fit.
        pending = None
        for i, domain in enumerate(DOMAINS):
            data = (
                dc.style_data(domain, partitions[domain], pool)
                if pending is None else pending.result()
            )
            if i + 1 < len(DOMAINS):
                following = DOMAINS[i + 1]
                pending = loader.submit(dc.style_data, following, partitions[following], pool)
            if domain == "highD":
                _highd_geometry(partitions[domain], data)
            for mode in ("bc", "diffusion"):
                rows.append(train_domain(domain, data, mode))
    table("training_summary", rows)


@lru_cache(None)
def load_model(domain, mode):
    cls = ext.BCNPC if mode == "bc" else ext.DiffusionNPC
    model = cls()
    path = folder(domain) / f"{mode}_npc.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def benchmark_features(states, vis, slot, frame0=50):
    """提取同一移交帧后实录或仿真轨迹的五项运动和跟驰特征。"""
    sp = states[frame0:, slot, 3].astype(np.float64)
    mask = vis[frame0:, slot] & np.isfinite(sp)
    if mask.sum() < 4:
        return np.empty((0, 5), dtype=np.float32)
    acc = np.gradient(sp, ext.DT_PHYS)
    jerk = np.gradient(acc, ext.DT_PHYS)
    thw = np.full(len(sp), np.nan)
    ittc = np.full(len(sp), np.nan)
    for k in range(len(sp)):
        if not mask[k]:
            continue
        t = frame0 + k
        ego_xy = states[t, slot, :2]
        psi = states[t, slot, 2]
        c, s = np.cos(psi), np.sin(psi)
        best_gap, best_rel = np.inf, 0.0
        for j in range(states.shape[1]):
            if j == slot or not vis[t, j]:
                continue
            dx, dy = states[t, j, 0] - ego_xy[0], states[t, j, 1] - ego_xy[1]
            along = dx * c + dy * s
            lat = -dx * s + dy * c
            if along > 4.5 and abs(lat) < 2.1 and along - 4.5 < best_gap:
                best_gap = along - 4.5
                best_rel = sp[k] - states[t, j, 3]
        if np.isfinite(best_gap) and best_gap < 100.0:
            thw[k] = min(10.0, best_gap / max(sp[k], 0.5))
            ittc[k] = min(5.0, best_rel / max(best_gap, 0.1)) if best_rel > 0.05 else 0.0
    return np.column_stack((sp[mask], acc[mask], jerk[mask], thw[mask], ittc[mask])).astype(np.float32)


def _forced_batch_ext(task):
    domain, jobs, mode = task
    straight = domain == "highD"
    name = "high_batch" if straight else "curved_batch"
    simulate = getattr(pilot, name)
    label = BC_LABEL if mode == "bc" else DIFF_LABEL

    def batches(*args):
        with (
            patch.object(pilot, "variants", lambda _: (policy.V1,)),
            ext.execute_external(domain, mode, lambda d: load_model(d, mode)),
        ):
            outputs = simulate(*args, variants=(policy.V1,)) if straight else simulate(*args)
            for batch, actual, *values in outputs:
                assert actual == policy.V1
                yield batch, policy.V1, *values

    with patch.object(pilot, name, batches):
        rows = pilot.evaluate_batch((domain, "test", jobs))
    for r in rows:
        r["variant"] = label
    return rows


def benchmark_reference(domain, roster, *, require_cached=False):
    """外部对照单独复核时只能读取已保存的实录特征。"""
    path = folder(domain) / "bench_a_gt_features.npz"
    if require_cached or path.exists():
        with np.load(path) as cached:
            return cached["features"]
    rows_gt = []
    for row in roster.itertuples():
        idx = int(row.index_id) if domain == "highD" else (int(row.record), int(row.index_id))
        log, valid, _, _ = pilot.case(domain, "test", idx)
        f = benchmark_features(log, valid, int(row.slot))
        if len(f):
            rows_gt.append(f)
    if not rows_gt:
        raise ValueError(f"{domain} 强制移交名单中没有可用的实录特征")
    gt = np.concatenate(rows_gt)
    np.savez_compressed(path, features=gt)
    return gt


def _summarize_m2c_domain(domain, merged):
    """Paired recording-cluster bootstrap summary without asserting e_soc on external baselines."""
    variants = (dc.RULE, fin.FINAL_LABEL, BC_LABEL, DIFF_LABEL)
    frames = {
        v: merged[merged.variant == v].sort_values("window").reset_index(drop=True)
        for v in variants
    }
    base = frames[dc.RULE]
    records, indices = np.unique(base.record, return_inverse=True)
    counts = np.random.default_rng(SEED).multinomial(
        len(records), np.full(len(records), 1 / len(records)), 2000
    )
    weights = np.vstack((np.ones(len(base)), counts[:, indices]))
    metrics = {v: dc.estimates(frame, weights) for v, frame in frames.items()}
    rows = []
    for variant, frame in frames.items():
        assert len(frame) == frame.window.nunique() == 500
        assert frame[["window", "record"]].equals(base[["window", "record"]])
        rec = {"domain": domain, "variant": variant, "windows": len(frame)}
        for key, samples in metrics[variant].items():
            dc.interval(rec, key, samples)
            for ref, label in ((dc.RULE, "rule"), (fin.FINAL_LABEL, "final")):
                dc.interval(rec, f"delta_{key}_vs_{label}", samples - metrics[ref][key])
        rec["yield_cases"] = int(frame.yield_order_acc.count())
        rec.update(
            source="test_forced",
            events=len(frame),
            max_c0_jump_m=float(frame.c0.max()),
            mean_da_switch=float(frame.da.mean()),
            max_da_switch=float(frame.peak.max()),
            mean_dsteer_or_yaw_switch=float(frame.turn.mean()),
            prefix_bitwise_equal=float(frame.equal.mean()),
        )
        rows.append(rec)
    return rows


def run_benchmark_a(workers=16):
    partitions = upgrades.splits()
    summary = []
    for d in DOMAINS:
        roster = dc.benchmark_roster(d, partitions[d])
        benchmark_reference(d, roster)
        frames = []
        for mode in ("bc", "diffusion"):
            tasks = [(d, batch, mode) for batch in dc.benchmark_batches(d, roster)]
            n_w = min(workers, 8) if mode == "diffusion" else workers
            with ProcessPoolExecutor(n_w) as pool:
                data = pd.DataFrame(r for part in pool.map(_forced_batch_ext, tasks) for r in part)
            assert len(data) == 500
            frames.append(data)
            print(d, mode, "bench_a done ade4s=", round(data.ade_4s.mean(), 4), "col=", round(data.collision_rate.mean(), 4), "off=", round(data.offroad_rate.mean(), 4), flush=True)
        # Merge with the converged handover world (B4-Full) and Rule base for exact paired bootstrap CIs
        b4 = pd.read_csv(upgrades.folder(d, "seam_smooth") / "benchmark_a_windows.csv")
        rule = b4[b4.variant == dc.RULE].copy()
        final_w = b4[b4.variant == upgrades.FULL].copy()
        final_w["variant"] = fin.FINAL_LABEL
        merged = pd.concat([rule, final_w, *frames], ignore_index=True)
        dc.write_table(folder(d) / "benchmark_a_windows.csv", merged)
        summary.extend(_summarize_m2c_domain(d, merged))
    table("benchmark_a", summary)


def _panel_ext_run(domain, items, mode):
    mech = bench.mech
    is_high = domain == "highD"
    describe = mech.panel.high_audit.describe

    def inspect(episode, m_name):
        env = episode.environment
        env.world.controller.overlaps = [
            bool(d["collision_pairs"][1:, 1:].any()) for d in env.physics_diagnostics
        ]
        return describe(episode, m_name)

    with (
        fin.dual_gate(domain, fin.final_config(domain), 2, fin.final_quantiles(domain)),
        patch.object(mech.panel.high_audit, "describe", inspect) if is_high else nullcontext(),
        ext.execute_external(domain, mode, lambda d: load_model(d, mode)),
        pilot.fixed_inference_batch(mech.panel.joint.high.s) if is_high else nullcontext(),
    ):
        begin = time.perf_counter()
        outputs = list(mech.straight(items, "Base") if is_high else mech.curved(items))
        seconds = (time.perf_counter() - begin) / len(items)
    return outputs, seconds


def _panel_ext_worker(task):
    group, index, workers, mode, limit_n = task
    cases, roster, old = upgrades.panel_inputs(group)
    domain = bench.mech.panel.domain
    rows, feats = [], []
    with (
        upgrades.flow_decoder_graph(bench.mech.panel.joint.traffic.policy("Base").network)
        if group == "rounD"
        else nullcontext()
    ):
        first = upgrades.batch_items(cases, roster, group, 0)
        upgrades.sanity(group, first, old)
        _panel_ext_run(domain, first, mode)
        width = upgrades.WIDTH[group]
        for k, start in enumerate(range(index * width, limit_n, workers * width)):
            items = upgrades.batch_items(cases, roster, group, start)
            outputs, duration = _panel_ext_run(domain, items, mode)
            for result, trace, controller, target in outputs:
                key = result["instance"]
                row = bench.mech.measure(result, trace, controller, target, None)
                if domain == "highD":
                    contact = any(controller.overlaps)
                else:
                    contact = any(i > 0 and j > 0 for i, j in controller.collision_pairs)
                row.update(
                    instance=key, root=old.at[key, "root"],
                    method=BC_LABEL if mode == "bc" else DIFF_LABEL,
                    policy="Base", batch_share_s=duration,
                    npc_npc_collision=contact,
                    background_invalid=not row["world_valid_prefix"],
                )
                rows.append(row)
                sample = fin.extract_post_handover_features(trace)
                if len(sample):
                    feats.append(sample)
            if k % 8 == 0:
                print(group, mode, index, start, round(time.perf_counter(), 2), flush=True)
    feat_arr = np.concatenate(feats, axis=0) if feats else np.empty((0, 5), dtype=np.float32)
    cap = fin.MAX_POST_SAMPLES // max(workers, 1)
    if len(feat_arr) > cap:
        sel = np.random.default_rng([SEED, index]).choice(len(feat_arr), cap, replace=False)
        feat_arr = feat_arr[sel]
    return rows, feat_arr


def run_panel_bc(group, workers=4):
    domain, planner = bench.mech.panel.GROUPS[group]
    emp_mean_s = float(upgrades.archive(group)[bench.EMP]["batch_share_s"].mean())
    with ProcessPoolExecutor(workers) as pool:
        output = list(pool.map(_panel_ext_worker, [(group, i, workers, "bc", 1024) for i in range(workers)]))
    data = pd.DataFrame(r for part in output for r in part[0]).set_index("instance").sort_index().reset_index()
    assert data.instance.nunique() == 1024
    dc.write_table(folder(domain) / f"{group}_bc_scenarios.csv.gz", data)
    feats = np.concatenate([part[1] for part in output if len(part[1])], axis=0)
    np.savez_compressed(folder(domain) / f"{group}_bc_post_features.npz", features=feats)
    print(group, "BC panel complete, ratio=", round(data.batch_share_s.mean() / emp_mean_s, 3), flush=True)


def run_diffusion_probe(group, workers=4, limit_n=128):
    domain = bench.mech.panel.GROUPS[group][0]
    with ProcessPoolExecutor(workers) as pool:
        output = list(pool.map(_panel_ext_worker, [(group, i, workers, "diffusion", limit_n) for i in range(workers)]))
    data = pd.DataFrame(r for part in output for r in part[0]).set_index("instance").sort_index().reset_index()
    assert data.instance.nunique() == limit_n
    dc.write_table(folder(domain) / f"{group}_diffusion_probe.csv.gz", data)
    feats = np.concatenate([part[1] for part in output if len(part[1])], axis=0)
    np.savez_compressed(folder(domain) / f"{group}_diffusion_post_features.npz", features=feats)
    print(group, "Diffusion probe complete n=", limit_n, flush=True)


def consolidate():
    bc_rows = []
    for group in upgrades.WIDTH:
        domain, planner = bench.mech.panel.GROUPS[group]
        pl_lbl = bench.locked.LABELS[planner]
        emp_mean_s = float(upgrades.archive(group)[bench.EMP]["batch_share_s"].mean())
        sub = pd.read_csv(folder(domain) / f"{group}_bc_scenarios.csv.gz")
        assert len(sub) == 1024
        bc_rows.append(
            dict(
                domain=domain, group=group, planner=pl_lbl, method=BC_LABEL,
                scenarios=len(sub),
                ego_collisions=int(sub.collision.sum()),
                ego_offroad=int(sub.offroad.sum()),
                npc_npc_collisions=int(sub.npc_npc_collision.sum()),
                background_invalid=int(sub.background_invalid.sum()),
                handovers=int(sub.handovers.sum()),
                mean_batch_share_s=float(sub.batch_share_s.mean()),
                wallclock_ratio_vs_baseline=float(sub.batch_share_s.mean()) / emp_mean_s,
            )
        )
    table("benchmark_b_bc", bc_rows)

    diff_rows = []
    for group in ("exiD", "rounD"):
        domain, planner = bench.mech.panel.GROUPS[group]
        pl_lbl = bench.locked.LABELS[planner]
        old_emp = upgrades.archive(group)[bench.EMP]
        emp_mean_s = float(old_emp["batch_share_s"].mean())
        sub = pd.read_csv(folder(domain) / f"{group}_diffusion_probe.csv.gz")
        fin_sub = pd.read_csv(fin.folder(domain) / f"{group}_scenarios.csv.gz")
        fin_sub = fin_sub[fin_sub.instance.isin(sub.instance)]
        for lbl, df in ((fin.FINAL_LABEL, fin_sub), (DIFF_LABEL, sub)):
            ratio = float(df.batch_share_s.mean()) / emp_mean_s
            diff_rows.append(
                dict(
                    domain=domain, group=group, planner=pl_lbl, method=lbl,
                    scenarios=len(df),
                    ego_collisions=int(df.collision.sum()),
                    ego_offroad=int(df.offroad.sum()),
                    npc_npc_collisions=int(df.npc_npc_collision.sum()),
                    background_invalid=int(df.background_invalid.sum()),
                    handovers=int(df.handovers.sum()),
                    mean_batch_share_s=float(df.batch_share_s.mean()),
                    wallclock_ratio_vs_baseline=ratio,
                    exceeds_1p5x=ratio > 1.5,
                )
            )
    table("benchmark_b_diffusion_probe", diff_rows)
    print("External NPC consolidation complete", flush=True)


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    cmd = sys.argv[1]
    if cmd == "train":
        train_all()
    elif cmd == "bench_a":
        run_benchmark_a(int(sys.argv[2]) if len(sys.argv) > 2 else 16)
    elif cmd == "panel_bc":
        run_panel_bc(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "probe_diff":
        run_diffusion_probe(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4, int(sys.argv[4]) if len(sys.argv) > 4 else 128)
    elif cmd == "consolidate":
        consolidate()
    else:
        raise ValueError(cmd)
