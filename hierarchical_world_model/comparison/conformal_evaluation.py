"""Path C step one. Replace only paired conflict admission in the isolated M2 worlds."""

import json
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.special import rel_entr

from ads.comparison.protocol import SEED, freeze, sha256
from hierarchical_world_model.comparison import compliant_validation as val
from hierarchical_world_model.comparison import conformal_train as train

DISPLAY_NAMES = {
    "R": "Reference Trajectory Tracking (Log Replay)",
    "A": "Full Autonomous Background Traffic",
    "Route-IDM": "Route-Constrained IDM",
    "Det": "LitSim-style Deterministic Conflict-Triggered Handover",
    "Nom": "Zero-Error Nominal Paired Control",
    "Emp": "Empirical-Error Selective Handover (16-Pair Baseline)",
    "Single-Fixed": "Single-Branch Two-State Unpaired Control",
    "Paired-Emp": "Step-Wise Coupled Counterfactual Selective Handover",
    "Paired-Emp-GateOnly": "Gate-Only Paired Design Ablation",
    "Compliant-Paired-Emp": "Three-State Compliant Design Ablation",
    "Paired-Nom": "Zero-Error Two-State Paired Control",
}
DISPLAY_NAMES_ZH = {
    "R": "全程参考轨迹跟踪（实录回放）",
    "A": "全程自主背景交通",
    "Route-IDM": "沿参考路径的智能驾驶员模型调速",
    "Det": "类 LitSim 确定性冲突触发移交",
    "Nom": "零误差标称配对对照",
    "Emp": "冻结 16 对经验误差移交基线",
    "Single-Fixed": "单分支二态无配对对照",
    "Paired-Emp": "基于加权经验测度的逐步耦合反事实选择性移交",
    "Paired-Emp-GateOnly": "仅门控配对设计消融",
    "Compliant-Paired-Emp": "三态顺应微调设计消融",
    "Paired-Nom": "零误差二态配对对照",
}


def divergence(p, q):
    """Row-wise Jensen-Shannon divergence in nats between count rows."""
    p = p / np.maximum(p.sum(-1, keepdims=True), 1)
    q = q / np.maximum(q.sum(-1, keepdims=True), 1)
    m = 0.5 * (p + q)
    return 0.5 * (rel_entr(p, m).sum(-1) + rel_entr(q, m).sum(-1))
from hierarchical_world_model.comparison.conformal_train import ROOT, folder
from hierarchical_world_model.exid_ind import compliant_control as curved
from hierarchical_world_model.src import compliant_straight as straight
from hierarchical_world_model.src import frenet_conformal as fc
from hierarchical_world_model.src.weighted_feasibility import Decision, Rule

MAIN = "路线 Frenet 定向共形反事实移交"
SINGLE = "单分支无配对定向共形移交"
POINT = "点预测配对对照"
STATIC = "静态码本逐步耦合二态移交"
EMP = DISPLAY_NAMES_ZH["Emp"]
NOM = DISPLAY_NAMES_ZH["Nom"]
TABLES = ROOT / "dataset_comparison/conformal_handover_pilot"
BLIND_TABLES = TABLES.with_name("conformal_handover")
VAL_SIZE = dict(highD=31, exiD=36, rounD=36, inD=18)
SPATIAL_SIZE = dict(exiD=804, rounD=1130, inD=218)
FACT_SIZE = dict(highD=9841, exiD=23703, rounD=3154, inD=1813)
GRID = list(product(fc.ALPHAS, (0.15, 0.25, 0.35)))
HORIZONS = (25, 40, 50)


@dataclass(frozen=True)
class Config:
    alpha_pct: int
    eta: float
    q: float
    steps: int = 40
    single: bool = False


def decision(hit):
    return Decision(bool(hit), False, False, 0, False, 1)


@lru_cache(None)
def predictor(domain):
    return train.load(domain)


def baseline(domain, nominal=False):
    spec = json.loads((val.folder(domain) / "rule.json").read_text())["rule"]
    return Rule("Paired-Nom" if nominal else "Paired-Emp", spec["alpha_pct"], 0.0)


def variants(domain, config):
    return {
        EMP: None,
        STATIC: baseline(domain),
        NOM: baseline(domain, True),
        SINGLE: replace(config, single=True),
        POINT: replace(config, q=0.0),
        MAIN: config,
    }


def _curved_actual_ego(world, config, domain="exiD"):
    f = world.frame
    scene = world.scene
    size = world.size
    n = min(config.steps, 149 - f)
    if getattr(world, "conformal_frame", None) != f:
        history = slice(max(0, f - fc.HISTORY + 1), f + 1)
        world.conformal_prediction = fc.predict(
            predictor(domain),
            world.trace[history].transpose(1, 0, 2),
            world.present[history].T,
            np.zeros(len(size), int),
            n,
            size,
            scene.paths,
            targets=np.array([0], dtype=np.int64),
        )
        world.conformal_frame = f
    return world.conformal_prediction[0]


def curved_decision(world, i, values, config, domain="exiD"):
    f = world.frame
    scene = world.scene
    ring = curved.ring
    size = world.size
    state = values[i]
    forward = ring.forward(scene.paths[0], values[0])
    reference = world.references[0, np.minimum(f + ring.FORECAST_FRAMES, 149), :3]
    route = ring.reference_future(world.references[i], f, state, scene.paths[i])
    near = min(
        np.linalg.norm(x[:, :2] - route[:, :2], axis=1).min()
        for x in (forward, reference)
    )
    if near > (size[0, 0] + size[i, 0]) / 2 + max(
        2.5, 0.4 * state[3]
    ) or curved.lane.spatially_disjoint_opposing(
        scene, i, values[0], state, forward, reference, route
    ):
        return False, False, False
    n = min(config.steps, 149 - f)
    actual = _curved_actual_ego(world, config, domain)
    prior = np.asarray(world.references[0, f + 1 : f + n + 1, :3], dtype=np.float64)
    cfg = world.assets.control
    vmax = world.speed_limit
    ref = world.references[i]
    vehicle = world.vehicles[i]
    first = np.array([ring.track_reference(vehicle, ref, f, cfg)])
    first[0] = np.clip(
        first[0],
        [max(-cfg.brake_limit, -state[3] / fc.DT), -cfg.steering_limit],
        [min(cfg.accel_limit, max(0.0, (vmax - state[3]) / fc.DT)), cfg.steering_limit],
    )
    curved.constrained_tracking(
        scene.graph, values[i : i + 1], size[i : i + 1], first, [0], cfg
    )
    curvature = abs(vehicle.path.curvature(ref[f : f + n, 4]))
    look = np.maximum(
        3, np.rint(cfg.lookahead_s / (1 + 11 * curvature) / fc.DT).astype(int)
    )
    commands = curved.sequence(
        state,
        size[i, 0],
        ref,
        f,
        look,
        first[0],
        (
            cfg.position_gain,
            cfg.speed_gain,
            cfg.brake_limit,
            cfg.accel_limit,
            cfg.steering_limit,
            vmax,
        ),
    )
    other = np.asarray(
        curved.pc.integrate(state, size[i, 0], commands)[0], dtype=np.float64
    )
    zones = tuple(curved.pc.gates(world, i, values, False))
    cf_hit = fc.conflict(
        prior, actual, other, size[0], size[i], config.q, config.eta, config.single
    ) or fc.arrival_conflict(
        actual, prior, other, size[0], size[i], zones, config.single
    )
    following = fc.following_pressure(
        prior, actual, other, size[0], size[i], float(state[3]), config.q, config.single
    )
    release = fc.release_conflict(actual, prior, other, size[0], size[i], zones)
    return bool(cf_hit), bool(following), bool(release)


def ring_prediction(world, config):
    end = world.frame + 1
    start = max(0, end - fc.HISTORY)
    poses = world.trace[start:end, :, :4].transpose(1, 0, 2)
    valid = world.present[start:end].T
    if end < fc.HISTORY:
        past = world.historical[:, end - fc.HISTORY :]
        speed = np.linalg.norm(past[..., 3:5], axis=-1, keepdims=True)
        prefix = np.concatenate((past[..., :3], speed), axis=-1)
        seen = np.isfinite(prefix).all(-1) & valid[:, :1]
        poses = np.concatenate((prefix, poses), axis=1)
        valid = np.concatenate((seen, valid), axis=1)
    frames = np.arange(5, config.steps + 1, 5)
    prediction = fc.predict(
        predictor("rounD"),
        poses,
        valid,
        np.zeros(len(poses), int),
        config.steps,
        world.size,
        world.scene.paths,
        targets=np.array([0], dtype=np.int64),
    )
    return frames, prediction[0, frames - 1]


def ring_following(actual, prior, other, ego, actor, lead_size, rear_size, config):
    axis = curved.ring.tangent(actor[2])
    displacement = ego[:2] - actor[:2]
    if (
        not 0.1 < displacement @ axis < 24
        or abs(displacement @ [-axis[1], axis[0]]) > 2.4
        or abs(curved.lane.wrap(ego[2] - actor[2])) > 0.45
    ):
        return False
    tangent = curved.ring.tangent(other[:, 2])
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    delta = actual[:, :2] - other[:, :2]
    along = (delta * tangent).sum(-1)
    before = ((prior[:, :2] - other[:, :2]) * tangent).sum(-1)
    projection = np.sqrt(
        [
            fc.variance(*direction, node[3], node[4:])
            for direction, node in zip(tangent, actual, strict=True)
        ]
    )
    return bool(
        (
            (abs((delta * normal).sum(-1)) < 0.53 * (lead_size[1] + rear_size[1]))
            & (
                along - config.q * projection - (lead_size[0] + rear_size[0]) / 2
                < 1.1 + 0.4 * actor[3]
            )
            & (config.single | (before - along > 0.65))
        ).any()
    )


def ring_takeover(world, values, external, config, record, original):
    ring = curved.ring
    if world.mode != "selective" or not external:
        return original(world, values, external)
    frame = world.frame
    ego = values[0]
    nominal = world.references[0, frame]
    position_delta = np.linalg.norm(ego[:2] - nominal[:2])
    speed_delta = abs(ego[3] - nominal[3])
    if (
        position_delta < world.assets.deviation_m
        and speed_delta < world.assets.deviation_speed
    ):
        return
    if world.deviated_frame < 0:
        world.deviated_frame = frame
    ids = np.flatnonzero(world.present[frame, 1:] & ~world.switched[1:]) + 1
    ids = ids[np.linalg.norm(ego[:2] - values[ids, :2], axis=1) <= 28]
    if not len(ids):
        return
    frames, actual = ring_prediction(world, config)
    prior = world.references[0, np.minimum(frame + frames, ring.N - 1), :3]
    paths = world.scene.paths
    size = world.size
    times = frames * fc.DT
    for slot in ids:
        actor = values[slot]
        with patch.multiple(
            ring, FORECAST=np.r_[0.0, times], FORECAST_FRAMES=np.r_[0, frames]
        ):
            other = ring.reference_future(
                world.references[slot], frame, actor, paths[slot]
            )[1:]
        with patch.object(ring, "FORECAST", times):
            merge = ring.newly_conflicting_arrivals(
                paths[0],
                paths[slot],
                ego,
                actor,
                actual[None, :, :3],
                prior[None],
                other[None],
                size[0],
                size[slot],
                frozenset(world.scene.graph.circulating),
                float(np.clip(0.75 * world.assets.npc.accepted_gap, 0.85, 1.15)),
            )[0]
        hit = bool(
            merge
            or fc.conflict(
                prior,
                actual,
                other,
                size[0],
                size[slot],
                config.q,
                config.eta,
                config.single,
            )
        )
        following = ring_following(
            actual, prior, other, ego, actor, size[0], size[slot], config
        )
        if not hasattr(world, "m2_counts"):
            world.m2_counts = np.zeros(6, dtype=int)
        world.m2_counts += [1, 0, int(hit), 0, 0, 0]
        record(0, frame, int(slot), decision(hit))
        if hit or following:
            if world.first_conflict_frame < 0:
                world.first_conflict_frame = frame
            world.switched[slot] = True
            world.takeovers.append(
                dict(
                    frame=frame,
                    slot=int(slot),
                    support=1.0,
                    nominal_support=0.0,
                    paired=hit,
                    merge_support=float(merge),
                    following_support=float(following),
                    trigger_pos_delta_m=float(position_delta),
                    trigger_speed_delta_mps=float(speed_delta),
                    state_jump_m=0.0,
                )
            )


def _high_ego_prediction(context, n):
    states = context.current.cpu().numpy().astype(float)
    bsize, slots = states.shape[:2]
    dims = context.vehicle_dimensions.cpu().numpy().astype(float)
    history = context.history[:, -fc.HISTORY :].cpu().numpy().transpose(0, 2, 1, 3)
    seen = context.history_valid[:, -fc.HISTORY :].cpu().numpy().transpose(0, 2, 1)
    poses = np.stack(
        (
            history[..., 0],
            history[..., 1],
            np.arctan2(history[..., 3], history[..., 2]),
            np.hypot(history[..., 2], history[..., 3]),
        ),
        -1,
    ).reshape(bsize * slots, -1, 4)
    return fc.predict(
        predictor("highD"),
        poses,
        seen.reshape(bsize * slots, -1),
        np.arange(bsize).repeat(slots),
        n,
        dims.reshape(-1, 2),
        targets=np.arange(0, bsize * slots, slots, dtype=np.int64),
    )


def high_scores(context, owned, inputs, config, record, pred_ego=None):
    reference, tracking, roads, origin = inputs
    f = context.response_index
    n = min(config.steps, reference.shape[1] - f)
    flag = np.zeros(owned.shape, np.float32)
    valid = context.current_valid.cpu().numpy()
    eligible = valid[:, :1] & valid[:, 1:] & ~owned.cpu().numpy()
    if n <= 0 or not eligible.any():
        output = context.current.new_tensor(flag)
        return (
            (output, torch.full_like(output, -1.0), torch.full_like(output, -1).long()),
            int(eligible.sum()),
            0,
        )
    states = context.current.cpu().numpy().astype(float)
    dims = context.vehicle_dimensions.cpu().numpy().astype(float)
    if pred_ego is None:
        pred_ego = _high_ego_prediction(context, n)
    prior = pred_ego[:, :, :3].copy()
    if f:
        times = torch.arange(1, n + 1, device=context.current.device) * fc.DT
        prior = straight.nominal(context, origin, times, prior)
    ref = reference[:, f : f + n].cpu().numpy()
    base = context.base_actions[:, 0].cpu().numpy()
    cfg = context.cfg
    bounds = (
        cfg.min_acceleration_mps2,
        cfg.max_acceleration_mps2,
        cfg.max_yaw_rate_rps,
    )
    gains = (tracking.longitudinal_frequency, tracking.lateral_frequency)
    # Only the black-box ego carries uncertainty bounds; deterministic tracking NPCs have zero intent variance.
    radius_ego = np.linalg.norm(dims[:, 0], axis=-1) / 2 + config.q * pred_ego[
        ..., 4:
    ].max((1, 2))
    radius_npc = np.linalg.norm(dims[:, 1:], axis=-1) / 2
    horizon = fc.DT * n
    reach = (
        np.linalg.norm(states[:, 1:, 2:4], axis=-1) * horizon
        + 0.5 * bounds[1] * horizon**2
    )
    near = np.linalg.norm(
        pred_ego[:, :, None, :2] - states[:, None, 1:, :2], axis=-1
    ).min(1)
    check = eligible & (near <= reach + radius_ego[:, None] + radius_npc + 1.0e-6)
    for b, k in zip(*np.nonzero(check)):
        i = k + 1
        commands = np.empty((n, 2))
        commands[0] = base[b, k]
        other = np.asarray(
            straight.integrate(
                states[b, i],
                commands,
                ref[b, :, k],
                gains,
                bounds,
                (0.0, 0.0),
                float(min(roads[b].lane_widths)),
            )[0],
            dtype=np.float64,
        )
        flag[b, k] = fc.conflict(
            prior[b],
            pred_ego[b],
            other,
            dims[b, 0],
            dims[b, i],
            config.q,
            config.eta,
            config.single,
        )
    for b, k in zip(*np.nonzero(flag)):
        record(b, f, k + 1, decision(True))
    output = context.current.new_tensor(flag)
    return (
        (
            output,
            torch.where(output.bool(), 0.0, -1.0),
            torch.where(output.bool(), 0, -1).long(),
        ),
        int(eligible.sum()),
        int(flag.sum()),
    )


@contextmanager
def gate(domain, config, record=lambda *args: None, audit=False, m=None):
    if not isinstance(config, Config):
        with val.gate(domain, config, record, audit, m):
            yield
        return
    predictor(domain)
    if domain == "rounD":
        from hierarchical_world_model.rounD import interaction_handover as roles

        original_ring = curved.ring.World.check_takeover

        def priority(world, values, slot):
            ring = curved.ring
            control = world.assets.control
            actor = values[slot]
            keep = ring.track_reference(
                world.vehicles[slot], world.references[slot], world.frame, control
            )[0]
            change = ring.autonomous(
                world.vehicles,
                values,
                slot,
                world.scene,
                world.assets.npc,
                control.steering_limit,
                world.present[world.frame],
            )[0]
            commands = np.clip(
                [keep, change],
                max(-control.brake_limit, -actor[3] / fc.DT),
                control.accel_limit,
            )
            paths = world.scene.paths
            rescued, introduced = roles.response_support(
                ring.forward(paths[0], values[0])[None],
                world.size[0],
                *(
                    roles.forecast_after_action(paths[slot], actor, command)[None]
                    for command in commands
                ),
                world.size[slot],
            )
            return rescued > introduced, rescued, introduced

        def check(world, values, external):
            return ring_takeover(world, values, external, config, record, original_ring)

        with patch.object(curved.ring.World, "check_takeover", check), patch.object(
            roles.InteractionWorld, "supports_priority_response", priority
        ):
            yield
        return
    if domain in ("exiD", "inD"):
        world_cls = curved.lane.CurvedWorld
        original_takeover = world_cls._takeover

        def gate_takeover(world, values, external):
            present = world.present[world.frame]
            if world.mode != "selective" or not external or not present[0]:
                return original_takeover(world, values, external)
            f = world.frame
            ref = world.references[0, f]
            dx = float(np.linalg.norm(values[0, :2] - ref[:2]))
            dv = float(abs(values[0, 3] - ref[3]))
            if dx < world.assets.deviation_m and dv < world.assets.deviation_speed:
                return
            ids = np.flatnonzero(present[1:] & ~world.switched[1:]) + 1
            if not len(ids):
                return
            distance = np.linalg.norm(values[ids, :2] - values[0, :2], axis=1)
            for i in ids[distance <= world.assets.interaction_distance]:
                cf_hit, following, release = curved_decision(
                    world, i, values, config, domain
                )
                if not hasattr(world, "m2_counts"):
                    world.m2_counts = np.zeros(6, dtype=int)
                world.m2_counts += [1, 0, int(cf_hit), 0, 0, 0]
                record(0, f, int(i), decision(cf_hit))
                if not (cf_hit or following or release):
                    continue
                world.switched[i] = True
                world.takeovers.append(
                    dict(
                        frame=f,
                        slot=int(i),
                        support=1.0,
                        nominal_support=0.0,
                        state_jump_m=0.0,
                        paired=bool(cf_hit),
                        following_support=float(following),
                        arrival_support=0.0,
                        release_support=float(release),
                        position_delta_m=dx,
                        speed_delta_mps=dv,
                    )
                )

        with patch.object(world_cls, "_takeover", gate_takeover):
            yield
        return

    takeover = straight.takeover
    world_cls = straight.HighwayEnvClosedLoopWorld
    context_for = world_cls._controller_context
    original = takeover.TakeoverController.forward
    controller = None

    def causal_interactions(context, forecast, previous, started):
        raw, influence, event_time = straight.plan.interaction_scores(
            context, forecast, previous, started
        )
        owned = None if controller is None else controller.owned
        if owned is None:
            keep = influence.eq(0)
        else:
            b_idx = torch.arange(len(owned), device=owned.device)[:, None, None]
            keep = influence.eq(0) | (
                influence.gt(0) & owned[b_idx, (influence - 1).clamp_min(0)]
            )
        raw = torch.where(keep, raw, torch.zeros_like(raw))
        influence = torch.where(keep, influence, torch.full_like(influence, -1))
        event_time = torch.where(keep, event_time, torch.full_like(event_time, -1.0))
        return raw, influence, event_time

    def capture(world, actions):
        context = context_for(world, actions)
        if not context.response_index:
            world.controller.m2_origin = context.current[:, :1].clone()
        world.controller.m2_inputs = (
            world.tracking_reference,
            world.tracking_config,
            world.scene_geometries,
            world.controller.m2_origin,
        )
        return context

    def bundle(context, forecast_owned, bank, *, horizon_s=1.5, dt=0.04):
        n = min(config.steps, context.planned_path_xy.shape[1] - context.response_index)
        if n <= 0:
            if controller is not None:
                controller.m2_ego_pred = None
            return None
        times = (
            torch.arange(
                1, n + 1, device=context.current.device, dtype=context.current.dtype
            )
            * dt
        )
        pos, heading, groups, changes = straight.plan.forecast_poses(
            context, forecast_owned, times
        )
        pred_ego = _high_ego_prediction(context, n)
        if controller is not None:
            controller.m2_ego_pred = (context.response_index, n, pred_ego)
        ego_tensor = pos.new_tensor(pred_ego)
        pos = pos.clone()
        heading = heading.clone()
        pos[:, :, 0] = ego_tensor[..., :2]
        heading[:, :, 0] = ego_tensor[..., 2]
        accel = straight.plan.observed_acceleration(
            context.current,
            history=context.history,
            history_valid=context.history_valid,
            dt=dt,
        )
        zero = pos.new_zeros((*groups.shape, 2, 1, n, 3))
        return pos, heading, zero, changes, times, accel

    def scores(context, owned, bank, **kwargs):
        cached = getattr(controller, "m2_ego_pred", None)
        n = min(config.steps, context.planned_path_xy.shape[1] - context.response_index)
        pred_ego = (
            cached[2]
            if cached is not None
            and cached[0] == context.response_index
            and cached[1] == n
            else None
        )
        outputs, num, hits = high_scores(
            context, owned, controller.m2_inputs, config, record, pred_ego=pred_ego
        )
        controller.m2_counts += np.array([num, 0, hits, 0, 0, 0])
        return outputs

    def run(obj, context, **kwargs):
        nonlocal controller
        controller = obj
        if not context.response_index:
            obj.m2_counts = np.zeros(6, dtype=int)
            obj.m2_ego_pred = None
        return original(obj, context, **kwargs)

    with (
        patch.object(world_cls, "_controller_context", capture),
        patch.object(takeover, "forecast_bundle", bundle),
        patch.object(takeover, "conflict_scores", scores),
        patch.object(takeover, "interaction_scores", causal_interactions),
        patch.object(takeover.TakeoverController, "forward", run),
    ):
        yield


def protocol(domain):
    import hashlib
    import subprocess

    dest = folder(domain)
    files = [dest / k for k in ("training.json", "predictor.pt", "calibration.json")]
    files += [
        dest.parent / "branches/roster.csv",
        *[
            Path(m.__file__).relative_to(Path.cwd())
            for m in (
                fc,
                train,
                straight,
                curved,
                val,
                val.val,
                val.val.branches,
                straight.takeover,
                curved.lane,
            )
        ],
    ]
    code = Path(__file__).read_bytes().split(b"# Frozen evaluation panels")[0]
    return dict(
        domain=domain,
        seed=SEED,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        gate_sha256=hashlib.sha256(code).hexdigest(),
        sources={str(p): sha256(p) for p in files},
        grid=[list(pair) for pair in GRID],
        selection=[
            "Val spatial_added",
            "excess neutral transfers vs 16-pair baseline",
            "no neutral ADE increase",
            "negative timely Val scripted responses",
            "lower alpha_pct",
            "larger eta",
            "grid order",
        ],
        auxiliary_rule=(
            "unified single-ego following and arrival-release without static codebook; "
            "highD auxiliary following/release restricted to causal chains from ego"
        ),
        steps=40,
        sensitivity_steps=list(HORIZONS),
        extension="last node slope after 1.6 seconds, frozen q",
        test=train.scope_label(domain),
        budgets=dict(
            validation=VAL_SIZE[domain],
            spatial=SPATIAL_SIZE.get(domain, 0),
            mechanism_per_planner=1024,
            factual=FACT_SIZE[domain],
            repeats=1,
        ),
        gates=dict(
            coverage_pp=2,
            margin="same forecast centers, static single-actor envelope radius, matched empirical coverage diagnostic only, recording bootstrap upper difference < 0",
            adjacent="at most 1 pp increase vs point, no more than isotropic box, up to 512 adjacent pairs per recording",
            prefix="bitwise",
            seam_lt_m=0.0004,
            spatial_max=11,
            uncertainty_only_max=3,
            attribution="counterfactual first, separate paired nominal discordances and auxiliary-only",
            steady="tracking ADE <=1 m, strictly fewer switches than static two-state in each domain",
            error="ADE and FDE <= static, NPC exits <= max(16-pair, tracking), both strata",
            jsd="mean of five marginal divergences below both autonomous and route IDM",
            collisions="<= static two-state per group, no new missed collision beyond preexisting reference conflicts",
            ordering="conservative > Base > Continuation B by violation count",
            wall=1.2,
            hard_stop=1.5,
        ),
    )


def chosen(domain):
    dest = folder(domain)
    lock = dest / "conformal_protocol.json"
    frozen = json.loads(lock.read_text())
    current = protocol(domain)
    if domain in train.DOMAINS:
        verify_adapter_revision(current, frozen)
    assert current == frozen
    rule = json.loads((dest / "rule.json").read_text())
    assert rule["protocol"] == sha256(lock)
    return Config(**rule["config"])


def validate(domain):
    dest = folder(domain)
    lock = dest / "conformal_protocol.json"
    spec = protocol(domain)
    data = json.loads((dest / "calibration.json").read_text())
    assert data["domain"] == domain and data["weights"] == sha256(dest / "predictor.pt")
    qs = {r["alpha_pct"]: r["q"] for r in data["quantiles"]}
    roster = pd.read_csv(dest.parent / "branches/roster.csv")
    assert (
        roster.dataset.eq(domain).all()
        and roster.window.nunique() == len(roster) == spec["budgets"]["validation"]
    )
    freeze(lock, spec)
    run = val.Run(domain, roster.to_dict("records"))
    run.sizes = {}

    def evaluate(name, rule):
        with patch.object(val.val, "gate", gate):
            return val.val.Run.evaluate(run, name, rule)

    evaluate("R", None)
    base = evaluate(EMP, None)
    rows = []
    results = []
    for index, (p, eta) in enumerate(GRID):
        config = Config(p, eta, qs[p])
        result = evaluate(MAIN, config)
        results.append((config, result))
        row = result[0]
        rows.append(
            dict(
                index=index,
                **asdict(config),
                neutral=row["neutral"],
                ade_m=row["ade_m"],
                spatial_added=row["spatial_added"],
                early=row["early"],
                responses=row["responses"],
                neutral_reference=base[0]["neutral"],
                ade_reference=base[0]["ade_m"],
                excess_neutral=max(0, int(row["neutral"] - base[0]["neutral"])),
                increased=bool(row["ade_m"] > base[0]["ade_m"]),
            )
        )
        print(domain, rows[-1], flush=True)
    best = min(
        rows,
        key=lambda r: (
            r["spatial_added"],
            r["excess_neutral"],
            r["increased"],
            -r["responses"],
            r["alpha_pct"],
            -r["eta"],
            r["index"],
        ),
    )
    config, main = results[best["index"]]
    pd.DataFrame(rows).to_csv(dest / "grid.csv", index=False)
    freeze(dest / "rule.json", dict(protocol=sha256(lock), config=asdict(config)))
    summaries = []
    windows = []
    actors = []
    for name, rule in [
        *variants(domain, config).items(),
        *((MAIN, replace(config, steps=n)) for n in HORIZONS if n != 40),
    ]:
        steps = rule.steps if isinstance(rule, Config) else 40
        summary, raw, wins, _ = (
            base if name == EMP else main if rule == config else evaluate(name, rule)
        )
        horizon = steps * fc.DT if isinstance(rule, Config) else 1.48
        summaries.append(dict(**summary, horizon_s=horizon))
        windows.append(wins.assign(horizon_s=horizon))
        actors.append(raw.assign(horizon_s=horizon))
    pd.DataFrame(summaries).to_csv(dest / "validation.csv", index=False)
    pd.concat(windows).to_csv(dest / "val_windows.csv", index=False)
    pd.concat(actors).to_csv(dest / "val_actors.csv", index=False)


# Frozen evaluation panels


def verify_adapter_revision(current, frozen):
    path = "hierarchical_world_model/comparison/conformal_train.py"
    assert (frozen["gate_sha256"], frozen["sources"][path]) == (
        "94e902988378c680dd2f34d3b161a4f8e3decdc354ddc5a2bcd1358b441970e4",
        "4880003c2fb84c5d2f3c1b57cc6b9c857d11f4f195d831e84ac45fb7828bad67",
    )
    assert (current["gate_sha256"], current["sources"][path]) == (
        "77cd90f8b88905da1f822344e57241db273bf482caca52d9e2b6680906068383",
        "db8fa2b94a83403aa33782a4722826e1e7ffee10d315b3679be5f7cfb6e30851",
    )
    frozen["gate_sha256"] = current["gate_sha256"]
    frozen["sources"][path] = current["sources"][path]


def mechanism_worker(args):
    from time import perf_counter

    from hierarchical_world_model.comparison import compliant_mechanism as mech

    torch.set_num_threads(1)
    group, worker, workers, sanity = args
    panel = mech.panel
    domain, planner = panel.GROUPS[group]
    config = chosen(domain)
    cases, roster = mech.source.inputs(group)
    width = {"highD": 16, "rounD": 8}.get(domain, 1)
    if domain in train.BLIND_DOMAINS:
        assert torch.cuda.is_available()
    dest = folder(domain) / planner
    dest.mkdir(exist_ok=True)
    policies = [
        (name, c, "Base") for name, c in variants(domain, config).items() if name != NOM
    ]
    if group == "diffusion_planner":
        policies.extend((MAIN, config, p) for p in ("conservative", "B"))
        spec = panel.joint.lane.read(mech.continuation.OUT / "protocol.json")
        assert (
            sha256(mech.continuation.student_gate.checkpoints()["B"]) == spec["weights"]
        )
        original = panel.joint.lane.read(
            panel.joint.PANELS[domain, planner] / "execution.json"
        )
        assert (
            sha256(panel.joint.high.paths(planner)["conservative"])
            == original["deployments"]["conservative"]
        )
    keys = list(cases)
    t0 = perf_counter()
    for start in range(worker * width, width if sanity else len(keys), workers * width):
        path = dest / f"{start:04}.csv"
        if path.exists():
            continue
        batch = keys[start : start + width]
        items = [
            mech.source.load(domain, cases[k], roster.at[k, "root"]) for k in batch
        ]
        reference = {}
        rows = []
        for name, rule, policy in policies:
            with gate(domain, rule):
                begin = perf_counter()
                outputs = list(
                    mech.straight(items, policy)
                    if domain == "highD"
                    else mech.curved(items)
                )
                duration = perf_counter() - begin
            assert sorted(batch) == sorted(r[0]["instance"] for r in outputs)
            if domain in train.BLIND_DOMAINS:
                assert torch.cuda.max_memory_allocated() > 0
            for result, trace, counter, target in outputs:
                key = result["instance"]
                row = mech.measure(
                    result,
                    trace,
                    counter,
                    target,
                    reference.get(key) if policy == "Base" else None,
                )
                if name == EMP:
                    reference[key] = trace
                    row["archive_match"] = all(
                        row[k] == roster.at[key, "Emp_" + k]
                        for k in panel.FIELDS
                        if k != "progress_m"
                    )
                else:
                    if domain == "rounD":
                        row["candidate_triggers"] = row["cf_triggers"]
                        row["cf_triggers"] = sum(
                            bool(event["paired"]) for event in counter.takeovers
                        )
                    row["auxiliary_only"] = row["handovers"] - row["cf_triggers"]
                    assert row["auxiliary_only"] >= 0
                rows.append(
                    dict(
                        instance=key,
                        root=roster.at[key, "root"],
                        method=name,
                        policy=policy,
                        batch_share_s=duration / width,
                        **row,
                    )
                )
        tmp = path.with_suffix(".pending")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(path)
        if worker == 0:
            print(group, start, round(perf_counter() - t0, 1), flush=True)


def verify_parity(domain):
    from hierarchical_world_model.comparison import compliant_mechanism as mech

    planner = mech.panel.GROUPS[domain][1]
    dest = folder(domain) / planner
    merged = dest.with_suffix(".csv.gz")
    # 首批在试运行时单独生成，完整归集后按相同批次顺序保存在合并表中。
    width = 8 if domain == "rounD" else 1
    if merged.exists():
        panel = mechanism_csv(merged)
        empirical = panel[panel.method == EMP]
        if len(empirical) != 1024 or empirical.instance.nunique() != 1024:
            raise ValueError(f"机制场景不完整 {merged}")
        emp = empirical.iloc[:width]
    else:
        chunk = mechanism_csv(dest / "0000.csv")
        emp = chunk[chunk.method == EMP]
    assert len(emp) == width
    assert emp.archive_match.eq(True).all()
    print(domain, "start=0 EMP archive_differences=0", flush=True)


def require_seam():
    checks = pd.read_csv(BLIND_TABLES / "fast_check_blind.csv")
    seam = checks[checks.check == "Gate2_Identity_Seam"]
    assert (
        sorted(seam.domain) == sorted(train.BLIND_DOMAINS)
        and seam.passed.eq(True).all()
    )


def mechanism(group, workers, sanity=False):
    from concurrent.futures import ProcessPoolExecutor

    from hierarchical_world_model.comparison import compliant_mechanism as mech

    if group not in mech.panel.GROUPS:
        raise ValueError(group)
    domain, planner = mech.panel.GROUPS[group]
    if domain in train.BLIND_DOMAINS:
        require_seam()
        assert workers == {"rounD": 4, "inD": 6}[domain]
        if not sanity:
            for target in train.BLIND_DOMAINS:
                verify_parity(target)
    dest = folder(domain) / planner
    old = mech.panel.joint.PANELS[domain, planner]
    freeze(
        dest / "design.json",
        dict(
            seed=SEED,
            group=group,
            workers=workers,
            batch={"highD": 16, "rounD": 8}.get(domain, 1),
            rule=sha256(folder(domain) / "rule.json"),
            panel=sha256(old / "outcomes.csv.gz"),
            original=sha256(old / "execution.json"),
            runner=sha256(Path(mech.__file__)),
            roots=1024,
            methods=[EMP, STATIC, SINGLE, POINT, MAIN],
            additional=(
                ["conservative", "Continuation B"]
                if group == "diffusion_planner"
                else []
            ),
        ),
    )
    merged = dest.with_suffix(".csv.gz")
    if sanity:
        if not merged.exists():
            mechanism_worker((group, 0, workers, True))
        verify_parity(domain)
        return
    if merged.exists():
        raise FileExistsError(merged)
    with ProcessPoolExecutor(workers) as pool:
        list(
            pool.map(
                mechanism_worker, [(group, i, workers, False) for i in range(workers)]
            )
        )
    merge_mechanism(dest)


def mechanism_csv(path):
    # Hexadecimal scenario identifiers must not enter numeric type inference.
    return pd.read_csv(
        path,
        dtype={"instance": str, "root": str, "method": str},
        float_precision="round_trip",
    )


def seal_batches(files, target):
    """按原序归集，保留浮点文本。只有完整写入并逐字节复核后才移除断点。"""
    import gzip

    if target.exists():
        raise FileExistsError(target)
    with files[0].open("rb") as first:
        header = first.readline()
    contents = bytearray(header)
    for path in files:
        with path.open("rb") as batch:
            if batch.readline() != header:
                raise ValueError(f"批次列名不一致 {path}")
            contents.extend(batch.read())
    pending = target.with_suffix(".pending")
    pending.write_bytes(gzip.compress(contents))
    if gzip.decompress(pending.read_bytes()) != contents:
        raise ValueError(f"批次归集校验失败 {target}")
    pending.replace(target)
    for path in files:
        path.unlink()


def merge_mechanism(dest):
    spec = json.loads((dest / "design.json").read_text())
    files = [dest / f"{start:04}.csv" for start in range(0, 1024, spec["batch"])]
    frame = pd.concat(mechanism_csv(p) for p in files)
    if (
        frame.duplicated(["instance", "method", "policy"]).any()
        or len(frame) != 1024 * (7 if dest.name == "diffusion_planner" else 5)
        or not frame.groupby(["method", "policy"]).instance.nunique().eq(1024).all()
    ):
        raise ValueError(f"机制场景配对不完整 {dest}")
    seal_batches(files, dest.with_suffix(".csv.gz"))


ARCHIVE = {
    **{k: DISPLAY_NAMES_ZH[k] for k in ("R", "Route-IDM", "A", "Det", "Emp")},
    "Paired-Emp": STATIC,
}
NEW = (NOM, SINGLE, POINT, MAIN)


def factual_block(task):
    from hierarchical_world_model.comparison import compliant_factual as factual

    domain, idx, jobs, config, threshold = task
    path = folder(domain) / "factual" / f"{idx:06}.pkl"
    if path.exists():
        return
    w = factual.w
    modes = variants(domain, config)
    results = [
        dict(
            window=j["window"], recording=j["recording_id"], steady=j["steady"], rows={}
        )
        for j in jobs
    ]

    def add(b, name, tr, log, visible, size, cf):
        row = factual.rt.describe(tr, log, visible, size, "Emp")
        row["conflict_triggers"] = cf
        row["auxiliary_only"] = row["switches"] - cf
        assert row["auxiliary_only"] >= 0
        results[b]["rows"][name] = (
            row,
            factual.feature_counts(
                factual.feature_values(tr.states, visible & tr.active, size, domain)
            ),
        )

    if domain == "highD":
        for name in NEW:
            hits = np.zeros(len(jobs), int)

            def observe(b, f, i, d, hits=hits):
                hits[b] += int(d.trigger)

            with gate(domain, modes[name], observe):
                traces = w.high_run(jobs, "Emp", False, threshold)
            _, aa, rr, *_ = w.bridge._DATA
            for b, (job, tr) in enumerate(zip(jobs, traces, strict=True)):
                r = rr[job["index"]]
                slots = job["slots"]
                log = factual.ctrl.straight(aa["agent_states"][r, 24:174][:, slots])
                visible = aa["agent_valid"][r, 24:174][:, slots]
                size = aa["vehicle_dimensions"][r, slots]
                add(b, name, tr, log, visible, size, hits[b])
                if name == MAIN:
                    results[b]["real"] = factual.feature_counts(
                        factual.feature_values(log, visible, size, domain)
                    )
    else:
        for b, job in enumerate(jobs):
            scene = w.restore(job)
            log, visible, size = job["log"], job["visible"], scene.size
            results[b]["real"] = factual.feature_counts(
                factual.feature_values(log, visible, size, domain)
            )
            with factual.memoize(scene):
                for name in NEW:
                    events = []
                    with gate(
                        domain,
                        modes[name],
                        lambda b, f, i, d, events=events: events.append(
                            (f, i, d.trigger)
                        ),
                    ):
                        tr = w.curve_run(job, scene, "Emp", False, threshold)
                    factual.mark_adjusted(tr, [])
                    accepted = sum(
                        hit and tr.owned[frame, slot - 1] for frame, slot, hit in events
                    )
                    add(b, name, tr, log, visible, size, accepted)
                # The old archive holds recording totals. Subtract the non-steady
                # complement after verifying paired errors to recover steady histograms.
                if not job["steady"]:
                    extra = {}
                    for key, name in ARCHIVE.items():
                        if name == STATIC:
                            with gate(domain, modes[name]):
                                tr = w.curve_run(job, scene, "Emp", False, threshold)
                            factual.mark_adjusted(tr, [])
                        else:
                            tr = factual.rt.curve(job, scene, key, False, threshold)
                        desc = factual.rt.describe(tr, log, visible, size, "Emp")
                        extra[name] = (
                            desc["ade"],
                            desc["fde"],
                            factual.feature_counts(
                                factual.feature_values(
                                    tr.states, visible & tr.active, size, domain
                                )
                            ),
                        )
                    results[b]["complement"] = extra
    tmp = path.with_suffix(".pending")
    pd.to_pickle(results, tmp)
    tmp.replace(path)


def factual_run(domain, workers):
    from concurrent.futures import ProcessPoolExecutor
    from itertools import islice

    from hierarchical_world_model.comparison import compliant_factual as factual

    if domain in train.BLIND_DOMAINS:
        require_seam()
        for target in train.BLIND_DOMAINS:
            verify_parity(target)
    torch.set_num_threads(1)
    dest = folder(domain)
    config = chosen(domain)
    (dest / "factual").mkdir(exist_ok=True)
    old = val.folder(domain)
    archive = pd.read_csv(old / "factual_windows.csv.gz")
    base = archive[archive["mode"] == "R"].set_index("window", verify_integrity=True)
    assert len(base) == factual.SIZES[domain]
    size = 48 if domain == "highD" else 16
    freeze(
        dest / "factual_design.json",
        dict(
            evaluation=train.scope_label(domain),
            windows=len(base),
            rule=sha256(dest / "rule.json"),
            script=sha256(Path(factual.__file__)),
            source=sha256(old / "factual_windows.csv.gz"),
            hist=sha256(old / "factual_histograms.npz"),
            archive=list(ARCHIVE.values()),
            rerun=list(NEW),
            steady="tracking ADE <= 1 m",
            batch=size,
        ),
    )
    threshold = factual.rt.thresholds(domain)[0]
    high = domain == "highD"
    src = (
        iter(list(factual.w.high_inputs("test")))
        if high
        else factual.w.curve_inputs(domain, "test")
    )
    pending = []
    count = 0
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(int, range(workers)))
        while jobs := list(islice(src, size)):
            for j in jobs:
                key = j["window"]
                assert base.at[key, "recording"] == j["recording_id"]
                j["steady"] = bool(base.at[key, "ade"] <= 1)
                if high:
                    assert j["steady"]
            pending.append(
                pool.submit(factual_block, (domain, count, jobs, config, threshold))
            )
            count += 1
            if len(pending) >= workers * 3:
                pending.pop(0).result()
            if count % 20 == 0:
                print(domain, "factual", count * size, flush=True)
        for p in pending:
            p.result()
    consolidate_factual(domain, archive)


def consolidate_factual(domain, archive=None):
    from hierarchical_world_model.comparison import compliant_factual as factual

    dest = folder(domain)
    if archive is None:
        archive = pd.read_csv(val.folder(domain) / "factual_windows.csv.gz")
    frame = archive[archive["mode"].isin(ARCHIVE)].copy()
    frame["method"] = frame["mode"].map(ARCHIVE)
    frame = frame.set_index(["window", "method"], verify_integrity=True)
    recs = np.array(train.partition(domain)["test"])
    rec_idx = {r: i for i, r in enumerate(recs)}
    names = ["自然实录观测", *ARCHIVE.values(), *NEW]
    hist = {}
    with np.load(val.folder(domain) / "factual_histograms.npz") as z:
        np.testing.assert_array_equal(recs, z["recordings"])
        for feature in factual.FEATURES:
            bins = z["counts_" + feature]
            arr = np.zeros((2, len(recs), len(names), bins.shape[-1]), np.int64)
            for key, name in ARCHIVE.items():
                arr[:, :, names.index(name)] = bins[:, list(z["modes"]).index(key)]
            hist[feature] = arr
    rows = []
    for block in sorted((dest / "factual").glob("*.pkl")):
        for r in pd.read_pickle(block):
            uid = r["window"]
            idx = rec_idx[r["recording"]]
            use = slice(0, 2 if r["steady"] else 1)
            for feature, c in r["real"].items():
                hist[feature][use, idx, 0] += c
            for name, (metrics, counts) in r["rows"].items():
                rows.append(
                    dict(window=uid, recording=r["recording"], method=name, **metrics)
                )
                for feature, c in counts.items():
                    hist[feature][use, idx, names.index(name)] += c
            for name, (ade, fde, counts) in r.get("complement", {}).items():
                np.testing.assert_allclose(
                    frame.loc[(uid, name), ["ade", "fde"]].to_numpy(float),
                    np.array([ade, fde], float),
                    rtol=1e-6,
                    atol=1e-7,
                    equal_nan=True,
                )
                for feature, c in counts.items():
                    hist[feature][1, idx, names.index(name)] -= c
    with np.load(val.folder(domain) / "factual_histograms.npz") as z:
        for feature, arr in hist.items():
            np.testing.assert_array_equal(
                arr[0, :, 0], z["counts_" + feature][:, list(z["modes"]).index("real")]
            )
            assert arr.min() >= 0
    raw = pd.concat([frame.reset_index(), pd.DataFrame(rows)], ignore_index=True)
    assert raw.groupby("window").method.nunique().eq(len(names) - 1).all()
    assert len(raw) == factual.SIZES[domain] * (len(names) - 1)
    stable = raw[raw.method == ARCHIVE["R"]].set_index("window").ade.le(1.0)
    raw["steady"] = raw.window.map(stable)
    raw["evaluation"] = train.scope_label(domain)
    raw[
        [
            "window",
            "recording",
            "evaluation",
            "steady",
            "method",
            "available",
            "valid",
            "npc",
            "ade",
            "fde",
            "contact",
            "background",
            "ego_exit",
            "npc_exit",
            "switches",
            "conflict_triggers",
            "auxiliary_only",
        ]
    ].to_csv(dest / "factual_windows.csv.gz", index=False)
    np.savez_compressed(
        dest / "factual_histograms.npz", recordings=recs, methods=names, **hist
    )


def spatial_pair(task):
    from hierarchical_world_model.comparison import compliant_spatial as spatial

    domain, uid, rec, inputs, config = task
    start = int(rec["stimulus_frame"])
    i = int(rec["target_slot"])
    if domain == "rounD":
        ring = spatial.ring
        event, noise = inputs
        cfg, limits, role, decoder = ring.configuration()
        scene, state, _ = ring.observation(event, ring.graph())
        ref = ring.anchored_reference(scene, noise, cfg, decoder)
        assets = ring.assets(cfg, limits)

        def replay(stimulated):
            return ring.execute(
                scene,
                ref,
                state,
                assets,
                role,
                ring.selected_roles(),
                script=(rec["script"], start) if stimulated else None,
            )

    else:
        spec, packed, ref, assets = inputs
        scene = spatial.lane.restore_scene(spatial.lane.load_graph(spec), packed)

        def replay(stimulated):
            stimulus = (
                ("spatial_negative", start, i, 0.0)
                if stimulated
                else ("neutral", 150, i, 0.0)
            )
            return spatial.lane.replay(scene, ref, assets, "selective", stimulus)

    rows = []
    with spatial.memoize(scene):
        for name, rule in variants(domain, config).items():
            with gate(domain, rule):
                neutral = replay(False)
                active = replay(True)
            prefix = np.array_equal(
                neutral.trace[: start + 1], active.trace[: start + 1]
            )
            before = spatial.ring.first_switch(
                neutral, i, start if domain == "rounD" else 0
            )
            after = spatial.ring.first_switch(active, i, start)
            added = after >= 0 and before < 0
            event = next(
                (x for x in active.takeovers if x["slot"] == i and x["frame"] == after),
                {},
            )
            cf = bool(added and event.get("paired"))
            aux = bool(
                added
                and (
                    event.get("following_support", 0) or event.get("release_support", 0)
                )
            )
            if name != EMP:
                assert added == (cf or aux)
            rows.append(
                dict(
                    window=uid,
                    recording=rec["recording_id"],
                    method=name,
                    slot=i,
                    stimulus=start,
                    prefix=prefix,
                    neutral=before,
                    stimulated=after,
                    added=added,
                    archived=rec["archived"],
                    conflict=cf if name != EMP else None,
                    auxiliary_only=aux and not cf if name != EMP else None,
                    coincident=cf and aux if name != EMP else None,
                    physical_steps=neutral.frame + active.frame,
                )
            )
    by_name = {r["method"]: r for r in rows}
    for r in rows:
        r["absent_nominal"] = r["added"] and not by_name[NOM]["added"]
        r["absent_point"] = r["added"] and not by_name[POINT]["added"]
    return rows


def spatial_run(domain="exiD", workers=12):
    from concurrent.futures import ProcessPoolExecutor

    from hierarchical_world_model.comparison import compliant_spatial as spatial

    torch.set_num_threads(1)
    if isinstance(domain, int):
        domain, workers = "exiD", domain
    expected = SPATIAL_SIZE[domain]
    archive = folder(domain) / "spatial.csv.gz"
    if archive.exists():
        raise FileExistsError(archive)
    config = chosen(domain)
    dest = folder(domain) / "spatial"
    dest.mkdir(exist_ok=True)
    with patch.object(val, "folder", folder):
        records = spatial.roster(domain)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(int, range(workers)))
        source = (
            spatial.ring_inputs(records)
            if domain == "rounD"
            else spatial.lane_inputs(domain, records)
        )
        jobs = [(domain, *job, config) for job in source]
        assert len(jobs) == len(records) == expected
        for j in range(0, len(jobs), 48):
            path = dest / f"{j:04}.csv"
            if path.exists():
                continue
            results = list(pool.map(spatial_pair, jobs[j : j + 48]))
            tmp = path.with_suffix(".pending")
            pd.DataFrame([r for group in results for r in group]).to_csv(
                tmp, index=False
            )
            tmp.replace(path)
            print(domain, "spatial", j + len(results), flush=True)
    files = [dest / f"{j:04}.csv" for j in range(0, expected, 48)]
    frame = pd.concat(pd.read_csv(p) for p in files)
    if len(frame) != expected * 6 or frame.duplicated(["window", "method"]).any():
        raise ValueError(f"空间负对照窗口不完整 {dest}")
    seal_batches(files, archive)
    dest.rmdir()


PLANNERS = (("highD", "carl"), ("highD", "diffusion_planner"), ("exiD", "carl"))
BLIND_PLANNERS = (("rounD", "flow_planner"), ("inD", "vector_planner"))
LABELS = {
    "carl": "CaRL",
    "diffusion_planner": "Diffusion Planner",
    "flow_planner": "Flow-Planner",
    "vector_planner": "VectorPlanner",
}
STRATA = ("全集", "全程参考轨迹跟踪平均位移误差不超过 1 米")
FEATURES = {
    "speed": "速度",
    "acceleration": "加速度",
    "gap": "净距",
    "headway": "车头时距",
    "ttc": "有限碰撞时间",
}


def factual_summary(domain):
    from ads.comparison.intervals import Clusters, interval

    dest = folder(domain)
    raw = pd.read_csv(dest / "factual_windows.csv.gz")
    errors = []
    jsd = []
    with np.load(dest / "factual_histograms.npz") as z:
        clusters = Clusters(raw.recording, domain, "conformal_factual")
        np.testing.assert_array_equal(z["recordings"], clusters.ids)
        for i, label in enumerate(STRATA):
            sub = raw[raw.steady] if i else raw
            static = sub[sub.method == STATIC].set_index("window")
            for j, name in enumerate(z["methods"][1:], 1):
                data = (
                    sub[sub.method == name]
                    .set_index("window", verify_integrity=True)
                    .loc[static.index]
                    .copy()
                )
                assert data.recording.equals(static.recording)
                fields = dict(
                    domain=domain,
                    evaluation=train.scope_label(domain),
                    stratum=label,
                    method=name,
                )
                row = dict(
                    **fields,
                    windows=len(data),
                    scored=data.ade.count(),
                    npc=data.npc.sum(),
                    handovers=data.switches.sum(min_count=1),
                    windows_switched=(
                        (data.switches > 0).sum()
                        if data.switches.notna().any()
                        else np.nan
                    ),
                    conflict=data.conflict_triggers.sum(min_count=1),
                    auxiliary_only=data.auxiliary_only.sum(min_count=1),
                    npc_exit=data.npc_exit.sum(),
                    ego_exit=data.ego_exit.sum(),
                    contacts=data.contact.sum(),
                )
                for key in ("ade", "fde"):
                    data[key + "_minus_static"] = data[key] - static[key]
                names = ["ade", "fde", "ade_minus_static", "fde_minus_static"]
                boot = clusters.means(data, "recording", names)
                for key in names:
                    row[key] = data[key].mean()
                    row[key + "_lo"], row[key + "_hi"] = interval(boot[key])
                errors.append(row)
                for key, feature in FEATURES.items():
                    hist = z[key][i]
                    p, q = hist[:, 0], hist[:, j]
                    lo, hi = interval(
                        divergence(clusters.weights @ p, clusters.weights @ q)
                    )
                    jsd.append(
                        dict(
                            **fields,
                            feature=feature,
                            observations=p.sum(),
                            simulated=q.sum(),
                            jsd_nats=divergence(p.sum(0), q.sum(0)),
                            lo=lo,
                            hi=hi,
                        )
                    )
    return pd.DataFrame(errors), pd.DataFrame(jsd)


def mechanism_summary(planners=PLANNERS):
    rows = []
    for domain, planner in planners:
        raw = mechanism_csv(folder(domain) / f"{planner}.csv.gz")
        archived = mechanism_csv(val.folder(domain) / f"{planner}.csv.gz")
        static = archived[
            (archived.arm == "Paired-Emp") & (archived.policy == "Base")
        ].set_index("instance", verify_integrity=True)
        emp = raw[raw.method == EMP].set_index("instance", verify_integrity=True)
        assert len(emp) == emp.root.nunique() == 1024
        base = (
            raw[(raw.method == MAIN) & (raw.policy == "Base")]
            .set_index("instance")
            .loc[emp.index]
        )
        for (name, policy), data in raw.groupby(["method", "policy"], sort=False):
            x = data.set_index("instance", verify_integrity=True).loc[emp.index]
            assert len(data) == 1024 and x.root.equals(emp.root)
            assert x.violation.equals(x.collision | x.offroad)
            added = x.collision & ~emp.collision
            changed = x.violation.astype(int) - base.violation.astype(int)
            known = x.target > 0
            comparable = policy == "Base"
            old = static.loc[x.index] if name == STATIC else None
            if old is not None:
                assert x.root.equals(old.root)
            rows.append(
                dict(
                    domain=domain,
                    planner=LABELS[planner],
                    method=name,
                    policy="Continuation B" if policy == "B" else policy,
                    scenarios=len(data),
                    steps=x.physical_steps.sum(),
                    invalid=(~x.world_valid_prefix).sum(),
                    collisions=x.collision.sum(),
                    offroad=x.offroad.sum(),
                    violations=x.violation.sum(),
                    delta_vs_base_pp=100 * changed.mean() if name == MAIN else None,
                    added_violations=(changed > 0).sum() if name == MAIN else None,
                    removed_violations=(changed < 0).sum() if name == MAIN else None,
                    new_collisions=added.sum() if comparable else None,
                    removed_collisions=(
                        (emp.collision & ~x.collision).sum() if comparable else None
                    ),
                    missed=(
                        (added & known & (x.target_at < 0)).sum()
                        if comparable
                        else None
                    ),
                    unknown_target=(added & ~known).sum() if comparable else None,
                    all_collisions_without_prior_transfer=(
                        x.collision & known & (x.target_at < 0)
                    ).sum(),
                    late=(
                        (
                            added
                            & known
                            & (x.emp_target_at >= 0)
                            & (x.target_at > x.emp_target_at)
                        ).sum()
                        if comparable
                        else None
                    ),
                    handovers=x.handovers.sum(),
                    conflict=x.cf_triggers.sum() if name != EMP else None,
                    auxiliary_only=x.auxiliary_only.sum(min_count=1),
                    archive_differences=(
                        int((x.archive_match.eq(False)).sum())
                        if name == EMP
                        else (
                            int(
                                (
                                    (x.collision != old.collision)
                                    | (x.offroad != old.offroad)
                                    | (x.handovers != old.handovers)
                                ).sum()
                            )
                            if old is not None
                            else None
                        )
                    ),
                    seconds=x.batch_share_s.mean(),
                    wall_ratio=x.batch_share_s.mean() / emp.batch_share_s.mean(),
                )
            )
    return pd.DataFrame(rows)


def spatial_summary(domain="exiD"):
    raw = pd.read_csv(folder(domain) / "spatial.csv.gz")
    old = pd.read_csv(val.folder(domain) / "spatial.csv.gz")
    design = json.loads((folder(domain) / "spatial_design.json").read_text())
    static = old[old.arm == "Paired-Emp"].set_index("window", verify_integrity=True)
    rows = []
    for name, x in raw.groupby("method", sort=False):
        assert len(x) == x.window.nunique() == SPATIAL_SIZE[domain]
        row = dict(
            method=name,
            evaluation=train.scope_label(domain),
            proposed=design["proposed"],
            eligible=len(x),
            prefix_equal=x.prefix.sum(),
            physical_steps=x.physical_steps.sum(),
            archive_differences=(
                (x.added != x.archived).sum()
                if name == EMP
                else (
                    (
                        x.added.to_numpy() != static.loc[x.window, "added"].to_numpy()
                    ).sum()
                    if name == STATIC
                    else None
                )
            ),
        )
        for field in (
            "added",
            "conflict",
            "auxiliary_only",
            "coincident",
            "absent_nominal",
            "absent_point",
        ):
            row[field] = x[field].sum(min_count=1)
        if name != EMP:
            row["conflict_absent_nominal"] = (
                x.conflict.eq(True) & x.absent_nominal
            ).sum()
            row["conflict_absent_point"] = (x.conflict.eq(True) & x.absent_point).sum()
        rows.append(row)
    return pd.DataFrame(rows)


def missed_cases(planners=PLANNERS):
    """Trace every newly untransferred collision to the same seed in all controls."""
    rows = []
    for domain, planner in planners:
        data = mechanism_csv(folder(domain) / f"{planner}.csv.gz")
        base = data[data.policy == "Base"].copy()
        emp = base[base.method == EMP].set_index("instance")
        base["new_miss"] = (
            base.collision
            & ~base.instance.map(emp.collision)
            & (base.target > 0)
            & (base.target_at < 0)
        )
        ids = base[base.new_miss & base.method.isin([MAIN, STATIC])].instance
        rows.append(
            base[base.instance.isin(ids)].assign(domain=domain, planner=LABELS[planner])
        )
    return pd.concat(rows)[
        [
            "domain",
            "planner",
            "instance",
            "root",
            "method",
            "collision",
            "offroad",
            "new_miss",
            "target",
            "target_at",
            "handovers",
            "physical_steps",
        ]
    ]


def _identity_inputs(domain):
    """Bind the offline Val replay to the archived rule, split and kernel."""
    dest = folder(domain)
    lock = dest / "conformal_protocol.json"
    spec = json.loads(lock.read_text())
    rule_path = dest / "rule.json"
    rule = json.loads(rule_path.read_text())
    if (
        spec["domain"] != domain
        or spec["seed"] != SEED
        or rule["protocol"] != sha256(lock)
        or sha256(rule_path) != json.loads((dest / "factual_design.json").read_text())["rule"]
    ):
        raise ValueError(f"{domain} 共形规则与冻结协议不符")
    for path in (
        dest / "training.json",
        dest / "calibration.json",
        dest / "predictor.pt",
        dest.parent / "branches/roster.csv",
        Path(fc.__file__),
    ):
        recorded = [v for k, v in spec["sources"].items() if Path(k).name == path.name]
        if recorded != [sha256(path)]:
            raise ValueError(f"恒等性复核输入摘要不符 {path}")
    split = json.loads((dest / "training.json").read_text())["recordings"]
    if split != train.partition(domain):
        raise ValueError(f"{domain} 共形录像划分不符")
    config = Config(**rule["config"])
    calibration = json.loads((dest / "calibration.json").read_text())
    quantiles = {r["alpha_pct"]: r["q"] for r in calibration["quantiles"]}
    if (
        calibration["domain"] != domain
        or calibration["weights"] != sha256(dest / "predictor.pt")
        or config.q != quantiles.get(config.alpha_pct)
        or [config.alpha_pct, config.eta] not in spec["grid"]
        or config.steps != spec["steps"]
        or config.single
    ):
        raise ValueError(f"{domain} 共形规则与校准不符")
    return config, split["val"]


def save_identity_inputs(domain):
    """Extract the original adjacent pairs used by the frozen identity replay."""
    _, records = _identity_inputs(domain)
    for rec in records:
        dest = folder(domain) / f"val_{rec:02}_identity.npz"
        with np.load(folder(domain) / f"val_{rec:02}_scores.npz") as scores:
            adjacent = np.flatnonzero(scores["adjacent"])
            sample = np.random.default_rng(SEED + rec).permutation(adjacent)[:512]
            np.testing.assert_array_equal(sample, scores["sample"])
            pairs = {
                key: scores[key]
                for key in ("pred_ego", "true_other", "size_ego", "size_other")
            }
            if any(len(data) != len(sample) for data in pairs.values()):
                raise ValueError(f"{domain} Val {rec} 车对与抽样索引不一致")
            pairs.update(sample=sample, identity=scores["identity"][sample])
        with dest.open("xb") as output:
            np.savez_compressed(output, **pairs)


def identity_audit(domain):
    """Replay the frozen Val pairs without running a new panel."""
    config, records = _identity_inputs(domain)
    total = failed = 0
    for rec in records:
        with np.load(folder(domain) / f"val_{rec:02}_identity.npz") as z:
            for a, b, u, v in zip(
                z["pred_ego"],
                z["true_other"],
                z["size_ego"],
                z["size_other"],
                strict=True,
            ):
                for k in range(len(a)):
                    total += 1
                    ak = a[k : k + 1]
                    bk = b[k : k + 1]
                    failed += int(
                        fc.conflict(ak, ak, bk, u, v, config.q, config.eta, False)
                        or fc.following_pressure(
                            ak, ak, bk, u, v, 20.0, config.q, False
                        )
                        or fc.release_conflict(
                            ak, ak, bk, u, v, ((bk[0, :3], bk[0, :3], 1.5),)
                        )
                    )
    assert total
    return total, failed


def save_identity(domain):
    chosen(domain)
    total, failed = identity_audit(domain)
    result = dict(domain=domain, val_adjacent_nodes=total, false_triggers=failed)
    pd.DataFrame([result]).to_csv(
        folder(domain) / "identity.csv", index=False, mode="x"
    )
    print(result)


def blind_inputs(domain):
    dest = folder(domain)
    rule = chosen(domain)
    coverage = pd.read_csv(dest / "coverage.csv", float_precision="round_trip")
    coverage["selected"] = coverage.alpha_pct.eq(rule.alpha_pct)
    validation = pd.read_csv(
        dest / "validation.csv", float_precision="round_trip"
    ).rename(columns={"arm": "method"})
    identity = pd.read_csv(dest / "identity.csv")
    spatial = spatial_summary(domain).assign(domain=domain)
    return dict(
        coverage=coverage, validation=validation, identity=identity, spatial=spatial
    )


def fast_check_blind():
    rows = []
    for domain in train.BLIND_DOMAINS:
        data = blind_inputs(domain)
        coverage = data["coverage"].query("selected").squeeze(axis=0)
        main = (
            data["validation"]
            .query("method == @MAIN and horizon_s == 1.6")
            .squeeze(axis=0)
        )
        identity = data["identity"].iloc[0]
        spatial = data["spatial"].set_index("method").loc[MAIN]
        assert (
            main.windows == VAL_SIZE[domain]
            and spatial.eligible == SPATIAL_SIZE[domain]
        )
        checks = dict(
            Gate1_Calibration=(
                abs(coverage.coverage - 1 + coverage.alpha_pct / 100) <= 0.02
                and coverage.delta_hi < 0
                and abs(coverage.coverage - coverage.matched_coverage) < 1e-6
                and coverage.parallel > 0
                and coverage.directional <= coverage.omnidirectional
                and coverage.directional - coverage.point <= 0.01 * coverage.parallel
            ),
            Gate2_Identity_Seam=(
                identity.val_adjacent_nodes > 0
                and identity.false_triggers == 0
                and main.prefix_equal
                and main.max_switch_error_m < 0.0004
                and spatial.prefix_equal == spatial.eligible
            ),
            Gate3_Spatial=(
                spatial.added <= 11
                and spatial.conflict_absent_nominal <= 3
                and spatial.absent_nominal <= 3
            ),
        )
        for check, passed in checks.items():
            rows.append(
                dict(
                    domain=domain,
                    protocol_scope=train.scope_label(domain),
                    check=check,
                    passed=passed,
                    coverage=coverage.coverage,
                    delta_hi=coverage.delta_hi,
                    false_triggers=identity.false_triggers,
                    val_adjacent_nodes=identity.val_adjacent_nodes,
                    seam_m=main.max_switch_error_m,
                    val_prefix=main.prefix_equal,
                    spatial_prefix=spatial.prefix_equal,
                    eligible=spatial.eligible,
                    added=spatial.added,
                    absent_nominal=spatial.absent_nominal,
                    conflict_absent_nominal=spatial.conflict_absent_nominal,
                )
            )
    BLIND_TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(BLIND_TABLES / "fast_check_blind.csv", index=False)
    require_seam()


def blind_report():
    require_seam()
    mechanism = mechanism_summary(BLIND_PLANNERS)
    missed = missed_cases(BLIND_PLANNERS)
    tables = {}
    for domain in train.BLIND_DOMAINS:
        data = blind_inputs(domain)
        data["factual_accuracy"], data["marginal_jsd"] = factual_summary(domain)
        data["mechanism"] = mechanism[mechanism.domain == domain]
        data["blind_gates"] = assess(**data, blind_domain=domain).assign(
            domain=domain
        )
        data["missed_cases"] = missed[missed.domain == domain]
        for name, frame in data.items():
            if name not in tables:
                source = "gates" if name == "blind_gates" else name
                sealed = pd.read_csv(
                    TABLES / f"{source}.csv",
                    float_precision="round_trip",
                    dtype={"instance": str, "root": str},
                )
                if name == "spatial":
                    sealed["domain"] = "exiD"
                if name == "blind_gates":
                    sealed["domain"] = "highD+exiD"
                tables[name] = [sealed.assign(protocol_scope=train.LABEL)]
            tables[name].append(frame.assign(protocol_scope=train.scope_label(domain)))
    output = {
        name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()
    }
    assert output["spatial"].query("method == @MAIN").eligible.sum() == 2152
    assert (
        output["factual_accuracy"]
        .query("method == @MAIN and stratum == '全集'")
        .windows.sum()
        == 38511
    )
    assert (
        output["mechanism"]
        .query("method == @MAIN and policy == 'Base'")
        .scenarios.sum()
        == 5120
    )
    for name, frame in output.items():
        frame.to_csv(BLIND_TABLES / f"{name}.csv", index=False)


def fast_check():
    """Verify Gate 1, Gate 2, Val behavior, and exiD Spatial 804 before running mechanism/factual."""
    calibration = []
    validation = []
    identities = []
    for domain in train.DOMAINS:
        dest = folder(domain)
        rule = chosen(domain)
        c = pd.read_csv(dest / "coverage.csv")
        c["selected"] = c.alpha_pct.eq(rule.alpha_pct)
        calibration.append(c)
        validation.append(
            pd.read_csv(dest / "validation.csv").rename(columns={"arm": "method"})
        )
        total, errors = identity_audit(domain)
        identities.append(
            dict(domain=domain, val_adjacent_nodes=total, false_triggers=errors)
        )
    cov = pd.concat(calibration)
    c = cov[cov.selected]
    val_df = pd.concat(validation)
    v = val_df[(val_df.method == MAIN) & (val_df.horizon_s == 1.6)]
    sp = spatial_summary()
    s = sp.set_index("method").loc[MAIN]
    id_df = pd.DataFrame(identities)
    checks = [
        (
            "Gate1_Calibration",
            bool(
                ((c.coverage - 1 + c.alpha_pct / 100).abs() <= 0.02).all()
                and (
                    (c.delta_hi < 0) & ((c.coverage - c.matched_coverage).abs() < 1e-6)
                ).all()
                and (
                    (c.parallel > 0)
                    & (c.directional <= c.omnidirectional)
                    & (c.directional - c.point <= 0.01 * c.parallel)
                ).all()
            ),
            " | ".join(
                f"{x.domain} cov={x.coverage:.4%}, margin={x.margin_m:.4f}/{x.static_matched_m:.4f}, 1D/2D={x.directional}/{x.omnidirectional}/{x.parallel}"
                for x in c.itertuples()
            ),
        ),
        (
            "Gate2_Identity_Seam",
            bool(
                id_df.false_triggers.sum() == 0
                and v.prefix_equal.all()
                and s.prefix_equal == 804
                and (v.max_switch_error_m < 0.0004).all()
            ),
            f"id_err={id_df.false_triggers.sum()}/{id_df.val_adjacent_nodes.sum()} | "
            + " | ".join(
                f"{x.domain} val(neutral={x.neutral},script={x.script},spat={x.spatial_added},seam={x.max_switch_error_m:.6f})"
                for x in v.itertuples()
            ),
        ),
        (
            "Gate3_Spatial_804",
            bool(
                s.added <= 11
                and s.conflict_absent_nominal <= 3
                and s.absent_nominal <= 3
            ),
            f"exiD spatial total={s.added}/804, cf={s.conflict}, aux={s.auxiliary_only}, absent_nom={s.absent_nominal}",
        ),
    ]
    out = pd.DataFrame(checks, columns=["check", "passed", "measurements"])
    TABLES.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLES / "fast_check.csv", index=False)
    print(out.to_string(index=False))
    return out


def report():
    TABLES.mkdir(parents=True, exist_ok=True)
    calibration = []
    validation = []
    accuracy = []
    marginal = []
    identities = []
    for domain in train.DOMAINS:
        dest = folder(domain)
        rule = chosen(domain)
        c = pd.read_csv(dest / "coverage.csv")
        c["selected"] = c.alpha_pct.eq(rule.alpha_pct)
        calibration.append(c)
        validation.append(
            pd.read_csv(dest / "validation.csv").rename(columns={"arm": "method"})
        )
        total, errors = identity_audit(domain)
        identities.append(
            dict(domain=domain, val_adjacent_nodes=total, false_triggers=errors)
        )
        acc, js = factual_summary(domain)
        accuracy.append(acc)
        marginal.append(js)
    tables = dict(
        coverage=pd.concat(calibration),
        validation=pd.concat(validation),
        identity=pd.DataFrame(identities),
        factual_accuracy=pd.concat(accuracy),
        marginal_jsd=pd.concat(marginal),
        spatial=spatial_summary(),
        mechanism=mechanism_summary(),
        missed_cases=missed_cases(),
    )
    for name, frame in tables.items():
        frame.to_csv(TABLES / f"{name}.csv", index=False)
    checks = assess(**{k: v for k, v in tables.items() if k != "missed_cases"})
    checks.to_csv(TABLES / "gates.csv", index=False)
    print(checks.to_string(index=False))
    figures(tables)


def assess(
    coverage,
    validation,
    identity,
    factual_accuracy,
    marginal_jsd,
    spatial,
    mechanism,
    blind_domain=None,
):
    checks = []

    def add(number, label, conditions, evidence):
        checks.append(
            dict(
                gate=number,
                criterion=label,
                passed=all(conditions.values()),
                failed_checks="、".join(k for k, v in conditions.items() if not v),
                measurements=evidence,
            )
        )

    c = coverage[coverage.selected]
    domains = (blind_domain,) if blind_domain else train.DOMAINS
    spatial_domain = blind_domain or "exiD"
    expected = SPATIAL_SIZE[spatial_domain]
    assert set(c.domain) == set(domains) and len(c) == len(domains)
    add(
        1,
        "定向共形校准与包络紧致性",
        dict(
            覆盖率=((c.coverage - 1 + c.alpha_pct / 100).abs() <= 0.02).all(),
            同覆盖紧致度=(
                (c.delta_hi < 0) & ((c.coverage - c.matched_coverage).abs() < 1.0e-6)
            ).all(),
            邻道误触发=(
                (c.parallel > 0)
                & (c.directional <= c.omnidirectional)
                & (c.directional - c.point <= 0.01 * c.parallel)
            ).all(),
        ),
        " | ".join(
            f"{x.domain} {x.coverage:.4%}, {x.margin_m:.5f}/{x.static_matched_m:.5f} m, 一维/二维 {x.directional}/{x.omnidirectional} 共 {x.parallel}"
            for x in c.itertuples()
        ),
    )
    v = validation[(validation.method == MAIN) & (validation.horizon_s == 1.6)]
    assert v.windows.tolist() == [VAL_SIZE[domain] for domain in domains]
    s = spatial.set_index("method")
    add(
        2,
        "因果零误触发与接缝连续性",
        dict(
            恒等判据=identity.false_triggers.sum() == 0,
            刺激前一致=v.prefix_equal.all() and s.at[MAIN, "prefix_equal"] == expected,
            接缝=(v.max_switch_error_m < 0.0004).all(),
        ),
        f"恒等误触发 {identity.false_triggers.sum()}/{identity.val_adjacent_nodes.sum()}, 前缀一致 {v.prefix_equal.all()}, 空间前缀 {s.at[MAIN,'prefix_equal']}/{expected}, "
        + " | ".join(
            f"{x.domain} {x.max_switch_error_m:.9f} m" for x in v.itertuples()
        ),
    )
    x = s.loc[MAIN]
    conditions = dict(
        空间总量=x.added <= 11,
        反事实净新增=x.conflict_absent_nominal <= 3 and x.absent_nominal <= 3,
    )
    details = [
        f"{spatial_domain} 总数 {x.added}/{expected}, 反事实 {x.conflict}, 辅助 {x.auxiliary_only}, 标称未触发 {x.absent_nominal}"
    ]
    for (domain, label), block in factual_accuracy.groupby(["domain", "stratum"]):
        a = block.set_index("method")
        j = marginal_jsd[
            (marginal_jsd.domain == domain) & (marginal_jsd.stratum == label)
        ]
        assert j.groupby("method").size().eq(5).all()
        js = j.groupby("method").jsd_nats.mean()
        which = domain + ("稳态" if label == STRATA[1] else "全集")
        for key in ("ade", "fde"):
            conditions[which + key.upper()] = a.at[MAIN, key] <= a.at[STATIC, key]
        conditions[which + "越界"] = a.at[MAIN, "npc_exit"] <= max(
            a.at[EMP, "npc_exit"], a.at[ARCHIVE["R"], "npc_exit"]
        )
        conditions[which + "分布"] = js[MAIN] < min(
            js[ARCHIVE["A"]], js[ARCHIVE["Route-IDM"]]
        )
        if label == STRATA[1]:
            conditions[which + "误移交"] = (
                a.at[MAIN, "handovers"] < a.at[STATIC, "handovers"]
            )
        details.append(
            f"{which} n={a.at[MAIN,'windows']}, ADE/FDE {a.at[MAIN,'ade']:.7f}/{a.at[MAIN,'fde']:.7f} m, 移交 {a.at[MAIN,'handovers']:.0f}/{a.at[STATIC,'handovers']:.0f}"
        )
    add(3, "负对照拆解与分层事实精度", conditions, " | ".join(details))
    panel = mechanism[mechanism.policy == "Base"]
    m = panel[panel.method == MAIN].set_index(["domain", "planner"])
    old = panel[panel.method == STATIC].set_index(["domain", "planner"]).loc[m.index]
    assert len(m) == (1 if blind_domain else 3) and m.scenarios.eq(1024).all()
    p = mechanism[
        (mechanism.planner == "Diffusion Planner") & (mechanism.method == MAIN)
    ].set_index("policy")
    add(
        4,
        "机制集零漏判与排序稳定",
        dict(
            碰撞上限=(m.collisions <= old.collisions).all(),
            新增碰撞漏移交=(m.missed <= old.missed).all(),
            目标可识别=m.unknown_target.sum() == 0,
            策略排序=blind_domain is not None
            or p.at["conservative", "violations"]
            > p.at["Base", "violations"]
            > p.at["Continuation B", "violations"],
        ),
        " | ".join(
            f"{d} {a} 碰撞 {r.collisions:.0f}/{old.at[(d,a),'collisions']}, 漏 {r.missed:.0f}/{old.at[(d,a),'missed']:.0f}"
            for (d, a), r in m.iterrows()
        )
        + (
            " | 策略排序不适用"
            if blind_domain
            else f" | 违规 Base/conservative/Continuation B {p.at['Base','violations']}/{p.at['conservative','violations']}/{p.at['Continuation B','violations']}"
        ),
    )
    h = validation[validation.method == MAIN].sort_values(["domain", "horizon_s"])
    add(
        5,
        "效率上限与视界稳健",
        dict(
            墙钟目标=(m.wall_ratio <= 1.2).all(),
            墙钟红线=(m.wall_ratio <= 1.5).all(),
            视界复核=all(
                h[h.domain == d].horizon_s.tolist() == [1.0, 1.6, 2.0] for d in domains
            ),
        ),
        " | ".join(f"{d} {a} {r.wall_ratio:.4f}×" for (d, a), r in m.iterrows())
        + " | "
        + " | ".join(
            f"{d} 1.0/1.6/2.0 s 刺激移交 " + "/".join(map(str, sub.script))
            for d, sub in h.groupby("domain")
        ),
    )
    return pd.DataFrame(checks)


def figures(tables):
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm

    from tools.figure_paths import save_research_figure
    from tools.plot_style import (
        PAPER_BG_NEUTRAL,
        PAPER_BLUE_DARK,
        PAPER_GRID,
        PAPER_ORANGE_DARK,
        manuscript_pyplot,
    )

    plt = manuscript_pyplot()
    blue, orange = PAPER_BLUE_DARK, PAPER_ORANGE_DARK
    data = tables["coverage"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.85), layout="constrained")
    for ax, domain in zip(axes, train.DOMAINS, strict=True):
        subset = data[data.domain == domain]
        pos = np.arange(len(subset))
        for shift, key, color, name in (
            (-0.19, "margin_m", blue, "Frenet directional conformal bound"),
            (0.19, "static_matched_m", orange, "Static codebook at matched coverage"),
        ):
            bars = ax.bar(pos + shift, subset[key], 0.36, label=name, color=color)
            ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
        ax.set_xticks(pos, [f"{100-p}%" for p in subset.alpha_pct])
        ax.set_ylim(0, 1.55 * subset[["margin_m", "static_matched_m"]].max().max())
        ax.set_title(domain, loc="left", fontweight="bold")
        ax.set_ylabel("Mean safety margin (m)")
        ax.set_xlabel("Target coverage")
        ax.legend(loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Recorded pairs after gate revision · Frozen test regression", fontsize=10
    )
    save_research_figure(fig, TABLES / "directional_margin.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), layout="constrained")
    for ax, domain in zip(axes, train.DOMAINS, strict=True):
        sub = tables["validation"]
        sub = sub[(sub.domain == domain) & (sub.method == MAIN)].sort_values(
            "horizon_s"
        )
        pos = np.arange(3)
        for shift, key, color, name in (
            (-0.19, "neutral", blue, "Neutral"),
            (0.19, "script", orange, "Stimulated"),
        ):
            bars = ax.bar(pos + shift, sub[key], 0.36, label=name, color=color)
            ax.bar_label(bars, padding=2, fontsize=8)
        ax.set_xticks(pos, [f"{v:.1f}" for v in sub.horizon_s])
        ax.set_title(
            f"{domain} · {sub.windows.iloc[0]} validation windows",
            loc="left",
            fontweight="bold",
        )
        ax.set_xlabel("Forecast horizon (s)")
        ax.set_ylabel("Transferred vehicles")
        ax.set_ylim(0, 1.4 * max(sub.script.max(), sub.neutral.max(), 1))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(ncol=2, loc="upper left")
    fig.suptitle(
        "Route-Frenet directional conformal counterfactual handover", fontsize=10
    )
    save_research_figure(fig, TABLES / "horizon_sensitivity.png")
    plt.close(fig)

    labels = {name: DISPLAY_NAMES[k] for k, name in ARCHIVE.items()}
    labels.update(
        {
            STATIC: "Static-codebook step-wise coupled two-state handover",
            NOM: DISPLAY_NAMES["Nom"],
            SINGLE: "Unpaired single-branch directional conformal handover",
            POINT: "Paired point prediction",
            MAIN: "Route-Frenet directional conformal counterfactual handover",
        }
    )
    js = tables["marginal_jsd"]
    full = js[js.stratum == STRATA[0]]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.2), layout="constrained")
    norm = PowerNorm(0.35, vmin=0.0, vmax=full.jsd_nats.max())
    cmap = LinearSegmentedColormap.from_list("distances", [PAPER_BG_NEUTRAL, blue])
    cmap.set_bad(PAPER_GRID)
    for idx, (ax, domain) in enumerate(zip(axes, train.DOMAINS, strict=True)):
        matrix = full[full.domain == domain].pivot(
            index="method", columns="feature", values="jsd_nats"
        )
        values = matrix.loc[list(labels), list(FEATURES.values())].to_numpy()
        image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
        ax.set_xticks(
            range(5),
            ["Speed", "Acceleration", "Gap", "Headway", "Finite TTC"],
            fontsize=7,
        )
        ax.set_yticks(
            range(len(labels)),
            list(labels.values()) if idx == 0 else [""] * len(labels),
            fontsize=8,
        )
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=4)
        ax.set_title(domain, fontweight="bold", pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(False)
    fig.colorbar(image, ax=axes, aspect=24, pad=0.02, label="JSD (nats)")
    fig.suptitle(
        "Six-second marginal Jensen–Shannon divergence in nats · Frozen test regression after gate revision",
        fontsize=10,
    )
    save_research_figure(fig, TABLES / "marginal_divergence.png")
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(1)
    action, *args = sys.argv[1:]
    if action == "validate":
        validate(*args)
    elif action == "identity_inputs":
        save_identity_inputs(*args)
    elif action == "identity":
        save_identity(*args)
    elif action == "fast_check_blind":
        fast_check_blind()
    elif action == "parity":
        mechanism(args[0], int(args[1]), sanity=True)
    elif action == "blind_report":
        blind_report()
    elif action == "mechanism":
        mechanism(args[0], int(args[1]))
    elif action == "spatial":
        spatial_run(args[0] if len(args) == 2 else "exiD", int(args[-1]))
    elif action == "fast_check":
        fast_check()
    elif action == "factual":
        factual_run(args[0], int(args[1]))
    elif action == "report":
        report()
    else:
        raise ValueError(action)
