"""Controlled Benchmark B interventions. Run from the repository root with -m.

Assignments precede truncation. Only the four physical rollouts are charged.
Replay decisions see causal snapshots of the unresponsive branch. A contact,
observed closing headway or conflict-zone encounter starts a pair episode.
No response or alarm can truncate another detector's history.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from numba import njit

from ads.common.instances import array_hash
from ads.comparison import paired_mechanism as source
from ads.comparison import submission_audit
from hierarchical_world_model.comparison import deepening_final as fin
from hierarchical_world_model.comparison import deepening_upgrades as upgrades
from hierarchical_world_model.comparison import path_control
from hierarchical_world_model.comparison.deepening_pillars import _ego_stimulus_cmd
from hierarchical_world_model.exid_ind import curved_world, paired_control
from hierarchical_world_model.rounD import world as ring
from hierarchical_world_model.src import deepening_cascade as cascade
from hierarchical_world_model.src import frenet_conformal as fc
from hierarchical_world_model.src import style_autonomous as policy
from hierarchical_world_model.src.frenet_conformal import conflict as spatial_guard
from hierarchical_world_model.src.takeover import TakeoverController
from process_dataset.shared.contact_time import distance

BOX = {"highD": 4.649102, "exiD": 2.804396, "rounD": 4.386408, "inD": 4.829464}
EARLY = {"highD": 256, "exiD": 215, "rounD": 52, "inD": 265}
BRANCHES = ("nominal", "no_response", "hop1", "hop2")
DETECTORS = ("box_q", "directional", "dual", "litsim")
ANCHOR, DURATION, END, HORIZON = 40, 30, 149, 40
SEED = 20260926
CHUNK = 4
ROOT = Path(__file__).resolve().parents[2] / "results/hierarchical_world_model"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data, encoding="utf8")
    os.replace(tmp, path)


def write_table(path, rows):
    atomic(path, pd.DataFrame(rows).to_csv(index=False))


def truth_table():
    # Binary-exact offsets keep D at the actual floating point thresholds.
    cases = []
    for delta in (0.349999, 0.35, 0.350001):
        for lower in (-1e-6, 0.0, 1e-6):
            cases.append((0.125 + delta, 0.125, 0.0, lower, 0.125))
    for delta in (0.019999, 0.02, 0.020001):
        cases.append((delta, 0.0, 0.0, 0.0, 1 / 128))
    for p in (0.019999, 0.02, 0.020001):
        cases.append((0.0, 0.0, p, 0.0, 1.0))
    cases.extend(
        [
            (-0.50, -0.10, 0.0, -0.2, 1.0),
            (0.005, -0.005, 0.05, -0.1, 1.0),
            (-0.1, -0.1, 0.0, -0.1, 1.0),
            (0.1, -0.1, 0.0, -0.1, 1.0),
            (0.1, 0.1, 0.0, 0.0, 1.0),
        ]
    )
    rows = []
    for m0, m1, lateral, lower, length in cases:
        size = np.array([length, 2.0])
        other = np.array([[length, 0.0, 0.0]])
        prior = np.array([[-m0, lateral, 0.0]])
        actual = np.array([[-m1, 0.0, 0.0, 0.0, 1.0, 1.0]])
        q = m1 - lower
        gap, scale, mean = fc.anisotropic_clearance(actual[0], other[0], size, size)
        base = fc.box_normal(prior[0], other[0], size, size)[0]
        bound = gap - q * scale
        delta = base - mean
        shift = math.hypot(*(actual[0, :2] - prior[0, :2]))
        expected = bound <= 0 and (
            delta > 0.35 or (mean <= 0 and (delta > 0.02 or (base <= 0 and shift > 0.02)))
        )
        observed = fc.conflict(prior, actual, other, size, size, q, 0.35)
        rows.append(
            {
                "m0": m0,
                "m1": m1,
                "L": bound,
                "D": delta,
                "P": shift,
                "q": q,
                "length": length,
                "lateral": lateral,
                "expected": bool(expected),
                "actual": observed,
                "match": bool(expected == observed),
            }
        )
    return rows


def calibration(domain):
    base = ROOT / domain / "handover_deepening"
    spec = json.loads((base / "convergence/calibration.json").read_text())
    dual = json.loads((base / "integrated/calibration_curvature_dual_scale.json").read_text())
    alpha = 5 if domain == "exiD" else 1
    (row,) = [r for r in spec["quantiles"] if r["alpha_pct"] == alpha]
    require(
        spec["domain"] == dual["domain"] == domain
        and dual["alpha_pct"] == alpha
        and round(row["box_q"], 6) == BOX[domain],
        f"{domain} calibration mismatch",
    )
    for folder, expected in (
        ("convergence", spec["weights"]),
        ("dual_scale", dual["predictor_weights"]),
    ):
        require(
            digest(base / folder / "predictor.pt") == expected, f"{domain} {folder} SHA-256 mismatch"
        )
    cfg = upgrades.config(domain)
    final = fin.final_config(domain)
    require(
        cfg.q == row["q"]
        and final.q == dual["q_global"]
        and all(
            (c.alpha_pct, c.eta, c.steps, c.single) == (alpha, 0.35, HORIZON, False)
            for c in (cfg, final)
        ),
        "unexpected frozen gate",
    )
    selection = pd.read_csv(upgrades.OUT / "seam_lambda_selection.csv")
    (weight,) = selection.loc[selection.selected, "lambda_seam"].unique()
    return {
        "alpha_pct": alpha,
        "box_q": row["box_q"],
        "q": cfg.q,
        "weights": spec["weights"],
        "dual_weights": dual["predictor_weights"],
        "dual_quantiles": fin.final_quantiles(domain).tolist(),
        "style_weights": digest(base / "seam_smooth" / f"style_{weight:.2f}.pt"),
    }


def assign(sites):
    """Alternate across sorted strata, carrying odd remainders between sites.

    Interleave by within-site rank for small balanced prefixes.
    """
    groups = defaultdict(list)
    for key, site in sites.items():
        groups[site].append(key)
    order = []
    for site, keys in sorted(groups.items()):
        for rank, key in enumerate(sorted(keys)):
            kind = ("brake", "lateral_cutin")[len(order) % 2]
            order.append((rank, site, key, kind))
    streams = defaultdict(list)
    for _, site, key, kind in sorted(order):
        streams[kind].append({"instance": key, "site_id": int(site), "stimulus": kind})
    return [r for pair in zip(streams["brake"], streams["lateral_cutin"], strict=True) for r in pair]


def pool_records(domain):
    group = "carl" if domain == "highD" else domain
    cases, roster, _ = upgrades.panel_inputs(group)
    path = ROOT / domain / "handover_deepening/integrated" / f"{group}_scenarios.csv.gz"
    old = pd.read_csv(path).set_index("instance", verify_integrity=True).sort_index()
    require(
        len(cases) == len(old) == 1024
        and old.root.equals(roster.root)
        and old.method.eq(fin.FINAL_LABEL).all(),
        "Benchmark B roster mismatch",
    )
    early = old["first"].between(0, ANCHOR - 1)
    require(early.sum() == EARLY[domain], "unexpected archived pre-anchor handovers")
    sites = {
        key: (record[1].graph.spec.site if domain in ("exiD", "inD") else -1)
        for key, record in cases.items()
    }
    rows = assign(sites)
    for row in rows:
        key = row["instance"]
        record = cases[key]
        stream = (
            record["exogenous"]
            if domain == "highD"
            else record["reference_identity"] if domain == "rounD" else record[0]["exogenous_sha256"]
        )
        row.update(
            domain=domain,
            root=roster.at[key, "root"],
            exogenous=str(stream),
            archived_first=int(old.at[key, "first"]),
            archived_early=bool(early[key]),
        )
    return cases, rows


def stimulus(kind, poses, valid, size, legal):
    """Called once at frame 40. Test the swept lateral footprint on the static map."""
    ego = poses[0]
    ids = np.flatnonzero(valid[1:]) + 1
    if not valid[0] or ego[3] <= 0 or not len(ids):
        return 0
    if kind == "brake":
        return 1
    normal = np.array([-math.sin(ego[2]), math.cos(ego[2])])
    delta = poses[ids, :2] - ego[:2]
    for i in np.argsort(np.linalg.norm(delta, axis=1), kind="stable"):
        sign = int(np.sign(delta[i] @ normal))
        if sign:
            path = np.tile(ego[:3], (6, 1))
            path[:, :2] += sign * np.linspace(0.2, 1.2, 6)[:, None] * normal
            if legal(path, size[0]).all():
                return sign
    return 0


def command(domain, world, f, kind, sign, speed):
    high = domain == "highD"
    if not sign or not ANCHOR <= f < ANCHOR + DURATION:
        return (0.0, 0.0) if high else None
    brake = kind == "brake"
    accel, lateral = _ego_stimulus_cmd(domain, None, f, ANCHOR, kind, -4.5 if brake else 1.2, sign)
    v = max(speed, 2.0)
    if high:
        return max(accel, -speed / fc.DT), float(np.clip(lateral / v, -0.5, 0.5))
    tracker = ring if domain == "rounD" else curved_world
    control = world.assets.control
    a, steer = tracker.track_reference(world.vehicles[0], world.references[0], f, control)
    if brake:
        return accel, steer
    yaw = np.clip(lateral / v, -0.8, 0.8)
    sine = np.clip(yaw * world.size[0, 0] / (2 * v), -0.85, 0.85)
    return a, np.arctan(2 * np.tan(np.arcsin(sine)))


@njit
def box_conflict(prior, actual, other, u, v, q, eta, single=False):
    # Table III(a) expands both dimensions by 2*q*max(sigma). Only replace L.
    for k in range(len(actual)):
        enlarged = u + 2 * q * max(actual[k, 4], actual[k, 5])
        if fc.box_normal(actual[k], other[k], enlarged, v)[0] > 0:
            continue
        # L has already passed. Apply the original guard on unexpanded bodies.
        if spatial_guard(
            prior[k : k + 1], actual[k : k + 1], other[k : k + 1], u, v, np.inf, eta, single
        ):
            return True
    return False


def litsim(states, size, valid, threshold):
    # Same constant-velocity box forecast as projected_gap, extended to 1.6 s.
    times = np.arange(17) * 0.1
    poses = np.repeat(states[:, None, :3], len(times), axis=1)
    poses[:, :, :2] += (
        states[:, None, 3:4] * ring.tangent(states[:, 2])[:, None, :] * times[None, :, None]
    )
    gaps = distance(poses[:1], poses[1:], size[:1, None], size[1:, None]).min(axis=1)
    return np.flatnonzero(valid[1:] & (gaps <= threshold)) + 1


@contextmanager
def gate(domain, name, spec):
    if name in ("dual", "hop1", "hop2"):
        with fin.dual_gate(domain, limit=2 if name == "hop2" else 1):
            yield
    else:
        cfg = upgrades.config(domain)
        omni = name == "box_q"
        if omni:
            cfg = replace(cfg, q=spec["box_q"])
        with cascade.gate(domain, cfg), (
            patch.object(fc, "conflict", box_conflict) if omni else nullcontext()
        ):
            yield


@contextmanager
def response(domain, branch, spec):
    if branch not in ("hop1", "hop2"):
        yield
        return
    with (
        gate(domain, branch, spec),
        patch.object(policy, "encoder_for", fin.final_encoder),
        cascade.round_ramp() if domain == "rounD" else nullcontext(),
        policy.execute(domain, policy.V2),
    ):
        yield


def blocked(controller):
    zero = torch.zeros_like(controller.owned, dtype=controller.theta.dtype)
    return (
        torch.zeros_like(controller.owned),
        zero,
        zero - 1,
        torch.full_like(controller.admission_frame, -1),
    )


@contextmanager
def freeze_admission(alarms=None):
    original = TakeoverController._admission

    def check(controller, context):
        f = context.response_index
        if f >= ANCHOR:
            result = original(controller, context)
            if alarms is None:
                return result
            alarms.extend((k + 1, f) for k in result[0][0].nonzero().flatten().tolist())
        return blocked(controller)

    with patch.object(TakeoverController, "_admission", check):
        yield


def high_detectors(world, contexts, spec):
    """Replay recorded controller contexts without advancing HighwayEnv."""
    alarms = {name: [] for name in DETECTORS}
    for ctx in contexts[ANCHOR:]:
        slots = litsim(
            path_control.straight(ctx.current[0].numpy()),
            ctx.vehicle_dimensions[0].numpy(),
            ctx.current_valid[0].numpy(),
            source.panel.threshold,
        )
        alarms["litsim"].extend((int(i), ctx.response_index) for i in slots)
    controller = world.controller
    for name in DETECTORS[:-1]:
        controller.restore_runtime({})
        controller.m2_inputs = (
            world.tracking_reference,
            world.tracking_config,
            world.scene_geometries,
            contexts[0].current[:, :1].clone(),
        )
        with gate("highD", name, spec), freeze_admission(alarms[name]):
            for ctx in contexts:
                if name == "dual":
                    if not ctx.response_index:
                        history, valid = ctx.history, ctx.history_valid
                    else:
                        history = torch.cat((history, ctx.current[:, None]), 1)
                        valid = torch.cat((valid, ctx.current_valid[:, None]), 1)
                    controller.m2_full_history = history = history[:, -fin.SLOW_SPAN :]
                    controller.m2_full_valid = valid = valid[:, -fin.SLOW_SPAN :]
                controller(ctx)
            require(not controller.owned.any(), "offline highD transfer")
    return alarms


def snapshot(world):
    # ring priority support and lane tracking use instantaneous vehicle objects.
    view = copy(world)
    view.vehicles = [copy(v) for v in world.vehicles]
    for v in view.vehicles:
        v.position = v.position.copy()
    view.trace = world.trace[: world.frame + 1]
    view.present = world.present[: world.frame + 1]
    return view


def curved_detectors(domain, snapshots, spec):
    alarms = {name: [] for name in DETECTORS}
    for name in DETECTORS:
        with gate(domain, name, spec) if name != "litsim" else nullcontext():
            for base in snapshots:
                view = copy(base)
                view.mode = "selective"
                view.switched = np.zeros_like(base.switched)
                view.takeovers, view.deferred = [], []
                f = view.frame
                states = view.trace[f]
                if name == "litsim":
                    slots = litsim(states, view.size, view.present[f], source.panel.threshold)
                else:
                    check = view.check_takeover if domain == "rounD" else view._takeover
                    check(states, True)
                    slots = np.flatnonzero(view.switched)
                alarms[name].extend((int(i), f) for i in slots)
    return alarms


@dataclass
class Rollout:
    poses: np.ndarray
    valid: np.ndarray
    size: np.ndarray
    controls: np.ndarray
    contacts: list
    transfers: list
    offroad: np.ndarray
    stream: str
    sign: int
    alarms: dict
    world: object = None

    @property
    def steps(self):
        return len(self.poses) - 1


def straight_run(item, row, branch, spec, sign):
    high = source.panel.joint.high
    nominal = branch == "nominal"
    offline = branch == "no_response"
    factory = high.Factory("R" if nominal else "Emp", source.panel.threshold)
    env = high.s.PolicyEnvironment("carl", [item], factory, purpose=high.PURPOSE, random_events=False)
    env.reset(seed=SEED)
    w = env.world
    stream = array_hash(item.event.exogenous_state.as_dict(), {})
    require(stream == row["exogenous"], "highD exogenous mismatch")
    size = w.vehicle_dimensions[0].numpy().astype(float)
    valid = w.valid[0].numpy()
    poses = [path_control.straight(w.states[0].numpy())]
    controls, contacts, contexts = [], [], []
    offroad = np.zeros(len(size), bool)

    def legal(path, dims):
        angle = path[:, 2]
        width = abs(np.sin(angle)) * dims[0] + abs(np.cos(angle)) * dims[1]
        return ~w.scene_geometries[0].offroad(path[:, :2], vehicle_width_m=width)

    # The no-response world records the exact pre-action contexts and returns
    # None to advance_response, which then executes pure reference tracking.
    with (
        response("highD", branch, spec),
        freeze_admission(),
        patch.object(w.controller, "forward", contexts.append) if offline else nullcontext(),
    ):
        for f in range(END):
            if nominal and f == ANCHOR:
                sign = stimulus(row["stimulus"], poses[-1], valid, size, legal)
            action = command("highD", w, f, row["stimulus"], 0 if nominal else sign, poses[-1][0, 3])
            result = w.advance_response(w.states.new_tensor([action]))
            controls.append(result["ego_actions"].reshape(2).numpy())
            poses.append(path_control.straight(w.states[0].numpy()))
            offroad |= result["offroad"][0].numpy()
            for i, j in np.argwhere(np.triu(result["collision_pairs"][0].numpy(), 1)):
                contacts.append((int(i), int(j), f + 1))
    transfers = [] if nominal or offline else w.controller.events
    alarms = high_detectors(w, contexts, spec) if offline else {}
    require(w.reference_index == END, "highD step count")
    return Rollout(
        np.array(poses),
        np.tile(valid, (END + 1, 1)),
        size,
        np.array(controls),
        contacts,
        transfers,
        offroad,
        stream,
        sign,
        alarms,
    )


def curved_run(item, row, branch, spec, sign):
    domain = row["domain"]
    annulus = domain == "rounD"
    nominal = branch == "nominal"
    offline = branch == "no_response"
    w = path_control.curved(
        "Emp",
        source.panel.threshold,
        item[1],
        item[2],
        source.panel.assets,
        roundabout=annulus,
        historical=item[0].get("history"),
    )
    # Keep external ego constraints identical. Only the admission mode changes.
    w.mode = "reference"
    frozen = {"references": w.references, "activity": w.scene.activity}
    if annulus:
        frozen["historical"] = w.historical
    stream = array_hash(frozen, {"stream": row["exogenous"]})
    snapshots, contacts = [], []
    seen = set()
    with response(domain, branch, spec):
        while w.frame < END and w.present[w.frame, 0] and (annulus or not w.complete):
            f = w.frame
            if f == ANCHOR:
                if nominal:
                    sign = stimulus(
                        row["stimulus"], w.trace[f], w.present[f], w.size, w.scene.graph.on_road
                    )
                elif not offline:
                    w.mode = "selective"
            if offline and f >= ANCHOR and f % 5 == 0:
                snapshots.append(snapshot(w))
            action = command(domain, w, f, row["stimulus"], 0 if nominal else sign, w.trace[f, 0, 3])
            w.step(action, external=True)
            require(w.frame == f + 1, "curved step count")
            for i, j in sorted(w.collision_pairs - seen):
                contacts.append((int(i), int(j), w.frame))
            seen.update(w.collision_pairs)
    alarms = curved_detectors(domain, snapshots, spec) if offline else {}
    require(not offline or not w.switched.any(), "offline transfer")
    n = w.frame
    return Rollout(
        w.trace[: n + 1, :, :4],
        w.present[: n + 1],
        w.size,
        w.commands[:n, 0],
        contacts,
        w.takeovers,
        w.offroad,
        stream,
        sign,
        alarms,
        w,
    )


def check_runs(runs):
    base = runs["nominal"]
    maximum = 0.0
    for name in BRANCHES:
        run = runs[name]
        require(
            run.steps == len(run.controls) <= END
            and (
                run.steps == END
                or not run.valid[-1, 0]
                or (run.world is not None and run.world.complete)
            ),
            "invalid terminal frame",
        )
        require(run.stream == base.stream and run.sign == base.sign, "unpaired intervention")
        require(
            np.isfinite(run.poses[run.valid]).all() and np.isfinite(run.controls).all(),
            "nonfinite physical state or command",
        )
        prefix = slice(0, ANCHOR + 1)
        require(np.array_equal(run.valid[prefix], base.valid[prefix]), "prefix presence")
        error = abs(run.poses[prefix] - base.poses[prefix])
        maximum = max(maximum, float(error[:, :, :2].max()))
        require(maximum <= 1e-9 and error.max() <= 1e-9, "pre-anchor divergence")
        require(
            all(
                e["frame"] >= ANCHOR and 1 <= e["hop"] <= (2 if name == "hop2" else 1)
                for e in run.transfers
            ),
            "invalid transfer",
        )
        require(name.startswith("hop") or not run.transfers, "transfer in reference world")
    return maximum


def amplitude(run, base, kind):
    end = min(ANCHOR + DURATION, run.steps, base.steps)
    if end <= ANCHOR or not run.sign:
        return 0.0
    if kind == "brake":
        return float(np.mean(np.diff(run.poses[ANCHOR : end + 1, 0, 3]) / fc.DT))
    delta = run.poses[end, 0, :2] - base.poses[end, 0, :2]
    return float(run.sign * delta @ ring.tangent(base.poses[end, 0, 2] + np.pi / 2))


def physical_events(run, domain):
    """Use realised pair motion only. The following envelope uses the frozen
    width, heading and speed-dependent gap from fc.following_pressure with
    positive closing speed. For crossing traffic both cars must actually enter
    the paired gates within the map's accepted gap (no extrapolation).
    """
    events = [(j, f, "contact") for i, j, f in run.contacts if i == 0]
    for i in range(1, len(run.size)):
        valid = run.valid[:, 0] & run.valid[:, i]
        if not valid.any():
            continue
        ego, npc = run.poses[:, 0], run.poses[:, i]
        delta = ego[:, :2] - npc[:, :2]
        axis = ring.tangent(npc[:, 2])
        forward = (delta * axis).sum(1)
        lateral = abs(delta[:, 0] * axis[:, 1] - delta[:, 1] * axis[:, 0])
        heading = np.cos(ego[:, 2] - npc[:, 2])
        length, width = 0.5 * (run.size[0] + run.size[i])
        closing = (npc[:, 3] > ego[:, 3] * heading) & (heading > math.cos(0.62))
        pressure = (
            valid
            & closing
            & (forward > 0)
            & (forward < length + 0.38 * npc[:, 3] + 0.8)
            & (lateral < width + 0.12)
        )
        events.extend((i, int(f), "closing") for f in np.flatnonzero(pressure))
        if domain == "highD":
            continue
        for f in np.flatnonzero(valid)[::5]:
            end = min(run.steps + 1, f + HORIZON + 1)
            times = np.arange(f, end)
            times = times[valid[f:end]]
            for a, b, gap in paired_control.gates(run.world, i, run.poses[f], domain == "rounD"):
                ta = paired_control.arrival(ego[times], a, run.size[0], times)
                tb = paired_control.arrival(npc[times], b, run.size[i], times)
                if np.isfinite(ta) and np.isfinite(tb) and abs(ta - tb) * fc.DT < gap:
                    events.append((i, int(max(ta, tb)), "zone"))
    return episodes(events)


def episodes(events):
    """Keep first onset and evidence types, merging within a pair's horizon."""
    out = []
    for slot, frame, kind in sorted(events):
        if not out or out[-1]["slot"] != slot or frame - out[-1]["last"] > HORIZON:
            out.append({"slot": slot, "frame": frame, "last": frame, "kinds": []})
        out[-1]["last"] = frame
        if kind not in out[-1]["kinds"]:
            out[-1]["kinds"].append(kind)
    return out


def label_events(nominal, actual):
    # Monotone one-to-one assignment within each pair. A continuing nominal
    # episode is still intrinsic if it was already active at intervention.
    available = list(nominal)
    for event in actual:
        match = next(
            (
                n
                for n in available
                if n["slot"] == event["slot"] and abs(n["frame"] - event["frame"]) <= HORIZON
            ),
            None,
        )
        event["intrinsic"] = match is not None or event["frame"] <= ANCHOR
        if match is not None:
            event["nominal_frame"] = match["frame"]
            available.remove(match)
    return actual


def match_alarms(events, raw):
    """An alarm covers the next 40 ticks. Merge overlapping warnings, keeping
    actual decision times so a long alarm cannot claim >1.6 s of lead.
    """
    groups = episodes((slot, f, "alarm") for slot, f in raw)
    by_slot = defaultdict(list)
    for slot, f in sorted(raw):
        by_slot[slot].append(f)
    for alarm in groups:
        alarm["label"] = "false_positive"
    for event in events:
        for alarm in groups:
            if alarm["slot"] != event["slot"] or alarm["label"] != "false_positive":
                continue
            frames = [
                f
                for f in by_slot[alarm["slot"]]
                if alarm["frame"] <= f <= alarm["last"] and 0 < event["frame"] - f <= HORIZON
            ]
            if frames:
                alarm.update(
                    label="intrinsic" if event["intrinsic"] else "true_positive",
                    event_frame=event["frame"],
                    decision=frames[0],
                    lead_s=(event["frame"] - frames[0]) * fc.DT,
                )
                break
    return groups


def classify_stimulus(row):
    # HighwayEnv overrides controls after a crash even if speed is still positive.
    # Derive eligibility from the shared prefix, never from response outcomes.
    contact = any(i == 0 and f <= ANCHOR for i, _, f in row["nominal_contacts"])
    row["contact_by_anchor"] = contact
    row["eligible_stimulus"] = bool(row["sign"]) and not contact
    row["amplitude_unit"] = "m/s^2" if row["stimulus"] == "brake" else "m"


@torch.no_grad()
def evaluate(item, row, spec):
    domain = row["domain"]
    simulate = straight_run if domain == "highD" else curved_run
    sign = 0
    runs = {}
    for name in BRANCHES:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        runs[name] = simulate(item, row, name, spec, sign)
        sign = runs[name].sign
    error = check_runs(runs)
    base, actual = runs["nominal"], runs["no_response"]
    nominal = physical_events(base, domain)
    events = label_events(nominal, physical_events(actual, domain))
    true = [e for e in events if not e["intrinsic"]]
    result = dict(
        **row,
        sign=sign,
        stream_sha256=base.stream,
        max_prefix_error=error,
        nan_count=sum(
            int(np.isnan(a).sum()) for r in runs.values() for a in (r.poses[r.valid], r.controls)
        ),
        steps=sum(r.steps for r in runs.values()),
        nominal_events=nominal,
        events=events,
        true_events=len(true),
        pre_conflict=any(e["frame"] < ANCHOR for e in nominal),
        alarm_frames=actual.alarms,
        detectors={k: match_alarms(events, v) for k, v in actual.alarms.items()},
    )
    for name, run in runs.items():
        result[name + "_steps"] = run.steps
        result[name + "_contacts"] = run.contacts
        result[name + "_transfers"] = [
            {k: int(e[k]) for k in ("frame", "slot", "hop", "source")} for e in run.transfers
        ]
        result[name + "_amplitude"] = amplitude(run, base, row["stimulus"]) if name != "nominal" else 0.0
        result[name + "_collision"] = any(i == 0 for i, j, f in run.contacts)
        result[name + "_secondary"] = any(i > 0 and f > ANCHOR for i, j, f in run.contacts)
        result[name + "_offroad"] = bool(run.offroad[0])
        result[name + "_background_invalid"] = bool(
            run.offroad[1:].any() or any(i > 0 for i, j, f in run.contacts)
        )
        if name.startswith("hop"):
            remaining = label_events(nominal, physical_events(run, domain))
            result[name + "_events"] = remaining
            result[name + "_rescue"] = bool(
                true
                and not run.offroad.any()
                and not run.contacts
                and all(e["intrinsic"] for e in remaining)
            )
    classify_stimulus(result)
    return result


def detector_metrics(rows, name):
    alarms = [a for r in rows for a in r["detectors"][name]]
    truth = sum(r["true_events"] for r in rows)
    leads = [a["lead_s"] for a in alarms if a["label"] == "true_positive"]
    tp = len(leads)
    fp = sum(a["label"] == "false_positive" for a in alarms)
    return {
        "detector": name,
        "cases": len(rows),
        "true_events": truth,
        "tp": tp,
        "fp": fp,
        "fn": truth - tp,
        "intrinsic_alarms": len(alarms) - tp - fp,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / truth if truth else None,
        "miss_rate": (truth - tp) / truth if truth else None,
        "mean_lead_s": np.mean(leads) if leads else None,
        "median_lead_s": np.median(leads) if leads else None,
        "handovers_per_true_event": (tp + fp) / truth if truth else None,
    }


def paired(rows, endpoint):
    pairs = [(r["hop1_" + endpoint], r["hop2_" + endpoint]) for r in rows]
    return submission_audit._statistics(
        len(pairs),
        sum(a for a, b in pairs),
        sum(b for a, b in pairs),
        pairs.count((True, False)),
        pairs.count((False, True)),
    )


def read_part(path, identity, records):
    data = json.loads(path.read_text())
    rows = data["rows"]
    require(data["identity"] == identity and len(rows) == len(records), f"wrong chunk {path}")
    for row, expected in zip(rows, records, strict=True):
        require(
            all(row[k] == v for k, v in expected.items())
            and row["steps"] == sum(row[k + "_steps"] for k in BRANCHES) <= 4 * END
            and row["max_prefix_error"] <= 1e-9
            and row["nan_count"] == 0
            and set(row["detectors"]) == set(DETECTORS),
            f"bad row in {path}",
        )
    return data


# Fork after loading one domain so each process has its own frozen gate patches
# and panel globals, without reloading or serializing lanelet graphs per chunk.
def worker(task):
    path, identity, records, spec = task
    start = perf_counter()
    rows = []
    for record in records:
        begin = perf_counter()
        item = source.load(record["domain"], _cases[record["instance"]], record["root"])
        rows.append(evaluate(item, record, spec))
        rows[-1]["elapsed_s"] = perf_counter() - begin
    data = {"identity": identity, "seconds": perf_counter() - start, "rows": rows}
    atomic(path, json.dumps(data, allow_nan=False))
    return path.name, data["seconds"]


def chunks(folder, identity, records, spec):
    for start in range(0, len(records), CHUNK):
        yield folder / f"chunk_{start:04d}.json", identity, records[start : start + CHUNK], spec


def run_domain(out, domain, limit, workers):
    global _cases
    start = perf_counter()
    spec = calibration(domain)
    _cases, records = pool_records(domain)
    folder = out / domain
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "freeze.json"
    freeze = {
        "domain": domain,
        "calibration": spec,
        "seed": SEED,
        "limit": limit,
        "chunk": CHUNK,
        "step_budget": limit * 4 * END,
        "source": digest(Path(__file__)),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "assignments": records,
    }
    if path.exists():
        saved = json.loads(path.read_text())["protocol"]
        require(
            saved == {**freeze, "source": saved["source"]},
            f"{domain}: frozen inputs or limit changed, use separate output",
        )
    else:
        saved = freeze
        require(not list(folder.glob("chunk_*.json")), "orphan chunks")
        status = subprocess.check_output(["git", "status", "--short"], text=True)
        atomic(path, json.dumps({"protocol": freeze, "workspace": status}, allow_nan=False))
    identity = digest(path)
    tasks = []
    for task in chunks(folder, identity, records[:limit], spec):
        if task[0].exists():
            read_part(*task[:3])
        else:
            tasks.append(task)
    if not tasks:
        print(domain, "all chunks verified, skipped. Frozen source", saved["source"], flush=True)
        return
    require(saved == freeze, f"{domain}: cannot mix simulation sources within a panel")
    setup = perf_counter() - start
    with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("fork")) as pool:
        for name, seconds in pool.map(worker, tasks):
            print(domain, name, round(seconds, 2), flush=True)
    wall = perf_counter() - start
    timing = {
        "domain": domain,
        "cases": sum(len(t[2]) for t in tasks),
        "workers": min(workers, len(tasks)),
        "setup_s": setup,
        "wall_s": wall,
        "worker_seconds": sum(json.loads(t[0].read_text())["seconds"] for t in tasks),
    }
    timing["estimate_1024_s"] = (
        setup + timing["worker_seconds"] * 1024 / timing["cases"] / timing["workers"]
    )
    steady = [r["elapsed_s"] for t in tasks for r in json.loads(t[0].read_text())["rows"][1:]]
    if steady:
        timing["warm_estimate_1024_s"] = (
            wall + (1024 - timing["cases"]) * np.mean(steady) / timing["workers"]
        )
    write_table(folder / f"timing_{tasks[0][0].stem}.csv", [timing])
    print(timing, flush=True)


def summarize(out):
    all_rows, metrics, stats, summary, allocations = [], [], [], [], []
    for domain in BOX:
        folder = out / domain
        path = folder / "freeze.json"
        if not path.exists():
            continue
        freeze = json.loads(path.read_text())["protocol"]
        require(
            freeze["domain"] == domain
            and freeze["chunk"] == CHUNK
            and freeze["calibration"] == calibration(domain),
            "incompatible panel",
        )
        records = freeze["assignments"]
        allocations.extend(records)
        tasks = chunks(folder, digest(path), records[: freeze["limit"]], freeze["calibration"])
        rows = [r for t in tasks for r in read_part(*t[:3])["rows"]]
        require(
            len(rows) == freeze["limit"] and sum(r["steps"] for r in rows) <= freeze["step_budget"],
            "incomplete panel",
        )
        for row in rows:
            classify_stimulus(row)
            for branch in ("hop1", "hop2"):
                row[branch + "_handovers"] = len(row[branch + "_transfers"])
        all_rows.extend(rows)
    require(all_rows, "no complete domains")
    write_table(out / "assignments.csv", allocations)
    write_table(
        out / "pool_counts.csv",
        pd.DataFrame(allocations)
        .groupby(["domain", "site_id", "stimulus"])
        .agg(cases=("instance", "size"), archived_early=("archived_early", "sum"))
        .reset_index(),
    )
    write_table(
        out / "events.csv",
        [
            {
                "domain": r["domain"],
                "instance": r["instance"],
                "slot": e["slot"],
                "event_frame": e["frame"],
                "last_frame": e["last"],
                "kind": "+".join(e["kinds"]),
                "intrinsic": e["intrinsic"],
                "nominal_frame": e.get("nominal_frame"),
                **{
                    name
                    + "_lead_s": next(
                        (
                            a["lead_s"]
                            for a in r["detectors"][name]
                            if a["slot"] == e["slot"] and a.get("event_frame") == e["frame"]
                        ),
                        None,
                    )
                    for name in DETECTORS
                },
            }
            for r in all_rows
            for e in r["events"]
        ],
    )
    write_table(
        out / "cases.csv",
        [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in all_rows],
    )
    for domain in [*dict.fromkeys(r["domain"] for r in all_rows), "pooled"]:
        full = [r for r in all_rows if domain == "pooled" or domain == r["domain"]]
        for scope, rows in (
            ("all", full),
            ("no_early_handover", [r for r in full if not r["archived_early"]]),
            ("no_pre_conflict", [r for r in full if not r["pre_conflict"]]),
            ("clean_prefix", [r for r in full if not r["archived_early"] and not r["pre_conflict"]]),
        ):
            tag = {"domain": domain, "scope": scope}
            summary.append(
                dict(
                    **tag,
                    cases=len(rows),
                    steps=sum(r["steps"] for r in rows),
                    eligible=sum(r["eligible_stimulus"] for r in rows),
                    contact_by_anchor=sum(r["contact_by_anchor"] for r in rows),
                    archived_early=sum(r["archived_early"] for r in rows),
                    pre_conflict=sum(r["pre_conflict"] for r in rows),
                    intrinsic_events=sum(e["intrinsic"] for r in rows for e in r["events"]),
                    nominal_events=sum(len(r["nominal_events"]) for r in rows),
                    max_prefix_error=max((r["max_prefix_error"] for r in rows), default=None),
                    nan_count=sum(r["nan_count"] for r in rows),
                )
            )
            for name in DETECTORS:
                metrics.append(dict(**tag, **detector_metrics(rows, name)))
            for endpoint in ("rescue", "secondary", "collision", "background_invalid"):
                eligible = [r for r in rows if r["true_events"]] if endpoint == "rescue" else rows
                stats.append(dict(**tag, endpoint=endpoint, **paired(eligible, endpoint)))
    write_table(out / "summary.csv", summary)
    write_table(out / "detectors.csv", metrics)
    write_table(out / "paired.csv", stats)
    print(pd.DataFrame(summary).query("scope=='all'").to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("run", "truth-table", "summarize"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--out-dir", type=Path, required=True)
        if action == "run":
            cmd.add_argument("--domains", default=",".join(BOX))
            cmd.add_argument("--limit", type=int, required=True)
            cmd.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    out = args.out_dir
    if args.action == "summarize":
        summarize(out)
    elif args.action == "truth-table":
        rows = truth_table()
        write_table(out / "spatial_criterion_truth_table.csv", rows)
        require(all(r["match"] for r in rows), "spatial criterion mismatch")
        print(len(rows), "spatial cases matched")
    else:
        domains = args.domains.split(",")
        if not (
            1 <= args.limit <= 1024
            and args.workers >= 1
            and set(domains) <= BOX.keys()
            and len(set(domains)) == len(domains)
        ):
            parser.error("expected unique domains, limit 1..1024 and positive workers")
        for domain in domains:
            run_domain(out, domain, args.limit, args.workers)


if __name__ == "__main__":
    main()
