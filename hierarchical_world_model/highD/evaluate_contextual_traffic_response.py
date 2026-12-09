"""Context-stratified evidence for the frozen traffic-testing component.

Reanalyse saved highD runs and execute explicitly constructed mechanism cases.
No training, threshold selection, Flow sampling, or ADS experiment is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hierarchical_world_model.src.core.utils import load_yaml
from hierarchical_world_model.src.data import ego_controls
from hierarchical_world_model.src.evaluation.logged import (
    logged_traffic_rollout,
)
from hierarchical_world_model.src.shared_evaluation import (
    load_shared_components,
    scene_randomness,
)
from hierarchical_world_model.src.tracking import TrackingConfig
from hierarchical_world_model.src.evaluation.traffic import continuity, controller_for
from hierarchical_world_model.src.evaluation.opportunities import corridor_clearance

REPAIR = ROOT / "results/hierarchical_world_model/highD/evidence/regression"
OUT = ROOT / "results/hierarchical_world_model/highD/evidence/interaction"
MODES = ("tracker", "history_autonomous", "history_full")
SEEDS = (20261015, 20261016, 20261017)
LAYOUTS = (
    "free_driving",
    "car_following",
    "ego_cut_in",
    "lane_change_none",
    "lane_change_front",
    "lane_change_rear",
    "lane_change_both",
)
DT, ONSET = 0.04, 25
KEYS = (
    "agent_states",
    "agent_valid",
    "vehicle_dimensions",
    "map_polylines",
    "map_polyline_valid",
)
PROTOCOL = {
    "version": "contextual_traffic_response_v1",
    "date": "2026-11-13",
    "purpose": "Long-tail testing component: factual support, contextual interaction and repeatability; no SOTA or human counterfactual accuracy claim",
    "modes": MODES,
    "seeds": SEEDS,
    "layouts": LAYOUTS,
    "controlled_cases": {
        "source": "Explicit analytic mechanism cases, not highD observations or generated human ground truth",
        "gap_levels_m": [12, 24, 36],
        "speed_mps": 25,
        "vehicle_dimensions_m": [4.8, 1.9],
        "lane_centers_m": [0, 3.6, 7.2],
        "lane_width_m": 3.6,
        "duration_s": 5.96,
        "dt_s": DT,
        "history_states": 25,
        "reference": "Constant longitudinal motion; NPC lane-change cases use a quintic lateral reference from1s to4.5s. A prescribed reference, not a factual label or diffusion output.",
        "stimuli": "At1s: ego brakes -3m/s2 for2s except rear-neighbor cases (+3m/s2 for2s) and ego cut-in (quintic lateral shift over2s). Free/empty-target-lane cases are spatial negative controls.",
        "selection": "All7 layouts x all3 gap levels; no outcome filtering or parameter tuning",
        "runs": 294,
        "replay_runs": 42,
    },
    "response": "Own-mode intervention minus natural action; abs delta a>=0.2m/s2 or abs delta yaw>=0.01rad/s for3 consecutive frames, exclude first-contact integration step of either member; action change is not a validity classifier",
    "statistics": "highD: repeats->physical event means, event equal;2000 recording-cluster bootstrap, no interval with<3 recordings. Controlled: fixed design cells, repeats averaged, no population CI.",
    "references": {
        "LitSim": "https://arxiv.org/html/2403.04299v1",
        "InterSim": "https://arxiv.org/pdf/2210.14413",
        "WOSAC": "https://papers.neurips.cc/paper_files/paper/2023/file/b96ce67b2f2d45e4ab315e13a6b5b9c5-Paper-Datasets_and_Benchmarks.pdf",
    },
    "baseline_scope": "Log is the factual reference; reference tracking and frozen IDM/MOBIL-based autonomy isolate the handover role. These are not reproductions of LitSim/InterSim trained models.",
}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def first_contact(trace):
    hit = trace["crashed"].any(-1) | trace["pairs"].any(axis=(-2, -1))
    indices = np.flatnonzero(hit)
    return int(indices[0]) if len(indices) else len(hit)


def sustained(mask, start=ONSET):
    mask = np.asarray(mask, bool)[start:]
    if len(mask) < 3:
        return None
    hits = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask, 3).all(-1))
    return int(hits[0] + start) if len(hits) else None


def contact_geometry(trace, active):
    """Descriptive first-contact orientation, never a responsibility label."""
    k = first_contact(trace)
    if k == len(trace["states"]):
        return {
            "first_contact_class": "none",
            "contact_pair_basis": "none",
            "contact_pairs": "[]",
        }
    pairs = np.argwhere(np.triu(trace["pairs"][k], 1))
    basis = "rectangle_overlap"
    if not len(pairs):
        actors = np.flatnonzero(trace["crashed"][k] & active)
        pairs = np.array([actors]) if len(actors) == 2 else np.empty((0, 2), int)
        basis = "two_backend_crash_flags" if len(pairs) else "unresolved_backend_flags"
    labels = []
    for i, j in pairs:
        if i != 0 and j != 0:
            labels.append("NPC-NPC")
            continue
        npc = j if i == 0 else i
        s = trace["states"][k]
        heading = np.arctan2(s[0, 3], s[0, 2])
        d = s[npc, :2] - s[0, :2]
        x = d[0] * np.cos(heading) + d[1] * np.sin(heading)
        y = -d[0] * np.sin(heading) + d[1] * np.cos(heading)
        # Orientation with respect to ego's current heading; thresholds are
        # descriptive geometry, not legal blame or an impact-normal estimate.
        labels.append(
            "ego_side" if abs(y) > abs(x) else ("ego_front" if x >= 0 else "ego_rear")
        )
    return {
        "first_contact_class": "+".join(sorted(set(labels))) or "unresolved",
        "contact_pair_basis": basis,
        "contact_pairs": json.dumps(pairs.tolist()),
    }


def paired_metrics(payload, source, actor=1):
    traces = {
        a: {k[len(a) + 1 :]: v for k, v in payload.items() if k.startswith(a + "_")}
        for a in ("natural", "intervention")
    }
    n, t = traces["natural"], traces["intervention"]
    active = source["agent_valid"][24]
    npc = active[1:]
    end = min(first_contact(n), first_contact(t))
    delta = t["actions"][:end, actor - 1] - n["actions"][:end, actor - 1]
    hits = {
        "braking": sustained(delta[:, 0] <= -0.2),
        "acceleration": sustained(delta[:, 0] >= 0.2),
        "steering": sustained(abs(delta[:, 1]) >= 0.01),
    }
    first = min((x for x in hits.values() if x is not None), default=None)
    owned = t.get("takeover_owned", np.zeros((len(t["states"]), 6), bool))
    nowned = n.get("takeover_owned", np.zeros_like(owned))
    prefix_t = np.concatenate([t["initial_states"][None], t["states"][:end]])
    prefix_n = np.concatenate([n["initial_states"][None], n["states"][:end]])
    clear, gap = corridor_clearance(
        prefix_t[:, actor],
        prefix_t[:, 0],
        source["vehicle_dimensions"][actor],
        source["vehicle_dimensions"][0],
    )
    usable = (clear <= 0) & (prefix_t[:, 0, 0] > prefix_t[:, actor, 0])
    mask = (~owned[:end]) & npc[None]
    exact = np.all(t["actions"][:end] == t["base_actions"][:end], -1)
    taken = owned[:end].any(0) if end else np.zeros(6, bool)
    delta_progress = (prefix_t[-1, 1:, 0] - prefix_t[0, 1:, 0]) - (
        prefix_n[-1, 1:, 0] - prefix_n[0, 1:, 0]
    )
    r = {
        "action_response": first is not None,
        "response_delay_s": (first - ONSET) * DT if first is not None else None,
        **{k + "_response": v is not None for k, v in hits.items()},
        "response_types": "+".join(k for k, v in hits.items() if v is not None)
        or "none",
        "paired_precontact_steps": end,
        "observable_after_stimulus_s": max(0, end - ONSET) * DT,
        "contact_censored_without_response": end < len(t["states"]) and first is None,
        "collision": bool(first_contact(t) < len(t["states"])),
        "natural_collision": bool(first_contact(n) < len(n["states"])),
        "npc_count": int(npc.sum()),
        "related_fraction_precontact": float(taken[npc].mean()),
        "natural_related_fraction_precontact": float(nowned[:end, npc].any(0).mean())
        if end
        else 0.0,
        "non_target_related_count": int(taken[npc].sum()) - int(taken[actor - 1]),
        "target_owned_precontact": bool(taken[actor - 1]),
        "progress_m": float(
            (t["states"][-1, 1:, 0] - t["initial_states"][1:, 0])[npc].mean()
        ),
        "paired_delta_progress_m": float(delta_progress[npc].mean()),
        "minimum_front_gap_precontact_m": float(gap[usable].min())
        if usable.any()
        else None,
        "npc_collision_fraction": float(
            (t["crashed"][:, 1:].any(0) | t["pairs"][:, 1:].any((0, 2)))[npc].mean()
        ),
        "offroad": bool(t["offroad"][:, active].any()),
        "target_peak_abs_acceleration_mps2": float(
            abs(t["actions"][ONSET:end, actor - 1, 0]).max()
        )
        if end > ONSET
        else None,
        "unowned_frames": int(mask.sum()),
        "exact_unowned_frames": int((mask & exact).sum()),
        **contact_geometry(t, active),
    }
    c = (
        continuity({k: v[None] for k, v in t.items()}, 0)
        if "takeover_started" in t
        else []
    )
    c = [v for v in c if v["frame"] < end]
    for key in (
        "position_integration_residual_m",
        "velocity_integration_residual_mps",
        "acceleration_step_mps2",
        "yaw_rate_step_rps",
    ):
        r["handover_max_" + key] = max((v[key] for v in c), default=None)
    return r


def summarize(frame, keys, metrics, *, clustered):
    rows = []
    for values, group in frame.groupby(keys, dropna=False, sort=True):
        base = dict(zip(keys, values if isinstance(values, tuple) else (values,)))
        for metric in metrics:
            unit = (["recording"] if clustered else []) + ["event_id"]
            x = group.groupby(unit)[metric].mean().dropna()
            recs = x.index.get_level_values("recording").unique() if clustered else []
            lo = hi = None
            if len(x) and len(recs) >= 3:
                rng = np.random.default_rng(20261113)
                blocks = [x.xs(rec, level="recording").to_numpy() for rec in recs]
                means = [
                    np.concatenate([blocks[i] for i in ix]).mean()
                    for ix in rng.integers(len(blocks), size=(2000, len(blocks)))
                ]
                lo, hi = map(float, np.quantile(means, [0.025, 0.975]))
            rows.append(
                {
                    **base,
                    "metric": metric,
                    "mean": float(x.mean()) if len(x) else None,
                    "ci_low": lo,
                    "ci_high": hi,
                    "events": int(len(x)),
                    "recordings": int(len(recs)),
                    "paired_runs": int(group[metric].notna().sum()),
                    "total_events": int(group.event_id.nunique()),
                    "total_paired_runs": len(group),
                }
            )
    return pd.DataFrame(rows)


def analyse_existing():
    output = OUT / "highd_reanalysis"
    output.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(REPAIR / "response_event_runs_with_actual_opportunity.csv")
    f = f[f["mode"].isin(MODES)].copy()
    rows, inputs = [], {}
    for r in f.itertuples():
        legacy = r.scope == "original_pressure"
        base = REPAIR / ("response/pressure" if legacy else "response/qualified")
        src = (
            REPAIR
            / (
                "response/pressure/cohort/sources"
                if legacy
                else "response/qualified/cohort/sources"
            )
            / (r.event_id + ".npz")
        )
        path = base / "runs" / r.mode / str(r.seed) / (r.event_id + ".npz")
        payload, source = load(path), load(src)
        m = paired_metrics(payload, source, int(r.target_actor))
        rows.append(
            {
                "event_id": r.event_id,
                "recording": r.recording,
                "sequence_id": r.sequence_id,
                "mode": r.mode,
                "seed": r.seed,
                "scope": r.scope,
                "group": r.group,
                "directional_response": bool(r.expected_response),
                "actual_action": r.response_actual_action,
                "directional_delay_s": r.response_delay_s,
                "source_context": "full_source_qualified"
                if not legacy
                else "legacy_context_not_certified",
                **m,
            }
        )
        inputs[str(path.relative_to(ROOT))] = sha(path)
        inputs[str(src.relative_to(ROOT))] = sha(src)
    data = pd.DataFrame(rows)
    data.to_csv(output / "paired_event_metrics.csv", index=False)
    metrics = [
        "action_response",
        "directional_response",
        "directional_delay_s",
        "collision",
        "natural_collision",
        "npc_collision_fraction",
        "related_fraction_precontact",
        "progress_m",
        "paired_delta_progress_m",
        "minimum_front_gap_precontact_m",
        "offroad",
        "contact_censored_without_response",
    ]
    summarize(data, ["scope", "group", "mode"], metrics, clustered=True).to_csv(
        output / "comparison_summary.csv", index=False
    )
    counts = (
        data.groupby(["scope", "group", "mode", "first_contact_class"])
        .size()
        .rename("paired_runs")
        .reset_index()
    )
    counts.to_csv(output / "first_contact_geometry.csv", index=False)
    # Source-assigned topology: partial-context strata remain descriptive only.
    # Existing nonlegacy factual rows contain the short and long source windows.
    raw = pd.read_csv(REPAIR / "factual_future_only_event_runs.csv")
    factual = raw[raw["mode"].isin(MODES) & raw.scope.ne("legacy_window")].copy()
    factual["window_type"] = np.where(
        factual.scope.str.contains("long"), "long_log", "short"
    )
    context_path = REPAIR / "factual/context/event_context.csv"
    context = pd.read_csv(context_path)
    factual = factual.drop(
        columns=[
            c
            for c in context.columns
            if c in factual and c not in ["event_id", "window_type", "recording"]
        ]
    )
    factual = factual.merge(
        context,
        on=["event_id", "window_type", "recording"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    assert (factual._merge == "both").all()
    factual.to_csv(output / "factual_topology_event_metrics.csv", index=False)
    summarize(
        factual,
        ["scope", "reference", "source_target_topology", "mode"],
        ["ade_m", "fde_m", "completed", "collision"],
        clustered=True,
    ).to_csv(output / "factual_topology_summary.csv", index=False)
    coverage = (
        context.groupby(["window_type", "source_target_topology"])
        .agg(
            events=("event_id", "nunique"),
            recordings=("recording", "nunique"),
            anchor_complete=("anchor_topology_complete", "sum"),
            nearest_present=("critical_nearest_actors_present_over_horizon", "sum"),
            strict_complete=("four_topology_strict_eligible", "sum"),
        )
        .reset_index()
    )
    coverage.to_csv(output / "source_topology_coverage.csv", index=False)
    inputs[str(context_path.relative_to(ROOT))] = sha(context_path)
    for name in [
        "response_event_runs_with_actual_opportunity.csv",
        "factual_future_only_event_runs.csv",
    ]:
        p = REPAIR / name
        inputs[str(p.relative_to(ROOT))] = sha(p)
    save_json(output / "input_hashes.json", inputs)
    save_json(
        output / "summary.json",
        {
            "reused_paired_runs": len(data),
            "reused_integrations": 2 * len(data),
            "intervention_specifications": int(data.event_id.nunique()),
            "source_scenes": int(data.sequence_id.nunique()),
            "recordings": int(data.recording.nunique()),
            "factual_runs": len(factual),
            "factual_physical_events": int(factual.event_id.nunique()),
            "context_windows": len(context),
            "strict_context_windows": int(context.four_topology_strict_eligible.sum()),
            "new_integrations": 0,
            "source_data_unchanged": True,
        },
    )
    print("Existing highD reanalysis complete", flush=True)


def quintic(t, onset, duration):
    u = np.clip((t - onset) / duration, 0, 1)
    return (
        10 * u**3 - 15 * u**4 + 6 * u**5,
        (30 * u**2 - 60 * u**3 + 30 * u**4) / duration,
        (60 * u - 180 * u**2 + 120 * u**3) / duration**2,
    )


def constructed_source(layout, gap):
    times = (np.arange(174) - 24) * DT
    states = np.zeros((174, 7, 6), np.float32)
    active = np.array(
        [True, True, layout == "lane_change_both", False, False, False, False]
    )
    dims = np.tile([4.8, 1.9], (7, 1)).astype(np.float32)
    states[:, :, 0] = 25 * times[:, None]
    states[:, :, 2] = 25
    states[:, 0, 0] += -(gap + 4.8) if layout == "lane_change_rear" else gap + 4.8
    states[:, 0, 1] = (
        0
        if layout == "car_following"
        else (7.2 if layout in ("free_driving", "lane_change_none") else 3.6)
    )
    if layout.startswith("lane_change"):
        p, v, a = quintic(times, 1.0, 3.5)
        states[:, 1, 1], states[:, 1, 3], states[:, 1, 5] = 3.6 * p, 3.6 * v, 3.6 * a
    if active[2]:
        states[:, 2, 0] -= gap + 4.8
        states[:, 2, 1] = 3.6
    states[:, ~active] = 0
    maps, valid_map = np.zeros((8, 8, 6), np.float32), np.zeros((8, 8), bool)
    for i, y in enumerate((0, 3.6, 7.2)):
        maps[i, :, 0], maps[i, :, 1] = np.linspace(-200, 600, 8), y
        maps[i, :, 2], maps[i, :, 4], maps[i, :, 5], valid_map[i] = 1, 3.6, 1, True
    prescribed = states[24:, 0].copy()
    controls = np.zeros((149, 2), np.float32)
    if layout == "ego_cut_in":
        p, v, a = quintic(times[24:], 1.0, 2.0)
        prescribed[:, 1], prescribed[:, 3], prescribed[:, 5] = (
            3.6 * (1 - p),
            -3.6 * v,
            -3.6 * a,
        )
        controls = ego_controls(prescribed[:-1], prescribed[1:], DT)
    else:
        controls[25:75, 0] = 3 if layout == "lane_change_rear" else -3
    return {
        "agent_states": states,
        "agent_valid": np.broadcast_to(active, (174, 7)).copy(),
        "vehicle_dimensions": dims,
        "map_polylines": maps,
        "map_polyline_valid": valid_map,
        "reference_positions": states[25:, 1:, :2].copy(),
        "controls": controls,
    }


def controlled_job(specs, mode, seed, replay=False):
    torch.set_num_threads(1)
    sources = [
        load(OUT / "controlled/source" / (s["event_id"] + ".npz")) for s in specs
    ]
    arrays = {k: np.stack([s[k] for s in sources]) for k in KEYS}
    plans = np.stack([s["reference_positions"] for s in sources])
    # The shared random-state factory keys on numeric source identity fields.
    # Reserve a synthetic namespace; no real highD source identity is claimed.
    random_ids = [
        f"synthetic_{7000 + LAYOUTS.index(s['layout'])}_{s['gap_m']}_0" for s in specs
    ]
    u = scene_randomness(random_ids, seed=seed)
    blocks = u.as_dict()
    blocks["diffusion_noise"] = np.zeros_like(blocks["diffusion_noise"])
    u = u.replace_arrays(blocks)
    cfg = load_yaml(ROOT / "hierarchical_world_model/config.yaml")
    population, fit = load_shared_components()
    traces = {}
    for arm in ("natural", "intervention"):
        controller = controller_for(mode, cfg, u, population, fit)
        traces[arm] = logged_traffic_rollout(
            arrays,
            plans,
            u,
            controller=controller,
            ads_controls=np.stack([s["controls"] for s in sources])
            if arm == "intervention"
            else None,
            tracking_config=TrackingConfig(**cfg["tracking"]),
        )
    rows = []
    for i, s in enumerate(specs):
        payload = {f"{a}_{k}": v[i] for a, t in traces.items() for k, v in t.items()}
        payload.update({"random_" + k: v[i] for k, v in u.as_dict().items()})
        payload["reference_positions"] = plans[i]
        path = OUT / "controlled/runs" / mode / str(seed) / (s["event_id"] + ".npz")
        if replay:
            previous = load(path)
            differences = {
                k: float(np.max(np.abs(previous[k].astype(float) - v.astype(float))))
                for k, v in payload.items()
                if k.endswith(("states", "actions"))
            }
            rows.append(
                {
                    **s,
                    "mode": mode,
                    "seed": seed,
                    "exact": all(
                        np.array_equal(previous[k], v) for k, v in payload.items()
                    ),
                    "maximum_state_action_error": max(differences.values()),
                }
            )
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **payload)
            rows.append(
                {**s, "mode": mode, "seed": seed, **paired_metrics(payload, sources[i])}
            )
    return rows


def completed_controlled():
    """Verify the final tables and per-case traces before reusing a finished run."""
    directory = OUT / "controlled"
    if not (directory / "summary.json").is_file():
        return False
    frame = pd.read_csv(directory / "paired_event_metrics.csv")
    expected = {
        (f"constructed_{layout}_gap{gap}", mode, seed)
        for layout in LAYOUTS for gap in (12, 24, 36)
        for mode in MODES for seed in (SEEDS[:1] if mode == "tracker" else SEEDS)
    }
    saved = set(zip(frame.event_id, frame["mode"], frame.seed))
    if saved != expected or len(frame) != len(expected):
        raise ValueError("Saved controlled metrics do not cover the frozen design")
    for event, mode, seed in expected:
        if not (directory / "runs" / mode / str(seed) / (event + ".npz")).is_file():
            raise FileNotFoundError(f"Missing controlled trace: {event}, {mode}, {seed}")
    pd.read_csv(directory / "comparison_summary.csv")
    replay = json.loads((directory / "replay.json").read_text())
    if replay["paired_runs"] != len(LAYOUTS) * 3 or not replay["all_exact"]:
        raise ValueError("Saved controlled replay did not verify the complete design")
    return True


def controlled(workers):
    source_dir = OUT / "controlled/source"
    source_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        {"event_id": f"constructed_{layout}_gap{gap}", "layout": layout, "gap_m": gap}
        for layout in LAYOUTS
        for gap in (12, 24, 36)
    ]
    for s in specs:
        path = source_dir / (s["event_id"] + ".npz")
        content = constructed_source(s["layout"], s["gap_m"])
        if path.exists():
            old = load(path)
            assert all(np.array_equal(old[k], v) for k, v in content.items())
        else:
            np.savez_compressed(path, **content)
    jobs = [
        (specs[i : i + 3], mode, seed)
        for i in range(0, len(specs), 3)
        for mode in MODES
        for seed in (SEEDS[:1] if mode == "tracker" else SEEDS)
    ]
    status_path = OUT / "controlled/execution_status.json"
    completed = json.loads(status_path.read_text()) if status_path.exists() else {}
    rows = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        pending = {}
        for group, mode, seed in jobs:
            key = f"{group[0]['layout']}_{mode}_{seed}"
            if key in completed:
                saved = completed[key]
                assert saved["status"] == "complete"
                for s in group:
                    assert (
                        OUT
                        / "controlled/runs"
                        / mode
                        / str(seed)
                        / (s["event_id"] + ".npz")
                    ).exists()
                rows.extend(saved["rows"])
            else:
                pending[pool.submit(controlled_job, group, mode, seed)] = key
        for i, future in enumerate(as_completed(pending), 1):
            result = future.result()
            completed[pending[future]] = {"status": "complete", "rows": result}
            save_json(status_path, completed)
            rows.extend(result)
            print(f"Controlled completed {i}/{len(pending)} jobs", flush=True)
    frame = pd.DataFrame(rows).sort_values(["layout", "gap_m", "mode", "seed"])
    assert len(frame) == 147
    frame.to_csv(OUT / "controlled/paired_event_metrics.csv", index=False)
    metrics = [
        "action_response",
        "braking_response",
        "acceleration_response",
        "steering_response",
        "response_delay_s",
        "collision",
        "natural_collision",
        "related_fraction_precontact",
        "progress_m",
        "paired_delta_progress_m",
        "minimum_front_gap_precontact_m",
        "offroad",
    ]
    summarize(frame, ["layout", "mode"], metrics, clustered=False).to_csv(
        OUT / "controlled/comparison_summary.csv", index=False
    )
    replay_path = OUT / "controlled/replay.json"
    if not replay_path.exists():
        replays = []
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as pool:
            tasks = [
                pool.submit(
                    controlled_job, specs[i : i + 3], "history_full", SEEDS[0], True
                )
                for i in range(0, len(specs), 3)
            ]
            for task in as_completed(tasks):
                replays.extend(task.result())
        save_json(
            replay_path,
            {
                "paired_runs": len(replays),
                "integrations": 2 * len(replays),
                "all_exact": all(r["exact"] for r in replays),
                "rows": replays,
            },
        )
    save_json(
        OUT / "controlled/summary.json",
        {
            "design_cells": 21,
            "paired_runs": len(frame),
            "integrations": 2 * len(frame),
            "replay_integrations": 42,
            "technical_seeds": SEEDS,
            "all_road_steps": 149,
            "no_factual_ground_truth": True,
            "collision_runs": frame.groupby("mode")
            .collision.sum()
            .astype(int)
            .to_dict(),
        },
    )
    status_path.unlink(missing_ok=True)


def identity():
    frozen_path = (
        ROOT / "results/hierarchical_world_model/highD/evidence/reference/frozen_assets.json"
    )
    assets = json.loads(frozen_path.read_text())
    assert all(sha(ROOT / p) == digest for p, digest in assets.items()), (
        "Frozen assets changed"
    )
    paths = list((ROOT / "hierarchical_world_model/src").rglob("*.py")) + [
        Path(__file__),
        ROOT / "hierarchical_world_model/config.yaml",
    ]
    # JSON persists tuples as lists; canonicalize before checking a saved run.
    return json.loads(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "assets": assets,
                "execution_sources": {
                    str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)
                },
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("all", "existing", "controlled"), default="all"
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    complete = args.stage != "existing" and completed_controlled()
    if args.stage == "existing" or complete:
        if args.stage != "controlled":
            inputs = json.loads((OUT / "highd_reanalysis/input_hashes.json").read_text())
            assert all(sha(ROOT / p) == digest for p, digest in inputs.items()), (
                "Saved inputs changed"
            )
            analyse_existing()
        if complete:
            print("Reused the complete controlled traffic results.")
        return
    current = identity()
    path = OUT / "execution_identity.json"
    if path.exists():
        assert json.loads(path.read_text()) == current, (
            "Changed protocol/source: cannot mix completed runs"
        )
    else:
        save_json(path, current)
    if args.stage in ("all", "existing"):
        analyse_existing()
    if args.stage in ("all", "controlled"):
        controlled(args.workers)
    assert identity() == current
    save_json(
        OUT / "asset_verification.json",
        {"assets": len(current["assets"]), "unchanged_before_after": True},
    )


if __name__ == "__main__":
    main()
