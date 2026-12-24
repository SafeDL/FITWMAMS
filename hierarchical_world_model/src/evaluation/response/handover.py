"""Measure constraint changes and handover timing in saved paired runs."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from process_dataset.shared.recording_split import sha256

from ...maneuver_initialization import observed_maneuver
from ...stochastic_drivers.driver_policy import physical_leader_observation
from ..opportunities import corridor_clearance
from .data import DT, OUT, ROOT, load_arrays, save_json
from .execution import controls
from .metrics import clustered_summary

INTERACTION = OUT.parent
REGRESSION = INTERACTION.parent / "regression"
TIMING = INTERACTION / "handover_process"


def first(mask):
    values = np.flatnonzero(mask)
    return int(values[0]) if len(values) else None


def sustained(mask, start=25):
    return next((i for i in range(start, len(mask) - 2) if mask[i : i + 3].all()), None)


def contact(trace):
    return next(
        (
            i
            for i, x in enumerate(
                trace["crashed"].any(-1) | trace["pairs"].any((-2, -1))
            )
            if x
        ),
        len(trace["states"]),
    )


def traces(payload):
    return [
        {k[len(arm) + 1 :]: v for k, v in payload.items() if k.startswith(arm + "_")}
        for arm in ("natural", "intervention")
    ]


def process_pair(payload, source, actor, group):
    natural, intervention = traces(payload)
    end = min(contact(natural), contact(intervention))
    nt, it = [
        np.concatenate([t["initial_states"][None], t["states"]])
        for t in (natural, intervention)
    ]
    # Actions[k] were computed from prefix[k], states[k] is its integrated end.
    delta = (
        intervention["actions"][:end, actor - 1] - natural["actions"][:end, actor - 1]
    )
    hits = {
        "braking": sustained(delta[:, 0] <= -0.2),
        "acceleration": sustained(delta[:, 0] >= 0.2),
        "steering": sustained(abs(delta[:, 1]) >= 0.01),
    }
    action = min((x for x in hits.values() if x is not None), default=None)
    owned = intervention.get("takeover_owned")
    nowned = natural.get("takeover_owned")
    handover = first(owned[:end, actor - 1]) if owned is not None else None
    preexisting = bool(nowned[:25, actor - 1].any()) if nowned is not None else None
    sizes = source["vehicle_dimensions"]
    clear, gap = corridor_clearance(it[:-1, actor], it[:-1, 0], sizes[actor], sizes[0])
    ahead = it[:-1, 0, 0] > it[:-1, actor, 0]
    relation = (clear <= 0) & ahead & (gap > 0)
    ego_a = controls(it[:-1, 0])[:, 0]
    natural_a = controls(nt[:-1, 0])[:, 0]
    observed = np.zeros(len(it) - 1, bool)
    if group in ("braking", "car_following", "lane_change_front", "lane_change_both"):
        observed = relation & (ego_a - natural_a <= -0.3)
        rule = "ego_decelerates_0.3mps2_in_target_forward_body_corridor"
    elif group in ("acceleration", "lane_change_rear"):
        observed = relation & (ego_a - natural_a >= 0.3)
        rule = "ego_accelerates_0.3mps2_in_target_forward_body_corridor"
        if group == "lane_change_rear":
            observed = (clear <= 0) & ~ahead & (ego_a - natural_a >= 0.3)
            rule = "rear_ego_accelerates_0.3mps2_in_current_body_corridor"
    elif group == "corridor_release":
        observed = ~relation & bool(relation[24])
        rule = "previously_forward_ego_leaves_actual_target_body_corridor"
    elif group in ("cut_in", "closing_cut_in", "ego_cut_in"):
        observed = relation & (np.arange(len(relation)) >= 25)
        rule = "ego_first_enters_actual_target_forward_body_corridor"
    else:
        rule = "spatial_negative_control_no_presumed_target_constraint"
    observed[:25] = False
    constraint = first(observed[:end])

    def ftime(x):
        return None if x is None else float(x * DT)


    def difference(a, b):
        return None if a is None or b is None else float((a - b) * DT)

    post = intervention["actions"][25:end, actor - 1]
    peak, saturation = (
        (None, None)
        if not len(post)
        else (
            float(abs(post[:, 0]).max()),
            float((abs(post[:, 0]) >= 7.999).sum() * DT),
        )
    )
    centers = source.get("map_polylines")
    overshoot = None
    overshoot_status = "not_recorded"
    if "target_y" in intervention:
        overshoot_status = "unaligned_legacy_optional_field"
    if (
        centers is not None
        and "target_y" in intervention
        and len(intervention["target_y"]) == len(intervention["states"])
    ):
        overshoot_status = "aligned"
        target = intervention["target_y"][:end, actor - 1]
        displacement = target - it[:end, actor, 1]
        direction = np.sign(target - it[0, actor, 1])
        active = direction != 0
        if active.any():
            overshoot = float(
                np.maximum(-displacement[active] * direction[active], 0).max()
            )
    outcome = (
        "responded"
        if action is not None
        else "not_handed_over"
        if handover is None
        else "handover_without_action"
    )
    if owned is None and action is None:
        outcome = "handover_not_recorded_without_action"
    if action is None and end < len(intervention["states"]):
        outcome += "_contact_censored"
    if action is None and end == len(intervention["states"]):
        outcome += "_fully_observed"
    index = handover if handover is not None else constraint
    support = {
        "support_time_basis": "handover"
        if handover is not None
        else "constraint"
        if constraint is not None
        else "missing"
    }
    if index is not None:
        active = source["agent_valid"][24]
        g, v, lv, lead = physical_leader_observation(
            torch.from_numpy(it[index : index + 1].astype(np.float32)),
            torch.from_numpy(active[None].copy()),
            torch.from_numpy(sizes[None].copy()),
        )
        support.update(
            speed_mps=float(v[0, actor]),
            gap_m=float(g[0, actor]) if lead[0, actor] >= 0 else None,
            closing_mps=float(v[0, actor] - lv[0, actor])
            if lead[0, actor] >= 0
            else None,
            history_frames=min(25, 25 + index),
            lateral_speed_mps=float(abs(it[index, actor, 3])),
        )
        prefix = np.concatenate([source["agent_states"][:24], it[: index + 1]])[
            -25:
        ].astype(np.float32)
        prefix_valid = np.concatenate(
            [
                source["agent_valid"][:24],
                np.broadcast_to(active, (index + 1, len(active))),
            ]
        )[-25:].copy()
        phase = observed_maneuver(
            SimpleNamespace(
                current=torch.from_numpy(it[index : index + 1].astype(np.float32)),
                current_valid=torch.from_numpy(active[None].copy()),
                history=torch.from_numpy(prefix[None]),
                history_valid=torch.from_numpy(prefix_valid[None]),
                map_polylines=torch.from_numpy(source["map_polylines"][None].copy()),
                map_polyline_valid=torch.from_numpy(
                    source["map_polyline_valid"][None].copy()
                ),
            )
        )
        support["progress"] = float(phase.progress[0, actor - 1])
        support["history_frames"] = int(phase.valid_history_frames[0, actor - 1])
        target_y = float(phase.target_y[0, actor - 1])
        dx = it[index, :, 0] - it[index, actor, 0]
        lanes = source["map_polylines"][source["map_polyline_valid"].sum(-1) >= 2]
        width = float(lanes[abs(lanes[:, 0, 1] - target_y).argmin(), 0, 4])
        adjacent = (
            active & (abs(it[index, :, 1] - target_y) < width / 2) & (abs(dx) <= 115)
        )
        adjacent[actor] = False
        front, rear = (
            bool((adjacent & (dx >= 0)).any()),
            bool((adjacent & (dx < 0)).any()),
        )
        support["visible_topology"] = (
            "both"
            if front and rear
            else "front"
            if front
            else "rear"
            if rear
            else "none"
        )
    return {
        "stimulus_s": 1.0,
        "constraint_s": ftime(constraint),
        "constraint_rule": rule,
        "handover_s": ftime(handover),
        "action_s": ftime(action),
        "constraint_to_handover_s": difference(handover, constraint),
        "handover_to_action_s": difference(action, handover),
        "stimulus_to_action_s": difference(action, 25),
        "natural_autonomy_before_stimulus": preexisting,
        "outcome": outcome,
        "handover_field_status": "recorded" if owned is not None else "not_recorded",
        "response_type": "+".join(k for k, v in hits.items() if v is not None)
        or "none",
        "paired_precontact_steps": end,
        "collision": contact(intervention) < len(intervention["states"]),
        "peak_abs_acceleration_mps2": peak,
        "brake_saturation_s": saturation,
        "lateral_overshoot_m": overshoot,
        "overshoot_field_status": overshoot_status,
        "constraint_gap_m": float(gap[constraint]) if constraint is not None else None,
        **support,
    }


def analyze_handover():
    TIMING.mkdir(parents=True, exist_ok=True)
    rows, inputs = [], {}
    specs = pd.read_csv(REGRESSION / "response_event_runs_with_actual_opportunity.csv")
    for r in specs.itertuples():
        if r.mode not in ("tracker", "history_full", "history_autonomous"):
            continue
        base = (
            REGRESSION
            / "response"
            / ("pressure" if r.scope == "original_pressure" else "qualified")
        )
        path = base / "runs" / r.mode / str(r.seed) / (r.event_id + ".npz")
        src = base / "cohort/sources" / (r.event_id + ".npz")
        row = process_pair(load_arrays(path), load_arrays(src), int(r.target_actor), r.group)
        rows.append(
            {
                "dataset": "highd",
                "event_id": r.event_id,
                "recording": r.recording,
                "mode": r.mode,
                "seed": r.seed,
                "group": r.group,
                "scope": r.scope,
                **row,
            }
        )
        inputs[str(path.relative_to(ROOT))] = sha256(path)
        inputs[str(src.relative_to(ROOT))] = sha256(src)
    controlled = pd.read_csv(INTERACTION / "controlled/paired_event_metrics.csv")
    for r in controlled.itertuples():
        path = (
            INTERACTION
            / "controlled/runs"
            / r.mode
            / str(r.seed)
            / (r.event_id + ".npz")
        )
        src = INTERACTION / "controlled/source" / (r.event_id + ".npz")
        row = process_pair(load_arrays(path), load_arrays(src), 1, r.layout)
        rows.append(
            {
                "dataset": "controlled",
                "event_id": r.event_id,
                "recording": 0,
                "mode": r.mode,
                "seed": r.seed,
                "group": r.layout,
                "scope": "fixed_topology",
                "gap_m_design": r.gap_m,
                **row,
            }
        )
        inputs[str(path.relative_to(ROOT))] = sha256(path)
        inputs[str(src.relative_to(ROOT))] = sha256(src)
    # The retained common-actual-prefix branch is a diagnostic, not an
    # always-autonomous baseline or a new human-response label.
    base = REGRESSION / "response/release_diagnostic"
    val = pd.read_csv(base / "event_runs.csv").assign(origin="release_diagnostic")
    val_baselines = pd.read_csv(
        REGRESSION / "response/release_baselines/event_runs.csv"
    )
    val_baselines = val_baselines[
        val_baselines["mode"].isin(("tracker", "history_full", "history_autonomous"))
    ].assign(origin="release_baselines")
    val = pd.concat([val, val_baselines], ignore_index=True)
    cache = (
        ROOT / "natural_dataset/highD/prepared/sequence_cache"
    )
    arrays = {
        k: np.load(cache / (k + ".npy"), mmap_mode="r")
        for k in (
            "agent_states",
            "agent_valid",
            "vehicle_dimensions",
            "map_polylines",
            "map_polyline_valid",
            "sequence_id",
        )
    }
    prefix_checks = []
    for r in val.itertuples():
        base = REGRESSION / "response" / r.origin
        index = int(r.source_row)
        assert str(arrays["sequence_id"][index]) == r.sequence_id
        src = {k: np.asarray(v[index]) for k, v in arrays.items() if k != "sequence_id"}
        path = base / "runs" / r.mode / str(r.seed) / (r.event_id + ".npz")
        row = process_pair(load_arrays(path), src, int(r.target_actor), r.group)
        if r.origin == "release_diagnostic":
            reference = (
                REGRESSION
                / "response/release_baselines/runs/history_full"
                / str(r.seed)
                / (r.event_id + ".npz")
            )
            actual, original = load_arrays(path), load_arrays(reference)
            for arm in ("natural", "intervention"):
                for suffix in ("states", "actions"):
                    np.testing.assert_array_equal(
                        actual[arm + "_" + suffix][:25],
                        original[arm + "_" + suffix][:25],
                    )
            prefix_checks.append(
                {
                    "event_id": r.event_id,
                    "seed": r.seed,
                    "identical_state_and_action_prefix_frames": 25,
                }
            )
        rows.append(
            {
                "dataset": "val_common_prefix",
                "event_id": r.event_id,
                "recording": r.recording,
                "mode": r.mode,
                "seed": r.seed,
                "group": r.group,
                "scope": "forced_target_autonomy_diagnostic"
                if r.origin == "release_diagnostic"
                else "qualified_val_comparison",
                **row,
            }
        )
        inputs[str(path.relative_to(ROOT))] = sha256(path)
    inputs[str((base / "event_runs.csv").relative_to(ROOT))] = sha256(
        base / "event_runs.csv"
    )
    frame = pd.DataFrame(rows)
    frame["cross_mode_common_precontact_steps"] = frame.groupby(
        ["dataset", "event_id"]
    ).paired_precontact_steps.transform("min")
    frame["action_within_cross_mode_common_prefix"] = frame.action_s.notna() & (
        frame.action_s < frame.cross_mode_common_precontact_steps * DT
    )
    frame.to_csv(TIMING / "paired_process.csv", index=False)
    save_json(TIMING / "val_common_prefix_checks.json", prefix_checks)
    frame.groupby(
        ["dataset", "scope", "group", "mode", "outcome"], dropna=False
    ).size().rename("paired_runs").reset_index().to_csv(
        TIMING / "outcome_counts.csv", index=False
    )
    highd = frame[frame.dataset == "highd"]
    clustered_summary(
        highd,
        ["scope", "group", "mode"],
        [
            "constraint_to_handover_s",
            "handover_to_action_s",
            "stimulus_to_action_s",
            "peak_abs_acceleration_mps2",
            "brake_saturation_s",
            "lateral_overshoot_m",
        ],
    ).to_csv(TIMING / "summary.csv", index=False)
    save_json(TIMING / "input_hashes.json", inputs)
    save_json(
        TIMING / "protocol.json",
        {
            "new_traffic_runs": 0,
            "highd_pairs": int((frame.dataset == "highd").sum()),
            "controlled_pairs": int((frame.dataset == "controlled").sum()),
            "val_pairs": int((frame.dataset == "val_common_prefix").sum()),
            "val_forced_target_diagnostic_pairs": int(
                (frame.scope == "forced_target_autonomy_diagnostic").sum()
            ),
            "timing": "input-state index k for action[k], not integrated endpoint; target-specific; signed differences; missing never zero",
            "constraints": "fixed current-state geometry and observed ego motion; not human reaction onset or fault labels",
            "detection": "own-mode delta .2mps2 or .01rad/s sustained3frames before either first contact",
            "source": sha256(__file__),
        },
    )
