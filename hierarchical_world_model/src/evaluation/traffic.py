"""Shared baselines and paired metrics for frozen traffic evaluation."""

import numpy as np
import torch

from ..maneuver_initialization import (
    ObservedManeuverAutonomous,
    ObservedManeuverTakeover,
)
from ..npc_experiments.lateral import lane_events
from ..stochastic_drivers.driver_policy import physical_leader_observation
from ..stochastic_drivers.idm_population import sample_theta
from ..stochastic_drivers.online import calibrated_mobil_parameters
from ..takeover import AlwaysAutonomous, TakeoverConfig, TakeoverController
from .diagnostics import ApplicabilityDiagnostics
from .opportunities import ONSET, corridor_clearance, first_sustained

DT = 0.04


def make_controller(arm, config, draws, population, fit):
    if arm == "tracker":
        return None
    cls = AlwaysAutonomous if arm == "autonomous" else TakeoverController
    return cls(
        sample_theta(population, draws.driver_latent),
        maneuver_latent=draws.maneuver_latent,
        takeover_config=TakeoverConfig(**config["takeover"]),
        **calibrated_mobil_parameters(fit["mobil"]),
    )


def first_persistent(mask):
    hits = np.flatnonzero(
        np.convolve(np.asarray(mask, int), np.ones(3, int), mode="valid") == 3
    )
    return int(hits[0]) if len(hits) else None


def first_contact(trace, index):
    mask = trace["crashed"][index].any(-1) | trace["pairs"][index].any(axis=(-2, -1))
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else 149


def continuity(trace, k):
    results = []
    entered = trace.get("takeover_started")
    if entered is None:
        return results
    for f, slot in np.argwhere(entered[k]):
        actor = slot + 1
        if trace["crashed"][k, f, actor] or (f and trace["crashed"][k, f - 1, actor]):
            continue
        before = (
            trace["initial_states"][k, actor]
            if f == 0
            else trace["states"][k, f - 1, actor]
        )
        after = trace["states"][k, f, actor]
        action = trace["actions"][k, f, slot]
        speed, angle = (
            np.linalg.norm(before[2:4].astype(float)),
            np.arctan2(before[3], before[2]),
        )
        # These highD cases never reach the integrator's speed saturation.
        assert 0 < speed + float(action[0]) * DT < 100
        predicted_position = before[:2] + (
            speed * DT + 0.5 * action[0] * DT**2
        ) * np.array([np.cos(angle), np.sin(angle)])
        heading = angle + action[1] * DT
        predicted_velocity = (speed + action[0] * DT) * np.array(
            [np.cos(heading), np.sin(heading)]
        )
        previous = (
            trace["actions"][k, f - 1, slot]
            if f
            else np.array(
                [
                    before[4] * np.cos(angle) + before[5] * np.sin(angle),
                    (-before[4] * np.sin(angle) + before[5] * np.cos(angle))
                    / max(speed, 0.5),
                ]
            )
        )
        results.append(
            {
                "frame": int(f),
                "actor": int(slot),
                "position_integration_residual_m": float(
                    np.linalg.norm(after[:2] - predicted_position)
                ),
                "velocity_integration_residual_mps": float(
                    np.linalg.norm(after[2:4] - predicted_velocity)
                ),
                "acceleration_step_mps2": float(abs(action[0] - previous[0])),
                "yaw_rate_step_rps": float(abs(action[1] - previous[1])),
            }
        )
    return results


def contact_frame(trace):
    hits = np.flatnonzero(trace["crashed"].any(-1) | trace["pairs"].any(axis=(-2, -1)))
    return int(hits[0]) if len(hits) else 149


def intervention_record(spec, arm, seed, trace, natural, arrays):
    """Measure each intervention against its own mode/event/randomness baseline."""
    slot, onset = spec["actor"], spec["onset_frame"]
    actor = slot + 1
    end = min(contact_frame(trace), contact_frame(natural))
    delta = trace["actions"][:, slot] - natural["actions"][:, slot]
    kinds = {
        "brake": delta[:, 0] < -0.2,
        "accelerate": delta[:, 0] > 0.2,
        "steer": abs(delta[:, 1]) > 0.01,
    }
    starts = {
        k: first_persistent(mask[onset:end]) if end - onset >= 3 else None
        for k, mask in kinds.items()
    }
    expected = (
        "accelerate"
        if spec["kind"] in ("acceleration", "corridor_release")
        else "brake"
    )
    response_kinds = ("accelerate",) if expected == "accelerate" else ("brake", "steer")
    delays = [starts[k] for k in response_kinds if starts[k] is not None]
    dimensions = np.asarray(arrays["vehicle_dimensions"][spec["row"]])
    state = trace["states"]
    heading = np.arctan2(state[..., 3], state[..., 2])
    extent_x = 0.5 * (
        dimensions[:, 0] * abs(np.cos(heading))
        + dimensions[:, 1] * abs(np.sin(heading))
    )
    extent_y = 0.5 * (
        dimensions[:, 1] * abs(np.cos(heading))
        + dimensions[:, 0] * abs(np.sin(heading))
    )
    overlapping = (
        abs(state[:, 0, 1] - state[:, actor, 1]) <= extent_y[:, 0] + extent_y[:, actor]
    )
    overlapping[:onset] = False
    gap = state[:, 0, 0] - state[:, actor, 0] - extent_x[:, 0] - extent_x[:, actor]
    owned = trace.get("takeover_started", np.zeros((149, 6), bool))
    hits = np.flatnonzero(owned[:, slot])
    group = "closing_cut_in" if spec["cohort"] == "closing_cut_in" else spec["kind"]
    first_contact = contact_frame(trace)
    first_pairs = (
        np.argwhere(np.triu(trace["pairs"][first_contact], 1)).tolist()
        if first_contact < 149
        else []
    )
    record = dict(
        group=group,
        kind=spec["kind"],
        case=spec["case"],
        row=spec["row"],
        recording=spec["recording"],
        sequence_id=spec["sequence_id"],
        arm=arm,
        seed=int(seed),
        target_actor=actor,
        response_type="+".join(k for k, v in starts.items() if v is not None) or "none",
        expected_response=bool(delays),
        response_delay_s=float(min(delays) * 0.04) if delays else None,
        opposite_longitudinal_response=starts[
            "brake" if expected == "accelerate" else "accelerate"
        ]
        is not None,
        collision=bool(trace["crashed"].any()),
        target_collision=bool(trace["crashed"][:, actor].any()),
        ego_collision=bool(trace["crashed"][:, 0].any()),
        first_contact_time_s=(
            (first_contact + 1) * 0.04 if first_contact < 149 else None
        ),
        first_contact_pairs=first_pairs,
        minimum_gap_m=float(gap[overlapping].min()) if overlapping.any() else None,
        target_admission_s=float(hits[0] * 0.04) if len(hits) else None,
        paired_precontact_end_frame=end,
        prefix_state_error=float(
            np.max(abs(state[:onset] - natural["states"][:onset]))
        ),
        prefix_action_error=float(
            np.max(abs(trace["actions"][:onset] - natural["actions"][:onset]))
        ),
    )
    curves = [
        dict(
            group=group,
            case=spec["case"],
            row=spec["row"],
            recording=spec["recording"],
            arm=arm,
            seed=int(seed),
            action_time_s=f * 0.04,
            state_time_s=(f + 1) * 0.04,
            acceleration_mps2=float(trace["actions"][f, slot, 0]),
            natural_acceleration_mps2=float(natural["actions"][f, slot, 0]),
            yaw_rate_rps=float(trace["actions"][f, slot, 1]),
            natural_yaw_rate_rps=float(natural["actions"][f, slot, 1]),
            longitudinal_gap_m=float(gap[f]) if overlapping[f] else None,
            owned=bool(trace.get("takeover_owned", np.zeros((149, 6), bool))[f, slot]),
        )
        for f in range(149)
    ]
    return record, curves


def measure(spec, mode, seed, trace, natural, arrays, index):
    local = {
        "actor": spec["actor"] - 1,
        "onset_frame": ONSET,
        "kind": spec["kind"],
        "cohort": spec.get("cohort", "nominal_opportunity"),
        "case": spec["case"],
        "row": index,
        "recording": spec["recording"],
        "sequence_id": spec["sequence_id"],
    }
    record, _ = intervention_record(local, mode, seed, trace, natural, arrays)
    actor = spec["actor"]
    slot = actor - 1
    end = record["paired_precontact_end_frame"]
    actual = np.concatenate((trace["initial_states"][None], trace["states"]))
    dimensions = arrays["vehicle_dimensions"][index]
    clear, _ = corridor_clearance(
        actual[:, actor], actual[:, 0], dimensions[actor], dimensions[0]
    )
    released = (
        first_sustained(clear[: end + 1] > 0.2)
        if spec["kind"] == "corridor_release"
        else None
    )
    _, _, _, leaders = physical_leader_observation(
        torch.from_numpy(actual),
        torch.from_numpy(
            np.broadcast_to(arrays["agent_valid"][index, 24], actual.shape[:-1]).copy()
        ),
        torch.from_numpy(np.broadcast_to(dimensions, (*actual.shape[:-1], 2)).copy()),
    )
    record.update(
        event_id=spec["event_id"],
        mode=mode,
        source_row=spec["row"],
        nominal_opportunity_time_s=spec.get("nominal_opportunity_time_s"),
        actual_corridor_release_time_s=(
            released * 0.04 if released is not None else None
        ),
        ego_is_actual_leader_at_stimulus=bool(leaders[ONSET, actor] == 0),
        collision=bool(trace["crashed"].any() or trace["pairs"].any()),
        observation_status=(
            "responded_before_contact"
            if record["expected_response"]
            else (
                "contact_terminated_without_response"
                if end < 149
                else "no_contact_no_response"
            )
        ),
        target_minimum_acceleration_mps2=(
            float(trace["actions"][ONSET:end, slot, 0].min()) if end > ONSET else None
        ),
        target_maximum_acceleration_mps2=(
            float(trace["actions"][ONSET:end, slot, 0].max()) if end > ONSET else None
        ),
    )
    accelerating = spec["kind"] in ("acceleration", "corridor_release")
    delta = (
        trace["actions"][ONSET:end, slot, 0] - natural["actions"][ONSET:end, slot, 0]
    )
    directed = delta > 0.2 if accelerating else delta < -0.2
    first = first_persistent(directed) if len(directed) >= 3 else None
    action = (
        trace["actions"][ONSET + first : ONSET + first + 3, slot, 0]
        if first is not None
        else np.array([])
    )
    record["response_actual_action"] = (
        (
            ("positive_acceleration" if accelerating else "reduced_acceleration")
            if (action > 0).all()
            else (
                ("reduced_braking" if accelerating else "braking")
                if (action <= 0).all()
                else "mixed_sign"
            )
        )
        if len(action)
        else (
            "steering_only"
            if record["expected_response"] and not accelerating
            else (
                "no_positive_delta_response"
                if accelerating
                else "no_negative_delta_response"
            )
        )
    )
    centers = np.sort(
        arrays["map_polylines"][
            index, arrays["map_polyline_valid"][index].any(-1), 0, 1
        ]
    )
    events, _, _ = lane_events(
        actual[: end + 1],
        np.broadcast_to(arrays["agent_valid"][index, 24], actual[: end + 1].shape[:-1]),
        centers,
        dimensions,
    )
    target_events = [e for e in events if e["vehicle"] == actor]
    record["target_lane_crossed_precontact"] = any(
        e["cross_frame"] > ONSET for e in target_events
    )
    record["target_lane_completed_precontact"] = any(
        e["cross_frame"] > ONSET and e["completed"] for e in target_events
    )
    record["target_peak_absolute_yaw_rate_rps"] = (
        float(abs(trace["actions"][ONSET:end, slot, 1]).max()) if end > ONSET else None
    )
    if released is not None:
        t = released
        gap, speed, _, leader = physical_leader_observation(
            torch.from_numpy(actual[t : t + 1]),
            torch.from_numpy(arrays["agent_valid"][index, 24][None]),
            torch.from_numpy(dimensions[None]),
        )
        j = int(leader[0, actor])
        record["remaining_front_actor_at_actual_release"] = j
        record["remaining_front_gap_at_actual_release_m"] = (
            float(gap[0, actor]) if j >= 0 else None
        )
        record["target_speed_at_actual_release_mps"] = float(speed[0, actor])
        record["response_time_relative_actual_release_s"] = (
            (ONSET * 0.04 + record["response_delay_s"] - released * 0.04)
            if record["expected_response"]
            else None
        )
    for field in (
        "physical_release",
        "release_blocked_by_reference",
        "release_blocked_by_maneuver",
    ):
        key = "diagnostic_" + field
        record[field + "_precontact_frames"] = (
            int(trace[key][ONSET:end, slot].sum()) if key in trace else None
        )
    all_mask = (~trace.get("takeover_owned", np.ones((149, 6), bool))) & arrays[
        "agent_valid"
    ][index, 25:, 1:]
    exact = np.all(trace["actions"] == trace["base_actions"], axis=-1)
    mask = all_mask.copy()
    mask[end:] = False
    record["unowned_actor_frames"] = int(mask.sum())
    record["exact_unowned_actor_frames"] = int((mask & exact).sum())
    record["reference_invariant_window"] = "paired_precontact_excluding_contact_step"
    record["all_frames_unowned_actor_frames"] = int(all_mask.sum())
    record["all_frames_exact_unowned_actor_frames"] = int((all_mask & exact).sum())
    record["postcontact_unowned_action_mismatch_frames"] = int(
        (all_mask[end:] & ~exact[end:]).sum()
    )
    if "full" in mode or mode == "stimulus_target_autonomous":
        continuity_rows = continuity({k: v[None] for k, v in trace.items()}, 0)
        rows = [r for r in continuity_rows if r["frame"] < end]
        for key in (
            "position_integration_residual_m",
            "velocity_integration_residual_mps",
            "acceleration_step_mps2",
            "yaw_rate_step_rps",
        ):
            record["handover_max_" + key] = max((r[key] for r in rows), default=None)
    return record


class MeasuredFull(ApplicabilityDiagnostics, TakeoverController):
    pass


class MeasuredHistoryFull(ApplicabilityDiagnostics, ObservedManeuverTakeover):
    pass


def controller_for(mode, config, draws, population, fit):
    if mode == "tracker":
        return None
    cls = {
        "frozen_full": MeasuredFull,
        "history_full": MeasuredHistoryFull,
        "frozen_autonomous": AlwaysAutonomous,
        "history_autonomous": ObservedManeuverAutonomous,
    }[mode]
    return cls(
        sample_theta(population, draws.driver_latent),
        maneuver_latent=draws.maneuver_latent,
        takeover_config=TakeoverConfig(**config["takeover"]),
        **calibrated_mobil_parameters(fit["mobil"]),
    )


def compare_trace(actual, recorded):
    """Compare every recorded field without padding or dropping missing data."""
    mismatches = []
    maximum = 0.0
    for key, expected in recorded.items():
        if key not in actual:
            mismatches.append(key + ":missing")
            continue
        value = actual[key]
        if value.shape != expected.shape:
            mismatches.append(key + ":shape")
            continue
        if not np.array_equal(value, expected):
            mismatches.append(key)
        if np.issubdtype(value.dtype, np.number) and value.size:
            maximum = max(
                maximum,
                float(np.max(abs(value.astype(float) - expected.astype(float)))),
            )
    return {
        "bitwise_equal_on_recorded_fields": not mismatches,
        "mismatched_fields": mismatches,
        "maximum_absolute_error": maximum,
    }
