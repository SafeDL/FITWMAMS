"""Observed-history RSS audit for the project's straight, same-direction roads.

Intel's documented nine-parameter profile is fixed. Distances and the temporal
response follow RSS paper v6 on a straight road with exact observed speeds.
The lateral margin is outside the positive-part operator, as in Lemma 4.
Intel ad-rss-lib uses a different lateral clamp and conservative immediate
restrictions; that actuator interface is not reproduced. No blame is inferred.
"""

import math
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np

from ads.common.instances import json_hash

INTEL_COMMIT = "847b9c2a0035c191ab2c8134ced4e5aae9ebf403"
PARAMETER_SOURCE = f"https://github.com/intel/ad-rss-lib/blob/{INTEL_COMMIT}/doc/ad_rss/Appendix-ParameterDiscussion.md"
FORMULA_SOURCE = f"https://github.com/intel/ad-rss-lib/blob/{INTEL_COMMIT}/ad_rss/src/structured/RssFormulas.cpp"
RESPONSE_SOURCE = f"https://github.com/intel/ad-rss-lib/blob/{INTEL_COMMIT}/ad_rss/src/structured/RssNonIntersectionConstellationChecker.cpp"
PAPER_SOURCE = "https://arxiv.org/html/1708.06374v6"
AUDIT_SCHEMA = "rss_paper_straight_road_v2"


@dataclass(frozen=True)
class IntelDefaults:
    ego_response_s: float = 1.0
    other_response_s: float = 2.0
    acceleration_max_mps2: float = 3.5
    braking_min_mps2: float = 4.0
    braking_max_mps2: float = 8.0
    correct_direction_braking_min_mps2: float = 3.0
    lateral_braking_min_mps2: float = 0.8
    lateral_acceleration_max_mps2: float = 0.2
    lateral_margin_m: float = 0.1


DEFAULTS = IntelDefaults()
PARAMETER_ID = json_hash(asdict(DEFAULTS))


def response_time(actor_id):
    # Identity, not front/rear ordering, determines the response parameter.
    return DEFAULTS.ego_response_s if actor_id == 0 else DEFAULTS.other_response_s


def safe_longitudinal_distance(follower_speed, leader_speed, follower_id):
    if (
        min(follower_speed, leader_speed) < 0
        or not np.isfinite((follower_speed, leader_speed)).all()
    ):
        raise ValueError("same-direction RSS requires finite nonnegative speeds")
    follower_speed, leader_speed = float(follower_speed), float(leader_speed)
    rho = response_time(follower_id)
    v_after = follower_speed + DEFAULTS.acceleration_max_mps2 * rho
    return max(
        0.0,
        follower_speed * rho
        + 0.5 * DEFAULTS.acceleration_max_mps2 * rho**2
        + v_after**2 / (2 * DEFAULTS.braking_min_mps2)
        - leader_speed**2 / (2 * DEFAULTS.braking_max_mps2),
    )


def _toward_offset(speed_toward, actor_id):
    rho = response_time(actor_id)
    a, b = DEFAULTS.lateral_acceleration_max_mps2, DEFAULTS.lateral_braking_min_mps2
    return (
        speed_toward * rho
        + 0.5 * a * rho**2
        + (speed_toward + a * rho) ** 2 / (2 * b)
    )


def safe_lateral_distance(left_velocity_y, right_velocity_y, left_id, right_id):
    if not np.isfinite((left_velocity_y, right_velocity_y)).all():
        raise ValueError("lateral RSS requires finite observed velocities")
    # World +y is left: motion toward the other actor is -vy for the left actor.
    return DEFAULTS.lateral_margin_m + max(
        0.0,
        _toward_offset(-left_velocity_y, left_id)
        + _toward_offset(right_velocity_y, right_id)
    )


def pair_state(states, dimensions, actor_a, actor_b):
    a, b = states[actor_a], states[actor_b]
    if min(a[2], b[2]) < 0:
        return {"applicable": False, "reason": "opposite_direction_not_covered"}
    ids = (actor_a, actor_b)
    hx, hy = {}, {}
    for actor in ids:
        heading = math.atan2(states[actor, 3], states[actor, 2])
        length, width = dimensions[actor]
        hx[actor] = 0.5 * (
            length * abs(math.cos(heading)) + width * abs(math.sin(heading))
        )
        hy[actor] = 0.5 * (
            length * abs(math.sin(heading)) + width * abs(math.cos(heading))
        )
    leader, follower = (actor_b, actor_a) if b[0] >= a[0] else (actor_a, actor_b)
    left, right = (actor_b, actor_a) if b[1] >= a[1] else (actor_a, actor_b)
    gap_lon = float(max(0.0, abs(float(b[0] - a[0])) - hx[actor_a] - hx[actor_b]))
    gap_lat = float(max(0.0, abs(float(b[1] - a[1])) - hy[actor_a] - hy[actor_b]))
    safe_lon = safe_longitudinal_distance(
        float(states[follower, 2]), float(states[leader, 2]), follower
    )
    safe_lat = safe_lateral_distance(
        float(states[left, 3]), float(states[right, 3]), left, right
    )
    lon_ok, lat_ok = gap_lon > safe_lon, gap_lat > safe_lat
    return {
        "applicable": True,
        "leader": leader,
        "follower": follower,
        "left": left,
        "right": right,
        "longitudinal_gap_m": gap_lon,
        "lateral_gap_m": gap_lat,
        "safe_longitudinal_m": safe_lon,
        "safe_lateral_m": safe_lat,
        "longitudinal_safe": lon_ok,
        "lateral_safe": lat_ok,
        "dangerous": not lon_ok and not lat_ok,
    }


def mu_lateral_velocity(positions, *, dt_s=0.04):
    """Definition 5 on the observed piecewise-linear path, with future censoring.

    This is retrospective audit information, never a policy/model input. An
    observed return to the starting position proves zero; a margin exit proves
    the signed average. No exit/return within the saved future means unknown.
    """
    positions = np.asarray(positions, float)
    if positions.ndim != 1 or not np.isfinite(positions).all() or dt_s <= 0:
        raise ValueError("mu velocity requires a finite observed 1D path")
    half_margin = DEFAULTS.lateral_margin_m / 2
    values, status = [], []
    for start in range(len(positions)):
        origin = positions[start]
        value, reason = None, "finite_future_censored"
        for j in range(start + 1, len(positions)):
            before, after = positions[j - 1] - origin, positions[j] - origin
            if after == 0 or before * after < 0:
                value, reason = 0.0, "observed_return"
                break
            if abs(after) >= half_margin:
                boundary = math.copysign(half_margin, after)
                fraction = (boundary - before) / (after - before)
                elapsed = (j - 1 - start + fraction) * dt_s
                value, reason = boundary / elapsed, "observed_margin_exit"
                break
        values.append(None if value is None else float(value))
        status.append(reason)
    return values, status


def _response_checks(
    previous, current, active, context, time_s, dt_s, mu_previous, mu_current
):
    if active is None or active["left_censored"]:
        return []
    checks = []
    # Recorded acceleration at time t describes the preceding physical interval.
    interval_start = time_s - dt_s
    for actor in active["actors"]:
        deadline = active["onset_s"] + response_time(actor)
        after_response = interval_start >= deadline - 1e-9
        if active["longitudinal_required"]:
            lower, upper = -DEFAULTS.braking_max_mps2, None
            if actor == active["follower_at_onset"]:
                upper = (
                    (0.0 if current[actor, 2] <= 1e-6 else -DEFAULTS.braking_min_mps2)
                    if after_response
                    else DEFAULTS.acceleration_max_mps2
                )
            ax = float(current[actor, 4])
            violation = ax < lower - 1e-5 or (upper is not None and ax > upper + 1e-5)
            checks.append(
                {
                    "actor": actor,
                    "axis": "longitudinal",
                    "deadline_s": deadline,
                    "interval_start_s": interval_start,
                    "interval_end_s": time_s,
                    "after_response": after_response,
                    "acceleration_mps2": ax,
                    "minimum_mps2": lower,
                    "maximum_mps2": upper,
                    "violation": violation,
                }
            )
        if active["lateral_required"]:
            toward = -1 if actor == active["left_at_onset"] else 1
            mu_before = (
                None if mu_previous[actor] is None else toward * mu_previous[actor]
            )
            mu_after = None if mu_current[actor] is None else toward * mu_current[actor]
            ay = toward * float(current[actor, 5])
            lower = None
            if after_response and (mu_before is None or mu_after is None):
                violation, upper = None, None
                condition = "mu_velocity_finite_future_censored"
            elif after_response and (
                mu_before <= 0 or active["lateral_zero_reached"].get(actor, False)
            ):
                violation = mu_after > 0
                upper = None
                condition = "do_not_resume_mu_motion_toward_other"
                active["lateral_zero_reached"][actor] = True
            elif after_response and mu_after <= 0:
                violation, upper = False, None
                condition = "mu_motion_stopped_or_away"
                active["lateral_zero_reached"][actor] = True
            else:
                upper = (
                    -DEFAULTS.lateral_braking_min_mps2
                    if after_response
                    else DEFAULTS.lateral_acceleration_max_mps2
                )
                lower = (
                    None if after_response else -DEFAULTS.lateral_acceleration_max_mps2
                )
                violation = ay > upper + 1e-5 or (
                    lower is not None and ay < lower - 1e-5
                )
                condition = (
                    "brake_toward_motion"
                    if after_response
                    else "response_acceleration_bound"
                )
            checks.append(
                {
                    "actor": actor,
                    "axis": "lateral",
                    "deadline_s": deadline,
                    "interval_start_s": interval_start,
                    "interval_end_s": time_s,
                    "after_response": after_response,
                    "toward_mu_velocity_mps": mu_after,
                    "acceleration_mps2": ay,
                    "minimum_mps2": lower,
                    "maximum_mps2": upper,
                    "condition": condition,
                    "violation": violation,
                }
            )
    return checks


def audit(states, valid, dimensions, *, dt_s=0.04, ego_pairs_only=True):
    """Maintain observed last-safe states and actor-specific response deadlines.

    A dangerous initial state has unknown prehistory. It receives measured
    distances/actions and a left-censored episode, not fabricated response blame.
    Once a non-dangerous state is observed, subsequent onsets can be evaluated.
    """
    states, valid, dimensions = (
        np.asarray(states),
        np.asarray(valid, bool),
        np.asarray(dimensions),
    )
    if (
        states.ndim != 3
        or states.shape[1:] != (7, 6)
        or not len(states)
        or valid.shape != (7,)
        or dimensions.shape != (7, 2)
    ):
        raise ValueError("invalid RSS trajectory shapes")
    if (
        not np.isfinite(states).all()
        or not np.isfinite(dimensions).all()
        or np.any(dimensions <= 0)
        or not math.isfinite(dt_s)
        or dt_s <= 0
    ):
        raise ValueError("RSS requires finite geometry and positive time step")
    mu_values, mu_status = {}, {}
    for actor in map(int, np.flatnonzero(valid)):
        mu_values[actor], mu_status[actor] = mu_lateral_velocity(
            states[:, actor, 1], dt_s=dt_s
        )
    pairs, all_checks = [], []
    for a, b in combinations(map(int, np.flatnonzero(valid)), 2):
        if ego_pairs_only and a != 0:
            continue
        samples, episodes, last_safe, active, previous_context = (
            [],
            [],
            None,
            None,
            None,
        )
        first_unsafe_lon = first_unsafe_lat = None
        for frame, current in enumerate(states):
            time_s = frame * dt_s
            context = pair_state(current, dimensions, a, b)
            if (
                frame
                and previous_context is not None
                and previous_context["applicable"]
            ):
                checks = _response_checks(
                    states[frame - 1],
                    current,
                    active,
                    previous_context,
                    time_s,
                    dt_s,
                    {i: mu_values[i][frame - 1] for i in (a, b)},
                    {i: mu_values[i][frame] for i in (a, b)},
                )
                for check in checks:
                    check["pair"] = [a, b]
                all_checks.extend(checks)
            if not context["applicable"]:
                if active is not None:
                    active["end_s"] = time_s
                    active["end_reason"] = "rule_became_inapplicable"
                active, last_safe = None, None
            else:
                first_unsafe_lon = (
                    None
                    if context["longitudinal_safe"]
                    else time_s
                    if first_unsafe_lon is None
                    else first_unsafe_lon
                )
                first_unsafe_lat = (
                    None
                    if context["lateral_safe"]
                    else time_s
                    if first_unsafe_lat is None
                    else first_unsafe_lat
                )
                if context["dangerous"] and active is None:
                    active = {
                        "actors": [a, b],
                        "onset_s": time_s,
                        "longitudinal_unsafe_observed_since_s": first_unsafe_lon,
                        "lateral_unsafe_observed_since_s": first_unsafe_lat,
                        "left_censored": last_safe is None,
                        "longitudinal_required": last_safe["longitudinal_safe"]
                        if last_safe is not None
                        else None,
                        "lateral_required": last_safe["lateral_safe"]
                        if last_safe is not None
                        else None,
                        "left_at_onset": context["left"],
                        "follower_at_onset": context["follower"],
                        "end_s": None,
                        "lateral_zero_reached": {},
                        "end_reason": "observed_horizon",
                        "response_deadlines_s": {
                            str(i): time_s + response_time(i) for i in (a, b)
                        }
                        if last_safe is not None
                        else None,
                    }
                    episodes.append(active)
                elif not context["dangerous"]:
                    if active is not None:
                        active["end_s"], active["end_reason"] = (
                            time_s,
                            "returned_non_dangerous",
                        )
                    active = None
                    last_safe = dict(context)
            samples.append(
                {
                    "time_s": time_s,
                    **context,
                    "observed_accelerations_mps2": {
                        str(i): current[i, 4:6].tolist() for i in (a, b)
                    },
                }
            )
            previous_context = context
        pairs.append({"actors": [a, b], "samples": samples, "episodes": episodes})
    return {
        "schema": AUDIT_SCHEMA,
        "parameters": asdict(DEFAULTS),
        "parameter_id": PARAMETER_ID,
        "sources": [PARAMETER_SOURCE, FORMULA_SOURCE, RESPONSE_SOURCE, PAPER_SOURCE],
        "scope": "straight road, exact observed velocities, same direction, zero extra longitudinal margin, no speed-limit clamp",
        "temporal_rule": "paper_response_interval_with_observed_history; not ad-rss-lib immediate actuator restrictions",
        "collision_responsibility_assigned": False,
        "mu_velocity_uses_observed_future_for_offline_audit_only": True,
        "mu_velocity": {
            str(i): {"values_mps": mu_values[i], "status": mu_status[i]}
            for i in mu_values
        },
        "pairs": pairs,
        "response_checks": all_checks,
        "summary": {
            "pairs": len(pairs),
            "dangerous_episodes": sum(len(p["episodes"]) for p in pairs),
            "left_censored_episodes": sum(
                e["left_censored"] for p in pairs for e in p["episodes"]
            ),
            "graded_response_intervals": sum(
                c["violation"] is not None for c in all_checks
            ),
            "censored_mu_response_intervals": sum(
                c["violation"] is None for c in all_checks
            ),
            "response_violations": sum(c["violation"] is True for c in all_checks),
        },
    }
