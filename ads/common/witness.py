"""Sequential executable witnesses with one shared solver/tracker call cap.

Legacy batch expert selection remains available for old protocols. This solver
stops at the first fully qualified candidate and never reuses success flags.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ads.common.environment import PolicyEnvironment
from ads.common.evaluation import annotate_dependencies
from ads.common.expert import (
    Candidate,
    TeacherEnvironment,
    TeacherExecution,
    coarse_candidates,
    expert_rank,
    refine_candidates,
)
from ads.common.safety import initial_safety
from ads.diffusion_planner.label_tracking import LabelTracker
from ads.failure_search.paired_state import BudgetExceeded
from hierarchical_world_model.src.qualification import execution_qualification
from hierarchical_world_model.src.scene_geometry import initial_state_geometry

SOLVER_SCHEMA = "nominal_then_parent_cache_coarse_refine_v2"
SAFE_STOP_SOLVER_SCHEMA = "full_window_safe_stop_v1"


def valid_search_execution(instance, states, diagnostics, collision):
    """Inspect all available physics frames strictly preceding first ego contact."""
    count = max(1, len(states) - int(collision))
    event = instance.event
    flags = initial_state_geometry(
        states[:count], event.valid, event.vehicle_dimensions, event.geometry
    )
    return not flags.any() and not any(
        np.asarray(frame.get("crashed", False)).any()
        or np.asarray(frame.get("offroad", False)).any()
        for frame in diagnostics[:count - 1]
    )


@dataclass
class WitnessTrace:
    instance: object
    execution: TeacherExecution
    diagnostics: list
    qualification: dict
    dependencies: dict

    @property
    def success(self):
        return self.execution.success

    @property
    def states(self):
        return self.execution.states

    @property
    def controls(self):
        return self.execution.controls


def _finish(instance, env, candidate, terminated, info, reward, *, allow_stop=False):
    states = np.asarray(env.physics_states, np.float32)
    controls = np.asarray(env.physics_controls, np.float32).reshape(-1, 2)
    if not np.isfinite(states).all():
        raise FloatingPointError("nonfinite witness or tracker trajectory")
    qualification = execution_qualification(
        instance.event, states, env.physics_diagnostics
    )
    execution = TeacherExecution(
        candidate,
        not terminated
        and (allow_stop or not info.get("stalled", False))
        and qualification["qualified"],
        reward,
        float(states[-1, 0, 0] - states[0, 0, 0]),
        states,
        controls,
    )
    result = SimpleNamespace(
        instance=instance, states=states, diagnostics=env.physics_diagnostics, record={}
    )
    traffic = getattr(env.world, "controller", None)
    if traffic is not None:
        annotate_dependencies(result, traffic, scope="full")
    else:
        result.record = {"dependency_scope": "unavailable", "input_dependencies": {}}
    return WitnessTrace(
        instance, execution, env.physics_diagnostics, qualification, result.record
    )


def execute_witness(instance, factory, candidate, *, allow_stop=False):
    env = TeacherEnvironment(instance, factory, candidate)
    env.reset()
    terminated, truncated = any(initial_safety(instance.event)), False
    info, reward = {"stalled": False}, 0.0
    while not (terminated or truncated):
        _, value, terminated, truncated, info = env.step(0)
        reward += value
    return _finish(instance, env, candidate, terminated, info, reward, allow_stop=allow_stop)


def execute_tracking(instance, factory, witness, *, allow_stop=False):
    env = PolicyEnvironment(
        "diffusion_planner",
        [instance],
        factory,
        purpose=instance.purpose,
        random_events=False,
    )
    observation, _ = env.reset()
    tracker = LabelTracker(instance, witness.states)
    terminated, truncated = env.initial_failure, False
    info, reward = {"stalled": False}, 0.0
    while not (terminated or truncated):
        action, _ = tracker.predict(observation)
        observation, value, terminated, truncated, info = env.step(action)
        reward += value
    return _finish(instance, env, witness.execution.candidate, terminated, info, reward,
                   allow_stop=allow_stop)


@dataclass
class WitnessSolution:
    witness: WitnessTrace | None
    tracking: WitnessTrace | None
    attempts: list
    status: str

    @property
    def qualified(self):
        return (
            self.witness is not None
            and self.witness.success
            and (self.tracking is not None and self.tracking.success)
        )


def solve(
    instance,
    *,
    failed,
    execute,
    track,
    parent=None,
    cached=(),
    cap=128,
    require_labels=False,
):
    """Callbacks run the actual instance and charge the global resource ledger.

    Local call count includes every candidate AND tracker, including failures.
    Callback BudgetExceeded means no call was started. Other errors propagate.
    """
    if type(cap) is not int or not 1 <= cap <= 128:
        raise ValueError("combined witness/tracker cap must be in [1,128]")
    tried, executed, attempts = set(), [], []
    witness_calls = tracking_calls = 0
    lane = instance.event.geometry.nearest_lane(instance.event.initial_states[0, :2])
    allowed_lanes = {lane} | {
        i
        for d in (-1, 1)
        if (i := instance.event.geometry.adjacent_lane(lane, d)) is not None
    }
    nominal = Candidate(
        lane,
        float(np.clip(np.linalg.norm(instance.event.initial_states[0, 2:4]), 0, 45)),
    )
    candidates = [("nominal", nominal)]
    if parent is not None:
        candidates.append(("parent", parent))
    candidates += [("cache", c) for c in cached]
    candidates += [("coarse", c) for c in coarse_candidates(instance.event)]
    refining = False
    while True:
        if not candidates:
            if refining or not executed:
                break
            refining = True
            leaders = sorted(
                executed,
                key=lambda w: expert_rank(w.execution, instance.event),
                reverse=True,
            )[:8]
            candidates = [
                ("refined", c)
                for c in refine_candidates([w.execution.candidate for w in leaders])
            ]
            if not candidates:
                break
        origin, candidate = candidates.pop(0)
        if candidate in tried:
            continue
        tried.add(candidate)
        if (
            candidate.lane_id not in allowed_lanes
            or not np.isfinite(
                (
                    candidate.speed,
                    candidate.longitudinal_start,
                    candidate.lateral_start,
                    candidate.duration,
                )
            ).all()
            or not 0 <= candidate.speed <= 45
            or min(candidate.longitudinal_start, candidate.lateral_start) < 0
            or candidate.duration < 0.4
        ):
            attempts.append(
                {
                    "origin": origin,
                    "candidate": candidate,
                    "status": "outside_common_family",
                }
            )
            continue
        if witness_calls + tracking_calls >= cap:
            return WitnessSolution(None, None, attempts, "instance_budget_exhausted")
        try:
            witness = execute(candidate)
        except BudgetExceeded:
            return WitnessSolution(None, None, attempts, "global_budget_exhausted")
        witness_calls += 1
        executed.append(witness)
        row = {
            "origin": origin,
            "candidate": candidate,
            "safe": witness.success,
            "tracking": None,
            "status": "unsafe",
        }
        attempts.append(row)
        if not witness.success:
            continue
        if not failed and not require_labels:
            row["status"] = "safe_stepping_stone"
            return WitnessSolution(witness, None, attempts, "safe_stepping_stone")
        if witness_calls + tracking_calls >= cap:
            row["status"] = "tracking_not_started_budget"
            return WitnessSolution(None, None, attempts, "instance_budget_exhausted")
        try:
            tracking = track(witness)
        except BudgetExceeded:
            row["status"] = "tracking_not_started_budget"
            return WitnessSolution(None, None, attempts, "global_budget_exhausted")
        tracking_calls += 1
        row["tracking"] = tracking.success
        qualified_status = "qualified_failure" if failed else "qualified_demonstration"
        row["status"] = qualified_status if tracking.success else "labels_failed"
        if tracking.success:
            return WitnessSolution(witness, tracking, attempts, qualified_status)
    return WitnessSolution(None, None, attempts, "candidate_family_exhausted")
