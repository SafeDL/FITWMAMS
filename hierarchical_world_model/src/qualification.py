"""Physical admission independent of the tested ADS's success or failure."""

from pathlib import Path

import numpy as np
import torch

from hierarchical_world_model.src.config import WorldModelConfig
from hierarchical_world_model.src.core.dynamics import (
    HIGHD_INTEGRATION_SPEED_MAX_MPS,
    DynamicsConfig,
    KinematicTrafficDynamics,
)
from hierarchical_world_model.src.core.utils import load_yaml
from hierarchical_world_model.src.scene_geometry import (
    initial_state_collision_envelope,
    initial_state_geometry,
    initial_state_separation,
    rectangle_lateral_span,
)
from hierarchical_world_model.src.tracking import (
    TrackingConfig,
    tracking_actions,
    tracking_reference,
)


def scenario_qualification(event):
    """Inspect the complete decoded reference before evaluating any ADS."""
    settings = load_yaml(Path(__file__).resolve().parents[1] / "config.yaml")
    return reference_qualification(
        event.initial_states,
        event.valid,
        event.vehicle_dimensions,
        event.geometry,
        event.soft_reference,
        tracking_config=TrackingConfig(**settings["tracking"]),
        dynamics_config=WorldModelConfig(**settings["dynamics"]),
    )


@torch.no_grad()
def nominal_tracking_geometry(
    initial_states,
    valid,
    dimensions,
    geometry,
    reference,
    tracking_config,
    dynamics_config,
):
    """Check background road occupancy and mutual separation without any ADS."""
    active = np.asarray(valid[1:], bool)
    if not active.any():
        return None, None, None
    state = torch.as_tensor(initial_states[None, 1:], dtype=torch.float64).clone()
    present = torch.as_tensor(active[None])
    target = torch.as_tensor(reference[None])
    dynamics = KinematicTrafficDynamics(
        DynamicsConfig(
            speed_max_mps=HIGHD_INTEGRATION_SPEED_MAX_MPS,
            acceleration_min_mps2=dynamics_config.min_acceleration_mps2,
            acceleration_max_mps2=dynamics_config.max_acceleration_mps2,
        )
    )
    states = [state[0].numpy().copy()]
    for index in range(len(reference) - 1):
        action = tracking_actions(
            state.float(),
            target[:, index],
            tracking_config,
            min_acceleration=dynamics_config.min_acceleration_mps2,
            max_acceleration=dynamics_config.max_acceleration_mps2,
            max_yaw_rate=dynamics_config.max_yaw_rate_rps,
        )
        state = dynamics.step(state, action.double(), present, dynamics_config.dt_s)
        states.append(state[0].numpy().copy())
    states = np.stack(states)
    heading = np.arctan2(states[..., 3], states[..., 2])
    span = rectangle_lateral_span(heading, dimensions[1:])
    clearance = geometry.boundary_clearance(states[..., :2], vehicle_width_m=span)
    pair_mask = np.triu(active[:, None] & active[None, :], 1)
    separation = initial_state_separation(states, dimensions[1:])
    minimum_pair = float(separation[:, pair_mask].min()) if pair_mask.any() else None
    envelope = initial_state_collision_envelope(
        states[1:-1], dimensions[1:], dynamics_config.dt_s
    )
    minimum_envelope = float(envelope[:, pair_mask].min()) if pair_mask.any() else None
    return float(clearance[:, active].min()), minimum_pair, minimum_envelope


def reference_qualification(
    initial_states,
    valid,
    dimensions,
    geometry,
    reference_xy,
    *,
    tracking_config,
    dynamics_config,
):
    """Apply one physical support rule to every generated world entry point."""
    initial = initial_state_geometry(initial_states, valid, dimensions, geometry)
    reasons = [
        name
        for name, failed in zip(
            ("ego_overlap", "ego_offroad", "npc_overlap", "npc_offroad"), initial
        )
        if failed
    ]
    active = valid[1:]
    reference = tracking_reference(
        initial_states[None, 1:, :2],
        reference_xy[None],
        dt=dynamics_config.dt_s,
        window=tracking_config.derivative_window,
    )[0]
    if not np.isfinite(reference).all():
        reasons.append("nonfinite_reference")
    span = rectangle_lateral_span(reference[..., 3], dimensions[1:])
    offroad = geometry.offroad(reference[..., :2], vehicle_width_m=span)
    if offroad[:, active].any():
        reasons.append("reference_offroad")
    speed, acceleration, yaw = (reference[:, active, index] for index in (2, 4, 5))
    if (speed > 70.0).any():
        reasons.append("reference_speed")
    if (
        (acceleration < dynamics_config.min_acceleration_mps2)
        | (acceleration > dynamics_config.max_acceleration_mps2)
    ).any():
        reasons.append("reference_acceleration")
    if (np.abs(yaw) > dynamics_config.max_yaw_rate_rps).any():
        reasons.append("reference_yaw_rate")
    clearance, pair_separation, envelope_separation = None, None, None
    if not reasons:
        clearance, pair_separation, envelope_separation = nominal_tracking_geometry(
            initial_states,
            valid,
            dimensions,
            geometry,
            reference,
            tracking_config,
            dynamics_config,
        )
        if clearance is not None and clearance < 0:
            reasons.append("nominal_tracking_offroad")
        if pair_separation is not None and pair_separation <= 0:
            reasons.append("nominal_tracking_npc_overlap")
        elif envelope_separation is not None and envelope_separation <= 0:
            reasons.append("nominal_tracking_collision_envelope")
    return {
        "qualified": not reasons,
        "reasons": reasons,
        "nominal_tracking_min_clearance_m": clearance,
        "nominal_tracking_min_pair_separation_m": pair_separation,
        "nominal_tracking_min_collision_envelope_separation_m": envelope_separation,
    }


def execution_qualification(event, states, diagnostics=()):
    """A successful correction must preserve the entire traffic environment."""
    states = np.asarray(states)
    flags = initial_state_geometry(
        states, event.valid, event.vehicle_dimensions, event.geometry
    )
    reasons = []
    if not np.isfinite(states).all():
        reasons.append("nonfinite_execution")
    if len(states) != len(event.soft_reference) + 1:
        reasons.append("incomplete_execution")
    for name, failed in zip(
        ("ego_overlap", "ego_offroad", "npc_overlap", "npc_offroad"),
        flags.any(axis=0),
    ):
        if failed:
            reasons.append(name)
    if any(np.asarray(row.get("crashed", False)).any() for row in diagnostics):
        reasons.append("recorded_collision")
    if any(np.asarray(row.get("offroad", False)).any() for row in diagnostics):
        reasons.append("recorded_offroad")
    return {"qualified": not reasons, "reasons": reasons}
