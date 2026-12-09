"""Evaluation adapter with explicit state/action indexing and arbitrary horizon.

Real source arrays contain 25 observations up to x_0 and T subsequent states.
Returned actions[k] are u_k; states[k] are x_(k+1). No state is overwritten.
The diffusion generator remains a separate 149-step component.
"""

import numpy as np
import torch

from ..data import ego_controls
from ..highway import HighwayEnvClosedLoopWorld


@torch.no_grad()
def logged_traffic_rollout(
    arrays,
    plans,
    randomness,
    *,
    controller=None,
    ads_controls=None,
    tracking_config=None,
    device="cpu"
):
    logged = np.asarray(arrays["agent_states"], np.float32)
    valid = np.asarray(arrays["agent_valid"], bool)
    if logged.ndim != 4 or logged.shape[2:] != (7, 6) or logged.shape[1] < 26:
        raise ValueError("Source states must be [batch,25+T,7,6], T>=1")
    if valid.shape != logged.shape[:-1]:
        raise ValueError("Source validity must match every state")
    if not np.isfinite(logged[valid]).all():
        raise ValueError("Valid source observations must be finite")
    active = valid[:, 24]
    if not np.array_equal(
        valid[:, 24:], np.broadcast_to(active[:, None], valid[:, 24:].shape)
    ):
        raise ValueError(
            "This fixed-actor adapter requires continuous execution visibility"
        )
    steps = logged.shape[1] - 25
    randomness.validate()
    if randomness.batch_size != len(logged) or randomness.response_steps < steps:
        raise ValueError("Random arrays must cover batch and every execution step")
    reference = np.asarray(plans, np.float32)
    if (
        reference.ndim != 4
        or reference.shape[0] != len(logged)
        or reference.shape[2:] != (6, 2)
        or not reference.shape[1]
    ):
        raise ValueError("Reference must be nonempty [batch,F,6,2]")
    if not np.isfinite(reference).all():
        raise ValueError("Reference must be finite")
    controls = ego_controls(logged[:, 24:-1, 0], logged[:, 25:, 0], 0.04)
    if ads_controls is not None:
        controls = np.asarray(ads_controls, np.float32)
    if controls.shape != (len(logged), steps, 2) or not np.isfinite(controls).all():
        raise ValueError("Controls must cover exactly T finite [a,yaw_rate] actions")
    world = HighwayEnvClosedLoopWorld(
        device=device, controller=controller, tracking_config=tracking_config
    )
    world.reset(
        logged[:, 24],
        active,
        reference,
        arrays["map_polylines"],
        arrays["map_polyline_valid"],
        vehicle_dimensions=arrays["vehicle_dimensions"],
        exogenous_state=randomness,
        initial_history=logged[:, :25],
        initial_history_valid=valid[:, :25],
    )
    calls = np.zeros(len(logged), int)
    for index, traffic in enumerate(world.traffic):
        original = traffic.road.step

        def counted(dt, *, index=index, original=original):
            calls[index] += 1
            return original(dt)

        traffic.road.step = counted
    initial = world.states.cpu().numpy().copy()
    trace = {}
    keys = {
        "states": "agent_states",
        "actions": "background_actions",
        "base_actions": "base_background_actions",
        "crashed": "crashed",
        "offroad": "offroad",
        "pairs": "collision_pairs",
    }
    controls = torch.as_tensor(controls, device=device)
    for frame in range(steps):
        result = world.advance_response(controls[:, frame])
        for name, key in keys.items():
            value = result[key].detach().cpu().numpy()
            trace.setdefault(name, []).append(
                value[:, 0].copy()
                if name in ("actions", "base_actions")
                else value.copy()
            )
        for name, value in result.items():
            if name.startswith("takeover_") and isinstance(value, torch.Tensor):
                trace.setdefault(name, []).append(value.detach().cpu().numpy().copy())
        if controller is not None:
            for name, field in (
                ("target_y", "_autonomous_lane_target_y"),
                ("committed", "_autonomous_lane_active"),
                ("path_waiting", "_lane_path_waiting"),
                ("maneuver_phase", "_maneuver_phase"),
            ):
                value = getattr(controller, field, None)
                if value is None:
                    dtype = (
                        np.float32
                        if name == "target_y"
                        else np.int64 if name == "maneuver_phase" else bool
                    )
                    value = np.zeros((len(logged), 6), dtype=dtype)
                else:
                    value = value.detach().cpu().numpy().copy()
                trace.setdefault(name, []).append(value)
            # Zero placeholders before ownership do not declare an intent.
            ownership = result.get("takeover_owned")
            trace.setdefault("autonomous_intent_valid", []).append(
                np.zeros((len(logged), 6), bool)
                if ownership is None
                else ownership.detach().cpu().numpy().copy()
            )
    output = {k: np.stack(v, axis=1) for k, v in trace.items()}
    output.update(initial_states=initial, road_step_calls=calls)
    return output
