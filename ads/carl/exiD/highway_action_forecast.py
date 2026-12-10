"""Origin-only displacement of CaRL's first normalized action over the 1.5 s Val horizon."""

from types import SimpleNamespace

import numpy as np

from ads.common.control import carl_action_commands
from ads.common.lanelet_native import due
from ads.common.new_ads_adaptation_data import recorded_inputs
from ads.common.new_ads_admission import physical_command
from ads.common.randomness import PolicyRandomContext
from hierarchical_world_model.exid_ind.curved_world import (
    DT,
    CurvedLane,
    CurvedVehicle,
    Road,
    RoadNetwork,
    snapshot,
)
from process_dataset.shared.recording_split import SEED


def project(inputs, action, assets):
    """The road receives only the ego, lane geometry, intake kinematics and held action."""
    origin = inputs.world
    initial = origin.trace[0, 0]
    route = origin.scene.paths[0]
    station = route.to_frenet(initial[:3])[0]
    limit = origin.scene.graph.lanes[int(route.lane(station))].speed_limit
    road = Road(RoadNetwork())
    road.network.add_lane("source_0", "target_0", CurvedLane(route, limit, 3.5))
    ego = CurvedVehicle(road, initial[:3], initial[3], origin.size[0], route, 0, assets.speed_limit)
    road.vehicles = [ego]
    trace = np.zeros((39, 1, 6))
    trace[0, 0] = initial
    state = SimpleNamespace(trace=trace, frame=0)
    for i in range(38):
        state.frame = i
        speed, acceleration, steering = trace[i, 0, 3:]
        if due(i):
            a, rate = carl_action_commands(action, steering=steering, speed=speed, acceleration=acceleration)
            target = SimpleNamespace(acceleration=a, rate=rate)
        a, steer = physical_command(state, target)
        lo = max(-assets.control.brake_limit, -speed / DT)
        hi = min(assets.control.accel_limit, max(0.0, (assets.speed_limit - speed) / DT))
        ego.act(
            {
                "acceleration": float(np.clip(a, lo, hi)),
                "steering": float(
                    np.clip(steer, -assets.control.steering_limit, assets.control.steering_limit)
                ),
            }
        )
        road.step(DT)
        trace[i + 1] = snapshot(road.vehicles)
    return trace[:, 0, :2]


def scores(adapter, observations, assets, rows):
    times = 0.1 * np.arange(1, 16)
    grid = np.arange(39) * DT
    output = []
    for r in rows:
        inputs = recorded_inputs(observations, r)
        adapter.reset(inputs, PolicyRandomContext("carl", SEED, "development", r["instance_id"]))
        action = adapter.decide(inputs.build()).actor
        prediction = project(inputs, action, assets)
        if not inputs.world.present[:39, 0].all():
            raise ValueError("Incomplete 1.5 s target")
        xy = inputs.world.trace[:39, 0, :2]
        delta = np.stack([np.interp(times, grid, prediction[:, i] - xy[:, i]) for i in (0, 1)], axis=1)
        output.append(
            {
                "instance_id": r["instance_id"],
                "recording_id": r["recording_id"],
                "task": r["task"],
                "ade_1_5s_m": float(np.linalg.norm(delta, axis=1).mean()),
                "initial_longitudinal": float(action[0]),
                "initial_steering": float(action[1]),
            }
        )
    return output
