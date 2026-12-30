"""Check that sampled background plans can be tracked inside Lanelet2 footprints."""

from types import SimpleNamespace

import numpy as np

from hierarchical_world_model.rounD.world import (
    DT,
    constrained_tracking,
    tangent,
    track_reference,
)
from process_dataset.rounD.config import N


def preview_actor(scene, slot, reference, control, *, stop_on_failure=False):
    """Map-only prediction of the bounded controls used during Road.step."""
    first, last = scene.activity[slot]
    initial = reference[first]
    state = np.r_[initial[:4], 0., 0.]
    size = scene.size[slot]
    path = scene.paths[slot]
    vehicle = SimpleNamespace(LENGTH=float(size[0]), position=state[:2], heading=float(state[2]),
                              speed=float(state[3]), path=path)
    commands = np.empty((1, 2))
    footprint = np.broadcast_to(initial[:3], (N, 3)).copy()
    present = np.zeros(N, dtype=bool)
    present[first] = True
    failure = -1
    for frame in range(first, N - 1):
        acceleration, steering = track_reference(vehicle, reference, frame, control)
        commands[0] = (np.clip(acceleration, max(-control.brake_limit, -vehicle.speed / DT), control.accel_limit),
                       np.clip(steering, -control.steering_limit, control.steering_limit))
        if slot:
            constrained_tracking(scene.graph, state[None], size[None], commands, [0], control)
        acceleration, steering = commands[0]
        beta = np.arctan(.5 * np.tan(steering))
        advance = DT * vehicle.speed
        state[:2] += advance * tangent(vehicle.heading + beta)
        state[2] += advance * np.sin(beta) * 2 / vehicle.LENGTH
        state[3] = max(0., vehicle.speed + acceleration * DT)
        state[4:] = commands[0]
        vehicle.heading = float(state[2])
        vehicle.speed = float(state[3])
        if (
            last < N - 1
            and frame + 1 >= last
            and np.linalg.norm(state[:2] - reference[last, :2]) <= 1.6
            and path.to_frenet(state[:3])[0] >= reference[last, 4] - 0.45
        ):
            break
        footprint[frame + 1] = state[:3]
        present[frame + 1] = True
        if failure < 0 and not scene.graph.on_road(state[:3], size):
            failure = frame + 1
            if stop_on_failure:
                break
    return footprint, present, failure


def first_boundary_failure(scene, slot, reference, control):
    return preview_actor(scene, slot, reference, control, stop_on_failure=True)[2]
