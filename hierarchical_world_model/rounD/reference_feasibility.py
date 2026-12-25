"""Check that sampled background plans can be tracked inside Lanelet2 footprints."""

from types import SimpleNamespace

import numpy as np

from diffusion.rounD.reference import curved_reference
from hierarchical_world_model.rounD.world import (
    DT,
    constrained_tracking,
    tangent,
    track_reference,
)
from normalizing_flow.rounD.conditions import Scene
from process_dataset.rounD.config import N
from process_dataset.shared.geometry import wrap
from process_dataset.shared.safety_envelope_risk import oriented_box_gap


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


def retime_reference(reference, first, last, failure, lag):
    result = reference.copy()
    span = last - first
    knot = np.clip(failure - first, 4, span)
    steps = np.arange(span + 1)
    ramp = np.sin(.5 * np.pi * np.clip(steps / max(knot, 14), 0, 1)) ** 2
    release = np.sin(.5 * np.pi * np.clip((steps - knot) / max(span - knot, 24), 0, 1)) ** 2
    positions = first + np.maximum.accumulate(np.clip(steps - lag * ramp * (1. - .60 * release), 0, span))
    source = np.arange(N)
    active = slice(first, last + 1)
    for column in (0, 1, 4, 5):
        result[active, column] = np.interp(positions, source, reference[:, column])
    result[active, 2] = wrap(np.interp(positions, source, np.unwrap(reference[:, 2])))
    result[first + 1:last + 1, 3] = np.linalg.norm(np.gradient(result[active, :2], axis=0), axis=1)[1:] / DT
    result[last + 1:] = result[last]
    result[last + 1:, 3] = 0.
    return result


def keep_feasible_references(scene, references, control, make_alternatives):
    """Use a smaller geometric change only when the nominal reference cannot be tracked."""
    failures = {i: f for i in range(1, len(scene.routes))
                if (f := first_boundary_failure(scene, i, references[i], control)) >= 0}
    for i, f in list(failures.items()):
        first, last = scene.activity[i]
        for lag in (9., 17., 28.):
            retimed = retime_reference(references[i], first, last, f, lag)
            if first_boundary_failure(scene, i, retimed, control) < 0:
                references[i] = retimed
                del failures[i]
                break
    for lateral, progress in ((.55, 1.), (.1, 1.), (.35, .85), (.2, .72), (.07, .61), (.03, .49), (.02, .37)):
        if not failures:
            break
        alternatives = make_alternatives(lateral, progress)
        for i in list(failures):
            if first_boundary_failure(scene, i, alternatives[i], control) < 0:
                references[i] = alternatives[i]
                del failures[i]
    return references


def projected_contacts(footprints, present, sizes, pairs):
    i, j = pairs
    gaps = oriented_box_gap(footprints[i], sizes[i, None], footprints[j], sizes[j, None])
    contacts = (gaps <= 0.) & present[i] & present[j]
    frame, pair = np.nonzero(contacts.T)
    score = (int(contacts[i == 0].any()), int(contacts.any(axis=1).sum()), len(frame))
    earliest = (int(frame[0]), int(i[pair[0]]), int(j[pair[0]])) if len(frame) else None
    return score, earliest


def align_exogenous_contacts(scene, references, control):
    """Retiming uses the frozen nominal references before an ADS takes control."""
    preview = [preview_actor(scene, i, reference, control) for i, reference in enumerate(references)]
    footprints, present, failure = map(np.asarray, zip(*preview))
    pairs = np.triu_indices(len(references), 1)
    score, earliest = projected_contacts(footprints, present, scene.size, pairs)
    for _ in range(2):
        if earliest is None:
            break
        at, i, j = earliest
        best, candidate = score, None
        for slot in (j, i):
            if not slot:
                continue
            first, last = scene.activity[slot]
            old_pose, old_presence = footprints[slot].copy(), present[slot].copy()
            for lag in (8., -8., 15., -15.):
                retimed = retime_reference(references[slot], first, last, at, lag)
                pose, visible, leaves_road = preview_actor(scene, slot, retimed, control)
                if failure[slot] < 0 <= leaves_road:
                    continue
                footprints[slot], present[slot] = pose, visible
                revised, next_contact = projected_contacts(footprints, present, scene.size, pairs)
                if revised < best:
                    best = revised
                    candidate = slot, retimed, pose, visible, leaves_road, next_contact
            footprints[slot], present[slot] = old_pose, old_presence
        if candidate is None:
            break
        slot, references[slot], footprints[slot], present[slot], failure[slot], earliest = candidate
        score = best
    return references


def executable_reference(scene, residual, *, control, align_contacts=True):
    nominal = curved_reference(scene, residual)

    def variants(lateral, progress):
        physical = scene.physical.copy()
        physical[1:, 6:9] *= progress
        physical[1:, 9:] *= lateral
        variation = Scene(scene.routes, scene.anchors, physical, scene.graph, scene.activity)
        return curved_reference(variation, residual * [progress, lateral])

    feasible = keep_feasible_references(scene, nominal, control, variants)
    return align_exogenous_contacts(scene, feasible, control) if align_contacts else feasible
