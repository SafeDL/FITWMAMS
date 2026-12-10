"""ADS-independent admission for curved, open-boundary traffic scenes."""

from types import SimpleNamespace

import numpy as np

from hierarchical_world_model.rounD.world import DT, World, tangent
from process_dataset.rounD.config import N
from process_dataset.shared.safety_envelope_risk import oriented_box_gap

FIRST_WINDOW_STEPS = 5
EARLY_DIAGNOSTIC_STEPS = 10


def swept_pair_gap(pose_a, size_a, speed_a, pose_b, size_b, speed_b):
    """HighwayEnv's rectangle axes expanded by 40 ms of relative velocity."""
    ua, ub = tangent(pose_a[..., 2]), tangent(pose_b[..., 2])
    va, vb = np.stack((-ua[..., 1], ua[..., 0]), axis=-1), np.stack((-ub[..., 1], ub[..., 0]), axis=-1)
    axes = np.stack((ua, va, ub, vb), axis=-2)
    offset = pose_b[..., :2] - pose_a[..., :2]
    travel = DT * (speed_a[..., None] * ua - speed_b[..., None] * ub)
    center = np.einsum("...di,...i->...d", axes, offset - travel / 2.)
    expansion = np.abs(np.einsum("...di,...i->...d", axes, travel)) / 2.
    radius = sum(np.abs(np.einsum("...di,...i->...d", axes, direction)) * half[..., None]
                 for direction, half in ((ua, size_a[..., 0] / 2), (va, size_a[..., 1] / 2),
                                         (ub, size_b[..., 0] / 2), (vb, size_b[..., 1] / 2)))
    return (np.abs(center) - expansion - radius).max(axis=-1)


def initial_violations(scene):
    if not np.isfinite(scene.physical).all() or (scene.size <= 0).any():
        return ["nonfinite_or_invalid_dimensions"]
    poses = scene.start()
    reasons = []
    on_road = scene.graph.on_road(poses, scene.size)
    if not on_road[0]:
        reasons.append("ego_initial_offroad")
    if not on_road[1:].all():
        reasons.append("background_initial_offroad")
    left, right = np.triu_indices(len(poses), 1)
    same_frame = scene.activity[left, 0] == scene.activity[right, 0]
    gaps = oriented_box_gap(poses[left], scene.size[left], poses[right], scene.size[right])
    intersections = same_frame & (gaps <= 0)
    if (intersections & (left == 0)).any():
        reasons.append("ego_initial_overlap")
    if (intersections & (left > 0)).any():
        reasons.append("background_initial_overlap")
    return reasons


def background_world(scene, reference, control):
    """Use normal RoundVehicle and Road.step with the focal actor removed."""
    world = World(scene, reference, SimpleNamespace(control=control), mode="reference")
    if scene.activity[0, 0] != 0:
        raise ValueError("The focal actor must be present at frame zero")
    world.present[0, 0] = False
    world.road.vehicles = [world.vehicles[i] for i in np.flatnonzero(world.present[0])]
    return world


def certified_early_collision(scene, trace, present, control, steps):
    """Sufficient collision certificate over all bounded focal commands."""
    pose = scene.start()[0].astype(np.float64)
    speed = float(scene.physical[0, 3])
    size = scene.size[0]
    direction = tangent(pose[2])
    slip = np.arctan(.5 * np.tan(control.steering_limit))
    radius = np.linalg.norm(size) / 2
    position_error, heading_error = 0., 0.
    for frame in range(1, steps + 1):
        time = (frame - 1) * DT
        speed_upper = min(40., speed + control.accel_limit * time)
        speed_lower = max(0., speed - control.brake_limit * time)
        turn = 2 * np.sin(min(heading_error + slip, np.pi) / 2)
        position_error += DT * (max(speed_upper - speed, speed - speed_lower) + speed_upper * turn)
        heading_error += 2 * DT * speed_upper * np.sin(slip) / size[0]
        pose[:2] += DT * speed * direction
        active = np.flatnonzero(present[frame, 1:]) + 1
        other = trace[frame, active, :3]
        gap = oriented_box_gap(pose, size, other, scene.size[active])
        # The two background axes stay fixed. Rotating the focal axes changes
        # relative center projection and background support by at most these
        # radii times the unit-axis chord length.
        lever = np.linalg.norm(other[:, :2] - pose[:2], axis=-1) + np.linalg.norm(scene.size[active], axis=-1) / 2
        upper_separation = gap + position_error + np.maximum(radius, lever) * 2 * np.sin(min(heading_error, np.pi) / 2)
        if (upper_separation <= 0).any():
            return frame
    return None


def early_focal_support(scene, trace, present, control, steps):
    """Test a fixed set of bounded first-window control choices, without an ADS.

    Held choices cover maximum braking and both direction limits. An action
    that stays on the map and separated from the nominal background throughout
    the window is an explicit feasibility witness.
    """
    steering, acceleration = np.meshgrid(np.linspace(-control.steering_limit, control.steering_limit, 25),
                                         [-control.brake_limit, -control.brake_limit / 2, 0., control.accel_limit])
    beta = np.arctan(.5 * np.tan(steering.ravel()))
    accel = acceleration.ravel()
    initial = scene.start()[0]
    pose = np.broadcast_to(initial, (len(accel), 3)).copy()
    speed = np.full(len(pose), scene.physical[0, 3], dtype=np.float64)
    road_ok = np.ones(len(pose), bool)
    collision_free = road_ok.copy()
    first_feasible = False
    for frame in range(1, steps + 1):
        travel = DT * speed
        pose[:, :2] += travel[:, None] * tangent(pose[:, 2] + beta)
        pose[:, 2] += 2 * travel * np.sin(beta) / scene.size[0, 0]
        speed = np.clip(speed + accel * DT, 0., 40.)
        road_ok &= scene.graph.on_road(pose, scene.size[0])
        active = np.flatnonzero(present[frame, 1:]) + 1
        if len(active):
            gap = oriented_box_gap(pose[:, None], scene.size[0], trace[frame, active, :3], scene.size[active])
            collision_free &= (gap > 0).all(axis=1)
        if frame == FIRST_WINDOW_STEPS:
            first_feasible = bool((road_ok & collision_free).any())
    viable = bool((road_ok & collision_free).any())
    certificate = None if viable else certified_early_collision(scene, trace, present, control, steps)
    return {"first_window_feasible": first_feasible,
            "first_window_viable_at_horizon": viable,
            "certified_unavoidable_collision_frame": certificate,
            "no_collision_free_early_probe": bool(road_ok.any() and not (road_ok & collision_free).any()),
            "road_viable_early_probe": bool(road_ok.any())}


def background_metrics(world):
    trace = world.valid_trace()
    present = world.present[:len(trace)]
    i, j = np.triu_indices(world.count - 1, 1)
    i, j = i + 1, j + 1
    frame, pair = np.where(present[:, i] & present[:, j])
    a, b = trace[frame, i[pair]], trace[frame, j[pair]]
    size_a, size_b = world.size[i[pair]], world.size[j[pair]]
    gap = oriented_box_gap(a[:, :3], size_a, b[:, :3], size_b)
    swept = frame < N - 1
    extended = swept_pair_gap(a[swept, :3], size_a[swept], a[swept, 3], b[swept, :3], size_b[swept], b[swept, 3])
    background_offroad = bool(world.offroad[1:].any())
    background_collision = bool((gap <= 0).any() or any(v.crashed for v in world.vehicles[1:]))
    return {"background_offroad": background_offroad, "background_collision": background_collision,
            "background_predicted_impact": bool((extended <= 0).any()),
            "min_background_gap_m": float(gap.min()) if len(gap) else None,
            "min_background_envelope_gap_m": float(extended.min()) if len(extended) else None,
            "world_valid_prefix": not (background_offroad or background_collision)}


def qualify(scene, reference, control, *, diagnostics=False):
    """Reject unsafe initial support or background execution before pool admission."""
    reasons = initial_violations(scene)
    if not np.isfinite(reference[1:]).all():
        reasons.append("nonfinite_background_reference")
    if reasons:
        return {"qualified": False, "reasons": reasons, "physical_steps": 0, "world_valid_prefix": False}
    world = background_world(scene, reference, control)
    early_steps = EARLY_DIAGNOSTIC_STEPS if diagnostics else FIRST_WINDOW_STEPS
    for _ in range(early_steps):
        world.step()
    early = early_focal_support(scene, world.trace, world.present, control, early_steps)
    if not early["first_window_feasible"]:
        reasons.append("ego_first_window_no_feasible_probe")
        if not diagnostics:
            return {"qualified": False, "reasons": reasons, "physical_steps": world.frame, **early}
    while world.frame < N - 1:
        world.step()
    background = background_metrics(world)
    if background["background_offroad"]:
        reasons.append("background_tracking_offroad")
    if background["background_collision"]:
        reasons.append("background_tracking_overlap")
    if background["background_predicted_impact"]:
        reasons.append("background_collision_envelope")
    return {"qualified": not reasons, "reasons": reasons, "physical_steps": world.frame, **early, **background}
