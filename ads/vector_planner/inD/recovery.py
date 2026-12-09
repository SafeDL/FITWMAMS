"""Train-only state perturbation with surveyed-footprint recovery checks."""

import numpy as np
import shapely
import torch

from ads.common.curved_execution_loss import advance, flow_commands
from ads.vector_planner.inD.model import at_route_station
from hierarchical_world_model.src.curved_world import DT, tangent
from process_dataset.src.geometry import corners, wrap


PROPOSALS = 16
PROBABILITY = .64
LIMITS = (.65, .22, 1.)
HORIZON = 1.5


def blend(time, duration):
    u = (time / duration).clip(0., 1.)
    return (1 - u)**3 * (1 + 3 * u + 6 * u**2), time * (1 - u)**3 * (1 + 3 * u)


def proposals(world, rng):
    f = world.frame
    scene = world.scene
    durations = rng.uniform(.85, HORIZON, (PROPOSALS, 1))
    state = world.trace[f, 0]
    speed, steering = state[[3, 5]]
    size = scene.size[0]
    route = scene.paths[0]
    s0, _, angle = route.to_frenet(state[:3])
    # Small displacements and yaw perturbations near standstill avoid stationary rotations.
    lateral, yaw, dv = (rng.uniform(-1., 1., (3, PROPOSALS)).T *
                        [min(LIMITS[0], .12 + .17 * speed), min(LIMITS[1], .03 + .055 * speed), LIMITS[2]]).T
    travel = tangent(state[2] - angle)
    position = lateral[:, None] * tangent(state[2] - angle + np.pi / 2)
    initial_speed = np.maximum(0., speed + dv)
    slip = np.arctan(.5 * np.tan(steering))
    delta_v = initial_speed[:, None] * tangent(state[2] + yaw + slip) - speed * tangent(state[2] + slip)
    grid = np.arange(39) * DT
    recorded = world.trace[f:f + len(grid), 0, :3]
    keep, rate = blend(grid, durations)
    moves = keep[..., None] * position[:, None] + rate[..., None] * delta_v[:, None]
    adjusted = recorded[None] + np.dstack((moves, keep * yaw[:, None]))
    # All rotated vehicle rectangles must lie inside the unmodified surveyed polygon.
    ok = scene.graph.on_road(adjusted, size).all(axis=-1)
    visible = np.flatnonzero(world.present[f, 1:]) + 1
    if len(visible):
        center = world.trace[f, visible, :2]
        closest = np.argsort(np.square(center - state[:2]).sum(-1))[:10]
        visible = visible[closest]
        actors = shapely.polygons(corners(world.trace[f, visible, :3], scene.size[visible]))
        ego = shapely.polygons(corners(adjusted[:, 0], size))
        ok &= ~shapely.intersects(ego[:, None], actors).any(axis=-1)
    # Reject time shifts that would briefly reverse a moving car.
    movement = np.diff(adjusted[..., :2], axis=1) / DT
    forward = (movement * tangent(adjusted[:, :-1, 2])).sum(-1)
    ok &= (forward >= -.12).all(axis=-1)
    station, d0, _ = route.to_frenet(adjusted[:, 0]).T
    axis = np.stack((tangent(state[2]), tangent(state[2] + np.pi / 2)), axis=-1)
    # The sampled transforms are generated from real paths, including the Frenet
    # station change when a lateral perturbation crosses a centerline segment join.
    params = np.column_stack((position @ axis, yaw, initial_speed, station - s0, d0, durations,
                              delta_v @ axis)).astype(np.float32)
    phys = (recorded[1:6] - np.r_[state[:2], state[2]])
    phys[:, :2] = phys[:, :2] @ axis
    phys[:, 2] = wrap(phys[:, 2])
    return params, ok, phys.astype(np.float32)


def rotate(points, yaw):
    while yaw.ndim < points.ndim - 1:
        yaw = yaw.unsqueeze(-1)
    x, y = points.unbind(-1)
    co, si = yaw.cos(), yaw.sin()
    return torch.stack((co * x + si * y, -si * x + co * y), dim=-1)


def shift(points, origin, yaw):
    shape = (len(origin),) + (1,) * (points.ndim - 2) + (2,)
    return rotate(points - origin.reshape(shape), yaw)


def motion_adjustment(params, time):
    delta, angle, duration, dv = params[:, :2], params[:, 2], params[:, 6:7], params[:, 7:9]
    time = time[None]
    u = (time / duration).clamp(0., 1.)
    keep = (1 - u)**3 * (1 + 3 * u + 6 * u.square())
    rate = time * (1 - u)**3 * (1 + 3 * u)
    return keep[..., None] * delta[:, None] + rate[..., None] * dv[:, None], keep * angle[:, None]


def perturb(batch, rng):
    choices = batch.pop("proposals")
    valid = batch.pop("proposal_valid")
    n = len(valid)
    device = valid.device
    random = torch.rand(valid.shape, generator=rng, device=device)
    pick = random.masked_fill(~valid, -1.).argmax(-1)
    active = valid.any(-1) & (torch.rand(n, generator=rng, device=device) < PROBABILITY)
    params = choices[torch.arange(n, device=device), pick]
    translation, yaw = params[:, :2], params[:, 2]
    ego = batch["ego"].clone()
    offset = ego[:, 10]
    axis = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
    rear = torch.stack((offset, torch.zeros_like(offset)), dim=-1) + translation - offset[:, None] * axis

    def replace(key, value):
        selected = active.reshape((n,) + (1,) * (value.ndim - 1))
        batch[key] = torch.where(selected, value, batch[key])

    target = batch["target"]
    time = torch.arange(1, target.shape[1] + 1, device=device) / 10.
    change, angle = motion_adjustment(params, time)
    original_yaw = target[..., 2]
    direction = lambda angle: torch.stack((angle.cos(), angle.sin()), dim=-1)
    corrected_yaw = original_yaw + angle
    corrected_rear = (target[..., :2] + change + offset[:, None, None] *
                      (direction(original_yaw) - direction(corrected_yaw)))
    replace("target", torch.cat((shift(corrected_rear, rear, yaw), (corrected_yaw - yaw[:, None])[..., None]), -1))
    # Five states are used at the true 25 Hz simulator clock.
    change, angle = motion_adjustment(params, torch.arange(1, 6, device=device) * DT)
    phys = batch["physical"]
    center = phys[..., :2] + change
    replace("physical", torch.cat((shift(center + torch.stack((offset, offset * 0.), -1)[:, None], rear, yaw)
                                    - torch.stack((offset, offset * 0.), -1)[:, None],
                                   (phys[..., 2] + angle - yaw[:, None])[..., None]), -1))
    replace("curb", shift(batch["curb"], rear, yaw))
    replace("normal", rotate(batch["normal"], yaw))
    ego[:, 0], ego[:, 1], ego[:, 5] = params[:, 3], 0., params[:, 3] * ego[:, 5] / ego[:, 0].clamp_min(.3)
    route = batch["route"]
    stations = torch.arange(route.shape[1], device=device) * .5 - 8.
    changed = at_route_station(route, stations + params[:, 4:5])
    heading = changed[..., 2:4]
    ego[:, 8] = params[:, 5]
    ego[:, 9] = -torch.atan2(heading[:, 16, 1], heading[:, 16, 0]) + yaw
    replace("route", torch.cat((shift(changed[..., :2], rear, yaw), rotate(heading, yaw), changed[..., 4:]), -1))
    neighbor = batch["neighbors"]
    reoriented = torch.cat((shift(neighbor[..., :2], rear, yaw), rotate(neighbor[..., 2:4], yaw),
                            rotate(neighbor[..., 4:6], yaw), neighbor[..., 6:]), -1)
    replace("neighbors", torch.where(neighbor[..., 8:9].bool(), reoriented, 0.))
    replace("ego", ego)
    return active


def execution_loss(plan, batch, active, assets):
    ego = batch["ego"]
    speed, steering, size, offset = ego[:, :2].norm(dim=-1), ego[:, 4], ego[:, 6:8], ego[:, 10]
    command = flow_commands(plan, speed, steering, size, offset, assets.control, assets.speed_limit)
    with torch.no_grad():
        target = batch["target"]
        direction = torch.stack((target[..., 2].cos(), target[..., 2].sin()), -1)
        # Extend the final observed velocity for the tracker fit only. The path
        # loss still masks every knot beyond the factual recording window.
        last = batch["valid"].sum(-1) - 1
        row = torch.arange(len(last), device=plan.device)
        end = target[row, last, :2]
        velocity = end - target[row, last - 1, :2]
        beyond = torch.arange(target.shape[1], device=plan.device) - last[:, None]
        xy = torch.where(batch["valid"][..., None], target[..., :2], end[:, None] + beyond[..., None] * velocity[:, None])
        heading = torch.where(batch["valid"][..., None], direction, direction[row, last, None])
        recovery = flow_commands(torch.cat((xy, heading), -1), speed, steering, size, offset, assets.control,
                                 assets.speed_limit)
        expected = torch.where(active[:, None, None], recovery, batch["observed_commands"])
    error = (command - expected) / plan.new_tensor([2., .25])
    huber = lambda delta, beta: torch.nn.functional.smooth_l1_loss(delta, torch.zeros_like(delta), beta=beta)
    command_loss = huber(error[..., 0], .35) + .7 * huber(error[..., 1], .35)
    center = plan.new_zeros((len(plan), 2))
    yaw = torch.zeros_like(speed)
    executed = []
    for action in command.unbind(1):
        center, yaw, speed = advance(center, yaw, speed, *action.unbind(-1), size[:, 0], assets.speed_limit)
        executed.append(torch.cat((center, yaw[:, None]), -1))
    difference = torch.stack(executed, 1) - batch["physical"]
    return command_loss, huber(difference[..., 0], .08) + 3. * huber(difference[..., 1], .04) + huber(difference[..., 2], .04)
