"""Fixed-path Waymax IDM adaptation and visible constant-velocity conflict gate."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

from hierarchical_world_model.exid_ind import curved_world as lane
from hierarchical_world_model.rounD import world as ring
from hierarchical_world_model.src.reaction_controller import ReactionControllerOutput
from process_dataset.shared.contact_time import projected_gap
from process_dataset.shared.safety_envelope_risk import oriented_box_gap

GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
PREVIEW = np.arange(61.0)
MODES = ("R", "A", "Route-IDM", "Det", "Emp", "Nom")


def follow(speed, lead, gap, desired=30.0, spacing=2.0):
    wanted = spacing + np.maximum(
        0.0, 2 * speed + speed * (speed - lead) / (2 * np.sqrt(8))
    )
    return 2 * (
        1 - (speed / desired) ** 4 - (wanted / np.where(gap == 0, 0.1, gap)) ** 2
    )


def leader(path, state, size, slot, visible):
    others = np.flatnonzero(visible & (np.arange(len(size)) != slot))
    if not len(others):
        return -1, np.inf, 0.0
    overlap = (
        oriented_box_gap(path[:, None], size[slot], state[others, :3], size[others]) < 0
    )
    rows = np.flatnonzero(overlap.any(1))
    if not len(rows):
        return -1, np.inf, 0.0
    candidates = others[overlap[rows[0]]]
    index = candidates[state[candidates, 3].argmin()]
    gap = np.linalg.norm(path[rows, :2] - state[slot, :2], axis=1).min()
    return int(index), float(gap), float(state[index, 3])


class Path:
    def __init__(self, pose):
        distance = np.linalg.norm(np.diff(pose[:, :2], axis=0), axis=-1)
        keep = np.r_[True, distance > 1e-6]
        self.pose = pose[keep, :3].astype(float)
        self.pose[:, 2] = np.unwrap(self.pose[:, 2])
        self.s = np.r_[0.0, distance[keep[1:]].cumsum()]

    def at(self, s):
        return np.stack([np.interp(s, self.s, c) for c in self.pose.T], axis=-1)

    def projection(self, xy):
        if len(self.s) == 1:
            return 0.0, np.linalg.norm(self.pose[0, :2] - xy)
        a = self.pose[:-1, :2]
        d = self.pose[1:, :2] - a
        length = np.diff(self.s)
        fraction = np.clip(((xy - a) * d).sum(1) / length**2, 0.0, 1.0)
        err = np.square(a + fraction[:, None] * d - xy).sum(1)
        i = err.argmin()
        return self.s[i] + fraction[i] * length[i], np.sqrt(err[i])

    def target(self, state, size, i, visible, params):
        station, error = self.projection(state[i, :2])
        remaining = self.s[-1] - station
        speed = state[i, 3]
        path = self.at(station + PREVIEW[PREVIEW <= remaining])
        index, gap, lead = leader(path, state, size, i, visible)
        a = follow(speed, lead, gap, *params)
        # Bound terminal speed by distance left to brake at the IDM comfortable rate.
        a = min(a, (np.sqrt(8 * remaining) - speed) / 0.2)
        target = self.at(station + max(2.0, 0.35 * speed))
        return a, target, index, remaining < 0.05, error > 5.0


def latch(world, values, external, threshold):
    if not external or not world.present[world.frame, 0]:
        return
    valid = world.present[world.frame, 1:] & ~world.switched[1:]
    if not valid.any():
        return
    for i in (
        np.flatnonzero(valid & (projected_gap(values, world.size) <= threshold)) + 1
    ):
        world.switched[i] = True
        world.takeovers.append(dict(frame=world.frame, slot=int(i), state_jump_m=0.0))


class LaneDet(lane.CurvedWorld):
    def _takeover(self, values, external):
        latch(self, values, external, self.threshold)


class RingDet(ring.World):
    def check_takeover(self, values, external):
        latch(self, values, external, self.threshold)


class Route:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.route_stats = np.zeros(6, dtype=int)
        self.routes = [
            Path(ref[first : last + 1])
            for ref, (first, last) in zip(
                self.references, self.scene.activity, strict=True
            )
        ]

    def step(self, ego_command=None, *, external=False):
        module = ring if isinstance(self, ring.World) else lane
        original = module.track_reference

        def command(vehicle, ref, f, settings):
            i = self.vehicles.index(vehicle)
            if not i:
                return original(vehicle, ref, f, settings)
            model = (
                self.assets.npc
                if module is ring
                else self.assets.models[int(self.scene.classes[i] != 0)]
            )
            a, target, lead, end, failed = self.routes[i].target(
                self.trace[f],
                self.size,
                i,
                self.present[f],
                (model.desired_speed, model.minimum_gap),
            )
            rear = target[:2] - vehicle.LENGTH / 2 * ring.tangent(target[2])
            steer = ring.steer_for_target(vehicle, rear, settings.steering_limit)
            self.route_stats += np.array(
                [
                    1,
                    lead >= 0,
                    end,
                    failed,
                    a < max(-settings.brake_limit, -vehicle.speed / 0.04)
                    or a > settings.accel_limit,
                    abs(steer) >= settings.steering_limit,
                ],
                int,
            )
            return a, steer

        with patch.object(module, "track_reference", command):
            return super().step(ego_command, external=external)


class LaneRoute(Route, lane.CurvedWorld):
    pass


class RingRoute(Route, ring.World):
    pass


def curved(mode, threshold, scene, ref, assets, *, historical=None, roundabout=False):
    if mode in ("Emp", "Nom"):
        if mode == "Nom":
            from dataclasses import replace

            assets = replace(assets, errors=np.zeros_like(assets.errors))
        if roundabout:
            from ads.flow_planner.rounD.gate_a import make_world

            return make_world(scene, ref, assets, history=historical)
        return lane.CurvedWorld(scene, ref, assets)
    cls = (
        (RingDet if roundabout else LaneDet)
        if mode == "Det"
        else (RingRoute if roundabout else LaneRoute)
        if mode == "Route-IDM"
        else (ring.World if roundabout else lane.CurvedWorld)
    )
    obj = cls(
        scene,
        ref,
        assets,
        mode="autonomous" if mode == "A" else "reference",
        **({"historical": historical} if roundabout else {}),
    )
    obj.threshold = threshold
    return obj


@contextmanager
def lane_mode(mode, threshold, *modules):
    from contextlib import ExitStack

    with ExitStack() as stack:
        for module in modules:
            stack.enter_context(
                patch.object(module, "CurvedWorld", partial(curved, mode, threshold))
            )
        yield


def straight(values):
    vx, vy = values[..., 2], values[..., 3]
    return np.stack(
        (values[..., 0], values[..., 1], np.arctan2(vy, vx), np.hypot(vx, vy)), axis=-1
    )


def admission(controller, context):
    state = straight(context.current.cpu().numpy())
    gaps = projected_gap(state, context.vehicle_dimensions.cpu().numpy())
    enter = (
        torch.as_tensor(gaps <= controller.threshold, device=context.current.device)
        & context.current_valid[:, 1:]
        & ~controller.owned
    )
    zero = context.current.new_zeros(enter.shape)
    return enter, zero, zero - 1, torch.full_like(enter, -1, dtype=torch.long)


def deterministic(controller, threshold):
    from types import MethodType

    controller.threshold = threshold
    controller._admission = MethodType(admission, controller)
    return controller


class StraightRoute(torch.nn.Module):
    prediction_horizon_s = 1.5

    def __init__(self, theta):
        super().__init__()
        self.theta = np.asarray(theta)
        self.restore_runtime({})

    def restore_runtime(self, state):
        self.paths = state.get("paths")
        self.stats = state.get("stats")

    def snapshot_runtime(self):
        return dict(paths=self.paths, stats=self.stats.copy())

    def forward(self, context):
        states = straight(context.current.cpu().numpy())
        size = context.vehicle_dimensions.cpu().numpy()
        valid = context.current_valid.cpu().numpy()
        if self.paths is None:
            xy = np.concatenate(
                [states[:, None, 1:, :2], context.planned_path_xy.cpu().numpy()], axis=1
            )
            diff = np.diff(xy, axis=1, append=xy[:, -1:])
            yaw = np.arctan2(diff[..., 1], diff[..., 0])
            yaw[:, -1] = yaw[:, -2]
            pose = np.concatenate((xy, yaw[..., None]), axis=-1)
            self.paths = {
                (b, i): Path(pose[b, :, i - 1])
                for b, i in zip(*np.where(valid), strict=True)
                if i
            }
            self.stats = np.zeros((len(states), 6), int)
        result = np.zeros(context.base_actions.shape, np.float32)
        for (b, i), path in self.paths.items():
            q = states[b, i]
            a, target, index, end, failed = path.target(
                states[b], size[b], i, valid[b], self.theta[b, i - 1, :2]
            )
            delta = target[:2] - q[:2]
            lateral = delta[1] * np.cos(q[2]) - delta[0] * np.sin(q[2])
            yaw = 2 * q[3] * lateral / max(1.0, delta @ delta)
            self.stats[b] += np.array(
                [1, index >= 0, end, failed, a < -8 or a > 4, abs(yaw) > 0.6], int
            )
            result[b, 0, i - 1] = max(-8.0, min(4.0, a)), max(-0.6, min(0.6, yaw))
        actions = torch.as_tensor(result, device=context.current.device)
        return ReactionControllerOutput(
            actions,
            torch.zeros_like(actions[:, 0, :, 0]),
            actions[:, 0, :, 0] - context.base_actions[:, 0, :, 0],
            context.current_valid[:, 1:],
        )
