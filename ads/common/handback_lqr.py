"""Native rear-axle plans, causal teacher variants and forced LQR handback."""

from types import SimpleNamespace

import numpy as np
import torch

from ads.carl.exiD.handback import digest
from ads.common import handback
from ads.common import lanelet_witness as lane
from ads.common.randomness import PolicyRandomContext
from ads.comparison.protocol import SEED
from ads.flow_planner.rounD import diagnostic_search as ring
from ads.flow_planner.rounD import observed_witness as response
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from ads.vector_planner.inD import model
from ads.vector_planner.inD import world as vector
from hierarchical_world_model.rounD.world import generated_history
from process_dataset.shared.geometry import wrap

FRAMES = tuple(range(0, handback.HORIZON, vector.DECISION_FRAMES))


def context(meta, roundabout):
    if roundabout:
        return PolicyRandomContext(
            "diffusion_planner",
            meta["policy_seed"],
            meta["policy_mode"],
            meta["policy_random_id"],
        )
    return PolicyRandomContext(
        "vector_planner",
        SEED,
        "development",
        meta.get("policy_random_id", meta["instance_id"]),
    )


def observation(item, data, frame):
    """Read the logged prefix through the same encoders used during rollout."""
    scene = item[1]
    reader = SimpleNamespace(
        frame=frame,
        scene=scene,
        trace=data["trace"][: frame + 1],
        present=data["present"][: frame + 1],
        size=scene.size,
    )
    if len(item) == 3:
        reader.valid_trace = lambda: reader.trace
        reader.count = len(scene.routes)
        reader.historical = generated_history(scene)
        return ring.traffic.initial.observe(reader)
    return model.observe(
        reader, item[3] if item[3] is not None else vector.seed_history(scene)
    )


def teacher(world, sample, spec, roundabout):
    if roundabout:
        seen = response.CausalResponseWorld(world)
        if spec.mode == "brake":
            acceleration = -4.5
        else:
            kind = response.GAP_PACE if spec.mode == "clear" else response.GAP_YIELD
            acceleration = response.projected_acceleration(seen, kind)
        return response.route_plan(seen, sample, acceleration)
    variant = (
        lane.RESPONSE_FAMILIES["yield"][1]
        if spec.mode == "brake"
        else lane.RESPONSE_FAMILIES[spec.mode][0]
    )
    return lane.command_plan(world, sample, variant)


def bounded(world, raw, roundabout):
    limits = world.assets.control
    speed = world.vehicles[0].speed
    ceiling = limits.accel_limit
    if not roundabout:
        ceiling = min(ceiling, max(0.0, (world.speed_limit - speed) / 0.04))
    return np.array(
        [
            np.clip(raw[0], max(-limits.brake_limit, -speed / 0.04), ceiling),
            np.clip(raw[1], -limits.steering_limit, limits.steering_limit),
        ]
    )


def status(world, roundabout):
    if not lane.safe_background(world):
        return "background"
    if any(i == 0 for i, _ in world.collision_pairs):
        return "collision"
    if world.offroad[0]:
        return "offroad"
    if not (response.safe(world) if roundabout else lane.verified_world(world)):
        return "incomplete_or_low_progress"
    ego = world.trace[: world.frame + 1, 0]
    route = world.scene.paths[0].to_frenet(ego[:, :3])
    if (
        route[-1, 0] <= route[0, 0]
        or ((np.abs(wrap(route[:, 2])) > np.pi / 2) & (ego[:, 3] > 0.5)).any()
    ):
        return "wrong_direction"
    if len(ego) >= 25 and (ego[-25:, 3] < 0.5).all():
        return "stalled"
    return "safe"


class Experiment:
    def __init__(self, item, assets, policy):
        self.item, self.assets, self.policy = item, assets, policy
        self.ring = len(item) == 3
        self.context = context(item[0], self.ring)
        if self.ring:
            with ring.monitor("Emp", 0.0):
                self.base = ring.traffic.initial.run_ads([item], policy)[0]
        else:
            self.history = (
                item[3] if item[3] is not None else vector.seed_history(item[1])
            )
            self.base = vector.rollout([item], assets, policy)[0]
        assert self.base.frame == self.base.first_violation and lane.safe_background(
            self.base
        )

    def world(self):
        _, scene, plan = self.item[:3]
        if self.ring:
            with ring.monitor("Emp", 0.0):
                return ring.traffic.initial.make_world(scene, plan, self.assets)
        return vector.CurvedWorld(scene, plan, self.assets)

    def decide(self, world):
        sample = (
            ring.traffic.initial.observe(world)
            if self.ring
            else vector.observer(self.policy)(world, self.history)
        )
        with torch.inference_mode():
            poses = (
                self.policy.native_sample([sample], [(self.context, world.frame // 5)])
                .cpu()
                .numpy()
            )
        assert poses.shape == (1, 80, 4) and np.isfinite(poses).all()
        plan = np.concatenate(
            (poses[..., :2], np.arctan2(poses[..., 3:4], poses[..., 2:3])), axis=-1
        )[0]
        return sample, plan

    def execute(self, spec):
        world = self.world()
        start = FRAMES[spec.start]
        end = handback.HORIZON if spec.full else FRAMES[spec.start + spec.count]
        for f in range(start):
            world.step(self.base.commands[f, 0], external=True)
        np.testing.assert_array_equal(
            world.trace[: start + 1], self.base.trace[: start + 1]
        )
        np.testing.assert_array_equal(
            world.present[: start + 1], self.base.present[: start + 1]
        )
        np.testing.assert_array_equal(
            world.commands[:start], self.base.commands[:start]
        )
        energy = 0.0
        returned = -1
        plans = []
        active = True
        while active and lane.safe_background(world):
            f = world.frame
            if f % 5 == 0:
                sample, plan = self.decide(world)
                if f < end:
                    original = NativeTracker(plan, sample, f).command(world)
                    nominal = bounded(world, original, self.ring)
                    if f == start:
                        np.testing.assert_allclose(
                            nominal, self.base.commands[f, 0], atol=1e-7, rtol=0
                        )
                    proposal = teacher(world, sample, spec, self.ring)
                    delta = proposal - plan
                    delta[:, 2] = wrap(delta[:, 2])
                    plan = plan + spec.strength * delta
                elif f == end:
                    returned = f
                tracker = NativeTracker(plan, sample, f)
                plans.append(plan)
            active = world.step(tracker.command(world), external=True)
            if f % 5 == 0 and f < end:
                limits = world.assets.control
                scale = [
                    limits.brake_limit + limits.accel_limit,
                    2 * limits.steering_limit,
                ]
                energy += float(
                    np.square((world.commands[f, 0] - nominal) / scale).sum()
                )
            if not self.ring and world.complete:
                break
        n = world.frame
        data = {
            "trace": world.trace[: n + 1],
            "present": world.present[: n + 1],
            "commands": world.commands[:n],
            "actions": np.asarray(plans),
        }
        reason = status(world, self.ring)
        if reason == "safe" and not spec.full and returned < 0:
            reason = "no_handback"
        return handback.Result(n, reason, returned, energy, digest(data), data)
