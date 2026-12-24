"""Native 10 Hz CaRL teacher decisions, forced return and 25 Hz replay."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np

from ads.carl.exiD import highway_witness as witness
from ads.carl.exiD.handback_inputs import OUT, search
from ads.common import handback
from ads.common.control import CARL_CONTROL_DT, CARL_MAX_STEERING, carl_action_commands
from ads.common.lanelet_native import WorldInput, due
from ads.common.lanelet_witness import safe_background
from ads.common.new_ads_admission import physical_command
from ads.common.randomness import PolicyRandomContext
from ads.comparison.protocol import SEED, sha256
from hierarchical_world_model.exid_ind.curved_qualification import restore_scene
from hierarchical_world_model.exid_ind.curved_world import DT, CurvedWorld, tangent
from process_dataset.shared.geometry import wrap

FRAMES = tuple(f for f in range(handback.HORIZON) if due(f))


def entry(row, obs):
    file = OUT / "scenes" / (row["instance_id"] + ".npz")
    assert sha256(file) == row["sha256"]
    with np.load(file) as data:
        encoded = json.loads(str(data["scene"]))
        scene = restore_scene(obs.graph_for_topology(encoded["topology"]), encoded)
        assert search.root_digest(encoded) == row["root_sha256"]
        assert (
            search.exogenous_digest(int(data["reference_seed"]))
            == row["exogenous_sha256"]
        )
        assert (
            search.content_digest(
                [row["root_sha256"], row["exogenous_sha256"], encoded]
            )
            == row["instance_id"]
        )
        return row, scene, data["reference"], None


def aligned_command(world, target):
    state = world.trace[world.frame, 0]
    a, steer = physical_command(world, target)
    c = world.control
    lo = max(-c.brake_limit, -state[3] / DT)
    hi = min(c.accel_limit, max(0.0, (world.speed_limit - state[3]) / DT))
    return np.array(
        [np.clip(a, lo, hi), np.clip(steer, -c.steering_limit, c.steering_limit)]
    )


def teacher(world, student, mode, strength):
    frame = world.frame
    state = world.trace[frame, 0]
    if mode == "brake":
        request = np.array([-1.0, student.actor[1]])
    else:
        pose = {
            "position": state[:2],
            "heading": state[2],
            "offset": witness.rear_offset(world.size),
            "state": np.r_[state[:2], max(0.001, state[3]) * tangent(state[2])],
        }
        response = witness.RESPONSE_FAMILIES[mode][0]
        plan = witness.command_plan(world, pose, response)
        acceleration, next_angle = witness.NativeTracker(plan, pose, frame).command(
            world
        )
        rate = (next_angle - state[5]) / DT
        request = np.clip(
            [
                acceleration / (2.4 if acceleration >= 0 else 3.2),
                (state[5] + CARL_CONTROL_DT * rate) / CARL_MAX_STEERING,
            ],
            -1.0,
            1.0,
        )
    action = (
        request
        if strength == 1.0
        else student.actor + strength * (request - student.actor)
    )
    a, rate = carl_action_commands(
        action, steering=state[5], speed=state[3], acceleration=state[4]
    )
    return SimpleNamespace(actor=action, acceleration=a, rate=rate)


def status(world):
    if not safe_background(world):
        return "background"
    if world.first_contact_frame[0] >= 0:
        return "collision"
    if world.offroad[0]:
        return "offroad"
    if not world.complete or world.first_violation is not None:
        return "incomplete"
    ego = world.trace[: world.frame + 1, 0]
    route = world.scene.paths[0].to_frenet(ego[:, :3])
    if (
        route[-1, 0] <= route[0, 0]
        or ((abs(wrap(route[:, 2])) > np.pi / 2) & (ego[:, 3] > 0.5)).any()
    ):
        return "wrong_direction"
    if len(ego) >= 25 and (ego[-25:, 3] < 0.5).all():
        return "stalled"
    return "safe"


def digest(data):
    h = hashlib.sha256()
    for value in data.values():
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


class Experiment:
    def __init__(self, item, assets, student):
        self.item, self.assets, self.student = item, assets, student
        self.base, self.actions = search.execute(item, assets, student)
        assert self.base.first_violation is not None and safe_background(self.base)
        assert not any(d["fallback"] for d in self.actions)
        self.prior = np.asarray([d["action"] for d in self.actions])
        assert [d["frame"] for d in self.actions] == [
            f for f in FRAMES if f < self.base.frame
        ]

    def execute(self, spec):
        meta, scene, reference, past = self.item
        world = CurvedWorld(scene, reference, self.assets)
        inputs = WorldInput(world, past)
        student = self.student
        student.reset(
            inputs,
            PolicyRandomContext("carl", SEED, "development", meta["instance_id"]),
        )
        start = FRAMES[spec.start]
        end = handback.HORIZON if spec.full else FRAMES[spec.start + spec.count]
        for frame in range(start):
            world.step(self.base.commands[frame, 0], external=True)
        assert np.array_equal(world.trace[: start + 1], self.base.trace[: start + 1])
        assert np.array_equal(
            world.present[: start + 1], self.base.present[: start + 1]
        )
        assert np.array_equal(world.commands[:start], self.base.commands[:start])
        if spec.start:
            student.action = self.prior[spec.start - 1].astype(np.float32)
            student.policy.decision = spec.start
        actions = list(self.prior[: spec.start])
        returned = -1
        energy = 0.0
        while (
            not world.complete
            and world.first_violation is None
            and safe_background(world)
        ):
            f = world.frame
            if due(f):
                nominal = student.decide(inputs.build(history=student.history))
                assert not nominal.error
                if f == start:
                    np.testing.assert_array_equal(nominal.actor, self.prior[spec.start])
                if f < end:
                    target = teacher(world, nominal, spec.mode, spec.strength)
                    student.action = np.asarray(target.actor, dtype=np.float32)
                    expected = aligned_command(world, target)
                    diff = expected - aligned_command(world, nominal)
                    energy += float(
                        np.square(diff / [5.6, 2 * CARL_MAX_STEERING]).sum()
                    )
                else:
                    if f == end:
                        returned = f
                    target = nominal
                actions.append(target.actor)
            world.step(physical_command(world, target), external=True)
            if due(f) and f < end:
                np.testing.assert_allclose(
                    world.commands[f, 0], expected, atol=1e-7, rtol=0
                )
        steps = world.frame
        payload = {
            "trace": world.trace[: steps + 1],
            "present": world.present[: steps + 1],
            "commands": world.commands[:steps],
            "actions": np.asarray(actions),
        }
        reason = status(world)
        if reason == "safe" and not spec.full and returned < 0:
            reason = "no_handback"
        return handback.Result(
            steps, reason, returned, energy, digest(payload), payload
        )
