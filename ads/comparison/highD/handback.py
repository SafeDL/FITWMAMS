"""Five-tick highD interventions in each student's native action space."""

from copy import copy
from types import SimpleNamespace

import numpy as np

from ads.carl.exiD.handback import digest
from ads.common import handback
from ads.common.control import CARL_MAX_STEERING
from ads.common.environment import PolicyEnvironment
from ads.common.observations import to_local
from ads.common.randomness import PolicyRandomContext
from ads.comparison.highD import retention
from ads.comparison.protocol import SEED
from hierarchical_world_model.src.highway import yaw_rate_to_steering
from hierarchical_world_model.src.qualification import execution_qualification

FRAMES = tuple(range(0, handback.HORIZON, 5))


def command(controller, state, action):
    tracker = copy(controller)
    tracker.current_ego = state.copy()
    assert tracker.update_target(action)
    return tracker.control(state)


def teacher(env, student, spec):
    controller = env.controller
    ego = env.physics_states[-1][0]
    speed = np.linalg.norm(ego[2:4])
    heading = np.arctan2(ego[3], ego[2])
    geometry = env.event.geometry
    lane_y = geometry.center_y(geometry.nearest_lane(ego[:2]))
    brake = spec.mode == "brake"
    target = {"brake": -8.0, "yield": -2.0, "clear": 3.0}[spec.mode]
    if env.algorithm == "carl":
        yaw = np.clip((lane_y - ego[1]) / max(3.0, speed) - 2.5 * heading, -0.6, 0.6)
        angle = yaw_rate_to_steering(
            yaw, speed, controller.vehicle_length, CARL_MAX_STEERING
        )
        request = np.array(
            [
                np.clip(target / (3.2 if target < 0 else 2.4), -1, 1),
                student[1] if brake else angle / CARL_MAX_STEERING,
            ]
        )
    else:
        # Local rear-axle path. The native speed tracker has gain 1.5.
        v = np.clip(speed + target / 1.5, 0.0, 45.0)
        t = np.arange(1, 81) * 0.1
        lateral = (lane_y - ego[1]) * (1 - (1 + t) * np.exp(-t))
        world = ego[:2] + np.column_stack((v * t, lateral))
        yaw = np.arctan2((lane_y - ego[1]) * t * np.exp(-t), max(0.5, v))
        offset = controller.rear_offset
        rear = world - offset * np.column_stack((np.cos(yaw), np.sin(yaw)))
        request = np.column_stack((to_local(rear, ego) + [offset, 0], yaw - heading))
    return np.asarray(student + spec.strength * (request - student), np.float32)


def status(env, info):
    if info["collision"]:
        return "collision"
    if info["offroad"]:
        return "offroad"
    states = np.asarray(env.physics_states)
    if not execution_qualification(env.event, states, env.physics_diagnostics)[
        "qualified"
    ]:
        return "background_or_incomplete"
    ego = states[:, 0]
    if info["progress_m"] <= 0 or (ego[:, 2] < -0.5).any():
        return "wrong_direction"
    if info["stalled"] or (np.linalg.norm(ego[-25:, 2:4], axis=1) < 0.5).all():
        return "stalled"
    return "safe"


class Experiment:
    def __init__(self, item, factory, policy):
        self.item, self.factory, self.policy = item, factory, policy
        self.context = PolicyRandomContext(
            policy.algorithm, SEED, "development", item.instance_hash
        )
        self.base = self.execute(None)
        assert self.base.reason in ("offroad", "collision")

    def execute(self, spec):
        policy = self.policy
        policy.reset(self.context)
        env = PolicyEnvironment(
            policy.algorithm,
            [self.item],
            self.factory,
            purpose=self.item.purpose,
            random_events=False,
        )
        obs, info = env.reset()
        assert not env.initial_failure and env.physics_steps_per_action == 5
        start = 0 if spec is None else spec.start
        end = 0 if spec is None else len(FRAMES) if spec.full else start + spec.count
        energy = 0.0
        returned = -1
        actions, steering = [], []
        for tick, frame in enumerate(FRAMES):
            assert frame == len(env.physics_controls)
            steering.append([env.controller.steering, env.controller.steering_rate])
            if tick < start:
                action = self.base.trace["actions"][tick]
                policy.decision = tick + 1
            else:
                with self.context.step(tick, policy.device):
                    action, _ = policy.predict(obs, deterministic=True)
                if spec is not None and tick == start:
                    np.testing.assert_array_equal(
                        action, self.base.trace["actions"][tick]
                    )
                    np.testing.assert_array_equal(
                        env.physics_states, self.base.trace["trace"][: frame + 1]
                    )
                    if start:
                        np.testing.assert_array_equal(
                            env.physics_controls, self.base.trace["commands"][:frame]
                        )
                if tick < end:
                    nominal = command(env.controller, env.physics_states[-1][0], action)
                    action = teacher(env, action, spec)
                elif tick == end and spec is not None:
                    returned = frame
            actions.append(action)
            obs, _, done, truncated, info = env.step(action)
            if start <= tick < end:
                diff = env.physics_controls[frame] - nominal
                energy += float(np.square(diff / [12.0, 1.2]).sum())
            if done or truncated:
                break
        data = {
            "trace": np.asarray(env.physics_states),
            "commands": np.asarray(env.physics_controls),
            "actions": np.asarray(actions),
            "steering": np.asarray(steering),
        }
        reason = status(env, info)
        if reason == "safe" and spec is not None and not spec.full and returned < 0:
            reason = "no_handback"
        return handback.Result(
            len(data["commands"]), reason, returned, energy, digest(data), data
        )


def observation(item, planner, data, tick):
    """Re-encode the recorded causal prefix for training, without a new simulation."""
    f = FRAMES[tick]
    history = data["trace"][: f + 1]
    angle, rate = data["steering"][tick]
    reader = SimpleNamespace(
        algorithm=planner,
        event=item.event,
        physics_states=history,
        previous_native_action=data["actions"][tick - 1]
        if tick
        else np.zeros(2, np.float32),
        controller=SimpleNamespace(steering=angle, steering_rate=rate),
        world=SimpleNamespace(reference_index=f),
        _states=lambda: history[-1],
    )
    reader.causal_scene = lambda: PolicyEnvironment.causal_scene(reader)
    obs = PolicyEnvironment._observation(reader)
    if planner == "carl":
        scene = obs.scene
        front, rear = retention.corridor_context(
            scene.valid, scene.dimensions, scene.states
        )
        features = dict(
            obs,
            interaction=retention.interaction_features(
                front, rear, scene.geometry, scene.states[0]
            ),
        )
    else:
        features = obs["features"]
    return features
