"""Verify normalized CaRL commands in the same actuator used for policy evaluation."""

import numpy as np

from ads.common.control import CARL_CONTROL_DT, CARL_MAX_STEERING, PHYSICS_DT
from ads.common.environment import PolicyEnvironment
from ads.common.expert import CandidateController
from ads.common.instances import array_hash, file_hash
from ads.common.witness import _finish
from ads.failure_search.paired_supervision import sequence_key
from hierarchical_world_model.src.highway import yaw_rate_to_steering

SCHEMA = "carl_causal_bev_measurements_normalized_commands_v1"


def candidate_action(env, controller):
    ego = env._states()[0]
    acceleration, yaw = controller.control(ego)
    speed = float(np.linalg.norm(ego[2:4]))
    actuator = env.controller
    steering = yaw_rate_to_steering(yaw, speed, actuator.vehicle_length, CARL_MAX_STEERING)
    # Invert the steering filter over the actual number of steps at this decision.
    steps = min(env.physics_steps_per_action, len(env.event.soft_reference) - env.world.reference_index)
    step_gain = PHYSICS_DT**2 / ((PHYSICS_DT + .05) * CARL_CONTROL_DT)
    gain = 1 - (1 - step_gain)**steps
    command = actuator.steering + (steering - actuator.steering) / gain
    action = np.array([acceleration / (2.4 if acceleration >= 0 else 3.2),
                       command / CARL_MAX_STEERING], np.float32)
    return np.clip(action, -1, 1)


def execute_commands(
    instance, factory, candidate, *, snapshot=None, replay=None, collect_samples=True,
):
    env = PolicyEnvironment("carl", [instance], factory, purpose=instance.purpose,
                            random_events=False)
    observation, info = env.reset()
    if snapshot is not None:
        from ads.diffusion_planner.reached_states import restore

        observation = restore(env, snapshot)
    controller = CandidateController(instance.event, candidate)
    controller.start_y = float(env._states()[0, 1])
    controller.initial_speed = float(np.linalg.norm(env._states()[0, 2:4]))
    start = int(env.world.reference_index)
    terminated, truncated, reward = env.initial_failure, False, 0.0
    samples = []
    index = 0
    while not (terminated or truncated):
        frame = int(env.world.reference_index)
        if replay is None:
            controller.time = (frame - start) * PHYSICS_DT
            action = candidate_action(env, controller)
        else:
            action = replay[index]
        if collect_samples:
            samples.append({"features": observation, "target": action, "frame_id": frame})
        observation, value, terminated, truncated, info = env.step(action)
        index += 1
        reward += value
    if replay is not None and index != len(replay):
        raise ValueError("command replay stopped before consuming its full label sequence")
    result = _finish(instance, env, candidate, terminated, info, reward, allow_stop=True)
    result.samples = samples
    return result


def summarize_commands(samples):
    exact, near = [], []
    for sample in samples:
        inputs = {key: value for key, value in sample["features"].items()
                  if key != "value_measurements"}
        action = np.asarray(sample["target"], np.float32)
        if action.shape != (2,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError("invalid normalized actuator label")
        exact.append(array_hash({**inputs, "action": action}, {}))
        near.append(array_hash({
            "bev_semantics": inputs["bev_semantics"],
            "measurements": np.rint(inputs["measurements"] / .05).astype(np.int64),
            "action": np.rint(action / .02).astype(np.int64),
        }, {}))
    return dict(schema=SCHEMA, sequence_exact=sequence_key(exact), sequence_near=sequence_key(near),
                anchor_exact=exact, anchor_near=near, conditions=[])


def save_commands(path, samples):
    arrays = {f"X/{key}": np.stack([row["features"][key] for row in samples])
              for key in samples[0]["features"]}
    arrays.update(Y=np.stack([row["target"] for row in samples]),
                  frame_id=np.asarray([row["frame_id"] for row in samples], np.int64))
    np.savez_compressed(path, **arrays)
    return dict(path=str(path.resolve()), sha256=file_hash(path), anchors=len(samples))
