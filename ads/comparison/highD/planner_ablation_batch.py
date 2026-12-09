"""Apply the native batched sampler to independent highD planner rollouts."""

from dataclasses import dataclass, field
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ads.carl.front_brake_policy import CaRLFrontBrakePolicy, closing_constraint
from ads.carl.repair_interaction import corridor_context
from ads.common.environment import PolicyEnvironment
from ads.common.evaluation import summarise_trace
from ads.common.randomness import PolicyRandomContext
from ads.diffusion_planner.front_brake_policy import RULE, FrontBrakePolicy, front_context


@dataclass
class Episode:
    instance: object
    context: PolicyRandomContext
    environment: PolicyEnvironment
    observation: object
    info: dict
    reward: float = 0.
    done: bool = False
    triggers: list = field(default_factory=list)


class CachedPlan:
    """Expose a precomputed native plan through the frozen shield interface."""

    device = "cpu"
    network = None

    def predict(self, observation, deterministic=True):
        return self.result


def front_is_closing(observation, algorithm):
    if algorithm == "carl":
        scene = observation.scene
        front, _ = corridor_context(scene.valid, scene.dimensions, scene.states)
        return closing_constraint(front)
    scene = observation["scene"]
    event = SimpleNamespace(initial_states=scene.states, valid=scene.valid,
                            vehicle_dimensions=scene.dimensions, geometry=scene.geometry)
    ttc = front_context(event, scene.states)["ttc_s"]
    return ttc is not None and ttc <= RULE["front_ttc_s"]


@torch.inference_mode()
def plans(policy, episodes, decision):
    if not episodes:
        return []
    if policy.algorithm == "carl":
        policy.network.eval()
        observations = [policy.tensors(episode.observation) for episode in episodes]
        inputs = {key: torch.cat([row[key] for row in observations]) for key in observations[0]}
        action = policy.network(inputs, deterministic=True)[0].cpu().numpy()
        if action.shape != (len(episodes), 2) or not np.isfinite(action).all():
            raise ValueError("Batched CaRL inference produced an invalid action")
        return [(item, None) for item in action]
    output = policy.native_sample([episode.observation for episode in episodes],
                                  [(episode.context, decision) for episode in episodes]).cpu().numpy()
    actions = np.concatenate((output[..., :2], np.arctan2(output[..., 3:4], output[..., 2:3])), axis=-1)
    if actions.shape != (len(episodes), 80, 3) or not np.isfinite(actions).all():
        raise ValueError("Native batched inference produced an invalid plan")
    return [(action, None) for action in actions]


def rollouts(instances, evaluator, policy):
    now = perf_counter()
    episodes = []
    for instance in instances:
        context = PolicyRandomContext(evaluator.algorithm, evaluator.seed, evaluator.purpose, instance.instance_hash)
        env = PolicyEnvironment(evaluator.algorithm, [instance], evaluator.world_factory, purpose=evaluator.purpose,
                                random_events=False)
        obs, info = env.reset()
        episodes.append(Episode(instance, context, env, obs, info, done=env.initial_failure))
    shielded = isinstance(policy, (FrontBrakePolicy, CaRLFrontBrakePolicy))
    candidate = policy.candidate if shielded else policy
    if shielded:
        proposed, original = CachedPlan(), CachedPlan()
        guard = type(policy)(proposed, original)
    active = [i for i, episode in enumerate(episodes) if not episode.done]
    decision = 0
    decisions = np.zeros(len(episodes), dtype=int)
    while active:
        start = perf_counter()
        provisional = plans(candidate, [episodes[i] for i in active], decision)
        qualifying = [i for i in active if shielded and front_is_closing(episodes[i].observation, evaluator.algorithm)]
        protected = dict(zip(qualifying, plans(policy.official if shielded else None,
                                              [episodes[i] for i in qualifying], decision), strict=True))
        prediction_batch_ms = (perf_counter() - start) * 1000
        next_active = []
        for i, action in zip(active, provisional, strict=True):
            episode = episodes[i]
            if i in protected:
                guard.decision = decision
                proposed.result, original.result = action, protected[i]
                prior = getattr(guard, "retained_decisions", 0)
                action = guard.predict(episode.observation)
                if action is original.result or prior < getattr(guard, "retained_decisions", 0):
                    episode.triggers.append((decision, prediction_batch_ms))
            episode.observation, reward, terminated, truncated, episode.info = episode.environment.step(action[0])
            episode.reward += reward
            decisions[i] += 1
            if not (terminated or truncated):
                next_active.append(i)
        active = next_active
        decision += 1
    result = []
    for episode, steps in zip(episodes, decisions, strict=True):
        env = episode.environment
        record = summarise_trace(episode.instance, env.physics_states, env.physics_controls, env.physics_diagnostics,
                                 episode.info, evt_model=evaluator.evt_model, reward=episode.reward,
                                 elapsed_s=perf_counter() - now).record
        record["policy_stream_id"] = episode.context.identity
        result.append((record, int(steps), episode.triggers))
    return result
