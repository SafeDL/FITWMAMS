"""One deployment clock and physical tracker for all inD vector-policy arms."""

import numpy as np
import torch

from ads.common.lanelet_planner import DECISION_FRAMES, native_observation, seed_history
from ads.common.randomness import PolicyRandomContext
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from hierarchical_world_model.exid_ind.curved_world import CurvedWorld
from process_dataset.exid_ind.curved_slots import FRAMES
from process_dataset.shared.recording_split import SEED


def observer(policy):
    if hasattr(policy, "observe"):
        return policy.observe
    if policy.algorithm == "flow_planner":
        return native_observation
    raise ValueError(f"Unknown inD vector planner {policy.algorithm}")


def generated_history(policy, scene):
    return seed_history(scene)


def rollout(entries, assets, policy, *, mode="development", limits=None, capture=None):
    """Use 5 Hz neural replanning, 10 Hz rear-axle knots and 25 Hz LQR feedback."""
    observe = observer(policy)
    worlds = [CurvedWorld(scene, ref, assets) for _, scene, ref, _ in entries]
    histories = [past if past is not None else generated_history(policy, scene) for _, scene, _, past in entries]
    streams = [PolicyRandomContext(policy.algorithm, SEED, mode, meta.get("policy_random_id", meta["instance_id"]))
               for meta, *_ in entries]
    limits = [FRAMES - 1] * len(worlds) if limits is None else list(limits)
    if len(limits) != len(worlds) or any(not 0 <= bound < FRAMES for bound in limits):
        raise ValueError("Invalid physical-step limits")
    active = [i for i, bound in enumerate(limits) if bound]
    trackers = {}
    while active:
        frame = worlds[active[0]].frame
        if frame % DECISION_FRAMES == 0:
            samples = [observe(worlds[i], histories[i]) for i in active]
            contexts = [(streams[i], frame // DECISION_FRAMES) for i in active]
            with torch.inference_mode():
                predictions = policy.native_sample(samples, contexts).detach().cpu().numpy()
            if predictions.shape != (len(active), 80, 4) or not np.isfinite(predictions).all():
                raise ValueError("Invalid vector-planner trajectory")
            poses = np.concatenate((predictions[..., :2], np.arctan2(predictions[..., 3:4], predictions[..., 2:3])), axis=-1)
            for i, sample, plan in zip(active, samples, poses, strict=True):
                trackers[i] = NativeTracker(plan, sample, frame)
                if capture is not None:
                    capture(i, frame, sample, plan, worlds[i])
        still_active = []
        for i in active:
            world = worlds[i]
            if world.first_violation is None:
                moved = world.step(trackers[i].command(world), external=True)
                if moved and not world.complete and world.frame < limits[i]:
                    still_active.append(i)
        active = still_active
    return worlds
