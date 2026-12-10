"""Execute Flow Planner search states and label simulator outcomes."""

from types import SimpleNamespace

import numpy as np

from ads.common.instances import json_hash
from ads.flow_planner.rounD.gate_a import make_world, world_setup
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from ads.flow_planner.rounD.gate_a_flow import observe
from ads.flow_planner.rounD.planner import rollout_policy
from ads.flow_planner.rounD.rollout import clean_before, layout
from hierarchical_world_model.rounD.interaction_evaluation import known_context
from process_dataset.shared.safety_envelope_risk import oriented_box_gap

METHODS = ("uniform_subset", "adaptive_basic", "equal_cost_adaptive")
REPETITIONS = (6, 7, 8)


def run_ads(entries, policy, limits=None):
    assets, _, _ = world_setup()
    return rollout_policy(entries, assets, policy, limits=limits, world_factory=make_world,
                          observer=observe, tracker_factory=NativeTracker)[0]


def outcome(item, world):
    result = world.summary()
    if not result["finite"]:
        raise ValueError(f"Invalid rollout at {item['instance_id']}")
    frame = world.first_violation
    info = {"instance_id": item["instance_id"], "root_id": item["root_id"], "physical_key": item["physical_key"],
            "reference_identity": item["reference_identity"], "policy_seed": item["policy_seed"],
            "policy_random_id": item["policy_random_id"], "background_valid": clean_before(world), "ads_steps": world.frame,
            "score": closed_loop_risk(world), "terminal": frame, "witness_steps": 0, "qualified_failure": False,
            "failure_type": "collision" if result["collision"] else "pure_offroad" if result["offroad"] else "none"}
    if frame is not None:
        visible = max(0, frame - 1)
        expected = known_context(SimpleNamespace(omitted_context=0, topology=layout(world)), world.scene, world.trace, world.present, visible)
        info.update(expected, outcome_hash=outcome_key(world))
    return info


def closed_loop_risk(world):
    trace = world.valid_trace()
    if world.first_violation is not None:
        return 1.
    gaps = oriented_box_gap(trace[:, :1, :3], world.size[:1], trace[:, 1:, :3], world.size[1:])
    minimum = float(np.where(world.present[:len(trace), 1:], gaps, np.inf).min())
    return float(.95 * np.exp(-max(0., minimum) / 2.8))


def outcome_key(world):
    """Physical outcome key at 0.25 m and 0.25 s resolution, independent of random IDs."""
    prefix = world.valid_trace()[:-1]
    indices = np.r_[np.arange(0, len(prefix), 10), len(prefix) - 1]
    positions = np.rint(prefix[indices, :, :2] / .25).astype(int)
    actor_paths = np.concatenate((positions, world.present[indices, :, None]), axis=2).transpose(1, 0, 2).tolist()
    return json_hash([actor_paths[0], sorted(actor_paths[1:]), world.frame // 6,
                      world.summary()["collision"], world.summary()["offroad"]])
