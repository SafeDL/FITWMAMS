"""Load pure-weight Flow Planner checkpoints in simulation and native nuPlan."""

import torch

from ads.flow_planner.rounD.conditional_repair_policy import ConditionalFlowPlanner
from ads.flow_planner.policy import FlowPlannerCandidate


def load_flow_weights(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["road_conflict_forecast"] is not None:
        raise ValueError("The pure-weight checkpoint declares an external forecast")
    weights = checkpoint["ema_state_dict"]
    policy_type = ConditionalFlowPlanner if any(key.startswith("conditional_repair.") for key in weights) else FlowPlannerCandidate
    policy = policy_type(device)
    policy.network.load_state_dict(weights, strict=True)
    return policy
