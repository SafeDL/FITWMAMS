"""Conditional Flow Planner decoder experts and frozen arm loader."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ads.flow_planner.policy import MODEL, SHA256, FlowPlannerCandidate
from ads.flow_planner.rounD.experiment_paths import TRAINING
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import read_artifact_json

# SI scales for the six measured ego dynamics channels.
EGO_SCALE = (10., 10., 5., 5., .5, 1.)


NEIGHBOR_COUNT = 3
NEIGHBOR_SCALE = (20., 12., 1., 1., 10., 10., 4., 8.)
CONTEXT_WIDTH = len(EGO_SCALE) + NEIGHBOR_COUNT * (len(NEIGHBOR_SCALE) + 1) + 1
CONDITION_GAIN = 8.


def observed_context(features):
    """Encode measured ego dynamics and the closest currently visible agents."""
    ego = np.asarray(features["ego_current_state"][4:10], dtype=np.float32)
    history = features["neighbor_agents_past"][:, -1]
    present = history[history[:, 6] > 0.]
    order = np.argsort(np.linalg.norm(present[:, :2], axis=1), kind="stable")[:NEIGHBOR_COUNT]
    nearest = present[order, :len(NEIGHBOR_SCALE)].copy()
    nearest[:, 4:6] -= ego[:2]
    padded = np.zeros((NEIGHBOR_COUNT, len(NEIGHBOR_SCALE) + 1), dtype=np.float32)
    padded[:len(nearest), :-1] = nearest / np.asarray(NEIGHBOR_SCALE, dtype=np.float32)
    padded[:len(nearest), -1] = 1.
    count = np.asarray([len(present) / 8.], dtype=np.float32)
    return np.concatenate((ego / np.asarray(EGO_SCALE, dtype=np.float32), padded.ravel(), count))


class ConditionalRepair(nn.Module):
    def __init__(self, width):
        super().__init__()
        hidden = 64
        self.router = nn.Sequential(nn.Linear(CONTEXT_WIDTH, hidden), nn.SiLU(), nn.Linear(hidden, 3))
        self.brake = nn.Sequential(nn.Linear(CONTEXT_WIDTH, hidden), nn.SiLU(), nn.Linear(hidden, width))
        self.pace = nn.Sequential(nn.Linear(CONTEXT_WIDTH, hidden), nn.SiLU(), nn.Linear(hidden, width))
        with torch.no_grad():
            self.router[-1].weight.zero_()
            self.router[-1].bias.copy_(torch.tensor([2., 0., 0.]))
            for expert in (self.brake, self.pace):
                expert[-1].weight.zero_()
                expert[-1].bias.zero_()

    def forward(self, context, labels=None):
        logits = self.router(context)
        if labels is not None:
            route = torch.nn.functional.one_hot(labels, 3).to(context.dtype)
        else:
            route = logits.detach().softmax(dim=-1)
        correction = route[:, 1:2] * self.brake(context) + route[:, 2:3] * self.pace(context)
        return CONDITION_GAIN * correction, logits


class ConditionalFlowPlanner(FlowPlannerCandidate):
    def __init__(self, device):
        super().__init__(device)
        self.network.conditional_repair = ConditionalRepair(self.network.model_decoder.hidden_dim).to(self.device)

    def context(self, samples):
        values = np.stack([observed_context(row["features"]) for row in samples])
        return torch.as_tensor(values, device=self.device)

    def native_sample(self, samples, contexts, *, track_grad=False, route_labels=None):
        from flow_matching.solver.ode_solver import ODESolver
        from flow_planner.model.flow_planner_model.flow_utils.velocity_model import (
            VelocityModel,
        )
        from flow_planner.model.model_utils.traj_tool import assemble_actions

        if route_labels is not None and not track_grad:
            raise ValueError("Supervised routing is only used during gradient-based training")
        self.network.eval()
        network = self.network
        params = network.planner_params
        values = self.inputs([row["features"] for row in samples])
        flags = torch.ones(len(samples), dtype=torch.int32, device=self.device)
        inputs, _ = network.prepare_model_input(flags, values, use_cfg=False, is_training=False)
        encoded = network.encoder(**network.extract_encoder_inputs(inputs))
        extra = network.extract_decoder_inputs(encoded, inputs)
        correction, _ = network.conditional_repair(self.context(samples), route_labels)
        extra["routes_cond"] = extra["routes_cond"] + correction

        shape = (network.action_num, params["action_len"], params["state_dim"])
        seeds = []
        for context, decision in contexts:
            stream = replace(context, algorithm=self.algorithm)
            generator = torch.Generator(device="cpu").manual_seed(stream.seed_for(decision, "flow_planner_native_inference"))
            seeds.append(torch.randn(shape, generator=generator))
        ode = network.flow_ode
        reference = torch.stack(seeds).to(self.device) * ode.sample_params["sample_temperature"]
        velocity = VelocityModel(network.decoder, ode.path, ode.translation_funcs[(network.model_type, "velocity")],
                                 use_cfg=False, cfg_weight=1.)
        sampled = ODESolver(velocity_model=velocity).sample(
            x_init=reference, step_size=1. / ode.sample_params["sample_steps"], method=ode.sample_params["sample_method"],
            enable_grad=track_grad, **extra)
        result = assemble_actions(sampled, params["future_len"], params["action_len"], params["action_overlap"],
                                  params["state_dim"], network.assemble_method)
        return network.data_processor.state_postprocess(result)[:, 0]


OFFICIAL = "Official"
KEEP = "Natural-Keep-Only"
REPAIRED = "Tail-Repaired"
ARM_NAMES = (OFFICIAL, KEEP, REPAIRED)
RECIPES = {KEEP: "conditional_repair", REPAIRED: "joint_sequence_refit"}
RECEIPTS = {arm: TRAINING / recipe / "weights.json" for arm, recipe in RECIPES.items()}


def release():
    if sha256(MODEL) != SHA256:
        raise ValueError("Official Flow Planner weights changed")
    identities = {OFFICIAL: SHA256}
    receipts = {}
    for arm, path in RECEIPTS.items():
        row = read_artifact_json(path, relocate=True)
        folder = path.parent
        actual = sha256(Path(row["weights"]))
        ledger = folder / "training.csv"
        ledger_digest = row["training_sha256"] if arm == REPAIRED else row["history_sha256"]
        if (row["arm"] != arm or row["road_conflict_forecast"] is not None or actual != row["sha256"]
                or row["protocol_sha256"] != sha256(folder / "training_protocol.json")
                or ledger_digest != sha256(ledger)):
            raise ValueError(f"{arm} differs from its weight receipt")
        receipts[arm] = row
        identities[arm] = actual
    if receipts[KEEP]["trainable_parameters"] != receipts[REPAIRED]["trainable_parameters"]:
        raise ValueError("The released arms have different trainable capacity")
    return identities, receipts


def load_policy(arm, device):
    if arm == OFFICIAL:
        return FlowPlannerCandidate(device)
    _, receipts = release()
    receipt = receipts[arm]
    checkpoint = torch.load(receipt["weights"], map_location="cpu", weights_only=True)
    if (checkpoint["updates"] != receipt["updates"]
            or checkpoint["protocol_sha256"] != receipt["checkpoint_protocol_sha256"]):
        raise ValueError(f"Checkpoint provenance changed for {arm}")
    policy = ConditionalFlowPlanner(device)
    policy.network.load_state_dict(checkpoint["ema_state_dict"], strict=True)
    return policy
