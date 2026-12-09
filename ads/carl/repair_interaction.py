"""Causal context for highD CaRL repair and its optional student projection."""

import numpy as np
import torch
from gymnasium import spaces

from ads.carl.policy import CaRLPolicy, observation_space
from ads.carl.upstream.config import GlobalConfig
from ads.carl.upstream.model import PPOPolicy

CONTEXT_SIZE = 7
CONTEXT_SCHEMA = ("front_gap", "front_closing", "front_inverse_ttc", "rear_gap",
                  "rear_closing", "lane_offset", "heading_difference")


def corridor_context(valid, dimensions, states):
    ego = states[0]
    slots = np.flatnonzero(valid[1:]) + 1
    delta = states[slots] - ego
    half_sizes = (dimensions[slots] + dimensions[0]) / 2
    lateral = np.abs(delta[:, 1]) < half_sizes[:, 1]

    def nearest(direction):
        gap = direction * delta[:, 0] - half_sizes[:, 0]
        candidates = np.flatnonzero(lateral & (direction * delta[:, 0] > 0))
        if not len(candidates):
            return None, None, None
        index = candidates[gap[candidates].argmin()]
        distance = max(0., float(gap[index]))
        closing = float(-direction * delta[index, 2])
        return distance, closing, distance / closing if closing > .05 else None

    front, rear = nearest(1), nearest(-1)
    return dict(gap_m=front[0], closing_mps=front[1], ttc_s=front[2]), rear


def interaction_features(front, rear, geometry, ego):
    lane = geometry.nearest_lane(ego[:2])
    index = geometry.lane_index(lane)
    line = geometry.centerlines[index]
    axis = line[-1] - line[0]
    if axis[0] < 0:
        axis = -axis
    lane_heading = np.arctan2(axis[1], axis[0])
    heading = np.arctan2(ego[3], ego[2]) - lane_heading
    front_gap, rear_gap = front["gap_m"], rear[0]
    return np.asarray([
        1. if front_gap is None else min(front_gap / 100., 1.),
        np.clip((front["closing_mps"] or 0.) / 20., -1., 1.),
        0. if front["ttc_s"] is None else 1. / max(1., front["ttc_s"]),
        1. if rear_gap is None else min(rear_gap / 100., 1.),
        np.clip((rear[1] or 0.) / 20., -1., 1.),
        np.clip((ego[1] - geometry.center_y(lane)) / geometry.lane_widths[index], -2., 2.),
        np.arctan2(np.sin(heading), np.cos(heading)) / np.pi,
    ], dtype=np.float32)


class InteractionPPOPolicy(PPOPolicy):
    def __init__(self):
        config = GlobalConfig()
        super().__init__(observation_space(), spaces.Box(-1, 1, (2,), dtype=np.float32), config=config)
        self.interaction_projection = torch.nn.Linear(CONTEXT_SIZE, config.features_dim, bias=False)
        torch.nn.init.zeros_(self.interaction_projection.weight)

    def get_features(self, observations):
        return super().get_features(observations) + self.interaction_projection(observations["interaction"])


class CaRLStudentPolicy(CaRLPolicy):
    @classmethod
    def load(cls, path, *, device="cpu", interaction=None):
        state = torch.load(path, map_location="cpu", weights_only=True)
        present = "interaction_projection.weight" in state
        if interaction is False and present:
            raise ValueError("CaRL deployment disables a trained interaction projection")
        if not (present or interaction):
            return CaRLPolicy.load(path, device=device)
        network = InteractionPPOPolicy()
        if not present:
            state["interaction_projection.weight"] = network.interaction_projection.weight.detach()
        network.load_state_dict(state, strict=True)
        return cls(network, device=device)

    def tensors(self, observation):
        scene = observation.scene
        front, rear = corridor_context(scene.valid, scene.dimensions, scene.states)
        return super().tensors({
            **observation,
            "interaction": interaction_features(front, rear, scene.geometry, scene.states[0]),
        })
