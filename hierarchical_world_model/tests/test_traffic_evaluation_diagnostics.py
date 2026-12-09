"""Instrumentation and external real conditions preserve information contracts."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from hierarchical_world_model.src.evaluation.factual_reference import (
    prepare_source_condition,
)
from hierarchical_world_model.src.takeover import TakeoverController
from hierarchical_world_model.src.evaluation.diagnostics import (
    ApplicabilityDiagnostics,
)
from hierarchical_world_model.tests.traffic_context import THETA, context


def test_applicability_instrumentation_preserves_actions_and_runtime():
    class Measured(ApplicabilityDiagnostics, TakeoverController):
        pass

    torch.set_num_threads(1)
    a, b = TakeoverController(THETA), Measured(THETA)
    c = context()
    for tick in range(4):
        expected = a(replace(c, response_index=tick))
        actual = b(replace(c, response_index=tick))
        torch.testing.assert_close(actual.actions, expected.actions, rtol=0, atol=0)
        for key, value in a.snapshot_runtime().items():
            torch.testing.assert_close(value, b.snapshot_runtime()[key], rtol=0, atol=0)
    assert len(b.evaluation_history["pending"]) == 4


def test_external_condition_has_no_ego_future_or_history_input():
    root = Path(__file__).resolve().parents[2]
    schema = json.loads(
        (
            root
            / "natural_dataset/highD/prepared/scenario_conditions/dataset_schema.json"
        ).read_text()
    )
    contract = json.loads(
        (root / "results/diffusion/highD/dataset_contract.json").read_text()
    )
    states = np.zeros((174, 7, 6), np.float32)
    states[..., 2] = 20
    states[..., 0] = np.arange(-24, 150)[:, None] * 0.8 + np.arange(7)[None] * 30
    states[:, 0, 0] -= states[24, 0, 0]
    source = {"agent_states": states, "agent_valid": np.ones(states.shape[:-1], bool)}
    expected = prepare_source_condition(source, schema, contract)
    changed = states.copy()
    changed[25:, 0, :] += 500
    changed[:24] += 1000
    actual = prepare_source_condition(
        {**source, "agent_states": changed}, schema, contract
    )
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
