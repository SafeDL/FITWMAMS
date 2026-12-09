"""Direction censoring, reached-prefix budgets and rear-axle targets for intersection repair."""

from types import SimpleNamespace

import numpy as np
import pytest

from ads.common.lanelet_witness import execution_labels
from ads.common.nuplan.features import rear_offset
from ads.vector_planner.inD import witnesses as witness


@pytest.mark.parametrize("safe_family", ["yield", "clear"])
def test_single_direction_requires_completed_opposite_variants_and_counts_replay(monkeypatch, safe_family):
    state = np.zeros((14, 1, 6))
    mask = np.ones((14, 1), bool)
    commands = np.zeros((13, 1, 2))
    base = SimpleNamespace(trace=state, present=mask, commands=commands, first_violation=5)
    monkeypatch.setattr(witness, "rear_closing", lambda *_: [])
    monkeypatch.setattr(
        witness,
        "assess_world",
        lambda *_: dict(collision_sector="side", collision_mechanism="transverse_crossing"),
    )

    def execute(_, __, ___, prefix, response):
        safe = response.kind == safe_family
        return SimpleNamespace(
            trace=state,
            present=mask,
            commands=commands,
            first_violation=None if safe else 5,
            frame=13 if safe else 5,
            complete=safe,
            offroad=np.array([not safe]),
            collision_pairs=[],
        ), []

    monkeypatch.setattr(witness, "execute", execute)
    found, kind, attempts, spent = witness.find(None, None, base, 2400)
    assert list(found) == [safe_family] and kind == "single_direction_verified"
    assert len([a for a in attempts if a["family"] != safe_family]) == len(witness.RESPONSE_FAMILIES["yield"])
    assert spent == sum(x["steps"] + x["replay_steps"] for x in attempts) == 51
    assert witness.find(None, None, base, 5) == ({}, None, [], 0)


def test_executed_target_rotates_each_axle_before_interpolation_and_masks_short_end():
    states = np.zeros((5, 1, 6))
    states[1:, 0, 2] = [0.0, np.pi / 2, np.pi, 1.1]
    states[:, 0, 0] = [0.0, 0.0, 1.0, 2.0, 3.0]
    size = np.array([[4., 2.]])
    offset = rear_offset(size)
    world = SimpleNamespace(frame=4, trace=states, size=size, commands=np.zeros((4, 1, 2)))
    observed = dict(offset=offset, heading=0., position=states[0, 0, :2])
    (label,) = execution_labels(world, [(0, observed, None)])
    # 0.10 s falls halfway between the 0.08 and 0.12 s axle positions.
    np.testing.assert_allclose(label["target"][0, :2], [1.5 + 1.5 * offset, -.5 * offset], atol=1e-6)
    assert label["valid"].sum() == 1 and label["valid"][0]
