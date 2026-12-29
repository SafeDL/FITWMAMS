"""Reconcile the rounD example with all three matched road cohorts."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from hierarchical_world_model.comparison.cascade_response import (
    CSV,
    DT,
    MODES,
    matched_counts,
    measure,
)
from hierarchical_world_model.comparison.plot_cascade_response import OUTPUT


def test_collision_chain():
    traces, first = measure(pd.read_csv(CSV))
    assert first * DT == pytest.approx(4.56)
    a, b = traces["hop1"], traces["hop2"]
    assert a["gap"][first] == 0
    assert b["gap"][first] == pytest.approx(1.75110442)
    assert b["gap"].min() == pytest.approx(1.37324188)
    np.testing.assert_allclose(
        [-np.diff(t["state"][:, 3, 3])[40:first].min() / DT for t in [a, b]],
        [3.12914, 1.68605],
        atol=0.00001,
    )
    assert not np.array_equal(a["state"][41, 3], b["state"][41, 3])


def test_paired_outcomes_are_not_net_counts():
    counts = matched_counts()
    np.testing.assert_array_equal(counts[list(MODES)].sum(), [69, 37, 35])
    np.testing.assert_array_equal(counts.hop2_resolved, [12, 7, 15])
    np.testing.assert_array_equal(counts.hop2_added, [0, 0, 2])
    np.testing.assert_array_equal(counts.unbounded_resolved, [0, 0, 2])
    assert not counts.unbounded_added.any()


def test_print_width():
    with Image.open(OUTPUT) as image:
        assert image.width == 2148
        np.testing.assert_allclose(image.info["dpi"], 300, atol=0.1)
