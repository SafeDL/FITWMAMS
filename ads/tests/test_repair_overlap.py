"""D5 counts each scene once on the joint support of all six rollouts."""

import pandas as pd
import pytest

from ads.comparison import repair_overlap as overlap


def test_common_support_differs_from_per_world_support():
    data = overlap.counts()
    assert data.common.to_dict() == {
        "carl": 1022,
        "diffusion_planner": 1022,
        "exiD": 974,
        "rounD": 833,
        "inD": 918,
    }
    net = data[list(overlap.WORLDS)]
    assert net.loc["rounD"].tolist() == [-22, -16, -11]
    assert net.loc["carl"].tolist() == [-13, -18, -6]
    assert net.lt(0).sum().sum() == 14
    assert net.loc["diffusion_planner", "full_autonomous"] == 0


def test_shared_fixes_are_counted_by_scene_not_by_world():
    data = overlap.counts()
    fixes = data[["in_1", "in_2", "in_3"]]
    assert fixes.sum(axis=1).tolist() == [24, 3, 72, 108, 29]
    assert fixes.in_3.tolist() == [3, 0, 13, 14, 12]
    assert fixes.loc["carl"].tolist() == [11, 10, 3]
    assert data.opposed.tolist() == [0, 0, 1, 10, 0]


def test_joint_counts_cannot_drift_from_frozen_per_world_outcomes():
    data = pd.read_csv(overlap.CSV)
    data.loc[0, "scenes"] += 1
    with pytest.raises(ValueError, match="per-world"):
        overlap.counts(data)
