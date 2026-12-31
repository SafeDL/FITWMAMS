"""Wave 0 只读统计与判据的边界，不调用仿真器或优化器。"""

import numpy as np
import pandas as pd
import pytest
import torch

from ads.comparison import submission_audit as frozen
from ads.comparison.audit_closed_loop_interface import masked_cell
from ads.comparison.audit_conformal_band_exposure import BANDS, bands, contrast
from ads.comparison.audit_cross_world_common import aligned
from ads.comparison.audit_handback_refinement import complement
from ads.comparison.audit_m1_quota_mechanism import first_hit, replacement
from ads.comparison.audit_safety_transitions import check, save, transitions
from ads.comparison.audit_support_restricted_search import distinct
from hierarchical_world_model.comparison.audit_cascade_and_style_gate import (
    efficiency,
    intervene,
)
from hierarchical_world_model.src.deepening_models import entry_interval
from hierarchical_world_model.src.style_encoder import Encoder


def test_joint_validity_precedes_safety():
    a = pd.DataFrame(
        {
            "world_valid_prefix": [True, True, False, False],
            "truncated": [False, False, False, True],
            "collision": [False, True, True, False],
            "offroad": [False] * 4,
        }
    )
    b = a.assign(
        world_valid_prefix=[True, True, True, False],
        truncated=False,
        collision=False,
        offroad=True,
    )
    flags, m, usable = transitions(a, b)
    assert flags.sum() == 4 and flags[1, 0] == 1 and flags[0, 2] == 1
    assert m.sum() == usable.sum() == 2 and m[0, 2] == m[1, 2] == 1


def test_common_requires_all_keys_and_worlds():
    rows = [
        {
            "world": w,
            "policy": p,
            "instance_id": i,
            "root_id": i,
            "policy_stream": i,
            "world_valid_prefix": not (j == i and p == "Base"),
            "truncated": False,
        }
        for j, w in enumerate(frozen.WORLDS)
        for p in ("Base", frozen.MAIN)
        for i in range(4)
    ]
    data = pd.DataFrame(rows[::-1])
    _, mask = aligned(data, "Base")
    assert mask.tolist() == [False, False, False, True]
    data.loc[0, "policy_stream"] = 10
    with pytest.raises(AssertionError):
        aligned(data, "Base")


def test_right_closed_bands_and_stratified_counts():
    assert list(bands([1, 2, 3, 4, 4.1], [1, 2, 3, 4])) == list(BANDS)
    r = contrast(np.array([[2, 3], [0, 1]]), np.array([[1, 3], [0, 1]]), np.ones(2))
    assert r["rr"] == 2 and r["pp"] == 25 and r["cmh_z"] > 0
    assert r["target_events"] + r["target_nonevents"] == 4
    r = contrast(np.array([[1, 1]]), np.array([[0, 1]]), np.ones(1))
    assert r["rr"] == "undefined" and r["fisher_greater_p"] == 0.5


def test_deduplicate_before_support_filter():
    d = pd.DataFrame(
        {
            "F": True,
            "Q": True,
            "attempt": [2, 1],
            "q_at": [4, 2],
            "f_at": [3, 1],
            "risk": [1, 3],
            "outcome_sha256": "shared",
        }
    )
    for events in distinct(d):
        assert len(events) == 1 and not events.risk.le(2).any()


def test_censored_at_final_draw():
    labels = ["B1", "rejected", "OOS", "B1", "B2"]
    assert first_hit(labels, 2) == (5, True)
    assert first_hit(labels, 3) == (5, False)


def test_same_site_replacement_and_cost():
    old = pd.DataFrame(
        {
            "band": ["B1"] * 3 + ["B2"] * 2 + ["B3"],
            "risk": [1, 1, 1, 2, 2, 3],
            "violation": False,
            "collision": False,
            "offroad": False,
            "world_valid_prefix": True,
            "truncated": False,
        }
    )
    new = old.rename(index={0: 6})
    new.loc[6, ["risk", "band", "violation", "collision"]] = [3, "B3", True, True]
    r = replacement(old, new, 1 / 6)
    assert r["shared"] == 5 and r["violation_delta"] == 1
    new.loc[6, "band"] = "B2"
    with pytest.raises(AssertionError):
        replacement(old, new, 1 / 6)


def test_cascade_net_and_eliminated_are_distinct():
    a = pd.DataFrame(
        {
            "handovers": [1, 1, 1],
            "npc_npc_collision": [True, True, False],
            "background_invalid": False,
        }
    )
    b = a.assign(handovers=2, npc_npc_collision=[False, False, True])
    r = efficiency(a, b)
    assert (r["per_net"], r["per_eliminated"]) == (3, 1.5)


def test_social_gate_only():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(frozen.SEED)
        model = Encoder("exiD", np.zeros((2, 6)), np.ones((2, 6))).eval()
        g = torch.ones(2, 3)
        drift, v = intervene(model, torch.zeros(2, 10, 11), torch.zeros(2, 4), g)
        assert drift == [0, 0] and torch.equal(v["observed"], v["one"])
        assert torch.all(v["one"][:, 1] < v["zero"][:, 1]) and g.eq(1).all()


def test_masking_keeps_only_specified_dimension():
    cells = [
        ("B2", "cascade_two_hop"),
        ("B2", "social_game"),
        ("B3", "cascade_two_hop"),
    ]
    assert [
        len({masked_cell(*c, v) for c in cells})
        for v in ("full", "risk", "interaction", "neither")
    ] == [3, 2, 2, 1]


def test_teacher_complement():
    x = pd.Series([True, True, True, False, False])
    y = pd.Series([True, False, False, True, False])
    assert complement(x, y) == {
        "both": 1,
        "finite_only": 2,
        "full_only": 1,
        "neither": 1,
        "full_failed": 3,
        "discordant": 3,
    }


@pytest.mark.parametrize(
    "width,offset,hit", [(3.1, 0, False), (3.0, 0, True), (3.0, 0.001, False)]
)
def test_unclipped_entry(width, offset, hit):
    poses = np.zeros((1, 6))
    poses[0, 0], poses[0, 4] = offset, width
    _, high = entry_interval(poses, np.zeros(3), (3.1, 2.0), np.array([0.04]), 1.0)
    assert high == 0.04 if hit else np.isposinf(high)


def test_nonfinite_output_rejected(tmp_path):
    assert check([1], [2])["status"] == "DIFF"
    with pytest.raises(ValueError):
        save(tmp_path, {"broken": [{"value": np.inf}]}, {})
    assert not list(tmp_path.iterdir())
