"""Causality, exact degeneration, and merge contracts for the converged handover world."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from hierarchical_world_model.comparison import deepening_final as fin
from hierarchical_world_model.src import deepening_cascade as cascade
from hierarchical_world_model.src import deepening_models as models
from hierarchical_world_model.src import frenet_conformal as fc
from hierarchical_world_model.src.takeover import TakeoverController
from hierarchical_world_model.tests.test_takeover import make_tracking_world
from hierarchical_world_model.tests.traffic_context import THETA


def test_online_slow_features_causal_and_parity():
    t_len = 50
    poses = np.zeros((2, t_len, 4))
    poses[0, :, 0] = np.arange(t_len) * 0.4
    poses[0, :, 2] = np.arange(t_len) * 0.002
    poses[0, :, 3] = 10.0 + np.arange(t_len) * 0.03
    poses[1] = poses[0]
    seen = np.ones((2, t_len), bool)
    angles = np.array([0.1])

    # Exact match with models.slow_history at frame 45
    ref = models.slow_history(
        poses[0, :, 2], poses[0, :, 3], seen[0],
        np.zeros(t_len, dtype=np.int64), np.arange(t_len, dtype=np.int64),
        np.array([45], dtype=np.int64), angles,
    )[0]
    got = fin._slow_features(poses[:, :46], seen[:, :46], np.array([0]), angles)[0]
    np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-6)

    # Perturbing future frames > 45 leaves output bitwise identical
    poses_mut = poses.copy()
    poses_mut[:, 46:] = 999.0
    got_mut = fin._slow_features(poses_mut[:, :46], seen[:, :46], np.array([0]), angles)[0]
    assert np.array_equal(got, got_mut)

    # Cold start pads with valid_flag = 0
    cold = fin._slow_features(poses[:, :4], seen[:, :4], np.array([0]), angles)[0]
    assert cold[:, 2].tolist() == [0.0] * 7 + [1.0]


def test_predict_dual_matches_offline_zero_residual():
    torch.manual_seed(20260926)
    fast = fc.Predictor().eval()
    dual = models.DualScalePredictor().eval()
    dual.load_state_dict(fast.state_dict(), strict=False)
    poses = np.zeros((2, 42, 4))
    poses[:, :, 0] = np.arange(42) * 0.4 + [[0.0], [15.0]]
    poses[:, :, 3] = 10.0
    seen = np.ones((2, 42), bool)
    groups = np.zeros(2, int)
    size = np.tile([4.5, 2.0], (2, 1))
    out_fast = fc.predict(fast, poses[:, -10:], seen[:, -10:], groups, 40, size, targets=np.array([0]))
    out_dual = fin.predict_dual(dual, poses, seen, groups, 40, size, targets=np.array([0]))
    np.testing.assert_allclose(out_dual, out_fast, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("domain", fin.DOMAINS)
def test_dual_gate_zero_deviation_identity(domain):
    if domain == "highD":
        obj = TakeoverController(THETA)
        world = make_tracking_world(obj, ego_distance=90.0)
        with fin.dual_gate(domain):
            for _ in range(16):
                world.advance_response(torch.zeros(1, 2))
        assert not obj.events and not obj.owned.any() and obj.hop_depth[:, 0].eq(0).all()
        assert obj.m2_full_history.shape[1] >= 16
        return
    from hierarchical_world_model.tests.test_deepening_upgrades import sample_world

    world = sample_world()
    cls, method = (
        (cascade.CausalResponseWorld, "check_takeover")
        if domain == "rounD"
        else (cascade.cp.curved.lane.CurvedWorld, "_takeover")
    )
    with fin.dual_gate(domain), patch.object(fin, "predict_dual", side_effect=AssertionError):
        for f in range(0, 60, 5):
            world.frame = f
            getattr(cls, method)(world, world.trace[f], True)
    assert not world.takeovers and world.hop_depth.tolist() == [0, -1, -1]
    assert (world.trigger_source == -1).all()


def test_post_handover_feature_extractor():
    t_len = 30
    states = np.zeros((t_len, 3, 6))
    states[:, 0, 0] = np.arange(t_len) * 0.4 + 20.0
    states[:, 1, 0] = np.arange(t_len) * 0.4
    states[:, 2, 0] = np.arange(t_len) * 0.4 + 12.0
    states[:, :, 3] = 10.0
    trace = dict(
        states=states,
        visible=np.ones((t_len, 3), bool),
        handover=np.array([[10, 2]]),
    )
    feats = fin.extract_post_handover_features(trace)
    assert feats.shape == (20, 5)
    assert np.isfinite(feats[:, :3]).all()
    assert np.all((feats[:, 3] >= 0.0) & (feats[:, 3] <= 10.0))
