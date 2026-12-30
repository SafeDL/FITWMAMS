"""Geometric, calibration and causal invariants of path C."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from shapely.geometry import Polygon

from hierarchical_world_model.comparison import conformal_evaluation as evaluation
from hierarchical_world_model.src import frenet_conformal as fc
from process_dataset.exid_ind.lanelet_graph import Route

SIZE = np.array([4.0, 2.0])


def test_frozen_val_identity_replay():
    path = evaluation.ROOT / "dataset_comparison/conformal_handover/identity.csv"
    table = pd.read_csv(path).set_index("domain", verify_integrity=True)
    assert set(table.index) == set(evaluation.train.ALL_DOMAINS)
    for domain, row in table.iterrows():
        assert evaluation.identity_audit(domain) == (row.val_adjacent_nodes, row.false_triggers)


def test_extract_identity_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "folder", lambda _: tmp_path)
    monkeypatch.setattr(evaluation, "_identity_inputs", lambda _: (None, [3]))
    ids = np.arange(12).reshape(4, 3)
    sample = np.random.default_rng(evaluation.SEED + 3).permutation([1, 3])
    pairs = {
        "pred_ego": np.arange(96).reshape(2, 8, 6),
        "true_other": np.arange(48).reshape(2, 8, 3),
        "size_ego": np.ones((2, 2)),
        "size_other": np.full((2, 2), 2.0),
    }
    src = tmp_path / "val_03_scores.npz"
    inputs = dict(adjacent=[False, True, False, True], identity=ids, **pairs)
    np.savez(src, sample=sample[::-1], **inputs)
    with pytest.raises(AssertionError):
        evaluation.save_identity_inputs("highD")
    np.savez(src, sample=sample, **inputs)
    evaluation.save_identity_inputs("highD")
    with np.load(tmp_path / "val_03_identity.npz") as archive:
        np.testing.assert_array_equal(archive["identity"], ids[sample])
        for key, values in pairs.items():
            np.testing.assert_array_equal(archive[key], values)
    with pytest.raises(FileExistsError):
        evaluation.save_identity_inputs("highD")


def test_identity_rejects_unbound_rule(tmp_path, monkeypatch):
    source = evaluation.folder("highD")
    for name in ("conformal_protocol.json", "factual_design.json"):
        (tmp_path / name).write_bytes((source / name).read_bytes())
    rule = json.loads((source / "rule.json").read_text())
    rule["config"]["eta"] = 0.15 if rule["config"]["eta"] != 0.15 else 0.25
    (tmp_path / "rule.json").write_text(json.dumps(rule))
    monkeypatch.setattr(evaluation, "folder", lambda _: tmp_path)
    with pytest.raises(ValueError, match="冻结协议"):
        evaluation.identity_audit("highD")


def pose(x=0.0, y=0.0, heading=0.0, route=0.0, sd=(0.3, 0.05)):
    return np.array([x, y, heading, route, *sd])


def test_straight_cartesian_degeneracy():
    route = Route([[0.0, 0.0], [100.0, 0.0]], (1,), (100.0,))
    start = np.array([2.0, -1.0, 0.0])
    delta = np.array([[13.0, 0.0, 0.0], [18.0, 0.5, 0.0]])
    scale = np.ones((2, 2))
    np.testing.assert_array_equal(
        fc.decode(route, start, delta, scale), fc.decode(None, start, delta, scale)
    )
    assert fc.STEPS == 40 and len(fc.NODES) == 8 and fc.DT * fc.STEPS == 1.6


def test_corner_normal_and_overlap():
    gap, x, y = fc.box_normal(pose(), pose(7, 6), SIZE, SIZE)
    assert (gap, x, y) == pytest.approx((5, 0.6, 0.8))
    assert fc.box_normal(pose(), pose(0, 0), SIZE, SIZE)[0] == pytest.approx(-2)


def test_rotated_gap_and_global_covariance():
    def polygon(a):
        c, s = np.cos(a[2]), np.sin(a[2])
        return Polygon(
            np.array([[-2.0, 1.0], [2.0, 1.0], [2.0, -1.0], [-2.0, -1.0]])
            @ np.array([[c, s], [-s, c]])
            + a[:2]
        )

    for angle in np.linspace(-3.0, 3.0, 19):
        a, b = pose(heading=angle, route=angle, sd=(1.3, 0.25)), pose(5.0, 4.0, -0.5, -0.2, (9.0, 9.0))
        m, x, y = fc.box_normal(a, b, SIZE, SIZE)
        assert m == pytest.approx(polygon(a).distance(polygon(b)))
        assert np.hypot(x, y) == pytest.approx(1.0)
        c, s = np.cos(a[3]), np.sin(a[3])
        rot = np.array([[c, -s], [s, c]])
        cov = rot @ np.diag(a[4:] ** 2) @ rot.T
        normal = np.array([x, y])
        corner_scale = np.sqrt(normal @ cov @ normal)
        candidates = [(m / corner_scale, normal)]
        vertices = [np.asarray(polygon(actor).exterior.coords) for actor in (a, b)]
        for points in vertices:
            for edge in np.diff(points, axis=0)[:2]:
                axis = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
                left, right = (coords @ axis for coords in vertices)
                gap = max(right.min() - left.max(), left.min() - right.max())
                if gap > 0:
                    candidates.append((gap / np.sqrt(axis @ cov @ axis), axis))
        best_ratio, best_n = max(candidates, key=lambda item: item[0])
        gap, scale, euclidean = fc.anisotropic_clearance(a, b, SIZE, SIZE)
        assert euclidean == m
        assert gap / scale >= m / corner_scale - 1e-12
        assert gap / scale == pytest.approx(best_ratio)
        assert scale == pytest.approx(np.sqrt(best_n @ cov @ best_n))
        assert fc.directional_ego(a, b, SIZE, SIZE) == (gap, scale)
        b[4:] = 0.0
        assert fc.anisotropic_clearance(a, b, SIZE, SIZE) == (gap, scale, m)


def test_staggered_parallel_lane_no_longitudinal_variance_leak():
    a, b = pose(sd=(5.0, 0.03)), pose(6.0, 3.6)
    gap, scale, _ = fc.anisotropic_clearance(a, b, SIZE, SIZE)
    assert gap / scale > 50
    assert not fc.conflict(a[None], a[None], b[None], SIZE, SIZE, 4.0, 0.15, single=True)


def test_parallel_lane_single_sided_no_lateral_leak():
    a, b = pose(sd=(100.0, 0.03)), pose(1.0, 3.6, sd=(90.0, 9.0))
    gap, scale = fc.directional_ego(a, b, SIZE, SIZE)
    assert scale == pytest.approx(0.03)
    assert gap - 5 * scale > 0
    assert not fc.conflict(a[None], a[None], b[None], SIZE, SIZE, 5.0, 0.15, True)
    assert not fc.following_pressure(a[None], a[None], b[None], SIZE, SIZE, 20.0, 5.0, False)


def test_single_sided_zero_false_trigger_across_conflict_following_release():
    a = np.stack([pose(0.0, 0.0, sd=(2.5, 0.8)), pose(10.0, 0.0, sd=(2.5, 0.8))])
    b = np.stack([pose(3.95, 0.0, sd=(4.0, 2.0)), pose(11.0, 0.0, sd=(4.0, 2.0))])
    assert not fc.conflict(a, a, b, SIZE, SIZE, 5.0, 0.15, False)
    assert not fc.following_pressure(a, a, b, SIZE, SIZE, 20.0, 5.0, False)
    zones = ((b[0, :3], b[0, :3], 1.5),)
    assert not fc.release_conflict(a, a, b, SIZE, SIZE, zones)
    actual = a.copy()
    actual[0, 0] += 0.4
    assert fc.conflict(a, actual, b, SIZE, SIZE, 3.0, 0.25, False)


@pytest.mark.parametrize('lateral_scale, certified', [(0.03, True), (0.2, False)])
def test_moving_away_never_triggers_even_with_anisotropic_scale(lateral_scale, certified):
    # Partner b is in an adjacent diagonally offset position; ego shifts strictly farther away
    # while changing the closest-approach normal orientation toward ego's huge longitudinal scale.
    prior = pose(0.0, 0.0, heading=0.0, route=0.0, sd=(0.03, 0.03))[None]
    actual = pose(-0.5, 0.0, heading=0.0, route=0.0, sd=(3.5, lateral_scale))[None]
    other = pose(6.0, 2.5, heading=0.0, route=0.0, sd=(0.0, 0.0))[None]
    m0 = fc.box_normal(prior[0], other[0], SIZE, SIZE)[0]
    g1, s1, m1 = fc.anisotropic_clearance(actual[0], other[0], SIZE, SIZE)
    assert m1 > m0
    assert (g1 - 3.5 * s1 > 0) == certified
    assert fc.conflict(prior, actual, other, SIZE, SIZE, 3.5, 0.15, True) != certified
    assert not fc.conflict(prior, actual, other, SIZE, SIZE, 3.5, 0.15, False)


def test_tight_nominal_mean_penetration_triggers_while_small_safe_drift_does_not():
    other = pose(4.08, 0.0)[None]
    prior = pose(0.0, 0.0)[None]
    penetrating = pose(0.13, 0.0)[None]
    safe_drift = pose(0.04, 0.0)[None]
    assert fc.conflict(prior, penetrating, other, SIZE, SIZE, 3.0, 0.15, False)
    assert not fc.conflict(prior, safe_drift, other, SIZE, SIZE, 3.0, 0.15, False)
    assert not fc.conflict(prior, prior, other, SIZE, SIZE, 3.0, 0.15, False)
    assert not fc.conflict(penetrating, penetrating, other, SIZE, SIZE, 3.0, 0.15, False)

    noisy_other = pose(4.01, 0.0)[None]
    noisy_actual = pose(0.015, 0.0)[None]
    assert not fc.conflict(prior, noisy_actual, noisy_other, SIZE, SIZE, 3.0, 0.15, False)


@torch.inference_mode()
def test_lateral_prediction_invariant_to_ood_longitudinal_braking():
    model = fc.Predictor().eval()
    h = torch.tensor([30.0, 0.4, 1.0, 0.0, 0.2, 0.03]).repeat(2, fc.HISTORY, 1)
    h[1, :, 3] = -18.0
    x = torch.tensor([72., 0., 72., 0., 0.01, 0.02, 30., 2., 1., 0.2, 0.3, 1.]).repeat(2, 1)
    x[1, :4] = torch.tensor([2.0, -20.0, 5.0, 12.0])
    mean, scale = model(h, x)
    np.testing.assert_array_equal(mean[0, :, 1:].numpy(), mean[1, :, 1:].numpy())
    np.testing.assert_array_equal(scale[0, :, 1].numpy(), scale[1, :, 1].numpy())


@torch.inference_mode()
def test_mean_and_scale_strictly_bounded_under_extreme_ood_inputs():
    model = fc.Predictor().eval()
    h = torch.tensor([30.0, -20.0, 1.0, -25.0, 15.0, 2.0]).repeat(1, fc.HISTORY, 1)
    mean, scale = model(h, torch.full((1, 12), 1e6))
    assert torch.isfinite(mean).all() and torch.isfinite(scale).all()
    t = torch.tensor(fc.NODES * fc.DT, dtype=h.dtype)
    baseline_d = -2.5 * 0.8 * (1.0 - torch.exp(-t / 0.8))
    assert ((mean[..., 0] - 30.0 * t).abs() <= 4.0 * t.square() + 0.5 * t).all()
    assert ((mean[..., 1] - baseline_d).abs() <= 1.25 * t.square() + 0.4 * t).all()
    assert (mean[..., 2].abs() <= 0.6 * t).all()
    cap = torch.tensor(fc.VEL_CAP) * t[:, None] + 0.5 * torch.tensor(fc.ACCEL_CAP) * t[:, None].square()
    assert (scale >= fc.FLOOR).all() and (scale <= fc.FLOOR + cap).all()


def test_kinematic_scale_bounded_under_ood_step_acceleration():
    model = fc.Predictor().eval()
    h = np.zeros((3, fc.HISTORY, 6), np.float32)
    h[:, :, 0] = 30.0
    h[:, :, 2] = 1.0
    h[1, -1, 3] = 7.0
    h[2, -3:, 1] = 3.0
    h[2, -3:, 4] = 5.0
    x = np.zeros((3, 12), np.float32)
    x[:, [0, 2, 6]] = 72.0
    with torch.inference_mode():
        _, scale = model(torch.from_numpy(h), torch.from_numpy(x))
    times = fc.NODES[None, :, None] * fc.DT
    upper = fc.FLOOR + np.array(fc.VEL_CAP) * times + 0.5 * np.array(fc.ACCEL_CAP) * (times ** 2)
    assert (scale.numpy() >= fc.FLOOR).all()
    assert (scale.numpy() <= upper + 1e-6).all()


def test_route_stitch_pair_zero_on_circle_and_exact_on_s_curve():
    class Circle:
        s = np.array([0., 16.])

        def from_frenet(self, distance):
            angle = distance / 20
            return np.column_stack((20 * np.sin(angle), 20 * (1 - np.cos(angle)), angle))

    class SCurve(Circle):
        def from_frenet(self, distance):
            poses = super().from_frenet(np.minimum(distance, 16 - distance))
            second = distance > 8
            poses[second, :2] = 2 * super().from_frenet(np.array([8.]))[0, :2] - poses[second, :2]
            return poses

    np.testing.assert_allclose(fc.route_stitch_pair(Circle(), 2, 10), 0, atol=1e-12)
    np.testing.assert_allclose(
        fc.route_stitch_pair(SCurve(), 0, 10), [0, 40 * (1 - np.cos(0.4))], atol=1e-12
    )
    assert fc.route_stitch_pair(SCurve(), 16, 10) == (0., 0.)


def test_preexisting_overlap_triggers_only_when_ego_deviates():
    prior = pose()[None].astype(np.float32)
    other = pose(3.9)[None]
    for shift, expected in ((0., False), (0.01, False), (0.03, True)):
        actual = pose(y=shift)[None]
        assert fc.conflict(prior, actual, other, SIZE, SIZE, 2., 0.25) == expected


def test_highd_causal_interaction_filter_blocks_unowned_npc_chain(monkeypatch):
    from types import SimpleNamespace

    from hierarchical_world_model.comparison import conformal_evaluation as pilot

    takeover = pilot.straight.takeover
    influence = torch.tensor([[[0, 1, 2, -1]]]).repeat(2, 1, 1)
    raw = torch.ones_like(influence, dtype=torch.float32)
    monkeypatch.setattr(pilot, "predictor", lambda _: None)
    monkeypatch.setattr(pilot.straight.plan, "interaction_scores", lambda *args: (raw, influence, raw * 3))
    monkeypatch.setattr(takeover.TakeoverController, "forward", lambda *args: None)
    controller = SimpleNamespace(owned=torch.tensor([[True, False], [False, True]]))
    with pilot.gate("highD", pilot.Config(5, 0.25, 2.0)):
        assert takeover.interaction_scores(None, None, None, None)[1].tolist() == [[[0, -1, -1, -1]]] * 2
        takeover.TakeoverController.forward(controller, SimpleNamespace(response_index=0))
        scores, sources, times = takeover.interaction_scores(None, None, None, None)
        assert sources.tolist() == [[[0, 1, -1, -1]], [[0, -1, 2, -1]]]
        assert torch.equal(scores, sources.ge(0).float())
        assert torch.equal(times, scores * 4 - 1)


def test_observed_suffix_only_and_cold_start():
    rng = np.random.default_rng(20260926)
    model = fc.Predictor().eval()
    states = rng.normal(size=(2, 50, 4))
    valid = np.ones((2, 50), bool)
    valid[:, 15] = False

    def through(k):
        return fc.predict(
            model,
            states[:, : k + 1],
            valid[:, : k + 1],
            np.zeros(2, int),
            40,
            np.tile(SIZE, (2, 1)),
        )

    before = through(20)
    states[:, 21:] = np.nan
    states[:, :16] = np.nan
    np.testing.assert_array_equal(before, through(20))
    assert before.shape == (2, 40, 6) and np.isfinite(before).all()
    assert before[:, :, 4:].min() >= 0.03
    assert sum(p.numel() for p in model.parameters()) < 100000
    assert isinstance(model, torch.nn.Module)


def test_finite_sample_and_horizon():
    assert np.isinf(fc.quantile(np.arange(98), 1))
    assert fc.quantile(np.arange(100), 5) == 95
    start = pose()[None]
    nodes = np.tile(start[:, None], (1, 8, 1))
    nodes[0, :, 0] = fc.NODES
    path = fc.interpolate(start, nodes, 50)
    np.testing.assert_allclose(path[0, :, 0], np.arange(1, 51))


def test_conflict_arrival_deterioration():
    a = np.stack([pose(-10), pose(-9), pose(-1)])
    now = np.stack([pose(-1), pose(-1), pose(-1)])
    other = now.copy()
    zones = [(pose(), pose(), 0.8)]
    assert not fc.arrival_conflict(a, a, other, SIZE, SIZE, zones, False)
    a[:, 0] = -10
    assert fc.arrival_conflict(now, a, other, SIZE, SIZE, zones, False)


def test_online_adapter_cannot_read_future_actions_or_realized_states(monkeypatch):
    from types import SimpleNamespace

    from hierarchical_world_model.comparison import conformal_evaluation as pilot

    class Observed:
        def __init__(self, values):
            self.values = values
            self.reads = 0

        def __getitem__(self, key):
            assert isinstance(key, slice) and key.start == 16 and key.stop == 26
            self.reads += 1
            return self.values[key]

    class World(SimpleNamespace):
        @property
        def commands(self):
            pytest.fail("The gate accessed the command tape")

    route = Route([[0.0, 0.0], [200.0, 0.0]], (1,), (200.0,))
    ref = np.zeros((2, 150, 6))
    ref[:, :, 0] = np.arange(150) * 0.4
    ref[1, :, 0] += 5
    ref[:, :, 4] = ref[:, :, 0]
    ref[:, :, 3] = 10.0
    values = ref.transpose(1, 0, 2).copy()
    values[:, :, 4] = 0.0
    world = World(
        frame=25,
        trace=Observed(values),
        present=Observed(np.ones((150, 2), bool)),
        scene=SimpleNamespace(paths=(route, route), graph=None),
        references=ref,
        size=np.tile(SIZE, (2, 1)),
        assets=SimpleNamespace(control=pilot.curved.lane.Control()),
        speed_limit=40.0,
        vehicles=[None, SimpleNamespace(path=route)],
    )
    model = fc.Predictor().eval()
    monkeypatch.setattr(pilot, "predictor", lambda _: model)
    monkeypatch.setattr(pilot.curved, "constrained_tracking", lambda *args: None)
    monkeypatch.setattr(pilot.curved.ring, "track_reference", lambda *args: (0.0, 0.0))
    monkeypatch.setattr(pilot.curved.pc, "gates", lambda *args: ())
    out = pilot.curved_decision(world, 1, values[25], pilot.Config(5, 0.25, 2.0))
    assert len(out) == 3 and all(isinstance(v, bool) for v in out)
    assert world.present.reads == world.trace.reads == 1
    assert world.conformal_prediction.shape == (1, 40, 6)


def test_predict_targets_matches_full_slice_and_online_gate_avoids_static_bank(monkeypatch):
    from pathlib import Path

    from hierarchical_world_model.comparison import conformal_evaluation as pilot

    rng = np.random.default_rng(20260926)
    model = fc.Predictor().eval()
    states = rng.normal(size=(4, 15, 4))
    states[..., 3] = np.abs(states[..., 3]) + 5.0
    valid = np.ones((4, 15), bool)
    groups = np.array([0, 0, 1, 1])
    sizes = np.tile(SIZE, (4, 1))
    full = fc.predict(model, states, valid, groups, 40, sizes)
    sub = fc.predict(model, states, valid, groups, 40, sizes, targets=np.array([0, 2]))
    np.testing.assert_allclose(sub, full[[0, 2]], atol=1e-6)

    monkeypatch.setattr(pilot, "predictor", lambda _: model)
    opened = []
    orig_load = np.load

    def spy_load(file, *args, **kwargs):
        if "paired_error_bank" in str(Path(file)):
            opened.append(str(file))
        return orig_load(file, *args, **kwargs)

    monkeypatch.setattr(np, "load", spy_load)
    for dom in ("highD", "exiD"):
        with pilot.gate(dom, pilot.Config(5, 0.25, 2.0)):
            pass
    assert opened == []


def test_pair_enumeration_accepts_zero_eligible_clients():
    from hierarchical_world_model.comparison.conformal_train import pairs

    poses = np.array([[0.0, 0.0], [80.0, 0.0], [81.0, 0.0]])
    groups = np.zeros(3, int)
    assert pairs(poses, groups, np.array([True, True, False])).shape == (0, 2)
    np.testing.assert_array_equal(pairs(poses, groups, np.ones(3, bool)), [[1, 2]])


def test_mixed_float32_float64_box_normal_decode_and_score():
    from hierarchical_world_model.comparison import conformal_train as ct

    for a64, b64 in (
        (pose(0.0, 0.0, 0.3, 0.3, (1.2, 0.25)), pose(7.0, 6.0, -0.4, -0.4, (0.5, 0.2))),
        (pose(0.0, 0.0, 0.1, 0.1, (0.5, 0.15)), pose(1.5, 0.4, -0.2, -0.2, (0.5, 0.15))),
    ):
        a32 = a64.astype(np.float32)
        u32 = SIZE.astype(np.float32)
        u64 = SIZE.astype(np.float64)
        np.testing.assert_allclose(
            fc.box_normal(a32, b64, u32, u64),
            fc.box_normal(a64, b64, u64, u64),
            atol=1e-5,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            fc.anisotropic_clearance(a32, b64, u32, u64),
            fc.anisotropic_clearance(a64, b64, u64, u64),
            atol=1e-5,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            fc.directional_ego(a32, b64, u32, u64),
            fc.directional_ego(a64, b64, u64, u64),
            atol=1e-5,
            rtol=1e-5,
        )
        assert fc.conflict(
            a32[None], a32[None], b64[None], u32, u64, 1.5, 0.15, True
        ) == fc.conflict(a64[None], a64[None], b64[None], u64, u64, 1.5, 0.15, True)

    origin32 = np.zeros((2, 1, 3), dtype=np.float32)
    delta32 = np.zeros((2, 8, 3), dtype=np.float32)
    delta32[0, :, 0] = np.arange(1, 9, dtype=np.float32)
    delta32[1, :, 0] = np.arange(1, 9, dtype=np.float32) + 0.5
    scale32 = np.full((2, 8, 2), 0.1, dtype=np.float32)
    pred = fc.decode(None, origin32, delta32, scale32)
    assert pred.dtype == np.float64

    future64 = pred[..., :3].copy()
    size64 = np.tile(SIZE, (2, 1))
    ab = np.array([[0, 1]], dtype=np.int64)
    radius64 = np.ones(2, dtype=np.float64)
    box64 = np.ones(2, dtype=np.float64)
    vals, adj = ct.score(pred, future64, size64, ab, radius64, box64)
    assert vals.shape == (2, 5) and adj.shape == (2,) and np.isfinite(vals).all()
