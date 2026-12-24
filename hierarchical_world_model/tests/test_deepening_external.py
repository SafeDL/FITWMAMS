"""Causality, zero-IDM, and bounded-action contracts for M2-C external NPC baselines."""

import ast
import inspect
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from hierarchical_world_model.comparison import deepening_convergence as dc
from hierarchical_world_model.comparison import deepening_external as ext_study
from hierarchical_world_model.comparison import deepening_final as fin
from hierarchical_world_model.comparison import style_train as st
from hierarchical_world_model.src import deepening_external_npc as ext
from hierarchical_world_model.src.scene_geometry import SceneGeometry
from hierarchical_world_model.src.takeover import AlwaysAutonomous, TakeoverController
from hierarchical_world_model.tests.traffic_context import THETA, context


def test_no_driver_model_or_future_knots_in_external_npc():
    source = inspect.getsource(ext)
    for token in ("torch_idm", ".follow(", "mobil"):
        assert token not in source.lower()
    # Include attribute and dictionary reads, without matching prose in docstrings.
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.Attribute):
            name = node.attr
        elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
              and node.value.isidentifier()):
            name = node.value
        else:
            continue
        assert "k" not in name.lower().split("_")
        for token in ("knot", "trajectory_constraint", "future_node"):
            assert token not in name.lower()


def _highd_case():
    geometry = SceneGeometry.straight_template(
        lane_centers_y=np.array([1.5, 5.5, 9.5]), lane_widths=4.0
    )
    log = np.zeros((150, 2, 4))
    log[:, :, 0] = np.arange(150)[:, None] * 0.8 + [15.0, 0.0]
    log[:, :, 1] = 5.75
    log[:, :, 3] = [16.0, 20.0]
    log[:, 1, 2] = 0.08
    log[50:, 1, 1] += np.linspace(0.04, 4.0, 100)
    valid = np.ones(log.shape[:2], dtype=bool)
    size = np.array([[4.5, 1.8], [5.0, 2.0]])
    return log, valid, size, geometry


def _highd_labels(log, valid, size, geometry):
    # Mirror the frozen target-lane labels for this lane-changing example.
    center = geometry.center_y(geometry.nearest_lane(log[149, 1, :2]))
    low, high = geometry.lateral_bounds
    half = size[1, 1] / 2
    *_, labels = st.example(
        log, valid, size, None, 1, 30.0, center, low + half - center,
        high - half - center, "highD",
    )
    return torch.from_numpy(labels[0])


def test_highd_road_context_unchanged_when_future_lane_is_reversed():
    log, valid, size, geometry = _highd_case()
    changed = log.copy()
    changed[50:, 1, 1] -= np.linspace(0.08, 8.0, 100)
    changed[50:, 1, 2:] = [-0.25, 9.0]
    contexts = []
    labels = []
    for sequence in (log, changed):
        first = _highd_labels(sequence, valid, size, geometry)
        labels.append(first)
        with pytest.raises(ValueError):
            ext.road_context_from_labels(first, "highD")
        offset = ext_study._highd_offset(sequence, 1, geometry)
        contexts.append(
            ext.road_context_from_labels(first, "highD", offset_override=offset)
        )
    assert labels[0][12] != labels[1][12]
    assert contexts[0].shape == (10,)
    np.testing.assert_allclose(
        contexts[0][6:].numpy(), [0.125, -5.25 / 4, 4.75 / 4, np.sin(0.08)], atol=1e-7
    )
    assert (contexts[1] - contexts[0]).abs().max().item() == 0.0


@pytest.mark.parametrize("domain", ("highD", "exiD", "rounD", "inD"))
def test_training_and_online_road_context_match(domain):
    if domain == "highD":
        log, valid, size, geometry = _highd_case()
        slot, scene, path, delay = 1, None, None, np.inf
        first = _highd_labels(log, valid, size, geometry)
        offset = ext_study._highd_offset(log, slot, geometry)
    else:
        # Capture the real training scene paired with the frozen example's labels.
        record = st.source.partition(domain)["train"][0]
        with patch.object(st, "example", wraps=st.example) as example:
            for _, sample in st.windows(domain, [record]):
                log, valid, size, scene, slot, *_ = example.call_args.args
                if slot > 0:
                    first = torch.from_numpy(sample[-1][0])
                    break
            else:
                pytest.fail(f"No training NPC in {domain} recording {record}")
        geometry, offset = None, None
        path = scene.paths[slot]
        delay = st.proposal(scene, slot, log[49], valid[49], domain)[1]
    offline = ext.road_context_from_labels(first, domain, offset_override=offset)
    online = ext._build_online_context(
        domain, log[49], valid[49], size, slot, path, delay, geometry=geometry, scene=scene
    )
    assert online.shape == offline.shape == (10,)
    assert np.max(np.abs(online - offline.numpy())) < 1e-5


def test_benchmark_reference_cache_is_read_only_for_external_checks(tmp_path, monkeypatch):
    log, valid, size, geometry = _highd_case()
    roster = pd.DataFrame([{"index_id": 7, "slot": 1}])
    monkeypatch.setattr(ext_study, "folder", lambda domain: tmp_path)
    with patch.object(ext_study.pilot, "case", return_value=(log, valid, size, geometry)) as case:
        with pytest.raises(FileNotFoundError):
            ext_study.benchmark_reference("highD", roster, require_cached=True)
        case.assert_not_called()
        features = ext_study.benchmark_reference("highD", roster)
        assert features.shape == (100, 5)
        np.testing.assert_array_equal(features[:, 0], log[50:, 1, 3])
        cached = ext_study.benchmark_reference("highD", roster, require_cached=True)
        np.testing.assert_array_equal(features, cached)
        case.assert_called_once_with("highD", "test", 7)


def test_bc_and_diffusion_action_bounds_and_determinism():
    torch.manual_seed(20260926)
    h = torch.randn(4, 10, 11)
    s = torch.zeros(4, 4)
    c = torch.randn(4, 10)

    bc = ext.BCNPC().eval()
    act_bc = bc.act(h, s, c)
    assert act_bc.shape == (4, 2)
    assert torch.isfinite(act_bc).all()
    assert (act_bc[:, 0] >= ext.ACCEL_MIN).all() and (act_bc[:, 0] <= ext.ACCEL_MAX).all()
    assert (act_bc[:, 1].abs() <= ext.DY_MAX).all()

    diff = ext.DiffusionNPC().eval()
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    assert ext.DDIM_STEPS == 8 and ext.REPLAN_TICKS == 10
    a1 = diff.sample_ddim(h, s, c, generator=g1)
    a2 = diff.sample_ddim(h, s, c, generator=g2)
    assert a1.shape == (4, ext.CHUNK_STEPS, 2)
    assert torch.equal(a1, a2)
    assert torch.isfinite(a1).all()
    assert (a1[..., 0] >= ext.ACCEL_MIN).all() and (a1[..., 0] <= ext.ACCEL_MAX).all()
    assert (a1[..., 1].abs() <= ext.DY_MAX).all()


def test_highd_executes_learned_actions_without_native_driver():
    controller = AlwaysAutonomous(THETA)
    model = ext.BCNPC().eval()
    scene = context()
    with (
        patch.object(TakeoverController, "driver_acceleration", side_effect=AssertionError),
        patch.object(TakeoverController, "_autonomous_lane_response", side_effect=AssertionError),
        patch.object(model, "act", return_value=torch.tensor([[2.0, 0.0]])) as act,
        ext.execute_external("highD", "bc", lambda _: model),
    ):
        result = controller(scene)
    assert result.active.all() and act.call_count == result.active.numel()
    assert act.call_args.args[2].shape == (1, 10)
    assert (result.actions[..., 0] == 2.0).all()
    assert (result.delta_ax == 2.0).all()
    assert result.rule_action_ax is None


def test_stratified_validation_is_fixed_and_does_not_sample_training_rng():
    actions = torch.zeros(8, ext.CHUNK_STEPS, 2)
    rng = torch.get_rng_state()
    times, noise = ext_study._validation_grid(actions)
    again, same_noise = ext_study._validation_grid(actions)
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(noise, same_noise)
    assert torch.equal(torch.stack(times), torch.stack(again))
    assert len(times) == 4
    for i, t in enumerate(times):
        assert (t >= i * ext.DIFF_STEPS // 4).all()
        assert (t < (i + 1) * ext.DIFF_STEPS // 4).all()


def test_diffusion_training_loss_finite():
    diff = ext.DiffusionNPC()
    h = torch.randn(8, 10, 11)
    s = torch.zeros(8, 4)
    c = torch.randn(8, 10)
    x0 = torch.randn(8, ext.CHUNK_STEPS, 2).clamp(-1, 1)
    loss = diff.training_loss(x0, h, s, c)
    assert torch.isfinite(loss) and loss.item() > 0


def test_action_roundtrip_and_highd_zero_delay():
    labels = torch.zeros(2, 20, 21)
    labels[..., 16] = 10.0
    labels[..., 4] = 10.4
    labels[..., 12] = 0.0
    labels[..., 20] = 0.1
    labels[..., 8] = 5.0
    act = ext.action_from_labels(labels)
    np.testing.assert_allclose(act[0, 0].numpy(), [2.0, 0.1], atol=1e-5)
    back = ext.denormalize_action(ext.normalize_action(act))
    torch.testing.assert_close(back, act, atol=1e-5, rtol=1e-5)
    ctx_high = ext.road_context_from_labels(
        labels[:, 0], "highD", offset_override=torch.zeros(2)
    )
    ctx_round = ext.road_context_from_labels(labels[:, 0], "rounD")
    assert ctx_high[0, 5].item() == 0.0 and ctx_round[0, 5].item() == pytest.approx(0.5)


def test_summarize_m2c_domain_allows_nan_esoc_for_external_baselines():
    rows = []
    variants = (dc.RULE, fin.FINAL_LABEL, ext_study.BC_LABEL, ext_study.DIFF_LABEL)
    for vi, v in enumerate(variants):
        is_ext = v in (ext_study.BC_LABEL, ext_study.DIFF_LABEL)
        for w in range(500):
            rows.append(
                dict(
                    variant=v,
                    window=w,
                    record=w % 10,
                    e_soc=np.nan if (is_ext or v == dc.RULE) else 0.5,
                    ade_2s=0.5 + 0.1 * vi,
                    fde_2s=0.9 + 0.1 * vi,
                    ade_4s=1.0 + 0.2 * vi,
                    fde_4s=1.8 + 0.2 * vi,
                    yield_order_acc=1.0 if (w % 2 == 0) else np.nan,
                    noncontact_jerk_long=0.5,
                    noncontact_jerk_lat=0.1,
                    speed=10.0 + 0.1 * vi,
                    human_speed=10.0,
                    headway=2.0 + 0.1 * vi,
                    human_headway=2.0,
                    collision_rate=0.01 * vi,
                    offroad_rate=0.02 * vi,
                    runtime_ms_per_window=1.0,
                    c0=0.0,
                    da=0.3 + 0.05 * vi,
                    peak=0.8 + 0.05 * vi,
                    turn=0.02,
                    equal=1.0,
                )
            )
    merged = pd.DataFrame(rows)
    out = ext_study._summarize_m2c_domain("highD", merged)
    assert len(out) == 4
    assert {r["variant"] for r in out} == set(variants)
    by_v = {r["variant"]: r for r in out}
    assert by_v[ext_study.BC_LABEL]["delta_ade_4s_vs_final"] == pytest.approx(0.2)
    assert by_v[ext_study.DIFF_LABEL]["delta_ade_4s_vs_rule"] == pytest.approx(0.6)
    assert by_v[ext_study.BC_LABEL]["max_c0_jump_m"] == 0.0
    assert by_v[ext_study.BC_LABEL]["yield_cases"] == 250
