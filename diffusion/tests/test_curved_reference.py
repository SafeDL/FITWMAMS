import numpy as np
import pandas as pd
import pytest

from diffusion.src.curved_reference import KNOTS, monotone_progress
from diffusion.src.curved_reference_evidence import (
    ARMS, IDENTITY, MEAN, SINGLE, ZERO, sample_metrics, select_decoder, validate_pairs,
)


@pytest.mark.parametrize("first,last", [(0, 149), (9, 121)])
def test_ind_low_speed_decode_preserves_progress_anchors(first, last):
    frames = np.arange(first, last + 1)
    samples = 12 + .9 * np.sin(frames / 2)
    knots = first + KNOTS * (last - first) / 149
    anchors = np.array([12., 12., 12.05, 12.10])
    projected = monotone_progress(samples, first, last, anchors)
    np.testing.assert_array_equal(projected[[0, -1]], anchors[[0, -1]])
    assert np.all(np.diff(projected) >= 0)
    for f0, f1, s0, s1 in zip(knots[:-1], knots[1:], anchors[:-1], anchors[1:], strict=True):
        span = projected[(frames >= f0) & (frames <= f1)]
        assert np.all((span >= s0) & (span <= s1))


def test_multidraw_distance_and_minade_exclude_ego_and_unobserved_frames():
    truth = np.zeros((2, 3, 6))
    samples = np.full((3, *truth.shape), 100.)
    valid = np.array([[False, True, True]])
    for i, distance in enumerate([2., 1., 3.]):
        samples[i, 1, 1:, :2] = (distance, 0.)
    metrics = sample_metrics(samples, truth, valid)
    assert metrics == {"min_ade_k_m": 1., "pairwise_distance_m": pytest.approx(4 / 3)}


def test_multidraw_requires_paired_identity_and_observed_support():
    table = pd.DataFrame([dict(zip(IDENTITY, (recording, 1, 2, 3), strict=True), arm=arm,
                               observed_npc_frames=50, npcs=2)
                          for recording in (0, 1) for arm in ARMS])
    validate_pairs(table)
    with pytest.raises(ValueError, match="same unique windows"):
        validate_pairs(table.iloc[:-1])
    table.loc[0, "observed_npc_frames"] = 49
    with pytest.raises(ValueError, match="share observed activity"):
        validate_pairs(table)


def test_val_selects_tracking_eligible_decoder_with_two_improving_centers():
    rows = [("pchip", 0., False, .2, .1, .9),
            (MEAN, .25, False, .19, .1, .89),
            (ZERO, .25, False, .18, .1, .91),
            (SINGLE, .25, False, .17, .11, .88),
            (MEAN, .50, True, .19, .11, .93),
            (ZERO, .50, True, .16, .1, .92),
            (SINGLE, .50, True, .17, .1, .94)]
    data = pd.DataFrame(rows, columns=["arm", "scale", "map_fallback", "ade_m", "fde_m", "tracking_window_on_road"])
    selected = select_decoder(data)
    assert (selected.arm, selected.scale, selected.map_fallback) == (ZERO, .25, False)


def test_comparison_uses_trajectory_mean_and_single_draw_for_all_four_domains(tmp_path, monkeypatch):
    from diffusion.src import plot_reference_diagnostics as plot

    data = pd.DataFrame({"recording_id": [0, 1], "weight": [1, 3], "draws": [8, 8],
                         "pchip": [.2, .4], MEAN: [.1, .3], ZERO: [.1, .2],
                         SINGLE: [.3, .5], "residual_sample_mean": [.5, .6],
                         "min_ade_k_m": [.09, .18], "pairwise_distance_m": [.12, .15],
                         "deployed_mean_ade_m": [.11, .29]})
    (tmp_path / "highD").mkdir()
    data.to_csv(tmp_path / "highD/reference_multidraw_pairs.csv", index=False)
    monkeypatch.setattr(plot, "ROOT", tmp_path)
    monkeypatch.setattr(plot, "reference_pairs", lambda dataset: data)
    monkeypatch.setattr(plot, "deployment_fields", lambda dataset: {})
    values = plot.paired_results()
    assert tuple(values.dataset) == plot.DATASETS
    np.testing.assert_allclose(values[f"{MEAN}_difference_m"], -.1)
    np.testing.assert_allclose(values[f"{SINGLE}_difference_m"], .1)
    np.testing.assert_allclose(values[f"{MEAN}_lower_ade_fraction"], 1.)
    np.testing.assert_allclose(values[f"{SINGLE}_lower_ade_fraction"], 0.)
    np.testing.assert_allclose(values[f"{MEAN}_upper_95_m"], -.1)
