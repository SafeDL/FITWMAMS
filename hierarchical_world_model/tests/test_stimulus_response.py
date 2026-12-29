"""Verify the physical dose order, denominators and endpoints in the response panels."""

import numpy as np
import pytest
from PIL import Image

from hierarchical_world_model.comparison import plot_stimulus_response as figure


@pytest.fixture(scope="module")
def data():
    return figure.verified_data()


@pytest.mark.parametrize(
    "stim,counts,peak,clearance",
    [
        (
            "brake",
            [8, 7, 7, 8, 13],
            [1, 0.7898, 0.6138, 0.7267, 1.1204],
            [5.0734, 7.9100],
        ),
        (
            "lateral_cutin",
            [8, 18, 23, 26, 27],
            [1, 1.0664, 1.1999, 1.4289, 1.5932],
            [5.0734, 4.8620],
        ),
    ],
)
def test_original_cohort_and_physical_units(data, stim, counts, peak, clearance):
    x, y = figure.series(data, "highD", stim, figure.FINAL_ZH, "handover_rate_hop1")
    np.testing.assert_allclose(x, np.linspace(0, 6 if stim == "brake" else 1.6, 5))
    np.testing.assert_allclose(y / 100 * 64, counts)
    for metric, expected in [
        ("mean_max_decel_mps2", peak),
        ("min_clearance_m", clearance),
    ]:
        _, v = figure.series(data, "highD", stim, figure.FINAL_ZH, metric)
        np.testing.assert_allclose(
            v if len(expected) == 5 else v[[0, -1]], expected, atol=5.1e-5
        )


def test_contact_proxy_is_not_total_collision_rate(data):
    for stim, counts in [
        ("brake", [26, 24, 22, 20, 21]),
        ("lateral_cutin", [26, 27, 26, 26, 26]),
    ]:
        for key in [figure.FINAL_ZH, figure.LITSIM_ZH]:
            _, y = figure.series(data, "highD", stim, key, "ghost_collision_rate")
            assert not y.any()
        _, proxy = figure.series(
            data, "rounD", stim, figure.FINAL_ZH, "ghost_collision_rate"
        )
        np.testing.assert_allclose(proxy / 100 * 64, counts)


def test_raster():
    with Image.open(figure.OUTPUT) as image:
        assert image.width == 2148
        np.testing.assert_allclose(image.info["dpi"], 300, atol=0.1)
