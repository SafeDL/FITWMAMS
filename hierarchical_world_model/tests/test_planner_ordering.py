"""Check orientation, ties and the plotted highD pair totals against Table VI."""

import numpy as np
import pytest
from PIL import Image
from scipy.stats import kendalltau

from hierarchical_world_model.comparison import plot_planner_ordering as figure


@pytest.fixture(scope="module")
def counts():
    return figure.verified_counts()


def test_base_recent_contrast_is_fixed_across_all_environments(counts):
    assert tuple(counts.columns) == figure.WORLDS
    assert counts.loc["Base"].tolist() == [85, 3, 45, 10]
    assert counts.loc["recent"].tolist() == [27, 12, 12, 10]
    delta = figure.contrasts(counts)
    assert delta.index.is_unique and len(delta) == 10
    assert delta.loc[figure.FOCUS].tolist() == [58, -9, 33, 0]


@pytest.mark.parametrize(
    "mode,reversed_pairs,kept_pairs,ties",
    [
        (figure.AUTO, 7, 2, 1),
        (figure.LITSIM_ZH, 2, 8, 0),
        (figure.FINAL_ZH, 5, 4, 1),
    ],
)
def test_all_ten_pairs_and_tie_adjusted_rank(
    counts, mode, reversed_pairs, kept_pairs, ties
):
    delta = figure.contrasts(counts)
    x, y = delta[figure.REPLAY_ZH], delta[mode]
    assert not x.eq(0).any()
    state = figure.ordering(x, y)
    assert (state == "Reversed").sum() == reversed_pairs
    assert (state == "Preserved").sum() == kept_pairs
    assert (state == "Tied").sum() == ties
    np.testing.assert_array_equal(figure.ordering(-x, -y), state)
    np.testing.assert_array_equal(figure.ordering(y, x), state)
    tau = (kept_pairs - reversed_pairs) / np.sqrt(10 * (10 - ties))
    assert tau == pytest.approx(
        kendalltau(counts[figure.REPLAY_ZH], counts[mode]).statistic
    )


def test_raster():
    with Image.open(figure.OUTPUT) as image:
        assert image.width == 2148
        np.testing.assert_allclose(image.info["dpi"], 300, atol=0.1)
