"""Check the extra control against the original forced-handover cohort."""

import numpy as np
from PIL import Image

from hierarchical_world_model.comparison.plot_style_response import OUTPUT
from hierarchical_world_model.comparison.style_response import MODELS, REPLAY, measure


def test_matched_responses():
    states, speed, gaps, errors, lateral, social = measure()
    with np.load(REPLAY, allow_pickle=False) as saved:
        np.testing.assert_allclose(
            saved["fixed_theta"],
            [36.48573, 4.71439, 0.25388664, 0.300394, 5.8605456],
            rtol=1e-5,
        )
    assert len(speed) == 500 and len(gaps) == 423
    for frame, expected in [
        (speed, [0.545775, 0.611570, 0.460775]),
        (gaps, [0.050477, 0.055124, 0.045955]),
    ]:
        np.testing.assert_allclose(
            frame.sub(frame.recorded, axis=0).abs().mean()[list(MODELS)],
            expected,
            atol=1e-6,
        )
    np.testing.assert_allclose(
        [errors[k][:, 1:].mean() for k in MODELS],
        [1.001011, 1.081301, 0.872396],
        atol=1e-6,
    )
    np.testing.assert_array_equal(lateral.abs().gt(2.5).sum(), [78, 0, 0, 0])
    braking = [
        np.sum((x[:, 10:, 3] - x[:, :-10, 3] < -1.2).any(1)) for x in states.values()
    ]
    np.testing.assert_array_equal(braking, [0, 5, 7, 4])
    assert social.e_soc.eq(0).sum() == 45 and social.e_soc.eq(1).sum() == 412


def test_column_width():
    with Image.open(OUTPUT) as image:
        assert image.width == 2148
        np.testing.assert_allclose(image.info["dpi"], 300, atol=0.1)
