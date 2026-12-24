import numpy as np
import pandas as pd
import pytest

from ads.failure_search.risk_quota import capacity, risk_pools, select
from process_dataset.comparison.tail_extrapolation import evaluate_maximum, jobs
from tools.evt import GPDTailModel


def test_quota_rejects_unsupported_or_duplicate_inputs():
    pools = risk_pools([1, 2, 3], [1, 1, 1], [1, 2, 3], [0, 1, 2, 3], 10)
    assert capacity(pools) == 0
    with pytest.raises(ValueError, match="Insufficient"):
        select(pools, "1:1:1", 1)
    for roots, edges in [([1, 1], [0, 1, 2, 3]), ([1, 2], [0, 1, 1, 3])]:
        with pytest.raises(ValueError, match="distinct"):
            risk_pools(roots, [1, 1], [1, 2], edges, 10)


@pytest.mark.parametrize("shape", [-0.3, 0.0, 0.3])
def test_tail_inverse_and_extrapolation(shape):
    model = GPDTailModel(1.0, shape, 0.2, 0.1, np.array([1.0, 1.4]), {}, {}, [])
    p = np.geomspace(0.09, 1e-6, 40)
    z = np.array([model.return_level(1 / prob) for prob in p])
    assert (np.diff(z) > 0).all()
    np.testing.assert_allclose(model.survival(z), p, atol=1e-12)
    np.testing.assert_array_equal(z > 1.4, p < model.survival(1.4))
    if shape < 0:
        assert (z < model.u - model.beta / shape).all()


def test_extrapolation_recording_splits_and_failures():
    batches = list(jobs())
    assert len(batches) == 24
    for domain, protocol, fold, fit, valid in batches:
        assert set(fit.recording_id).isdisjoint(valid.recording_id)
        assert not fit.split.eq("test").any()
        assert valid.split.eq("test").eq(protocol == "frozen").all()
        with pytest.raises(ValueError, match="disjoint"):
            evaluate_maximum(domain, protocol, fold, fit, fit)
