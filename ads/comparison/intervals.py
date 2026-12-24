"""Descriptive cluster bootstrap for locked cohorts, with shared weights across arms."""

import numpy as np
import pandas as pd

from ads.comparison.protocol import seed


def interval(x):
    finite = np.asarray(x)[np.isfinite(x)]
    return np.quantile(finite, [0.025, 0.975]) if finite.size else (np.nan, np.nan)


def ratio(x, y):
    return np.divide(
        x,
        y,
        out=np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), np.nan),
        where=np.asarray(y) > 0,
    )


class Clusters:
    def __init__(self, groups, *key):
        self.ids = pd.Index(sorted(set(groups)))
        n = len(self.ids)
        rng = np.random.default_rng(seed("cluster", *key))
        self.weights = rng.multinomial(n, np.full(n, 1.0 / n), size=2000)

    def means(self, frame, group, names):
        x = frame.groupby(group)[list(names)]
        totals = x.sum().reindex(self.ids, fill_value=0)
        counts = x.count().reindex(self.ids, fill_value=0)
        assert totals.index.is_unique and frame[group].isin(self.ids).all()
        return pd.DataFrame(
            ratio(
                self.weights @ totals.to_numpy(float),
                self.weights @ counts.to_numpy(float),
            ),
            columns=names,
        )


def paired(values, *key):
    """Resample complete independent roots. Compress identical categorical rows."""
    v = np.asarray(values, dtype=float).reshape(len(values), -1)
    assert np.isfinite(v).all()
    data, counts = np.unique(v, axis=0, return_counts=True)
    rng = np.random.default_rng(seed("paired", *key))
    weights = rng.multinomial(len(v), counts / len(v), size=2000)
    return np.quantile(weights @ data / len(v), [0.025, 0.975], axis=0)
