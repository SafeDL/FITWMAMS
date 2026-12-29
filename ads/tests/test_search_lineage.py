"""Verify actual ancestry, physical replay and the budget denominators in C1."""

import numpy as np
import pandas as pd
import pytest

from ads.comparison.highD import plot_search_lineage as plot
from ads.comparison.highD import search_lineage as study


def test_complete_path_and_branches():
    data = study.attempts()
    path, family = study.first_collision(data)
    assert path == [25, 148, 164, 291]
    assert family.index[~family.eligible].tolist() == [173]
    assert family.violation.eq(False).sum() == 12
    assert family.at[291, "Q"] and family.at[291, "new_failure"]
    np.testing.assert_array_equal(family.loc[path[1:], "parent_attempt"], path[:-1])
    np.testing.assert_allclose(
        family.loc[path, "risk"], [1.132159, 1.157288, 1.157756, 1.050217], atol=1e-6
    )
    assert family.at[291, "f_at"] == 95672 and family.at[291, "q_at"] == 96083
    assert family.loc[path, "score"].is_monotonic_increasing


def test_road_positions_and_contact():
    data = study.attempts()
    table = pd.read_csv(study.TRACKS)
    cases = study.measure(table, data)
    for i in (25, 148, 164):
        assert cases[i]["time"][-1] == 5.96
        assert cases[i]["gap"].min() > 0.3
        assert cases[i]["pose"][0][:, 1].min() > -2
    assert not np.array_equal(cases[25]["size"][0], cases[148]["size"][0])
    assert set(cases[291]["pose"]) - set(cases[164]["pose"]) == {3}
    assert cases[291]["time"][-1] == 5.36
    assert cases[291]["pose"][0][-1, 1] < -2
    np.testing.assert_array_equal(np.flatnonzero(cases[291]["gap"] < 1e-5), [134])
    with pytest.raises(AssertionError):
        study.measure(table.iloc[:-1], data)


def test_run_windows_count_raw_violations_before_deduplication():
    data = study.attempts()
    windows = plot.budget_windows(data)
    assert [len(part) for part in windows] == [392, 317, 365]
    assert [part.F.sum() for part in windows] == [122, 146, 134]
    assert [part.new_failure.sum() for part in windows] == [103, 124, 108]
    assert data.new_failure.sum() == 335
    assert pd.concat(windows).index.equals(data.index[data.eligible])
    assert len(data) - data.eligible.sum() == 95
