"""Verify the Table VII cohort, mutually exclusive endpoints and spatial weighting."""

import numpy as np
import pytest

from ads.comparison import search_diversity as study


def test_all_groups_match_the_frozen_run():
    rows, modes, shares = study.read()
    assert len(rows) == 20 and rows.F.sum() == 5022
    assert rows[rows.domain.eq("highD")].F.sum() == 2075
    np.testing.assert_array_equal(modes.sum(axis=1), rows.F)
    np.testing.assert_allclose(shares.sum(axis=1), 100)
    np.testing.assert_array_equal((shares > 0).sum(axis=1), rows.covered_cells_12)
    assert modes[modes.both.gt(0)].both.to_dict() == {
        ("carl", "cem"): 1,
        ("inD", "tail_prior"): 1,
    }
    assert modes.loc[("carl", "adaptive_default")].tolist() == [159, 176, 0]
    assert modes.loc["diffusion_planner", "offroad_only"].sum() == 0


def test_equal_failure_mass_including_out_of_view_neighbors():
    a = np.zeros((31, 1, 2))
    b = np.zeros((31, 3, 2))
    b[:, :, 0] = [170, 35, 35]
    b[:, :, 1] = [0, 4, 4]
    hist, outside = study.trajectory_mass([a, b])
    assert outside == pytest.approx(1 / 6)
    assert hist[300, 200] == pytest.approx(0.5)
    assert hist[370, 280] == pytest.approx(1 / 3)
    assert study.density(hist).sum() * study.AREA == pytest.approx(100 * 5 / 6)


def test_heatmap_uses_earliest_distinct_failures_including_censored_witness():
    rows, modes, shares = study.read()
    key = ("carl", "cem")
    data, _, _, _ = study.cases(*key, rows.loc[key])
    assert data.censored_stage.eq("witness").sum() == 1
    group = study.partition(data)[study.MODES]
    np.testing.assert_array_equal(group.sum(), modes.loc[key])
    np.testing.assert_allclose(
        group.sum(axis=1) * 100 / len(data), shares[rows.index.get_loc(key)]
    )


def test_coverage_uses_whole_interactions_and_stops_before_contact():
    key = ("carl", "adaptive_default")
    paths, selected, field = study.path_set(key, study.summary().loc[key])
    assert (len(paths), len(selected)) == (335, 95)
    assert field.shape == (600, 400)
    example = study.example(selected)
    assert list(example) == [291, 309, 362]
    assert [i in selected for i in example] == [True, False, True]
    assert 0 < example[309]["separation"] < 0.001
    assert example[362]["separation"] > 1
    for i, case in example.items():
        np.testing.assert_array_equal(case["pose"][:-1, 0, :2], paths[i])
        lane = round(case["pose"][-1, case["peer"], 1] / 4)
        assert lane == (0 if i == 362 else -1)


def test_ring_uses_world_positions_and_own_coverage_order():
    key = ("rounD", "adaptive_default")
    paths, selected, field = study.path_set(key, study.summary().loc[key])
    assert (len(paths), len(selected)) == (349, 201)
    assert field is None
    assert selected <= set(paths)
    points = np.vstack(list(paths.values()))
    assert (points[:, 0] > 0).all() and (points[:, 1] < 0).all()


def test_site_maps_keep_all_failures_and_separate_roadworks():
    import pandas as pd

    from ads.comparison import plot_search_diversity as plot

    rows = study.summary()
    data, panels = study.site_data(rows)
    pd.testing.assert_frame_equal(data, pd.read_csv(study.SITES))
    assert len(data) == len(panels) == 48
    assert data.groupby("domain").F.sum().to_dict() == {"exiD": 833, "inD": 1094}
    assert data.single_frame.sum() == 13
    site1 = data[data.domain.eq("inD") & data.site_id.eq(1)]
    assert site1.groupby("variant").F.sum().to_dict() == {
        "standard": 169,
        "construction": 238,
    }
    for domain, topo in data.groupby(["domain", "topology"]).groups:
        graph = plot.road_graph(domain, topology=topo)
        points = np.vstack(
            [
                path
                for method in study.METHODS
                for path in panels[domain, topo, method][0].values()
            ]
        )
        center, rotation, size = plot.site_view(domain, graph, points)
        projected = (points - center) @ rotation
        assert (abs(projected) < np.array(size) / 2).all()
        np.testing.assert_allclose(projected @ rotation.T + center, points, atol=1e-10)
    for key, total in [
        (("exiD", 4, "cem"), (76, 244)),
        (("inD", 2, "adaptive_default"), (78, 128)),
    ]:
        tracks, selected = panels[key]
        assert (len(selected), len(tracks)) == total and selected <= set(tracks)
