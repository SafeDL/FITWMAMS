"""Checks against the archived state tables, independent of ignored GIF files."""

import re

import numpy as np
import pytest

from ads.comparison import publication_replays as pub
from ads.comparison.paired_replays import road_graph
from ads.comparison.replay_map import dashes, features, location, roadside
from ads.comparison.replay_scene import camera


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    return list(pub.cases(tmp_path_factory.mktemp("replays")))


def test_publication_paths_are_distinct_and_omit_instance_ids(batch):
    assert len(batch) == len({c.output for c in batch}) == 59
    assert sum(c.frames for c in batch) == 8130
    for case in batch:
        assert case.output.parent == pub.FIG / case.path.parent.parent / "publication"
        assert case.output != pub.FIG / case.path
        assert not re.search(r"_[0-9a-f]{12,}$", case.output.stem)


def test_shared_camera_preserves_distances_and_complete_ego_footprints(batch):
    for case in batch:
        cols = len(case.tracks) if case.domain in {"inD", "rounD"} else 1
        width = (pub.WIDTH - 2 * pub.MARGIN - (cols - 1) * pub.GUTTER) // cols
        size = np.array([width, pub.HEIGHTS[case.domain]])
        matrix, angle, centers, scale = camera(case.domain, case.metadata, case.tracks, size)
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(2), atol=1e-12)
        if case.domain in {"inD", "rounD"}:
            np.testing.assert_array_equal(centers, np.broadcast_to(centers[0], centers.shape))
        for track in case.tracks:
            xy = track[:, 0, :2] @ matrix - centers[: len(track)]
            yaw = track[:, 0, 2] - angle
            cs, sn = np.abs(np.cos(yaw)), np.abs(np.sin(yaw))
            length, width = track[:, 0, 3:5].T / 2
            extent = np.column_stack([cs * length + sn * width, sn * length + cs * width])
            assert ((np.abs(xy) + extent) * scale < size / 2).all(), case.path


def test_three_way_contact_freezes_only_the_terminated_arms(batch):
    case = next(c for c in batch if c.path.stem == "tail_eliminated_collision")
    snapshots = [track.copy() for track in case.tracks]
    layout = pub.Layout(case)
    try:
        layout.update(116)
        assert all(not status.get_text() for status, *_ in layout.metrics)
        layout.update(149)
        for i in (0, 1):
            assert layout.panel(i, 149).tobytes() == layout.scene.frame(i, 117).tobytes()
            assert "4.68 s" in layout.metrics[i][0].get_text()
        assert not layout.metrics[2][0].get_text()
        assert layout.panel(2, 149).tobytes() != layout.panel(2, 117).tobytes()
        assert not layout.fig.legends and all(axis.get_legend() is None for axis in layout.axes)
        assert all("ID" not in label.get_text() for label in layout.fig.texts)
        for before, after in zip(snapshots, case.tracks, strict=True):
            np.testing.assert_array_equal(before, after)
    finally:
        layout.plt.close(layout.fig)


def test_handback_annotation_has_exact_recorded_boundaries(batch):
    case = next(c for c in batch if c.handback)
    assert pub.event(case, 1, 79)[0] == ""
    assert pub.event(case, 1, 80)[0] == pub.event(case, 1, 82)[0] == "Teacher control"
    assert pub.event(case, 1, 83)[0] == "Control returned at 3.32 s"
    assert pub.event(case, 0, 120)[0] == "Contact at 4.80 s"


def test_dashes_do_not_restart_at_each_map_vertex():
    points = np.array([[0, 0], [1, 0], [1, 0], [1, 5]])
    segments = list(dashes(points, 2, 2))
    np.testing.assert_allclose(segments, [[[0, 0], [1, 0]], [[1, 0], [1, 1]], [[1, 3], [1, 5]]])


def test_pedestrian_right_of_way_does_not_imply_zebra_paint(batch):
    junctions = {case.metadata[0]: case for case in batch if case.domain == "inD"}
    markings = {}
    for site, case in junctions.items():
        layers, lines, zebra = features(*location(case.domain, case.metadata))
        assert "walkway" in layers
        assert all(kind != "virtual" for _, kind, _ in lines)
        markings[site] = len(zebra)
    assert markings == {1: 0, 2: 1, 3: 0, 4: 0}


def test_bendplatz_omits_only_the_disputed_turn_arrow(batch):
    cases = [case for case in batch if case.domain == "inD" and case.metadata[0] == 1]
    assert len(cases) == 2
    for case in cases:
        _, lines, _ = features(*location(case.domain, case.metadata))
        arrows = sorted(style for _, kind, style in lines if kind == "arrow")
        assert arrows == ["left"] * 3 + ["straight_right"] * 4


def test_ramp_uses_aligned_companion_map_and_preserves_simulated_road(batch):
    case = next(c for c in batch if c.path.stem == "tail_eliminated")
    key = location(case.domain, case.metadata)
    layers, _, _ = features(*key)
    rails, gores, _ = roadside(*key)
    road = road_graph(case.domain, case.metadata).drivable
    assert layers["emergency_lane"].area > 0
    assert rails and gores
    assert any(0 < area.intersection(road).area < area.area for area, _ in gores)
    assert min(rail.distance(road) for rail in rails) < 5
    before = road.wkb
    layout = pub.Layout(case)
    try:
        layout.frame(30)
        assert road.wkb == before
    finally:
        layout.plt.close(layout.fig)
