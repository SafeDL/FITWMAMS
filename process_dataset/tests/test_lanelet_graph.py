from collections import Counter
from dataclasses import replace
import json

import numpy as np
import shapely

from process_dataset.src.lanelet_graph import Route, load_graph, recording_map
from process_dataset.src.recording_split import freeze
from tools.artifact_paths import PROJECT_ROOT


def test_parallel_straight_frenet_has_exact_endpoint_extension():
    route = Route(np.array([[10., 5.], [20., 5.], [30., 5.]]), (1,), (20.,))
    coordinates = np.array([[-4., 2., .15], [6., -1., -.10], [23., 1., -.2]])
    poses = route.from_frenet(*coordinates.T)
    np.testing.assert_allclose(poses[:, :2], coordinates[:, :2] + [10., 5.])
    np.testing.assert_allclose(route.to_frenet(poses), coordinates)


def test_inD_construction_switch_and_map_priority_rules():
    normal = recording_map("inD", 1, 10)
    construction = recording_map("inD", 1, 11)
    assert construction == recording_map("inD", 1, 17)
    assert normal == recording_map("inD", 1, 7)
    assert normal.path != construction.path
    specs = [normal, construction, recording_map("inD", 2, 19), recording_map("inD", 3, 30),
             recording_map("inD", 4, 4)]
    graphs = [load_graph(spec) for spec in specs]
    assert [len(graph.priorities) for graph in graphs] == [8, 8, 10, 5, 3]
    assert all(graph.priority_pairs for graph in graphs)
    assert "bus_lane" in graphs[-1].excluded.values()


def test_exiD_shoulder_excluded_from_vehicle_corridor():
    graph = load_graph(recording_map("exiD", 0, 5))
    assert "emergency_lane" in graph.excluded.values()
    assert set(graph.lanes).isdisjoint(graph.excluded)
    assert any(lane.role == "onramp" for lane in graph.lanes.values())
    a, b = next(iter(graph.graph.edges))
    path = graph.route((a, b))
    assert path.s[-1] > graph.lanes[a].path.s[-1]
    assert graph.on_road(path.from_frenet(path.s[-1] / 2), [4., 1.5])


def test_revised_bendplatz_seams_keep_outer_edges_and_islands():
    spec = recording_map("inD", 1, 11)
    original = load_graph(spec)
    revised = load_graph(replace(spec, revised_geometry=True))
    assert len(revised.filled_seams) == 3
    np.testing.assert_allclose(sorted(hole.area for hole in revised.filled_seams), [.61517, 1.02486, 1.48096], atol=1e-5)
    assert revised.drivable.envelope.equals(original.drivable.envelope)
    assert shapely.symmetric_difference(revised.drivable, original.drivable).equals(shapely.union_all(revised.filled_seams))
    assert revised.excluded == original.excluded


def test_recording_splits_keep_exact_evt_test(tmp_path):
    for dataset, counts in {"exiD": (64, 14, 15), "inD": (21, 6, 6)}.items():
        source = PROJECT_ROOT / "results/evt" / dataset / "recording_protocol.json"
        expected = json.loads(source.read_text())["recordings"]
        result = freeze(dataset, tmp_path / f"{dataset}.json")
        rows = result["recordings"]
        assert set(rows) == set(expected)
        assert {key for key, row in rows.items() if row["split"] == "test"} == {
            key for key, row in expected.items() if row["split"] == "test"}
        assert Counter(row["split"] for row in rows.values()) == dict(zip(("train", "val", "test"), counts))
