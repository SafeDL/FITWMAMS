"""Direction-preserving Lanelet2 carriageways for exiD motorways."""

from functools import lru_cache

import networkx as nx
import numpy as np

from process_dataset.shared.geometry import read_lanelet2
from tools.artifact_paths import PROJECT_ROOT


@lru_cache(maxsize=7)
def carriageways(site):
    """Connected, direction-preserving Lanelet2 carriageways for motorway pairs."""
    (path,) = (PROJECT_ROOT / "natural_dataset/exiD/maps/lanelet2").glob(f"*/location{site}.osm")
    nodes, ways, relations = read_lanelet2(path, origin=(0., 0.))
    lanes = {}
    for relation in relations:
        tags = {tag.get("k"): tag.get("v") for tag in relation.findall("tag")}
        if tags.get("type") != "lanelet" or tags.get("subtype") not in {"highway", "road"}:
            continue
        members = {m.get("role"): int(m.get("ref")) for m in relation.findall("member")}
        left, right = ways[members["left"]], ways[members["right"]]
        if np.linalg.norm(nodes[left[0]] - nodes[right[-1]]) < np.linalg.norm(nodes[left[0]] - nodes[right[0]]):
            right = right[::-1]
        start = (nodes[left[0]] + nodes[right[0]]) / 2
        end = (nodes[left[-1]] + nodes[right[-1]]) / 2
        direction = end - start
        side = nodes[left[0]] - nodes[right[0]]
        if direction[0] * side[1] - direction[1] * side[0] < 0:
            start, end, direction = end, start, -direction
        lanes[int(relation.get("id"))] = (start, end, direction / max(1e-6, np.linalg.norm(direction)),
                                            {members["left"], members["right"]})
    graph = nx.Graph()
    graph.add_nodes_from(lanes)
    for i, (start, end, tangent, ways_i) in lanes.items():
        for j, (origin, stop, other, ways_j) in lanes.items():
            if j <= i or tangent @ other < .35:
                continue
            if ways_i & ways_j or min(np.linalg.norm(end - origin), np.linalg.norm(stop - start)) < 2.8:
                graph.add_edge(i, j)
    return {lane: group for group, component in enumerate(nx.connected_components(graph)) for lane in component}
