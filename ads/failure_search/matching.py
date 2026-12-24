"""Incremental maximum matching on training roots and witnessed behaviours."""

from collections import defaultdict
from itertools import product

LANES = (
    "onramp",
    "offramp",
    "interchange",
    "turn",
    "lane_transition",
    "following_or_cruise",
)
MANEUVERS = {
    "highD": (
        "offroad_left",
        "offroad_right",
        "free_road",
        *(
            role + "_" + state
            for role, state in product(
                ("front", "rear", "adjacent"), ("owned", "tracking")
            )
        ),
    ),
    "exiD": LANES,
    "inD": LANES,
    "rounD": ("following_or_yielding", "entry", "circulating", "exit", "unknown"),
}
FORMS = ((True, False), (False, True), (True, True))


def vocabulary(domain):
    return tuple(
        (m, c, o, t) for m, (c, o), t in product(MANEUVERS[domain], FORMS, range(6))
    )


def category(row, width=25):
    if not row["Q"] or not row["F"] or not 1 <= row["ads_steps"] <= 149:
        raise ValueError(
            "An edge requires a verified failure with a valid failure time"
        )
    return (
        row["maneuver"],
        bool(row["collision"]),
        bool(row["offroad"]),
        (int(row["ads_steps"]) - 1) // width,
    )


def reachable(adjacency, match, reverse):
    seen = set(adjacency).difference(match)
    stack = list(seen)
    while stack:
        for value in adjacency[stack.pop()]:
            node = reverse.get(value)
            if node is not None and node not in seen:
                seen.add(node)
                stack.append(node)
    return seen


class Matching:
    def __init__(self):
        self.edges = defaultdict(dict)
        self.inverse = defaultdict(dict)
        self.left = {}
        self.right = {}
        self.open_roots = set()
        self.open_classes = set()

    def gain(self, root, group):
        return int(
            (root not in self.left or root in self.open_roots)
            and (group not in self.right or group in self.open_classes)
        )

    def _augment(self, root, seen):
        for group in self.edges[root]:
            if group in seen:
                continue
            seen.add(group)
            other = self.right.get(group)
            if other is None or self._augment(other, seen):
                self.left[root] = group
                self.right[group] = root
                return True
        return False

    def add(self, root, group, case):
        if root is None or group is None:
            raise ValueError("Empty matching identity")
        if group in self.edges.get(root, {}):
            return 0
        gain = self.gain(root, group)
        self.edges[root][group] = case
        self.inverse[group][root] = case
        if gain:
            previous = len(self.left)
            for start in self.edges:
                if start not in self.left and self._augment(start, set()):
                    break
            assert len(self.left) == len(self.right) == previous + 1
        self.open_roots = reachable(self.edges, self.left, self.right)
        self.open_classes = reachable(self.inverse, self.right, self.left)
        return gain

    def selected(self):
        return [self.edges[root][group] for root, group in self.left.items()]


def offline(rows, width=25):
    graph = Matching()
    seen = set()
    for i, row in enumerate(rows):
        if row["Q"] and row["outcome_sha256"] not in seen:
            seen.add(row["outcome_sha256"])
            graph.add(row["root_id"], category(row, width), i)
    return graph
