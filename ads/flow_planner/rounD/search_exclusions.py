"""Exclude historical materials and the sealed test instances from new search."""

from ads.flow_planner.rounD.independent_panel import PANEL
from ads.flow_planner.rounD.independent_reservations import (
    EXCLUSIONS,
    IDENTITY_FIELDS,
    build,
)
from tools.artifact_paths import read_artifact_json


def forbidden_identities():
    registry, _ = build()
    panel = read_artifact_json(PANEL)
    for cases in panel["cohorts"].values():
        for row in cases:
            for kind, field in IDENTITY_FIELDS.items():
                registry[kind].add(row[field])
    registry["sources"] = [EXCLUSIONS, PANEL]
    return registry
