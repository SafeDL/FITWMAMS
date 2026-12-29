"""Measured rounD chain and matched collision transitions in the propagation ablation."""

from itertools import pairwise

import numpy as np
import pandas as pd
import shapely

from hierarchical_world_model.comparison.deepening_figures import CMP, RESULTS
from process_dataset.shared.safety_envelope_risk import oriented_box_gap

DOMAINS = ("exiD", "rounD", "inD")
MODES = ("hop1", "hop2", "unbounded")
CSV = RESULTS / "rounD/handover_deepening/cascade/propagation_replay.csv"
SUMMARY = CMP / "upgrades/cascade_summary.csv"
DT = 0.04


def rebuild():
    from hierarchical_world_model.comparison.interaction_evidence import (
        RING,
        cascade_case,
    )

    rows = []
    for mode, trace in cascade_case().items():
        for j, size in enumerate(trace["size"]):
            for frame, point in enumerate(trace["states"][:, j]):
                rows.append(
                    {
                        "instance": RING,
                        "mode": mode,
                        "frame": frame,
                        "slot": j,
                        "time_s": round(frame * DT, 2),
                        "x_m": point[0],
                        "y_m": point[1],
                        "yaw_rad": point[2],
                        "speed_mps": point[3],
                        "length_m": size[0],
                        "width_m": size[1],
                        "acceleration_command_mps2": trace["commands"][frame, j, 0]
                        if frame < len(trace["commands"])
                        else np.nan,
                    }
                )
    data = pd.DataFrame(rows)
    measure(data)
    data.to_csv(CSV, index=False)
    print(CSV)


def boxes(points, size):
    """Actual rectangular footprints, preserving yaw. No circle approximation."""
    yaw = points[:, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], 1)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size[:, None, :] / 2
    return shapely.polygons(corners @ rotation + points[:, None, :2])


def measure(data):
    (key,) = data.instance.unique()
    assert set(data["mode"]) == set(MODES)
    events = pd.read_csv(CSV.parent / "rounD_events.csv.gz")
    observed = events[events.instance == key].sort_values("frame")
    records = pd.read_csv(CSV.parent / "rounD_scenarios.csv.gz")
    source = records[records.instance == key].set_index("method", verify_integrity=True)
    traces = {}
    for mode in MODES:
        record = source.loc[mode]
        handovers = observed[observed.method == mode]
        chain = handovers[["frame", "source", "slot", "hop"]].to_numpy()
        expected = [[15, 0, 1, 1]] + ([] if mode == "hop1" else [[40, 1, 3, 2]])
        np.testing.assert_array_equal(chain, expected)
        assert handovers.paired.all() and record.physical_steps == 149
        group = data[data["mode"] == mode].sort_values(["frame", "slot"])
        np.testing.assert_array_equal(group.slot, np.tile(np.arange(4), 150))
        np.testing.assert_array_equal(group.frame, np.repeat(np.arange(150), 4))
        np.testing.assert_allclose(group.time_s, group.frame * DT)
        dims = group[["length_m", "width_m"]].to_numpy()
        size = dims[:4]
        np.testing.assert_allclose(dims, np.tile(size, (150, 1)))
        state = (
            group[["x_m", "y_m", "yaw_rad", "speed_mps"]].to_numpy().reshape(150, 4, 4)
        )
        control = group.acceleration_command_mps2.to_numpy().reshape(150, 4)
        assert (
            np.isfinite(state).all()
            and np.isfinite(control[:-1]).all()
            and np.isnan(control[-1]).all()
        )
        footprints = [
            boxes(state[:, j, :3], np.tile(size[j], (150, 1))) for j in (1, 3)
        ]
        gap = shapely.distance(*footprints)
        signed = oriented_box_gap(state[:, 1, :3], size[1], state[:, 3, :3], size[3])
        np.testing.assert_array_equal(signed <= 0, gap == 0)
        assert (gap.min() == 0) == record.npc_npc_collision
        traces[mode] = {
            "state": state,
            "control": control[:-1],
            "gap": gap,
            "size": size,
            "chain": chain,
        }
    for name in ("state", "control", "gap", "size"):
        np.testing.assert_array_equal(traces["hop2"][name], traces["unbounded"][name])
    np.testing.assert_array_equal(
        traces["hop1"]["state"][:41], traces["hop2"]["state"][:41]
    )
    first = int(np.flatnonzero(traces["hop1"]["gap"] == 0)[0])
    assert first == 114
    return traces, first


def matched_counts():
    """Match by instance within each domain, including newly introduced collisions."""
    summary = pd.read_csv(SUMMARY)
    summary["range"] = summary.method.str.extract(r"H_hop=(1|2|∞)")[0].map(
        {"1": "hop1", "2": "hop2", "∞": "unbounded"}
    )
    reference = summary.set_index(["group", "range"], verify_integrity=True)
    assert summary.scenarios.eq(1024).all()
    assert not summary[summary.domain == "highD"].npc_npc_collisions.any()
    rows = []
    for domain in DOMAINS:
        source = pd.read_csv(
            RESULTS / domain / f"handover_deepening/cascade/{domain}_scenarios.csv.gz"
        )
        paired = source.pivot(
            index="instance", columns="method", values="npc_npc_collision"
        ).loc[:, list(MODES)]
        assert paired.shape == (1024, 3) and not paired.isna().any().any()
        assert source.groupby("instance").root.nunique().eq(1).all()
        outcome = paired.sum().to_dict()
        for mode in MODES:
            assert outcome[mode] == reference.at[(domain, mode), "npc_npc_collisions"]
        for a, b in pairwise(MODES):
            outcome[f"{b}_resolved"] = (paired[a] & ~paired[b]).sum()
            outcome[f"{b}_added"] = (~paired[a] & paired[b]).sum()
        rows.append(outcome)
    return pd.DataFrame(rows, index=DOMAINS)


if __name__ == "__main__":
    rebuild()
