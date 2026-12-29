"""Trace a safe highD seed to its first collision in CaRL's frozen run 0."""

import json

import numpy as np
import pandas as pd
import shapely

from hierarchical_world_model.comparison.cascade_response import boxes
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import PROJECT_ROOT

HIGH = PROJECT_ROOT / "results/ads/highD"
TRACKS = HIGH / "evaluation/search_lineage.csv"
HZ = 25
BUDGET = 450_000


def verified(name, planner="carl"):
    run = HIGH / planner / "closed_loop/supply/discovery/0"
    path = run / name
    receipt = json.loads((run / "receipt.json").read_text())
    if sha256(path) != receipt[name]:
        raise ValueError(f"Changed highD search archive: {path}")
    return path


def attempts(planner="carl"):
    spec = json.loads(verified("protocol.json", planner).read_text())
    assert (spec["master"], spec["group"], spec["run"], spec["method"]) == (
        SEED,
        planner,
        0,
        "adaptive_default",
    )
    assert (spec["frequency_hz"], spec["limit"]) == (HZ, BUDGET)
    data = pd.read_csv(
        verified("attempts.csv.gz", planner), float_precision="round_trip"
    )
    np.testing.assert_array_equal(data.attempt, np.arange(len(data)))
    assert data.physical_steps.sum() == BUDGET
    assert data.loc[data.eligible, "world_valid_prefix"].all()
    assert data.loc[data.eligible, "risk"].notna().all()
    return data.set_index("attempt", verify_integrity=True)


def first_collision(data):
    """Select the earliest collision reached via a nonempty path of safe precursors."""
    for end in data.index[data.new_failure & data.collision]:
        path = [end]
        while pd.notna(parent := data.at[path[0], "parent_attempt"]):
            assert parent < path[0] and int(parent) == parent
            path.insert(0, int(parent))
        prior = data.loc[path[:-1]]
        if prior.empty or not (prior.eligible & prior.violation.eq(False)).all():
            continue
        assert data.loc[path, "root_id"].nunique() == 1
        family = data.loc[:end]
        family = family[family.root_id == data.at[end, "root_id"]]
        if family.F.sum() == 1:
            return path, family
    raise ValueError("No safe-to-collision lineage in the archived run")


def rebuild():
    """Replay saved inputs with the exact supply evaluator, without resuming search."""
    import torch
    from threadpoolctl import threadpool_limits

    from ads.comparison import closed_loop_supply as supply
    from ads.comparison.highD.reference_risk import probe_risk

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    data = attempts()
    path, _ = first_collision(data)
    checkpoint = supply.discovery.read_progress(verified("progress.pkl"))
    assert checkpoint["spec"] == json.loads(verified("protocol.json").read_text())
    supply.report._ledger(
        data.reset_index().assign(Q_hb=False),
        pd.read_csv(verified("events.csv.gz")),
        checkpoint["spec"],
    )
    parents = checkpoint["allocation"].state.parents
    archive = pd.read_pickle(verified(f"traces/{path[-1]:06d}.pkl.gz"))
    rows = []
    with threadpool_limits(limits=1, user_api="blas"), supply.typed_inputs():
        agent = supply.Evaluator("highD", "carl")
        agent.policy.purpose = "repair"
        agent.failures = set()
        assert agent.weight == checkpoint["spec"]["weight"]
        with supply.traffic.integrated_world("highD") as factory:
            agent.policy.world_factory = factory
            for index in path:
                item, record = parents[index], data.loc[index]
                event = item.event
                assert item.instance_hash == record.instance_id
                assert event.geometry.lateral_bounds == (-6.0, 6.0)
                np.testing.assert_array_equal(event.geometry.lane_widths, [4, 4, 4])
                np.testing.assert_allclose(
                    probe_risk([item])[0], record.risk, rtol=1e-6
                )
                result = {"risk": record.risk, "before": int(record.before)}
                trace = {}
                meter = agent.meter(BUDGET - result["before"])
                agent.execute(item, meter, result, trace)
                for key in (
                    "score",
                    "progress_m",
                    "policy_stream",
                    "collision",
                    "offroad",
                    "world_valid_prefix",
                    "F",
                    "Q",
                    "first_handover_frame",
                ):
                    assert result[key] == record[key], (index, key)
                assert meter.paid["ads"] == record.ads_steps
                assert meter.paid["witness"] == record.witness_steps
                states = trace["student"]["states"]
                if record.F:
                    assert result["outcome_sha256"] == record.outcome_sha256
                    for name in ("student", "original"):
                        np.testing.assert_array_equal(
                            trace[name]["states"], archive[name]["states"]
                        )
                frames = np.arange(len(states))
                for j in np.flatnonzero(event.valid):
                    length, width = event.vehicle_dimensions[j]
                    x, y, vx, vy = states[:, j, :4].T
                    rows.append(
                        pd.DataFrame(
                            {
                                "attempt": index,
                                "frame": frames,
                                "time_s": frames / HZ,
                                "slot": j,
                                "length_m": length,
                                "width_m": width,
                                "x_m": x,
                                "y_m": y,
                                "vx_mps": vx,
                                "vy_mps": vy,
                            }
                        )
                    )
    table = pd.concat(rows, ignore_index=True)
    measure(table, data)
    table.to_csv(TRACKS, index=False)
    print(TRACKS)


def measure(table, data):
    """Measure the same right-front slot throughout, including when it falls behind."""
    path, _ = first_collision(data)
    assert set(table.attempt) == set(path)
    cases = {}
    for index in path:
        group = table[table.attempt == index].sort_values(["slot", "frame"])
        n = int(data.at[index, "ads_steps"]) + 1
        slots = group.slot.unique()
        assert {0, 5}.issubset(slots)
        np.testing.assert_array_equal(group.slot, np.repeat(slots, n))
        np.testing.assert_array_equal(group.frame, np.tile(np.arange(n), len(slots)))
        np.testing.assert_allclose(group.time_s, group.frame / HZ)
        raw = group[["x_m", "y_m", "vx_mps", "vy_mps"]].to_numpy(float)
        assert np.isfinite(raw).all()
        pose = np.column_stack([raw[:, :2], np.arctan2(raw[:, 3], raw[:, 2])])
        dims = group[["length_m", "width_m"]].to_numpy(float)
        np.testing.assert_array_equal(dims, np.repeat(dims[::n], n, axis=0))
        bodies = boxes(pose, dims).reshape(len(slots), n)
        gap = shapely.distance(bodies[0], bodies[slots == 5][0])
        cases[index] = {
            "pose": dict(zip(slots, pose.reshape(-1, n, 3), strict=True)),
            "size": dict(zip(slots, dims[::n], strict=True)),
            "gap": gap,
            "time": np.arange(n) / HZ,
        }
    return cases


if __name__ == "__main__":
    rebuild()
