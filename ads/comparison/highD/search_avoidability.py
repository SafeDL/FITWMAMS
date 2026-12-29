"""Pair the C1 failure with its verified online alternative and audit Table VII."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely

from ads.common.instances import array_hash
from ads.common.physical_identity import physical_hash
from ads.comparison import search_diversity
from ads.comparison.highD import search_lineage as lineage
from hierarchical_world_model.comparison.cascade_response import boxes
from process_dataset.shared.risk_bands import classify

CSV = search_diversity.SUMMARY.with_name("search_avoidability.csv")


@dataclass(frozen=True)
class Replay:
    time: np.ndarray
    pose: np.ndarray
    speed: np.ndarray
    gap: np.ndarray


def support_counts(data, limits):
    """Partition first discoveries without refunding steps or deduplicating again."""
    bands = classify(data.risk, limits)
    raw = np.where(data.risk < limits[0], "below_B1", bands)
    if not np.array_equal(raw, data.risk_band_raw):
        raise ValueError("Recorded risk tags differ from the frozen population limits")
    masks = {
        "observed": data.risk.le(limits[2]),
        "extrapolated": bands == "extrapolation",
        "beyond_fit": bands == "OOS",
    }
    counts = {}
    for name, mask in masks.items():
        counts[f"F_{name}"] = int(mask.sum())
        counts[f"Q_{name}"] = int(data.loc[mask, "Q"].sum())
    return counts


def outcomes():
    """Count one outcome per first behavior signature, including interrupted checks."""
    from ads.comparison.quota_scale import scales

    rows = search_diversity.summary()
    limits = {domain: scales(domain)["evt"] for domain in rows.domain.unique()}
    weights, censored, seed_counts, support = {}, [], [], []
    for (group, method), row in rows.iterrows():
        data, _, _, weight = search_diversity.cases(group, method, row)
        support.append(support_counts(data, limits[row.domain]))
        assert weights.setdefault(group, weight) == weight
        assert data.q_at.notna().equals(data.Q)
        assert data.witness_steps.gt(0).all()
        stopped = data.reason.eq("budget_censored")
        assert data.reason.eq("executed").equals(~stopped)
        if stopped.any():
            assert data.loc[stopped, "censored_stage"].eq("witness").all()
        assert data.loc[stopped, "after"].eq(lineage.BUDGET).all()
        assert not data.loc[stopped, "Q"].any()
        censored.append(int(stopped.sum()))
        counts = data.loc[data.Q, "root_id"].value_counts()
        assert counts.sum() == row.Q
        seed_counts.append(np.pad(counts.to_numpy()[:3], (0, max(3 - len(counts), 0))))
    rows = rows[
        ["domain", "planner", "run", "stream", "physical_steps", "F", "Q"]
    ].copy()
    rows["censored"] = censored
    rows["no_verified_alternative"] = rows.F - rows.Q - rows.censored
    assert rows.no_verified_alternative.ge(0).all()
    rows["verified_pct"] = 100 * rows.Q / rows.F
    # Rank seeds within the verified cases, separately from C4's full failure pool.
    top = ["verified_seed_1", "verified_seed_2", "verified_seed_3"]
    rows[top] = np.asarray(seed_counts)
    rows["verified_other_seeds"] = rows.Q - rows[top].sum(axis=1)
    return rows.join(pd.DataFrame(support, index=rows.index))


def measure(states, slots, dims, end, *, collision):
    assert len(states) == end + 1 and np.isfinite(states).all()
    state = states[:, slots, :4].astype(float)
    speed = np.linalg.norm(state[:, :, 2:], axis=2)
    yaw = np.arctan2(state[:, :, 3], state[:, :, 2])
    pose = np.dstack((state[:, :, :2], yaw))
    bodies = boxes(pose.reshape(-1, 3), np.tile(dims, (len(states), 1))).reshape(
        speed.shape
    )
    gap = shapely.distance(bodies[:, 0, None], bodies[:, 1:])
    # The terminal frame comes from the simulator. Check its geometry separately.
    if collision:
        np.testing.assert_array_equal(np.argwhere(gap < 1e-5), [[end, 2]])
    else:
        assert gap.min() > 0 and states[-1, 0, 0] > states[0, 0, 0]
    return Replay(np.arange(len(states)) / lineage.HZ, pose, speed, gap[:, -1])


def paired_case():
    """Use the same selection as C1. The archived 'original' is the safe witness."""
    data = lineage.attempts()
    index = lineage.first_collision(data)[0][-1]
    row = data.loc[index]
    trace = pd.read_pickle(lineage.verified(f"traces/{index:06d}.pkl.gz"))
    item = trace["entry"]
    event = item.event
    assert item.instance_hash == row.instance_id and item.root_sample_id == row.root_id
    assert array_hash(event.exogenous_state.as_dict(), {}) == row.exogenous_sha256
    assert array_hash({"plan": event.soft_reference}, {}) == row.reference_sha256
    assert (
        row.new_failure and row.collision and not row.offroad and row.Q and trace["Q"]
    )
    assert trace["outcome_sha256"] == row.outcome_sha256
    original, alternative = trace["student"], trace["original"]
    assert (
        physical_hash(item, original["states"], original["commands"])
        == row.outcome_sha256
    )
    assert len(original["commands"]) == row.ads_steps
    trials = trace["trials"]
    accepted = trials[-1]
    assert accepted["safe"] and not any(t["safe"] for t in trials[:-1])
    assert sum(t["steps"] + t["repeat"] for t in trials) == row.witness_steps
    assert row.q_at - row.f_at == row.witness_steps
    assert (
        accepted["steps"] == accepted["repeat"] == len(alternative["controls"]) == 149
    )
    assert accepted["lane"] == event.geometry.nearest_lane(event.initial_states[0, :2])
    (record,) = trace["events"]
    assert record["slot"] == 5 and record["source"] == 0
    handover = record["frame"]
    assert handover == row.first_handover_frame
    slots = np.flatnonzero(event.valid)
    np.testing.assert_array_equal(slots, [0, 1, 3, 5])
    assert event.geometry.lateral_bounds == (-6.0, 6.0)
    np.testing.assert_array_equal(event.geometry.lane_widths, [4, 4, 4])
    dims = event.vehicle_dimensions[slots].astype(float)
    for branch in (original, alternative):
        np.testing.assert_array_equal(branch["states"][0], event.initial_states)
    failed = measure(
        original["states"], slots, dims, int(row.ads_steps), collision=True
    )
    safe = measure(
        alternative["states"], slots, dims, accepted["steps"], collision=False
    )
    np.testing.assert_array_equal(
        failed.pose[: handover + 1, 1:], safe.pose[: handover + 1, 1:]
    )
    assert not np.array_equal(
        failed.pose[handover + 1, -1], safe.pose[handover + 1, -1]
    )
    return index, handover, accepted["speed"], dims, (failed, safe)


def verify_alternative(index):
    """Replay the archived candidate sequence without updating any search ledger."""
    import torch
    from threadpoolctl import threadpool_limits

    from ads.common.counterfactual_world import integrated_world
    from ads.common.expert import execute_candidate
    from ads.comparison.highD.traffic_modes import candidates

    trace = pd.read_pickle(lineage.verified(f"traces/{index:06d}.pkl.gz"))
    item = trace["entry"]
    torch.set_num_threads(1)
    with (
        threadpool_limits(limits=1, user_api="blas"),
        integrated_world("highD") as factory,
    ):

        def observe(event):
            world = factory(event)
            observers.append(world.controller)
            return world

        observers = []
        options = candidates(item.event)
        for trial in trace["trials"]:
            choice = next(options)
            assert (choice.lane_id, choice.speed) == (trial["lane"], trial["speed"])
            for steps in (trial["steps"], trial["repeat"]):
                if not steps:
                    continue
                run = execute_candidate(item, observe, choice, purpose=item.purpose)
                (controller,) = observers
                observers.clear()
                assert len(run.controls) == steps
                assert (run.success and run.progress > 0 and steps == 149) == trial[
                    "safe"
                ]
                if trial["safe"]:
                    assert not controller.events
                    np.testing.assert_array_equal(
                        run.states, trace["original"]["states"]
                    )
                    np.testing.assert_array_equal(
                        run.controls, trace["original"]["controls"]
                    )


if __name__ == "__main__":
    verify_alternative(paired_case()[0])
    outcomes().to_csv(CSV)
    print(CSV)
