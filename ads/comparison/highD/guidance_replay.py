"""Verify a single CaRL decision and its recorded strength ablation for D1."""

import json

import numpy as np
import pandas as pd
import shapely

from ads.comparison.highD import search_lineage as lineage
from hierarchical_world_model.comparison.cascade_response import boxes
from process_dataset.shared.recording_split import SEED, sha256

SUPPLY = lineage.HIGH / "carl/closed_loop/supply"
CSV = lineage.HIGH / "evaluation/guidance_replay.csv"
STRENGTHS = (0.0, 0.25, 0.5, 1.0)


def evidence():
    data = lineage.attempts()
    index = lineage.first_collision(data)[0][-1]
    row = data.loc[index].to_dict()
    assert index == 291 and row["Q"] and row["collision"]
    source = lineage.verified(f"traces/{index:06d}.pkl.gz")
    row.update(group="carl", path=str(source), archive=sha256(source))
    config = json.loads((SUPPLY / "protocol.json").read_text())
    assert config["receipts"][0] == sha256(SUPPLY / "discovery/0/receipt.json")
    assert config["world"] == "M2-Final" and config["master"] == SEED
    assert config["choices_sha256"] == sha256(SUPPLY / "choices.csv.gz")
    assert config["roster_sha256"] == sha256(SUPPLY / "roster.csv")
    key = row["instance_id"]
    choices = pd.read_csv(
        SUPPLY / "choices.csv.gz",
        dtype=dict.fromkeys(("start", "count", "frame", "returned"), "Int64"),
    )
    (winner,) = choices[
        choices.instance_id.eq(key) & choices.arm.eq("minimal")
    ].itertuples()
    assert winner.found and winner.qualified and not winner.censored
    assert winner.mode == "brake" and winner.count == 1 and winner.strength == 0.5
    assert winner.frame == 65 and winner.returned == 70
    roster = pd.read_csv(SUPPLY / "roster.csv")
    assert not roster.instance_id.eq(key).any() and config["quota"] == 32
    directory = SUPPLY / "cases" / key
    assert winner.trace_sha256 == sha256(directory / "minimal.npz")
    trials = pd.read_csv(directory / "attempts.csv.gz")
    assert (
        row["ads_steps"] + trials.steps.sum() + trials.replay_steps.sum() == winner.cost
    )
    # Vary only the archived mixing coefficient at the chosen decision.
    subset = trials[
        trials.start.eq(winner.start)
        & trials["count"].eq(winner.count)
        & trials["mode"].eq(winner.mode)
    ]
    assert sorted(subset.strength) == list(STRENGTHS[1:])
    assert subset.loc[subset.strength.eq(0.25), "phase"].item() == "withdraw"
    assert (
        subset.loc[subset.strength.eq(winner.strength), "digest"].item()
        == winner.digest
    )
    return row, config["weight"], winner, subset.sort_values("strength")


def measure(event, run, strength, winner):
    states = run.trace["trace"]
    assert len(states) == run.steps + 1 and len(run.trace["commands"]) == run.steps
    slots = np.flatnonzero(event.valid)
    np.testing.assert_array_equal(slots, [0, 1, 3, 5])
    dims = event.vehicle_dimensions[slots].astype(float)
    state = states[:, slots, :4].astype(float)
    pose = np.dstack((state[:, :, :2], np.arctan2(state[:, :, 3], state[:, :, 2])))
    bodies = boxes(pose.reshape(-1, 3), np.tile(dims, (len(states), 1))).reshape(
        state.shape[:2]
    )
    gap = shapely.distance(bodies[:, 0, None], bodies[:, 1:])
    if run.reason == "collision":
        np.testing.assert_array_equal(np.argwhere(gap < 1e-5), [[run.steps, 2]])
    else:
        assert run.reason == "safe" and run.steps == 149 and gap.min() > 0
    frames = np.arange(len(states))
    # Commands apply on [frame, frame + 1). The last observed state has no command.
    data = pd.DataFrame(
        {
            "strength": strength,
            "selected": strength == winner.strength,
            "frame": frames,
            "time_s": frames / lineage.HZ,
            "guided": (strength > 0)
            & (frames >= winner.frame)
            & (frames < winner.returned),
            "outcome": run.reason,
            "command_mps2": np.r_[run.trace["commands"][:, 0].astype(float), np.nan],
            "clearance_m": gap[:, -1],
        }
    )
    for prefix, i in (("ego", 0), ("right", -1)):
        data[[f"{prefix}_{key}" for key in ("x_m", "y_m", "yaw_rad")]] = pose[:, i]
    return data


def rebuild():
    from threadpoolctl import threadpool_limits

    from ads.common.handback import Intervention
    from ads.comparison import closed_loop_supply as supply

    row, weight, winner, trials = evidence()
    evaluator, assets = supply.initialize("carl")
    assert evaluator.weight == weight
    with (
        threadpool_limits(limits=1, user_api="blas"),
        supply.typed_inputs(),
        supply.traffic.integrated_world("highD") as factory,
    ):
        experiment, frames, _ = supply.replay_student(row, evaluator, assets, factory)
        event = experiment.item.event
        assert (
            frames[winner.start] == winner.frame
            and frames[winner.start + 1] == winner.returned
        )
        base = experiment.base
        parts = [measure(event, base, 0.0, winner)]
        for trial in trials.itertuples():
            spec = Intervention(trial.start, trial.count, trial.mode, trial.strength)
            run = experiment.execute(spec)
            assert (
                run.digest == trial.digest
                and run.steps == trial.steps
                and run.reason == trial.reason
            )
            assert run.returned == trial.returned == winner.returned
            np.testing.assert_array_equal(
                run.trace["trace"][: winner.frame + 1],
                base.trace["trace"][: winner.frame + 1],
            )
            np.testing.assert_array_equal(
                run.trace["commands"][: winner.frame],
                base.trace["commands"][: winner.frame],
            )
            if trial.qualified:
                replay = experiment.execute(spec)
                assert (
                    replay.digest == trial.digest and replay.steps == trial.replay_steps
                )
                assert replay.eligible(spec) and replay.returned == winner.returned
            if trial.strength == winner.strength:
                with np.load(
                    SUPPLY / "cases" / row["instance_id"] / "minimal.npz"
                ) as stored:
                    for key, value in run.trace.items():
                        np.testing.assert_array_equal(value, stored[key])
            parts.append(measure(event, run, trial.strength, winner))
    data = pd.concat(parts, ignore_index=True)
    validate(data)
    data.to_csv(CSV, index=False)
    print(CSV)


def validate(data):
    row, _, winner, trials = evidence()
    trace = pd.read_pickle(row["path"])
    event = trace["entry"].event
    assert event.geometry.lateral_bounds == (-6.0, 6.0)
    np.testing.assert_array_equal(event.geometry.lane_widths, [4, 4, 4])
    assert sorted(data.strength.unique()) == list(STRENGTHS)
    assert data.selected.equals(data.strength.eq(winner.strength))
    shared = [
        "command_mps2",
        "ego_x_m",
        "ego_y_m",
        "right_x_m",
        "right_y_m",
        "clearance_m",
    ]
    original = data[data.strength.eq(0)]
    np.testing.assert_allclose(
        original.command_mps2.iloc[:-1], trace["student"]["commands"][:, 0]
    )
    for strength, part in data.groupby("strength"):
        if strength:
            (trial,) = trials[trials.strength.eq(strength)].itertuples()
            end, reason = trial.steps, trial.reason
        else:
            end, reason = row["ads_steps"], "collision"
        assert part.outcome.eq(reason).all()
        np.testing.assert_array_equal(part.frame, np.arange(end + 1))
        np.testing.assert_allclose(part.time_s, part.frame / lineage.HZ)
        assert part.command_mps2.isna().equals(part.frame.eq(end))
        assert part.guided.equals(
            part.frame.between(winner.frame, winner.returned - 1) & (strength > 0)
        )
        np.testing.assert_array_equal(
            part[shared].iloc[: winner.frame], original[shared].iloc[: winner.frame]
        )
        bodies = []
        for name, slot in (("ego", 0), ("right", 5)):
            pose = part[
                [f"{name}_{key}" for key in ("x_m", "y_m", "yaw_rad")]
            ].to_numpy()
            bodies.append(
                boxes(
                    pose,
                    np.tile(event.vehicle_dimensions[slot].astype(float), (end + 1, 1)),
                )
            )
        np.testing.assert_allclose(
            shapely.distance(*bodies), part.clearance_m, atol=1e-10
        )
        assert (part.clearance_m.min() < 1e-5) == (reason == "collision")
    return event.vehicle_dimensions[[0, 5]].astype(float)


if __name__ == "__main__":
    rebuild()
