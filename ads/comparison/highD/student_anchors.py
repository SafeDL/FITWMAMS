"""Collect student-reached disagreements and verify the Base continuation twice."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from ads.common.environment import PolicyEnvironment
from ads.common.instances import GeneratedInstance, array_hash, json_hash
from ads.common.nuplan.features import rear_offset
from ads.common.randomness import PolicyRandomContext
from ads.common.setup import REPO_ROOT, load_policy
from ads.common.world import FrozenWorldFactory
from ads.comparison.highD.braking import CACHE, FIT, MODEL, SEED, Episode, plans
from ads.comparison.highD.student_stream import (
    DEST,
    EXPANSION,
    KEYS,
    check_extension,
    prior_identities,
    protocol,
    validate,
)
from ads.diffusion_planner.front_brake_policy import RULE, front_context, tracker_action
from ads.diffusion_planner.repair_cohorts import read, verify
from hierarchical_world_model.src.qualification import execution_qualification

BANK = EXPANSION / "anchors"


def initialize():
    global teacher, student, factory
    torch.set_num_threads(1)
    teacher = load_policy(
        MODEL, verify(read(FIT / "protocol.json")["official"]), device="cuda"
    )
    student = load_policy(
        MODEL,
        verify(read(FIT / "conservative_training.json")["candidate"]),
        device="cuda",
    )
    factory = FrozenWorldFactory(
        REPO_ROOT / "hierarchical_world_model/config.yaml", device="cpu"
    )


def episode(item):
    env = PolicyEnvironment(
        MODEL, [item], factory, purpose="repair", random_events=False
    )
    obs, info = env.reset()
    if env.initial_failure:
        raise ValueError("Invalid initial training state")
    return Episode(
        item,
        PolicyRandomContext(MODEL, SEED, "training", item.instance_hash),
        env,
        obs,
        info,
    )


def branch(reached, prefix):
    twin = episode(reached.instance)
    env = twin.environment
    for action in prefix:
        twin.observation, _, done, limit, _ = env.step(action)
        if done or limit:
            raise ValueError("Cannot reproduce student prefix")
    np.testing.assert_array_equal(
        env.physics_states, reached.environment.physics_states
    )
    np.testing.assert_array_equal(
        env.physics_controls, reached.environment.physics_controls
    )
    if array_hash(twin.observation["features"], {}) != array_hash(
        reached.observation["features"], {}
    ):
        raise ValueError("Teacher did not see the student observation")
    for step in range(len(prefix), 30):
        ((action, _),) = plans(teacher, [twin], step)
        twin.observation, _, done, limit, _ = env.step(action)
        if done or limit:
            break
    states = np.asarray(env.physics_states)
    status = execution_qualification(
        twin.instance.event, states, env.physics_diagnostics
    )
    return status, states, np.asarray(env.physics_controls)


def verify_suffix(ep, prefix, row):
    first, trace, controls = branch(ep, prefix)
    second, repeat, replay = branch(ep, prefix)
    if (
        first != second
        or not np.array_equal(trace, repeat)
        or not np.array_equal(controls, replay)
    ):
        raise ValueError("Base continuation changed")
    frame = row["frame"]
    progress = float(trace[-1, 0, 0] - trace[frame, 0, 0])
    label = float(controls[frame, 0])
    aligned = np.isclose(label, row["acceleration"], atol=1e-5, rtol=0.0)
    ok = first["qualified"] and progress > 0.0 and aligned
    row.update(
        accepted=bool(ok),
        progress_m=progress,
        steps=len(controls) - frame,
        aligned=bool(aligned),
        executed=label,
        replays=2,
        reasons="|".join(first["reasons"]),
        trajectory=array_hash({"states": trace, "controls": controls}, {}),
    )
    if ok:
        features = ep.observation["features"]
        name = row["instance"] + ".npz"
        np.savez_compressed(BANK / name, **features)
        row.update(features=name, features_hash=array_hash(features, {}))


def collect(batch):
    from ads.comparison.highD.safety_stream import physical

    active, rows, prefix = [], {}, {}
    for record in batch:
        uid = record["instance"]
        item = GeneratedInstance.load(CACHE / (uid + ".npz"))
        if (
            item.purpose != "repair"
            or item.source_kind != "tail_generated"
            or item.parent_id is not None
            or json_hash(item.assets) != record["assets"]
            or physical(item) != record["physical"]
            or item.source_metadata["prior_draw_index"] != record["draw"]
            or item.root_sample_id != record["root"]
            or item.instance_hash != uid
            or array_hash(item.event.exogenous_state.as_dict(), {})
            != record["exogenous"]
        ):
            raise ValueError("Wrong student training draw")
        active.append(episode(item))
        rows[uid] = dict(
            **record, accepted=False, replays=0, closing_frames=0, braking_frames=0
        )
        prefix[uid] = []
    # At least one executed student decision and one second available to check the suffix.
    for step in range(25):
        if not active:
            break
        pending = []
        for ep, (action, _) in zip(active, plans(student, active, step), strict=True):
            event = ep.instance.event
            uid = ep.instance.instance_hash
            row = rows[uid]
            state = ep.observation["scene"].states
            ctx = front_context(event, state)
            if (
                step
                and ctx["ttc_s"] is not None
                and ctx["ttc_s"] <= RULE["front_ttc_s"]
            ):
                row["closing_frames"] += 1
                ((base_plan, _),) = plans(teacher, [ep], step)
                ref = tracker_action(event, state[0], base_plan)["acceleration"]
                actual = tracker_action(event, state[0], action)
                row["braking_frames"] += int(
                    ref <= -RULE["protective_deceleration_mps2"]
                )
                if (
                    ref <= -RULE["protective_deceleration_mps2"]
                    and actual["acceleration"] - ref > RULE["release_margin_mps2"]
                ):
                    row.update(
                        frame=step * 5,
                        acceleration=ref,
                        student=actual["acceleration"],
                        request=actual["requested_acceleration"],
                        release=actual["acceleration"] - ref,
                        speed_mps=float(np.linalg.norm(state[0, 2:4])),
                        rear_offset_m=rear_offset(event.vehicle_dimensions),
                        **ctx,
                    )
                    verify_suffix(ep, prefix[uid], row)
                    continue
            prefix[uid].append(action)
            ep.observation, _, done, limit, _ = ep.environment.step(action)
            if not (done or limit):
                pending.append(ep)
        active = pending
    return list(rows.values())


def training_roster(replays=None):
    from ads.comparison.highD.safety_stream import physical

    if read(EXPANSION / "protocol.json") != protocol():
        raise ValueError("Training plan differs from the frozen extension")
    table = pd.read_csv(EXPANSION / "streams.csv")
    check_extension(table, prior_identities())
    original = pd.read_csv(DEST / "streams.csv")
    validate(original)
    records = pd.read_csv(DEST / "replays.csv")
    training = original.query("panel == 'training'").reset_index(drop=True)
    pd.testing.assert_frame_equal(records[training.columns], training)
    # Re-execute every previously qualified instance on today's implementation.
    prior = training.loc[records.accepted].copy()
    old_assets = (
        pd.read_csv(DEST / "independent/panel.csv")
        .query("panel == 'tail'")
        .assets.unique()
        .item()
    )
    if replays is None:
        latest = GeneratedInstance.load(CACHE / (table.instance.iat[0] + ".npz")).assets
        for index, uid in prior.instance.items():
            item = GeneratedInstance.load(CACHE / (uid + ".npz"))
            if json_hash(item.assets) != old_assets or any(
                item.assets.get(k) != v
                for k, v in latest.items()
                if k != "world_implementation"
            ):
                raise ValueError("Frozen student training assets changed")
            prior.at[index, "physical"] = physical(item)
    else:
        # The original roster predates physical hashes. The new replays record
        # these during collection so fitting never depends on the simulator cache.
        prior["physical"] = (
            replays.set_index("instance", verify_integrity=True)
            .loc[prior.instance, "physical"]
            .to_numpy()
        )
    prior["assets"] = old_assets
    full = pd.concat([prior, table], ignore_index=True)
    if not full[[*KEYS, "physical"]].nunique().eq(len(full)).all():
        raise ValueError("Repeated repair identity across student streams")
    return full


def collect_extension():
    table = training_roster()
    BANK.mkdir(exist_ok=True)
    path = EXPANSION / "replays.csv"
    records = []
    if path.exists():
        saved = pd.read_csv(path, float_precision="round_trip")
        pd.testing.assert_frame_equal(saved[table.columns], table.iloc[: len(saved)])
        if len(saved) == len(table):
            return
        records = saved.to_dict("records")
    cases = table.iloc[len(records) :].to_dict("records")
    with ProcessPoolExecutor(
        16, mp_context=get_context("spawn"), initializer=initialize
    ) as pool:
        for rows in pool.map(
            collect, [cases[j : j + 8] for j in range(0, len(cases), 8)]
        ):
            records.extend(rows)
            if len(records) % 128 == 0 or len(records) == len(table):
                tmp = path.with_suffix(".pending")
                pd.DataFrame(records).to_csv(tmp, index=False)
                tmp.replace(path)
                print(len(records), sum(r["accepted"] for r in records), flush=True)


if __name__ == "__main__":
    collect_extension()
