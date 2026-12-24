"""Collect the first eligible state per root on A and Base prefixes, without a shield."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.common.cross_domain_admission import atomic_json, locked
from ads.common.instances import GeneratedInstance, array_hash, file_hash
from ads.common.nuplan.features import rear_offset
from ads.common.setup import REPO_ROOT, load_policy
from ads.common.world import FrozenWorldFactory
from ads.comparison.highD import student_anchors as replay
from ads.comparison.highD.braking import CACHE, MODEL, plans
from ads.comparison.highD.early_stream import ARMS, DEST, checked, original
from ads.diffusion_planner.front_brake_policy import RULE, front_context, tracker_action


def initialize(arm):
    torch.set_num_threads(1)
    paths = original()
    # Each process serves a single arm. Reuse the exact Base branch and label checks.
    replay.BANK = DEST / arm / "anchors"
    replay.teacher = load_policy(MODEL, paths["base"], device="cuda")
    replay.student = (
        load_policy(MODEL, paths["A"], device="cuda") if arm == "B" else replay.teacher
    )
    replay.factory = FrozenWorldFactory(
        REPO_ROOT / "hierarchical_world_model/config.yaml", device="cpu"
    )


def collect(batch):
    active, rows, prefix = [], {}, {}
    for item in batch:
        uid = item["instance"]
        path = CACHE / (uid + ".npz")
        sample = GeneratedInstance.load(path)
        if (
            file_hash(path) != item["file_sha256"]
            or sample.instance_hash != uid
            or sample.root_sample_id != item["root"]
            or sample.purpose != "repair"
            or array_hash(sample.event.exogenous_state.as_dict(), {})
            != item["exogenous"]
        ):
            raise ValueError("Wrong training instance")
        ep = replay.episode(sample)
        if ep.context.identity != item["stream"]:
            raise ValueError("Wrong policy stream")
        active.append(ep)
        rows[uid] = dict(
            **item,
            accepted=False,
            replays=0,
            collect_steps=0,
            replay_steps=0,
            replay_seconds=0.0,
            closing_frames=0,
        )
        prefix[uid] = []
    for step in range(25):
        if not active:
            break
        pending = []
        for ep, (action, _) in zip(
            active, plans(replay.student, active, step), strict=True
        ):
            uid = ep.instance.instance_hash
            row = rows[uid]
            event = ep.instance.event
            state = ep.observation["scene"].states
            ctx = front_context(event, state)
            if (
                step
                and ctx["ttc_s"] is not None
                and ctx["ttc_s"] <= RULE["front_ttc_s"]
            ):
                row["closing_frames"] += 1
                ((base_plan, _),) = plans(replay.teacher, [ep], step)
                ref = tracker_action(event, state[0], base_plan)["acceleration"]
                if row["arm"] == "D":
                    action = base_plan
                actual = tracker_action(event, state[0], action)
                release = actual["acceleration"] - ref
                if ref <= -RULE["protective_deceleration_mps2"] and (
                    row["arm"] == "D" or release > RULE["release_margin_mps2"]
                ):
                    row.update(
                        frame=step * 5,
                        acceleration=ref,
                        prefix_action=actual["acceleration"],
                        request=actual["requested_acceleration"],
                        release=release,
                        speed_mps=float(np.linalg.norm(state[0, 2:4])),
                        rear_offset_m=rear_offset(event.vehicle_dimensions),
                        **ctx,
                    )
                    start = perf_counter()
                    replay.verify_suffix(ep, prefix[uid], row)
                    row["replay_seconds"] = perf_counter() - start
                    row["replay_steps"] = 2 * (row["frame"] + row["steps"])
                    continue
            prefix[uid].append(action)
            ep.observation, _, done, limit, _ = ep.environment.step(action)
            row["collect_steps"] = len(ep.environment.physics_controls)
            if not (done or limit):
                pending.append(ep)
        active = pending
    return list(rows.values())


def acquire(arm, table):
    path = DEST / arm / "replays.csv"
    if path.exists():
        return
    (path.parent / "anchors").mkdir(parents=True, exist_ok=True)
    cases = table.assign(arm=arm).to_dict("records")
    start = perf_counter()
    records = []
    with ProcessPoolExecutor(
        16, mp_context=get_context("spawn"), initializer=initialize, initargs=(arm,)
    ) as pool:
        for i, rows in enumerate(
            pool.map(collect, [cases[j : j + 8] for j in range(0, len(cases), 8)]), 1
        ):
            records.extend(rows)
            if i % 16 == 0:
                print(
                    arm, len(records), sum(x["accepted"] for x in records), flush=True
                )
    elapsed = perf_counter() - start
    result = pd.DataFrame(records)
    result["arm_wall_s"] = elapsed
    result.to_csv(path, index=False, mode="x")
    print(arm, elapsed, result.groupby(["replays", "accepted"]).size(), flush=True)


if __name__ == "__main__":
    with locked(DEST / "acquire.lock"):
        training = checked().query("panel == 'training'")
        atomic_json(
            DEST / "acquisition.json",
            {
                "seal": file_hash(DEST / "seal.json"),
                "workers": 16,
                "batch": 8,
                "runner": file_hash(Path(__file__)),
                "replay": file_hash(Path(replay.__file__)),
            },
        )
        for arm in ARMS:
            acquire(arm, training)
