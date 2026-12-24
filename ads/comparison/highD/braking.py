"""Audit archived development and replay frozen pure weights on a separate development shard."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.common.environment import PolicyEnvironment
from ads.common.instances import GeneratedInstance, array_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.setup import REPO_ROOT, load_policy
from ads.common.world import FrozenWorldFactory
from ads.comparison.highD.challenge_pool import CACHE, OUT
from ads.comparison.highD.shield_attribution import Episode, plans
from ads.diffusion_planner.front_brake_policy import RULE, front_context, tracker_action
from ads.diffusion_planner.repair_cohorts import ARMS, OUTPUT, read, verify

SEED = 20260926
SOURCE = OUTPUT / "action_aligned"
FIT = SOURCE / "tracking_execution_retention"
REPORT = OUTPUT / "braking"
MODEL = "diffusion_planner"


def archive():
    panel = read(SOURCE / "student_replay_protocol.json")["panels"]["mixed_tail"][0]
    protected = SOURCE / "front_braking_preservation"
    table = pd.DataFrame(panel)[["instance_id", "root", "exogenous_sha256"]]
    assert len(table) == 1024 and table.nunique().eq(1024).all()
    for name, folder in [("pure", FIT), ("combined", protected)]:
        result = read(folder / "development_replay.json")["results"]["mixed_tail"]
        per = pd.DataFrame.from_dict(result["per_root"], orient="index").loc[table.root]
        if (
            not per.pairs.eq(1).all()
            or result["metrics"]["offroad"]["after"]
            or result["metrics"]["offroad"]["before"]
        ):
            raise ValueError(
                "Per-root collision alone cannot identify composite changes"
            )
        if "base" in table:
            np.testing.assert_array_equal(table.base, per.collision_original)
        table["base"] = per.collision_original.to_numpy()
        table[name] = per.collision_candidate.to_numpy()
    actions = pd.DataFrame(
        read(FIT / "protective_reached_actions.json")["observations"]
    )
    shield = pd.DataFrame(read(protected / "protective_reached_actions.json")["rows"])
    pd.testing.assert_frame_equal(actions, shield[actions.columns])
    shield["release_mps2"] = shield.corrected - shield.reference
    shield["closing_mps"] = shield.gap_m / shield.ttc_s
    shield["fallback"] = shield.protected.eq(shield.reference) & shield.corrected.ne(
        shield.reference
    )
    table = table.merge(
        shield.rename(columns={"instance": "instance_id"}),
        how="left",
        validate="one_to_one",
    )
    table["added"] = table.pure.gt(table.base)
    table.to_csv(REPORT / "archived_development.csv", index=False)
    print(
        "Archived",
        table[
            ["base", "pure", "combined", "added", "release_mps2", "ttc_s", "gap_m"]
        ].describe(),
    )
    print(pd.crosstab(table.added, table.frame.notna()))
    materials, coverage = [], []
    split = read(OUTPUT / "materials/split.json")
    shared = None
    for arm in ARMS:
        bank = read(verify(split["banks"][arm + "/training"]))
        stats = split["summary"][arm + "/training"]
        training = read(FIT / f"{arm}_training.json")
        if shared is not None and shared != training["retention_samplers"]:
            raise ValueError("Different keep exposures")
        shared = training["retention_samplers"]
        if stats["instances"] != len(bank) or sum(
            x["sequences"] for x in stats["coverage"]
        ) != len(bank):
            raise ValueError("Unreconciled training counts")
        for item in stats["coverage"]:
            coverage.append(
                dict(arm=arm, **{**item, "context": "|".join(item["context"])})
            )
        materials.append(
            {
                "arm": arm,
                "entries": len(bank),
                "roots": stats["roots"],
                "updates": training["updates"],
                "shared_sampling": True,
                "braking_visits": training["protective_braking_visits"],
                "reached_visits": training["reached_keep_visits"],
                "available": sum(Path(x["path"]).is_file() for x in bank),
            }
        )
    pd.DataFrame(materials).to_csv(REPORT / "materials.csv", index=False)
    pd.DataFrame(coverage).to_csv(REPORT / "training_context.csv", index=False)


def initialize():
    global models, factory
    torch.set_num_threads(1)
    refs = {"base": read(FIT / "protocol.json")["official"]}
    refs.update(
        {name: read(FIT / f"{name}_training.json")["candidate"] for name in ARMS}
    )
    models = {
        name: load_policy(MODEL, verify(ref), device="cuda")
        for name, ref in refs.items()
    }
    factory = FrozenWorldFactory(
        REPO_ROOT / "hierarchical_world_model/config.yaml", device="cpu"
    )


def execute(batch, *, audit=True, geometry=None, purpose="development"):
    items = []
    for row in batch:
        item = GeneratedInstance.load(CACHE / (row["instance"] + ".npz"))
        if (
            item.purpose != purpose
            or item.instance_hash != row["instance"]
            or item.root_sample_id != row["root"]
            or array_hash(item.event.exogenous_state.as_dict(), {}) != row["exogenous"]
        ):
            raise ValueError("Evaluation instance mismatch")
        items.append(item)
    outcomes, actions = [], []
    for name, model in models.items():
        active = []
        for item in items:
            stream = PolicyRandomContext(MODEL, SEED, purpose, item.instance_hash)
            env = PolicyEnvironment(
                MODEL, [item], factory, purpose=purpose, random_events=False
            )
            obs, info = env.reset()
            if env.initial_failure:
                raise ValueError("Invalid at entry")
            active.append(Episode(item, stream, env, obs, info))
        for step in range(30):
            if not active:
                break
            proposals = plans(model, active, step)
            original = (
                proposals
                if not audit or name == "base"
                else plans(models["base"], active, step)
            )
            pending = []
            for episode, (plan, _), (base, _) in zip(
                active, proposals, original, strict=True
            ):
                item, env = episode.instance, episode.environment
                key = {"instance": item.instance_hash, "arm": name}
                if audit:
                    state = episode.observation["scene"].states
                    context = front_context(item.event, state)
                    ref = tracker_action(item.event, state[0], base)["acceleration"]
                    actual = tracker_action(item.event, state[0], plan)["acceleration"]
                    ttc = context["ttc_s"]
                    trigger = bool(
                        ttc is not None
                        and ttc <= RULE["front_ttc_s"]
                        and ref <= -RULE["protective_deceleration_mps2"]
                        and actual - ref > RULE["release_margin_mps2"]
                    )
                    actions.append(
                        dict(
                            **key,
                            frame=step * 5,
                            base=ref,
                            actual=actual,
                            release=actual - ref,
                            would_retain=trigger,
                            **context,
                        )
                    )
                episode.observation, _, terminated, truncated, info = env.step(plan)
                if not (terminated or truncated):
                    pending.append(episode)
                    continue
                states = np.asarray(env.physics_states)
                slots = (
                    np.flatnonzero(
                        np.asarray(env.physics_diagnostics[-1]["collision_pairs"])[
                            0, 1:
                        ]
                    )
                    + 1
                )
                collision, offroad = info["collision"], info["offroad"]
                side = "flag_only" if collision else "none"
                if len(slots):
                    dx = states[-1, slots, 0] - states[-1, 0, 0]
                    side = (
                        "front"
                        if (dx > 0).all()
                        else "rear"
                        if (dx < 0).all()
                        else "mixed"
                    )
                if not np.isfinite(states).all() or not (
                    collision or offroad or len(states) == 150
                ):
                    raise ValueError("Incomplete development rollout")
                outcomes.append(
                    dict(
                        **key,
                        root=item.root_sample_id,
                        stream=episode.context.identity,
                        collision=collision,
                        offroad=offroad,
                        contact=side,
                        **(geometry(item, env) if geometry and side == "flag_only" else {}),
                        progress_m=states[-1, 0, 0] - states[0, 0, 0],
                    )
                )
            active = pending
        if active:
            raise ValueError("Unfinished episodes")
    return outcomes, actions


def replay():
    panel = pd.read_csv(OUT / "pool.csv").query("shard == 0")
    assert (
        len(panel) == 1024
        and panel[["instance", "root", "exogenous"]].nunique().eq(1024).all()
    )
    entries = panel.to_dict("records")
    results, actions = [], []
    with ProcessPoolExecutor(
        12, mp_context=get_context("spawn"), initializer=initialize
    ) as pool:
        for i, (rows, steps) in enumerate(
            pool.map(execute, [entries[j : j + 8] for j in range(0, len(entries), 8)])
        ):
            results.extend(rows)
            actions.extend(steps)
            if i % 8 == 0:
                print(i, len(results), flush=True)
    frame = pd.DataFrame(results)
    decisions = pd.DataFrame(actions)
    decisions.to_csv(
        REPORT / "shard_actions.csv.gz",
        index=False,
        float_format="%.8g",
        compression={"method": "gzip", "mtime": 0},
    )
    summary = decisions.groupby(["instance", "arm"]).agg(
        triggers=("would_retain", "sum"),
        max_release=("release", "max"),
        min_ttc=("ttc_s", "min"),
    )
    frame = frame.join(summary, on=["instance", "arm"], validate="one_to_one")
    base = frame[frame.arm == "base"][
        ["instance", "root", "stream", "collision", "offroad"]
    ]
    frame = frame.merge(
        base,
        on=["instance", "root", "stream"],
        suffixes=("", "_base"),
        validate="many_to_one",
    )
    assert len(frame) == 4096
    frame["added_collision"] = frame.collision & ~frame.collision_base
    frame.to_csv(REPORT / "shard_outcomes.csv", index=False)
    print(frame.groupby("arm")[["collision", "offroad", "added_collision"]].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    REPORT.mkdir(exist_ok=True)
    archive()
    if parser.parse_args().replay:
        replay()
