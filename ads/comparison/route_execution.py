"""Execute the selected development roots and recheck safe responses in their own traffic worlds."""

import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import highway_base, highway_witness
from ads.carl.lanelet import CaRLLanelet
from ads.common.cross_domain_evaluate import assess_final_world
from ads.common.native_repair_world import execute
from ads.common.new_ads_admission import world_assets
from ads.comparison.route_challenge import (
    ADS,
    CURVED,
    entries,
    frozen_selection,
    roster,
)
from ads.flow_planner.rounD import budgeted_search, conditional_repair
from ads.flow_planner.rounD.initial_states import outcome, run_ads
from ads.flow_planner.rounD.rollout import save_rollout
from ads.vector_planner.inD import (
    conditional,
    data,
    development,
    repair,
    search,
    witnesses,
)
from ads.vector_planner.inD.world import rollout
from process_dataset.shared.recording_split import sha256

ARMS = ("uniform", "risk_only", "reserve")


def round_rows(batch, policy, verify_failures):
    for meta, _, _ in batch:
        meta["policy_random_id"] = meta["instance_id"]
    worlds = run_ads(batch, policy)
    for (meta, _, _), world in zip(batch, worlds, strict=True):
        row = outcome(meta, world)
        summary = world.summary()
        if verify_failures and row["terminal"] is not None and world.frame > 1 and row["background_valid"]:
            with TemporaryDirectory() as tmp:
                save_rollout(Path(tmp) / "official.npz", world)
                item = {k: v for k, v in meta.items() if k != "history"}
                row = budgeted_search.check_witness((item, row, tmp, budgeted_search.WITNESS_CAP))
        yield dict(
            instance=meta["instance_id"],
            collision=summary["collision"],
            offroad=summary["offroad"],
            progress_m=summary["progress_m"],
            physics_steps=world.frame,
            clean=row["background_valid"],
            verified=row["qualified_failure"],
            response=row.get("response_family"),
            witness_steps=row["witness_steps"],
            attempts=row.get("witness_trials", 0),
        )


def lane_rows(batch, domain, policy, assets, verify_failures):
    if domain == "exiD":
        worlds = []
        for item in batch:
            world, decisions = execute(item, assets, policy)
            if any(d["fallback"] for d in decisions):
                raise ValueError("CaRL fallback")
            worlds.append(world)
    else:
        worlds = rollout(batch, assets, policy)
    for entry, world in zip(batch, worlds, strict=True):
        row = assess_final_world({}, world, domain)
        found, kind, attempts, spent = {}, None, [], 0
        if verify_failures and row["violation"] and row["world_valid_prefix"] and world.frame > 1:
            verify = (
                highway_witness.verify
                if domain == "exiD"
                else (witnesses.find if row["collision"] else search.geometry_witness)
            )
            found, kind, attempts, spent = verify(entry, assets, world, 2400)
        yield dict(
            instance=entry[0]["instance_id"],
            collision=row["collision"],
            offroad=row["offroad"],
            progress_m=row["progress_m"],
            physics_steps=world.frame,
            clean=row["world_valid_prefix"],
            reproduced=any(a["safe"] and a["replay_steps"] > 0 for a in attempts),
            verified=bool(found),
            response=kind,
            witness_steps=spent,
            attempts=len(attempts),
        )


def cutoff_panels(domain, pool):
    """The original cutoff can select additional instances from the same blocks."""
    selected = pool[pool[list(ARMS)].any(axis=1)]
    previous = frozen_selection(domain, pool) if domain != "rounD" else pool.iloc[:0]
    return selected, previous


def save_execution(path, table, other_ids, *, previous_cutoff):
    """Replace only this cutoff's rows, retaining the other batch verbatim."""
    with (path.parent / "selection.csv").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            saved = pd.read_csv(path, dtype=str, keep_default_na=False)
            current, other = set(table.instance), set(other_ids)
            if (
                not saved.columns.equals(table.columns)
                or not saved.instance.is_unique
                or set(saved.instance) not in (current, other, current | other)
            ):
                raise ValueError(f"Unexpected challenge roster in {path}")
            retained = saved[saved.instance.isin(other)]
            if not retained.policy.eq(table.policy.iloc[0]).all():
                raise ValueError("Different policy weights across cutoffs")
            if not retained.empty:
                parts = (retained, table) if previous_cutoff else (table, retained)
                table = pd.concat(parts, ignore_index=True)
        pending = path.with_suffix(".pending")
        table.to_csv(pending, index=False)
        pending.replace(path)


def run(domain, policy_name, *, previous_cutoff=False):
    if previous_cutoff and domain == "rounD":
        raise ValueError("Only exiD and inD have a second cutoff")
    index = ("base", "keep", "repaired").index(policy_name)
    verify_failures = index == 0
    torch.set_num_threads(1)
    directory = ADS / domain / "challenge"
    pool = pd.read_csv(directory / "selection.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(pool, roster(domain))
    current, previous = cutoff_panels(domain, pool)
    extra = previous[~previous.instance.isin(current.instance)]
    selected, other = (extra, current) if previous_cutoff else (current, extra)
    if selected.empty:
        return
    chosen = set(selected.instance)
    cases = [item for item in entries(domain) if item[0]["instance_id"] in chosen]
    if len(cases) != len(chosen):
        raise ValueError("Incomplete roster")
    if domain == "rounD":
        arm = conditional_repair.ARM_NAMES[index]
        digest = conditional_repair.release()[0][arm]
        policy = conditional_repair.load_policy(arm, "cuda")
    else:
        arm = repair.ARMS[index]
        if domain == "exiD":
            weights = highway_base.arm_weight(highway_base.ROOT, "repair", arm)
            policy = CaRLLanelet("cuda", checkpoint=weights)
            obs = data.Observations(domain, highway_base.WORLD)
        else:
            release = data.read(development.OUTPUT / "release.json")
            weights = development.candidate(release["seed"], release["selected_update"], arm)
            policy = conditional.load_policy("cuda", weights)
            obs = data.Observations(domain, data.WORLD)
        digest = sha256(weights)
        assets = world_assets(obs)
    rows = []
    for start in range(0, len(cases), 16):
        batch = cases[start : start + 16]
        rows.extend(
            round_rows(batch, policy, verify_failures)
            if domain == "rounD"
            else lane_rows(batch, domain, policy, assets, verify_failures)
        )
        print(domain, len(rows), "/", len(cases), flush=True)
    table = pd.DataFrame(rows)
    table["violation"] = table.collision | table.offroad
    if (
        set(table.instance) != chosen
        or not table.instance.is_unique
        or (table.verified & ~(table.violation & table.clean & table.physics_steps.gt(1))).any()
        or not np.isfinite(table.progress_m).all()
    ):
        raise ValueError("Inconsistent execution")
    table["policy"] = digest
    if verify_failures:
        if "reproduced" in table and (table.verified & ~table.reproduced).any():
            raise ValueError("A verified case lacks a reproduced response")
        filename = "execution.csv"
    else:
        filename = f"{policy_name}.csv"
        table = table[
            [
                "instance",
                "collision",
                "offroad",
                "progress_m",
                "physics_steps",
                "clean",
                "violation",
                "policy",
            ]
        ]
    save_execution(directory / filename, table, other.instance, previous_cutoff=previous_cutoff)
    if previous_cutoff:
        return
    measured = selected.merge(table, on="instance", validate="one_to_one")
    for arm in ARMS:
        g = measured[measured[arm]]
        print(arm, len(g), g.violation.sum(), g.verified.sum() if verify_failures else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=CURVED)
    parser.add_argument("policy", nargs="?", default="base", choices=("base", "keep", "repaired"))
    parser.add_argument(
        "--previous-cutoff", action="store_true", help="Execute only missing old-cutoff choices"
    )
    args = parser.parse_args()
    run(args.domain, args.policy, previous_cutoff=args.previous_cutoff)
