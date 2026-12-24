"""Paired block contrasts and same-world checks for the highD development experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from ads.common.expert import Candidate, execute_candidate
from ads.common.instances import GeneratedInstance, file_hash
from ads.common.setup import REPO_ROOT
from ads.common.world import FrozenWorldFactory
from ads.comparison.highD.challenge import ARMS, CACHE, MODELS, OUT
from hierarchical_world_model.src.scene_geometry import initial_state_geometry
from process_dataset.shared.recording_split import SEED


def start_worker():
    global factory
    torch.set_num_threads(1)
    factory = FrozenWorldFactory(REPO_ROOT / "hierarchical_world_model/config.yaml", device="cpu")


def check_response(uid):
    """Keep identity and noise fixed. The candidate controller starts at the initial tick."""
    item = GeneratedInstance.load(CACHE / f"{uid}.npz")
    if item.instance_hash != uid or item.purpose != "development":
        raise ValueError("Only a development instance can be checked")
    event = item.event
    lane = event.geometry.nearest_lane(event.initial_states[0, :2])
    speed = float(np.linalg.norm(event.initial_states[0, 2:4]))
    candidates = [Candidate(lane, float(np.clip(speed + d, 0, 45))) for d in (0, 4, -6, -12)]
    for direction in (-1, 1):
        side = event.geometry.adjacent_lane(lane, direction)
        if side is not None:
            candidates.extend([Candidate(side, max(0.0, speed + d)) for d in (0, -4)])
    traces = []
    for i, candidate in enumerate(candidates):
        execution = execute_candidate(item, factory, candidate)
        passed = bool(
            execution.success
            and execution.progress > 0
            and len(execution.controls) == len(event.soft_reference)
        )
        traces.append(
            dict(
                instance=uid,
                attempt=i,
                lane=candidate.lane_id,
                speed=candidate.speed,
                progress_m=execution.progress,
                steps=len(execution.controls),
                verified=passed,
            )
        )
        if passed:
            break
    return traces


def contact_details(trace):
    """A crash flag may be present without geometric overlap at the terminal tick."""
    pairs = trace["diagnostic_collision_pairs"][-1, 0, 1:]
    result = dict(
        ego_pair=bool(pairs.any()),
        behind=False,
        partner=None,
        initial_speed_difference_mps=None,
        ego_speed_change_mps=None,
        npc_speed_change_mps=None,
        npc_owned_before=None,
        npc_changed_before=None,
    )
    if not pairs.any():
        return result
    states = trace["states"]
    slots = np.flatnonzero(pairs) + 1
    result["behind"] = bool((states[-1, slots, 0] < states[-1, 0, 0]).any())
    if len(slots) == 1:
        slot = int(slots[0])
        # Exclude the terminal step so that contact cannot itself cause the speed change.
        speeds = np.linalg.norm(states[[0, -2], :, 2:4], axis=2)
        result.update(
            partner=slot,
            initial_speed_difference_mps=speeds[0, slot] - speeds[0, 0],
            ego_speed_change_mps=speeds[1, 0] - speeds[0, 0],
            npc_speed_change_mps=speeds[1, slot] - speeds[0, slot],
            npc_owned_before=bool(trace["diagnostic_takeover_owned"][:-1, slot - 1].any()),
            npc_changed_before=bool(trace["diagnostic_takeover_motion_changed"][:-1, slot - 1].any()),
        )
    return result


def trace_details(r, algorithm):
    path = CACHE / algorithm / (r.instance + ".npz")
    item = GeneratedInstance.load(CACHE / (r.instance + ".npz"))
    if file_hash(path) != r.trace:
        raise ValueError("Trace identity mismatch")
    with np.load(path) as f:
        states = f["states"]
        if len(states) != r.physics_steps + 1:
            raise ValueError("Timing mismatch")
        flags = initial_state_geometry(
            states[:-1], item.event.valid, item.event.vehicle_dimensions, item.event.geometry
        )
        clear = not (flags.any() or f["diagnostic_crashed"][:-1].any() or f["diagnostic_offroad"][:-1].any())
        if r.collision != f["diagnostic_crashed"][-1, 0] or r.offroad != f["diagnostic_offroad"][-1, 0]:
            raise ValueError("Terminal event differs from the execution table")
        return dict(prefix_clear=clear, **contact_details(f))


def paired_effect(old, new):
    delta = new.astype(int) - old.astype(int)
    down, up = int((delta < 0).sum()), int((delta > 0).sum())
    n = len(delta)
    draws = np.random.default_rng(SEED).multinomial(n, [down / n, up / n, (n - up - down) / n], size=10000)
    lo, hi = np.quantile((draws[:, 1] - draws[:, 0]) * 100 / n, [0.025, 0.975])
    return dict(
        gained=up,
        lost=down,
        delta_pp=delta.mean() * 100,
        lo_pp=lo,
        hi_pp=hi,
        exact_p=binomtest(up, up + down).pvalue if up + down else 1.0,
    )


def report(folder):
    panel = pd.read_csv(folder / "selection.csv")
    outcomes = {}
    for model, path in MODELS.items():
        observed = pd.read_csv(folder / f"{model}.csv")
        if set(observed.policy) != {file_hash(REPO_ROOT / path)} or set(observed.instance) != set(
            panel.instance
        ):
            raise ValueError("Incomplete outcome table or changed weights")
        details = [
            trace_details(r, model) if r.violation else dict(prefix_clear=False, ego_pair=False, behind=False)
            for r in observed.itertuples()
        ]
        observed = observed.join(pd.DataFrame(details))
        outcomes[model] = panel.merge(observed, on="instance", validate="many_to_one")
    failures = sorted({x for rows in outcomes.values() for x in rows.loc[rows.violation, "instance"]})
    with ProcessPoolExecutor(
        max_workers=10, mp_context=get_context("spawn"), initializer=start_worker
    ) as pool:
        results = list(pool.map(check_response, failures))
    checks = pd.DataFrame([row for batch in results for row in batch])
    checks.to_csv(folder / "response_checks.csv", index=False)
    verified = set(checks.loc[checks.verified, "instance"])
    contrasts, summary = [], []
    for model, rows in outcomes.items():
        rows["first_tick"] = rows.violation & rows.physics_steps.le(1)
        rows["verified"] = rows.violation & rows.instance.isin(verified)
        rows["screened"] = rows.verified & rows.prefix_clear & ~rows.first_tick
        rows["rear_context"] = rows.collision & rows.interaction_type.str.startswith("rear")
        rows["flag_only"] = rows.collision & ~rows.ego_pair
        rows["strict"] = rows.screened & (rows.offroad | (rows.collision & rows.ego_pair))
        rows["strict_excluding_behind"] = rows.strict & ~rows.behind
        rows.loc[
            rows.violation,
            [
                "block",
                "arm",
                "instance",
                "interaction_type",
                "physics_steps",
                "first_tick",
                "prefix_clear",
                "verified",
                "screened",
                "flag_only",
                "ego_pair",
                "behind",
                "strict",
                "partner",
                "initial_speed_difference_mps",
                "ego_speed_change_mps",
                "npc_speed_change_mps",
                "npc_owned_before",
                "npc_changed_before",
            ],
        ].to_csv(folder / f"{model}_checks.csv", index=False)
        for arm in ARMS:
            a = rows.loc[rows.arm.eq(arm)].set_index("block", verify_integrity=True).sort_index()
            summary.append(
                dict(
                    ads=model,
                    arm=arm,
                    blocks=len(a),
                    fallback=a.fallback.sum(),
                    rate_pct=100 * a.violation.mean(),
                    mean_progress=a.progress_m.mean(),
                    **{
                        key: int(a[key].sum())
                        for key in [
                            "violation",
                            "collision",
                            "offroad",
                            "rear_context",
                            "flag_only",
                            "strict",
                            "strict_excluding_behind",
                            "first_tick",
                            "verified",
                            "screened",
                            "npc_collision",
                            "stalled",
                            "physics_steps",
                        ]
                    },
                )
            )
        for endpoint in [
            "violation",
            "collision",
            "offroad",
            "screened",
            "strict",
            "strict_excluding_behind",
        ]:
            matrix = rows.pivot(index="block", columns="arm", values=endpoint)
            if matrix.isna().any().any() or set(matrix) != set(ARMS):
                raise ValueError("Incomplete paired block")
            for baseline in ARMS[:2]:
                contrasts.append(
                    dict(
                        ads=model,
                        endpoint=endpoint,
                        comparator=baseline,
                        **paired_effect(matrix[baseline].to_numpy(), matrix["reserve"].to_numpy()),
                    )
                )
    pd.DataFrame(contrasts).to_csv(folder / "contrasts.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(folder / "summary.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicate", action="store_true")
    report(OUT / "replication" if parser.parse_args().replicate else OUT)
