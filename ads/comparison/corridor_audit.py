"""Count altered NPC commands on a deterministic sample of frozen policy rollouts."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from hierarchical_world_model.rounD import world as round_world
from hierarchical_world_model.exid_ind import curved_world
from ads.comparison.frozen_safety import LANELET_RUNS, PROJECT_ROOT, lanelet_evidence


def record_changes(counts, name, delta):
    absolute = np.abs(delta)
    counts[f"{name}_actor_changes"] += np.any(absolute > 0., axis=-1).sum()
    counts[f"{name}_actor_changes_over_threshold"] += np.any(
        absolute >= np.array([.1, .02]), axis=-1
    ).sum()


class Monitor:
    def __init__(self, stack, domain):
        cls = round_world.World if domain == "rounD" else curved_world.CurvedWorld
        step = cls.step
        self.runs = defaultdict(list)
        self.active = None

        @wraps(step)
        def step_with_audit(world, *args, **kwargs):
            if not kwargs.get("external", False):
                raise ValueError("Audit requires the frozen external ADS executor")
            counts = Counter(npc_actor_frames=int(world.present[world.frame, 1:].sum()))
            self.active = counts
            try:
                result = step(world, *args, **kwargs)
            finally:
                self.active = None
            self.runs[id(world)].append(counts)
            return result

        stack.enter_context(patch.object(cls, "step", step_with_audit))
        module = round_world if domain == "rounD" else curved_world
        constrained = module.constrained_tracking

        @wraps(constrained)
        def track(graph, values, sizes, commands, controlled, settings):
            if 0 in controlled:
                raise ValueError("Ego entered the background corridor audit")
            before = commands[controlled].copy()
            constrained(graph, values, sizes, commands, controlled, settings)
            self.active["tracking_actor_calls"] += len(controlled)
            record_changes(self.active, "tracking", before - commands[controlled])

        stack.enter_context(patch.object(module, "constrained_tracking", track))
        if module is curved_world:
            corridor = module.corridor_control

            @wraps(corridor)
            def guard(graph, path, state, size, requested, settings, *, clearance=None):
                result = corridor(graph, path, state, size, requested, settings, clearance=clearance)
                self.active["corridor_actor_calls"] += 1
                record_changes(self.active, "corridor", requested - result.astype(requested.dtype))
                return result

            stack.enter_context(patch.object(module, "corridor_control", guard))

    def stats(self, world):
        frames = self.runs.pop(id(world), [])
        if len(frames) != world.frame:
            raise ValueError("Audit frame count disagrees with frozen executor")
        result = Counter()
        for frame in frames:
            result.update(frame)
        quantities = ("tracking_actor_calls", "tracking_actor_changes", "tracking_actor_changes_over_threshold",
                      "corridor_actor_calls", "corridor_actor_changes", "corridor_actor_changes_over_threshold",
                      "npc_actor_frames")
        return {name: result[name] for name in quantities} | dict(
            frames=len(frames),
            tracking_frames=sum(frame["tracking_actor_changes"] > 0 for frame in frames),
            corridor_frames=sum(frame["corridor_actor_changes"] > 0 for frame in frames),
            tracking_frames_over_threshold=sum(frame["tracking_actor_changes_over_threshold"] > 0 for frame in frames),
            corridor_frames_over_threshold=sum(frame["corridor_actor_changes_over_threshold"] > 0 for frame in frames),
            changed_frames=sum((frame["tracking_actor_changes"] + frame["corridor_actor_changes"]) > 0 for frame in frames),
        )


def row_for(monitor, world, meta, arm, expected):
    collision = any(0 in pair for pair in world.collision_pairs)
    if (world.frame, collision, bool(world.offroad[0])) != (
        expected["physical_steps"], bool(expected["collision"]), bool(expected["offroad"])
    ):
        raise ValueError(f"Audit replay differs from frozen endpoint at {arm}/{meta['instance_id']}")
    return dict(instance_id=meta["instance_id"], cohort=meta["source"], arm=arm, **monitor.stats(world))


def exid(monitor, device):
    from ads.common.new_ads_admission import world_assets
    from ads.carl.exiD import independent_evaluation as ex
    from ads.carl.exiD.highway_history import ROOT
    from normalizing_flow.exid_ind.curved_conditions import Observations

    _, frozen, _ = lanelet_evidence("exiD")
    weights, seal, refs = ex.open_seal(ROOT, "repair")
    obs = Observations("exiD", ex.WORLD)
    assets = world_assets(obs)
    oracle = {name: table.set_index("instance_id") for name, table in zip(ex.ARMS, frozen.values(), strict=True)}
    selected = set(frozen["Official"].groupby("source").sample(n=32, random_state=20260926).instance_id)
    entries = list(ex.cases("carl", obs, seal, refs, selected.__contains__))
    if len(entries) != len(selected):
        raise ValueError("Missing exiD corridor audit pairs")
    for arm in ex.ARMS:
        policy = ex.CaRLLanelet(device, checkpoint=weights[arm])
        worlds = ex.simulate_worlds(entries, assets, policy, "final_test")
        for world, (meta, *_) in zip(worlds, entries, strict=True):
            if not meta["eligible"]:
                monitor.stats(world)
                continue
            yield row_for(monitor, world, meta, arm, oracle[arm].loc[meta["instance_id"]])


def roundabout(monitor, device):
    from ads.flow_planner.rounD import independent_evaluate as independent

    cases = independent.execution()
    torch.set_num_threads(1)
    for arm in independent.ARM_NAMES:
        policy = independent.load_policy(arm, device)
        for layer in independent.GROUPS:
            reference = independent.DEST / f"{arm}_{layer}.csv"
            if layer == "recorded":
                reference = independent.DEST / "measured_history" / arm / reference.name
            oracle = pd.read_csv(reference).set_index("instance_id").rename(columns={"terminal_frame": "physical_steps"})
            # Keep the same two complete batches in every arm.
            starts = np.arange(0, len(cases[layer]), independent.BATCH)
            groups = sorted(np.random.default_rng(20260926).choice(starts[:-1], 2, replace=False))
            for start in groups:
                entries = [independent.load_entry(case) for case in cases[layer][start:start + independent.BATCH]]
                histories = {id(scene): item["history"] for item, scene, _ in entries}
                for item, _, _ in entries:
                    item.update(policy_mode=independent.MODE, policy_seed=independent.SEED, policy_random_id=item["instance_id"])

                def factory(scene, ref, assets):
                    return independent.make_world(scene, ref, assets, history=histories[id(scene)] if layer == "recorded" else None)

                worlds, _ = independent.rollout_policy(entries, independent.world_setup()[0], policy, world_factory=factory,
                                                       observer=independent.observe, tracker_factory=independent.NativeTracker)
                for world, (meta, *_) in zip(worlds, entries, strict=True):
                    yield row_for(monitor, world, meta, arm, oracle.loc[meta["instance_id"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("rounD", "exiD"))
    parser.add_argument("--device")
    args = parser.parse_args()
    dataset = args.dataset
    torch.set_num_threads(1)
    if dataset == "rounD":
        output = PROJECT_ROOT / "results/ads/rounD/flow_planner/independent"
    else:
        output = PROJECT_ROOT / "results/ads" / dataset / LANELET_RUNS[dataset][0] / "independent"
    with ExitStack() as stack, threadpool_limits(limits=1):
        monitor = Monitor(stack, dataset)
        run = {"exiD": exid, "rounD": roundabout}[dataset]
        rows = pd.DataFrame(run(monitor, args.device or ("cpu" if dataset == "exiD" else "cuda")))
    totals = rows.assign(changed_instances=rows.changed_frames.gt(0)).groupby(["arm", "cohort"]).agg(
        instances=("instance_id", "size"), changed_instances=("changed_instances", "sum"),
        **{key: (key, "sum") for key in rows.columns[3:]})
    totals["changed_windows_fraction"] = totals.changed_instances / totals.instances
    totals["changed_frame_fraction"] = totals.changed_frames / totals.frames
    totals["changed_npc_actor_frame_fraction"] = (
        totals.tracking_actor_changes + totals.corridor_actor_changes) / totals.npc_actor_frames
    rows.to_csv(output / "corridor_audit_windows.csv", index=False)
    totals.to_csv(output / "corridor_audit_summary.csv", float_format="%.9g")


if __name__ == "__main__":
    main()
