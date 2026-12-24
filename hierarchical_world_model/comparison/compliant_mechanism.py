"""Frozen common scenarios. Keep full physical trajectories in memory only per batch."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.comparison import paired_mechanism as source
from ads.comparison.highD import continuation_modes as continuation
from ads.comparison.highD.reference_risk import probe_risk
from ads.comparison.protocol import SEED, freeze, sha256
from ads.comparison.quota_scale import scales
from ads.comparison.quota_spectrum import classify_full_spectrum
from ads.comparison.risk_challenge import levels, reference_envelope
from hierarchical_world_model.comparison import compliant_validation as val

panel = source.panel
COUNTS = (
    "checks",
    "adjustments",
    "cf_triggers",
    "preexisting",
    "entry_deadlock",
    "entry_anomalies",
)


def straight(items, policy):
    high = panel.joint.high
    agent = (
        continuation.student()
        if policy == "B"
        else high.policy(panel.planner, "official" if policy == "Base" else policy)
    )
    for episode in high.evaluate(
        items, panel.planner, agent, high.Factory("Emp", panel.threshold)
    ):
        row, _, switches = panel.high_audit.describe(episode, "Emp")
        assert row["policy_stream"] == panel.streams[row["instance"]]
        row["physical_steps"] = row["steps"]
        world = episode.environment.world
        slots = np.flatnonzero(episode.instance.event.valid)
        events = np.argwhere(switches[:, slots[1:] - 1]) + [0, 1]
        trace = panel.snapshot(
            high.world_data(episode.environment, episode.instance.event), events
        )
        partner = row["unique_overlap_slot"]
        if partner < 0:
            partner = row["unique_crashed_slot"]
        target = np.flatnonzero(slots == partner)
        yield row, trace, world.controller, int(target[0]) if len(target) else -1


def curved(items):
    domain = panel.domain
    lane = panel.joint.lane
    if domain == "rounD":
        traffic = panel.joint.traffic
        with panel.monitor("Emp", panel.threshold):
            worlds = traffic.initial.run_ads(items, traffic.policy("Base"))
            pairs = [
                (traffic.evaluate(item, world, False), world)
                for item, world in zip(items, worlds, strict=True)
            ]
    else:
        pairs = []
        with lane.lane_mode(
            "Emp", panel.threshold, lane.native, lane.hw, lane.lw, lane.vector
        ):
            for item in items:
                world = lane.execute(
                    domain, item, panel.assets, lane.policy(domain, "Base")
                )
                row = lane.original.assess_final_world({}, world, domain)
                row["instance"] = item[0]["instance_id"]
                pairs.append((row, world))
    for row, world in pairs:
        targets = [j for i, j in world.collision_pairs if i == 0]
        yield row, panel.curved_snapshot(world), world, (
            targets[0] if len(targets) == 1 else -1
        )


def slot_time(trace, target):
    return next((int(f) for f, i in trace["handover"] if i == target), -1)


def measure(result, trace, counter, target, emp):
    row = {k: result[k] for k in panel.FIELDS}
    assert row["violation"] == (row["collision"] or row["offroad"])
    counts = getattr(counter, "m2_counts", np.zeros(len(COUNTS), int))
    row.update(zip(COUNTS, counts, strict=True))
    events = trace["handover"]
    assert len(set(events[:, 1])) == len(events)
    # Count the first autonomous command as transfer. Later autonomous ticks
    # are outside the at-risk denominator of reference control decisions.
    stride = 1 if panel.domain == "highD" else 5
    live = trace["visible"][:-1:stride, 1:].copy()
    for f, i in events:
        live[f // stride + 1 :, i - 1] = False
    row.update(
        handovers=len(events),
        opportunities=live.sum(),
        target=target,
        first=events[:, 0].min(initial=999),
        target_at=slot_time(trace, target),
    )
    assert row["opportunities"] >= row["handovers"] + row["adjustments"]
    if emp is not None:
        row.update(emp_target_at=slot_time(emp, target), **panel.prefix(emp, trace))
    return row


def execute(group, worker, workers):
    torch.set_num_threads(1)
    domain, planner = panel.GROUPS[group]
    dest = val.folder(domain)
    rule = val.chosen(domain)
    cases, roster = source.inputs(group)
    width = {"highD": 16, "rounD": 8}.get(domain, 1)
    out = dest / planner
    old = panel.joint.PANELS[domain, planner]
    arms = [(arm, config, "Base") for arm, config in val.settings(rule).items()]
    if group == "diffusion_planner":
        arms.extend((rule.arm, rule, p) for p in ("conservative", "B"))
        spec = panel.joint.lane.read(continuation.OUT / "protocol.json")
        assert sha256(continuation.student_gate.checkpoints()["B"]) == spec["weights"]
        assert (
            sha256(panel.joint.high.paths(planner)["conservative"])
            == panel.joint.lane.read(old / "execution.json")["deployments"][
                "conservative"
            ]
        )
    bounds = scales(domain)["evt"]
    u = float(levels(domain)[0].u)
    freeze(
        out / "design.json",
        dict(
            seed=SEED,
            group=group,
            batch=width,
            roots=1024,
            rule=sha256(dest / "rule.json"),
            source=sha256(Path(__file__)),
            roster=sha256(old / "outcomes.csv.gz"),
            original=sha256(old / "execution.json"),
            policies=[[a, p] for a, _, p in arms],
            late="new collision with later handover to same actor than Emp",
            missed="new collision without prior handover to collision actor",
            denominator="visible untransferred neighbour decisions including transfer tick",
            u=u,
            limits=[float(x) if np.isfinite(x) else None for x in bounds],
        ),
    )
    keys = list(cases)
    assert 0 <= worker < workers
    t0 = perf_counter()
    for start in range(worker * width, len(keys), workers * width):
        path = out / f"{start:04}.csv"
        if path.is_file():
            continue
        batch = keys[start : start + width]
        items = [source.load(domain, cases[k], roster.at[k, "root"]) for k in batch]
        risks = (
            probe_risk(items)
            if domain == "highD"
            else [reference_envelope(x[1], x[2]) for x in items]
        )
        labels = classify_full_spectrum(risks, "tail", u, bounds)
        rows = []
        reference = {}
        for name, config, policy in arms:
            with val.gate(domain, config, lambda *args: None):
                begin = perf_counter()
                results = list(
                    straight(items, policy) if domain == "highD" else curved(items)
                )
                duration = perf_counter() - begin
            assert sorted(batch) == sorted(x[0]["instance"] for x in results)
            for result, trace, counter, target in results:
                key = result["instance"]
                i = batch.index(key)
                row = measure(
                    result,
                    trace,
                    counter,
                    target,
                    reference.get(key) if policy == "Base" else None,
                )
                if name == "Emp":
                    reference[key] = trace
                    row["archive_match"] = all(
                        row[k] == roster.at[key, "Emp_" + k]
                        for k in panel.FIELDS
                        if k != "progress_m"
                    )
                rows.append(
                    dict(
                        instance=key,
                        root=roster.at[key, "root"],
                        arm=name,
                        policy=policy,
                        risk=risks[i],
                        band=labels[i],
                        batch_share_s=duration / width,
                        **row,
                    )
                )
        temp = path.with_suffix(".pending")
        pd.DataFrame(rows).to_csv(temp, index=False)
        temp.replace(path)
        print(group, start, round(perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    execute(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
