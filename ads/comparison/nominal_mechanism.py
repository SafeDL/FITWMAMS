"""Reconstruct the Base mechanism triples without modifying historical panel files."""

import argparse
from multiprocessing import get_context
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ads.comparison import joint_mechanism as joint
from ads.comparison.highD import nominal_base_audit as high_audit
from ads.comparison.protocol import TABLES
from ads.comparison.response_sensitivity import prefix
from ads.flow_planner.rounD.diagnostic_search import monitor
from hierarchical_world_model.comparison.nominal import clearance

GROUPS = {
    planner if domain == "highD" else domain: (domain, planner)
    for domain, planner in joint.PANELS
}
FIELDS = (
    "world_valid_prefix",
    "violation",
    "collision",
    "offroad",
    "physical_steps",
    "progress_m",
)
MODES = ("Emp", "Nom", "Det")


def snapshot(w, events):
    n = w.frame
    return {
        "states": w.trace[: n + 1],
        "visible": w.present[: n + 1],
        "commands": w.commands[:n],
        "handover": np.asarray(events, dtype=int).reshape(-1, 2),
        "size": w.size,
    }


def compare(emp, other):
    result = prefix(emp, other)
    common = min(len(x["commands"]) for x in (emp, other))
    mask = emp["visible"][:common, 1:] & other["visible"][:common, 1:]
    actions = [x["commands"][:common, 1:] for x in (emp, other)]
    delta = np.abs(actions[0] - actions[1])
    changed = np.argwhere(mask & (delta > 1e-6).any(2))
    result["common_steps"] = common
    result["action_at"] = int(changed[0, 0]) if len(changed) else None
    result["action_slot"] = int(changed[0, 1]) + 1 if len(changed) else None
    result["max_accel_diff"] = delta[..., 0][mask].max(initial=0.0)
    only = {tuple(x) for x in emp["handover"]} ^ {tuple(x) for x in other["handover"]}
    if only:
        frame, slot = min(only)
        assert result["split_at"] == frame
        result["split_slot"] = slot
        for name, record in [("emp", emp), ("other", other)]:
            result[name + "_switched"] = (frame, slot) in map(tuple, record["handover"])
            gap = clearance(
                SimpleNamespace(states=record["states"]), slot, record["size"]
            )
            if frame < len(gap) and record["visible"][frame, [0, slot]].all():
                result[name + "_clearance_m"] = gap[frame]
                if frame >= 5 and record["visible"][frame - 5, [0, slot]].all():
                    result[name + "_clearance_change_m"] = gap[frame] - gap[frame - 5]
    return result


def replay(items, mode):
    if domain == "highD":
        factory = (high_audit.Nominal if mode == "Nom" else joint.high.Factory)(
            mode, threshold
        )
        agent = joint.high.policy(planner, "official")
        for ep in joint.high.evaluate(items, planner, agent, factory):
            row, _, switches = high_audit.describe(ep, mode)
            row["physical_steps"] = row["steps"]
            assert row["policy_stream"] == streams[row["instance"]]
            world = joint.high.world_data(ep.environment, ep.instance.event)
            events = np.argwhere(switches[:, ep.instance.event.valid[1:]]) + [0, 1]
            yield row, snapshot(world, events)
        return
    if domain == "rounD":
        traffic = joint.traffic
        with monitor(mode, threshold):
            worlds = traffic.initial.run_ads(items, traffic.policy("Base"))
            for item, world in zip(items, worlds, strict=True):
                yield traffic.evaluate(item, world, False), curved_snapshot(world)
        return
    lane = joint.lane
    with lane.lane_mode(mode, threshold, lane.native, lane.hw, lane.lw, lane.vector):
        for item in items:
            world = lane.execute(domain, item, assets, lane.policy(domain, "Base"))
            row = lane.original.assess_final_world({}, world, domain)
            row["instance"] = item[0]["instance_id"]
            yield row, curved_snapshot(world)


def curved_snapshot(w):
    return snapshot(w, [(e["frame"], e["slot"]) for e in w.takeovers])


def archived(items, mode):
    start = offsets[items[0].instance_hash]
    path = high_audit.FOLDER / "continuation/traces" / f"Base_{mode}_{start:04}.pkl.gz"
    instances = {item.instance_hash: item for item in items}
    for row, states, trace in pd.read_pickle(path):
        key = row["instance"]
        item = instances[key]
        assert (
            row["policy_stream"] == streams[key] and row["root"] == item.root_sample_id
        )
        assert row["arm"] == "Base" and row["mode"] == mode
        env = SimpleNamespace(physics_states=states)
        world = joint.high.world_data(env, item.event)
        assert world.frame == row["steps"]
        switches = trace["takeover_started"].reshape(world.frame, -1)
        events = np.argwhere(switches[:, item.event.valid[1:]]) + [0, 1]
        yield {**row, "physical_steps": world.frame}, snapshot(world, events)


def batch(keys):
    items = []
    for key in keys:
        record = cases[key]
        if domain == "highD":
            item = high_audit.load_case(record)
            root = item.root_sample_id
        elif domain == "rounD":
            item = joint.traffic.entry(record)
            root = item[0]["root_id"]
        else:
            item = record
            root = item[0]["root_sha256"]
        assert root == roots[key]
        items.append(item)
    pairs = {key: {} for key in keys}
    for mode in MODES:
        run_mode = archived if planner == "diffusion_planner" else replay
        for row, trace in run_mode(items, mode):
            key = row["instance"]
            assert mode not in pairs[key]
            pairs[key][mode] = row, trace
    output = []
    for key, modes in pairs.items():
        record = {"instance": key, "root": roots[key]}
        assert tuple(modes) == MODES
        for mode, (row, trace) in modes.items():
            assert row["violation"] == (row["collision"] or row["offroad"])
            record.update({f"{mode}_{k}": row[k] for k in FIELDS})
            events = trace["handover"]
            record[f"{mode}_handovers"] = len(events)
            record[f"{mode}_first"] = events[:, 0].min() if len(events) else None
            if mode != "Emp":
                result = compare(modes["Emp"][1], trace)
                record.update({f"{mode}_{k}": v for k, v in result.items()})
        output.append(record)
    return output


def verify(table, previous):
    assert len(table) == table.instance.nunique() == table.root.nunique() == 1024
    for mode in ("Emp", "Det"):
        expected = (
            previous[previous["mode"] == mode].set_index("instance").loc[table.instance]
        )
        for k in FIELDS:
            np.testing.assert_allclose(
                table[f"{mode}_{k}"],
                expected[k],
                rtol=0,
                atol=0.001 if k == "progress_m" else 0,
            )
    if planner == "diffusion_planner":
        old = (
            pd.read_csv(high_audit.OUTPUT)
            .query("mode == 'Nom'")
            .set_index("instance")
            .loc[table.instance]
        )
        for k in FIELDS:
            np.testing.assert_allclose(
                table[f"Nom_{k}"],
                old["steps" if k == "physical_steps" else k],
                rtol=0,
                atol=0.001 if k == "progress_m" else 0,
            )


def run(group, workers):
    global domain, planner, threshold, cases, assets, roots, streams, offsets
    domain, planner = GROUPS[group]
    folder = joint.PANELS[domain, planner]
    path = folder / "base_gate_pairs.csv.gz"
    spec = joint.lane.read(folder / "execution.json")
    threshold = spec["threshold" if domain == "rounD" else "det_m"]
    cases, assets = joint.inputs(domain, planner, folder, spec)
    roster = joint.roster(folder)
    roots = dict(zip(roster.instance, roster.root, strict=True))
    assert len(cases) == 1024 and set(cases) == set(roots)
    previous = pd.read_csv(folder / "outcomes.csv.gz").query("arm == 'Base'")
    if domain == "highD":
        assert previous.groupby("instance").stream.nunique().eq(1).all()
        streams = dict(zip(previous.instance, previous.stream, strict=True))
    if planner == "diffusion_planner":
        offsets = {key: i for i, key in enumerate(cases)}
    if path.exists():
        table = pd.read_csv(path)
    else:
        start = perf_counter()
        size = {"highD": 16, "rounD": 8}.get(domain, 1)
        keys = list(cases)
        jobs = [keys[i : i + size] for i in range(0, len(keys), size)]
        outputs = []
        with get_context("fork").Pool(workers) as pool:
            for rows in pool.imap(batch, jobs):
                outputs.extend(rows)
                if len(outputs) % 64 == 0:
                    print(group, len(outputs), perf_counter() - start, flush=True)
        table = pd.DataFrame(outputs)
    verify(table, previous)
    if not path.exists():
        table.to_csv(path, mode="x", index=False)
    print(group, table[[m + "_violation" for m in MODES]].sum())


def summary():
    rows = []
    for (d, model), dest in joint.PANELS.items():
        x = pd.read_csv(dest / "base_gate_pairs.csv.gz")
        prior = pd.read_csv(dest / "outcomes.csv.gz").query("arm == 'Base'")
        assert len(x) == x.root.nunique() == x.instance.nunique() == 1024
        assert set(zip(x.root, x.instance, strict=True)) == set(
            zip(prior.root, prior.instance, strict=True)
        )
        for mode in MODES[1:]:
            a, b = x.Emp_violation, x[mode + "_violation"]
            valid = x.Emp_world_valid_prefix & x[mode + "_world_valid_prefix"]
            same = x[mode + "_prefix_match"]
            split = x[mode + "_split_at"].notna()
            action = x[mode + "_action_at"].notna()
            rows.append(
                {
                    "domain": d,
                    "ads": model,
                    "reference": mode,
                    "roots": len(x),
                    "emp_steps": x.Emp_physical_steps.sum(),
                    "reference_steps": x[mode + "_physical_steps"].sum(),
                    "emp_violations": a.sum(),
                    "reference_violations": b.sum(),
                    "emp_invalid": (~x.Emp_world_valid_prefix).sum(),
                    "reference_invalid": (~x[mode + "_world_valid_prefix"]).sum(),
                    "both_valid": valid.sum(),
                    "valid_emp_only": (valid & a & ~b).sum(),
                    "valid_reference_only": (valid & ~a & b).sum(),
                    "emp_switched": x.Emp_handovers.gt(0).sum(),
                    "reference_switched": x[mode + "_handovers"].gt(0).sum(),
                    "different_gate": split.sum(),
                    "prefix_mismatch": (~same).sum(),
                    "mismatch_discordant": (~same & (a != b)).sum(),
                    "matched_valid_gate_change": (same & valid & split).sum(),
                    "matched_valid_action_change": (same & valid & action).sum(),
                    "matched_valid_changed_violation": (same & valid & (a != b)).sum(),
                    "matched_valid_emp_only": (same & valid & a & ~b).sum(),
                    "matched_valid_reference_only": (same & valid & ~a & b).sum(),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "base_gate_pairs.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=(*GROUPS, "summary"))
    parser.add_argument("--workers", type=int, default=4)
    torch.set_num_threads(1)
    args = parser.parse_args()
    if args.group == "summary":
        summary()
    else:
        run(**vars(args))
