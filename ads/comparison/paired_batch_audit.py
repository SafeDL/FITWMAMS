"""Diagnose prefix drift after active batch sizes change, without replacing trials."""

import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.comparison import paired_mechanism as study
from ads.comparison.protocol import SEED, freeze, sha256
from ads.flow_planner.policy import FlowPlannerCandidate

TYPES = {"instance": str, "root": str}


@contextmanager
def fixed_slots(domain):
    slots = {}
    if domain == "highD":
        module = study.panel.joint.high.s
        original = module.plans

        def plans(agent, episodes, step):
            if step == 0:
                slots.update({ep.instance.instance_hash: ep for ep in episodes})
            result = original(agent, list(slots.values()), step)
            lookup = dict(zip(slots, result, strict=True))
            return [lookup[ep.instance.instance_hash] for ep in episodes]

        with patch.object(module, "plans", plans):
            yield
    else:
        original = FlowPlannerCandidate.native_sample

        def predict(agent, samples, contexts, **options):
            tick = contexts[0][1]
            for sample, (context, step) in zip(samples, contexts, strict=True):
                assert step == tick
                slots[context] = sample
            if tick == 0:
                assert len(slots) == len(samples)
            output = original(
                agent, list(slots.values()), [(ctx, tick) for ctx in slots], **options
            )
            return output[[list(slots).index(ctx) for ctx, _ in contexts]]

        with patch.object(FlowPlannerCandidate, "native_sample", predict):
            yield


def timing(data, arm):
    a, b = data.Emp_physical_steps, data[arm + "_physical_steps"]
    first = np.minimum(a, b)[a != b].min()
    changed = data[arm + "_first_change"]
    different = ~data[arm + "_prefix_match"]
    return pd.DataFrame(
        {
            "instance": data.instance,
            "arm": arm,
            "mismatch": different,
            "batch_exit": first,
            "state_change": changed,
            "gate_split": data[arm + "_split_at"],
            "earlier_or_no_exit": different & (pd.isna(first) | changed.le(first)),
            "max_position_m": data[arm + "_max_pos_m"],
        }
    )


def audit(group):
    domain, planner = study.panel.GROUPS[group]
    assert domain in ("rounD", "highD")
    folder = study.val.folder(domain) / planner
    arms = study.val.ARMS[1:]
    width = 16 if domain == "highD" else 8
    for offset in range(0, 1024, width):
        source = folder / f"{offset:04d}.csv"
        old = pd.read_csv(source, dtype=TYPES)
        if not old[[a + "_prefix_match" for a in arms]].all().all():
            break
    else:
        raise ValueError("No changed prefix")
    freeze(
        folder / "batch_audit.json",
        {
            "master": SEED,
            "source": sha256(Path(__file__)),
            "original": sha256(source),
            "batch": offset,
            "width": width,
            "selection": "first batch with any unequal pre-gate prefix",
            "check": "keep inference slots at original width; discard finished outputs; no extra traffic steps after termination",
            "scope": "numerical diagnostic only; preserve every original outcome and denominator",
        },
    )
    cases, roster = study.inputs(group)
    items = [study.load(domain, cases[k], roster.at[k, "root"]) for k in old.instance]
    rows = []
    for name, rule in study.val.settings(study.val.chosen(domain)).items():
        with fixed_slots(domain), study.val.gate(domain, rule, lambda *_: None):
            traces = {
                r["instance"]: trace for r, trace in study.panel.replay(items, "Emp")
            }
        assert set(traces) == set(old.instance)
        if name == "Emp":
            baseline = traces
            continue
        for entry in timing(old, name).to_dict("records"):
            key = entry["instance"]
            stats = study.panel.compare(baseline[key], traces[key])
            rows.append(
                {
                    **entry,
                    "group": group,
                    "batch": offset,
                    "fixed_match": stats["prefix_match"],
                    "fixed_max_position_m": stats["max_pos_m"],
                    "fixed_gate_split": stats["split_at"],
                    "fixed_steps": stats["steps"],
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(folder / "batch_audit.csv", index=False)
    print(
        group,
        offset,
        table.groupby("arm")[["mismatch", "fixed_match"]].sum(),
        flush=True,
    )
    assert table.fixed_match.all()


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit(sys.argv[1])
