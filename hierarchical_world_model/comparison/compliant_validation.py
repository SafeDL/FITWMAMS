"""Freeze M2 on neutral Val branches. Replay the six arms with common random numbers."""

import json
import sys
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.comparison.protocol import SEED, freeze, sha256
from hierarchical_world_model.comparison import paired_validation as val
from hierarchical_world_model.exid_ind import compliant_control as curved
from hierarchical_world_model.src import compliant_straight as straight
from hierarchical_world_model.src import weighted_feasibility as model
from hierarchical_world_model.src.npc_experiments.metrics import DT, leader_arrays
from hierarchical_world_model.src.weighted_feasibility import ARMS, OFFSETS, Rule

ROOT = Path("results/hierarchical_world_model")
TABLES = ROOT / "dataset_comparison/paired_handover"
GRID = [Rule(ARMS[2], a, 0.0) for a in (1, 5, 10)]
ABLATION_DELTA = 0.5
RESOLUTIONS = (4, 8, 16, 32, 64)


def folder(domain):
    return ROOT / domain / "paired_handover"


def gate(domain, rule, record, audit=False, m=None):
    if rule is None:
        return nullcontext()
    if domain == "highD":
        return straight.install(rule, record, audit, m)
    return curved.install(domain, rule, record, audit, m)


def protocol(domain):
    dest = folder(domain)
    sources = [
        Path(m.__file__).relative_to(Path.cwd())
        for m in (
            model,
            straight,
            curved,
            curved.pc,
            val,
            val.branches,
            straight.plan,
            straight.takeover,
            curved.lane,
            curved.ring,
        )
    ]
    sources.extend(
        [
            Path(__file__).relative_to(Path.cwd()),
            dest / "paired_error_bank.npz",
            dest.parent / "branches/roster.csv",
        ]
    )
    return dict(
        domain=domain,
        seed=SEED,
        arms=list(ARMS),
        grid=[asdict(x) for x in GRID],
        actions=[list(x) for x in OFFSETS],
        scales=[1.0],
        baseline="nominal",
        calibration=[
            "absolute neutral handover difference",
            "neutral ADE",
            "grid order",
        ],
        verification="first following window, all decisions and both scripts",
        promotion=dict(
            ade="<= Emp",
            neutral_rate="<= Emp + 0.01",
            prefix=True,
            residual_lt=0.0004,
            val_convergence_ge=0.99,
            wall_le=1.5,
            exiD_lt=18,
            rounD_inD_eq=0,
            collision="no count increase over Emp, zero missed collisions per planner",
            primary=ARMS[2],
            design_ablation=(
                "Paired-Emp-GateOnly and Compliant-Paired-Emp retained as optional three-state ablation"
            ),
        ),
        budgets=dict(spatial=[804, 1130, 218], mechanism=1024),
        sources={str(p): sha256(p) for p in sources},
    )


def chosen(domain):
    dest = folder(domain)
    assert protocol(domain) == json.loads((dest / "protocol.json").read_text())
    data = json.loads((dest / "rule.json").read_text())
    assert data["protocol"] == sha256(dest / "protocol.json")
    return Rule(**data["rule"])


def settings(rule):
    return {
        arm: None
        if arm == "Emp"
        else replace(
            rule,
            arm=arm,
            delta=ABLATION_DELTA if arm in ARMS[3:5] else 0.0,
        )
        for arm in ARMS
    }


class Run(val.Run):
    def observe(self, b, frame, slot, result):
        uid = self.roster[b]["window"] if self.domain == "highD" else self.current
        self.events.append(
            dict(window=uid, script=self.branch, frame=frame, slot=slot, **vars(result))
        )

    def record(self, key, mode, neutral, script, sizes):
        super().record(key, mode, neutral, script, sizes)
        self.sizes[key["window"]] = sizes

    m = None
    _modes = ()

    @property
    def modes(self):
        # Full autonomous background traffic is replayed on the same windows for local realism.
        return ("autonomous",) if getattr(self, "arm", None) == "A" else self._modes

    @modes.setter
    def modes(self, value):
        self._modes = value

    def evaluate(self, arm, rule, audit=False):
        self.sizes = {}
        resolution = self.m
        with patch.object(
            val,
            "gate",
            lambda d, r, record, audit=False: gate(d, r, record, audit, resolution),
        ):
            return super().evaluate(arm, rule, audit)


def calibrate(domain, roster):
    dest = folder(domain)
    freeze(dest / "protocol.json", protocol(domain))
    runs = Run(domain, roster.to_dict("records"))
    runs.evaluate("R", None)
    emp = runs.evaluate("Emp", None)[0]
    rows = []
    for j, rule in enumerate(GRID):
        row = runs.evaluate(rule.arm, rule)[0]
        item = dict(
            index=j,
            **asdict(rule),
            neutral=row["neutral"],
            ade_m=row["ade_m"],
            windows=row["windows"],
            emp_neutral=emp["neutral"],
            emp_ade_m=emp["ade_m"],
            difference=abs(row["neutral"] - emp["neutral"]),
        )
        rows.append(item)
        print(domain, item, flush=True)
    best = min(rows, key=lambda x: (x["difference"], x["ade_m"], x["index"]))
    pd.DataFrame(rows).to_csv(dest / "calibration.csv", index=False)
    freeze(
        dest / "rule.json",
        dict(protocol=sha256(dest / "protocol.json"), rule=asdict(GRID[best["index"]])),
    )


def micro_kinematics(tr, events, slots=None):
    """Kinematics of the steps where a compliant micro-adjustment was executed.

    events: iterable of (frame, slot, executed). For highD, slots maps trace columns
    to original slot ids; otherwise the slot is the trace column.
    """
    index = None if slots is None else {int(s): k for k, s in enumerate(slots)}
    dv = ds = 0.0
    steps = off = 0
    for f, slot, executed in events:
        j = int(slot) if index is None else index.get(int(slot))
        if not executed or j is None:
            continue
        steps += 1
        if f + 1 < len(tr.states):
            dv = max(dv, abs(float(tr.states[f + 1, j, 3] - tr.states[f, j, 3])))
        if 0 < f < len(tr.action) and j >= 1:
            ds = max(ds, abs(float(tr.action[f, j - 1, 1] - tr.action[f - 1, j - 1, 1])))
        if f < len(tr.offroad):
            off += int(bool(tr.offroad[f, j]))
    return dict(micro_steps=steps, micro_max_dv=dv, micro_max_dsteer=ds, micro_offroad=off)


def local_stats(snapshot, arm, mask, sizes, domain):
    """Dynamics of one world on a fixed set of neighbour frames (uid, script, column, frames)."""
    acc, jerk, steer, ttc = [], [], [], []
    steps = off = contact = 0
    dv = 0.0
    actors = set()
    for uid, script, j, frames in mask:
        tr = snapshot[arm][uid][script]
        frames = np.asarray(frames, int)
        frames = frames[
            (frames + 1 < len(tr.states))
            & tr.active[frames, j]
            & tr.active[np.minimum(frames + 1, len(tr.active) - 1), j]
        ]
        if not len(frames):
            continue
        actors.add((uid, j))
        v = tr.states[:, j, 3]
        a = (v[frames + 1] - v[frames]) / DT
        acc.append(np.abs(a))
        dv = max(dv, float(np.abs(v[frames + 1] - v[frames]).max()))
        steps += len(frames)
        consecutive = np.diff(frames) == 1
        jerk.append(np.abs(np.diff(a))[consecutive] / DT)
        later = frames[(frames >= 1) & (frames < len(tr.action))]
        steer.append(np.abs(tr.action[later, j - 1, 1] - tr.action[later - 1, j - 1, 1]))
        off += int(np.asarray(tr.offroad)[frames[frames < len(tr.offroad)], j].sum())
        contact += int(np.asarray(tr.contact)[frames[frames < len(tr.contact)]].sum())
        gap = leader_arrays(tr.states, tr.active, sizes[uid], domain)["ttc"][frames, j]
        ttc.append(gap[np.isfinite(gap)])

    def cat(x):
        return np.concatenate(x) if x else np.empty(0)

    acc, jerk, steer, ttc = cat(acc), cat(jerk), cat(steer), cat(ttc)

    def quant(x, q):
        return float(np.quantile(x, q)) if len(x) else np.nan

    return dict(
        actors=len(actors),
        steps=steps,
        mean_abs_accel=float(acc.mean()) if len(acc) else np.nan,
        p95_abs_accel=quant(acc, 0.95),
        p95_abs_jerk=quant(jerk, 0.95),
        max_dv=dv,
        max_dsteer=float(steer.max()) if len(steer) else np.nan,
        npc_offroad_steps=off,
        npc_offroad_rate=off / steps if steps else np.nan,
        contact_steps=contact,
        median_ttc_s=quant(ttc, 0.5),
    )


def local_realism(domain, snapshot, events, slots, sizes):
    """Post-trigger dynamics of the neighbours that were actually adjusted or handed over."""
    rows = []

    def add(regime, mask_arm, mask, arms):
        for arm in arms:
            rows.append(
                dict(
                    domain=domain,
                    regime=regime,
                    mask_arm=mask_arm,
                    arm=arm,
                    **local_stats(snapshot, arm, mask, sizes, domain),
                )
            )

    for mask_arm in (ARMS[2], ARMS[4]):
        mask = []
        for uid, (_, script) in snapshot[mask_arm].items():
            for j in np.flatnonzero(script.owned.any(0)) + 1:
                onset = int(np.flatnonzero(script.owned[:, j - 1])[0])
                mask.append((uid, 1, int(j), np.arange(onset, len(script.owned))))
        add("post_handover", mask_arm, mask, ("R", "A", ARMS[0], ARMS[2], ARMS[4]))
    for mask_arm in (ARMS[4],):
        log = events[mask_arm]
        mask = []
        if len(log):
            for (uid, script, slot), part in log[log.executed].groupby(
                ["window", "script", "slot"]
            ):
                j = int(slot) if domain != "highD" else {
                    int(s): k for k, s in enumerate(slots[uid])
                }.get(int(slot))
                if j is not None:
                    mask.append((uid, int(script), j, part.frame.to_numpy(int)))
        add("micro_adjustment", mask_arm, mask, ("R", "A", ARMS[2], ARMS[4], ARMS[5]))
    return pd.DataFrame(rows)


def convergence(domain, roster, rule):
    """Decision agreement of each codebook resolution with the 64-code reference."""
    dest = folder(domain)
    with np.load(dest / "paired_error_bank.npz") as data:
        assert "paths_64" in data, f"missing paths_64 codebook for {domain}; rebuild paired_bank"
    runs = Run(domain, roster.to_dict("records"))
    runs.evaluate("R", None)
    keys = ["window", "script", "frame", "slot"]
    decided = {}
    for m in RESOLUTIONS:
        runs.m = m
        row, _, _, events = runs.evaluate(rule.arm, rule)
        decided[m] = row["neutral"], events[[*keys, "trigger", "adjustment"]]
    reference = decided[RESOLUTIONS[-1]]
    rows = []
    for m, (neutral, events) in decided.items():
        both = events.merge(reference[1], on=keys, how="outer", indicator=True)
        same = (
            (both._merge == "both")
            & (both.trigger_x == both.trigger_y)
            & (both.adjustment_x == both.adjustment_y)
        )
        rows.append(
            dict(
                domain=domain,
                m=m,
                decisions=len(both),
                agreement_vs_64=same.mean(),
                neutral=neutral,
                neutral_match_64=neutral == reference[0],
                selected=m == 32,
            )
        )
    pd.DataFrame(rows).to_csv(dest / "convergence.csv", index=False)


def validate(domain, roster):
    dest = folder(domain)
    rule = chosen(domain)
    group = roster[roster.maneuver == "following"].head(1)
    if group.empty:
        group = roster.head(1)
    checks = []
    sample = Run(domain, group.to_dict("records"))
    sample.evaluate("R", None)
    for name, config in list(settings(rule).items())[1:]:
        row = sample.evaluate(name, config, True)[0]
        checks.append(row)
        print(domain, name, "audit", row["audited"], flush=True)
    pd.DataFrame(checks).to_csv(dest / "enumeration.csv", index=False)
    runs = Run(domain, roster.to_dict("records"))
    runs.evaluate("R", None)
    summaries, actors, windows = [], [], []
    snapshot = {"R": {u: v["R"] for u, v in runs.traces.items()}}
    logs = {}
    slots = {r["window"]: c[1] for r, c in zip(runs.roster, runs.cases, strict=True)}
    for name, config in settings(rule).items():
        row, raw, wins, events = runs.evaluate(name, config)
        row["adjustments"] = 0 if events.empty else events.executed.sum()
        row["response_rate"] = row["responses"] / max(1, row["related"])
        if not events.empty:
            events.to_csv(dest / f"{name}_decisions.csv.gz", index=False)
        snapshot[name] = {u: v[name] for u, v in runs.traces.items()}
        logs[name] = events
        micro = dict(micro_steps=0, micro_max_dv=0.0, micro_max_dsteer=0.0, micro_offroad=0)
        if not events.empty and events.executed.any():
            for (uid, script, slot), part in events[events.executed].groupby(
                ["window", "script", "slot"]
            ):
                tr = snapshot[name][uid][int(script)]
                one = micro_kinematics(
                    tr,
                    [(int(f), int(slot), True) for f in part.frame],
                    slots[uid] if domain == "highD" else None,
                )
                micro["micro_steps"] += one["micro_steps"]
                micro["micro_offroad"] += one["micro_offroad"]
                micro["micro_max_dv"] = max(micro["micro_max_dv"], one["micro_max_dv"])
                micro["micro_max_dsteer"] = max(
                    micro["micro_max_dsteer"], one["micro_max_dsteer"]
                )
        micro["micro_offroad_rate"] = micro["micro_offroad"] / max(1, micro["micro_steps"])
        row.update(micro)
        summaries.append(row)
        actors.append(raw)
        windows.append(wins)
        print(row, flush=True)
    sizes = dict(runs.sizes)
    runs.evaluate("A", None)
    snapshot["A"] = {u: v["A"] for u, v in runs.traces.items()}
    local_realism(domain, snapshot, logs, slots, sizes).to_csv(
        dest / "local_realism.csv", index=False
    )
    pd.concat(actors).to_csv(dest / "actors.csv", index=False)
    pd.concat(windows).to_csv(dest / "windows.csv", index=False)
    data = pd.DataFrame(summaries)
    data["wall_ratio"] = data.window_s / data.window_s.iloc[0]
    data.to_csv(dest / "validation.csv", index=False)
    convergence(domain, roster, rule)


if __name__ == "__main__":
    torch.set_num_threads(1)
    domain = sys.argv[1]
    roster = pd.read_csv(ROOT / domain / "branches/roster.csv")
    assert roster.dataset.eq(domain).all() and roster.window.is_unique
    if not (folder(domain) / "rule.json").exists():
        calibrate(domain, roster)
    validate(domain, roster)
