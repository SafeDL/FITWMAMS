"""Freeze the neutral-window calibration before comparing four causal gates on Val."""

import argparse
import json
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.comparison.protocol import DOMAINS, SEED, freeze, sha256
from hierarchical_world_model.comparison import branches, nominal
from hierarchical_world_model.exid_ind import paired_control
from hierarchical_world_model.src import (
    paired_feasibility,
    paired_straight,
    paired_trajectory,
)
from hierarchical_world_model.src.paired_feasibility import Rule

ROOT = branches.ROOT
GRID = [
    Rule(v, d, b) for b, v, d in product(("nominal", "previous"), (16, 15), (0.05, 0.1))
]
ARMS = ("Emp", "Single", "Paired-Nom", "Paired-Emp")


def folder(domain):
    return ROOT / domain / "paired_feasibility"


def settings(rule):
    return dict(
        zip(
            ARMS,
            (
                None,
                replace(rule, branch="single"),
                replace(rule, empirical=False),
                rule,
            ),
            strict=True,
        )
    )


def gate(domain, rule, record, audit=False):
    if rule is None:
        return nullcontext()
    if domain == "highD":
        return paired_straight.install(rule, record, audit=audit)
    return paired_control.install(domain, rule, record, audit=audit)


@contextmanager
def physics_clock(domain, elapsed):
    if domain == "highD":
        cls, method = paired_straight.HighwayEnvClosedLoopWorld, "advance_response"
    else:
        cls = (
            paired_control.ring.World
            if domain == "rounD"
            else paired_control.lane.CurvedWorld
        )
        method = "step"
    original = getattr(cls, method)

    def measured(world, *args, **kwargs):
        begin = perf_counter()
        result = original(world, *args, **kwargs)
        elapsed.append(perf_counter() - begin)
        return result

    with patch.object(cls, method, measured):
        yield


class Run:
    def __init__(self, domain, roster):
        self.domain = domain
        self.roster = roster
        self.logs = {}
        inputs = {}
        wanted = {r["window"] for r in roster}
        source = (
            branches.high_cases()
            if domain == "highD"
            else branches.curved_cases(domain)
        )
        for uid, log, valid, _, data in source:
            if uid in wanted:
                self.logs[uid] = log, valid
                inputs[uid] = data
                if len(inputs) == len(wanted):
                    break
        self.cases = [inputs[r["window"]] for r in roster]
        self.traces = {}
        self.reference = None

    def instrument(self, controller, mode, branch, cases, roster):
        self.branch = branch

    def shadow(self, key, branch, world):
        self.current = key["window"]
        self.branch = branch

    def record(self, key, mode, neutral, script, sizes):
        self.traces[key["window"]][self.arm] = (neutral, script)

    def observe(self, b, frame, slot, result):
        uid = self.roster[b]["window"] if self.domain == "highD" else self.current
        self.events.append(
            dict(
                window=uid, script=self.branch, frame=frame, slot=slot, **asdict(result)
            )
        )

    def evaluate(self, arm, rule, audit=False):
        self.arm = arm
        self.events = []
        self.modes = ("reference" if arm == "R" else "selective",)
        elapsed = []
        for row in self.roster:
            self.traces[row["window"]] = {}
        with gate(self.domain, rule, self.observe, audit), physics_clock(
            self.domain, elapsed
        ):
            if self.domain == "highD":
                rows = branches.straight_jobs(self.roster, self.cases, self)
            else:
                rows = branches.curved_jobs(self.domain, self.roster, self.cases, self)
        raw = pd.DataFrame(rows)
        assert raw.prefix_equal.all()
        assert len(elapsed) == 298 * (1 if self.domain == "highD" else len(self.roster))
        if arm == "R":
            self.reference = raw[["window", "slot", "group", "constraint"]].rename(
                columns={"group": "fixed_group", "constraint": "fixed_constraint"}
            )
            self.reference_active = {
                uid: value["R"][0].active for uid, value in self.traces.items()
            }
            return
        raw = raw.merge(self.reference, on=["window", "slot"], validate="1:1")
        window_rows = []
        for key in self.roster:
            uid = key["window"]
            log, valid = self.logs[uid]
            neutral, script = self.traces[uid][arm]
            mask = (
                valid[:, 1:] & neutral.active[:, 1:] & self.reference_active[uid][:, 1:]
            )
            mask[0] = False
            error = np.linalg.norm(neutral.states[:, 1:, :2] - log[:, 1:, :2], axis=-1)
            assert np.isfinite(error[mask]).all()
            window_rows.append(
                dict(
                    window=uid,
                    arm=arm,
                    npc_frames=mask.sum(),
                    error_m=error[mask].sum(),
                    ade_m=error[mask].mean() if mask.any() else np.nan,
                    neutral=neutral.owned.any(axis=0).sum(),
                    script=script.owned.any(axis=0).sum(),
                    neutral_steps=len(neutral.action),
                    script_steps=len(script.action),
                )
            )
        wins = pd.DataFrame(window_rows)
        raw["arm"] = arm
        events = pd.DataFrame(self.events)
        subset = raw[raw.fixed_group.isin(["far", "separated"])]
        related = raw[raw.fixed_group.eq("local_changed")]
        delay = pd.to_numeric(related.extra_ownership) - pd.to_numeric(
            related.fixed_constraint
        )
        summary = dict(
            domain=self.domain,
            arm=arm,
            windows=len(wins),
            actors=len(raw),
            neutral=wins.neutral.sum(),
            script=wins.script.sum(),
            neutral_rate=wins.neutral.sum() / len(raw),
            ade_m=wins.ade_m.mean(),
            spatial=len(subset),
            spatial_added=subset.extra_ownership.notna().sum(),
            related=len(related),
            responses=(delay >= 0).sum(),
            early=(delay < 0).sum(),
            delay_frames=delay[delay >= 0].mean(),
            max_switch_error_m=pd.to_numeric(raw.switch_error_m).fillna(0).max(),
            prefix_equal=raw.prefix_equal.all(),
            window_s=sum(elapsed) / (2 * len(wins)),
            decisions=len(events),
            audited=len(events) if audit else 0,
            preexisting=0 if events.empty else events.preexisting.sum(),
            entry_anomalies=0 if events.empty else events.infeasible_both.sum(),
        )
        return summary, raw, wins, events


def register(domain):
    path = ROOT / domain / "branches/roster.csv"
    modules = (
        branches,
        nominal,
        paired_control,
        paired_straight,
        paired_feasibility,
        paired_trajectory,
    )
    sources = [Path(__file__), path, *[Path(m.__file__) for m in modules]]
    freeze(
        folder(domain) / "protocol.json",
        dict(
            domain=domain,
            master=SEED,
            grid=[asdict(x) for x in GRID],
            files={str(p): sha256(p) for p in sources},
            arms=list(ARMS),
            calibration="all neutral windows in fixed Val roster; scripted latency breaks ties",
            selection=[
                "absolute neutral count difference",
                "neutral ADE",
                "negative timely responses",
                "grid position",
            ],
            promotion="equal neutral count, strictly fewer spatial extras, no ADE increase, identical prefix, switch error <0.0004 m, <=1.5 times Emp",
        ),
    )
    return pd.read_csv(path)


def calibrate(domain):
    roster = register(domain)
    dest = folder(domain)
    runs = Run(domain, roster.to_dict("records"))
    runs.evaluate("R", None)
    rows = []
    emp = runs.evaluate("Emp", None)[0]
    rows.append(emp)
    for j, rule in enumerate(GRID):
        row = runs.evaluate("Paired-Emp", rule)[0]
        rows.append(dict(row, **asdict(rule), index=j))
        print(domain, j, row["neutral"], row["ade_m"], flush=True)
    best = min(
        rows[1:],
        key=lambda r: (
            abs(r["neutral"] - emp["neutral"]),
            r["ade_m"],
            -r["responses"],
            r["index"],
        ),
    )
    pd.DataFrame(rows).to_csv(dest / "calibration.csv", index=False)
    freeze(
        dest / "rule.json",
        dict(rule=asdict(GRID[best["index"]]), protocol=sha256(dest / "protocol.json")),
    )


def chosen(domain):
    dest = folder(domain)
    spec = json.loads((dest / "rule.json").read_text())
    assert spec["protocol"] == sha256(dest / "protocol.json")
    return Rule(**spec["rule"])


def validate(domain):
    roster = register(domain)
    dest = folder(domain)
    rule = chosen(domain)
    sample = Run(domain, roster.head(1).to_dict("records"))
    sample.evaluate("R", None)
    checks = []
    for arm, config in settings(rule).items():
        row = sample.evaluate(arm, config, audit=True)[0]
        assert config is None or row["audited"] > 0
        checks.append(row)
    pd.DataFrame(checks).to_csv(dest / "enumeration.csv", index=False)
    runs = Run(domain, roster.to_dict("records"))
    runs.evaluate("R", None)
    summaries = []
    for arm, config in settings(rule).items():
        row, raw, wins, events = runs.evaluate(arm, config)
        summaries.append(row)
        raw.to_csv(dest / f"{arm}_actors.csv", index=False)
        wins.to_csv(dest / f"{arm}_windows.csv", index=False)
        if not events.empty:
            events.to_csv(dest / f"{arm}_decisions.csv.gz", index=False)
        print(row, flush=True)
    results = pd.DataFrame(summaries)
    emp = results.iloc[0]
    results["wall_ratio"] = results.window_s / emp.window_s
    results["promote"] = (
        results.arm.eq("Paired-Emp")
        & results.neutral.eq(emp.neutral)
        & (results.spatial_added < emp.spatial_added)
        & (results.ade_m <= emp.ade_m)
        & results.prefix_equal
        & (results.max_switch_error_m < 0.0004)
        & (results.wall_ratio <= 1.5)
    )
    results.to_csv(dest / "validation.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("action", choices=["calibrate", "validate"])
    args = parser.parse_args()
    (calibrate if args.action == "calibrate" else validate)(args.domain)
