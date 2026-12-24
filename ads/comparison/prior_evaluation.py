"""Execute the union of pre-selected controls and bill each ranking independently."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.comparison import curved_execution as run
from ads.comparison import prior_controls as control
from ads.comparison.highD import discovery as high
from ads.comparison.nominal_mechanism import GROUPS
from ads.comparison.physical_budget import Meter
from ads.comparison.protocol import SEED, TABLES, sha256

RANKS = ("order", "gap", "risk")


class Evaluator:
    def __init__(self, domain, planner):
        self.domain = domain
        self.planner = planner
        self.obs = None
        if domain == "highD":
            self.meter = high.StraightMeter
            _, factory, evt = high.source(0, "tail")
            self.policy = high.WorldEvaluator(
                high.modes.policy(planner, "official"),
                planner,
                factory,
                evt,
                purpose="development",
                seed=SEED,
            )
            self.weight = sha256(high.modes.paths(planner)["official"])
        elif domain == "rounD":
            self.meter = Meter
            self.policy = run.ring.traffic.policy("Base")
            self.weight = run.ring.traffic.repair.release()[0]["Official"]
        else:
            self.meter = Meter
            data = run.mechanism.original.data
            self.obs = run.search.Observations(
                domain, run.lane.search.WORLD if domain == "exiD" else data.WORLD
            )
            self.assets = run.mechanism.original.world_assets(self.obs)
            self.policy = run.mechanism.policy(domain, "Base")
            self.weight = sha256(run.mechanism.weights(domain)[0])

    def execute(self, item, meter, row, trace):
        if self.domain == "highD":
            high.execute(item, self.policy, meter, row, trace)
        elif self.domain == "rounD":
            run.ring_execute(item, self.policy, meter, row, trace)
        else:
            run.lane_execute(
                self.domain, item, self.assets, self.policy, meter, row, trace
            )

    def evaluate(self, prior):
        table, cases = control.load(self.domain, prior)
        selected = table[[f"selected_{k}" for k in RANKS]].any(axis=1)
        folder = control.location(self.domain, prior) / self.planner
        traces = folder / "traces"
        traces.mkdir(exist_ok=True, parents=True)
        path = folder / "outcomes.csv"
        rows = []
        if path.exists():
            df = pd.read_csv(path)
        else:
            start = perf_counter()
            for candidate in table[selected].itertuples():
                before = perf_counter()
                key = candidate.instance_id
                item = control.decode(self.domain, cases[key], self.obs)
                row = {
                    "before": int(candidate.background_steps),
                    "root_id": candidate.root_id,
                    "instance_id": key,
                    "weight": self.weight,
                    "F": False,
                    "Q": False,
                }
                if self.domain == "rounD":
                    row["policy_stream"] = candidate.policy_stream
                trace = {}
                meter = self.meter(450000)
                self.execute(item, meter, row, trace)
                assert row["violation"] == (row["collision"] or row["offroad"])
                assert row["F"] == (row["violation"] and row["world_valid_prefix"])
                assert not row["Q"] or row["F"]
                assert sum(x["steps"] for x in meter.runs) == sum(meter.paid.values())
                trace["runs"] = meter.runs
                pd.to_pickle(trace, traces / f"{key}.pkl.gz")
                row.update(
                    ads_steps=meter.paid["ads"],
                    witness_steps=meter.paid["witness"],
                    physical_steps=row["before"] + sum(meter.paid.values()),
                    wall_s=perf_counter() - before,
                )
                rows.append(row)
                if len(rows) % 16 == 0:
                    print(
                        self.domain,
                        self.planner,
                        prior,
                        len(rows),
                        selected.sum(),
                        perf_counter() - start,
                        flush=True,
                    )
            df = pd.DataFrame(rows)
        assert df.instance_id.tolist() == table.loc[selected, "instance_id"].tolist()
        assert df.weight.eq(self.weight).all()
        if not path.exists():
            df.to_csv(path, index=False, mode="x")


def summary():
    output = []
    for domain, planner in GROUPS.values():
        for prior in ("natural", "tail"):
            data, _ = control.load(domain, prior)
            results = pd.read_csv(
                control.location(domain, prior) / planner / "outcomes.csv"
            ).set_index("instance_id", verify_integrity=True)
            accepted = data[data.admitted]
            for k in RANKS:
                x = data[data["selected_" + k]]
                y = results.loc[x.instance_id]
                assert y.root_id.tolist() == x.root_id.tolist()
                assert (
                    y.violation.equals(y.collision | y.offroad) and (y.Q <= y.F).all()
                )
                cost = int(
                    data.background_steps.sum()
                    + y.ads_steps.sum()
                    + y.witness_steps.sum()
                )
                distinct = y[y.F].outcome_sha256.nunique() if y.F.any() else 0
                output.append(
                    {
                        "domain": domain,
                        "ads": planner,
                        "prior": prior,
                        "ranking": k,
                        "proposed": len(data),
                        "admitted": len(accepted),
                        "executed": len(x),
                        "not_selected": len(accepted) - len(x),
                        "rejected": len(data) - len(accepted),
                        "background_steps": data.background_steps.sum(),
                        "ads_steps": y.ads_steps.sum(),
                        "witness_steps": y.witness_steps.sum(),
                        "steps": cost,
                        "generation_admission_s": data.elapsed_s.sum(),
                        "sorting_all_rules_s": data.groupby("batch")
                        .batch_sort_s.first()
                        .sum(),
                        "execution_s": y.wall_s.sum(),
                        "violation": y.violation.sum(),
                        "invalid": (~y.world_valid_prefix).sum(),
                        "F": y.F.sum(),
                        "Q": y.Q.sum(),
                        "distinct": distinct,
                        "distinct_per_100k": 1e5 * distinct / cost,
                        "median_risk": x.risk.median(),
                        "median_gap": x.gap.replace(np.inf, np.nan).median(),
                        "no_visible": x.gap.eq(np.inf).sum(),
                        "outside_support": x.outside_support.eq(True).sum(),
                    }
                )
    pd.DataFrame(output).to_csv(TABLES / "prior_controls.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=(*GROUPS, "summary"))
    parser.add_argument("prior", nargs="?", choices=("natural", "tail"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.group == "summary":
        summary()
    elif args.prior is None:
        parser.error("Choose the pre-registered prior")
    else:
        Evaluator(*GROUPS[args.group]).evaluate(args.prior)
