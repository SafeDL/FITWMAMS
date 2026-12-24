"""Verify native handbacks on every valid failure from the separate supply stream."""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import handback as carl
from ads.common import handback, handback_lqr
from ads.comparison import matching_search as study
from ads.comparison.highD import handback as straight
from ads.comparison.protocol import ADS, SEED, TABLES, freeze, seed, sha256
from ads.failure_search.matching import offline

ARMS = handback.ARMS
SUPPLIERS = {"A": "fresh", "B": "full", "C": "full", "D": "constrained"}
SUPERVISION = ("full", "minimal")
LIMIT = 32
TYPES = {**study.IDENTITY_TYPES, "digest": str, "trace_sha256": str, "archive": str}
COLUMNS = (
    "root_id",
    "instance_id",
    "policy_stream",
    "outcome_sha256",
    "Q",
    "collision",
    "offroad",
    "maneuver",
    "ads_steps",
    "attempt",
    "F",
)


def _read_supply(job):
    limit = study.trial.LIMIT
    sig = "outcome_sha256"
    path = study.path(*job)
    receipt = json.loads((path / "receipt.json").read_text())
    assert all(sha256(path / f) == value for f, value in receipt.items())
    protocol = json.loads((path / "protocol.json").read_text())
    assert json.loads((path / "isolation.json").read_text())["design"] == sha256(
        study.DESIGN
    )
    data = pd.read_csv(
        path / "attempts.csv.gz", low_memory=False, dtype=study.IDENTITY_TYPES
    )
    events = pd.read_csv(path / "events.csv.gz")
    paid = ["background_steps", "ads_steps", "witness_steps"]
    assert len(data) > 0 and np.array_equal(data.attempt, np.arange(len(data)))
    assert data.physical_steps.sum() == events.paid.sum() == protocol["limit"] == limit
    assert data[paid].sum(axis=1).eq(data.physical_steps).all()
    assert (
        events.start.eq(events.end.shift(fill_value=0)).all()
        and events.paid.eq(events.end - events.start).all()
    )
    by_run = events.groupby(["attempt", "phase"]).paid.sum().unstack(fill_value=0)
    by_run = by_run.reindex(
        index=data.attempt, columns=["background", "ads", "witness"], fill_value=0
    )
    assert np.array_equal(data[paid], by_run)
    assert not (data.Q & ~data.F).any()
    assert data.loc[data.admitted, "instance_id"].is_unique
    assert data.loc[data.F, sig].notna().all() and data.f_at.notna().equals(data.F)
    assert data.q_at.notna().equals(data.Q)
    assert data.loc[data.F, "f_at"].eq((data.before + data.ads_steps)[data.F]).all()
    assert data.loc[data.Q, "q_at"].eq(data.loc[data.Q, "after"]).all()
    for label in ("f_at", "q_at"):
        assert data[label].dropna().le(limit).all()
    eligible = data[data.eligible]
    assert eligible.violation.eq(eligible.collision | eligible.offroad).all()
    assert eligible.F.eq(eligible.violation & eligible.world_valid_prefix).all()
    return protocol, data


def folder(group):
    return ADS.joinpath(*study.GROUPS[group], "handback", "supply")


def register(group):
    root = folder(group)
    study.verify(study.GROUPS[group][0])
    files = [
        study.DESIGN,
        TABLES / "matching_supply_isolation.csv",
        TABLES / "matching_supply_totals.csv",
        *[Path(m.__file__) for m in (handback, handback_lqr, straight, carl)],
        Path(__file__),
    ]
    tables = []
    for job in study.jobs("supply"):
        if job[0] != group:
            continue
        _, _, index, arm = job
        path = study.path(*job)
        files.append(path / "receipt.json")
        spec, ledger = _read_supply(job)
        assert spec["stage"] == "matching/supply" and not spec["shield"]
        cases = ledger.loc[ledger.F, list(COLUMNS)].copy()
        cases["run"] = index
        cases["supply"] = arm
        cases["path"] = [str(path / "traces" / f"{i:06}.pkl.gz") for i in cases.attempt]
        cases["archive"] = [sha256(Path(p)) for p in cases.path]
        tables.append(cases)
    table = pd.concat(tables, ignore_index=True)
    assert not table.duplicated(["supply", "instance_id"]).any()
    assert (
        table.groupby("instance_id")[
            ["policy_stream", "outcome_sha256", "root_id", "ads_steps"]
        ]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    (root / "cases").mkdir(exist_ok=True, parents=True)
    ledger = root / "failures.csv"
    if not ledger.exists():
        table.to_csv(ledger, index=False)
    assert ledger.read_text() == table.to_csv(index=False)
    freeze(
        root / "protocol.json",
        {
            "master": SEED,
            "group": group,
            "files": {str(f): sha256(f) for f in [*files, ledger]},
            "arms": list(ARMS),
            "supplier": SUPPLIERS,
            "supervision": list(SUPERVISION),
            "scope": "every valid F from all repair campaigns, one grid per identical CRN and instance",
            "frames": "10 Hz native exiD, every fifth physics step elsewhere",
            "gaps": list(handback.GAPS),
            "coarse": list(handback.COUNTS),
            "modes": list(handback.MODES),
            "fixed": handback.FIXED,
            "cap": handback.CAP,
            "traffic": "Emp",
            "shield": False,
            "verification": "two identical safe world histories with actual student return for finite corrections",
            "rank": "count, squared normalized first applied commands, start, mode, strength",
            "training": "allF uses adaptive F without Q prefilter; A/B/C/D use witnessed outcomes; C matches once before consulting correction feasibility",
            "quota": "minimum positive capacity within panel, report zero labels without fitting, no replacements",
            "limit": LIMIT,
            "selection": "allF common support first and one per root; supply seeded default order on distinct witnessed failures, same instance first across supervision",
        },
    )
    return table


def load(row, obs):
    path = Path(row["path"])
    assert sha256(path) == row["archive"]
    trace = pd.read_pickle(path)
    domain = study.GROUPS[row["group"]][0]
    item = study.trial.controls.decode(domain, trace["entry"], obs)
    if domain == "highD":
        assert item.purpose == "repair" and item.instance_hash == row["instance_id"]
    else:
        assert item[0]["instance_id"] == row["instance_id"]
    return item, trace["Emp"]


def initialize(group):
    global evaluator, assets
    domain, planner = study.GROUPS[group]
    evaluator = study.trial.run.Evaluator(domain, planner)
    if domain == "highD":
        assets = evaluator.policy.world_factory
    elif domain == "rounD":
        assets = handback_lqr.ring.traffic.initial.world_setup()[0]
    else:
        assets = evaluator.assets


def solve(row):
    group = row["group"]
    key = row["instance_id"]
    dest = folder(group) / "cases" / key
    dest.mkdir(exist_ok=True)
    file = dest / "choices.csv"
    if file.exists():
        return
    domain = study.GROUPS[group][0]
    item, trace = load(row, evaluator.obs)
    if domain == "highD":
        experiment = straight.Experiment(item, assets, evaluator.policy.model)
        assert experiment.context.identity == row["policy_stream"]
        frames = straight.FRAMES
        original = experiment.base.trace
        assert experiment.base.steps == row["ads_steps"]
    else:
        module = carl if domain == "exiD" else handback_lqr
        experiment = module.Experiment(item, assets, evaluator.policy)
        frames = module.FRAMES
        world = experiment.base
        assert world.frame == world.first_violation == row["ads_steps"]
        np.testing.assert_array_equal(
            world.present[: world.frame + 1], trace["visible"]
        )
        original = {
            "trace": world.trace[: world.frame + 1],
            "commands": world.commands[: world.frame],
        }
        if domain == "exiD":
            assert (
                carl.PolicyRandomContext("carl", SEED, "development", key).identity
                == row["policy_stream"]
            )
        else:
            assert experiment.context.identity == row["policy_stream"]
    np.testing.assert_array_equal(original["trace"], trace["states"])
    np.testing.assert_array_equal(original["commands"], trace["commands"])
    grid = handback.Study(frames, int(row["ads_steps"]), experiment.execute).run()
    pd.DataFrame(grid.records.values()).to_csv(dest / "attempts.csv.gz", index=False)
    choices = []
    for arm in ARMS:
        record = {
            "instance_id": key,
            "arm": arm,
            "cost": grid.cost,
            "censored": grid.censored,
            "found": arm in grid.winners,
            "outcome": grid.reason(arm),
        }
        if arm in grid.winners:
            _, spec, data = grid.winners[arm]
            record.update(grid.records[spec])
            if arm == "minimal":
                record.update({"safe_without_" + k: v for k, v in grid.audit.items()})
            target = dest / (arm + ".npz")
            np.savez_compressed(target, **data)
            record["trace_sha256"] = sha256(target)
        choices.append(record)
    pending = file.with_suffix(".pending")
    pd.DataFrame(choices).to_csv(pending, index=False)
    pending.replace(file)


def populations(cases):
    for name, supplier in SUPPLIERS.items():
        data = cases[cases.supply == supplier]
        valid = (
            data[data.Q]
            .sort_values(["run", "attempt"])
            .drop_duplicates("outcome_sha256")
        )
        if name == "C":
            graph = offline(valid.to_dict("records"))
            valid = valid.iloc[graph.selected()]
            assert valid.root_id.is_unique
        yield name, valid
    yield "allF", cases[cases.supply == "full"]


def select(cases, choices):
    pools = {}
    summaries = []
    for name, population in populations(cases):
        arms = ARMS if name == "allF" else SUPERVISION
        usable = choices[choices.found & choices.arm.isin(arms)]
        valid = population.merge(usable, on="instance_id", validate="1:m")
        valid["support"] = valid.groupby("instance_id").arm.transform("nunique")
        valid["order"] = valid.instance_id.map(lambda k: seed("supply", k))
        ranked = valid.sort_values(
            ["support", "order", "instance_id"], ascending=[False, True, True]
        )
        if name == "allF":
            ranked = ranked.drop_duplicates(["arm", "root_id"])
        for arm in arms:
            rows = ranked[ranked.arm == arm]
            pools[name, arm] = rows
            summaries.append(
                {
                    "source": name,
                    "arm": arm,
                    "population": len(population),
                    "roots": population.root_id.nunique(),
                    "eligible": len(rows),
                }
            )
    roster = []
    for row in summaries:
        name, arm = row["source"], row["arm"]
        limits = [
            len(v)
            for (k, _), v in pools.items()
            if (k == "allF") == (name == "allF") and len(v)
        ]
        n = min([LIMIT, *limits])
        selected = pools[name, arm].head(n)
        row.update(
            quota=n,
            trained=len(selected),
            shortfall=n - len(selected),
            unique_roots=selected.root_id.nunique(),
            common=(selected.support == (4 if name == "allF" else 2)).sum(),
        )
        roster.append(selected.assign(source=name, candidate=name + "_" + arm))
    return pd.concat(roster, ignore_index=True), pd.DataFrame(summaries)


def summarize(group, cases):
    root = folder(group)
    unique = cases.drop_duplicates("instance_id")
    choices = pd.concat(
        [
            pd.read_csv(root / "cases" / k / "choices.csv", dtype=TYPES)
            for k in unique.instance_id
        ],
        ignore_index=True,
    )
    assert (
        len(choices) == len(unique) * 4
        and not choices.duplicated(["instance_id", "arm"]).any()
    )
    assert (
        choices.groupby("instance_id").cost.nunique().eq(1).all()
        and choices.cost.max() <= handback.CAP
    )
    assert choices[choices.found & choices.arm.ne("full")].returned.gt(0).all()
    choices.to_csv(root / "choices.csv.gz", index=False)
    selected, capacities = select(cases, choices)
    selected.to_csv(root / "roster.csv", index=False)
    capacities.to_csv(root / "capacity.csv", index=False)
    rows = []
    for (source, arm), part in cases.merge(choices, on="instance_id").groupby(
        ["supply", "arm"]
    ):
        for label in ["all", "collision", "offroad"]:
            data = part if label == "all" else part[part[label]]
            good = data[data.found]
            rows.append(
                {
                    "group": group,
                    "supply": source,
                    "arm": arm,
                    "failure": label,
                    "instances": len(data),
                    "found": len(good),
                    "cost": data.cost.sum(),
                    "roots": good.root_id.nunique(),
                    "rate": data.found.mean(),
                    "roots_per_million": 1e6
                    * good.root_id.nunique()
                    / max(1, data.cost.sum()),
                    "without_full": len(
                        set(good.instance_id)
                        - set(
                            choices[choices.found & choices.arm.eq("full")].instance_id
                        )
                    ),
                    **data.outcome.value_counts().to_dict(),
                }
            )
    pd.DataFrame(rows).to_csv(root / "coverage.csv", index=False)
    print(
        group,
        len(unique),
        choices.drop_duplicates("instance_id").cost.sum(),
        capacities.to_string(index=False),
    )


def main(group, workers):
    torch.set_num_threads(1)
    cases = register(group)
    todo = [
        r
        for r in cases.drop_duplicates("instance_id")
        .assign(group=group)
        .to_dict("records")
        if not (folder(group) / "cases" / r["instance_id"] / "choices.csv").exists()
    ]
    if todo:
        with get_context("fork").Pool(
            workers, initializer=initialize, initargs=(group,)
        ) as pool:
            for i, _ in enumerate(pool.imap_unordered(solve, todo), 1):
                if i % 25 == 0:
                    print(group, i, len(todo), flush=True)
    summarize(group, cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=study.GROUPS)
    parser.add_argument("--workers", type=int, default=16)
    main(**vars(parser.parse_args()))
