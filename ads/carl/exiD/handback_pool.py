"""Lock and audit the historical repair-only failure pool before fitting CaRL."""

import argparse
import hashlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import handback as native
from ads.carl.exiD import handback_inputs as source
from ads.carl.exiD.handback_inputs import OUT, search
from ads.common import handback
from ads.comparison.protocol import SEED, freeze, sha256

FAILURES = OUT / "failures.csv"
PROTOCOL = OUT / "protocol.json"
CASES = OUT / "cases"
DEV = search.ROOT.parent / "challenge/selection.csv"


def register():
    files = [
        Path(m.__file__) for m in (native, source, handback, search, native.witness)
    ]
    files += [
        Path(__file__),
        FAILURES,
        DEV,
        search.frozen_weights(),
        search.WORLD / "world_assets/frozen.json",
    ]
    files.extend(sorted(source.SEARCH.glob("adaptive_*/outcomes.csv")))
    paths = search.ROOT / "diagnostic_search/acceptance"
    rosters = sorted(paths.glob("*/admission.csv.gz"))
    assert len(rosters) == 4
    cases = pd.read_csv(FAILURES)
    dev = pd.read_csv(DEV)
    evaluation = pd.concat([pd.read_csv(p, low_memory=False) for p in rosters])
    for field, label in [
        ("instance_id", "instance"),
        ("root_sha256", "root"),
        ("exogenous_sha256", "exogenous"),
    ]:
        assert set(cases[field]).isdisjoint(dev[label])
        assert set(cases[field]).isdisjoint(evaluation[field])
    assert len(cases) == cases.instance_id.nunique() == 730
    gate = Path(
        "results/hierarchical_world_model/dataset_comparison/paired_validation.csv"
    )
    check = pd.read_csv(gate).query("panel=='Val' and arm=='Paired-Emp'")
    assert len(check) == 4 and check.promote.eq(False).all()
    files.extend(rosters)
    files.extend(sorted(gate.parents[1].glob("*/paired_feasibility/validation.csv")))
    freeze(
        PROTOCOL,
        {
            "master": SEED,
            "traffic": "Emp",
            "sources": {str(p): sha256(p) for p in files},
            "shield": False,
            "cases": len(cases),
            "arms": list(handback.ARMS),
            "fixed": handback.FIXED,
            "gaps": list(handback.GAPS),
            "counts": list(handback.COUNTS),
            "modes": list(handback.MODES),
            "cap_per_instance": handback.CAP,
            "return_check": "student must execute at least one step",
            "solution": "lexicographic count, energy in clipped first physical commands, start, mode, amplitude",
            "hold": "positive route progress, no backward travel, no final second under 0.5 m/s, valid completion",
            "double": "new world; require bit-identical states, commands, presence, raw actions and duration",
            "scope": "all valid failures from three legacy adaptive training ledgers, old challenge development only",
            "fit": "same number of unique training ancestors up to 100, 250 updates, frozen keep stream, no shield",
            "sampling": "prefer instances passing all four arms, then number of arms, then master-seeded identity; one per ancestor",
            "pilot": "collision and offroad counts on original failures and full 448-root challenge; no tuning",
        },
    )
    return cases


def initialize():
    global obs, assets, policy
    obs = search.Observations("exiD", search.WORLD)
    assets = search.world_assets(obs)
    policy = search.CaRLLanelet("cuda", checkpoint=search.frozen_weights())


def evaluate(row):
    key = row["instance_id"]
    dest = CASES / key
    dest.mkdir(parents=True, exist_ok=True)
    finished = dest / "choices.csv"
    if finished.exists():
        return key
    experiment = native.Experiment(native.entry(row, obs), assets, policy)
    base = experiment.base
    assert base.frame == row["ads_steps"] and base.first_violation == base.frame
    assert (
        bool(base.offroad[0]) == row["offroad"]
        and (base.first_contact_frame[0] >= 0) == row["collision"]
    )
    if row["qualified"]:
        states = np.ascontiguousarray(base.trace[: base.frame + 1].round(5))
        assert hashlib.sha256(states.tobytes()).hexdigest() == row["outcome_sha256"]
    study = handback.Study(native.FRAMES, base.frame, experiment.execute).run()
    pd.DataFrame(study.records.values()).to_csv(dest / "attempts.csv", index=False)
    choices = []
    for arm in handback.ARMS:
        record = {
            "instance_id": key,
            "arm": arm,
            "cost": study.cost,
            "censored": study.censored,
            "found": arm in study.winners,
            "outcome": study.reason(arm),
        }
        if arm in study.winners:
            _, spec, trace = study.winners[arm]
            record.update(study.records[spec])
            if arm == "minimal":
                record.update({"safe_without_" + k: v for k, v in study.audit.items()})
            file = dest / (arm + ".npz")
            np.savez_compressed(file, **trace)
            record["trace_sha256"] = sha256(file)
        choices.append(record)
    tmp = dest / "choices.pending"
    pd.DataFrame(choices).to_csv(tmp, index=False)
    tmp.replace(finished)
    return key


def report(cases):
    table = pd.concat(
        [pd.read_csv(CASES / k / "choices.csv") for k in cases.instance_id]
    )
    assert (
        len(table) == len(cases) * len(handback.ARMS)
        and not table.duplicated(["arm", "instance_id"]).any()
    )
    table = table.merge(cases, on="instance_id", validate="m:1")
    assert table.groupby("instance_id").cost.nunique().eq(1).all()
    assert table.cost.max() <= handback.CAP
    table.to_csv(OUT / "handback_choices.csv", index=False)
    rows = []
    for arm, part in table.groupby("arm"):
        for stratum, x in [
            ("all", part),
            ("collision", part[part.collision]),
            ("offroad", part[part.offroad]),
        ]:
            selected = x[x.found]
            rows.append(
                dict(
                    arm=arm,
                    stratum=stratum,
                    failures=len(x),
                    eligible=len(selected),
                    rate=len(selected) / len(x),
                    ancestors=x.root_id.nunique(),
                    qualified_roots=selected.root_id.nunique(),
                    physical_steps=x.cost.sum(),
                    roots_per_million=selected.root_id.nunique() * 1e6 / x.cost.sum(),
                    previously_unverified=(~selected.qualified_y).sum(),
                    censored=x.censored.sum(),
                    **x.outcome.value_counts().to_dict()
                )
            )
    summary = pd.DataFrame(rows).fillna(0)
    summary.to_csv(OUT / "handback_coverage.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cases = register()
    todo = [
        r
        for r in cases.to_dict("records")
        if not (CASES / r["instance_id"] / "choices.csv").exists()
    ]
    if todo:
        with get_context("fork").Pool(args.workers, initializer=initialize) as pool:
            for i, _ in enumerate(pool.imap_unordered(evaluate, todo, chunksize=1), 1):
                if i == 1 or i % 20 == 0:
                    print(i, len(todo), flush=True)
    report(cases)
