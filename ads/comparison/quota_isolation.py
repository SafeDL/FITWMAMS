"""Audit only identities, without opening policy labels."""

import json

import pandas as pd

from ads.comparison import acceptance as study
from ads.comparison import matching_search as matching
from ads.comparison.protocol import ADS, SEED, TABLES


def history(domain, planner):
    root = ADS / domain / planner
    if domain == "highD":
        base = root / "repair/independent"
        cols = ["instance_id", "root", "exogenous_sha256", "policy_stream_id"]
        if planner == "carl":
            return pd.read_csv(base / "paired.csv", usecols=cols + ["panel"]).query(
                "panel=='tail_generated'"
            )[cols]
        return pd.read_csv(base / "tail_generated.csv", usecols=cols)
    if domain == "rounD":
        panel = json.loads((root / "independent/sealed_panels.json").read_text())[
            "cohorts"
        ]["tail"]
        return pd.DataFrame(panel)[
            ["instance_id", "root_id", "physical_key", "reference_identity"]
        ]
    path = root / (
        "independent/Base.csv" if domain == "exiD" else f"evaluation/{SEED}/Base.csv"
    )
    return (
        pd.read_csv(
            path, usecols=["source", "instance_id", "root_sha256", "exogenous_sha256"]
        )
        .query("source=='tail'")
        .drop(columns="source")
    )


def isolation(domain, bank):
    keys = matching.identities(bank)
    result = {}
    for group, (d, planner) in study.GROUPS.items():
        if d != domain:
            continue
        panel = history(d, planner)
        assert (
            len(panel) == panel.instance_id.nunique() == 5000
            and panel.notna().all().all()
        )
        overlaps = {k: len(keys.intersection(panel[k])) for k in panel}
        assert not any(overlaps.values()), (group, overlaps)
        old = pd.read_csv(
            TABLES / f"{group}_quota_execution.csv.gz", usecols=["instance_id"]
        )
        result[group] = {
            "stage_3_2": len(panel),
            "overlap": overlaps,
            "prior_quota_instances": len(keys.intersection(old.instance_id)),
        }
    reserved = matching.verify(domain)
    assert keys <= reserved
    denied = study.trial.previous(domain, "formal")
    root = matching.root(domain)
    for folder in (root, root.parent / "formal"):
        for file in folder.rglob("attempts.csv.gz"):
            denied.update(matching.keys(file))
        for file in folder.rglob("progress.pkl"):
            if not (file.parent / "attempts.csv.gz").exists():
                denied.update(
                    matching.identities(pd.DataFrame(pd.read_pickle(file)["rows"]))
                )
    if domain in study.native.DOMAINS:
        denied.update(
            matching.keys(study.intake.folder(domain).parent / "uniform_intake.csv.gz")
        )
    if domain == "exiD":
        denied.update(matching.keys(ADS / "exiD/carl/handback/failures.csv"))
    for file in TABLES.glob(f"{domain}_conditional_knots/*.csv"):
        denied.update(matching.keys(file))
    assert keys.isdisjoint(denied), (domain, len(keys & denied))
    return {
        "groups": result,
        "identities": len(keys),
        "reserved": len(keys & reserved),
        "development_search_repair_overlap": len(keys & denied),
    }
