"""Recover failure and verification times on the highD physical-step clock."""

import json

import numpy as np
import pandas as pd

from ads.comparison.highD.search_lineage import BUDGET, HIGH, HZ
from process_dataset.shared.recording_split import SEED, sha256

PLANNERS = ("carl", "diffusion_planner")
METHODS = ("natural_clearance", "tail_prior", "cem", "adaptive_default")
SUMMARY = (
    HIGH.parent / "dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv"
)
CSV = HIGH / "evaluation/search_efficiency.csv"
KEY = ["planner", "method"]


def _read(planner, method, row):
    from ads.comparison import closed_loop_discovery_report as report
    from ads.comparison.closed_loop_supply import read_csv
    from ads.comparison.protocol import seed

    stage = "supply" if method == "adaptive_default" else "alignment"
    folder = (
        "supply/discovery/0" if stage == "supply" else f"discovery/alignment/0/{method}"
    )
    path = HIGH / planner / "closed_loop" / folder
    receipt = json.loads((path / "receipt.json").read_text())
    audit = (
        "supply_isolation.csv"
        if stage == "supply"
        else "discovery_alignment_isolation.csv"
    )
    for name in ("protocol.json", "attempts.csv.gz", "events.csv.gz", audit):
        if sha256(path / name) != receipt[name]:
            raise ValueError(f"Changed search evidence: {path / name}")
    spec = json.loads((path / "protocol.json").read_text())
    prior = "natural" if method == "natural_clearance" else "tail"
    assert spec["master"] == SEED and spec["run"] == row.run == 0
    assert spec["planner"] == spec["group"] == planner and spec["domain"] == "highD"
    assert spec["method"] == method and spec["stage"] == row.source_stage == stage
    assert spec["limit"] == row.physical_steps == BUDGET and spec["frequency_hz"] == HZ
    assert spec["world"] == "M2-Final" and spec["shield"] is False
    assert spec["prior"] == prior and spec["stream"] == row.stream
    assert spec["prior_stream"] == seed(spec["stream"], prior)
    isolation = read_csv(path / audit)
    assert len(isolation) and isolation.overlap.eq(0).all() and row.overlap == 0
    data = read_csv(path / "attempts.csv.gz", low_memory=False)
    report._ledger(data.assign(Q_hb=False), read_csv(path / "events.csv.gz"), spec)
    # Natural screening includes one invalid non-violation per planner. Its cost
    # stays in the ledger, while only failures on valid prefixes are counted.
    assert data.loc[data.F, "world_valid_prefix"].all()
    assert data[data.F].groupby("outcome_sha256").Q.nunique().eq(1).all()
    assert data.F.equals(data.violation.eq(True))
    incomplete = data.censored_stage.eq("witness")
    assert data.loc[incomplete, "after"].eq(BUDGET).all()
    unresolved = data.new_failure & ~data.Q & ~incomplete
    assert data.loc[unresolved, "witness_kind"].eq("library_exhausted").all()
    fixed = tuple(
        spec[k] for k in ("weight", "policy_randomness", "isolation", "stream")
    )
    return fixed, data


def events(data):
    """A duplicate may have a successful witness but earns no new discovery."""
    result = (
        data.loc[
            data.F, ["attempt", "f_at", "q_at", "new_failure", "Q", "censored_stage"]
        ]
        .sort_values("f_at")
        .copy()
    )
    result["f_at"] = result.f_at.astype("int64")
    result["q_at"] = result.q_at.astype("Int64")
    result["outcome"] = np.select(
        [~result.new_failure, result.Q, result.censored_stage.eq("witness")],
        ["repeat", "verified", "censored"],
        default="unverified",
    )
    return result[["attempt", "f_at", "q_at", "outcome"]]


def validate(frame):
    report = pd.read_csv(SUMMARY)
    frozen = report[report.domain.eq("highD")].set_index(KEY, verify_integrity=True)
    assert len(frozen) == len(PLANNERS) * len(METHODS)
    assert not frame.duplicated([*KEY, "attempt"]).any()
    assert frame.outcome.isin(["repeat", "verified", "unverified", "censored"]).all()
    assert frame.f_at.between(1, BUDGET).all()
    unique = frame[frame.outcome.ne("repeat")]
    assert unique.q_at.notna().equals(unique.outcome.eq("verified"))
    paid = frame[frame.q_at.notna()]
    assert paid.q_at.gt(paid.f_at).all() and paid.q_at.le(BUDGET).all()
    assert frame.groupby(KEY).ngroups == len(frozen)
    for key, part in frame.groupby(KEY):
        row = frozen.loc[key]
        assert row.run == row.overlap == 0 and row.physical_steps == BUDGET
        assert part.f_at.is_monotonic_increasing and part.f_at.is_unique
        assert part.outcome.ne("repeat").sum() == row.F
        assert part.outcome.eq("verified").sum() == row.Q
        assert (
            part.loc[part.outcome.eq("censored"), "f_at"].isin([part.f_at.max()]).all()
        )


def rebuild():
    summary = pd.read_csv(SUMMARY)
    report = summary[summary.domain.eq("highD")].set_index(KEY, verify_integrity=True)
    frames = []
    for planner in PLANNERS:
        settings = set()
        for method in METHODS:
            fixed, data = _read(planner, method, report.loc[(planner, method)])
            settings.add(fixed)
            frames.append(events(data).assign(planner=planner, method=method))
        assert len(settings) == 1
    frame = pd.concat(frames, ignore_index=True)
    validate(frame)
    frame[[*KEY, "attempt", "f_at", "q_at", "outcome"]].to_csv(CSV, index=False)
    print(CSV)


if __name__ == "__main__":
    rebuild()
