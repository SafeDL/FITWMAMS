"""Verify and publish the three-arm measured-history recording regression."""

from itertools import combinations
from shutil import copy2

import pandas as pd

from ads.common.instances import file_hash
from ads.common.new_ads_cases import freeze
from ads.common.reporting import write_json
from ads.flow_planner.rounD import independent_evaluate as evaluation
from ads.flow_planner.rounD.independent_artifacts import plot_effects
from ads.flow_planner.rounD.independent_evaluate import ARM_NAMES, DEST, ROOT
from tools.artifact_paths import resolve_artifact_path

RUN = DEST / "measured_history"
RECEIPT = RUN / "execution_receipt.json"


def tables(cases):
    tables = {}
    for arm in ARM_NAMES:
        output = RUN / arm
        source = output / f"{arm}_recorded.csv"
        data = pd.read_csv(source)
        if len(data) != len(cases):
            raise ValueError(f"Expected {len(cases)} measured windows for {arm}, found {len(data)}")
        identity = evaluation.IDENTITY
        legacy = pd.read_csv(DEST / source.name)
        pd.testing.assert_frame_equal(data[identity], legacy[identity])
        for row in data.itertuples():
            rel = output / "traces" / arm / "recorded" / f"{row.instance_id}.npz"
            if resolve_artifact_path(row.trace, base=ROOT) != rel or file_hash(rel) != row.trace_sha256:
                raise ValueError(f"Measured-history trajectory differs from its receipt: {rel}")
        if not data.finite.all() or not data.violation.equals(data.collision | data.offroad):
            raise ValueError(f"Invalid measured terminal state for {arm}")
        tables[arm] = data
    return tables


def main():
    cases = evaluation.execution()["recorded"]
    raw = tables(cases)
    overall, records = [], []
    for reference, candidate in combinations(ARM_NAMES, 2):
        a, b = raw[reference], raw[candidate]
        overall.extend(evaluation.paired_outcomes(a, b, "recorded", reference, candidate))
        for recording, block in a.groupby("recording_id"):
            records.extend(
                dict(row, recording_id=int(recording)) for row in evaluation.paired_outcomes(
                    block, b.loc[block.index], "recorded", reference, candidate, estimate_intervals=False)
            )
    historical = RUN / "route_history_control"
    historical.mkdir(exist_ok=True)
    tables_to_write = {"recorded.csv": pd.DataFrame(overall), "recorded_by_recording.csv": pd.DataFrame(records)}
    old_hashes = evaluation.read_artifact_json(evaluation.RESULT)["evidence_sha256"]
    for name, frame in tables_to_write.items():
        if not (historical / name).is_file():
            if file_hash(DEST / name) != old_hashes[name]:
                raise ValueError(f"The legacy summary differs from its sealed hash: {name}")
            copy2(DEST / name, historical / name)
        target = DEST / name
        pending = target.with_suffix(".pending")
        frame.to_csv(pending, index=False, float_format="%.10g")
        pending.replace(target)

    recorded = tables_to_write["recorded.csv"]
    official, keep, repaired = ARM_NAMES
    measured = recorded.set_index(["reference", "candidate", "endpoint"])
    figure_path = plot_effects(
        recorded, ARM_NAMES, [("recorded", key) for key in evaluation.ENDPOINTS],
        "recorded_measured_history_safety", "Measured-history recording regression",
        "2,338 paired windows  ·  recording-cluster intervals in recorded.csv", "Tail-Repaired effect on event rate (pp)",
        100., RUN,
    )
    evidence = dict(
        windows=len(cases), policy_windows=len(cases) * len(ARM_NAMES), execution_sha256=file_hash(evaluation.PROTOCOL),
        measured_pre_window_history=True, numerical_blas_threads=1,
        outcomes_sha256={arm: file_hash(RUN / arm / f"{arm}_recorded.csv") for arm in ARM_NAMES},
        summaries_sha256={name: file_hash(DEST / name) for name in tables_to_write},
        official_vs_repaired_recorded_improvement=all(
            measured.at[(official, repaired, key), "difference"] < 0 for key in ("violation", "collision")),
    )
    if RECEIPT.is_file():
        previous = evaluation.read_artifact_json(RECEIPT)
        freeze(RECEIPT, evidence | {"figure": previous["figure"]})
    else:
        freeze(RECEIPT, evidence | {"figure": figure_path})
    write_json(RUN / "figure.json", figure_path)
    print(recorded.loc[recorded.endpoint.isin(("violation", "collision", "offroad"))].to_string(index=False))


if __name__ == "__main__":
    main()
