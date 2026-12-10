"""Audit saved maneuver labels; never fit a policy or integrate traffic."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hierarchical_world_model.src.evaluation.frozen_assets import verify_frozen_assets
from hierarchical_world_model.src.evaluation.maneuver_completion import OUT, collect_metrics
from hierarchical_world_model.src.evaluation.response.data import sha
from tools.artifact_paths import resolve_artifact_path


def verify():
    """Check retained source identities, metric denominators and published figures."""
    assets = json.loads((OUT / "asset_freeze.json").read_text())["assets"]
    assert len(assets) == 10
    verify_frozen_assets(assets)
    labels = pd.read_csv(OUT / "event_labels.csv", low_memory=False)
    assert len(labels) == 19659
    assert (labels.completed == labels.old_completed).all()
    missing_traces = []
    for path, group in labels.groupby("raw_path"):
        assert group.raw_sha256.nunique() == 1
        current = resolve_artifact_path(path, base=ROOT)
        if current.is_file():
            assert sha(current) == group.raw_sha256.iloc[0], current
        else:
            missing_traces.append(current)
    short = labels[
        labels.scope.eq("new_short")
        & labels.reference.eq("diffusion")
        & labels["mode"].eq("tracker")
    ]
    assert len(short) == 27
    assert short.new_crossed_expected.sum() == 27
    assert short.new_completed.sum() == 19
    long = labels[
        labels.split.eq("test")
        & labels.scope.eq("new_long_log")
        & labels["mode"].eq("history_full")
    ]
    assert len(long) == 645 and long.new_completed.sum() == 639
    corrected = pd.read_csv(OUT / "factual_corrected_event_runs.csv")
    assert len(corrected) == 5772
    controlled = pd.read_csv(OUT / "controlled_metric_impact.csv")
    assert len(controlled) == 294
    assert (controlled.old_completed == controlled.new_completed).all()
    roads = pd.read_csv(OUT / "road_corrected_runs.csv")
    assert len(roads) == 576
    for row in roads.itertuples():
        raw = (
            OUT.parent
            / "road"
            / row.version
            / f"{row.recording:02d}_{row.direction}_{row.repeat:02d}.npz"
        )
        assert sha(raw) == row.raw_sha256, raw
    manifest = json.loads(
        (OUT.parent.parent / "figures/figure_manifest.json").read_text()
    )
    figures = {entry["path"]: entry["sha256"] for entry in manifest.values()}
    assert all(sha(resolve_artifact_path(name, base=ROOT)) == digest for name, digest in figures.items())
    for name, digest in json.loads(
        (OUT.parent.parent / "figures/input_hashes.json").read_text()
    ).items():
        if name.startswith(str(OUT.relative_to(ROOT)) + "/"):
            assert sha(ROOT / name) == digest, name
    if missing_traces:
        directories = ", ".join(sorted({str(path.parent) for path in missing_traces}))
        raise FileNotFoundError(f"{len(missing_traces):,} factual trace files are missing from {directories}")
    print("PASS: retained metric evidence, raw hashes, assets and 26 figures verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["summarize", "verify"])
    args = parser.parse_args()
    if args.phase == "summarize":
        collect_metrics()
    else:
        verify()


if __name__ == "__main__":
    main()
