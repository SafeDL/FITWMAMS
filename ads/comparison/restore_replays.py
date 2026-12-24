"""Restore archived ADS GIFs without changing the simulation inputs or manifests."""

import csv
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image

from ads.comparison.paired_replays import ADS, FIG, replay, road_graph
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT

ARCHIVE = "a64e327fee5fe69f517a1aa56898e91bc23cafb7"
MANIFESTS = (ADS / "dataset_comparison/paired_replays.csv", ADS / "highD/challenge/replication/replays.csv")
HANDBACK = ADS / "exiD/carl/handback"


def source(path, staging):
    """Read removed tables from the pre-cleanup tree, leaving local deletions intact."""
    if path.is_file():
        return path
    relative = path.relative_to(PROJECT_ROOT)
    copy = staging / relative
    if not copy.exists():
        data = subprocess.check_output(["git", "show", f"{ARCHIVE}:{relative}"], cwd=PROJECT_ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(data)
    return copy


@lru_cache(None)
def index(path):
    return pd.read_csv(path, low_memory=False).set_index("instance_id", verify_integrity=True)


def scene_map(uid):
    path = HANDBACK / "scenes" / f"{uid}.npz"
    if sha256(path) != index(HANDBACK / "failures.csv").at[uid, "sha256"]:
        raise ValueError(f"Scene changed: {path}")
    with np.load(path) as scene:
        topology = json.loads(scene["scene"].item())["topology"]
    split = PROJECT_ROOT / "results/hierarchical_world_model/exiD/recording_split.json"
    site = json.loads(split.read_text())["strata"][topology]
    return site["site"], site["variant"], np.nan


def metadata(row, staging):
    uid = row["instance_id"]
    if row["dataset"] == "highD":
        return None
    if row["dataset"] == "rounD":
        path = ADS / "rounD/flow_planner/independent/playbacks/playback_index.csv"
        case = index(source(path, staging)).loc[uid]
        if case.csv_sha256 != row["csv_sha256"]:
            raise ValueError(f"Conflicting rounD evidence for {uid}")
        return case.official_terminal, case.repaired_terminal
    if Path(row["csv"]).name == "frames.csv":
        return scene_map(uid)
    paths = {
        "inD": "inD/vector_planner/evaluation/20260926/Base.csv",
        "exiD": "exiD/carl/independent/Base.csv",
    }
    case = index(ADS / paths[row["dataset"]]).loc[uid]
    return int(case.site_id), case.variant, case.recording_id


def receipts():
    seen = set()
    for manifest in MANIFESTS:
        with manifest.open() as stream:
            for row in csv.DictReader(stream):
                relative = Path(row["gif"]).relative_to("figures/ads")
                if relative in seen:
                    raise ValueError(f"Duplicate GIF: {relative}")
                seen.add(relative)
                yield row, relative


def verified_job(row, staging):
    path = source(PROJECT_ROOT / row["csv"], staging)
    if sha256(path) != row["csv_sha256"]:
        raise ValueError(f"Trajectory changed: {path}")
    return row["dataset"], row["ads"], path, row["instance_id"], metadata(row, staging)


def missing_replays(staging, destination):
    for row, relative in receipts():
        output = destination / relative
        if output.exists():
            if sha256(output) != row["gif_sha256"]:
                raise ValueError(f"Existing GIF differs from its receipt: {output}")
            continue
        yield verified_job(row, staging), staging, relative, output, row["gif_sha256"]


def restore(item):
    job, staging, relative, output, expected = item
    receipt = replay(job, output_root=staging)
    if receipt["gif_sha256"] != expected or PROJECT_ROOT / receipt["gif"] != staging / relative:
        raise ValueError(f"Rendered GIF differs from its receipt: {relative}")
    output.parent.mkdir(parents=True, exist_ok=True)
    (staging / relative).replace(output)


def verified_handback(data):
    (uid,) = data.instance_id.unique()
    corrected = data[data.arm == "Verified handback"]
    original = data[data.arm == "Original student"]
    np.testing.assert_array_equal(original.frame.unique(), np.arange(original.frame.max() + 1))
    choices = pd.read_csv(HANDBACK / "handback_choices.csv")
    (choice,) = choices[(choices.instance_id == uid) & (choices.arm == "minimal")].itertuples()
    path = HANDBACK / "cases" / uid / "minimal.npz"
    if sha256(path) != choice.trace_sha256 or not choice.found:
        raise ValueError(f"Unverified handback: {uid}")
    np.testing.assert_array_equal(data.start, choice.frame)
    np.testing.assert_array_equal(data.returned, choice.returned)
    with np.load(path) as trace:
        np.testing.assert_array_equal(np.argwhere(trace["present"]), corrected[["frame", "slot"]])
        np.testing.assert_allclose(
            trace["trace"][trace["present"], :4], corrected[["x", "y", "yaw", "speed"]], atol=1e-8
        )
    prefix = ["frame", "slot", "x", "y", "yaw", "speed"]
    np.testing.assert_array_equal(
        original.loc[original.frame <= choice.frame, prefix],
        corrected.loc[corrected.frame <= choice.frame, prefix],
    )
    return scene_map(uid)


def handback(staging, destination):
    relative = Path("exiD/carl/handback/handback_playback.gif")
    output = destination / relative
    data = pd.read_csv(HANDBACK / "handback_playback.csv", float_precision="round_trip")
    if not output.exists():
        from ads.carl.exiD.handback_playback import render

        render(data, road_graph("exiD", verified_handback(data)), output=staging / relative.parent)
    # This separate demonstration has a frame table but no historical GIF digest.
    with Image.open(output if output.exists() else staging / relative) as image:
        if image.n_frames != data.frame.nunique():
            raise ValueError(f"Missing handback frames: {output}")
        for tick in range(image.n_frames):
            image.seek(tick)
            image.load()
            if image.info["duration"] != 40:
                raise ValueError(f"Handback timing drift at tick {tick}")
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        (staging / relative).replace(output)


def main(destination=FIG):
    with TemporaryDirectory(dir=PROJECT_ROOT, prefix=".pending-replays-") as temp:
        staging = Path(temp)
        jobs = list(missing_replays(staging, destination))
        if jobs:
            with ProcessPoolExecutor(max_workers=8) as pool:
                list(pool.map(restore, jobs))
        handback(staging, destination)
    print(f"Rebuilt {len(jobs)} missing indexed GIFs. Verified both manifests and handback timing.")


if __name__ == "__main__":
    main()
