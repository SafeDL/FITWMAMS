"""Bind inD development and search to disjoint roots and exogenous draws."""

import argparse

import pandas as pd

from ads.common.cross_domain_admission import (
    atomic_json,
    content_digest,
    locked,
    root_digest,
)
from ads.vector_planner.inD.data import COHORTS, PRIOR, RUN, WORLD, Observations, read
from hierarchical_world_model.exid_ind.curved_qualification import encode_scene
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT, resolve_artifact_path

REGISTRY = RUN / "search/exclusions.json"
KEYS = ("root_sha256", "exogenous_sha256")


def identity_sets(rows):
    keys = tuple({row[key] for row in rows} for key in KEYS)
    if any(any(not isinstance(key, str) or len(key) != 64 for key in group) for group in keys):
        raise ValueError("Invalid root or exogenous identity")
    return keys


def recorded(obs):
    table = obs.windows.query("slot_index >= 0 and split in ['train', 'val']")
    for row in table.sort_values(["recording_id", "slot_index"]).itertuples(index=False):
        recording = int(row.recording_id)
        if obs.split["recordings"][str(recording)]["split"] != row.split:
            raise ValueError("Recorded split differs from the frozen recording inventory")
        instance = f"inD:recorded:{recording:02d}:{row.ego_id}:{row.frame}"
        scene, _, _ = obs.scene(recording, row.slot_index)
        yield {"root_sha256": root_digest(encode_scene(scene)),
               "exogenous_sha256": content_digest(["observed", "inD", instance])}


def history_paths():
    return {
        PRIOR / "search_exclusions.json": "identities",
        PRIOR / "repair_exclusions.json": "identities",
        PRIOR / "keep_reservations.json": "identities",
        PRIOR / "development.json": "identities",
        COHORTS / "recorded_panel.json": "rows",
        **{PRIOR / f"{arm}_{repeat}/outcomes.csv": "ledger"
           for arm in ("adaptive", "uniform") for repeat in range(3)},
    }


def sources():
    files = [WORLD / "recording_split.json", WORLD / "slots/windows.csv", *history_paths()]
    files.extend(WORLD / "slots/recordings" / f"{int(number):02d}.npz"
                 for number, row in read(WORLD / "recording_split.json")["recordings"].items()
                 if row["split"] in ("train", "val"))
    return {str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in files}


def prepare():
    with locked(REGISTRY.with_suffix(".lock")):
        hashes = sources()
        if REGISTRY.is_file():
            recorded_hashes = {str(resolve_artifact_path(name, base=PROJECT_ROOT).relative_to(PROJECT_ROOT)): digest
                               for name, digest in read(REGISTRY)["sources_sha256"].items()}
            if recorded_hashes != hashes:
                raise ValueError("Exclusion inputs differ from the frozen registry")
            return
        rows = list(recorded(Observations("inD", WORLD)))
        counts = {"recorded_train_val": len(rows)}
        for path, field in history_paths().items():
            if field == "ledger":
                ledger = pd.read_csv(path, usecols=[*KEYS, "physical_steps"])
                block = ledger.loc[ledger.physical_steps.gt(0), list(KEYS)].to_dict("records")
            else:
                block = read(path)[field]
            counts[str(path.relative_to(RUN))] = len(block)
            rows.extend(block)
        identity_sets(rows)
        pairs = sorted({tuple(row[key] for key in KEYS) for row in rows})
        atomic_json(REGISTRY, {"dataset": "inD", "sources_sha256": hashes, "input_counts": counts,
                               "identities": [dict(zip(KEYS, pair, strict=True)) for pair in pairs]})
        print(f"inD exclusions: {len(pairs)} unique identity pairs", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
