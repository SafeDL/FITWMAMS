"""Rebuild only the replay tokens named by the archived Flow Planner batches."""

import json
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ads.common.nuplan import prepare_data as source
from ads.comparison.protocol import ADS, SEED, freeze, sha256
from ads.diffusion_planner import prepare_data as encoder
from ads.flow_planner.policy import FIELD_NAMES
from ads.flow_planner.rounD import joint_sequence_refit as joint

CACHE = ADS / "rounD/flow_planner/handback/native"


def schedule():
    info = json.loads(joint.PROTOCOL.read_text())
    assert info["batches_sha256"] == sha256(joint.BATCHES)
    with np.load(joint.BATCHES) as z:
        return json.loads(z["schedule"].tobytes())


def scenes(path):
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        location = db.execute("SELECT map_version FROM log").fetchone()[0]
    row = {
        "log": path.stem,
        "city": location,
        "map_name": location,
        "path": str(path),
        "purpose": "replay",
        "sha256": sha256(path),
    }
    return encoder.scene_candidates(row)


def roster():
    split = yaml.safe_load(source.SPLITTER.read_text())["log_splits"]
    reserved = {source.session_id(k) for k in split["val"] + split["test"]}
    root = source.WORKSPACE / "data/nuplan-v1.1/splits"
    reserved.update(
        source.session_id(p.stem) for p in (root / "train_development").glob("*.db")
    )
    files = sorted((root / "train_replay").glob("*.db"))
    assert len(files) == len({source.session_id(f.stem) for f in files}) == 605
    assert all(
        f.stem in split["train"] and source.session_id(f.stem) not in reserved
        for f in files
    )
    expected = {k for step in schedule()["updates"] for k in step["native"]}
    result = []
    with ProcessPoolExecutor(4) as executor:
        for i, rows in enumerate(executor.map(scenes, files)):
            for row in rows:
                uid = encoder.json_hash([row["log"], row["token"]])
                if uid in expected:
                    result.append(
                        {
                            "instance_id": uid,
                            **{
                                k: v
                                for k, v in row.items()
                                if k not in ("path", "tags")
                            },
                        }
                    )
            if i % 100 == 0:
                print(i, len(result), flush=True)
    table = pd.DataFrame(result)
    assert set(table.instance_id) == expected and len(table) == len(expected)
    return table


def process(row):
    path = (
        source.WORKSPACE / "data/nuplan-v1.1/splits/train_replay" / (row["log"] + ".db")
    )
    result = encoder.encode_scene({**row, "path": str(path)}, CACHE)
    assert result["scene_id"] == row["instance_id"] and "excluded" not in result, result
    return result["sha256"]


def register():
    CACHE.mkdir(exist_ok=True, parents=True)
    index = CACHE / "roster.csv"
    if not index.exists():
        roster().to_csv(index, index=False)
    table = pd.read_csv(index, dtype={"instance_id": str, "token": str, "sha256": str})
    assert set(table.instance_id) == {
        k for step in schedule()["updates"] for k in step["native"]
    }
    assert table.purpose.eq("replay").all()
    return table


def prepare():
    table = register()
    with ProcessPoolExecutor(4) as pool:
        hashes = []
        for value in pool.map(process, table.to_dict("records")):
            hashes.append(value)
            if len(hashes) % 100 == 0:
                print("encoded", len(hashes), flush=True)
    table["encoded"] = hashes
    table.to_csv(CACHE / "inputs.csv", index=False)
    freeze(
        CACHE / "protocol.json",
        {
            "master": SEED,
            "batches": sha256(joint.BATCHES),
            "roster": sha256(CACHE / "roster.csv"),
            "source": sha256(Path(__file__)),
            "processor": sha256(Path(encoder.__file__)),
            "configuration": sha256(encoder.CONFIG),
            "splits": sha256(source.SPLITTER),
            "inputs": sha256(CACHE / "inputs.csv"),
            "replay": len(table),
            "scope": "regenerated from recorded Train IDs; original encoded bytes unavailable for comparison",
        },
    )


def replay():
    info = json.loads((CACHE / "protocol.json").read_text())
    assert info["inputs"] == sha256(CACHE / "inputs.csv") and info["batches"] == sha256(
        joint.BATCHES
    )
    examples = {}
    for row in pd.read_csv(CACHE / "inputs.csv", dtype=str).itertuples():
        path = CACHE / "replay" / (row.instance_id + ".npz")
        assert sha256(path) == row.encoded and row.purpose == "replay"
        with np.load(path) as scene:
            features = {k: scene[k] for k in FIELD_NAMES.values() if k in scene}
            target = scene["ego_agent_future"].astype(np.float32)
        examples[row.instance_id] = {
            "instance_id": row.instance_id,
            "frame_id": 0,
            "features": features,
            "target": target,
            "valid": np.ones(len(target), bool),
        }
    assert len(examples) == info["replay"]
    return examples


if __name__ == "__main__":
    prepare()
