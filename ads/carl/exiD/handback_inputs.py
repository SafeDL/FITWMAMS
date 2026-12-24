"""Recover every valid training failure, including unwitnessed exiD cases."""

import json
from collections import Counter

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import highway_search as search
from ads.comparison.protocol import SEED, sha256
from tools.artifact_paths import resolve_artifact_path

OUT = search.ROOT / "handback"
SEARCH = search.ROOT / "search"


def restore_shape(folder, row):
    source = folder / "cases" / row["instance_id"]
    archive = source / "traces.npz"
    case = json.loads((source / "case.json").read_text())
    assert sha256(archive) == case["traces_sha256"]
    with np.load(archive) as data:
        end = max(1, row["ads_steps"] + int(not row["collision"]))
        return search.representation(
            data["base_trace"][:end], data["base_present"][:end].any(axis=0)
        )


def recover(repeat, count):
    folder = SEARCH / f"adaptive_{repeat}"
    protocol = json.loads((folder / "protocol.json").read_text())
    history = json.loads((search.ROOT / "repair/materials.json").read_text())
    ledgers = {resolve_artifact_path(k): v for k, v in history["ledger_sha256"].items()}
    ledger = folder / "outcomes.csv"
    assert sha256(ledger) == ledgers[ledger.resolve()]
    assert protocol["base_sha256"] == search.CHECKPOINT and protocol["seed"] == SEED
    stream = search.named_stream(SEED, "exid_carl_highway_search", repeat)
    assert stream == protocol["stream"]
    prior = np.random.default_rng(stream)
    state = search.Search(
        "adaptive",
        np.random.default_rng(search.named_stream(stream, "mutations")),
        protocol["budget"],
    )
    table = pd.read_csv(ledger, low_memory=False, float_precision="round_trip")
    assert table.physical_steps.sum() == protocol["budget"] == 450000
    counts = Counter()
    trial = 0
    started = False
    for idx, row in enumerate(table.to_dict("records")):
        if row["reason"] == "budget_censored_terminal":
            state.cost += row["physical_steps"]
            continue
        if row["operator"] == "shared":
            assert not started
            # Every discarded draw consumes exactly one fresh latent. The
            # logged hash identifies where to stop without scoring skipped draws.
            while True:
                topo = trial % count
                trial += 1
                if trial > 100000:
                    raise ValueError((repeat, idx, "unmatched prior stream"))
                if counts[topo] >= 70 // count + int(topo < 70 % count):
                    continue
                latent = search.draw_prior(topo, prior)
                if search.content_digest(latent.body()) == row["root_id"]:
                    break
            if row["eligible"]:
                counts[topo] += 1
            parent = None
            phase = "progress"
        else:
            if not started:
                assert sum(counts.values()) == 70
                state.pool.start(state.scores, state.rng)
                started = True
            latent, root, parent, operator, phase = state.next(prior, count)
            assert (root, operator, phase) == (
                row["root_id"],
                row["operator"],
                row["phase"],
            ), (repeat, idx, operator, row["operator"])
        if pd.notna(row["exogenous_sha256"]):
            assert (
                search.exogenous_digest(latent.reference) == row["exogenous_sha256"]
            ), (repeat, idx)
        if row["eligible"] and row["violation"] and row["world_valid_prefix"]:
            yield row, latent
        shape = restore_shape(folder, row) if row["qualified"] else None
        state.cost += row["physical_steps"]
        state.register(latent, row, shape, parent=parent, phase=phase)
    assert state.cost == 450000


def main():
    torch.set_num_threads(1)
    obs = search.Observations("exiD", search.WORLD)
    flow = search.ScenarioSampler("exiD", search.WORLD, "tail", "cuda")
    refs = search.ReferenceSampler(obs, "cuda")
    folder = OUT / "scenes"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for repeat in range(3):
        for row, latent in recover(repeat, flow.count):
            key = row["instance_id"]
            path = folder / (key + ".npz")
            if not path.exists():
                scene, plan = search.materialize(latent, flow, refs)
                encoded = search.encode_scene(scene)
                assert search.root_digest(encoded) == row["root_sha256"]
                assert (
                    search.content_digest(
                        [row["root_sha256"], row["exogenous_sha256"], encoded]
                    )
                    == key
                )
                if row["qualified"]:
                    with np.load(
                        SEARCH / f"adaptive_{repeat}" / "cases" / key / "traces.npz"
                    ) as prior:
                        np.testing.assert_array_equal(plan, prior["reference"])
                tmp = path.with_suffix(".pending.npz")
                np.savez_compressed(
                    tmp,
                    scene=json.dumps(encoded),
                    reference=plan,
                    reference_seed=latent.reference,
                )
                tmp.replace(path)
            rows.append(
                {
                    **{
                        k: row[k]
                        for k in (
                            "instance_id",
                            "root_id",
                            "root_sha256",
                            "exogenous_sha256",
                            "ads_steps",
                            "collision",
                            "offroad",
                            "qualified",
                            "reason",
                            "outcome_sha256",
                        )
                    },
                    "repeat": repeat,
                    "sha256": sha256(path),
                }
            )
        print(repeat, len(rows), flush=True)
    data = pd.DataFrame(rows)
    assert (
        len(data) == data.instance_id.nunique() == 730 and data.qualified.sum() == 539
    )
    data.to_csv(OUT / "failures.csv", index=False)


if __name__ == "__main__":
    main()
