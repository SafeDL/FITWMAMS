"""Freeze development candidate batches and input-only rankings before policy calls."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.comparison import curved_intake as curves
from ads.comparison.highD import discovery as high
from ads.comparison.physical_budget import Meter
from ads.comparison.protocol import ADS, SEED, freeze, seed, sha256
from ads.comparison.risk_challenge import levels
from ads.comparison.route_challenge import CURVED
from hierarchical_world_model.exid_ind.curved_qualification import (
    encode_scene,
    restore_scene,
)
from normalizing_flow.rounD.conditions import Scene

WIDTH = 8
SLOTS = 2
BATCHES = 64
DOMAINS = ("highD", *CURVED)


def location(domain, prior):
    if domain == "highD":
        base = ADS / domain / "safety"
    else:
        base = ADS / domain / CURVED[domain] / "diagnostic_search"
    return base / "discovery/controls" / prior


def select(group, slots=SLOTS):
    eligible = group[group.admitted]
    return {
        "order": eligible.index[:slots],
        "gap": eligible.sort_values("gap", kind="stable").index[:slots],
        "risk": eligible.sort_values("risk", ascending=False, kind="stable").index[
            :slots
        ],
    }


def encode(domain, entry):
    if domain == "highD":
        return entry
    meta, scene, plan = entry[:3]
    if domain == "rounD":
        payload = (scene.routes, scene.anchors, scene.physical, scene.activity)
    else:
        payload = encode_scene(scene)
    return meta, payload, plan


def decode(domain, payload, obs=None):
    if domain == "highD":
        payload.validate()
        return payload
    meta, scene, plan = payload
    if domain == "rounD":
        routes, anchors, physical, activity = scene
        world = Scene(
            routes, anchors, physical, curves.ring.search_roots.graph(), activity
        )
        assert curves.ring.base.physical_key(world) == meta["physical_key"]
        return meta, world, plan
    world = restore_scene(obs.graph_for_topology(scene["topology"]), scene)
    assert curves.search.root_digest(encode_scene(world)) == meta["root_sha256"]
    return meta, world, plan, None


def generate(domain, prior):
    stream = seed("controls", domain, prior)
    dest = location(domain, prior)
    freeze(
        dest / "protocol.json",
        {
            "domain": domain,
            "prior": prior,
            "stream": stream,
            "master": SEED,
            "width": WIDTH,
            "slots": SLOTS,
            "batches": BATCHES,
            "device": torch.cuda.get_device_name(),
            "source": sha256(Path(__file__)),
            "intake": sha256(Path((high if domain == "highD" else curves).__file__)),
        },
    )
    path = dest / "admission.csv"
    if path.exists():
        load(domain, prior)
        return
    model, _ = levels(domain)
    endpoint = model.u - model.beta / model.xi if model.xi < 0 else np.inf
    start = perf_counter()
    gen = (
        high.source(stream, prior)[0]
        if domain == "highD"
        else curves.source(domain, prior, stream)
    )
    cases = {}
    rows = []
    for i in range(WIDTH * BATCHES):
        before = perf_counter()
        row = {"proposal_index": i, "batch": i // WIDTH, "reason": "projection"}
        if domain == "highD":
            meter = high.StraightMeter(149)
            entry = high.draw(gen, meter, row)
        else:
            meter = Meter(149)
            latent, root = gen.sample()
            row["root_id"] = root
            entry = gen.prepare(latent, row, meter)
        if entry is not None:
            assert row["instance_id"] not in cases
            cases[row["instance_id"]] = encode(domain, entry)
            row.update(reason="admitted", outside_support=row["risk"] >= endpoint)
        row.update(
            admitted=entry is not None,
            background_steps=meter.paid["background"],
            elapsed_s=perf_counter() - before,
        )
        rows.append(row)
        if (i + 1) % 64 == 0:
            print(domain, prior, i + 1, len(cases), perf_counter() - start, flush=True)
    table = pd.DataFrame(rows)
    for key in ("root_id", "root_sha256", "exogenous_sha256", "instance_id"):
        assert table.loc[table.admitted, key].is_unique
    for key in ("order", "gap", "risk"):
        table["selected_" + key] = False
    for _, group in table.groupby("batch"):
        t = perf_counter()
        selections = select(group)
        table.loc[group.index, "batch_sort_s"] = perf_counter() - t
        for key, idx in selections.items():
            table.loc[idx, "selected_" + key] = True
    if "reference_seed" in table:
        table["reference_seed"] = pd.array(
            [r.get("reference_seed") for r in rows], dtype="Int64"
        )
    pd.to_pickle(cases, dest / "inputs.pkl")
    table.to_csv(path, index=False, mode="x")
    load(domain, prior)


def load(domain, prior):
    dest = location(domain, prior)
    table = pd.read_csv(dest / "admission.csv", float_precision="round_trip")
    cases = pd.read_pickle(dest / "inputs.pkl")
    assert table.proposal_index.tolist() == list(range(WIDTH * BATCHES))
    assert list(cases) == table.loc[table.admitted, "instance_id"].tolist()
    for _, group in table.groupby("batch"):
        for key, idx in select(group).items():
            assert set(idx) == set(group.index[group["selected_" + key]])
    return table, cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("prior", choices=("natural", "tail"))
    torch.set_num_threads(1)
    generate(**vars(parser.parse_args()))
