"""Independent unranked roots. Stop quota expansion on input inventory alone."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.common.randomness import PolicyRandomContext
from ads.comparison import prior_controls as controls
from ads.comparison.protocol import DOMAINS, SEED, freeze, seed, sha256
from ads.comparison.risk_challenge import levels
from ads.failure_search.risk_quota import PROFILES, capacity, risk_pools, select

CORE = 5000
CEILING = 15000
BATCH = 50
SITES = {"highD": 1, "rounD": 1, "exiD": 7, "inD": 5}
IDENTITIES = ("root_id", "root_sha256", "exogenous_sha256", "instance_id")


def folder(domain):
    return controls.location(domain, "tail").parents[2] / "acceptance"


def cuts(domain):
    model, edges = levels(domain)
    return {
        "evt": [float(x) for x in edges],
        "empirical": np.quantile(
            model.calibration_values, [0.99, 0.995, 0.998, 0.999]
        ).tolist(),
    }


def banks(domain, data, edges):
    if data.topology.nunique() != SITES[domain]:
        raise ValueError("Missing topology in quota inventory")
    return {
        k: risk_pools(data.root_id, data.topology, data.risk, v, SEED)
        for k, v in edges.items()
    }


def inventory(domain, pool, edges):
    required = 35 // SITES[domain]
    sets = banks(domain, pool, edges)
    rows = []
    for name, cells in sets.items():
        for (site, band), members in cells.items():
            n = required * (3, 2, 3)[band]
            rows.append(
                {
                    "domain": domain,
                    "size": len(pool),
                    "method": name,
                    "site": site,
                    "band": band,
                    "roots": len(members),
                    "shortfall": max(0, n - len(members)),
                    "deliverable": 6 * SITES[domain] * capacity(cells),
                }
            )
    chosen = []
    if min(map(capacity, sets.values())) >= required:
        for method, cells in sets.items():
            for profile in PROFILES:
                roots = select(cells, profile, required)
                assert len(set(roots)) == len(roots) == 210
                chosen.extend(
                    {"method": method, "profile": profile, "root_id": k} for k in roots
                )
    return rows, chosen


def straight(src):
    high = controls.high
    begin = src.index
    before = src.generation_physics_steps
    src.rejections.clear()
    items = src.sample(BATCH)
    rows = []
    for rejected in src.rejections:
        rows.append(
            {
                "proposal_index": rejected["prior_draw_index"],
                "root_id": rejected["root_sample_id"],
                "exogenous_sha256": rejected["exogenous_sha256"],
                "reason": "|".join(rejected["reasons"]),
                "admitted": False,
            }
        )
    for item, risk in zip(items, high.probe_risk(items), strict=True):
        assert item.purpose == "final_test"
        rows.append(
            {
                "proposal_index": item.source_metadata["prior_draw_index"],
                "root_id": item.root_sample_id,
                "root_sha256": high.physical(item),
                "instance_id": item.instance_hash,
                "exogenous_sha256": high.array_hash(
                    item.event.exogenous_state.as_dict(), {}
                ),
                "reference_sha256": high.array_hash(
                    {"plan": item.event.soft_reference}, {}
                ),
                "topology": 0,
                "risk": float(risk),
                "admitted": True,
                "reason": "admitted",
            }
        )
    rows.sort(key=lambda x: x["proposal_index"])
    assert [r["proposal_index"] for r in rows] == list(range(begin, src.index))
    return rows, items, src.index, src.generation_physics_steps - before


def curved(src):
    rows, items = [], []
    while len(items) < BATCH:
        meter = controls.Meter(149)
        latent, root = src.sample()
        row = {"proposal_index": src.draws - 1, "root_id": root, "reason": "projection"}
        item = src.prepare(latent, row, meter)
        if "reference_seed" in row:
            row["reference_seed"] = str(row["reference_seed"])
        if src.domain == "rounD" and "policy_mode" in row:
            row.update(
                policy_mode="final_test",
                policy_seed=SEED,
                policy_stream=PolicyRandomContext(
                    "diffusion_planner", SEED, "final_test", root
                ).identity,
            )
            if item is not None:
                item[0].update(policy_mode="final_test", policy_seed=SEED)
        if item is not None:
            items.append(controls.encode(src.domain, item))
            row.update(reason="admitted")
        row.update(admitted=item is not None, background_steps=meter.paid["background"])
        rows.append(row)
    state = src.draws, src.rng.bit_generator.state
    return rows, items, state, sum(r["background_steps"] for r in rows)


def generate(domain, prior, extra=0):
    if extra not in (0, 2500, 5000):
        raise ValueError("Unplanned independent increment")
    layer = prior + ("_extension" if extra else "")
    dest = folder(domain) / layer
    stream = seed("acceptance", domain, layer)
    high = domain == "highD"
    src = (
        controls.high.source(stream, prior, "final_test")[0]
        if high
        else controls.curves.source(domain, prior, stream)
    )
    edges = cuts(domain)
    limit = extra or (CEILING if prior == "tail" else CORE)
    freeze(
        dest / "protocol.json",
        {
            "master": SEED,
            "stream": stream,
            "domain": domain,
            "prior": prior,
            "purpose": "final_test",
            "width": BATCH,
            "initial": extra or CORE,
            "limit": limit,
            "strata": SITES[domain],
            "profiles": {k: list(v) for k, v in PROFILES.items()},
            "edges": edges,
            "quota": 210,
            "device": torch.cuda.get_device_name(),
            "source": {
                p.name: sha256(p)
                for p in map(
                    Path,
                    (
                        __file__,
                        controls.__file__,
                        (controls.high if high else controls.curves).__file__,
                    ),
                )
            },
        },
    )
    records, costs, counts = [], [], []
    start = perf_counter()
    for b in range(limit // BATCH):
        path = dest / f"{b:03d}.pkl.gz"
        if path.exists():
            rows, items, state, steps, seconds = pd.read_pickle(path)
            if high:
                src.index = state
            else:
                src.draws, src.rng.bit_generator.state = state
        else:
            before = perf_counter()
            rows, items, state, steps = straight(src) if high else curved(src)
            seconds = perf_counter() - before
            pending = path.with_suffix(".pending.gz")
            pd.to_pickle(
                (rows, items, state, steps, seconds),
                pending,
                compression={"method": "gzip", "compresslevel": 1},
            )
            pending.replace(path)
        keys = [i.instance_hash if high else i[0]["instance_id"] for i in items]
        assert keys == [r["instance_id"] for r in rows if r["admitted"]]
        assert len(keys) == BATCH
        records.extend(dict(batch=b, **r) for r in rows)
        costs.append(
            {
                "batch": b,
                "proposed": len(rows),
                "admitted": len(keys),
                "background_steps": steps,
                "wall_s": seconds,
                "sha256": sha256(path),
            }
        )
        size = BATCH * (b + 1)
        print(
            domain, layer, size, len(records), steps, perf_counter() - start, flush=True
        )
        if not extra and prior == "tail" and size % CORE == 0:
            admitted = pd.DataFrame([r for r in records if r["admitted"]])
            cells, chosen = inventory(domain, admitted, edges)
            counts.extend(cells)
            if chosen or size == limit:
                pd.DataFrame(counts).to_csv(dest / "inventory.csv", index=False)
                pd.DataFrame(chosen, columns=["method", "profile", "root_id"]).to_csv(
                    dest / "quota.csv", index=False
                )
                break
    data = pd.DataFrame(records)
    assert data.proposal_index.tolist() == list(range(len(data)))
    selected = data[data.admitted]
    for k in IDENTITIES:
        assert selected[k].notna().all() and selected[k].is_unique
    assert len(selected) == size
    pd.DataFrame(costs).to_csv(dest / "cost.csv", index=False)
    data.to_csv(dest / "admission.csv.gz", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("prior", choices=["natural", "tail"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    generate(args.domain, args.prior)
