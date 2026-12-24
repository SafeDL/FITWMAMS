"""Native lanelet enrollment with the same site, severity and maneuver laws as the sealed panels."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.comparison import acceptance_intake as intake
from ads.comparison.lane_panels import collect, locations, read, seal, world_directory
from ads.comparison.protocol import SEED, freeze, seed, sha256

DOMAINS = ("exiD", "inD")
WIDTH = 500


class Meter:
    def __init__(self, pool):
        self.pool = pool
        self.checks = []

    def map(self, fn, jobs, **options):
        for job, outcome in zip(jobs, self.pool.map(fn, jobs, **options), strict=True):
            self.checks.append(
                {
                    "root_sha256": seal.root_digest(job[1]),
                    "background_steps": outcome["physical_steps"],
                    "qualified": outcome["qualified"],
                }
            )
            yield outcome


def profiles(domain, world):
    saved = read(locations(domain) / "mechanism/enrollment.json")["calibration"]
    folder = world / "qualification/gate_a_qualification"
    scope = read(folder / "tail.json")
    weights = {}
    for key, registered in saved.items():
        path = folder / (key + ".json")
        assert scope[key + "_sha256"] == registered["registered"]
        assert sha256(path) == registered["current"]
        weights[key] = read(path)["strata"]
        assert seal.content_digest(weights[key]) == registered["strata"]
    return weights, saved


def generate(domain, prior, extra=0):
    layer = prior + ("_extension" if extra else "")
    stream = seed("native_acceptance", domain, layer)
    folder = intake.folder(domain) / layer
    world = world_directory(domain)
    obs = seal.Observations(domain, world)
    weights, saved = profiles(domain, world)
    mass, rates = seal.proportions(obs, world, prior)
    cutoff = read(world / "slots/inputs.json")["threshold"]
    control = seal.Control(
        **read(world / "world_assets/causal_response_frozen.json")["control"]
    )
    upper = extra or (intake.CEILING if prior == "tail" else intake.CORE)
    edges = intake.cuts(domain)
    lock = folder / "protocol.json"
    freeze(
        lock,
        {
            "master": SEED,
            "stream": stream,
            "domain": domain,
            "prior": prior,
            "purpose": "final_test",
            "site_proportions": mass.tolist(),
            "tail_rates": rates.tolist(),
            "threshold": cutoff,
            "edges": edges,
            "calibration": saved,
            "width": WIDTH,
            "quota": 210,
            "limit": upper,
            "initial": extra or intake.CORE,
            "device": torch.cuda.get_device_name(),
            "source": sha256(Path(__file__)),
            "assign": sha256(Path(seal.__file__)),
            "world": sha256(world / "world_assets/frozen.json"),
            "flow": sha256(
                seal.world_component(world, "normalizing_flow")
                / (prior + "_staged_flow.pt")
            ),
        },
    )
    history = collect(domain, True)[0]
    audit = pd.read_csv(
        folder.parents[1] / "uniform_intake.csv.gz",
        usecols=["root_sha256", "exogenous_sha256"],
    )
    history.update(audit.root_sha256.dropna())
    history.update(audit.exogenous_sha256.dropna())
    slots = []
    costs = []
    physical = []
    counts = []
    start = perf_counter()
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(int, range(4)))
        sampler = seal.ScenarioSampler(domain, world, prior, "cuda")
        reference = seal.ReferenceSampler(obs, "cuda")
        for b, outer in enumerate(np.random.SeedSequence(stream).spawn(upper // WIDTH)):
            schedule, noise = outer.spawn(2)
            rng = np.random.default_rng(schedule)
            site = rng.choice(len(mass), size=WIDTH, p=mass)
            requested = list(
                zip(
                    site.tolist(),
                    (rng.random(WIDTH) < rates[site]).tolist(),
                    strict=True,
                )
            )
            path = folder / f"{b:03d}.pkl.gz"
            if path.exists():
                rows, items, checks, steps, seconds = pd.read_pickle(path)
                for r in rows:
                    history.update([r["root_sha256"], r["exogenous_sha256"]])
            else:
                meter = Meter(pool)
                begin = perf_counter()
                entries, plans, attempts = seal.assign_one_kind(
                    obs,
                    sampler,
                    reference,
                    meter,
                    control,
                    prior,
                    mass,
                    requested,
                    noise,
                    cutoff,
                    history,
                    history,
                    50000,
                    shape_weights=weights.get("heavy_share_calibration")
                    if prior == "tail"
                    else None,
                    maneuver_weights=weights.get("maneuver_calibration", {}).get(prior),
                )
                rows = []
                items = []
                for j, (entry, plan) in enumerate(zip(entries, plans, strict=True)):
                    scene = entry.pop("scene")
                    plan = plan[: len(scene["routes"])].copy()
                    meta = {
                        **entry,
                        "source": prior,
                        "site_id": obs.graph_for_topology(scene["topology"]).spec.site,
                    }
                    items.append((meta, scene, plan))
                    rows.append(
                        {
                            **entry,
                            "batch": b,
                            "slot": j,
                            "attempts": int(attempts[j]),
                            "admitted": True,
                            "risk": entry["reference_event_risk"],
                            "topology": scene["topology"],
                            "root_id": entry["root_sha256"],
                            "reference_sha256": hashlib.sha256(
                                plan.tobytes()
                            ).hexdigest(),
                        }
                    )
                checks = meter.checks
                steps = sum(r["background_steps"] for r in checks)
                seconds = perf_counter() - begin
                pending = path.with_suffix(".pending.gz")
                pd.to_pickle(
                    (rows, items, checks, steps, seconds),
                    pending,
                    compression={"method": "gzip", "compresslevel": 1},
                )
                pending.replace(path)
            assert len(items) == len(rows) == WIDTH
            assert [(r["topology"], r["risk"] > cutoff) for r in rows] == requested
            assert {r["root_sha256"] for r in rows} <= {
                r["root_sha256"] for r in checks if r["qualified"]
            }
            physical.extend({**r, "batch": b} for r in checks)
            slots.extend(rows)
            costs.append(
                {
                    "batch": b,
                    "proposed": sum(r["attempts"] for r in rows),
                    "admitted": WIDTH,
                    "background_steps": steps,
                    "wall_s": seconds,
                    "sha256": sha256(path),
                }
            )
            print(
                domain,
                layer,
                len(slots),
                costs[-1]["proposed"],
                steps,
                perf_counter() - start,
                flush=True,
            )
            if prior == "tail" and not extra and len(slots) % intake.CORE == 0:
                cells, chosen = intake.inventory(domain, pd.DataFrame(slots), edges)
                counts.extend(cells)
                if chosen or len(slots) == upper:
                    pd.DataFrame(counts).to_csv(folder / "inventory.csv", index=False)
                    pd.DataFrame(
                        chosen, columns=["method", "profile", "root_id"]
                    ).to_csv(folder / "quota.csv", index=False)
                    break
    data = pd.DataFrame(slots)
    for k in intake.IDENTITIES:
        assert data[k].is_unique and data[k].notna().all()
    pd.DataFrame(physical).to_csv(folder / "qualification.csv.gz", index=False)
    pd.DataFrame(costs).to_csv(folder / "cost.csv", index=False)
    data.to_csv(folder / "admission.csv.gz", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=DOMAINS)
    p.add_argument("prior", choices=["natural", "tail"])
    args = p.parse_args()
    torch.set_num_threads(1)
    generate(args.domain, args.prior)
