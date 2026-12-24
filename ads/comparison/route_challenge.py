"""Select curved-road development roots from qualified panels without reading policy outcomes."""

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import highway_panel
from ads.common.cross_domain_admission import read
from ads.common.randomness import named_stream
from ads.failure_search.control_margin import route_margin, winner
from ads.flow_planner.rounD.experiment_paths import TRAINING
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.vector_planner.inD import data, panels
from hierarchical_world_model.exid_ind.curved_qualification import reference_envelope
from process_dataset.comparison.refit_evt import challenge_levels
from process_dataset.shared.recording_split import SEED
from tools.artifact_paths import PROJECT_ROOT

ADS = PROJECT_ROOT / "results/ads"
CURVED = {"exiD": "carl", "rounD": "flow_planner", "inD": "vector_planner"}
BLOCK = 8


def disjoint(domain, pool):
    paths = {
        "exiD": "exiD/carl/independent/sealed_panel.json",
        "inD": "inD/vector_planner/evaluation/panel.json",
        "rounD": "rounD/flow_planner/independent/sealed_panels.json",
    }
    ring = domain == "rounD"
    sealed = read(ADS / paths[domain])["cohorts" if ring else "panels"]
    for layer in ("tail", "natural"):
        keys = [
            "instance_id",
            "physical_key" if ring else "root_sha256",
            "reference_identity" if ring else "exogenous_sha256",
        ]
        for column, key in zip(("instance", "root", "exogenous"), keys, strict=True):
            if set(pool[column]).intersection(row[key] for row in sealed[layer]):
                raise ValueError(f"Development and independent {domain} overlap at {key}")


def entries(domain):
    if domain == "exiD":
        obs = data.Observations(domain, highway_panel.WORLD)
        yield from (item for item in highway_panel.entries(obs) if item[0]["source"] == "tail")
    elif domain == "inD":
        obs = data.Observations(domain, data.WORLD)
        yield from panels.entries(obs, panels.REPAIR / "development", "tail")
    elif domain == "rounD":
        for row in read(TRAINING / "sealed_panels.json")["allocation"]["dev_tail"]:
            yield load_entry(row)
    else:
        raise ValueError(domain)


def roster(domain):
    levels = challenge_levels(domain)
    rows = []
    for meta, scene, plan, *_ in entries(domain):
        risk = reference_envelope(scene, plan)
        if "reference_event_risk" in meta:
            np.testing.assert_allclose(risk, meta["reference_event_risk"], atol=2e-6)
        site = scene.graph.spec.site if domain != "rounD" else -1
        blocked, coast_hit, lost, free = route_margin(scene, plan)
        rows.append(
            dict(
                instance=meta["instance_id"],
                root=meta["physical_key" if domain == "rounD" else "root_sha256"],
                exogenous=meta["reference_identity" if domain == "rounD" else "exogenous_sha256"],
                site=site,
                risk=risk,
                risk_cutoff=levels.get(site, levels[-1]),
                blocked=blocked,
                coast_hit_s=coast_hit,
                lost_margin=lost,
                free=free,
            )
        )
    pool = pd.DataFrame(rows)
    if len(pool) != {"exiD": 448, "inD": 320, "rounD": 256}[domain] or not all(
        pool[k].is_unique for k in ("instance", "root", "exogenous")
    ):
        raise ValueError("Incomplete or overlapping development panel")
    disjoint(domain, pool)
    rng = np.random.default_rng(named_stream(SEED, "route_margin", domain))
    pool = pool.iloc[rng.permutation(len(pool))].reset_index(drop=True)
    pool["draw"] = pool.index
    pool["block"] = pool.draw // BLOCK
    pool["uniform"] = pool.draw % BLOCK == 0
    pool["risk_only"] = False
    pool["reserve"] = False
    pool["fallback"] = False
    for _, block in pool.groupby("block"):
        index, fallback = winner(block)
        pool.loc[block.risk.idxmax(), "risk_only"] = True
        pool.loc[index, ["reserve", "fallback"]] = True, fallback
    return pool


def prepare(domain):
    pool = roster(domain)
    path = ADS / domain / "challenge/selection.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path), pool)
    else:
        pool.to_csv(path, index=False)
    print(
        domain,
        len(pool),
        pool.reserve.sum(),
        "fallback",
        pool.fallback.sum(),
        flush=True,
    )


def frozen_selection(domain, pool):
    """Keep blocks, probes and tie breaks fixed while restoring the training bank's cutoff."""
    if domain not in {"exiD", "inD"}:
        raise ValueError("Only the two changed domains need a cutoff check")
    parameters = pd.read_csv(
        ADS.parent / "evt" / domain / "refit_parameters.csv", float_precision="round_trip"
    )
    if parameters.old_z100.nunique() != 1:
        raise ValueError("Expected the original pooled threshold")
    original = pool.assign(risk_cutoff=parameters.old_z100.iloc[0])
    indices, fallback = zip(*(winner(group) for _, group in original.groupby("block")), strict=True)
    return original.loc[list(indices)].assign(fallback=list(fallback))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for domain in CURVED:
        prepare(domain)
