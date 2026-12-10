"""Compare staged rounD draws against the unchanged published joint flow."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import ks_2samp, wasserstein_distance

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from diffusion.rounD.reference import SAMPLES, curved_reference
from normalizing_flow.rounD.conditions import CONTEXT_DIM, Scene, legal, observation, observed_frames, project
from normalizing_flow.rounD.flow import FEATURES, TOTAL, ScenarioFlow
from normalizing_flow.rounD.staged_flow import C0_DIM, K_DIM, OUTPUT, ROOT, SLOTS, BASELINES, ScenarioSampler, constrain_knots, populations
from normalizing_flow.shared.model import build_coupling_flow
from process_dataset.rounD.config import RESULTS, EVT, HISTORY, K, N, SEED
from process_dataset.rounD.road import RoundaboutRoadGraph
from process_dataset.shared.geometry import wrap
from process_dataset.shared.multi_topology_evt import envelope_score
from process_dataset.shared.safety_envelope_risk import oriented_box_gap, oriented_pair_intrusion

DRAWS = 3000
RISK_FEATURES = ["risk", "peak_gap_m", "peak_heading_delta_rad", "intrusion_exposure_s", "actors"]
ZERO_RESIDUAL = np.zeros((K, len(SAMPLES), 2), np.float32)


class PublishedSingleStage(ScenarioFlow):
    def __init__(self, kind, graph, device):
        evidence = json.loads((BASELINES / "single_stage_flow" / f"{kind}_assets.json").read_text())
        path = BASELINES / "single_stage_flow" / f"{kind}_flow.pt"
        if file_hash(path) != evidence["sha256"]:
            raise ValueError(f"Frozen baseline checkpoint changed: {path}")
        self.checkpoint = torch.load(path, weights_only=False, map_location="cpu")
        self.model = build_coupling_flow(TOTAL, CONTEXT_DIM * SLOTS, ROOT).to(device).eval()
        self.model.load_state_dict(self.checkpoint["state"])
        self.graph, self.device = graph, device
        self.mean, self.std = [self.checkpoint[key] for key in ("mean", "std")]

from tools.dataset_paths import world_component


FLOW_RESULTS = world_component(RESULTS, "normalizing_flow")


def joint_risk(scene, states, present):
    traces = np.zeros((len(scene.routes) - 1, N))
    critical = (-1., -np.inf, 0.)
    for i in range(1, len(scene.routes)):
        steps = np.flatnonzero(present[0] & present[i])
        if not len(steps):
            continue
        a, b = states[0, steps], states[i, steps]
        score = oriented_pair_intrusion(a, scene.size[0], b, scene.size[i])
        traces[i - 1, steps] = score
        gap = oriented_box_gap(a[:, :3], scene.size[0], b[:, :3], scene.size[i])
        best = int(np.lexsort((-gap, score))[-1])
        critical = max(critical, (float(score[best]), -float(gap[best]), float(abs(wrap(b[best, 2] - a[best, 2])))))
    return {"risk": envelope_score(traces), "peak_gap_m": -critical[1], "peak_heading_delta_rad": critical[2],
            "intrusion_exposure_s": float((traces > 0).any(axis=0).sum() * .04), "actors": len(scene.routes)}


@lru_cache(maxsize=1)
def worker_graph():
    return RoundaboutRoadGraph()


def generated_risk(source):
    arms, routes, anchors, activity, raw_values, fixed_values, index = source
    graph = worker_graph()
    raw = Scene(routes, anchors, raw_values, graph, activity)
    before = (raw.size > 0).all() and legal(raw)
    if fixed_values is None:
        return {"arm": arms, "sample": index, "raw_legal": bool(before), "projected_legal": False,
                "topology": raw.graph.classify(raw.anchors[0])}
    scene = Scene(routes, anchors, fixed_values, graph, activity)
    ref = curved_reference(scene, ZERO_RESIDUAL)
    velocity = ref[..., 3, None] * np.stack((np.cos(ref[..., 2]), np.sin(ref[..., 2])), axis=-1)
    states = np.concatenate((ref[..., :3], velocity), axis=-1)
    first, last = scene.activity.T
    active = (np.arange(N) >= first[:, None]) & (np.arange(N) <= last[:, None])
    delta = np.linalg.norm(scene.start()[:, :2] - raw.start()[:, :2], axis=1)
    return {"arm": arms, "sample": index, "raw_legal": bool(before), "projected_legal": True,
            "topology": scene.graph.classify(scene.anchors[0]), "mean_displacement_m": float(delta.mean()),
            "max_displacement_m": float(delta.max()), **joint_risk(scene, states, active)}


def distances(sample, target, name, arm):
    rows = []
    for i, feature in enumerate(name):
        a, b = sample[:, i], target[:, i]
        if not len(a) or not len(b):
            continue
        wd = wasserstein_distance(a, b)
        rows.append({"arm": arm, "feature": feature, "draw_actors_or_windows": len(a), "source_actors_or_windows": len(b),
                     "ks": float(ks_2samp(a, b).statistic), "wasserstein": wd,
                     "wasserstein_source_sd": wd / max(float(np.std(b)), 1e-8)})
    return rows


def joint_comparison(sample, target, tail, *, seed):
    """Compare the joint risk profile and proximity of generated to source tail support."""
    if not len(sample) or not len(target):
        return {}
    scale = np.maximum(target.std(0), [.05, .1, .05, .1, .5])
    location = target.mean(0)
    sample, target, tail = [(x - location) / scale for x in (sample, target, tail)]
    directions = np.random.default_rng(seed).normal(size=(target.shape[1], 64))
    directions /= np.linalg.norm(directions, axis=0)
    a, b = sample @ directions, target @ directions
    sw = np.mean([wasserstein_distance(a[:, j], b[:, j]) for j in range(len(directions.T))])
    nearest = cKDTree(sample).query(tail)[0]
    return {"joint_sliced_wasserstein": float(sw), "source_tail_joint_dist_median": float(np.median(nearest)) if len(nearest) else np.nan,
            "source_tail_joint_dist_p90": float(np.quantile(nearest, .9)) if len(nearest) else np.nan}


def conditional_diversity(legacy, staged, observed):
    """Compare single-stage joint K spread and three-stage conditional K spread."""
    records = []
    for anchor, (scene, single_stage_ids) in enumerate(observed):
        n = 32
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 312, anchor]))
        common = rng.standard_normal((n, TOTAL), dtype=np.float32)
        baseline = list(legacy.decode(rng.choice(single_stage_ids, n), common))
        generated = staged.sample_knots([scene] * n, common[:, SLOTS * C0_DIM:SLOTS * (C0_DIM + K_DIM)])
        # The baseline can only produce joint C0/K draws. Its post-hoc knot
        # replacement is recorded separately from model-conditional sampling.
        controls = [constrain_knots(scene, item.physical[:, 6:]) for item in baseline]
        for arm, sequences, conditional in (("three_stage", generated, True), ("single_stage_k_only_posthoc", controls, False)):
            samples = np.asarray([sample.soft().reshape(-1) for sample in sequences])
            spread = pdist(samples) / np.sqrt(samples.shape[1] / 2)
            records.append({"anchor": anchor, "arm": arm, "conditional_k": conditional, "actors": len(scene.routes),
                            "mean_pairwise_rms_m": float(spread.mean()), "minimum_pairwise_rms_m": float(spread.min()),
                            "distinct_trajectories": len(np.unique(samples, axis=0))})
    return records


def run_kind(kind, graph, device, rows, pool):
    baseline = PublishedSingleStage(kind, graph, device)
    staged = ScenarioSampler(kind, graph, device)
    source = []
    for row in rows.itertuples(index=False):
        obs, state, _ = observation(row, graph)
        source.append((obs, state))
    source_actors = np.concatenate([scene.physical for scene, _ in source])
    source_metrics = []
    for row, (scene, state) in zip(rows.itertuples(index=False), source, strict=True):
        count = len(scene.routes)
        profile = joint_risk(scene, state[:count, HISTORY:HISTORY + N], observed_frames(row)[:count, HISTORY:HISTORY + N])
        source_metrics.append({"event_id": row.event_id, "topology": row.topology,
                               "all_source_risk": row.event_risk, "represented_source_risk": row.slot_risk, **profile})
    truth = pd.DataFrame(source_metrics)
    truth.to_csv(OUTPUT / f"{kind}_observed_joint_risk.csv", index=False)
    rng = np.random.default_rng(SEED + 21)
    uniform = rng.random(DRAWS)
    dimensions = rng.random(DRAWS)
    noise = rng.standard_normal((DRAWS, TOTAL), dtype=np.float32)
    all_results, physical, anchor_scenes = [], {"single_stage": [], "three_stage": []}, []
    for start in range(0, DRAWS, 128):
        index = slice(start, start + 128)
        sample_ids = (uniform[index] * len(baseline.checkpoint["routes"])).astype(int)
        staged_draws = staged.decode(uniform[index], dimensions[index], noise[index, :SLOTS * C0_DIM],
                                     noise[index, SLOTS * C0_DIM:SLOTS * (C0_DIM + K_DIM)])
        single_stage_draws = []
        for raw in baseline.decode(sample_ids, noise[index]):
            fixed, valid = project(raw)
            single_stage_draws.append((raw, fixed if valid else None))
        jobs = []
        for arm, draws in (("single_stage", single_stage_draws), ("three_stage", staged_draws)):
            for number, (raw, fixed) in enumerate(draws, start=start):
                jobs.append((arm, raw.routes, raw.anchors, raw.activity, raw.physical,
                             fixed.physical if fixed is not None else None, number))
                if fixed is not None:
                    physical[arm].append(fixed.physical)
                    if arm == "three_stage" and len(anchor_scenes) < 32 and number % 89 == 0:
                        candidates = np.flatnonzero((baseline.checkpoint["contexts"][..., 0] > 0).sum(axis=1) == len(fixed.routes))
                        distance = np.square(baseline.checkpoint["contexts"][candidates] - fixed.context()).sum(axis=(1, 2))
                        anchor_scenes.append((fixed, candidates[np.argsort(distance, kind="stable")[:8]]))
        all_results.extend(pool.map(generated_risk, jobs, chunksize=8))
    table = pd.DataFrame(all_results)
    table.to_csv(OUTPUT / f"{kind}_flow_draws.csv", index=False)
    marginal, joint, statistics = [], [], []
    threshold = json.loads((EVT / "evt_population.json").read_text())["u"]
    for arm, x in table.groupby("arm"):
        accepted = x[x.projected_legal]
        marginal.extend(distances(np.concatenate(physical[arm]), source_actors, FEATURES, arm))
        for topology in ("all", *sorted(truth.topology.unique())):
            target = truth if topology == "all" else truth[truth.topology.eq(topology)]
            generated = accepted if topology == "all" else accepted[accepted.topology.eq(topology)]
            rows = distances(generated[RISK_FEATURES].to_numpy(), target[RISK_FEATURES].to_numpy(), RISK_FEATURES, arm)
            joint.extend(row | {"topology": topology} for row in rows)
            statistics.append({"arm": arm, "topology": topology, "generated_windows": len(generated),
                               "generated_above_pot": int(generated.risk.gt(threshold).sum()), "source_windows": len(target),
                               "represented_source_above_pot": int(target.represented_source_risk.gt(threshold).sum()),
                               "all_source_above_pot": int(target.all_source_risk.gt(threshold).sum()),
                               **joint_comparison(generated[RISK_FEATURES].to_numpy(), target[RISK_FEATURES].to_numpy(),
                                                  target.loc[target.represented_source_risk.gt(threshold), RISK_FEATURES].to_numpy(), seed=SEED)})
    pd.DataFrame(marginal).to_csv(OUTPUT / f"{kind}_marginals.csv", index=False)
    pd.DataFrame(joint).to_csv(OUTPUT / f"{kind}_joint_risk_distances.csv", index=False)
    pd.DataFrame(statistics).to_csv(OUTPUT / f"{kind}_tail_coverage.csv", index=False)
    pd.DataFrame(conditional_diversity(baseline, staged, anchor_scenes)).to_csv(OUTPUT / f"{kind}_fixed_c0_diversity.csv", index=False)
    return table.groupby("arm")[["raw_legal", "projected_legal", "mean_displacement_m", "max_displacement_m"]].mean().to_dict("index")


def run(device, workers):
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select FITWMAMS_ROUND_RUN=traffic_world for world qualification")
    _, cohorts = populations()
    weight_hashes = {kind: {"three_stage": file_hash(FLOW_RESULTS / f"{kind}_staged_flow.pt"),
                            "single_stage": file_hash(BASELINES / "single_stage_flow" / f"{kind}_flow.pt")} for kind in cohorts}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        summary = {kind: run_kind(kind, RoundaboutRoadGraph(), device, rows, pool) for kind, rows in cohorts.items()}
    write_json(OUTPUT / "flow_comparison.json", {"seed": SEED + 21, "draws_per_arm_per_population": DRAWS,
               "paired_randomness": "common structure uniforms and base normal columns; independent empirical size uniform",
               "joint_scope": "pairwise observed or generated PCHIP soft plan SEI, peak gap and angle, exposure and actor count",
               "source_tail_scope": "same 1,321 representable source-tail windows; single-stage checkpoint fit on 1,646 executable source-tail windows",
               "weight_sha256": weight_hashes, "distributions": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    run(args.device, args.workers)
