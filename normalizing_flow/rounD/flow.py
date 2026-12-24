"""Train topology-conditioned rational-quadratic spline flows."""

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp, wasserstein_distance

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from normalizing_flow.rounD.conditions import (
    CONTEXT_DIM,
    DIM,
    Scene,
    legal,
    observation,
    project,
    read_events,
)
from normalizing_flow.shared.model import build_coupling_flow
from normalizing_flow.shared.utils import set_seed
from process_dataset.rounD.config import RESULTS, SEED, WORK, K
from process_dataset.rounD.road import RoundaboutRoadGraph
from tools.artifact_paths import PROJECT_ROOT as ROOT
from tools.dataset_paths import world_component

FEATURES = ("lane_fraction", "lateral_m", "heading_offset_rad", "speed_mps", "length_m", "width_m",
            "progress_at_2s_m", "progress_2_to_4s_m", "progress_4_to_end_m",
            "lateral_at_2s_m", "lateral_at_4s_m", "lateral_at_end_m")
EPOCHS = 35
TOTAL = (K + 1) * DIM


def training_arrays(events, graph):
    data, contexts, routes, anchors, activity = [], [], [], [], []
    for event in events.itertuples(index=False):
        scene, _, _ = observation(event, graph)
        padded = np.zeros((K + 1, DIM), np.float32)
        padded[:len(scene.routes)] = scene.physical
        data.append(padded)
        contexts.append(scene.context())
        routes.append(scene.routes)
        anchors.append(scene.anchors.tolist())
        activity.append(scene.activity)
    return np.stack(data), np.stack(contexts), routes, anchors, activity


def train(kind, rows, cache, device):
    set_seed(SEED)
    data, ctx, routes, anchors, activity = cache
    subset = rows["tail"].to_numpy() if kind == "tail" else (rows.split != "test").to_numpy()
    data, ctx = data[subset], ctx[subset]
    mask = ctx[:, :, 0].astype(bool)
    mean, std = data[mask].mean(0), np.maximum(data[mask].std(0), .035)
    x = torch.as_tensor((data - mean) / std, device=device)
    c = torch.as_tensor(ctx.reshape(len(ctx), -1), device=device)
    active = torch.as_tensor(mask[:, :, None], device=device)
    model = build_coupling_flow(TOTAL, CONTEXT_DIM * (K + 1), ROOT).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.000005)
    log = []
    for epoch in range(EPOCHS):
        updates = []
        model.train()
        for ids in torch.randperm(len(x), device=device).split(256):
            values = x[ids] + torch.randn_like(x[ids]) * .015
            values = torch.where(active[ids], values, torch.randn_like(values))
            loss = -model.log_prob(values.flatten(1), context=c[ids]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            updates.append(float(loss.detach()))
        log.append({"epoch": epoch + 1, "nll_augmented": float(np.mean(updates))})
        if epoch % 10 == 0:
            print(kind, log[-1], flush=True)
    target = WORK / f"{kind}_flow.pt"
    torch.save({"state": model.cpu().state_dict(), "mean": mean, "std": std,
                "contexts": ctx, "routes": [routes[i] for i in np.flatnonzero(subset)],
                "anchors": [anchors[i] for i in np.flatnonzero(subset)],
                "activity": [activity[i] for i in np.flatnonzero(subset)]}, target)
    path = world_component(RESULTS, "normalizing_flow")
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(path / f"{kind}_training.csv", index=False)
    write_json(path / f"{kind}_assets.json", {"sample_rows": int(subset.sum()), "epochs": EPOCHS,
        "seed": SEED, "recordings": sorted(map(int, rows[subset].recording_id.unique())),
        "physical_features": list(FEATURES), "checkpoint": str(target), "sha256": file_hash(target),
        "protocol": "empirical joint route, participant mask and map-boundary entry/exit structure; conditional spline flow on joint initial state and future knots; unused slots use normal augmentation"})
    return data[mask]


class ScenarioFlow:
    def __init__(self, kind, graph, device):
        checkpoint = torch.load(WORK / f"{kind}_flow.pt", weights_only=False, map_location="cpu")
        self.model = build_coupling_flow(TOTAL, CONTEXT_DIM * (K + 1), ROOT).to(device).eval()
        self.model.load_state_dict(checkpoint["state"])
        self.graph, self.device, self.checkpoint = graph, device, checkpoint
        self.mean, self.std = [checkpoint[key] for key in ("mean", "std")]

    @torch.inference_mode()
    def decode(self, ids, noise):
        ctx = self.checkpoint["contexts"][ids]
        context = torch.as_tensor(ctx.reshape(len(ids), -1), device=self.device)
        z = torch.as_tensor(noise, dtype=torch.float32, device=self.device)
        features = self.model._transform.inverse(z, context=context)[0]
        features = features.cpu().numpy().reshape(-1, K + 1, DIM) * self.std + self.mean
        for i, values in zip(ids, features):
            routes = self.checkpoint["routes"][i]
            yield Scene(routes, np.asarray(self.checkpoint["anchors"][i]), values[:len(routes)], self.graph,
                        self.checkpoint["activity"][i].copy())

    def draw(self, n, rng):
        ids = rng.integers(len(self.checkpoint["routes"]), size=n)
        noise = rng.standard_normal((n, TOTAL), dtype=np.float32)
        return self.decode(ids, noise)


def diagnostics(kind, fit, rows, graph, device):
    flow = ScenarioFlow(kind, graph, device)
    rng = np.random.default_rng(SEED + 21)
    reported, after = [], []
    for offset in range(0, 3000, 100):
        for i, sample in enumerate(flow.draw(100, rng), start=offset):
            before = legal(sample) if (sample.size > 0).all() else False
            result, valid = project(sample)
            delta = np.linalg.norm(sample.start()[:, :2] - result.start()[:, :2], axis=1)
            reported.append({"sample": i, "initial_legal": before, "projected_legal": valid,
                             "max_displacement_m": float(delta.max()), "mean_displacement_m": float(delta.mean()),
                             "represented_vehicles": len(sample.routes)})
            if valid:
                after.append(result.physical)
    report = pd.DataFrame(reported)
    path = world_component(RESULTS, "normalizing_flow")
    report.to_csv(path / f"{kind}_projection.csv", index=False)
    comparison = np.concatenate(after)
    reference = [observation(row, graph)[0].physical for row in
                 rows.loc[(rows.split == "test") & ((kind == "natural") | rows["tail"])].itertuples(index=False)]
    test = np.concatenate(reference)
    stats = []
    for label, population in (("fit_population", fit), ("test_recordings_descriptive", test)):
        for index, name in enumerate(FEATURES):
            stats.append({"reference": label, "feature": name, "sample_count": len(comparison),
                          "observed_count": len(population), "observed_mean": population[:, index].mean(),
                          "generated_mean": comparison[:, index].mean(),
                          "wasserstein": wasserstein_distance(population[:, index], comparison[:, index]),
                          "ks": ks_2samp(population[:, index], comparison[:, index]).statistic})
    pd.DataFrame(stats).to_csv(path / f"{kind}_marginals.csv", index=False)
    print(kind, report[["initial_legal", "projected_legal", "max_displacement_m"]].mean().to_dict(), flush=True)


def run(device):
    rows = read_events()
    graph = RoundaboutRoadGraph()
    cached = training_arrays(rows, graph)
    for kind in ("tail", "natural"):
        fit = train(kind, rows, cached, device)
        diagnostics(kind, fit, rows, graph, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args().device)
