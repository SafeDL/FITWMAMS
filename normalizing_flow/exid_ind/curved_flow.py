"""Fit and sample all three condition factors for the same multi-topology scene."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from normalizing_flow.exid_ind.curved_conditions import (
    C0_DIM,
    CONTEXT_DIM,
    K_DIM,
    Observations,
    Scene,
    anchor_range,
    constrain_knots,
    context,
    legal,
    project_initial,
)
from normalizing_flow.exid_ind.prepare_curved_flow import prepare
from normalizing_flow.exid_ind.relational_coordinates import decode_start, encode_start
from normalizing_flow.exid_ind.scene_structure import SceneStructure
from normalizing_flow.shared.conditional_stage import ConditionalStage
from normalizing_flow.shared.utils import select_device, set_seed
from process_dataset.exid_ind.curved_slots import CLASSES, SLOTS, decode_route
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import PROJECT_ROOT, relocated_source_digest
from tools.dataset_paths import world_component, world_directory

KINDS = ("tail", "natural")
EPOCHS = 35


class StagedFlow(nn.Module):
    def __init__(self, topology_count):
        super().__init__()
        features = CONTEXT_DIM * SLOTS + topology_count
        self.initial = ConditionalStage(SLOTS, C0_DIM, features, PROJECT_ROOT)
        self.knots = ConditionalStage(SLOTS, K_DIM, features + SLOTS * C0_DIM, PROJECT_ROOT)

    def knot_context(self, conditions, projected_c0, active):
        return torch.cat((conditions, self.initial.normalize(projected_c0, active).flatten(1)), dim=1)


def save_checkpoint(checkpoint, data):
    staging = checkpoint.with_suffix(".part.pt")
    torch.save(data, staging)
    staging.replace(checkpoint)


def load_inputs(folder):
    manifest = folder / "rows.csv"
    rows = pd.read_csv(manifest)
    structures, blocks = [], []
    for number, entries in rows.groupby("recording_id", sort=False):
        with np.load(folder / f"{number:02d}.npz") as data:
            block = {name: data[name] for name in data.files}
        source = json.loads((folder / f"{number:02d}.json").read_text())
        if len(source) != len(entries) or not np.array_equal(entries.record_index, np.arange(len(entries))):
            raise ValueError(f"Flow rows differ from per-recording arrays for {number}")
        blocks.append(block)
        structures.extend(source)
    arrays = {name: np.concatenate([item[name] for item in blocks]) for name in blocks[0]}
    return rows, structures, arrays


def encode_structures(structures):
    vocabulary = sorted({(actor[0], actor[1]) for actors in structures for actor in actors})
    tokens = {tuple(scene): i + 1 for i, scene in enumerate(vocabulary)}
    encoded = np.zeros((len(structures), SLOTS, 4), np.int32)
    for i, sample in enumerate(structures):
        encoded[i, :len(sample)] = [(tokens[(route, anchor)], cls, first, last)
                                    for route, anchor, cls, first, last in sample]
    return vocabulary, encoded


def fit_structures(rows, structures, n_classes, observations, device, epochs, kind, coordinates):
    models = {}
    for topo in range(len(observations.strata)):
        samples = [value for value, t in zip(structures, rows.topology, strict=True) if t == topo]
        if not samples:
            raise ValueError(f"No observations for {kind} p(M) at topology {topo}")
        vocabulary, encoded = encode_structures(samples)
        data = torch.as_tensor(encoded, dtype=torch.long, device=device)
        geometry, radius = None, 0.
        if coordinates == "relative":
            graph = observations.graph_for_topology(topo)
            route_points = [[0., 0., 0.]]
            for key, anchor in vocabulary:
                path = graph.route(*decode_route(key))
                lo, hi = anchor_range(path, anchor)
                route_points.append([*path.from_frenet((lo + hi) / 2)[:2], (hi - lo) / 2])
            geometry = np.asarray(route_points, np.float32)
            radius = 60. if observations.dataset == "exiD" else 30.
        model = SceneStructure(len(vocabulary), n_classes, geometry, radius).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.00003)
        losses = []
        for _ in range(epochs):
            batch_losses = []
            for ids in torch.randperm(len(data), device=device).split(128):
                loss = model.loss(data[ids])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                batch_losses.append(loss.detach())
            losses.append(float(torch.stack(batch_losses).mean()))
        models[topo] = {"state": model.cpu().state_dict(), "vocabulary": vocabulary, "loss": losses, "samples": len(data),
                        "route_geometry": geometry, "context_radius": radius}
        print(f"{kind} topology {topo}: p(M) {len(data)} windows, {len(vocabulary)} route/anchor tokens, loss {losses[-1]:.5f}",
              flush=True)
    return models


def dimension_bank(rows, structures, arrays, n_classes):
    pools = {kind: [] for kind in range(n_classes)}
    for i in np.flatnonzero(rows.split.eq("train")):
        for slot, item in enumerate(structures[i]):
            pools[item[2]].append(arrays["size"][i, slot])
    if not all(pools.values()):
        raise ValueError("Train dimension library lacks support for an observed class")
    return {kind: np.unique(np.stack(samples), axis=0) for kind, samples in pools.items()}


def fit_flow(model, arrays, population, train, device, epochs, *, kind):
    subset = {key: torch.as_tensor(value[population], device=device) for key, value in arrays.items()}
    train_mask = torch.as_tensor(train, device=device)
    stats = {key: torch.as_tensor(value, device=device) for key, value in arrays.items() if key in {"c0", "k", "active", "valid"}}
    normalizer = stats["active"] & train_mask[:, None]
    model.initial.fit_normalizer(stats["c0"], normalizer)
    model.knots.fit_normalizer(stats["k"], normalizer & stats["valid"][:, None])
    del stats
    active = subset["active"]
    c0 = model.initial.normalize(subset["c0"], active)
    knots = model.knots.normalize(subset["k"], active)
    conditions = subset["context"]
    knot_context = model.knot_context(conditions, subset["projected"], active)
    valid = subset["valid"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.000005)
    losses = []
    for epoch in range(epochs):
        batches = []
        for index in torch.randperm(len(c0), device=device).split(256):
            chosen = index[valid[index]]
            start = model.initial.training_nll(c0[index], active[index], conditions[index])
            knot = model.knots.training_nll(knots[chosen], active[chosen], knot_context[chosen]) if len(chosen) else start.new_zeros(())
            loss = start / C0_DIM + knot / K_DIM
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            batches.append(torch.stack((start, knot)).detach())
        c_loss, k_loss = torch.stack(batches).mean(0).cpu().tolist()
        losses.append({"epoch": epoch + 1, "c0_nll": c_loss, "knots_nll": k_loss})
        if (epoch + 1) % 5 == 0 or epoch in {0, epochs - 1}:
            print(kind, losses[-1], flush=True)
    return losses


def train(dataset, run, device, kinds, epochs):
    observations = Observations(dataset, run)
    observations.require_log_replay_gate()
    folder = world_component(run, "normalizing_flow") / "observations"
    rows, structures, arrays = load_inputs(folder)
    n_classes, topology_count = len(CLASSES[dataset]), len(observations.strata)
    sizes = dimension_bank(rows, structures, arrays, n_classes)
    prep = json.loads((folder / "inputs.json").read_text())
    coordinates = prep["protocol"].get("coordinates", "absolute")
    conditional_stage_path = Path(__file__).resolve().parents[1] / "shared/conditional_stage.py"
    inputs = {
        "prepared_rows_sha256": sha256(folder / "rows.csv"), "preparation_manifest_sha256": sha256(folder / "inputs.json"),
        "flow_source_sha256": sha256(Path(__file__)),
        "structure_source_sha256": sha256(Path(__file__).with_name("scene_structure.py")),
        "conditional_stage_sha256": sha256(conditional_stage_path),
        "kind_epochs": epochs, "seed": SEED,
    }
    output = world_component(run, "normalizing_flow")
    for kind in kinds:
        checkpoint = output / f"{kind}_staged_flow.pt"
        receipt = output / f"{kind}_staged_flow.json"
        if checkpoint.is_file() and receipt.is_file():
            evidence = json.loads(receipt.read_text())
            expected = evidence["inputs"].copy()
            for key, path in (
                ("flow_source_sha256", Path(__file__)),
                ("structure_source_sha256", Path(__file__).with_name("scene_structure.py")),
                ("conditional_stage_sha256", conditional_stage_path),
            ):
                expected[key] = relocated_source_digest(path, expected[key])
            if expected != inputs or evidence["sha256"] != sha256(checkpoint):
                raise ValueError(f"Existing frozen {kind} Flow or inputs changed")
            print(f"Verified existing {kind} checkpoint", flush=True)
            continue
        set_seed(SEED)
        population = rows["tail_eligible"].to_numpy() if kind == "tail" else rows.split.ne("test").to_numpy()
        selected = rows.loc[population]
        source = [item for item, keep in zip(structures, population, strict=True) if keep]
        print(f"{kind}: {len(selected)} fitting windows, {int(arrays['valid'][population].sum())} with legal C0", flush=True)
        model = StagedFlow(topology_count).to(device)
        if not np.isfinite(arrays["c0"]).all() or not arrays["valid"][population].any():
            raise ValueError(f"Invalid {kind} conditional training arrays")
        flow_loss = fit_flow(model, arrays, population, rows.split.eq("train").to_numpy(), device, epochs, kind=kind)
        p_m = fit_structures(selected, source, n_classes, observations, device, epochs, kind, coordinates)
        save_checkpoint(checkpoint, {
            "dataset": dataset, "kind": kind, "state": model.cpu().state_dict(),
            "topology_count": topology_count, "classes": list(CLASSES[dataset]), "p_m": p_m,
            "train_sizes": sizes, "speed_limit": prep["train_speed_limit_mps"],
            "coordinate_encoding": coordinates,
        })
        pd.DataFrame(flow_loss).to_csv(output / f"{kind}_training.csv", index=False)
        report = {
            "inputs": inputs, "sha256": sha256(checkpoint), "dataset": dataset, "kind": kind,
            "windows": len(selected), "fit_recordings": sorted(selected.recording_id.unique().tolist()),
            "standardization_and_sizes_recordings": sorted(rows.loc[rows.split.eq("train"), "recording_id"].unique().tolist()),
            "valid_k_rows": int(arrays["valid"][population].sum()),
            "k_fit_exclusions_by_split": selected.loc[~arrays["valid"][population]].groupby("split").size().to_dict(),
            "sampled_dimension_support": {CLASSES[dataset][c]: len(values) for c, values in sizes.items()},
            "structure": "Autoregressive categorical route/anchor, class and activity, conditional on map stratum.",
            "c0": "Masked conditional rational-quadratic spline flow with rotated box and road projection.",
            "k": "Four Frenet nodes, with conditional rational-quadratic spline draws given exact projected C0.",
        }
        receipt.write_text(json.dumps(report, indent=2) + "\n")


class ScenarioSampler:
    def __init__(self, dataset, run, kind, device):
        self.observations = Observations(dataset, run)
        self.device = device
        self.data = torch.load(world_component(run, "normalizing_flow") / f"{kind}_staged_flow.pt", weights_only=False, map_location="cpu")
        if (self.data["dataset"], self.data["kind"]) != (dataset, kind):
            raise ValueError("Incompatible Flow checkpoint")
        self.count = self.data["topology_count"]
        self.relative = self.data.get("coordinate_encoding") == "relative"
        self.flows = StagedFlow(self.count).to(device).eval()
        self.flows.load_state_dict(self.data["state"])
        self.structures = {}
        for i in range(self.count):
            fitted = self.data["p_m"][i]
            model = SceneStructure(len(fitted["vocabulary"]), len(self.data["classes"]), fitted.get("route_geometry"),
                                   fitted.get("context_radius", 0.)).to(device).eval()
            model.load_state_dict(fitted["state"])
            self.structures[i] = model

    def sample_knots(self, scenes, noise):
        if not scenes:
            return []
        if not all(legal(scene) for scene in scenes):
            raise ValueError("K requires the exact legal projected C0")
        conditions = torch.as_tensor(np.stack([context(scene, self.count) for scene in scenes]), device=self.device)
        starts = np.zeros((len(scenes), SLOTS, C0_DIM), np.float32)
        active = np.zeros((len(scenes), SLOTS), bool)
        for i, scene in enumerate(scenes):
            n = len(scene.route_keys)
            starts[i, :n] = encode_start(scene, scene.c0) if getattr(self, "relative", False) else scene.c0
            active[i, :n] = True
        starts, active = (torch.as_tensor(values, device=self.device) for values in (starts, active))
        values = self.flows.knots.decode(noise, active, self.flows.knot_context(conditions, starts, active))
        return [constrain_knots(scene, row[:len(scene.route_keys)]) for scene, row in zip(scenes, values, strict=True)]

    def decode(self, topology, structure_noise, dimension_noise, initial_noise, knot_noise):
        if (np.asarray(dimension_noise).shape != (len(structure_noise), SLOTS) or
                not np.all((dimension_noise >= 0.) & (dimension_noise < 1.))):
            raise ValueError("Expected one dimension uniform per slot")
        graph = self.observations.graph_for_topology(topology)
        sample = self.structures[topology].decode(torch.as_tensor(structure_noise, device=self.device))
        vocabulary = self.data["p_m"][topology]["vocabulary"]
        bank = self.data["train_sizes"]
        skeletons = []
        active = sample[..., 0] > 0
        for i, record in enumerate(sample):
            n = int(active[i].sum())
            record = record[:n]
            routes, anchors = zip(*(vocabulary[token - 1] for token in record[:, 0]), strict=True)
            classes, activity = record[:, 1], record[:, 2:]
            dimensions = np.stack([bank[c][int(dimension_noise[i, j] * len(bank[c]))] for j, c in enumerate(classes)])
            skeletons.append(Scene(graph, topology, routes, np.asarray(anchors), activity, classes, dimensions,
                                   np.zeros((n, C0_DIM), np.float32), np.zeros((n, K_DIM), np.float32)))
        conditions = torch.as_tensor(np.stack([context(scene, self.count) for scene in skeletons]), device=self.device)
        values = self.flows.initial.decode(initial_noise, torch.as_tensor(active, device=self.device), conditions)
        scenes = []
        for scene, row in zip(skeletons, values, strict=True):
            row = row[:len(scene.route_keys)]
            c0 = decode_start(scene, row) if self.relative else row
            scenes.append(replace(scene, c0=c0))
        corrections = [project_initial(scene, speed_limit=self.data["speed_limit"]) for scene in scenes]
        indices = np.asarray([i for i, scene in enumerate(corrections) if scene is not None], dtype=int)
        sampled = self.sample_knots([corrections[i] for i in indices], np.asarray(knot_noise)[indices])
        by_index = dict(zip(indices, sampled, strict=True))
        return [(scene, by_index.get(i)) for i, scene in enumerate(scenes)]

    def draw(self, topology, n, rng):
        return self.decode(topology, rng.random((n, SLOTS, 4), dtype=np.float32), rng.random((n, SLOTS)),
                           rng.standard_normal((n, SLOTS * C0_DIM), dtype=np.float32),
                           rng.standard_normal((n, SLOTS * K_DIM), dtype=np.float32))


def verify(observations, kinds):
    directory = world_component(observations.run, "normalizing_flow")
    receipts = []
    for kind in kinds:
        receipt = json.loads((directory / f"{kind}_staged_flow.json").read_bytes())
        if (receipt["kind"] != kind or receipt["dataset"] != observations.dataset
                or receipt["sha256"] != sha256(directory / f"{kind}_staged_flow.pt")
                or receipt["inputs"]["prepared_rows_sha256"] != sha256(directory / "observations/rows.csv")
                or receipt["inputs"]["preparation_manifest_sha256"] != sha256(directory / "observations/inputs.json")):
            raise ValueError(f"Frozen {kind} Flow does not match the domain observations or checkpoint")
        if kind == "natural" and any(observations.split["recordings"][str(number)]["split"] == "test"
                                     for number in receipt["fit_recordings"]):
            raise ValueError("Natural Flow fit includes Test recordings")
        receipts.append(receipt)
    return receipts


def main(dataset=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if dataset is None:
        parser.add_argument("dataset", choices=("exiD", "inD"))
    parser.add_argument("stage", choices=("train", "verify"), nargs="?", default="train")
    parser.add_argument("--run")
    parser.add_argument("--kinds", choices=KINDS, nargs="+", default=list(KINDS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--coordinates", choices=("absolute", "relative"))
    args = parser.parse_args()
    if dataset is None:
        dataset = args.dataset
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run = world_directory(dataset, args.run)
    observations = Observations(dataset, run)
    if args.stage == "verify":
        print(json.dumps(verify(observations, args.kinds), indent=2))
        return
    prepare(observations, args.workers, args.coordinates)
    train(dataset, run, select_device(args.device), tuple(args.kinds), args.epochs)
