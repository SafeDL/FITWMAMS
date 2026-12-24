"""Fit and sample the three-stage roundabout scene condition distribution."""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from torch import nn

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from normalizing_flow.rounD.conditions import (
    CONTEXT_DIM,
    DIM,
    Scene,
    lane_range,
    legal,
    observation,
    read_events,
)
from normalizing_flow.shared.conditional_stage import ConditionalStage
from normalizing_flow.shared.utils import set_seed
from process_dataset.rounD.config import EVT, RESULTS, SEED, K
from process_dataset.rounD.road import RoundaboutRoadGraph
from process_dataset.shared.geometry import wrap
from process_dataset.shared.safety_envelope_risk import oriented_box_gap
from tools.artifact_paths import PROJECT_ROOT as ROOT
from tools.dataset_paths import world_component

SLOTS = K + 1
C0_DIM = 4
K_DIM = 6
M_DIM = SLOTS * CONTEXT_DIM
EPOCHS = 35
OUTPUT = world_component(RESULTS, "normalizing_flow")
BASELINES = ROOT / "results/normalizing_flow/rounD/baselines"


def project_initial(scene):
    """Project the initial state with fixed map support, sizes and activity."""
    values = scene.physical.copy()
    if not np.isfinite(values[:, :6]).all() or (scene.size <= 0).any():
        return scene, False
    values[:, 0] = np.clip(values[:, 0], .001, .999)
    values[:, 2] = np.clip(wrap(values[:, 2]), -.82, .82)
    values[:, 3] = np.clip(values[:, 3], 0., 20.)
    corrected = Scene(scene.routes, scene.anchors.copy(), values, scene.graph, scene.activity.copy())
    poses = corrected.start()
    raw = scene.start()
    present = scene.activity[:, 0]
    for i, (route, anchor) in enumerate(zip(scene.paths, scene.anchors)):
        same_time = np.flatnonzero(present[:i] == present[i])
        if (scene.graph.on_road(poses[i], scene.size[i]) and
                (oriented_box_gap(poses[i], scene.size[i], poses[same_time], scene.size[same_time]) > .02).all()):
            continue
        a, b = lane_range(route, anchor)
        progress = a + values[i, 0] * (b - a)
        candidates = np.asarray([(np.clip(progress + offset, a + .02, b - .02),
                                  values[i, 1] * shrink, values[i, 2] * turn)
                                 for offset in (0., -.4, .4, -.8, .8, -1.6, 1.6, -3.2, 3.2, -5.5, 5.5)
                                 for shrink, turn in ((1., 1.), (.5, .65), (0., 0.))])
        trial = route.from_frenet(*candidates.T)
        legal_trials = scene.graph.on_road(trial, scene.size[i])
        if len(same_time):
            separation = oriented_box_gap(trial[:, None], scene.size[i], poses[same_time], scene.size[same_time])
            legal_trials &= (separation > .02).all(axis=1)
        if not legal_trials.any():
            return corrected, False
        delta = np.square(trial[:, :2] - raw[i, :2]).sum(axis=1)
        delta += .15 * np.square(candidates[:, 2] - values[i, 2])
        best = np.argmin(np.where(legal_trials, delta, np.inf))
        s, d, yaw = candidates[best]
        values[i, :3] = ((s - a) / (b - a), d, yaw)
        poses[i] = trial[best]
    return corrected, legal(corrected)


def constrain_knots(scene, knots):
    values = scene.physical.copy()
    values[:, 6:9] = np.maximum(knots[:, :3], 0.)
    remaining = np.asarray([path.s[-1] for path in scene.paths]) - scene.initial_s()
    distance = values[:, 6:9].sum(axis=1)
    values[:, 6:9] *= np.minimum(1., np.maximum(remaining, 0.) / np.maximum(distance, 1e-8))[:, None]
    # Scene.soft applies the map corridor projection at the sampled knots.
    # Preserve lateral support at wider junctions in the conditional output.
    values[:, 9:] = knots[:, 3:]
    return Scene(scene.routes, scene.anchors.copy(), values, scene.graph, scene.activity.copy())


def tensor_inputs(context, values, device):
    active = torch.as_tensor(context[..., 0] > 0, device=device)
    condition = torch.as_tensor(context, device=device, dtype=torch.float32).flatten(1)
    features = torch.as_tensor(values, device=device, dtype=torch.float32)
    return active, condition, features


def matching_dimensions(query, bank_context, bank_values, uniform):
    """Empirical Train-only D, matched on count and nearby structure context."""
    result = np.empty((len(query), SLOTS, 2), dtype=np.float32)
    counts = (query[..., 0] > 0).sum(axis=1)
    bank_counts = (bank_context[..., 0] > 0).sum(axis=1)
    for count in np.unique(counts):
        indices = np.flatnonzero(counts == count)
        pool = np.flatnonzero(bank_counts == count)
        if not len(pool):
            raise ValueError(f"No Train dimension support for {count} active actors")
        candidates = min(8, len(pool))
        distances = cdist(query[indices, :count].reshape(len(indices), -1),
                          bank_context[pool, :count].reshape(len(pool), -1), metric="sqeuclidean")
        nearest = np.argsort(distances, axis=1, kind="stable")[:, :candidates]
        choices = np.minimum((uniform[indices] * candidates).astype(int), candidates - 1)
        result[indices] = bank_values[pool[nearest[np.arange(len(indices)), choices]]]
    return result


class StagedFlow(nn.Module):
    """Empirical p(M|topo) and spline p(C0|M,topo), p(K|C0proj,M,topo)."""

    def __init__(self):
        super().__init__()
        self.initial = ConditionalStage(SLOTS, C0_DIM, M_DIM, ROOT)
        self.knots = ConditionalStage(SLOTS, K_DIM, M_DIM + SLOTS * C0_DIM, ROOT)

    def knot_context(self, context, c0, active):
        return torch.cat((context, self.initial.normalize(c0, active).flatten(1)), dim=1)


class ScenarioSampler:
    def __init__(self, kind, graph, device, *, checkpoint=None):
        path = checkpoint or OUTPUT / f"{kind}_staged_flow.pt"
        self.data = torch.load(path, weights_only=False, map_location="cpu")
        self.model = StagedFlow().to(device).eval()
        self.model.load_state_dict(self.data["state"])
        self.graph, self.device = graph, device

    def sample_knots(self, scenes, noise):
        """Generate K conditional on the exact already legal model inputs."""
        if not scenes:
            return []
        if not all(legal(scene) for scene in scenes):
            raise ValueError("K requires a legal projected initial state")
        contexts = np.stack([scene.context() for scene in scenes])
        c0 = np.zeros((len(scenes), SLOTS, C0_DIM), np.float32)
        for row, scene in zip(c0, scenes, strict=True):
            row[:len(scene.routes)] = scene.physical[:, :C0_DIM]
        active, context, c0 = tensor_inputs(contexts, c0, self.device)
        k = self.model.knots.decode(noise, active, self.model.knot_context(context, c0, active))
        return [constrain_knots(scene, value[:len(scene.routes)]) for scene, value in zip(scenes, k, strict=True)]

    def decode(self, structure_uniform, dimension_uniform, initial_noise, knot_noise, *, topology=None):
        structure_uniform, dimension_uniform = np.asarray(structure_uniform), np.asarray(dimension_uniform)
        if (structure_uniform.ndim != 1 or dimension_uniform.shape != structure_uniform.shape or
                not np.all((0 <= structure_uniform) & (structure_uniform < 1)) or
                not np.all((0 <= dimension_uniform) & (dimension_uniform < 1))):
            raise ValueError("Structure and size require paired one-dimensional uniforms in [0, 1)")
        support = np.arange(len(self.data["routes"]))
        if topology is not None:
            support = support[self.data["topology"] == topology]
        if not len(support):
            raise ValueError(f"No empirical route and activity structure for topology {topology}")
        ids = support[(structure_uniform * len(support)).astype(int)]
        contexts = self.data["contexts"][ids]
        dim = matching_dimensions(contexts, self.data["bank_context"], self.data["bank_sizes"], dimension_uniform)
        active, context, _ = tensor_inputs(contexts, dim, self.device)
        physical = self.model.initial.decode(initial_noise, active, context)
        raw, projected, keep = [], [], []
        for i, index in enumerate(ids):
            routes = self.data["routes"][index]
            size = len(routes)
            values = np.zeros((size, DIM), np.float32)
            values[:, :C0_DIM] = physical[i, :size]
            values[:, 4:6] = dim[i, :size]
            scene = Scene(routes, self.data["anchors"][index].copy(), values, self.graph,
                          self.data["activity"][index].copy())
            raw.append(scene)
            result, valid = project_initial(scene)
            if valid:
                keep.append(i)
                projected.append(result)
        ready = dict(zip(keep, self.sample_knots(projected, np.asarray(knot_noise)[keep]), strict=True))
        return [(scene, ready.get(i)) for i, scene in enumerate(raw)]

    def draw(self, n, rng, *, topology=None):
        return self.decode(rng.random(n), rng.random(n), rng.standard_normal((n, SLOTS * C0_DIM), dtype=np.float32),
                           rng.standard_normal((n, SLOTS * K_DIM), dtype=np.float32), topology=topology)


def populations():
    rows = read_events()
    recording_inputs = json.loads((EVT / "recording_inputs.json").read_text())
    if file_hash(EVT / "events.csv") != recording_inputs["events_sha256"]:
        raise ValueError("The training population differs from the frozen recording inputs")
    threshold = json.loads((EVT / "evt_population.json").read_text())["u"]
    tail = rows[rows['tail'] & rows.slot_risk.gt(threshold)]
    if len(tail) != 1321:
        raise ValueError(f"Expected 1,321 frozen slot-representable tail windows, got {len(tail)}")
    return rows, {"tail": tail, "natural": rows[rows.split.ne("test")]}


def episodes(rows, graph):
    """Materialize the shared empirical structures and projected training C0."""
    states, projected_states, contexts, routes, anchors, activities, identities = [], [], [], [], [], [], []
    for item in rows.itertuples(index=False):
        scene, _, _ = observation(item, graph)
        fixed, valid = project_initial(scene)
        values = scene.physical.copy()
        k = values[:, 6:].copy()
        if valid:
            k[:, 0] += scene.initial_s() - fixed.initial_s()
        # Preserve an unprojectable observation for p(M) and p(C0|M). It has
        # no legal condition for the K factor and is masked from that loss.
        count = len(scene.routes)
        states.append(np.pad(values, ((0, SLOTS - count), (0, 0))))
        projected_states.append(np.pad(np.column_stack((fixed.physical[:, :C0_DIM] if valid else values[:, :C0_DIM], k)),
                                       ((0, SLOTS - count), (0, 0))))
        contexts.append(scene.context())
        routes.append(scene.routes)
        anchors.append(scene.anchors)
        activities.append(scene.activity)
        if not valid:
            identities.append(item.event_id)
    return (np.stack(states), np.stack(projected_states), np.stack(contexts), routes, anchors, activities, identities)


def fit(kind, rows, cache, bank, device):
    set_seed(SEED)
    values, projected, contexts, routes, anchors, activity, unprojectable = cache
    active, cond, values_t = tensor_inputs(contexts, values, device)
    projected_t = torch.as_tensor(projected, device=device)
    valid_k = torch.as_tensor(~rows.event_id.isin(unprojectable).to_numpy(), device=device)
    if kind == "tail" and unprojectable:
        raise ValueError(f"Representable tail contains {len(unprojectable)} failed training projections")
    model = StagedFlow().to(device)
    model.initial.fit_normalizer(values_t[..., :C0_DIM], active)
    model.knots.fit_normalizer(projected_t[..., C0_DIM:], active & valid_k[:, None])
    c0 = model.initial.normalize(values_t[..., :C0_DIM], active)
    k = model.knots.normalize(projected_t[..., C0_DIM:], active)
    k_context = model.knot_context(cond, projected_t[..., :C0_DIM], active)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.000005)
    log = []
    for epoch in range(EPOCHS):
        updates = []
        for indices in torch.randperm(len(values), device=device).split(256):
            k_ids = indices[valid_k[indices]]
            c0_nll = model.initial.training_nll(c0[indices], active[indices], cond[indices])
            k_nll = model.knots.training_nll(k[k_ids], active[k_ids], k_context[k_ids])
            optimizer.zero_grad(set_to_none=True)
            (c0_nll / C0_DIM + k_nll / K_DIM).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            updates.append(torch.stack((c0_nll, k_nll)).detach())
        loss = torch.stack(updates).mean(0).cpu().tolist()
        log.append({"epoch": epoch + 1, "c0_nll": loss[0], "knots_nll": loss[1]})
        if epoch % 5 == 0 or epoch + 1 == EPOCHS:
            print(kind, log[-1], flush=True)
    path = OUTPUT / f"{kind}_staged_flow.pt"
    temp = path.with_suffix(".tmp.pt")
    bank_context, bank_sizes, bank_recordings = bank
    torch.save({"state": model.cpu().state_dict(), "contexts": contexts, "topology": rows.topology.to_numpy(),
                "routes": routes, "anchors": anchors, "activity": activity, "event_ids": rows.event_id.tolist(),
                "bank_context": bank_context, "bank_sizes": bank_sizes}, temp)
    temp.replace(path)
    pd.DataFrame(log).to_csv(OUTPUT / f"{kind}_staged_training.csv", index=False)
    write_json(OUTPUT / f"{kind}_staged_assets.json", {"kind": kind, "sample_rows": len(rows), "seed": SEED,
               "epochs": EPOCHS, "recordings": sorted(rows.recording_id.unique().tolist()),
               "size_bank_rows": len(bank_sizes), "size_bank_recordings": bank_recordings,
               "checkpoint": str(path.relative_to(ROOT)), "sha256": file_hash(path),
               "unprojectable_observed_c0": unprojectable, "k_training_rows": len(rows) - len(unprojectable),
               "protocol": "Empirical routes/anchors/activity given topology; Train-only empirical dimensions matched on M; spline C0 and K, with K conditioned on projected C0."})


def run(device, kinds):
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select FITWMAMS_ROUND_RUN=traffic_world for world qualification")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows, cohorts = populations()
    graph = RoundaboutRoadGraph()
    train_rows = rows[rows.split.eq("train")]
    natural = episodes(cohorts["natural"], graph) if "natural" in kinds else None
    if natural is None:
        train = episodes(train_rows, graph)
        bank = (train[2], train[0][..., 4:6], sorted(train_rows.recording_id.unique().tolist()))
    else:
        mask = cohorts["natural"].split.eq("train").to_numpy()
        bank = (natural[2][mask], natural[0][mask, :, 4:6], sorted(train_rows.recording_id.unique().tolist()))
    for kind in kinds:
        data = natural if kind == "natural" else episodes(cohorts[kind], graph)
        print(f"{kind}: {len(data[0])} observed conditions; {len(data[-1])} without a valid C0 projection", flush=True)
        fit(kind, cohorts[kind], data, bank, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kind", choices=("tail", "natural"))
    args = parser.parse_args()
    run(args.device, [args.kind] if args.kind else ["tail", "natural"])
