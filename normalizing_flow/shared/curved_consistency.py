"""Recover initial traffic geometry for the three non-straight Flow comparisons."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from process_dataset.shared.multi_topology_evt import OPTIONS
from process_dataset.shared.recording_split import sha256
from process_dataset.shared.safety_envelope_risk import (
    oriented_pair_intrusion,
    smoothmax_axis,
)
from tools.artifact_paths import PROJECT_ROOT
from tools.dataset_paths import CROSS_DATASETS, world_directory

FLOW = PROJECT_ROOT / "results/normalizing_flow"
EVT = PROJECT_ROOT / "results/evt"
DOMAINS = CROSS_DATASETS


def populations(domain):
    """Use exactly the representable fitting windows, including their original split rules."""
    if domain == "rounD":
        data = pd.read_csv(EVT / domain / "events.csv").query("slots > 0").copy()
        threshold = json.loads((EVT / domain / "evt_population.json").read_text())["u"]
        data["tail_eligible"] = data["tail"] & data.slot_risk.gt(threshold)
        data["slot_index"] = data.recording_index.astype(int)
        data["slot_count"] = data.slots + 1
        for kind, rows in (
            ("natural", data[data.split != "test"]),
            ("tail", data[data.tail_eligible]),
        ):
            archive = pd.read_csv(FLOW / domain / f"{kind}_observed_joint_risk.csv")
            np.testing.assert_array_equal(rows.event_id, archive.event_id)
    else:
        data = pd.read_csv(FLOW / domain / "observations/rows.csv")
        design = json.loads((FLOW / domain / "proposal_protocol.json").read_text())
        for kind, rows in (
            ("natural", data[data.split != "test"]),
            ("tail", data[data.tail_eligible]),
        ):
            assert len(rows) == design["populations"][kind]["source_windows"]
    return data


def recording(domain, number):
    folder = "execution" if domain == "rounD" else "slots"
    return np.load(world_directory(domain) / folder / "recordings" / f"{number:02d}.npz")


def observed(domain, rows):
    ring = domain == "rounD"
    for number, group in rows.groupby("recording_id", sort=False):
        idx = group.slot_index.to_numpy(int)
        with recording(domain, number) as data:
            state = data["states" if ring else "state"][idx, :, 50 if ring else 0, :5]
            size = data["size"][idx]
            active = data["activity"][idx, :, 0] == 0
            active &= np.arange(active.shape[1]) < group.slot_count.to_numpy()[:, None]
            if ring:
                active &= data["observed"][idx, :, 50]
            assert active[:, 0].all()
            yield group.index.to_numpy(), state, size, active


def lane_draws(domain, rows):
    """Replay the frozen per-site 64-sample batches, verifying every saved projection."""
    from normalizing_flow.exid_ind.curved_flow import ScenarioSampler

    directory = FLOW / domain
    design = json.loads((directory / "proposal_protocol.json").read_text())
    if sha256(directory / "observations/rows.csv") != design["source_manifest_sha256"]:
        raise ValueError("Recorded Flow population differs from the frozen proposal design")
    expected = pd.read_csv(directory / "proposal_draws.csv").query("population == 'tail'")
    flow = ScenarioSampler(domain, world_directory(domain), "tail", design["device"])
    rng = np.random.default_rng(design["seed"])
    shares = rows.loc[rows.tail_eligible, "topology"].value_counts(normalize=True).sort_index()
    sizes = rng.multinomial(design["proposals_per_population"], shares.to_numpy())
    np.testing.assert_array_equal(sizes, expected.groupby("topology").size())
    for site, n in enumerate(sizes):
        archived = expected.loc[expected.topology == site]
        for begin in range(0, n, 64):
            batch = flow.draw(site, min(64, n - begin), rng)
            for (_, scene), row in zip(
                batch, archived.iloc[begin : begin + 64].itertuples(), strict=True
            ):
                assert (scene is not None) == row.projected_legal
                if scene is not None:
                    np.testing.assert_allclose(
                        [len(scene.size) - 1, scene.c0[0, 3]],
                        [row.background_slots, row.ego_speed_mps],
                        atol=2e-5,
                    )
                    yield scene, scene.c0[:, 3]


def ring_draws():
    from normalizing_flow.rounD.compare_flows import (
        C0_DIM,
        K_DIM,
        SLOTS,
        TOTAL,
        ScenarioSampler,
        road_graph,
    )

    directory = FLOW / "rounD"
    design = json.loads((directory / "flow_comparison.json").read_text())
    archive = (
        pd.read_csv(directory / "tail_flow_draws.csv")
        .query("arm == 'three_stage'")
        .sort_values("sample")
    )
    n = design["draws_per_arm_per_population"]
    np.testing.assert_array_equal(archive["sample"], np.arange(n))
    rng = np.random.default_rng(design["seed"])
    model = ScenarioSampler("tail", road_graph(), "cuda")
    uniforms, dimensions = rng.random(n), rng.random(n)
    noise = rng.standard_normal((n, TOTAL), dtype=np.float32)
    for begin in range(0, n, 128):
        idx = slice(begin, begin + 128)
        pairs = model.decode(
            uniforms[idx],
            dimensions[idx],
            noise[idx, : SLOTS * C0_DIM],
            noise[idx, SLOTS * C0_DIM : SLOTS * (C0_DIM + K_DIM)],
        )
        for (raw, scene), row in zip(pairs, archive.iloc[idx].itertuples(), strict=True):
            assert (scene is not None) == row.projected_legal
            if scene is not None:
                delta = np.linalg.norm(scene.start()[:, :2] - raw.start()[:, :2], axis=1)
                np.testing.assert_allclose(
                    [len(scene.size), delta.mean(), delta.max()],
                    [row.actors, row.mean_displacement_m, row.max_displacement_m],
                    atol=2e-5,
                )
                yield scene, scene.physical[:, 3]


def generated(domain, rows):
    directory = FLOW / domain
    receipt = "tail_staged_assets.json" if domain == "rounD" else "tail_staged_flow.json"
    if (
        sha256(directory / "tail_staged_flow.pt")
        != json.loads((directory / receipt).read_text())["sha256"]
    ):
        raise ValueError(f"The {domain} tail checkpoint differs from the frozen comparison")
    items = ring_draws() if domain == "rounD" else lane_draws(domain, rows)
    result = []
    for scene, speed in items:
        pose = scene.start()
        v = speed[:, None] * np.column_stack((np.cos(pose[:, 2]), np.sin(pose[:, 2])))
        result.append((np.column_stack((pose, v)), scene.size, scene.activity[:, 0] == 0))
    slots = 7 if domain == "rounD" else 9
    state, sizes = np.zeros((len(result), slots, 5)), np.zeros((len(result), slots, 2))
    active = np.zeros((len(result), slots), dtype=bool)
    for i, (pose, size, mask) in enumerate(result):
        state[i, : len(mask)], sizes[i, : len(mask)], active[i, : len(mask)] = pose, size, mask
    assert active[:, 0].all()
    return state, sizes, active


def pair_motion(a, b):
    delta = b[:, :2] - a[:, :2]
    distance = np.linalg.norm(delta, axis=1)
    assert np.all(distance > 0)
    closing = ((a[:, 3:5] - b[:, 3:5]) * delta).sum(axis=1) / distance
    return closing, distance


@dataclass
class Traffic:
    state: np.ndarray
    size: np.ndarray
    active: np.ndarray

    def __post_init__(self):
        assert np.isfinite(self.state[self.active]).all() and (self.size[self.active] > 0).all()
        self.mask = self.active[:, 1:]
        self.distances = np.where(
            self.mask,
            np.linalg.norm(self.state[:, 1:, :2] - self.state[:, :1, :2], axis=-1),
            np.inf,
        )
        self.second_distance = np.partition(self.distances, 1, axis=1)[:, 1]
        i, j = np.nonzero(self.mask)
        ego, other = self.state[i, 0], self.state[i, j + 1]
        delta = other[:, :2] - ego[:, :2]
        c, s = np.cos(ego[:, 2]), np.sin(ego[:, 2])
        self.positions = -s * delta[:, 0] + c * delta[:, 1], c * delta[:, 0] + s * delta[:, 1]
        scores = np.full(self.mask.shape, -np.inf, dtype=np.float32)
        for ids in np.array_split(np.arange(len(i)), 1 + len(i) // 20000):
            a, b = i[ids], j[ids]
            scores[a, b] = oriented_pair_intrusion(
                ego[ids], self.size[a, 0].T, other[ids], self.size[a, b + 1].T
            )
        self.intrusion = smoothmax_axis(scores, OPTIONS.pair_smooth_beta, axis=1, empty_value=0)
        valid = np.flatnonzero(self.mask.any(axis=1))
        nearest = np.argmin(self.distances[valid], axis=1) + 1
        self.nearest = pair_motion(self.state[valid, 0], self.state[valid, nearest])
        left, right = np.triu_indices(self.mask.shape[1], k=1)
        i, k = np.nonzero(self.mask[:, left] & self.mask[:, right])
        self.pairs = pair_motion(self.state[i, left[k] + 1], self.state[i, right[k] + 1])


def load_groups(domain):
    import torch

    torch.set_num_threads(1)
    rows = populations(domain)
    samples = generated(domain, rows)
    index, *data = (np.concatenate(parts) for parts in zip(*observed(domain, rows), strict=True))
    aligned = rows.loc[index]
    assert len(rows) == len(aligned) and aligned.index.is_unique
    groups = [
        Traffic(*(values[mask] for values in data))
        for mask in (aligned.split.ne("test").to_numpy(), aligned.tail_eligible.to_numpy())
    ]
    return (*groups, Traffic(*samples))
