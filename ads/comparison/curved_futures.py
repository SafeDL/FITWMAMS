"""Recover one verified 32-draw conditional experiment per curved domain."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.comparison import curved_intake as curves
from ads.comparison import quota_knots
from ads.comparison.highD.conditional_futures import median_draws
from ads.comparison.protocol import seed
from ads.comparison.quota_scale import OUTPUT
from process_dataset.comparison.road_views import risk_series
from process_dataset.shared.risk_bands import BANDS

ORIGINS = {"exiD": 15, "rounD": 0, "inD": 33}


def example(domain, rows):
    """First start with ≥3 actors at t=0 and ≥3 eligible draws in every band."""
    counts = pd.crosstab(rows.origin, rows.evt).reindex(columns=BANDS[:3], fill_value=0)
    origin = ORIGINS[domain]
    assert counts.loc[origin].min() >= 3
    selected = rows[rows.origin == origin].set_index("draw", verify_integrity=True).sort_index()
    return selected, list(median_draws(selected))


class ReplaySource:
    """Restore only the archived input stream. This has no ADS search or intake API."""

    def __init__(self, domain):
        self.domain = domain
        self.stream = seed("projected_starts", domain)
        self.rng = np.random.default_rng(self.stream)
        self.draws = 0
        if domain == "rounD":
            legacy = curves.ring.fresh_search.legacy
            self.control, _, _, self.decoder = legacy.configuration()
            self.flow = legacy.ScenarioSampler("tail", legacy.graph(), "cuda")
            self.refs = legacy.References("cuda")
        else:
            run = curves.lane.search.WORLD if domain == "exiD" else curves.data.WORLD
            self.flow = curves.search.ScenarioSampler(domain, run, "tail", "cuda")
            obs = curves.search.Observations(domain, run)
            self.refs = curves.search.ReferenceSampler(obs, "cuda")
            self.assets = curves.world_assets(obs)

    def sample(self):
        sampler = curves.RingSource if self.domain == "rounD" else curves.LaneSource
        return sampler.sample(self)


def replay(domain):
    torch.set_num_threads(1)
    selected, draws = example(domain, quota_knots.read_draws(domain))
    (proposal,) = selected.proposal.unique()
    generator = ReplaySource(domain)
    for _ in range(proposal):
        generator.sample()
    rng = np.random.default_rng(seed("conditional_knots", domain, int(proposal)))
    capture = {}
    original = quota_knots.reference_envelope
    index = iter(range(quota_knots.DRAWS))

    def record(scene, plan):
        k = next(index)
        if k in draws:
            capture[k] = (scene, plan.copy())
        return original(scene, plan)

    with patch.object(quota_knots, "reference_envelope", record):
        observed = pd.DataFrame(quota_knots.road(generator, rng))
    for key in ("decoder", "root_sha256", "topology", "steps", "admitted", "reason"):
        np.testing.assert_array_equal(
            selected[key].fillna("").astype(str), observed[key].astype(str)
        )
    np.testing.assert_array_equal(
        selected.risk.to_numpy(np.float32), observed.risk.to_numpy(np.float32)
    )
    frames = []
    for band, draw in zip(BANDS[:3], draws, strict=True):
        scene, plan = capture[draw]
        ref = plan[..., :3]
        v = plan[..., 3, None] * np.stack((np.cos(ref[..., 2]), np.sin(ref[..., 2])), axis=-1)
        active = (np.arange(150) >= scene.activity[:, :1]) & (
            np.arange(150) <= scene.activity[:, 1:]
        )
        instant, score, traces = risk_series(np.concatenate((ref, v), axis=2), scene.size, active)
        np.testing.assert_allclose(score[-1], selected.at[draw, "risk"], atol=1e-6)
        ids, steps = np.nonzero(active)
        frames.append(
            pd.DataFrame(
                {
                    "origin": selected.origin.iloc[0],
                    "draw": draw,
                    "band": band,
                    "topology": selected.topology.iloc[0],
                    "slot": ids,
                    "step": steps,
                    "x": ref[ids, steps, 0],
                    "y": ref[ids, steps, 1],
                    "yaw": ref[ids, steps, 2],
                    "speed": plan[ids, steps, 3],
                    "length": scene.size[ids, 0],
                    "width": scene.size[ids, 1],
                    "intrusion": np.vstack((instant, traces))[ids, steps],
                    "score": score[steps],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def validate(domain, data):
    selected, draws = example(domain, quota_knots.read_draws(domain))
    assert set(data.draw) == set(draws) and data.origin.eq(selected.origin.iloc[0]).all()
    assert not data.duplicated(["draw", "step", "slot"]).any()
    initial = []
    for band, draw in zip(BANDS[:3], draws, strict=True):
        rows = data[data.draw == draw]
        assert rows.band.eq(band).all() and rows.topology.eq(selected.topology.iloc[0]).all()
        ego = rows[rows.slot == 0]
        np.testing.assert_array_equal(ego.step, np.arange(150))
        np.testing.assert_allclose(ego.score.iloc[-1], selected.at[draw, "risk"], atol=1e-6)
        ids = rows[["slot", "step", "length", "width"]].to_numpy()
        if draw == draws[0]:
            membership = ids
        else:
            np.testing.assert_array_equal(ids, membership)
        initial.append(
            rows.loc[rows.step == 0, ["slot", "x", "y", "yaw", "speed", "length", "width"]]
        )
    assert len(initial[0]) >= 3
    for compare in initial[1:]:
        np.testing.assert_allclose(compare, initial[0], atol=2e-5, rtol=0)


if __name__ == "__main__":
    for domain in ("exiD", "rounD", "inD"):
        data = replay(domain)
        validate(domain, data)
        data.to_csv(OUTPUT / f"{domain}_conditional_futures.csv", index=False)
