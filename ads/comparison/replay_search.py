"""Recover the frozen search input for cost audits and separate Route-IDM checks."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import diagnostic_search as ramp
from ads.comparison import joint_response as joint
from ads.comparison.physical_budget import Exhausted, Meter
from ads.comparison.protocol import sha256
from ads.comparison.search_support import ROOTS
from ads.flow_planner.rounD import diagnostic_search as ring


class Replay:
    def __init__(self, domain):
        self.domain = domain
        if domain == "exiD":
            s = ramp.search
            obs = s.Observations(domain, s.WORLD)
            self.flow = s.ScenarioSampler(domain, s.WORLD, "tail", "cuda")
            self.sampler = s.ReferenceSampler(obs, "cuda")
            self.assets = s.world_assets(obs)
            self.policy = s.CaRLLanelet("cuda", checkpoint=s.frozen_weights())
            self.cls = ramp.CurvedWorld
        else:
            legacy = ring.fresh_search.legacy
            self.flow = legacy.ScenarioSampler("tail", legacy.graph(), "cuda")
            self.assets = ring.base.world_setup()[0]
            self.policy = ring.traffic.policy("Base")
            self.cls = ring.World

    def restore(self, path, values, r):
        trace = pd.read_pickle(path / "traces" / f"{r['attempt']:06}.pkl.gz")
        meta = {
            "instance_id": r["instance_id"],
            "root_id": r["root_id"],
            "source": "tail",
        }
        if self.domain == "exiD":
            root, z = values["state"].latents[r["attempt"]]
            assert root == r["root_id"]
            scene, plan = ramp.search.materialize(z, self.flow, self.sampler)
            assert (
                ramp.search.root_digest(ramp.search.encode_scene(scene))
                == r["root_sha256"]
            )
            meta.update(
                {
                    k: r[k]
                    for k in (
                        "root_sha256",
                        "exogenous_sha256",
                        "reference_seed",
                        "site_id",
                    )
                }
            )
            entry = meta, scene, plan, None
        else:
            ((_, scene),) = ring.base.decode(
                self.flow, [ring.base.Latents.from_record(r["latent"])]
            )
            assert ring.base.physical_key(scene) == r["physical_key"]
            meta.update(
                {
                    k: r[k]
                    for k in (
                        "reference_identity",
                        "policy_seed",
                        "policy_random_id",
                        "physical_key",
                    )
                },
                policy_mode="development",
            )
            plan = trace["plan"]
            entry = meta, scene, plan
        assert (
            hashlib.sha256(np.ascontiguousarray(plan).tobytes()).hexdigest()
            == r["reference_sha256"]
        )
        return trace, entry

    def run_base(self, entry, threshold):
        mode = "Route-IDM"
        if self.domain == "exiD":
            with joint.lane.lane_mode(mode, threshold, joint.lane.native):
                w, decisions = ramp.search.execute(entry, self.assets, self.policy)
            assert not any(v["fallback"] for v in decisions)
            row = ramp.search.features(entry[0], w)
            result = ramp.snapshot(w)
        else:
            with ring.monitor(mode, threshold):
                (w,) = ring.traffic.initial.run_ads([entry], self.policy)
            row = ring.traffic.evaluate(entry, w, False)
            result = ring.snapshot(w)
        result["stats"] = w.route_stats
        return row, result


def recover(replay, dest, spec, values, row):
    trace, entry = replay.restore(dest, values, row)
    rows = []
    meter = Meter(row["joint_steps"])
    meter.stage = "joint"
    original = joint.trial

    def wrapped(domain, entry, assets, mode, threshold, candidate):
        record = {
            "mode": mode,
            "candidate": joint.library(domain, entry).index(candidate),
            "parameters": repr(candidate),
            "start": 0,
        }
        record["repeat"] = 1 + sum(
            x["mode"] == mode and x["candidate"] == record["candidate"] for x in rows
        )
        try:
            result, _ = original(domain, entry, assets, mode, threshold, candidate)
        except Exhausted:
            world = meter.current
            if "partial" in trace:
                np.testing.assert_array_equal(
                    world.trace[: world.frame + 1], trace["partial"]["states"]
                )
                np.testing.assert_array_equal(
                    world.commands[: world.frame], trace["partial"]["commands"]
                )
            rows.append(dict(record, steps=world.frame, truncated=True))
            raise
        rows.append(dict(record, **result, truncated=False))
        return result, _

    with meter.monitor(replay.cls), patch.object(joint, "trial", wrapped):
        try:
            joint.diagnose(
                replay.domain,
                entry,
                replay.assets,
                spec["det_m"],
                {"Emp": row["collision"], "Det": row["det_collision"]},
            )
        except Exhausted:
            assert rows[-1]["truncated"] and not meter.remaining
        else:
            raise ValueError("Expected a cutoff in the final candidate")
    assert [x["steps"] for x in trace["runs"] if x["stage"] == "joint"] == [
        r["steps"] for r in rows
    ]
    data = pd.DataFrame(rows)
    data["completed_at"] = row["after"] - row["joint_steps"] + data.steps.cumsum()
    data.assign(instance=row["instance_id"], root=row["root_id"]).to_csv(
        dest / "partial_joint_audit.csv", index=False
    )
    print(dest, len(data), data.steps.sum(), flush=True)


def attempts(domain, dest):
    spec, values = pd.read_pickle(dest / "progress.pkl")
    assert spec == json.loads((dest.parent / "protocol.json").read_text())
    assert spec["source"]["joint_response.py"] == sha256(Path(joint.__file__))
    rows = values["state"].rows if domain == "exiD" else values["rows"]
    assert rows[-1]["after"] == spec["budget"]
    return spec, values, rows


def partials():
    for domain, root in ROOTS.items():
        replay = None
        for file in sorted(root.glob("*/*/*/attempts.csv.gz")):
            dest = file.parent
            if "preflight" in file.parts or (dest / "partial_joint_audit.csv").exists():
                continue
            spec, values, rows = attempts(domain, dest)
            if rows[-1].get("censored_stage") == "joint":
                replay = replay or Replay(domain)
                recover(replay, dest, spec, values, rows[-1])


if __name__ == "__main__":
    torch.set_num_threads(1)
    partials()
