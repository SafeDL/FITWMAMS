"""Native Base executions and original within-domain qualifications under one meter."""

import hashlib

import numpy as np

from ads.common.randomness import PolicyRandomContext
from ads.comparison import lane_mechanism as mechanism
from ads.comparison.curved_intake import lane, ring, search
from ads.comparison.protocol import SEED
from ads.vector_planner.inD import search as urban


def lane_execute(domain, entry, assets, policy, meter, row, trace):
    meta = entry[0]
    row["policy_stream"] = PolicyRandomContext(
        policy.algorithm, SEED, "development", meta["instance_id"]
    ).identity
    meter.stage = "ads"
    with meter.monitor(lane.CurvedWorld):
        world = mechanism.execute(domain, entry, assets, policy)
        assert world.frame == meter.paid["ads"]
        row.update(search.features(meta, world), eligible=True, reason="executed")
        ok = search.safe_background(world)
        assert bool(row["world_valid_prefix"]) == ok
        row["F"] = ok and world.first_violation is not None
        risk = search.exposure(world) if ok else 0.0
        row["score"] = min(0.98, risk / max(1.0, risk + 0.1))
        row["exposure_score"] = row["score"]
        trace["Emp"] = lane.snapshot(world)
        if not row["F"]:
            return
        row.update(
            f_at=row["before"] + sum(meter.paid.values()),
            outcome_sha256=hashlib.sha256(
                np.ascontiguousarray(world.trace[: world.frame + 1].round(5)).tobytes()
            ).hexdigest(),
        )
        stop = max(1, world.frame + 1 - int(row["collision"]))
        trace["shape"] = search.representation(
            world.trace[:stop], world.present[:stop].any(0)
        )
        meter.stage = "witness"
        solve = (
            lane.search.verify
            if domain == "exiD"
            else (urban.witnesses.find if row["collision"] else urban.geometry_witness)
        )
        found, kind, trials, spent = solve(entry, assets, world, 2400)
        assert (
            spent
            == meter.paid["witness"]
            == sum(r["steps"] + r["replay_steps"] for r in trials)
        )
        trace["trials"] = trials
        row.update(
            Q=bool(found),
            witness_kind=kind,
            witness_trials=len(trials),
            reproduced=any(r["replay_steps"] for r in trials),
            witness_limited=not found and 2400 - spent < 298,
        )
        if found:
            assert row["reproduced"]
            row.update(q_at=row["before"] + sum(meter.paid.values()), score=1.0)
            trace["original"] = {
                k: (v[0], lane.snapshot(v[1])) for k, v in found.items()
            }


def ring_execute(entry, policy, meter, row, trace):
    meter.stage = "ads"
    with meter.monitor(ring.World), ring.monitor("Emp", 0.0):
        (world,) = ring.traffic.initial.run_ads([entry], policy)
        assert world.frame == meter.paid["ads"]
        trace["Emp"] = ring.snapshot(world)
        out = ring.traffic.initial.outcome(entry[0], world)
        summary = world.summary()
        failed = out["background_valid"] and out["terminal"] is not None
        row.update(
            out,
            eligible=True,
            reason="executed",
            F=failed,
            violation=out["terminal"] is not None,
            world_valid_prefix=out["background_valid"],
            progress_m=summary["progress_m"],
            collision=summary["collision"],
            offroad=summary["offroad"],
        )
        if not failed:
            return
        row.update(
            f_at=row["before"] + sum(meter.paid.values()),
            outcome_sha256=out["outcome_hash"],
        )
        trace["shape"] = search.representation(
            world.trace[: world.frame], world.present[: world.frame].any(0)
        )
        meter.stage = "witness"
        result = ring.witness(entry, world, out, trace)
        assert result["witness_steps"] == meter.paid["witness"]
        row.update({k: v for k, v in result.items() if k != "directory"})
        row["Q"] = result["qualified_failure"]
        if row["Q"]:
            row["q_at"] = row["before"] + sum(meter.paid.values())
