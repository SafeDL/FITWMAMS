"""Paired Emp execution on sealed inputs, without a safety wrapper."""

import numpy as np

from ads.common.randomness import PolicyRandomContext
from ads.comparison import acceptance_power as power
from ads.comparison import end_risk
from ads.comparison import lane_mechanism as lane
from ads.comparison import prior_controls as controls
from ads.comparison.highD import continuation_modes as continuation
from ads.comparison.highD import natural_keep, retention
from ads.comparison.protocol import SEED, sha256
from process_dataset.shared.contact_time import ttc

ARMS = ("Base", "Natural-Keep-Only", "Tail-Repaired")
HIGH_REPAIR = "carl_adaptive_matched_tail"
MODE = "final_test"


def weights(d, planner):
    if d == "highD":
        paths = retention.modes.paths(planner)
        files = (
            paths["official"],
            retention.ROOT / planner / "weights.pth",
            paths[HIGH_REPAIR]
            if planner == "carl"
            else continuation.student_gate.checkpoints()["B"],
        )
        return {a: sha256(f) for a, f in zip(ARMS, files, strict=True)}
    if d == "rounD":
        module = power.original.conditional_repair
        digest = module.release()[0]
        return {a: digest[k] for a, k in zip(ARMS, module.ARM_NAMES, strict=True)}
    base, repair = lane.weights(d)
    return {
        ARMS[0]: sha256(base),
        ARMS[1]: power.keep_identity(d)[0],
        ARMS[2]: sha256(repair),
    }


def policy(d, planner, arm):
    idx = ARMS.index(arm)
    if d == "highD":
        if idx == 1:
            return natural_keep.policy(planner)
        if idx == 2 and planner == "diffusion_planner":
            return continuation.student()
        return retention.modes.policy(planner, "official" if idx == 0 else HIGH_REPAIR)
    if d == "rounD":
        module = power.original.conditional_repair
        return module.load_policy(module.ARM_NAMES[idx], "cuda")
    return power.policy(d) if idx == 1 else lane.policy(d, arm)


def conflict(pose, visible, size, collision):
    """Minimum constant-velocity box TTC over visible pairs before any contact."""
    end = max(1, len(pose) - int(collision))
    tick, slot = np.nonzero(visible[:end, 1:] & visible[:end, :1])
    slot += 1
    if not len(slot):
        return np.inf
    return float(np.min(ttc(pose[tick, 0], pose[tick, slot], size[0], size[slot])))


def straight(ep, factory, verify):
    high = controls.high
    row, states, _ = high.audit.describe(ep, "Emp")
    scene = ep.instance.event
    size = scene.vehicle_dimensions
    pose = end_risk.convert(states, True)
    visible = np.broadcast_to(scene.valid, pose.shape[:2])
    q = pose[[max(0, len(states) - 6), -1], 0]
    lo, hi = scene.geometry.lateral_bounds
    margin = (
        np.minimum(q[:, 1] - lo, hi - q[:, 1])
        - (abs(np.sin(q[:, 2])) * size[0, 0] + abs(np.cos(q[:, 2])) * size[0, 1]) / 2
    )
    pairs = ep.environment.physics_diagnostics[-1]["collision_pairs"]
    contacts = list(np.flatnonzero(pairs[0, 1:] | pairs[1:, 0]) + 1)
    risk = end_risk.diagnostic(
        pose, visible, size, contacts, row["collision"], row["violation"], margin
    )
    assert row["steps"] == risk["steps"]
    row.update(risk)
    row.update(min_ttc=conflict(pose, visible, size, row["collision"]), witness_steps=0)
    if verify and row["violation"] and row["world_valid_prefix"]:
        row.update(retention.modes.witness(ep.instance, factory))
        row["shape"] = high.representation(
            states[: max(1, len(states) - int(row["collision"]))], scene.valid
        )
    return row


def curve(domain, item, w, agent, assets, verify):
    meta = item[0]
    ring = controls.curves.ring
    uid = meta["instance_id"]
    if domain == "rounD":
        assert meta["policy_mode"] == MODE and meta["policy_seed"] == SEED
        stream = PolicyRandomContext(
            "diffusion_planner", SEED, MODE, meta["policy_random_id"]
        )
        outcome = ring.traffic.initial.outcome(meta, w)
        stats = w.summary()
        row = {
            "world_valid_prefix": outcome["background_valid"],
            "violation": outcome["terminal"] is not None,
            **{k: stats[k] for k in ("progress_m", "collision", "offroad")},
        }
    else:
        stream = PolicyRandomContext(agent.algorithm, SEED, MODE, uid)
        stats = power.original.assess_final_world(meta, w, domain)
        row = {
            k: stats[k]
            for k in (
                "violation",
                "collision",
                "offroad",
                "world_valid_prefix",
                "progress_m",
            )
        }
    risk = end_risk.curve(w, row, meta)
    row.update(risk, instance=uid, policy_stream=stream.identity, witness_steps=0)
    assert row["steps"] == w.frame
    row["min_ttc"] = conflict(
        end_risk.convert(w.trace[: w.frame + 1]),
        w.present[: w.frame + 1],
        w.size,
        row["collision"],
    )
    if verify and row["world_valid_prefix"] and row["violation"]:
        stop = max(1, w.frame + 1 - int(row["collision"]))
        row["shape"] = controls.curves.search.representation(
            w.trace[:stop], w.present[:stop].any(0)
        )
        if w.frame <= 1:
            row.update(verified=False, reason="short_prefix")
        elif domain == "rounD":
            trial = ring.witness(item, w, outcome, {})
            row.update(
                verified=trial["qualified_failure"],
                witness_steps=trial["witness_steps"],
                attempts=trial["witness_trials"],
                reason=trial.get("response_family") or "no_verified_response",
            )
        else:
            solve = (
                lane.hw.verify
                if domain == "exiD"
                else power.original.witnesses.find
                if row["collision"]
                else power.original.search.geometry_witness
            )
            found, kind, trials, spent = solve(item, assets, w, 2400)
            assert spent == sum(t["steps"] + t["replay_steps"] for t in trials)
            assert not found or any(t["safe"] and t["replay_steps"] for t in trials)
            row.update(
                verified=bool(found),
                witness_steps=spent,
                attempts=len(trials),
                reason=kind
                if found
                else "budget"
                if 2400 - spent < 298
                else "no_verified_response",
            )
    return row


class Executor:
    def __init__(self, d, planner, arms=ARMS):
        self.domain = d
        self.agents = {arm: policy(d, planner, arm) for arm in arms}
        self.obs = self.assets = None
        if d == "highD":
            self.factory = retention.modes.Factory("Emp", 0.0)
        elif d != "rounD":
            data = power.original.data
            self.obs = data.Observations(
                d, power.original.highway_base.WORLD if d == "exiD" else data.WORLD
            )
            self.assets = power.original.world_assets(self.obs)

    def rollouts(self, batch, arm, quota):
        agent = self.agents[arm]
        if self.domain == "highD":
            for ep, _ in retention.episodes(batch, agent, self.factory, purpose=MODE):
                yield straight(ep, self.factory, ep.instance.instance_hash in quota)
        elif self.domain == "rounD":
            ring = controls.curves.ring
            with ring.monitor("Emp", 0.0):
                worlds = ring.traffic.initial.run_ads(batch, agent)
                for item, w in zip(batch, worlds, strict=True):
                    yield curve(
                        self.domain,
                        item,
                        w,
                        agent,
                        None,
                        item[0]["instance_id"] in quota,
                    )
        else:
            if self.domain == "inD":
                worlds = lane.vector.rollout(batch, self.assets, agent, mode=MODE)
            else:
                worlds = []
                for item in batch:
                    w, decisions = lane.native.execute(
                        item, self.assets, agent, mode=MODE
                    )
                    assert not any(x["fallback"] for x in decisions)
                    worlds.append(w)
            for item, w in zip(batch, worlds, strict=True):
                yield curve(
                    self.domain,
                    item,
                    w,
                    agent,
                    self.assets,
                    item[0]["instance_id"] in quota,
                )
