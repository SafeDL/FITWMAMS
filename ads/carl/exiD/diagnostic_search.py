"""Paired development comparison on a separate stream of exiD tail proposals."""

import gzip
import hashlib
import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import highway_search as search
from ads.common.randomness import PolicyRandomContext, named_stream
from ads.comparison import joint_response as joint
from ads.comparison.joint_mechanism import verify
from ads.comparison.physical_budget import Exhausted, Meter
from ads.comparison.protocol import freeze, sha256
from hierarchical_world_model.exid_ind.curved_world import CurvedWorld

ROOT = search.ROOT / "diagnostic_search"
STAGES = ("background", "ads", "witness", "replay", "det", "joint")
SHARED = 70
LIMIT = 450000
ZERO_CAP = 10000


def history():
    seen = set()
    for p in sorted(search.ROOT.parent.rglob("*")):
        if (
            not p.is_file()
            or ROOT in p.parents
            or "joint" in p.parts
            or not p.name.endswith((".csv", ".csv.gz", ".json", ".jsonl"))
        ):
            continue
        with (gzip.open if p.suffix == ".gz" else open)(p, "rb") as f:
            for line in f:
                seen.update(
                    x.decode()
                    for x in re.findall(rb"(?<![a-f0-9])[a-f0-9]{64}(?![a-f0-9])", line)
                )
    assert len(seen) > 30000
    return seen


def init(purpose, run):
    denied = history()
    stream = named_stream(search.SEED, "exiD", "joint", purpose, run)
    folder = ROOT / purpose / str(run)
    if purpose != "preflight":
        for p in ROOT.glob("*/*/*/attempts.csv.gz"):
            if folder in p.parents:
                continue
            data = pd.read_csv(p, low_memory=False)
            for k in ("root_id", "root_sha256", "exogenous_sha256", "instance_id"):
                denied.update(data[k].dropna())
    sources = [
        Path(__file__),
        Path(joint.__file__),
        Path(search.verify.__code__.co_filename),
        Path(search.execute.__code__.co_filename),
        Path(search.Search.__init__.__code__.co_filename),
        Path(Meter.__init__.__code__.co_filename),
        Path(joint.end_risk.__file__),
        search.WORLD / "world_assets/frozen.json",
        search.world_component(search.WORLD, "normalizing_flow")
        / "tail_staged_flow.pt",
        search.world_component(search.WORLD, "diffusion") / "reference_diffusion.pt",
    ]
    threshold = joint.lane.thresholds("exiD")[0]
    spec = dict(
        master=search.SEED,
        stream=stream,
        purpose=purpose,
        run=run,
        budget=LIMIT,
        initial=SHARED,
        checkpoint=sha256(search.frozen_weights()),
        shield=False,
        det_m=threshold,
        source={str(f.name): sha256(f) for f in sources},
        excluded=len(denied),
        history=search.content_digest(sorted(denied)),
        stages=list(STAGES),
        joint_cap=joint.CAP,
        witness_cap=2400,
        zero_cap=ZERO_CAP,
    )
    freeze(folder / "protocol.json", spec)
    return folder, denied, spec


def snapshot(w):
    k = w.frame
    return dict(
        states=w.trace[: k + 1],
        visible=w.present[: k + 1],
        commands=w.commands[:k],
        takeovers=w.takeovers,
    )


class Campaign:
    def __init__(self, purpose, run, arm):
        t = perf_counter()
        folder, self.denied, self.spec = init(purpose, run)
        self.dest = folder / arm
        (self.dest / "traces").mkdir(exist_ok=True, parents=True)
        self.arm = arm
        self.threshold = self.spec["det_m"]
        self.pilot = purpose == "preflight"
        self.path = self.dest / "progress.pkl"
        self.obs = search.Observations("exiD", search.WORLD)
        self.assets = search.world_assets(self.obs)
        self.flow = search.ScenarioSampler("exiD", search.WORLD, "tail", "cuda")
        self.refs = search.ReferenceSampler(self.obs, "cuda")
        self.policy = search.CaRLLanelet("cuda", checkpoint=search.frozen_weights())
        self.cutoff = json.loads((search.WORLD / "slots/inputs.json").read_text())[
            "threshold"
        ]
        search.register_cost_balancer()
        self.started = False
        self.owners = {}
        self.hits = set()
        self.counts = Counter()
        self.draw = 0
        self.zero = 0
        stream = self.spec["stream"]
        self.prior = np.random.default_rng(stream)
        self.state = search.Search(
            arm, np.random.default_rng(named_stream(stream, "mutations")), LIMIT
        )
        self.setup = perf_counter() - t
        if self.path.exists():
            spec, values = pd.read_pickle(self.path)
            assert spec == self.spec
            vars(self).update(values)

    def save(self):
        tmp = self.path.with_suffix(".pending")
        values = {
            k: getattr(self, k)
            for k in (
                "started",
                "owners",
                "hits",
                "counts",
                "draw",
                "zero",
                "prior",
                "state",
                "setup",
            )
        }
        with tmp.open("wb") as f:
            pickle.dump((self.spec, values), f, protocol=5)
        tmp.replace(self.path)

    def propose(self):
        if not self.started:
            n = self.flow.count
            while True:
                topo = self.draw % n
                self.draw += 1
                if self.counts[topo] < SHARED // n + int(topo < SHARED % n):
                    break
            latent = search.draw_prior(topo, self.prior)
            return (
                latent,
                search.content_digest(latent.body()),
                None,
                "shared",
                "progress",
            )
        if self.arm == "fresh":
            latent = search.draw_prior(self.prior.integers(self.flow.count), self.prior)
            return (
                latent,
                search.content_digest(latent.body()),
                None,
                "fresh",
                "progress",
            )
        return self.state.next(self.prior, self.flow.count)

    def policy_run(self, entry, mode):
        with joint.lane.lane_mode(mode, self.threshold, joint.lane.native):
            w, decisions = search.execute(entry, self.assets, self.policy)
        assert not any(d["fallback"] for d in decisions)
        return w, len(decisions)

    def observe(self, latent, row, meter, trace):
        scene, plan = search.materialize(latent, self.flow, self.refs)
        row["prediction_calls"] = int(scene is not None)
        if scene is None:
            return
        encoded = search.encode_scene(scene)
        root = row["root_id"]
        key = search.root_digest(encoded)
        stream = search.exogenous_digest(latent.reference)
        uid = search.content_digest([key, stream, encoded])
        meta = dict(
            instance_id=uid,
            root_sha256=key,
            exogenous_sha256=stream,
            reference_seed=latent.reference,
            site_id=scene.graph.spec.site,
            source="tail",
        )
        row.update(
            meta,
            policy_stream=PolicyRandomContext(
                "carl", search.SEED, "development", uid
            ).identity,
            reference_sha256=hashlib.sha256(
                np.ascontiguousarray(plan).tobytes()
            ).hexdigest(),
            envelope=search.reference_envelope(scene, plan),
            initial_speed=float(plan[0, 0, 3]),
        )
        if row["envelope"] <= self.cutoff and not self.started:
            row["reason"] = "initial_tail_threshold"
            return
        keys = (key, stream, uid, root)
        if self.denied.intersection(keys) or any(
            self.owners.get(k, root) != root for k in keys
        ):
            row["reason"] = "identity_overlap"
            return
        self.owners.update(dict.fromkeys(keys, root))
        bg = search.qualify_background(
            scene, plan, self.assets.speed_limit, control=self.assets.control
        )
        assert bg["physical_steps"] == meter.paid["background"]
        if not bg["qualified"]:
            row["reason"] = (
                "background_rejected" if bg["initial_legal"] else "initial_illegal"
            )
            return
        entry = meta, scene, plan, None
        meter.stage = "ads"
        w, calls = self.policy_run(entry, "Emp")
        row.update(
            search.features(meta, w), eligible=True, reason="executed", ads_calls=calls
        )
        trace["Emp"] = snapshot(w)
        risk = search.exposure(w) if search.safe_background(w) else 0.0
        row["score"] = min(0.98, risk / max(1.0, risk + 0.1))
        fail = search.safe_background(w) and w.first_violation is not None
        row["F"] = fail
        if not fail and not self.pilot:
            return
        if fail:
            row["f_at"] = LIMIT - meter.remaining
            signature = hashlib.sha256(
                np.ascontiguousarray(w.trace[: w.frame + 1].round(5)).tobytes()
            ).hexdigest()
            row.update(outcome_sha256=signature)
            meter.stage = "witness"
            found, kind, trials, spent = search.verify(entry, self.assets, w, 2400)
            assert spent == meter.paid["witness"]
            trace["original_trials"] = trials
            row.update(
                Q=bool(found),
                witness_kind=kind,
                witness_count=len(trials),
                reproduced=any(t["replay_steps"] for t in trials),
                witness_limited=not found and 2400 - spent < 298,
            )
            if found:
                row.update(
                    q_at=LIMIT - meter.remaining,
                    score=1.0,
                    qualified=signature not in self.state.outcomes,
                )
                trace["original"] = {
                    k: (v[0], snapshot(v[1])) for k, v in found.items()
                }
        if root in self.hits:
            return
        if fail:
            self.hits.add(root)
            row["first_failure"] = True
        meter.stage = "replay"
        replay, calls = self.policy_run(entry, "Emp")
        row["replay_calls"] = calls
        for field in ("trace", "present", "commands"):
            np.testing.assert_array_equal(getattr(w, field), getattr(replay, field))
        row["replayed"] = True
        meter.stage = "det"
        det, calls = self.policy_run(entry, "Det")
        trace["Det"] = snapshot(det)
        details = search.features(meta, det)
        row.update(
            det_calls=calls,
            det_valid=details["world_valid_prefix"],
            det_violation=details["violation"],
            det_collision=details["collision"],
            det_offroad=details["offroad"],
        )
        if not (fail and row["det_valid"] and row["det_violation"]):
            return
        row["both"] = True
        meter.stage = "joint"
        result, rows, traces = joint.diagnose(
            "exiD",
            entry,
            self.assets,
            self.threshold,
            dict(Emp=row["collision"], Det=row["det_collision"]),
        )
        verify(result, rows)
        assert result["steps"] == meter.paid["joint"]
        row.update(
            emp_rule=result["emp"],
            det_rule=result["det"],
            common=result["common"],
            D=result["common"] >= 0,
        )
        if row["D"]:
            row["d_at"] = LIMIT - meter.remaining
        trace.update(joint=rows, candidates=traces)

    def attempt(self):
        start = perf_counter()
        state = self.state
        latent, root, parent, operator, phase = self.propose()
        idx = len(state.rows)
        row = dict(
            attempt=idx,
            root_id=root,
            operator=operator,
            parent=parent,
            phase=phase,
            eligible=False,
            qualified=False,
            score=0.0,
            F=False,
            Q=False,
            D=False,
            both=False,
            first_failure=False,
            reason="projection",
            site_id=None,
            topology=latent.topology,
            proposal=search.content_digest(latent.body()),
            before=state.cost,
        )
        trace = {}
        meter = Meter(LIMIT - state.cost)
        with meter.monitor(CurvedWorld):
            try:
                self.observe(latent, row, meter, trace)
            except Exhausted:
                row.update(reason="budget_censored", censored_stage=meter.stage)
                assert meter.remaining == 0
                if meter.current is not None:
                    trace["partial"] = snapshot(meter.current)
        cost = sum(meter.paid.values())
        assert (
            state.cost + cost <= LIMIT and sum(r["steps"] for r in meter.runs) == cost
        )
        row.update(
            {k + "_steps": meter.paid[k] for k in STAGES},
            physical_steps=cost,
            after=state.cost + cost,
        )
        shape = None
        if row["F"]:
            t = trace["Emp"]
            n = max(1, len(t["states"]) - int(row["collision"]))
            shape = search.representation(t["states"][:n], t["visible"][:n].any(0))
        if trace or meter.runs:
            trace.update(runs=meter.runs, shape=shape)
            p = self.dest / "traces" / f"{idx:06}.pkl.gz"
            tmp = p.with_suffix(".pending.gz")
            pd.to_pickle(
                trace,
                tmp,
                compression={"method": "gzip", "compresslevel": 1, "mtime": 0},
            )
            tmp.replace(p)
        row["wall_seconds"] = perf_counter() - start
        state.cost += cost
        state.register(latent, row, shape, parent=parent, phase=phase)
        self.zero = 0 if cost else self.zero + 1
        if self.zero >= ZERO_CAP:
            raise RuntimeError("Consecutive zero-step proposal cap")
        if not self.started and row["eligible"]:
            self.counts[latent.topology] += 1
            if sum(self.counts.values()) == SHARED:
                state.pool.start(state.scores, state.rng)
                self.started = True

    def run(self):
        while self.state.cost < LIMIT and not (
            self.pilot and sum(self.counts.values()) >= 2
        ):
            self.attempt()
            if len(self.state.rows) % 50 == 0:
                self.save()
                print(
                    self.arm,
                    len(self.state.rows),
                    self.state.cost,
                    len(self.hits),
                    flush=True,
                )
        self.save()
        df = pd.DataFrame(self.state.rows)
        df["reference_seed"] = pd.array(
            [r.get("reference_seed") for r in self.state.rows], dtype="Int64"
        )
        assert (
            df.physical_steps.sum()
            == df[[s + "_steps" for s in STAGES]].sum().sum()
            == self.state.cost
        )
        assert (df.D <= df.F).all() and (df.Q <= df.F).all()
        df.to_csv(self.dest / "attempts.csv.gz", index=False)
        print(
            self.arm,
            self.setup,
            self.state.cost,
            df.groupby("root_id")[["F", "Q", "D"]].any().sum(),
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    Campaign(sys.argv[1], int(sys.argv[2]), sys.argv[3]).run()
