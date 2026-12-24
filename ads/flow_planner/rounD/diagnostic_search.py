"""Flow Planner paired search with fresh proposals, native witnesses and joint replays."""

import hashlib
import pickle
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.common.cross_domain_search_checkpoint import register_cost_balancer
from ads.common.randomness import PolicyRandomContext, named_stream
from ads.comparison import joint_response as joint
from ads.comparison.joint_mechanism import verify
from ads.comparison.physical_budget import Exhausted, Meter
from ads.comparison.protocol import freeze, sha256
from ads.flow_planner.rounD import budgeted_search as base
from ads.flow_planner.rounD import (
    elite_search,
    fresh_search,
    search_roots,
)
from ads.flow_planner.rounD import (
    traffic_modes as traffic,
)
from ads.flow_planner.rounD.exit_audit import instrument
from hierarchical_world_model.rounD.world import World

ROOT = traffic.OUT.parent / "diagnostic_search"
LIMIT = 450000
STAGES = ("background", "ads", "witness", "replay", "det", "joint")
SHARED = 80
ZERO_CAP = 10000


def exclusions(folder):
    denied, _ = fresh_search.exclusions(3, exclude_tree=ROOT)
    for path in [
        *traffic.OUT.glob("*/admission.csv"),
        *fresh_search.DEST.glob("*/shared/admission.csv"),
        traffic.OUT.parent / "search/observed_routes/shared_roots_admission.csv",
    ]:
        t = pd.read_csv(path, low_memory=False)
        for key, column in fresh_search.FIELDS.items():
            if column in t:
                denied[key].update(t[column].dropna())
    for path in traffic.OUT.glob("*/roots.json"):
        for r in traffic.read(path)["cases"]:
            for key, column in fresh_search.FIELDS.items():
                denied[key].add(r[column])
    for path in ROOT.glob("*/*/*/attempts.csv.gz"):
        if folder in path.parents:
            continue
        t = pd.read_csv(path, low_memory=False)
        for key, column in fresh_search.FIELDS.items():
            denied[key].update(t[column].dropna())
    return {k: denied[k] for k in fresh_search.FIELDS}


@contextmanager
def monitor(mode, threshold):
    create = partial(traffic.curved, mode, threshold, roundabout=True)

    def factory(*args):
        return instrument(create(*args), include=True)

    with (
        patch.object(traffic.initial, "make_world", factory),
        patch.object(base, "make_world", factory),
    ):
        yield


def snapshot(w):
    return dict(
        states=w.valid_trace(),
        commands=w.commands[: w.frame],
        visible=w.present[: w.frame + 1],
        takeovers=w.takeovers,
        departures=w.departures,
    )


def witness(entry, world, row, trace):
    item, scene, reference = entry
    with TemporaryDirectory() as tmp:
        sealed = base.scene_file(item, scene, reference, Path(tmp))
        np.savez(
            Path(tmp) / "official.npz",
            trace=world.valid_trace(),
            commands=world.commands[: world.frame],
            present=world.present[: world.frame + 1],
        )
        result = base.check_witness((sealed, row, tmp, base.WITNESS_CAP))
        if result["qualified_failure"]:
            proof = Path(tmp) / "verified_witness.npz"
            assert sha256(proof) == result["witness_sha256"]
            trace["original"] = proof.read_bytes()
        return result


class Campaign:
    def __init__(self, purpose, run, arm):
        start = perf_counter()
        self.pilot = purpose == "preflight"
        self.arm = arm
        folder = ROOT / purpose / str(run)
        self.dest = folder / arm
        (self.dest / "traces").mkdir(parents=True, exist_ok=True)
        self.path = self.dest / "progress.pkl"
        self.threshold = traffic.thresholds("rounD")[0]
        self.stream = named_stream(base.SEED, "rounD", "joint", purpose, run)
        self.denied = exclusions(folder)
        sources = [
            Path(p.__file__)
            for p in (
                base,
                elite_search,
                search_roots,
                fresh_search,
                joint,
                traffic,
                sys.modules[instrument.__module__],
            )
        ]
        sources.extend(
            [
                Path(__file__),
                Path(Meter.__init__.__code__.co_filename),
                Path(joint.end_risk.__file__),
            ]
        )
        self.spec = dict(
            master=base.SEED,
            stream=self.stream,
            purpose=purpose,
            run=run,
            budget=LIMIT,
            initial=SHARED,
            shield=False,
            det_m=self.threshold,
            source={p.name: sha256(p) for p in sources},
            gates=fresh_search.legacy.verify_gates(),
            release=traffic.repair.release()[0],
            history={k: base.json_hash(sorted(v)) for k, v in self.denied.items()},
            stages=list(STAGES),
            witness_cap=base.WITNESS_CAP,
            joint_cap=joint.CAP,
            zero_cap=ZERO_CAP,
        )
        freeze(folder / "protocol.json", self.spec)
        self.control, _, _, self.decoder = fresh_search.legacy.configuration()
        self.assets = base.world_setup()[0]
        self.flow = fresh_search.legacy.ScenarioSampler(
            "tail", fresh_search.legacy.graph(), "cuda"
        )
        self.reference = fresh_search.legacy.References("cuda")
        self.agent = traffic.policy("Base")
        self.setup = perf_counter() - start
        self.started = False
        self.owners = {}
        self.hits = set()
        self.draw = 0
        self.zero = 0
        self.rows = []
        self.prior = np.random.default_rng(self.stream)
        method = {
            "fresh": "uniform_subset",
            "adaptive": "equal_cost_adaptive",
            "reallocated": "equal_cost_adaptive",
            "uniform": "uniform_subset",
            "cem": "cem",
        }[arm]
        register_cost_balancer()
        self.state = elite_search.Search(
            method,
            self.stream,
            dict(cases=[]),
            dict(initial_credit_per_arm=0, rows=[]),
            self.denied,
        )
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
                "draw",
                "zero",
                "prior",
                "state",
                "setup",
                "rows",
            )
        }
        with tmp.open("wb") as f:
            pickle.dump((self.spec, values), f, protocol=5)
        tmp.replace(self.path)

    def propose(self):
        if self.started and self.arm != "fresh":
            row = self.state.draw(1)[0]
            if row["parent"] is not None:
                row["reference_identity"] = (
                    f"joint-{self.stream}-{self.arm}-{row['number']}"
                    if row["operator"] in ("reference", "joint")
                    else row["reference_identity"]
                )
                return row
        else:
            row = dict(
                operator="fresh" if self.started else "shared",
                parent=None,
                phase="initial" if not self.started else "progress",
            )
        latent = base.draw_latents(self.prior).to_record()
        root = base.json_hash([self.stream, latent])
        row.update(
            root_id=root,
            reference_identity=f"joint-{self.stream}-prior-{self.draw}",
            latent=latent,
            policy_random_id=root,
        )
        self.draw += 1
        return row

    def observe(self, row, meter, trace):
        ((_, scene),) = base.decode(
            self.flow, [base.Latents.from_record(row["latent"])]
        )
        if scene is None:
            return
        key = base.physical_key(scene)
        root = row["root_id"]
        ref = row["reference_identity"]
        uid = base.json_hash([root, key, ref])
        row.update(physical_key=key, instance_id=uid)
        triple = key, ref, root
        if (
            any(row[v] in self.denied[k] for k, v in fresh_search.FIELDS.items())
            or any(self.owners.get(x, root) != root for x in triple)
            or triple in self.state.seen
        ):
            row["reason"] = "identity_overlap"
            return
        self.owners.update(dict.fromkeys(triple, root))
        self.state.seen.add(triple)
        (residual,) = search_roots.conditioned_residual(self.reference, [scene], [ref])
        row["prediction_calls"] = 1
        trace["scene"] = dict(size=scene.size, activity=scene.activity)
        plan, check = search_roots.check_preview(
            (
                scene.routes,
                scene.anchors,
                scene.physical,
                scene.activity,
                residual,
                self.control,
                self.decoder,
                149,
            )
        )
        assert meter.paid["background"] == check["physical_steps"]
        row["reference_sha256"] = hashlib.sha256(
            np.ascontiguousarray(plan).tobytes()
        ).hexdigest()
        trace["plan"] = plan
        if not check["qualified"]:
            row["reason"] = "|".join(check["reasons"])
            return
        meta = dict(
            instance_id=uid,
            source="tail",
            root_id=root,
            physical_key=key,
            reference_identity=ref,
            policy_seed=self.stream,
            policy_mode="development",
            policy_random_id=root,
        )
        row["policy_stream"] = PolicyRandomContext(
            "diffusion_planner", self.stream, "development", root
        ).identity
        entry = meta, scene, plan
        meter.stage = "ads"
        with monitor("Emp", self.threshold):
            (world,) = traffic.initial.run_ads([entry], self.agent)
            trace["Emp"] = snapshot(world)
            out = traffic.initial.outcome(meta, world)
            f = out["background_valid"] and out["terminal"] is not None
            row.update(
                out,
                eligible=True,
                F=f,
                result="executed",
                reason="executed",
                collision=world.summary()["collision"],
                offroad=world.summary()["offroad"],
                violation=out["terminal"] is not None,
                world_valid_prefix=out["background_valid"],
                progress_m=world.summary()["progress_m"],
                ads_calls=(world.frame + 4) // 5,
            )
            if f:
                row["f_at"] = LIMIT - meter.remaining
                n = world.frame
                trace["shape"] = base.representation(
                    world.trace[:n], world.present[:n].any(axis=0)
                )
                meter.stage = "witness"
                result = witness(entry, world, out, trace)
                assert result["witness_steps"] == meter.paid["witness"]
                row.update({k: v for k, v in result.items() if k != "directory"})
                row.update(
                    Q=result["qualified_failure"],
                    qualified_failure=result["qualified_failure"]
                    and out["outcome_hash"] not in self.state.dedup,
                )
                if row["Q"]:
                    row["q_at"] = LIMIT - meter.remaining
            if not (f or self.pilot) or root in self.hits:
                return
            if f:
                self.hits.add(root)
                row["first_failure"] = True
            meter.stage = "replay"
            (replay,) = traffic.initial.run_ads([entry], self.agent)
            for name in ("trace", "commands", "present"):
                np.testing.assert_array_equal(
                    getattr(replay, name), getattr(world, name)
                )
            row["replayed"] = True
            row["replay_calls"] = (replay.frame + 4) // 5
        meter.stage = "det"
        with monitor("Det", self.threshold):
            (det,) = traffic.initial.run_ads([entry], self.agent)
        trace["Det"] = snapshot(det)
        alt = traffic.evaluate(entry, det, False)
        row.update(
            det_calls=(det.frame + 4) // 5,
            det_valid=alt["world_valid_prefix"],
            det_violation=alt["violation"],
            det_collision=alt["collision"],
            det_offroad=alt["offroad"],
        )
        if not (f and row["det_valid"] and row["det_violation"]):
            return
        row["both"] = True
        meter.stage = "joint"
        result, rows, traces = joint.diagnose(
            "rounD",
            entry,
            self.assets,
            self.threshold,
            dict(Emp=row["collision"], Det=row["det_collision"]),
        )
        verify(result, rows)
        assert meter.paid["joint"] == result["steps"]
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
        idx = len(self.rows)
        row = self.propose()
        row.update(
            attempt=idx,
            eligible=False,
            qualified_failure=False,
            F=False,
            Q=False,
            D=False,
            both=False,
            first_failure=False,
            before=state.cost,
            reason="projection",
            result="rejected",
            prediction_calls=0,
        )
        trace = {}
        meter = Meter(LIMIT - state.cost)
        with meter.monitor(World):
            try:
                self.observe(row, meter, trace)
            except Exhausted:
                assert not meter.remaining
                row.update(reason="budget_censored", censored_stage=meter.stage)
                if hasattr(meter.current, "departures"):
                    trace["partial"] = snapshot(meter.current)
        cost = sum(meter.paid.values())
        assert (
            state.cost + cost <= LIMIT and sum(r["steps"] for r in meter.runs) == cost
        )
        row.update(
            {k + "_steps": meter.paid[k] for k in STAGES},
            physical_steps=cost,
            after=state.cost + cost,
            qualification_steps=meter.paid["background"],
        )
        state.cost += cost
        if row["eligible"]:
            candidate = dict(
                row, witness_steps=cost - row["qualification_steps"] - row["ads_steps"]
            )
            with patch.object(base, "geometry_row", lambda _: trace["shape"]):
                credit = state.add(candidate, row["parent"])
            if state.adaptive and row["parent"] is not None:
                state.allocator.record(
                    row["phase"],
                    row["operator"],
                    utility=credit,
                    complete_cost_s=cost * 0.04,
                )
        else:
            state.reject(row, row["reason"], max(0.04, cost * 0.04))
        if self.started and self.arm == "cem":
            state.feedback([row])
        if not self.started and len(state.cases) == SHARED:
            state.pool.start(state.scores, state.random)
            self.started = True
        self.zero = 0 if cost else self.zero + 1
        if self.zero >= ZERO_CAP:
            raise RuntimeError("Consecutive zero-step proposal cap")
        if trace or meter.runs:
            trace.update(runs=meter.runs)
            p = self.dest / "traces" / f"{idx:06}.pkl.gz"
            tmp = p.with_suffix(".pending.gz")
            pd.to_pickle(
                trace,
                tmp,
                compression={"method": "gzip", "compresslevel": 1, "mtime": 0},
            )
            tmp.replace(p)
        row["wall_seconds"] = perf_counter() - start
        self.rows.append(row)

    def run(self):
        while self.state.cost < LIMIT and not (
            self.pilot and len(self.state.cases) >= 2
        ):
            self.attempt()
            if len(self.rows) % 25 == 0:
                self.save()
                print(
                    self.arm,
                    len(self.rows),
                    self.state.cost,
                    len(self.hits),
                    flush=True,
                )
        self.save()
        df = pd.DataFrame(self.rows)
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
