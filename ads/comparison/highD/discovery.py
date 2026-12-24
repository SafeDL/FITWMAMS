"""Meter admission, Base and two-run witness verification on straight roads."""

import sys
from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.common.evaluation import WorldEvaluator
from ads.common.expert import execute_candidate
from ads.common.instances import GeneratedSource, array_hash
from ads.common.physical_identity import physical_hash
from ads.common.setup import load_world
from ads.comparison.highD import nominal_base_audit as audit
from ads.comparison.highD import traffic_modes as modes
from ads.comparison.highD.reference_risk import probe_risk
from ads.comparison.highD.safety_stream import cohort_settings, physical
from ads.comparison.physical_budget import Exhausted, Meter
from ads.comparison.protocol import SEED, seed, sha256
from ads.failure_search.paired_behavior import precontact_states
from ads.failure_search.trajectory_diversity import representation
from hierarchical_world_model.src.core.dynamics import KinematicTrafficDynamics
from hierarchical_world_model.src.highway import HighwayEnvClosedLoopWorld
from hierarchical_world_model.src.randomness import WorldExogenousState
from hierarchical_world_model.src.scene_geometry import initial_state_separation


class StraightMeter(Meter):
    @contextmanager
    def track(self):
        # Qualification advances the nominal tracking integrator. Every subsequent
        # step advances the real HighwayEnv world, including failed witness trials.
        def counted(step):
            def advance(world, *args, **kwargs):
                if not self.remaining:
                    raise Exhausted
                if self.current is not world:
                    self.current = world
                    self.runs.append({"stage": self.stage, "steps": 0})
                if self.stage == "background":
                    assert len(args[0]) == 1
                else:
                    assert len(world.traffic) == 1
                value = step(world, *args, **kwargs)
                self.remaining -= 1
                self.paid[self.stage] += 1
                self.runs[-1]["steps"] += 1
                return value

            return advance

        cls = (
            KinematicTrafficDynamics
            if self.stage == "background"
            else HighwayEnvClosedLoopWorld
        )
        name = "step" if self.stage == "background" else "advance_response"
        with patch.object(cls, name, counted(getattr(cls, name))):
            yield


def source(stream, prior, purpose="development"):
    kind = prior + "_generated"
    sampler, factory, evt, assets = load_world(
        cohort_settings("highD_safety"), distribution=kind
    )
    return (
        GeneratedSource(
            sampler,
            assets,
            master_seed=SEED,
            purpose=purpose,
            stream=stream,
            source_kind=kind,
        ),
        factory,
        evt,
    )


def draw(generator, meter, row, *, parent=None, omega=None, operator=None):
    start = perf_counter()
    before = generator.generation_physics_steps
    with meter.track():
        if parent is None:
            index = generator.index
            key, root = generator.prior_identity(index)
            generator.draw_indices[root] = index
            generator.index += 1
            omega = WorldExogenousState.sample(1, seed=key)
            row.update(root_id=root, draw=index)
            (item,) = generator._materialise(omega, [root], [None], [None])
        else:
            row.update(root_id=parent.root_sample_id)
            item = generator.mutation(parent, omega, operator)
    row["generation_s"] = perf_counter() - start
    assert generator.generation_physics_steps - before == meter.paid["background"]
    row["exogenous_sha256"] = array_hash(omega.as_dict(), {})
    if item is None:
        row["reason"] = "|".join(generator.rejections[-1]["reasons"])
        return None
    event = item.event
    valid = event.valid[1:]
    gaps = initial_state_separation(event.initial_states, event.vehicle_dimensions)[
        0, 1:
    ]
    row.update(
        instance_id=item.instance_hash,
        root_sha256=physical(item),
        reference_sha256=array_hash({"plan": event.soft_reference}, {}),
        gap=float(gaps[valid].min()) if valid.any() else np.inf,
        risk=float(probe_risk([item])[0]),
    )
    return item


def witness(item, factory, row, trace):
    trace["trials"] = []
    for candidate in modes.candidates(item.event):
        trial = execute_candidate(item, factory, candidate)
        ok = trial.success and trial.progress > 0 and len(trial.controls) == 149
        record = {
            "lane": candidate.lane_id,
            "speed": candidate.speed,
            "steps": len(trial.controls),
            "safe": ok,
            "repeat": 0,
        }
        trace["trials"].append(record)
        if ok:
            again = execute_candidate(item, factory, candidate)
            assert again.success and again.progress == trial.progress
            np.testing.assert_array_equal(again.controls, trial.controls)
            np.testing.assert_array_equal(again.states, trial.states)
            record["repeat"] = len(again.controls)
            trace["original"] = {"states": again.states, "controls": again.controls}
            row.update(Q=True, witness_kind="initial_state")
            return
    row["witness_kind"] = "library_exhausted"


def execute(item, evaluator, meter, row, trace):
    meter.stage = "ads"
    with meter.track():
        result = evaluator(item)
    info = result.record
    assert info["physics_steps"] == meter.paid["ads"] == len(result.controls)
    assert result.failure == (info["collision"] or info["offroad"])
    bad = any(
        d["collision_pairs"][1:, 1:].any() or d["offroad"][1:].any()
        for d in result.diagnostics
    )
    valid = bool(info["environment_valid"] and info["numerical_valid"] and not bad)
    row.update(
        eligible=True,
        reason="executed",
        world_valid_prefix=valid,
        violation=result.failure,
        collision=info["collision"],
        offroad=info["offroad"],
        policy_stream=info["policy_stream_id"],
        maneuver=info["interaction_type"],
        progress_m=info["progress_m"],
        F=valid and result.failure,
        Q=False,
        score=min(0.98, result.score / (1.0 + result.score)) if valid else 0.0,
    )
    trace["Emp"] = {"states": result.states, "commands": result.controls}
    if not row["F"]:
        return
    row.update(
        outcome_sha256=physical_hash(item, result.states, result.controls),
        f_at=row["before"] + sum(meter.paid.values()),
    )
    trace["shape"] = representation(precontact_states(result), item.event.valid)
    meter.stage = "witness"
    with meter.track():
        witness(item, evaluator.world_factory, row, trace)
    assert meter.paid["witness"] == sum(
        t["steps"] + t["repeat"] for t in trace["trials"]
    )
    if row["Q"]:
        row.update(q_at=row["before"] + sum(meter.paid.values()), score=1.0)


def regression(planner):
    folder = modes.OUT / planner
    spec = modes.read(folder / "execution.json")
    assert not spec["shield"] and spec["deployments"]["official"] == sha256(
        modes.paths(planner)["official"]
    )
    old = pd.read_csv(folder / "outcomes.csv.gz").query("mode=='Emp' and arm=='Base'")
    manifest = (
        pd.read_csv(modes.DEST / "streams.csv")
        .query("panel=='mechanism'")
        .set_index("instance", drop=False)
    )
    stream = seed("highD", "physical_meter")
    generator, factory, evt = source(stream, "tail")
    evaluate = WorldEvaluator(
        modes.policy(planner, "official"),
        planner,
        factory,
        evt,
        purpose="development",
        seed=SEED,
    )
    results = []
    for rec in old.drop_duplicates(["collision", "offroad"]).itertuples():
        item = audit.load_case(manifest.loc[rec.instance])
        row = {"before": 0, "instance_id": rec.instance}
        meter = StraightMeter(450000)
        trace = {}
        execute(item, evaluate, meter, row, trace)
        assert row["policy_stream"] == rec.stream
        assert row["collision"] == rec.collision and row["offroad"] == rec.offroad
        assert row["world_valid_prefix"] == rec.world_valid_prefix
        assert meter.paid["ads"] == rec.physical_steps and row["Q"] == rec.verified
        assert meter.paid["witness"] == rec.witness_steps
        if row["Q"]:
            capped = StraightMeter(row["f_at"] + 1)
            partial = {"before": 0}
            try:
                execute(item, evaluate, capped, partial, {})
            except Exhausted:
                assert capped.remaining == 0 and capped.stage == "witness"
                assert (
                    partial["F"]
                    and not partial["Q"]
                    and partial["outcome_sha256"] == row["outcome_sha256"]
                )
            else:
                raise AssertionError("Witness must be censored after one paid step")
            row["partial_replay_steps"] = sum(capped.paid.values())
        results.append({**row, **meter.paid})
    for _ in range(8):
        meter = StraightMeter(450000)
        row = {"before": 0}
        item = draw(generator, meter, row)
        results.append({**row, **meter.paid})
    table = pd.DataFrame(results)
    path = folder / "meter_regression.csv"
    stable = table.drop(columns="generation_s")
    if path.exists():
        pd.testing.assert_frame_equal(
            pd.read_csv(path).drop(columns="generation_s"), stable, check_dtype=False
        )
    else:
        table.to_csv(path, mode="x", index=False)
    print(
        planner,
        table[["collision", "offroad", "F", "Q", "ads", "witness", "background"]],
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    regression(sys.argv[1])
