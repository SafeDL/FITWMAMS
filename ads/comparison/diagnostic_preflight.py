"""Audit paid pilot traces and check causal prefixes with perturbed future controls."""

import ast
import json

import numpy as np
import pandas as pd
import torch

from ads.comparison.diagnostic_tables import evidence
from ads.comparison.search_support import ROOTS


def pilots(domain, folder):
    rows = pd.read_csv(folder / "attempts.csv.gz")
    assert rows.attempt.tolist() == list(range(len(rows)))
    assert rows.after.equals(rows.physical_steps.cumsum())
    assert (
        rows.eligible.sum() == 2 and rows.loc[rows.eligible, "replayed"].eq(True).all()
    )
    for row in rows.to_dict("records"):
        trace, _ = evidence(domain, folder, row)
        if row["eligible"]:
            yield row, trace


def branches(instance, mode, original, make_world):
    branch = min(25, len(original["commands"]) - 1)
    for delta in (-2.0, 2.0):
        commands = original["commands"][:, 0].copy()
        commands[branch:, 0] += delta
        world = make_world(mode)
        for command in commands[: branch + 1]:
            world.step(command, external=True)
        for key, actual in (
            ("states", world.trace),
            ("visible", world.present),
            ("commands", world.commands),
        ):
            # State at the fork precedes the first changed command.
            end = branch + int(key != "commands")
            np.testing.assert_array_equal(original[key][:end], actual[:end])
        assert [e for e in world.takeovers if e["frame"] < branch] == [
            e for e in original["takeovers"] if e["frame"] < branch
        ]
        yield {
            "instance": instance,
            "mode": mode,
            "branch": branch,
            "delta": delta,
            "steps": world.frame,
            "matched": True,
        }


def ramp(folder):
    from ads.carl.exiD.diagnostic_search import joint, search

    # Only exiD stores the proposal vectors separately from the attempt ledger.
    spec, values = pd.read_pickle(folder / "progress.pkl")
    assert spec == json.loads((folder.parent / "protocol.json").read_text())
    obs = search.Observations("exiD", search.WORLD)
    assets = search.world_assets(obs)
    flow = search.ScenarioSampler("exiD", search.WORLD, "tail", "cuda")
    refs = search.ReferenceSampler(obs, "cuda")
    for row, trace in pilots("exiD", folder):
        root, latent = values["state"].latents[row["attempt"]]
        assert root == row["root_id"]
        scene, plan = search.materialize(latent, flow, refs)

        def create(mode, scene=scene, plan=plan):
            with joint.lane.lane_mode(mode, spec["det_m"], joint.lane.native):
                return joint.lane.native.CurvedWorld(scene, plan, assets)

        for mode in joint.MODES:
            yield from branches(row["instance_id"], mode, trace[mode], create)


def roundabout(folder):
    from ads.flow_planner.rounD.diagnostic_search import (
        base,
        fresh_search,
        monitor,
        search_roots,
        traffic,
    )

    legacy = fresh_search.legacy
    control, _, _, decoder = legacy.configuration()
    assets = base.world_setup()[0]
    flow = legacy.ScenarioSampler("tail", legacy.graph(), "cuda")
    model = legacy.References("cuda")
    for path in sorted(folder.glob("*/*/attempts.csv.gz")):
        spec = traffic.read(path.parents[1] / "protocol.json")
        for row, trace in pilots("rounD", path.parent):
            latent = base.Latents.from_record(ast.literal_eval(row["latent"]))
            ((_, scene),) = base.decode(flow, [latent])
            (residual,) = search_roots.conditioned_residual(
                model, [scene], [row["reference_identity"]]
            )
            plan = search_roots.anchored_reference(scene, residual, control, decoder)

            def create(mode, scene=scene, plan=plan, threshold=spec["det_m"]):
                with monitor(mode, threshold):
                    return traffic.initial.make_world(scene, plan, assets)

            for mode in ("Emp", "Det"):
                yield from branches(row["instance_id"], mode, trace[mode], create)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for run, folder in (
        (ramp, ROOTS["exiD"] / "preflight/0/fresh"),
        (roundabout, ROOTS["rounD"] / "preflight"),
    ):
        checks = pd.DataFrame(run(folder))
        assert len(checks) >= 8
        checks.to_csv(folder / "branches.csv", index=False)
        print(folder, len(checks), checks.steps.sum())
