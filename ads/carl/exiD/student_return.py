"""Check exiD anchors and return control to Full on training or old pilot prefixes."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ads.carl.exiD import highway_witness as witness
from ads.carl.exiD import imitation_development as dev
from ads.carl.lanelet import CaRLLanelet
from ads.common.lanelet_native import due
from ads.common.lanelet_witness import safe_background, verified_world
from ads.common.native_repair_world import execute
from hierarchical_world_model.exid_ind.curved_qualification import restore_scene
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import sha256

PILOT = dev.OUT / "pilot"


class PrefixPolicy(CaRLLanelet):
    def reset(self, world_input, stream):
        super().reset(world_input, stream)
        # The frozen executor replays physical commands without calling decide().
        self.action = self.previous.copy()


@lru_cache(None)
def policy(arm):
    path = dev.weights()[arm]
    frozen = dev.read(dev.DEV / "frozen_weights.json")
    if sha256(path) != frozen["weights"][arm]:
        raise ValueError(arm)
    return PrefixPolicy("cuda", checkpoint=path)


def resume(entry, assets, arm, data, name, start, previous, limit=149):
    model = policy(arm)
    model.previous = np.asarray(previous, dtype=np.float32)
    prefix = data[name + "commands"][:start, 0]
    assert due(start) and len(prefix) == start and start < limit
    world, actions = execute(entry, assets, model, prefix=prefix, limit=limit)
    assert actions[0]["frame"] == start and not any(a["fallback"] for a in actions)
    for key in ("trace", "present", "commands"):
        end = start if key == "commands" else start + 1
        np.testing.assert_array_equal(getattr(world, key)[:end], data[name + key][:end])
    return world, actions


def response_for(trial):
    (option,) = [
        a
        for a in witness.RESPONSE_FAMILIES[trial.family]
        if a.preferred == trial.preferred and a.offset == trial.offset
    ]
    return option


def anchor_rows(assets):
    original = pd.read_csv(PILOT / "anchors.csv")
    trials = pd.read_csv(PILOT / "attempts.csv").query("mode=='Emp' and safe==True")
    base = (
        pd.read_csv(dev.DEV / "outcomes.csv").query("arm=='Base'").set_index("instance")
    )
    for entry in dev.entries("exiD"):
        key = entry[0]["instance_id"]
        group = original[original.instance == key]
        if group.empty:
            continue
        start = int(group.start.iloc[0])
        family = group.family.iloc[0]
        (trial,) = trials[
            (trials.instance == key)
            & (trials.start == start)
            & (trials.family == family)
        ].itertuples()
        option = response_for(trial)
        path = dev.DEV / "Base" / (key + ".npz")
        assert sha256(path) == base.loc[key, "sha256"]
        with np.load(path) as data:
            teacher, _ = witness.execute_response(
                entry, assets, data["commands"][:start, 0], option
            )
            assert verified_world(teacher)
            count = sum(due(i) for i in range(start))
            previous = data["actions"][count - 1] if count else np.zeros(2)
            for row in group.itertuples():
                assert row.start == start and row.family == family
                for state, action in [("reset", np.zeros(2)), ("restored", previous)]:
                    world, actions = resume(
                        entry, assets, row.arm, data, "", start, action, start + 5
                    )
                    assert world.frame == start + 5 and len(actions) == 2
                    np.testing.assert_array_equal(
                        world.trace[: start + 1], teacher.trace[: start + 1]
                    )
                    delta = (
                        world.trace[start + 1 : start + 6, 0]
                        - teacher.trace[start + 1 : start + 6, 0]
                    )
                    errors = [
                        np.linalg.norm(delta[:, :2], axis=1).mean(),
                        abs(wrap(delta[:, 2])).mean(),
                        abs(delta[:, 3]).mean(),
                    ]
                    if state == "reset":
                        np.testing.assert_allclose(
                            errors,
                            [row.position_m, row.yaw_rad, row.speed_mps],
                            atol=1e-9,
                            rtol=0,
                        )
                    yield {
                        "instance": key,
                        "arm": row.arm,
                        "family": family,
                        "start": start,
                        "state": state,
                        "previous_accel": action[0],
                        "previous_steer": action[1],
                        "first_accel": actions[0]["action"][0],
                        "first_steer": actions[0]["action"][1],
                        "position_m": errors[0],
                        "yaw_rad": errors[1],
                        "speed_mps": errors[2],
                    }


def return_rows(obs, assets, cases):
    for case in cases:
        folder = Path(case["material"])
        assert sha256(folder / "case.json") == case["case_sha256"]
        assert sha256(folder / "traces.npz") == case["trace_sha256"]
        item = dev.read(folder / "case.json")
        scene = restore_scene(
            obs.graph_for_topology(item["scene"]["topology"]), item["scene"]
        )
        start = case["frame"]
        prior = [a["action"] for a in item["actions"]["base"] if a["frame"] < start]
        with np.load(folder / "traces.npz") as data:
            entry = item, scene, data["reference"], None
            for name in ("base", *case["directions"]):
                end = start if name == "base" else start + 5
                decisions = [
                    a for a in item["actions"][name] if start <= a["frame"] < end
                ]
                assert [a["frame"] for a in decisions] == [
                    f for f in range(start, end) if due(f)
                ]
                if decisions:
                    assert len(decisions) == 2
                    np.testing.assert_array_equal(
                        data[name + "_commands"][:start], data["base_commands"][:start]
                    )
                previous = (
                    decisions[-1]["action"]
                    if decisions
                    else prior[-1] if prior else [0.0, 0.0]
                )
                world, _ = resume(
                    entry, assets, "Full", data, name + "_", end, previous
                )
                yield {
                    "instance": case["instance_id"],
                    "root": case["root_id"],
                    "sector": case["collision_sector"],
                    "preference": case["preference"],
                    "start": start,
                    "branch": name,
                    "return_frame": end,
                    "steps": world.frame,
                    "collision": world.first_contact_frame[0] >= 0,
                    "offroad": world.offroad[0],
                    "background_valid": safe_background(world),
                    "safe": verified_world(world),
                }


def training_summary(results):
    """Count each training instance once, even when drawn in multiple epochs."""
    outcomes = results.pivot(index="instance", columns="branch", values="safe")
    dual = outcomes[["base", "clear", "yield"]].dropna().astype(bool)
    draws = pd.read_csv(dev.OUT / "Full/draws.csv")
    draws = draws[draws.instance.isin(dual.index)].groupby("instance").chosen
    if not draws.size().eq(6).all() or not draws.nunique().eq(1).all():
        raise ValueError("Expected six draws with the same chosen branch per instance")
    chosen = draws.first().reindex(dual.index)
    assert chosen.isin(["yield", "clear"]).all()
    options = dual[["yield", "clear"]]
    selected = dual["yield"].where(chosen == "yield", dual["clear"])
    print("Safe completions on paired training instances", len(dual))
    print(dual.assign(chosen=selected, hindsight=options.any(axis=1)).sum())
    print(pd.crosstab(dual["yield"], dual["clear"]))
    one = options.sum(axis=1) == 1
    print(
        "Failed selections with one safe direction", (~selected[one]).sum(), one.sum()
    )
    short = results[results.branch != "base"]
    immediate = short.instance.map(outcomes["base"]).rename("immediate")
    print(short.groupby(immediate).safe.agg(["size", "sum"]))


def pilot_returns():
    """Reuse every verified Emp direction from the old development pilot."""
    assets = dev.world_assets(dev.Observations("exiD", dev.WORLD))
    qualified = pd.read_csv(PILOT / "qualification.csv").query(
        "mode=='Emp' and verified==True"
    )
    trials = pd.read_csv(PILOT / "attempts.csv").query("mode=='Emp' and safe==True")
    trials = trials.merge(
        qualified[["instance", "start", "collision", "offroad"]],
        on=["instance", "start"],
        validate="many_to_one",
    )
    base = (
        pd.read_csv(dev.DEV / "outcomes.csv").query("arm=='Base'").set_index("instance")
    )
    assert set(trials.instance) == set(qualified.instance)
    assert not trials.duplicated(["instance", "family"]).any()
    rows = []
    for entry in dev.entries("exiD"):
        key = entry[0]["instance_id"]
        group = trials[trials.instance == key]
        if group.empty:
            continue
        (start,) = group.start.unique()
        start = int(start)
        path = dev.DEV / "Base" / (key + ".npz")
        assert sha256(path) == base.loc[key, "sha256"]
        with np.load(path) as data:
            count = sum(due(i) for i in range(start))
            previous = data["actions"][count - 1] if count else np.zeros(2)
            branches = [("base", 0, data, previous, None)]
            for trial in group.itertuples():
                teacher, records = witness.execute_response(
                    entry, assets, data["commands"][:start, 0], response_for(trial)
                )
                assert verified_world(teacher)
                source = {
                    k: getattr(teacher, k) for k in ("trace", "present", "commands")
                }
                for k, values in source.items():
                    end = start if k == "commands" else start + 1
                    np.testing.assert_array_equal(values[:end], data[k][:end])
                for h in (2, 4):
                    # An early route completion leaves no student decision to test.
                    if teacher.frame <= start + 5 * (h // 2):
                        branches.append((trial.family, h, source, None, teacher.frame))
                    else:
                        assert records[h]["frame"] == start + 5 * (h // 2)
                        branches.append(
                            (
                                trial.family,
                                h,
                                source,
                                records[h - 1]["action"],
                                teacher.frame,
                            )
                        )
            for branch, h, source, previous, teacher_end in branches:
                frame = start + 5 * (h // 2)
                common = {
                    "instance": key,
                    "root": entry[0]["root_sha256"],
                    "base_collision": group.collision.iloc[0],
                    "base_offroad": group.offroad.iloc[0],
                    "start": start,
                    "branch": branch,
                    "decisions": h,
                    "teacher_end": teacher_end,
                    "observable": previous is not None,
                }
                if previous is None:
                    rows.append(common)
                    continue
                world, _ = resume(entry, assets, "Full", source, "", frame, previous)
                rows.append(
                    dict(
                        **common,
                        return_frame=frame,
                        steps=world.frame,
                        collision=world.first_contact_frame[0] >= 0,
                        offroad=world.offroad[0],
                        background_valid=safe_background(world),
                        safe=verified_world(world),
                    )
                )
    results = pd.DataFrame(rows)
    assert len(results) == len(qualified) + 2 * len(trials)
    assert not results.duplicated(["instance", "branch", "decisions"]).any()
    observed = results[results.observable].copy()
    observed["safe"] = observed["safe"].astype(bool)
    results.to_csv(PILOT / "student_return.csv", index=False)
    print(
        observed.groupby(["base_collision", "branch", "decisions"]).safe.agg(
            ["size", "sum"]
        )
    )
    directions = observed[observed.branch != "base"].pivot(
        index=["instance", "branch"], columns="decisions", values="safe"
    )
    print("Matched directions at 2 and 4 decisions")
    print(pd.crosstab(directions[2], directions[4]))
    for h in (2, 4):
        paired = (
            observed[observed.decisions == h]
            .pivot(
                index=["instance", "base_collision"], columns="branch", values="safe"
            )
            .dropna()
        )
        print(f"Paired directions at {h} decisions")
        print(paired.astype(bool).groupby(level="base_collision").agg(["size", "sum"]))


def main():
    obs = dev.Observations("exiD", dev.WORLD)
    assets = dev.world_assets(obs)
    anchors = pd.DataFrame(anchor_rows(assets))
    assert len(anchors) == 200 and anchors.instance.nunique() == 50
    anchors.to_csv(PILOT / "anchor_history.csv", index=False)
    print(
        anchors.groupby(["state", "arm"])[
            ["position_m", "yaw_rad", "speed_mps"]
        ].mean(),
        flush=True,
    )
    manifest = dev.ROOT / "repair/materials.json"
    assert (
        sha256(manifest)
        == dev.read(dev.ROOT / "repair/paired_training.json")["material_sha256"]
    )
    cases = [c for c in dev.read(manifest)["cases"] if c["collision"]]
    expected = {
        (c["instance_id"], branch)
        for c in cases
        for branch in ("base", *c["directions"])
    }
    results = pd.DataFrame(return_rows(obs, assets, cases))
    assert set(zip(results.instance, results.branch)) == expected
    assert not results.duplicated(["instance", "branch"]).any()
    training_summary(results)
    results.to_csv(dev.OUT / "student_return.csv", index=False)
    print(
        results.groupby(["sector", "branch"]).agg(
            n=("safe", "size"),
            roots=("root", "nunique"),
            safe=("safe", "sum"),
            collisions=("collision", "sum"),
        )
    )


if __name__ == "__main__":
    main()
