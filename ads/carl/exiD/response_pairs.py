"""Paired reference/selective replay, exiD pilot anchors and reached-state diagnostics."""

from functools import partial
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from ads.carl.exiD import highway_witness as witness
from ads.carl.exiD import imitation_development as dev
from ads.common import native_repair_world as native
from ads.common.cross_domain_evaluate import assess_final_world
from ads.common.lanelet_witness import (
    RESPONSE_FAMILIES,
    validate_duplicate,
    verified_world,
)
from ads.common.new_ads_cases import freeze
from hierarchical_world_model.comparison.nominal import clearance
from hierarchical_world_model.exid_ind.curved_world import CurvedWorld
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import sha256

OUT = dev.OUT / "pilot"


def onset(mask):
    at = np.flatnonzero(mask)
    return int(at[0]) if len(at) else None


def differences(a, b):
    n = min(a.frame, b.frame)
    state = onset(
        np.any(a.trace[: n + 1] != b.trace[: n + 1], axis=(1, 2))
        | np.any(a.present[: n + 1] != b.present[: n + 1], axis=1)
    )
    command = onset(np.any(a.commands[:n] != b.commands[:n], axis=(1, 2)))
    ego = onset(np.any(a.commands[:n, 0] != b.commands[:n, 0], axis=1))
    handover = min([d["frame"] for d in b.takeovers], default=None)
    stop = min(n, handover) if handover is not None else n
    if (state is not None and state <= stop) or (
        command is not None and command < stop
    ):
        raise ValueError("unexplained pre-switch divergence")
    change = np.zeros(n, bool)
    for i in range(1, len(a.size)):
        visible = (a.present[:n, [0, i]] & b.present[:n, [0, i]]).all(1)
        ga, gb = [
            clearance(SimpleNamespace(states=w.trace[: n + 1]), i, w.size)
            for w in (a, b)
        ]
        change |= visible & (abs(ga - gb) > 0.5)
    return dict(
        common_steps=n,
        handover=handover,
        state=state,
        command=command,
        ego_command=ego,
        constraint_difference=onset(change),
        prefix_verified=True,
    )


def qualify(entry, assets, world):
    row = assess_final_world({}, world, "exiD")
    eligible = row["violation"] and row["world_valid_prefix"] and world.frame > 1
    found, kind, attempts, spent = {}, None, [], 0
    reason = (
        "no_failure"
        if not row["violation"]
        else "invalid_prefix"
        if world.frame <= 1
        else "background_anomaly"
    )
    if eligible:
        found, kind, attempts, spent = witness.verify(entry, assets, world, 2400)
        reason = kind or (
            "budget_censored"
            if 2400 - spent < 298
            else "insufficient_directions"
            if any(a["safe"] for a in attempts)
            else "unverified"
        )
    duplicate = any(a["safe"] and a["replay_steps"] > 0 for a in attempts)
    if (
        spent != sum(a["steps"] + a["replay_steps"] for a in attempts)
        or spent > 2400
        or (found and not duplicate)
    ):
        raise ValueError("witness cost")
    return (
        dict(
            violation=row["violation"],
            collision=row["collision"],
            offroad=row["offroad"],
            progress_m=row["progress_m"],
            eligible=eligible,
            verified=bool(found),
            reproduced=duplicate,
            steps=world.frame,
            reason=reason,
            attempts=len(attempts),
            witness_steps=spent,
            partial_direction=duplicate and not bool(found),
            start=min((v[0] for v in found.values()), default=None),
        ),
        found,
        attempts,
    )


def compare_anchor(entry, assets, base, found):
    if not found:
        return []
    family = next(k for k in RESPONSE_FAMILIES if k in found)
    f, teacher, _ = found[family]
    if teacher.frame < f + 5:
        return []
    result = []
    for arm in ("Action-Only", "Full"):
        trial, actions = native.execute(
            entry, assets, dev.model(arm), limit=f + 5, prefix=base.commands[:f, 0]
        )
        np.testing.assert_array_equal(trial.trace[: f + 1], teacher.trace[: f + 1])
        np.testing.assert_array_equal(trial.present[: f + 1], teacher.present[: f + 1])
        end = trial.frame
        delta = trial.trace[f + 1 : end + 1, 0] - teacher.trace[f + 1 : end + 1, 0]
        result.append(
            dict(
                instance=entry[0]["instance_id"],
                family=family,
                start=f,
                arm=arm,
                steps=end - f,
                censored=end < f + 5,
                position_m=np.linalg.norm(delta[:, :2], axis=1).mean(),
                yaw_rad=np.abs(wrap(delta[:, 2])).mean(),
                speed_mps=np.abs(delta[:, 3]).mean(),
            )
        )
    return result


def pilot(index):
    entry = cases[index]
    key = entry[0]["instance_id"]
    bases = {}
    records = []
    anchors = []
    candidates = []
    attempts = []
    for name, mode in [("R", "reference"), ("Emp", "selective")]:
        factory = partial(CurvedWorld, mode=mode)
        with (
            patch.object(native, "CurvedWorld", factory),
            patch.object(witness, "CurvedWorld", factory),
        ):
            if name == "Emp":
                path = dev.DEV / "Base" / (key + ".npz")
                if sha256(path) != identities[key]:
                    raise ValueError(key)
                with np.load(path) as data:
                    w = factory(entry[1], entry[2], assets)
                    for cmd in data["commands"][:, 0]:
                        w.step(cmd, external=True)
                    np.testing.assert_array_equal(w.trace[: w.frame + 1], data["trace"])
                    np.testing.assert_array_equal(
                        w.present[: w.frame + 1], data["present"]
                    )
                    np.testing.assert_array_equal(
                        w.commands[: w.frame], data["commands"]
                    )
            else:
                w, actions = native.execute(entry, assets, dev.model("Base"))
                assert not any(a["fallback"] for a in actions)
            bases[name, "Base"] = w
            report, found, trials = qualify(entry, assets, w)
            records.append(dict(instance=key, mode=name, **report))
            attempts.extend(dict(instance=key, mode=name, **r) for r in trials)
            if name == "Emp":
                anchors = compare_anchor(entry, assets, w, found)
            for family, options in RESPONSE_FAMILIES.items():
                trial, actions = witness.execute_response(entry, assets, [], options[0])
                replay, repeated = witness.execute_response(
                    entry, assets, [], options[0]
                )
                validate_duplicate(w, 0, trial, replay)
                if (
                    actions != repeated
                    or verified_world(trial) != verified_world(replay)
                    or trial.frame != replay.frame
                ):
                    raise ValueError(key)
                bases[name, family] = trial
                candidates.append(
                    dict(
                        instance=key,
                        mode=name,
                        family=family,
                        safe=verified_world(trial),
                        collision=trial.first_contact_frame[0] >= 0,
                        offroad=trial.offroad[0],
                        steps=trial.frame,
                        replay_steps=replay.frame,
                        duplicate=True,
                    )
                )
    paired = [
        dict(instance=key, rule=k, **differences(bases["R", k], bases["Emp", k]))
        for k in ["Base", *RESPONSE_FAMILIES]
    ]
    return records, paired, candidates, anchors, attempts


def main():
    global cases, assets, identities
    cases = list(dev.entries("exiD"))
    roster = pd.read_csv(dev.ROSTER)
    dev.disjoint("exiD", roster)
    assets = dev.world_assets(dev.Observations("exiD", dev.WORLD))
    outcomes = dev.DEV / "outcomes.csv"
    identities = (
        pd.read_csv(outcomes)
        .query("arm=='Base'")
        .set_index("instance")
        .sha256.to_dict()
    )
    assert len(cases) == len(identities) == 448 and set(identities) == set(
        roster.instance
    )
    freeze(
        OUT / "protocol.json",
        dict(
            development=sha256(outcomes),
            roster=sha256(dev.ROSTER),
            runner=sha256(Path(__file__)),
            witness=sha256(Path(witness.__file__)),
            budget=2400,
            anchor="all Emp verified roots, first qualifying direction at first success with >=5 remaining frames, yield before clear",
        ),
    )
    with get_context("fork").Pool(6) as pool:
        results = []
        for i, result in enumerate(pool.imap(pilot, range(448))):
            results.append(result)
            if i % 16 == 0:
                print(i, flush=True)
    for j, name in enumerate(
        ["qualification", "prefix", "common_start", "anchors", "attempts"]
    ):
        pd.DataFrame([r for result in results for r in result[j]]).to_csv(
            OUT / (name + ".csv"), index=False
        )


if __name__ == "__main__":
    main()
