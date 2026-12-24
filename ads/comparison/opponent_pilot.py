"""CAT generation interface check on Val. No fixed Test windows or policy training."""

from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import diagnostic_search as ramp
from ads.common.cross_domain_gate_a import pack_recorded_reference
from ads.comparison.opponent_prior import fit
from ads.comparison.physical_budget import Meter
from ads.comparison.protocol import freeze, sha256
from ads.comparison.search_support import ROOTS
from ads.flow_planner.rounD import diagnostic_search as ring
from ads.flow_planner.rounD import gate_a_panel as panel
from process_dataset.shared.safety_envelope_risk import oriented_box_gap

GAMMA = 0.99
BUFFER = 5
ROUNDS = 2


def select(paths, prior, buffer, dimensions, *, gamma=GAMMA):
    assert (
        len(buffer)
        and len(paths) == len(prior)
        and np.isclose(np.sum(prior), 1)
        and np.min(prior) >= 0
    )
    score = np.zeros(len(prior))
    minimum = np.full(len(prior), np.inf)
    contacts = []
    for ego in buffer:
        n = min(len(ego), paths.shape[1])
        other = paths[:, :n, :3]
        gap = oriented_box_gap(ego[None, :n, :3], dimensions[0], other, dimensions[1])
        first = np.where(gap.min(1) <= 0, (gap <= 0).argmax(axis=1), -1)
        score += np.where(first >= 0, gamma ** np.maximum(0, first), 0)
        minimum = np.minimum(
            minimum, np.linalg.norm(other[:, :, :2] - ego[None, :n, :2], axis=2).min(1)
        )
        contacts.append(first)
    score *= np.asarray(prior) / len(buffer)
    fallback = not score.any()
    selected = int(np.argmin(minimum) if fallback else np.argmax(score))
    return selected, fallback, score, np.stack(contacts)


def cold(prefix):
    pose = prefix[-1, :3]
    return np.column_stack(
        (
            pose[:2] + np.arange(150)[:, None] * 0.04 * prefix[-1, 3:5],
            np.full(150, pose[2]),
        )
    )


def scene_input(domain, packet, records, obs):
    key = packet["window"]
    if domain == "exiD":
        rid, ego, frame = map(int, key.split("-"))
        row = records.loc[(rid, ego, frame)]
        scene, values, coords = obs.scene(rid, int(row.slot_index))
        ref = pack_recorded_reference(scene, values, coords)
    else:
        row = records.loc[key]
        row = row.to_dict()
        from types import SimpleNamespace

        scene, values, coords = panel.observation(
            SimpleNamespace(event_id=key, **row), panel.graph()
        )
        ref, _ = panel.recorded_reference(scene, values, coords)
    return scene, ref


def run(domain):
    packets = fit(domain)
    dest = ROOTS[domain]
    freeze(
        dest / "opponent_pilot.json",
        {
            "source": sha256(Path(__file__)),
            "fit": sha256(dest / "opponent.json"),
            "split": "val",
            "seed": 20260926,
            "buffer": BUFFER,
            "rounds": ROUNDS,
            "gamma": GAMMA,
            "step_seconds": 0.04,
            "cold": "constant velocity",
            "weight": "uniform closed-loop responses",
            "ties": "first proposal",
            "fallback": "minimum center distance",
        },
    )
    if domain == "exiD":
        s = ramp.search
        obs = s.Observations(domain, s.WORLD)
        records = obs.windows.set_index(
            ["recording_id", "ego_id", "frame"], verify_integrity=True
        )
        assets = s.world_assets(obs)
        policy = s.CaRLLanelet("cuda", checkpoint=s.frozen_weights())
        cls = ramp.CurvedWorld
    else:
        records = panel.read_events().set_index("event_id", verify_integrity=True)
        assets = ring.base.world_setup()[0]
        policy = ring.traffic.policy("Base")
        obs = None
        cls = ring.World
    rows = []
    proposals = []
    for packet in packets:
        scene, base = scene_input(domain, packet, records, obs)
        key = packet["window"]
        j = packet["slot"]
        assert scene.activity[0, 0] == 0
        buf = deque(maxlen=BUFFER)
        for k in range(ROUNDS):
            start = perf_counter()
            row = {
                "window": key,
                "group": packet["group"],
                "slot": j,
                "iteration": k,
                "cold": not buf,
                "cache": len(buf),
                "background_steps": 0,
                "ads_steps": 0,
                "updated": False,
                "admitted": False,
                "comparisons": 0,
            }
            rows.append(row)
            if scene.activity[j, 0] != 0:
                row.update(reason="not_present")
                break
            a, b = base[[0, j], 0, :2]
            delta = max(
                np.linalg.norm(a - packet["ego"][-1, :2]),
                np.linalg.norm(b - packet["opponent"][-1, :2]),
            )
            row["alignment_error"] = delta
            if delta > 0.01:
                row.update(reason="initial_mismatch")
                break
            choices = packet["candidates"]
            n = scene.activity[j, 1] + 1
            prior = packet["probability"]
            i, zero, values, contacts = select(
                choices[:, :n], prior, buf or [cold(packet["ego"])], scene.size[[0, j]]
            )
            row.update(
                fallback=zero,
                selected=i,
                comparisons=contacts.size,
                prior=prior[i],
                score=values[i],
            )
            for idx, source in enumerate(packet["sources"]):
                proposals.append(
                    {
                        "window": key,
                        "iteration": k,
                        "source": source,
                        "rank": idx,
                        "prob": prior[idx],
                        "score": values[idx],
                        "first_contact": " ".join(map(str, contacts[:, idx])),
                        "selected": i == idx,
                    }
                )
            plan = base.copy()
            track = choices[i].copy()
            track[0] = plan[j, 0, :4]
            plan[j, :, :4] = track
            plan[j, :, 4:] = scene.paths[j].to_frenet(track[:, :3])[:, :2]
            plan[j, 0] = base[j, 0]
            np.testing.assert_allclose(plan[:, 0], base[:, 0], atol=0.01)
            meter = Meter(298)
            with meter.monitor(cls):
                if domain == "exiD":
                    check = s.qualify_background(
                        scene, plan, assets.speed_limit, control=assets.control
                    )
                else:
                    check = panel.qualify(scene, plan, assets.control, diagnostics=True)
                row.update(
                    background_steps=meter.paid["background"],
                    admitted=check["qualified"],
                    reason="admitted" if check["qualified"] else "rejected",
                )
                if check["qualified"]:
                    meta = {
                        "instance_id": key,
                        "policy_seed": 20260926,
                        "policy_mode": "development",
                        "policy_random_id": key,
                    }
                    meter.stage = "ads"
                    if domain == "exiD":
                        world, decisions = s.execute(
                            (meta, scene, plan, None), assets, policy
                        )
                        assert not any(r["fallback"] for r in decisions)
                    else:
                        with ring.monitor("Emp", 0.0):
                            (world,) = ring.traffic.initial.run_ads(
                                [(meta, scene, plan)], policy
                            )
                    buf.append(world.trace[: world.frame + 1, 0, :3].copy())
                    row.update(
                        ads_steps=meter.paid["ads"],
                        updated=True,
                        violation=world.first_violation is not None,
                    )
            row["elapsed_s"] = perf_counter() - start
            if not row["updated"]:
                break
    t = pd.DataFrame(rows)
    t.to_csv(dest / "opponent_pilot.csv", index=False)
    pd.DataFrame(proposals).to_csv(dest / "opponent_scores.csv.gz", index=False)
    print(
        domain,
        t.groupby("iteration")[
            [
                "cold",
                "updated",
                "admitted",
                "background_steps",
                "ads_steps",
                "comparisons",
            ]
        ].sum(),
        t.reason.value_counts(),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for d in ROOTS:
        run(d)
