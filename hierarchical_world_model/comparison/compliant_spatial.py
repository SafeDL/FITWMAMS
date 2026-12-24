"""One frozen replay of the original spatial negative controls, including Emp."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ads.common.new_ads_admission import world_assets
from ads.comparison.protocol import SEED, freeze, sha256
from hierarchical_world_model.comparison import compliant_validation as val
from hierarchical_world_model.comparison.road_queries import memoize
from hierarchical_world_model.exid_ind import curved_evaluation as lane
from hierarchical_world_model.rounD import followup_interaction_regression as ring

N = {"exiD": 804, "rounD": 1130, "inD": 218}


def roster(domain):
    folder = val.ROOT / domain / "world_evaluation"
    if domain == "rounD":
        source = folder / "causal_response_fixed/four_modes_controlled.csv"
        all_rows = pd.read_csv(source).query(
            "mode=='selective_handover' and stimulus=='spatial_negative'"
        )
        rows = all_rows.rename(columns={"event_id": "window"})
        rows["archived"] = (rows.handover_frame >= rows.stimulus_frame) & (
            rows.baseline_handover_frame < 0
        )
    else:
        source = folder / "test_fixed/test_controlled.csv"
        all_rows = pd.read_csv(source).query(
            "arm=='selective_handover' and stimulus=='spatial_negative'"
        )
        rows = all_rows[all_rows.prefix_ego_and_target_legal].rename(
            columns={"window_id": "window", "stimulus_added_handover": "archived"}
        )
    assert len(rows) == N[domain] and rows.archived.sum() == (
        18 if domain == "exiD" else 0
    )
    freeze(
        val.folder(domain) / "spatial_design.json",
        dict(
            seed=SEED,
            source=sha256(Path(__file__)),
            rule=sha256(val.folder(domain) / "rule.json"),
            roster=sha256(source),
            eligible=len(rows),
            proposed=len(all_rows),
        ),
    )
    return rows.set_index("window", verify_integrity=True).to_dict("index")


def lane_inputs(domain, records):
    obs = lane.Observations(domain, lane.domain_run(domain, lane.MAPPED_EXIT_WORLD))
    assets = world_assets(obs)
    generator = lane.ReferenceSampler(obs, torch.device("cuda"))
    rows = obs.windows.query("slot_index>=0 and split=='test'").sort_values(
        ["recording_id", "frame"]
    )
    selected = [r for r in rows.itertuples() if lane.scene_identity(r) in records]
    for start in range(0, len(selected), 64):
        part = selected[start : start + 64]
        scenes = [obs.scene(r.recording_id, r.slot_index)[0] for r in part]
        seeds = [
            SEED + r.recording_id * 10**8 + r.ego_id * 10**4 + r.frame for r in part
        ]
        refs = generator.draw(scenes, seeds)
        for row, scene, ref in zip(part, scenes, refs, strict=True):
            uid = lane.scene_identity(row)
            yield uid, records[uid], (
                scene.graph.spec,
                lane.encode_scene(scene),
                ref,
                assets,
            )


def ring_inputs(records):
    model = ring.References("cuda")
    events = [
        SimpleNamespace(**x)
        for x in ring.read_events().query("split=='test'").to_dict("records")
    ]
    for start in range(0, len(events), 64):
        batch = events[start : start + 64]
        res = ring.conditioned_residual(
            model,
            [ring.observation(e, ring.graph())[0] for e in batch],
            [e.event_id for e in batch],
        )
        for event, noise in zip(batch, res, strict=True):
            if event.event_id in records:
                yield event.event_id, records[event.event_id], (event, noise)


def trial(task):
    domain, rule, uid, rec, inputs = task
    start = int(rec["stimulus_frame"])
    i = int(rec["target_slot"])
    if domain == "rounD":
        event, noise = inputs
        cfg, limits, role, decoder = ring.configuration()
        scene, state, _ = ring.observation(event, ring.graph())
        ref = ring.anchored_reference(scene, noise, cfg, decoder)
        assets = ring.assets(cfg, limits)

        def run(active):
            return ring.execute(
                scene,
                ref,
                state,
                assets,
                role,
                ring.selected_roles(),
                script=(rec["script"], start) if active else None,
            )

    else:
        spec, packed, ref, assets = inputs
        scene = lane.restore_scene(lane.load_graph(spec), packed)

        def run(active):
            stimulus = (
                ("spatial_negative", start, i, 0.0)
                if active
                else ("neutral", 150, i, 0.0)
            )
            return lane.replay(scene, ref, assets, "selective", stimulus)

    rows = []
    with memoize(scene):
        for arm, config in val.settings(rule).items():
            with val.gate(domain, config, lambda *args: None):
                neutral = run(False)
                script = run(True)
            before = ring.first_switch(neutral, i, start if domain == "rounD" else 0)
            after = ring.first_switch(script, i, start)
            prefix = np.array_equal(
                neutral.trace[: start + 1], script.trace[: start + 1]
            )
            assert prefix
            rows.append(
                dict(
                    domain=domain,
                    window=uid,
                    recording=rec["recording_id"],
                    arm=arm,
                    frame=start,
                    slot=i,
                    archived=rec["archived"],
                    neutral=before,
                    stimulated=after,
                    added=after >= 0 and before < 0,
                    prefix=prefix,
                    physical_steps=neutral.frame + script.frame,
                )
            )
    return rows


def execute(domain, workers):
    torch.set_num_threads(1)
    rule = val.chosen(domain)
    records = roster(domain)
    source = ring_inputs(records) if domain == "rounD" else lane_inputs(domain, records)
    dest = val.folder(domain) / "spatial"
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(int, range(workers)))
        jobs = [(domain, rule, uid, record, x) for uid, record, x in source]
        assert len(jobs) == len(records)
        for start in range(0, len(jobs), 32):
            path = dest / f"{start:04d}.csv"
            if path.exists():
                continue
            rows = [
                r for block in pool.map(trial, jobs[start : start + 32]) for r in block
            ]
            tmp = path.with_suffix(".pending")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            tmp.replace(path)
            print(domain, start + len(rows) // len(val.ARMS), flush=True)


if __name__ == "__main__":
    execute(sys.argv[1], int(sys.argv[2]))
