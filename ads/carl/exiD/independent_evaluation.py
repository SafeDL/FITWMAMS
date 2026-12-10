"""Execute the sealed exiD three-arm trial and the full held-out recording regression."""

import argparse
import fcntl
import json
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ads.carl.exiD.highway_base import ROOT
from ads.carl.exiD.highway_development import evaluate_entries, simulate_worlds
from ads.carl.exiD.independent_seal import approved_weights
from ads.carl.exiD.ramp_cohort import WORLD
from ads.carl.lanelet import CaRLLanelet
from ads.common.cross_domain_admission import content_digest
from ads.common.cross_domain_gate_a import initial_observed_legal, pack_recorded_reference
from ads.common.cross_domain_playback import frame_table, render
from ads.common.lanelet_native import logged_past
from ads.carl.exiD.native_contact_transitions import summarize as contact_transitions
from ads.carl.exiD.native_paired_evidence import paired_examples, plot
from ads.common.native_policy_evaluation import ARMS, REGRESSION_COUNT, summarize
from ads.common.new_ads_adaptation_data import actor_slots
from ads.common.new_ads_admission import world_assets
from ads.common.new_ads_cases import freeze
from hierarchical_world_model.exid_ind.curved_evaluation import scene_identity
from hierarchical_world_model.exid_ind.curved_qualification import restore_scene
from hierarchical_world_model.exid_ind.curved_world import DT
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import recorded_protocol
from tools.figure_paths import research_figure_directory
from tools.plot_style import GENERATED_COLOR, REAL_COLOR


def entry(obs, row, history):
    recording, slot = row["recording_id"], row["slot_index"]
    scene, states, coords = obs.scene(recording, slot)
    actors = actor_slots(obs.run, recording)[slot, :len(scene.route_keys)]
    past = history("exiD", recording, row["frame"], actors)
    return row, scene, pack_recorded_reference(scene, states, coords), past


def open_seal(root, stage):
    weights = approved_weights(root, stage)
    out = root / "independent"
    seal = json.loads((out / "sealed_panel.json").read_text())
    traces = out / "sealed_references.npz"
    receipt = json.loads((out / "sealed_references.json").read_text())
    allocation = root / stage / "development/frozen_weights.json"
    if (
        receipt["scene_sha256"] != sha256(out / "sealed_panel.json")
        or receipt["reference_sha256"] != sha256(traces)
        or seal["policy_freeze_sha256"] != sha256(allocation)
        or seal["policy_executions_before_seal"] != 0
        or seal["pairs_per_layer"] != json.loads(allocation.read_text())["pairs_per_layer"]
        or seal["world_freeze_sha256"] != sha256(WORLD / "world_assets/frozen.json")
        or any(sha256(Path(file)) != digest for file, digest in seal["history_sha256"].items())
    ):
        raise ValueError("Independent panel, exclusion record, references or deployment differ from enrollment")
    return weights, seal, traces


def records(obs):
    rows = obs.windows.query("slot_index >= 0 and split == 'test'").sort_values(["recording_id", "slot_index"])
    if len(rows) != REGRESSION_COUNT["exiD"] or rows.recording_id.nunique() != 15:
        raise ValueError("Expected all 23,703 executable windows across 15 held-out recordings")
    table = []
    for row in rows.itertuples(index=False):
        key = "exiD:recorded:" + scene_identity(row)
        table.append(
            dict(
                instance_id=key,
                source="recorded",
                recording_id=int(row.recording_id),
                site_id=int(row.site_id),
                variant=row.variant,
                ego_id=int(row.ego_id),
                frame=int(row.frame),
                slot_index=int(row.slot_index),
                vru_omitted_context=bool(row.vru_omitted_context),
                interaction=row.interaction,
                neighbor_context=row.neighbor_context,
                omitted_count=int(row.omitted_count),
                root_sha256=content_digest(
                    ["recording", int(row.recording_id), int(row.ego_id), int(row.frame)]
                ),
                exogenous_sha256=content_digest(["observed", "exiD", key]),
            )
        )
    return table


def cases(model, obs, seal, traces, selected):
    with np.load(traces, allow_pickle=False) as archive:
        for layer in ("tail", "natural"):
            rows = seal["panels"][layer]
            slots = [(i, row) for i, row in enumerate(rows) if selected(row["instance_id"])]
            if not slots:
                continue
            refs = archive[layer]
            if len(refs) != len(rows) or len(rows) != seal["pairs_per_layer"]:
                raise ValueError("Reference count differs from sealed allocation")
            for i, row in slots:
                graph = obs.graph_for_topology(row["scene"]["topology"])
                scene = restore_scene(graph, row["scene"])
                meta = {key: row[key] for key in ("instance_id", "root_sha256", "exogenous_sha256")}
                meta.update(source=layer, eligible=True, site_id=graph.spec.site, variant=graph.spec.variant)
                yield meta, scene, refs[i, : len(scene.route_keys)], None
            del refs
    for meta in records(obs):
        if selected(meta["instance_id"]):
            _, scene, ref, past = entry(obs, meta, logged_past)
            meta.update(
                eligible=initial_observed_legal(scene, ref),
                human_progress_m=float(ref[0, -1, 4] - ref[0, 0, 4]),
            )
            yield meta, scene, ref, past


def evaluate(model, stage, arm, shard, shards, device, *, root=None):
    if not 0 <= shard < shards:
        raise ValueError("Invalid worker partition")
    root = root or ROOT
    weights, seal, traces = open_seal(root, stage)
    out = root / "independent"
    folder = out / "windows" / arm
    protocol = {
        "arm": arm,
        "purpose": "final_test",
        "weight_sha256": sha256(weights[arm]),
        "world_sha256": seal["world_freeze_sha256"],
        "input_receipt": sha256(out / "sealed_panel.json"),
        "runner_sha256": sha256(Path(__file__)),
        "runner_rows_sha256": sha256(Path(evaluate_entries.__code__.co_filename)),
        "world_executor_sha256": sha256(Path(simulate_worlds.__code__.co_filename)),
        "shards": shards,
    }
    if model == "carl":
        from ads.common.native_repair_world import runtime_hash

        protocol.update(native_runtime_sha256=runtime_hash("exiD"), physics_hz=25, policy_hz=10)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".protocol.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = folder / "protocol.json"
        protocol = recorded_protocol(path, protocol, dataset="exiD", source_files={
            "runner_sha256": __file__, "runner_rows_sha256": evaluate_entries.__code__.co_filename,
            "world_executor_sha256": simulate_worlds.__code__.co_filename,
        })
        freeze(path, protocol)
    fingerprint = content_digest(protocol)
    with (folder / f".worker_{shard}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def pending(identity):
            key = content_digest(identity)
            if int(key, 16) % shards != shard:
                return False
            p = folder / (key + ".json")
            if not p.is_file():
                return True
            old = json.loads(p.read_text())
            if old["instance_id"] != identity or old["protocol"] != fingerprint:
                raise ValueError(f"Invalid prior window {p}")
            return False

        obs = Observations("exiD", WORLD)
        samples = cases(model, obs, seal, traces, pending)
        policy = CaRLLanelet(device, checkpoint=weights[arm])
        assets = world_assets(obs)
        while batch := list(islice(samples, 16)):
            rows = evaluate_entries(batch, assets, policy, "final_test")
            for (meta, *_), row in zip(batch, rows, strict=True):
                if any(row[k] != meta[k] for k in ("instance_id", "root_sha256", "exogenous_sha256")):
                    raise ValueError("Rollout identity differs from assigned window")
                path = folder / (content_digest(meta["instance_id"]) + ".json")
                temp = path.with_suffix(".part")
                temp.write_text(
                    json.dumps(
                        dict(row, protocol=fingerprint),
                        allow_nan=False,
                        default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist(),
                    )
                    + "\n"
                )
                temp.replace(path)


def contact_timing(tables):
    rows = []
    cutoff = round(0.8 / DT)
    for arm in ARMS[:2]:
        for layer, before in tables[arm].groupby("source"):
            after = tables[ARMS[-1]].loc[before.index]
            early_a = before.collision & before.first_contact_frame.between(0, cutoff)
            early_b = after.collision & after.first_contact_frame.between(0, cutoff)
            for x in (False, True):
                for y in (False, True):
                    include = early_a.eq(x) & early_b.eq(y)
                    row = dict(
                        source=layer,
                        reference=arm,
                        early_contact_before=x,
                        early_contact_after=y,
                        pairs=int(include.sum()),
                        cutoff_physics_frame=cutoff,
                    )
                    for key in ("violation", "collision", "offroad"):
                        a, b = before.loc[include, key], after.loc[include, key]
                        row.update(
                            {
                                key + "_before": int(a.sum()),
                                key + "_after": int(b.sum()),
                                key + "_eliminated": int((a & ~b).sum()),
                                key + "_added": int((~a & b).sum()),
                            }
                        )
                    rows.append(row)
    return pd.DataFrame(rows)


def finish(model, stage, device, *, root=None):
    root = root or ROOT
    weights, seal, traces = open_seal(root, stage)
    obs = Observations("exiD", WORLD)
    output = root / "independent"
    # Verify membership and the physical pair, in addition to the counts checked by summarize().
    expected = [
        (row["instance_id"], row["root_sha256"], row["exogenous_sha256"], layer)
        for layer, rows in seal["panels"].items()
        for row in rows
    ]
    expected += [
        (row["instance_id"], row["root_sha256"], row["exogenous_sha256"], "recorded") for row in records(obs)
    ]
    cols = ["instance_id", "root_sha256", "exogenous_sha256", "source"]
    expected = pd.DataFrame(expected, columns=cols).set_index("instance_id", verify_integrity=True).sort_index()
    for arm in ARMS:
        rows = (
            json.loads(p.read_text())
            for p in (output / "windows" / arm).glob("*.json")
            if p.name != "protocol.json"
        )
        actual = pd.DataFrame(rows, columns=cols).set_index("instance_id", verify_integrity=True).sort_index()
        if not actual.equals(expected):
            raise ValueError(f"{arm} did not execute the exact sealed and recorded windows")
    summarize("exiD", stage, "final_test", root=root)
    tables = {
        arm: pd.read_csv(output / (arm + ".csv")).set_index("instance_id", verify_integrity=True).sort_index()
        for arm in ARMS
    }
    contact_transitions(output)
    contact_timing(tables).to_csv(output / "early_contact_pairs.csv", index=False)
    rows = []
    for arm in ARMS[:2]:
        for keys, group in tables[arm].groupby(
            ["source", "reference_maneuver", "target_lane_context"], dropna=False
        ):
            other = tables[ARMS[-1]].loc[group.index]
            if not other[["reference_maneuver", "target_lane_context"]].equals(
                group[["reference_maneuver", "target_lane_context"]]
            ):
                raise ValueError("Reference-conditioned strata differ for a physical pair")
            row = dict(
                layer=keys[0],
                reference_maneuver=keys[1],
                target_lane_context=keys[2],
                reference=arm,
                n=len(group),
            )
            for k in ("violation", "collision", "offroad"):
                a, b = group[k], other[k]
                row.update(
                    {
                        k + "_removed": int((a & ~b).sum()),
                        k + "_added": int((~a & b).sum()),
                        k + "_both": int((a & b).sum()),
                        k + "_neither": int((~a & ~b).sum()),
                    }
                )
            rows.append(row)
    pd.DataFrame(rows).to_csv(output / "interaction_by_target_context.csv", index=False)
    plot(output, "exiD", "final_test")
    playback(model, device, obs, output, weights, seal, traces, tables)


def playback(model, device, obs, output, weights, seal, traces, tables):
    def selected_cases(chosen):
        return cases(model, obs, seal, traces, chosen.__contains__)

    paired_playback(model, device, obs, output, weights, tables, selected_cases, "final_test")


def paired_playback(model, device, obs, output, weights, tables, select, purpose):
    arms = (ARMS[0], ARMS[-1])
    chosen = paired_examples(tables[arms[0]], tables[arms[1]])
    policies = {arm: CaRLLanelet(device, checkpoint=weights[arm]) for arm in arms}
    numeric = output / "playbacks"
    figures = research_figure_directory(numeric)
    for folder in (numeric, figures):
        folder.mkdir(exist_ok=True, parents=True)
    assets = world_assets(obs)
    recordings = []
    for item in select(chosen):
        identity = item[0]["instance_id"]
        worlds = {}
        for arm in arms:
            (world,) = simulate_worlds([item], assets, policies[arm], purpose)
            row = tables[arm].loc[identity]
            if (
                world.frame != row.physical_steps
                or bool(world.first_contact_frame[0] >= 0) != row.collision
                or bool(world.offroad[0]) != row.offroad
            ):
                raise ValueError(f"Replay differs from sealed outcome at {identity}/{arm}")
            worlds[arm] = world
        name = chosen[identity]
        gif, csv = figures / (name + ".gif"), numeric / (name + ".csv")
        frames = render(
            worlds,
            gif,
            case_title=name.replace("_", " ").capitalize(),
            arm_colors=dict(zip(arms, (REAL_COLOR, GENERATED_COLOR), strict=True)),
        )
        frame_table(identity, worlds).to_csv(csv, index=False)
        with Image.open(gif) as image:
            if image.n_frames != frames or any(
                image.seek(i) or image.info["duration"] != 40 for i in range(frames)
            ):
                raise ValueError(f"Invalid 25 Hz GIF at {gif}")
        recordings.append(
            dict(
                instance_id=identity,
                example=name,
                frames=frames,
                gif_sha256=sha256(gif),
                csv_sha256=sha256(csv),
            )
        )
    if len(recordings) != len(chosen):
        raise ValueError("Some paired examples are missing")
    freeze(numeric / "manifest.json", {"fps": 25, "examples": recordings})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("carl",))
    parser.add_argument("--stage", choices=("repair", "targeted_repair"), default="repair")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.arm:
        evaluate(args.model, args.stage, args.arm, args.shard, args.shards, args.device)
    else:
        finish(args.model, args.stage, args.device)
