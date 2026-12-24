"""Render one enrolled same-prefix search correction with its executed frame evidence."""

from pathlib import Path

import numpy as np
from PIL import Image

from ads.carl.exiD.highway_materials import REPAIR
from ads.carl.exiD.highway_search import ROOT
from ads.carl.exiD.ramp_cohort import WORLD
from ads.common.cross_domain_playback import frame_table, render
from ads.common.lanelet_witness import verified_world
from ads.common.new_ads_admission import world_assets
from ads.common.new_ads_cases import freeze
from hierarchical_world_model.exid_ind.curved_qualification import restore_scene
from hierarchical_world_model.exid_ind.curved_world import CurvedWorld
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import read_artifact_json
from tools.figure_paths import research_figure_directory
from tools.plot_style import GENERATED_COLOR, REAL_COLOR


def run():
    materials = REPAIR / "materials.json"

    def priority(item):
        return (
            item["witness_kind"] != "single_direction_verified",
            item["collision_sector"] != "rear",
            not item["collision"],
            item["outcome_sha256"],
        )

    row = min(read_artifact_json(materials)["cases"], key=priority)
    file = Path(row["material"]) / "case.json"
    archive = file.with_name("traces.npz")
    case = read_artifact_json(file)
    if sha256(file) != row["case_sha256"] or sha256(archive) != row["trace_sha256"]:
        raise ValueError("Enrolled correction differs from its search evidence")
    obs = Observations("exiD", WORLD)
    scene = restore_scene(
        obs.graph_for_topology(case["scene"]["topology"]), case["scene"]
    )
    assets = world_assets(obs)
    worlds, actions = {}, {}
    directions = row["directions"]
    selected = (
        "clear"
        if row["collision_sector"] == "rear" or row["preference"] > 0
        else "yield"
    )
    chosen = selected if selected in directions else directions[0]
    with np.load(archive) as z:
        for source, title in (("base", "Frozen Base"), (chosen, "Verified " + chosen)):
            world = CurvedWorld(scene, z["reference"], assets)
            commands = z[source + "_commands"]
            for command in commands:
                if world.complete or world.first_violation is not None:
                    raise ValueError(
                        "Archived playback continues beyond terminal state"
                    )
                world.step(command[0], external=True)
            if (
                not np.array_equal(world.trace[: world.frame + 1], z[source + "_trace"])
                or not np.array_equal(
                    world.present[: world.frame + 1], z[source + "_present"]
                )
                or not np.array_equal(world.commands[: world.frame], commands)
            ):
                raise ValueError("Playback and archived trajectories diverged")
            if (
                source == "base"
                and world.first_violation is None
                or source != "base"
                and not verified_world(world)
            ):
                raise ValueError("Failed-to-safe search transition did not reproduce")
            worlds[title] = world
            initial = [r for r in case["actions"]["base"] if r["frame"] < row["frame"]]
            seq = (
                case["actions"][source]
                if source == "base"
                else initial + case["actions"][source]
            )
            actions[title] = {r["frame"]: r["action"] for r in seq}
    table = frame_table(row["instance_id"], worlds)
    table["intervention_frame"] = row["frame"]
    table["intervention_active"] = (table.arm != "Frozen Base") & (
        table.frame >= row["frame"]
    )
    for key in (
        "command_acceleration_mps2",
        "command_steering_rad",
        "actor_acceleration",
        "actor_steering",
    ):
        table[key] = np.nan
    for title, world in worlds.items():
        ticks = np.array(sorted(actions[title]))
        mask = table.arm.eq(title) & table.frame.lt(world.frame)
        group = table.loc[mask]
        table.loc[mask, ["command_acceleration_mps2", "command_steering_rad"]] = (
            world.commands[group.frame, group.slot]
        )
        ego = mask & table.slot.eq(0)
        tick = ticks[np.searchsorted(ticks, table.loc[ego, "frame"], side="right") - 1]
        table.loc[ego, ["actor_acceleration", "actor_steering"]] = np.asarray(
            [actions[title][t] for t in tick]
        )
    evidence = ROOT / "search/demonstration"
    evidence.mkdir(parents=True, exist_ok=True)
    csv = evidence / "frames.csv"
    table.to_csv(csv, index=False)
    figure = research_figure_directory(evidence) / "verified_response.gif"
    figure.parent.mkdir(exist_ok=True, parents=True)
    render(
        worlds,
        figure,
        case_title="Search correction on the identical intervention prefix",
        arm_colors={"Frozen Base": REAL_COLOR, "Verified " + chosen: GENERATED_COLOR},
    )
    with Image.open(figure) as player:
        if player.n_frames != max(w.frame for w in worlds.values()) + 1:
            raise ValueError("GIF frame count disagrees with closed-loop record")
        for i in range(player.n_frames):
            player.seek(i)
            if player.info["duration"] != 40:
                raise ValueError("GIF timing differs from 25-Hz physics")
    freeze(
        evidence / "manifest.json",
        {
            "instance_id": row["instance_id"],
            "case_sha256": sha256(file),
            "materials_sha256": sha256(materials),
            "directions": directions,
            "displayed": chosen,
            "intervention_frame": row["frame"],
            "base_collision": row["collision"],
            "base_offroad": row["offroad"],
            "collision_sector": row["collision_sector"],
            "csv_sha256": sha256(csv),
            "gif": str(figure),
            "gif_sha256": sha256(figure),
            "frames": {k: w.frame + 1 for k, w in worlds.items()},
            "postsearch_playback_reconstruction_steps": sum(
                w.frame for w in worlds.values()
            ),
            "selection": "Priority: rear-only verified, then rear contact, then other collision; break ties by outcome hash.",
        },
    )
    print(figure, flush=True)


if __name__ == "__main__":
    run()
