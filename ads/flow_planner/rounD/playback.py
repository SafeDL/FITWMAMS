"""Render the two policy executions against their shared roundabout map."""

import subprocess

import numpy as np
import pandas as pd
from PIL import Image

from ads.common.instances import file_hash
from hierarchical_world_model.rounD.world import DT
from process_dataset.rounD.road import RoundaboutRoadGraph
from process_dataset.shared.geometry import corners
from tools.artifact_paths import PROJECT_ROOT as ROOT
from tools.artifact_paths import resolve_artifact_path
from tools.playback_style import (
    BACKGROUND_COLOR,
    CONTACT_COLOR,
    EGO_COLOR,
    ROAD_COLOR,
    SLOT_COLOR,
    TARGET_COLOR,
)
from tools.plot_style import get_pyplot

STRIDE = 3
FINAL_HOLD_MS = 800


def outcomes(row, policy):
    if row[f"collision_{policy}"] and row[f"offroad_{policy}"]:
        return "Collision and off-road"
    if row[f"collision_{policy}"]:
        return "Collision"
    if row[f"offroad_{policy}"]:
        return "Off-road"
    return "Completed"


def render_playback(job, *, load_scene, evidence, gifs, planner_names):
    index, row, request, fallback, item = job
    graph = RoundaboutRoadGraph()
    scene, _ = load_scene(item, graph)
    tracks = {}
    frames = []
    for policy in ("official", "repaired"):
        path = resolve_artifact_path(row[f"{policy}_trace"])
        if row[f"{policy}_trace_sha256"] != file_hash(path):
            raise ValueError(f"Trace changed for {row['instance_id']}")
        with np.load(path) as z:
            track, takeovers, present = [z[k] for k in ("trace", "takeovers", "present")]
        tracks[policy] = track, takeovers, present
        for frame, values in enumerate(track):
            for slot, state in enumerate(values):
                if not present[frame, slot]:
                    continue
                switched = bool(len(takeovers) and ((takeovers[:, 1] == slot) & (takeovers[:, 0] <= frame)).any())
                frames.append({"instance_id": row["instance_id"], "policy": policy, "frame": frame,
                               "time_s": frame * DT, "slot": slot, "x_m": state[0], "y_m": state[1],
                               "heading_rad": state[2], "speed_mps": state[3], "acceleration_mps2": state[4],
                               "steering_rad": state[5], "autonomous_npc": switched,
                               "length_m": scene.size[slot, 0], "width_m": scene.size[slot, 1],
                               "final": frame == len(track) - 1})
    stem = f"{row['source']}_{row['outcome']}"
    data = evidence / f"{stem}.csv"
    pd.DataFrame(frames).to_csv(data, index=False)
    plt = get_pyplot()
    from matplotlib import font_manager
    from matplotlib.patches import Patch, Polygon
    family, path = subprocess.check_output(
        ["fc-match", "-f", "%{family}\t%{file}", "Times New Roman"], text=True).split("\t", 1)
    if family != "Times New Roman":
        raise RuntimeError("Playback requires Times New Roman")
    font_manager.fontManager.addfont(path)
    plt.rcParams["font.family"] = "Times New Roman"
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.8), dpi=100)
    fig.subplots_adjust(left=.067, right=.985, bottom=.21, top=.85, wspace=.12)
    title = fig.text(.5, .95, "", ha="center", fontsize=12)
    combo = np.vstack([track[:, 0, :2] for track, _, _ in tracks.values()])
    low, high = combo.min(0) - 11, combo.max(0) + 11
    center = (low + high) / 2
    scale = max(high[0] - low[0], (high[1] - low[1]) * 1.25, 35)
    patches, trails, labels = {}, {}, {}
    for name, ax, planner in zip(tracks, axes, planner_names, strict=True):
        for geom in graph.drivable.geoms if graph.drivable.geom_type == "MultiPolygon" else [graph.drivable]:
            ax.fill(*np.asarray(geom.exterior.coords).T, facecolor=ROAD_COLOR, edgecolor="#55585c", lw=.7)
            for island in geom.interiors:
                ax.fill(*np.asarray(island.coords).T, facecolor="#f4f4f4", edgecolor="#55585c", lw=.7)
        for lane in graph.lanes.values():
            ax.plot(*lane.center.T, linewidth=.55, alpha=.52, linestyle=(0, (3, 4)), color="white", zorder=2)
        ax.set(xlim=(center[0] - scale / 2, center[0] + scale / 2),
               ylim=(center[1] - scale / 2.5, center[1] + scale / 2.5), aspect="equal")
        ax.set_xlabel("x (m)", fontsize=10, labelpad=2)
        ax.tick_params(labelsize=8, length=2)
        ax.set_title(planner, fontsize=11)
        patches[name], trails[name] = [], []
        for _ in range(len(scene.paths)):
            poly = Polygon(np.zeros((4, 2)), closed=True, edgecolor="#202020", lw=.65, zorder=5)
            ax.add_patch(poly)
            patches[name].append(poly)
            trails[name].append(ax.plot([], [], lw=1., alpha=.8, zorder=4)[0])
        labels[name] = ax.text(.025, .955, "", transform=ax.transAxes, va="top", fontsize=9.5, zorder=7,
                              bbox={"facecolor": "white", "edgecolor": "none", "alpha": .93, "pad": 2})
    axes[0].set_ylabel("y (m)", fontsize=10, labelpad=2)
    roles = [(EGO_COLOR, "Ego"), (TARGET_COLOR, "Foreground NPC"), (BACKGROUND_COLOR, "Other NPC"),
             (SLOT_COLOR, "Autonomous NPC")]
    legend = [Patch(facecolor=color, edgecolor="#333333", linewidth=.6, label=label) for color, label in roles]
    legend.append(Patch(facecolor="none", edgecolor=CONTACT_COLOR, linewidth=1.7, label="Safety terminal"))
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .018), ncol=5,
               frameon=False, fontsize=9, handlelength=1.1, handletextpad=.45, columnspacing=1.4)
    result = []
    terminals = [len(track) - 1 for track, _, _ in tracks.values()]
    shown_frames = np.union1d(np.arange(0, max(terminals) + 1, STRIDE), terminals)
    panel_name = {"tail": "Tail", "natural": "Routine"}[row["source"]]
    for frame in shown_frames:
        title.set_text(f"{panel_name} panel   •   {frame * DT:.2f} s")
        for name, (track, takeover, present) in tracks.items():
            shown = min(frame, len(track) - 1)
            for slot, (actor, box, line) in enumerate(zip(track[shown], patches[name], trails[name])):
                box.set_visible(bool(present[shown, slot]))
                active = np.arange(max(0, shown - 32), shown + 1)
                active = active[present[active, slot]]
                autop = len(takeover) and ((takeover[:, 1] == slot) & (takeover[:, 0] <= shown)).any()
                color = EGO_COLOR if slot == 0 else SLOT_COLOR if autop else TARGET_COLOR if slot == 1 else BACKGROUND_COLOR
                terminal = row[f"violation_{name}"] and slot == 0 and frame >= len(track) - 1
                box.set_xy(corners(actor[:3], scene.size[slot]))
                box.set_facecolor(color)
                box.set_edgecolor(CONTACT_COLOR if terminal else "#202020")
                box.set_linewidth(1.8 if terminal else .65)
                line.set_data(track[active, slot, :2].T)
                line.set_color(color)
            labels[name].set_text(outcomes(row, name) if frame >= len(track) - 1 else "Executing")
        fig.canvas.draw()
        result.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()).convert("P", palette=Image.Palette.ADAPTIVE))
    plt.close(fig)
    gif = gifs / (stem + ".gif")
    duration = [round(gap * DT * 1000) for gap in np.diff(shown_frames)] + [FINAL_HOLD_MS]
    result[0].save(gif, save_all=True, append_images=result[1:], duration=duration, loop=0, disposal=2, optimize=False)
    return {"case": index, "instance_id": row["instance_id"], "requested_source": request[0],
            "requested_topology": request[1], "requested_outcome": request[2], "actual_source": row["source"],
            "requested_endpoint": request[3],
            "actual_topology": row["topology"], "actual_outcome": row["outcome"], "fallback_level": fallback,
            "official_terminal": outcomes(row, "official"), "repaired_terminal": outcomes(row, "repaired"),
            "gif": str(gif.relative_to(ROOT)), "csv": str(data.relative_to(ROOT)), "frames_in_gif": len(result)}
