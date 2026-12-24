"""Synchronized publication replays from frozen 25 Hz state tables. No dynamics are re-integrated."""

import json
import math
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageColor, ImageDraw, ImageFont

from process_dataset.exid_ind.lanelet_graph import load_graph, recording_map
from process_dataset.rounD.road import RoundaboutRoadGraph
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT

ADS = PROJECT_ROOT / "results/ads"
FIG = PROJECT_ROOT / "figures/ads"
BLUE, ORANGE, GRAY, TEAL = "#1367B9", "#D46617", "#515C70", "#078880"
EGO, NPC = "#F67C0D", "#889BAC"
EGO_ASPECT = 2.45
INK, MUTED, ROAD, LAND, RED = "#172F46", "#445C70", "#CFD8E0", "#F0F3F5", "#AF303E"
TITLES = {
    "carl": "CaRL",
    "diffusion_planner": "Diffusion Planner",
    "flow_planner": "Flow Planner",
    "vector_planner": "VectorPlanner",
}
PANELS = {
    "natural": "Natural prior",
    "tail": "Tail prior",
    "recorded": "Recorded scene",
    "frames": "Verified correction",
}
INTERVAL = 0.04
SCALE = 2


@lru_cache(None)
def font(size, bold=False):
    pattern = "Times New Roman" + (":style=Bold" if bold else "")
    family, path = subprocess.check_output(
        ["fc-match", "-f", "%{family}\t%{file}", pattern], text=True
    ).split("\t")
    if family != "Times New Roman":
        raise RuntimeError("Times New Roman required")
    return ImageFont.truetype(path, size)


def jobs():
    base = ADS / "highD"
    dp = base / "diffusion_planner/repair/paper_evidence"
    for row in json.loads((dp / "gifs.json").read_text())["replays"]:
        yield (
            "highD",
            "diffusion_planner",
            dp / "replays" / (row["name"] + ".csv"),
            row["identity"]["instance_id"],
            None,
        )
    carl = base / "carl/repair/independent/paper_evidence"
    for row in json.loads((carl / "selection.json").read_text())["cases"]:
        yield "highD", "carl", carl / (row["name"] + ".csv"), row["input"]["instance_id"], None
    root = ADS / "rounD/flow_planner/independent/playbacks"
    for row in pd.read_csv(root / "playback_index.csv").itertuples():
        path = PROJECT_ROOT / row.csv
        if sha256(path) != row.csv_sha256:
            raise ValueError(path)
        yield "rounD", "flow_planner", path, row.instance_id, (row.official_terminal, row.repaired_terminal)
    for domain, planner, folder in (("exiD", "carl", "independent"), ("inD", "vector_planner", "evaluation")):
        parent = ADS / domain / planner / folder
        base = pd.read_csv(
            parent / ("Base.csv" if domain == "exiD" else "20260926/Base.csv"), low_memory=False
        ).set_index("instance_id", verify_integrity=True)
        root = parent / "playbacks"
        if domain == "exiD":
            manifest = json.loads((root / "manifest.json").read_text())["examples"]
        else:
            manifest = (
                pd.read_csv(root / "manifest.csv")
                .rename(columns={"evidence_sha256": "csv_sha256"})
                .to_dict("records")
            )
        for row in manifest:
            path = root / (row["example"] + ".csv")
            if sha256(path) != row["csv_sha256"]:
                raise ValueError(path)
            uid = row["instance_id"]
            case = base.loc[uid]
            yield domain, planner, path, uid, (int(case.site_id), case.variant, case.recording_id)
    demo = ADS / "exiD/carl/search/demonstration"
    record = json.loads((demo / "manifest.json").read_text())
    if sha256(demo / "frames.csv") != record["csv_sha256"]:
        raise ValueError("Changed correction example")
    material = json.loads((ADS / "exiD/carl/repair/materials.json").read_text())
    (case,) = [r for r in material["cases"] if r["instance_id"] == record["instance_id"]]
    path = Path(case["material"]) / "case.json"
    if sha256(path) != record["case_sha256"]:
        raise ValueError(path)
    topo = json.loads(path.read_text())["scene"]["topology"]
    split = json.loads(
        (PROJECT_ROOT / "results/hierarchical_world_model/exiD/recording_split.json").read_text()
    )
    site = split["strata"][topo]
    yield "exiD", "carl", demo / "frames.csv", record["instance_id"], (site["site"], site["variant"], np.nan)


@lru_cache(None)
def road_graph(domain, metadata):
    if domain == "rounD":
        return RoundaboutRoadGraph()
    site, variant, recording = metadata
    split = json.loads(
        (PROJECT_ROOT / f"results/hierarchical_world_model/{domain}/recording_split.json").read_text()
    )
    if pd.isna(recording):
        (group,) = [item for item in split["strata"] if item["site"] == site and item["variant"] == variant]
        recording = group["train"][0]
    spec = recording_map(domain, site, int(recording), revised_geometry=split["revised_geometry"])
    if spec.variant != variant:
        raise ValueError("Map variant differs")
    return load_graph(spec)


def read_states(domain, path, uid, metadata):
    table = pd.read_csv(path).rename(
        columns={
            "actor": "slot",
            "policy": "arm",
            "t_s": "time_s",
            "crashed": "contact",
            "contact_observed": "contact",
            "offroad_observed": "offroad",
        }
    )
    if domain == "highD" and "length_m" not in table:
        sizes = pd.read_csv(ADS / "highD/evaluation/replay_dimensions.csv")
        table = table.merge(
            sizes.loc[sizes.instance_id.eq(uid)], on="slot", how="left", validate="many_to_one"
        )
        table["heading_rad"] = np.arctan2(table.vy_mps, table.vx_mps)
        table["speed_mps"] = np.hypot(table.vx_mps, table.vy_mps)
        table["autonomous_npc"] = False  # The highD tables do not record NPC handover.
    elif set(table.instance_id) != {uid}:
        raise ValueError(path)
    if domain == "rounD":
        terminal = dict(zip(("official", "repaired"), metadata, strict=True))
        table["contact"] = table.final & table.slot.eq(0) & table.arm.map(terminal).eq("Collision")
        table["offroad"] = False
    ticks = (table.time_s / INTERVAL).round().astype(int)
    np.testing.assert_allclose(table.time_s, ticks * INTERVAL, atol=1e-7)
    table["tick"] = ticks
    columns = [
        "x_m",
        "y_m",
        "heading_rad",
        "length_m",
        "width_m",
        "speed_mps",
        "autonomous_npc",
        "contact",
        "offroad",
    ]
    if (
        not np.isfinite(table[columns].to_numpy(float)).all()
        or table.duplicated(["tick", "arm", "slot"]).any()
    ):
        raise ValueError(f"Incomplete frame evidence: {path}")
    tracks = []
    for arm, block in table.groupby("arm", sort=False):
        array = np.full((block.tick.max() + 1, block.slot.max() + 1, len(columns)), np.nan)
        array[block.tick, block.slot] = block[columns].to_numpy(dtype=float)
        if not np.isfinite(array[:, 0]).all():
            raise ValueError(f"Missing ego states: {arm}")
        if tracks:
            np.testing.assert_allclose(tracks[0][1][0, 0, :6], array[0, 0, :6], atol=1e-5)
        tracks.append((arm, array))
    return tracks


def basemap(graph, centers, size, ppm):
    """Rasterize georeferenced pavement once. Each crop uses the original world axes."""
    width, height = size
    scale = ppm * SCALE
    delta = np.array([1, -1]) * scale
    origin = np.floor((centers * delta).min(axis=0)) - np.array([width, height]) * SCALE // 2 - 3
    offsets = np.rint(centers * delta - origin).astype(int)
    canvas = Image.new("RGB", tuple(offsets.max(0) + np.array(size) * SCALE // 2 + 4), LAND)
    pen = ImageDraw.Draw(canvas)

    def project(points):
        return np.round(np.asarray(points)[:, :2] * delta - origin).astype(int)

    def dashed(points, length):
        for a, b in pairwise(points):
            dist = np.linalg.norm(b - a)
            for t in np.arange(0, dist, length):
                p = a + (b - a) * t / dist
                q = a + (b - a) * min(t + 0.54 * length, dist) / dist
                pen.line([tuple(p), tuple(q)], fill="white", width=3)

    if graph is None:
        lo, hi = 0, canvas.width
        mid = -origin[1]
        pen.rectangle((lo, mid - 6 * scale, hi, mid + 6 * scale), fill=ROAD, outline="#7F98A9", width=3)
        for y in (-2, 2):
            dashed(np.array([[lo, mid + y * scale], [hi, mid + y * scale]]), 5 * scale)
    else:
        road = graph.drivable
        for part in road.geoms if road.geom_type == "MultiPolygon" else [road]:
            for ring, color in [(part.exterior, ROAD), *((s, LAND) for s in part.interiors)]:
                pts = project(ring.coords)
                pen.polygon([tuple(pt) for pt in pts], fill=color, outline="#8DA2B1", width=2)
        for lane in graph.lanes.values():
            pts = project(lane.center)
            if (pts.max(0) < 0).any() or (pts.min(0) >= canvas.size).any():
                continue
            # Use arclength for the dash spacing, independent of Lanelet2 sampling density.
            distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            for d in np.arange(0, distance[-1], 3.3 * scale):
                ends = np.array([d, min(d + 1.65 * scale, distance[-1])])
                line = np.stack([np.interp(ends, distance, coord) for coord in pts.T], axis=1)
                pen.line([tuple(x) for x in line], fill="#FDFEFF", width=3)
    return canvas, offsets, centers


@lru_cache(None)
def paint(color):
    rgb = ImageColor.getrgb(color)

    def mix(target, ratio):
        return tuple(round(c + (target - c) * ratio) for c in rgb)

    return mix(0, 0.49), mix(0, 0.17), mix(255, 0.22), mix(255, 0.54)


def vehicle(draw, xy, state, scale, ego, *, color=None):
    """Fit one ego glyph inside the physical footprint. Keep the measured extent visible."""
    _, _, angle, length, width, _, _, contact, departure = state
    if color is None:
        color = EGO if ego else TEAL if state[6] else NPC
    c, s = math.cos(angle), math.sin(angle)
    a, b = c * scale * length / 2, -s * scale * length / 2
    d, e = s * scale * width / 2, c * scale * width / 2
    x, y = xy
    rim, dark, light, gleam = paint(color)
    glass = "#182F42"

    def poly(points, fill, *, stroke=None, weight=1, offset=0):
        draw.polygon(
            [(x + i * a + j * d + offset, y + i * b + j * e + offset) for i, j in points],
            fill=fill,
            outline=stroke,
            width=weight,
        )

    def line(points, shade, weight=1):
        draw.line(
            [(x + i * a + j * d, y + i * b + j * e) for i, j in points],
            fill=shade,
            width=weight,
            joint="curve",
        )

    body = [
        (-0.99, -0.72),
        (-0.92, -0.9),
        (-0.72, -0.97),
        (0.68, -0.97),
        (0.87, -0.89),
        (0.97, -0.66),
        (1, -0.31),
        (1, 0.31),
        (0.97, 0.66),
        (0.87, 0.89),
        (0.68, 0.97),
        (-0.72, 0.97),
        (-0.92, 0.9),
        (-0.99, 0.72),
    ]
    if contact or departure:
        poly([(-1.08, -1.19), (1.08, -1.19), (1.08, 1.19), (-1.08, 1.19)], None, stroke=RED, weight=6)
    if ego:
        for i in (-1, 1):
            for j in (-1, 1):
                line([(0.85 * i, j), (i, j), (i, 0.44 * j)], dark, 3)
        factor = min(width, length / EGO_ASPECT)
        a, b = a * (factor * EGO_ASPECT / length), b * (factor * EGO_ASPECT / length)
        d, e = d * (factor / width), e * (factor / width)
    poly(body, "#92A5B5", offset=scale * 0.12)
    for t in (-1, 1):
        for axle in (-0.65, 0.63):
            line([(axle - 0.135, 0.94 * t), (axle + 0.135, 0.94 * t)], "#203747", max(2, int(0.11 * scale)))
    if ego:
        poly([(i * 1.028, j * 1.065) for i, j in body], "white")
    poly(body, dark, stroke=rim, weight=2)
    poly([(i * 0.976, j * 0.905) for i, j in body], color)
    # The shoulder, roof panel, glazing and pillars follow the vehicle axes.
    line([(-0.89, -0.73), (-0.69, -0.86), (0.67, -0.86), (0.88, -0.72)], gleam, 2)
    line([(-0.87, 0.75), (-0.65, 0.86), (0.67, 0.86), (0.89, 0.69)], rim, 2)
    rear = -0.83 if not ego and length / width < 2.16 else -0.72
    if not ego and length >= 7.5:
        poly([(-0.985, -0.96), (0.56, -0.96), (0.56, 0.96), (-0.985, 0.96)], light, stroke=rim, weight=2)
        for u in (-0.84, -0.65, -0.46, -0.27, -0.08, 0.11, 0.30, 0.49):
            line([(u, -0.85), (u, 0.85)], color, 2)
        poly([(0.75, -0.82), (0.87, -0.76), (0.87, 0.76), (0.75, 0.82)], glass)
    else:
        cabin = [
            (rear, -0.56),
            (rear + 0.13, -0.77),
            (-0.28, -0.87),
            (0.2, -0.86),
            (0.49, -0.68),
            (0.54, -0.28),
            (0.54, 0.28),
            (0.49, 0.68),
            (0.2, 0.86),
            (-0.28, 0.87),
            (rear + 0.13, 0.77),
            (rear, 0.56),
        ]
        poly(cabin, glass)
        # Cool reflection across the upper windscreen and rear window.
        poly([(0.29, -0.64), (0.47, -0.58), (0.515, -0.23), (0.515, 0.27), (0.31, -0.09)], "#46677E")
        poly([(rear + 0.03, -0.51), (-0.46, -0.61), (-0.46, -0.16), (rear + 0.03, 0.25)], "#405E74")
        poly(
            [
                (-0.45, -0.56),
                (-0.37, -0.7),
                (0.17, -0.69),
                (0.26, -0.57),
                (0.29, -0.23),
                (0.29, 0.23),
                (0.26, 0.57),
                (0.17, 0.69),
                (-0.37, 0.7),
                (-0.45, 0.56),
            ],
            color,
        )
        poly([(-0.409, -0.5), (-0.31, -0.61), (0.19, -0.58), (0.23, -0.29), (-0.395, 0.35)], light)
        line([(-0.36, -0.61), (0.18, -0.61), (0.23, -0.46)], gleam, 2)
        line([(-0.41, 0.54), (0.21, 0.56)], dark, 2)
        for t in (-1, 1):
            line([(-0.14, t * 0.7), (-0.15, t * 0.91)], dark, 2)
            line([(0.25, t * 0.69), (0.37, t * 0.86)], color, 2)
            line([(0.54, t * 0.59), (0.81, t * 0.46)], light, 2)
            poly(
                [(0.22, t * 0.91), (0.26, t * 1.083), (0.35, t * 1.07), (0.327, t * 0.89)], color, stroke=rim
            )
        poly([(0.54, -0.47), (0.85, -0.35), (0.87, 0.26), (0.61, -0.1)], light)
    for t in (-1, 1):
        poly([(0.72, 0.8 * t), (0.91, 0.5 * t), (0.93, 0.66 * t), (0.87, 0.8 * t)], "#F4FDFF")
        line([(-0.947, t * 0.37), (-0.93, t * 0.70), (-0.84, t * 0.82)], "#FF5248", 3)
    line([(0.96, -0.34), (0.97, 0), (0.96, 0.34)], rim, 2)
    line([(-0.961, -0.19), (-0.961, 0.19)], "#D4DEE4", 2)


def scene_panel(background, offsets, centers, track, tick, size, ppm):
    width, height = size
    half = np.array(size) * SCALE // 2
    offset = offsets[tick]
    frame = background.crop((*tuple(offset - half), *tuple(offset + half)))
    draw = ImageDraw.Draw(frame)
    center = centers[tick]
    xy = (track[max(0, tick - 25) : tick + 1, :, :2] - center) * np.array([1, -1]) * ppm * SCALE + half
    for slot in reversed(range(track.shape[1])):
        if not np.isfinite(xy[-1, slot]).all():
            continue
        history = xy[:, slot]
        history = history[np.isfinite(history).all(1)]
        if len(history) > 1:
            draw.line(
                [tuple(point) for point in history],
                fill=EGO if slot == 0 else "#8497A5",
                width=6 if slot == 0 else 2,
            )
    for slot in reversed(range(track.shape[1])):
        state = track[tick, slot]
        if np.isfinite(state[0]) and (np.abs(xy[-1, slot] - half) < half + state[3] * ppm * SCALE).all():
            vehicle(draw, xy[-1, slot], state, ppm * SCALE, slot == 0)
    return frame.resize((width, height), Image.Resampling.LANCZOS)


def replay(job, *, output_root=FIG):
    domain, planner, path, uid, metadata = job
    tracks = read_states(domain, path, uid, metadata)
    straight = domain == "highD"
    graph = None if straight else road_graph(domain, metadata)
    n = len(tracks)
    width = 1460 if n == 3 else 1280
    w = width - 52 if straight else (width - 52 - (n - 1) * 20) // n
    h = 216 if straight else 450
    height = 728 if straight else 673
    ppm = w / (87 if straight else 54 if domain == "exiD" else 42 if domain == "rounD" else 36)
    colors = [BLUE, ORANGE] if n == 2 else [BLUE, GRAY, ORANGE]
    names = ["Base", "Tail-repaired"] if n == 2 else ["Base", "Natural-keep-only", "Tail-repaired"]
    witness = path.stem.startswith("challenge_")
    crash_flag = straight and (planner == "carl" or witness)
    if witness:
        names[1] = "Verified response    /    Same initial state and random stream"
    elif straight:
        group = {
            "carl_guided_tail": "Basic search",
            "carl_adaptive_expanded_tail": "Full-budget adaptive search",
            "carl_adaptive_matched_tail": "Equal-cost adaptive search",
            "recent": "Equal-cost adaptive search",
        }[tracks[1][0]]
        names[1] = f"Repaired + brake retention    /    {group}"
    if path.stem == "frames":
        names = ["Base", "Verified correction"]
    last = max(len(a) for _, a in tracks) - 1
    label = "Development challenge" if witness else PANELS[path.stem.split("_")[0]]
    canvas = Image.new("RGB", (width, height), "white")
    pen = ImageDraw.Draw(canvas)
    pen.text((26, 13), f"{domain}    /    {TITLES[planner]}    /    {label}", font=font(29, True), fill=INK)
    pen.text(
        (width - 201, 24),
        "ID  " + (uid[-10:] if ":" in uid else uid[:10]),
        font=font(19),
        fill=MUTED,
        anchor="rt",
    )
    pen.line((26, 59, width - 26, 59), fill="#D8E2EA", width=2)
    blocks = []
    for i, ((_, track), name, color) in enumerate(zip(tracks, names, colors, strict=True)):
        origin = (26, 122 + i * (h + 64)) if straight else (26 + i * (w + 20), 122)
        x, y = origin
        pen.rectangle((x, y - 39, x + 5, y - 14), fill=color)
        pen.text((x + 14, y - 42), name, fill=color, font=font(23, True))
        positions = track[:, 0, :2].copy()
        if straight:
            positions[:, 1] = 0
        ground = basemap(graph, positions, (w, h), ppm)
        blocks.append(
            (
                ground,
                track,
                origin,
                np.r_[0, np.cumsum(np.linalg.norm(np.diff(track[:, 0, :2], axis=0), axis=1))],
            )
        )
    bottom = height - 66
    length = 10 if straight else 5
    pen.line((28, bottom, 28 + length * ppm, bottom), fill=INK, width=3)
    for x in (28, 28 + length * ppm):
        pen.line((x, bottom - 5, x, bottom + 5), fill=INK, width=2)
    pen.text((40 + length * ppm, bottom), f"{length} m", fill=INK, font=font(18), anchor="lm")
    x = 255 if straight else 165
    for name, color in (
        [("Ego + extent", EGO)]
        + ([("NPC", NPC)] if straight else [("Reference NPC", NPC), ("Autonomous NPC", TEAL)])
        + [("Crash flag or departure" if crash_flag else "Contact or departure", RED)]
    ):
        pen.rectangle(
            (x, bottom - 7, x + 23, bottom + 7), fill=color if color != RED else None, outline=color, width=2
        )
        pen.text((x + 32, bottom), name, fill=INK, font=font(18), anchor="lm")
        x += 52 + int(pen.textlength(name, font=font(18)))
    pen.text(
        (width - 26, bottom),
        "1 s trails    /    Ego-centred views    /    25 Hz",
        fill=MUTED,
        font=font(18),
        anchor="rm",
    )
    frames = []
    for tick in range(last + 1):
        picture = canvas.copy()
        pen = ImageDraw.Draw(picture)
        pen.text((width - 26, 12), f"{tick * INTERVAL:.2f} s", fill=INK, font=font(30, True), anchor="rt")
        for ground, track, (x, y), distance in blocks:
            t = min(tick, len(track) - 1)
            picture.paste(scene_panel(*ground, track, t, (w, h), ppm), (x, y))
            speed = track[t, 0, 5]
            contact, offroad = track[: t + 1, 0, 7:].any(0)
            flags = []
            if contact:
                flags.append("Crash flag" if crash_flag else "Contact")
            if offroad:
                flags.append("Off road")
            status = " + ".join(flags)
            if t == len(track) - 1:
                status = (status or "End") + f"  {t * INTERVAL:.2f} s"
            text = f"{speed:.1f} m/s    ·    {distance[t]:.1f} m"
            pen.text((x + w, y - 40), text, fill=INK, font=font(19), anchor="ra")
            if status:
                wide = pen.textlength(status, font=font(18, True)) + 20
                pen.rectangle((x + 9, y + 9, x + 9 + wide, y + 40), fill=RED if contact or offroad else INK)
                pen.text((x + 19, y + 24), status, font=font(18, True), fill="white", anchor="lm")
        end = width - 26
        pen.line((26, height - 27, end, height - 27), fill="#D3DEE6", width=4)
        point = 26 + (end - 26) * tick / last
        pen.line((26, height - 27, point, height - 27), fill=INK, width=4)
        pen.ellipse((point - 5, height - 32, point + 5, height - 22), fill=INK)
        frames.append(
            picture.quantize(colors=192, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        )
    folder = output_root / domain / planner / ("challenge" if witness else "paired_review")
    folder.mkdir(exist_ok=True, parents=True)
    out = folder / (("verified_response" if path.stem == "frames" else path.stem) + ".gif")
    pending = out.with_suffix(".pending")
    frames[0].save(
        pending,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[40] * last + [840],
        optimize=False,
        disposal=1,
    )
    with Image.open(pending) as check:
        if check.n_frames != len(frames):
            raise ValueError("Missing rendered ticks")
        for t in range(check.n_frames):
            check.seek(t)
            check.load()
            if check.info["duration"] != (40 if t < last else 840):
                raise ValueError("Timing drift")
    pending.replace(out)
    return {
        "dataset": domain,
        "ads": planner,
        "instance_id": uid,
        "arms": ";".join(k for k, _ in tracks),
        "frames": len(frames),
        "seconds": last * INTERVAL,
        "csv": str(path.relative_to(PROJECT_ROOT)),
        "gif": str(out.relative_to(PROJECT_ROOT)),
        "csv_sha256": sha256(path),
        "gif_sha256": sha256(out),
    }


def main():
    cases = list(jobs())
    with ProcessPoolExecutor(max_workers=8) as pool:
        table = pd.DataFrame(pool.map(replay, cases))
    if not table.gif.is_unique or not table.csv.is_unique:
        raise ValueError("Duplicate playback paths")
    table.to_csv(ADS / "dataset_comparison/paired_replays.csv", index=False)
    print(table.groupby("dataset").frames.agg(["size", "sum"]))


if __name__ == "__main__":
    main()
