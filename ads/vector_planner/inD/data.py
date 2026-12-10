"""Build the inD VectorPlanner training view from frozen non-tail Train recordings."""

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
import pandas as pd
import shapely

from ads.common.cross_domain_admission import read
from ads.common.cross_domain_gate_a import native_history
from ads.common.new_ads_adaptation_data import actor_slots, local_poses, recorded_world
from ads.vector_planner.inD.model import inputs, observe
from hierarchical_world_model.exid_ind.curved_world import tangent
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.exid_ind.curved_slots import FRAMES
from process_dataset.shared.geometry import corners, wrap
from process_dataset.shared.recording_split import sha256
from tools.dataset_paths import ads_directory, world_directory

RUN = ads_directory("inD", "vector_planner")
WORLD = world_directory("inD")
COHORTS = RUN / "cohorts"
PRIOR = RUN / "search/prior_exclusions"
TRAIN = COHORTS / "train_cohort.json"
VAL = COHORTS / "val_cohort.json"
ANCHORS = (0, 15, 30, 45, 60, 75)


def curb_labels(scene, poses, anchor):
    """Local supporting normal of the nearest actual drivable boundary at each observed corner."""
    vertices = corners(poses, scene.size[0])
    points = shapely.points(vertices)
    geometry = scene.graph.drivable
    lines = shapely.shortest_line(geometry.boundary, points)
    nearest = shapely.get_coordinates(shapely.get_point(lines, 0)).reshape(vertices.shape)
    delta = vertices - nearest
    norm = np.linalg.norm(delta, axis=-1)
    inside = shapely.covers(geometry, points)
    inward = delta * np.where(inside, 1., -1.)[..., None] / np.maximum(norm[..., None], 1e-6)
    rotation = np.column_stack((tangent(anchor[2]), tangent(anchor[2] + np.pi / 2)))
    return ((nearest - anchor[:2]) @ rotation).astype(np.float32), (inward @ rotation).astype(np.float32), (
        norm * np.where(inside, 1., -1.)).astype(np.float32)


def train_roster(obs):
    selected = read(TRAIN)["selected"]
    rows = obs.windows.query("split == 'train'")
    tails = {key: np.asarray(group.frame) for key, group in rows.loc[rows["tail"]].groupby(["recording_id", "ego_id"])}
    aligned = rows.loc[rows.slot_index.ge(0)].set_index(["recording_id", "slot_index"], verify_integrity=True)
    val_ids = {row["recording_id"] for row in read(VAL)["selected"]}
    if len(selected) != 2600 or len({row["instance_id"] for row in selected}) != len(selected):
        raise ValueError("The frozen Train roster must contain 2,600 unique windows")
    for row in selected:
        record, ego, frame = (row[k] for k in ("recording_id", "ego_id", "frame"))
        original = aligned.loc[record, row["slot_index"]]
        nearby_tails = tails.get((record, ego), np.empty(0))
        # Exclude both pose labels and the preceding two seconds of ego history
        # where these would overlap a known same-ego tail window.
        overlap = np.any((nearby_tails <= frame + FRAMES - 1) & (nearby_tails + FRAMES - 1 >= frame - 50))
        if (record in val_ids or original.ego_id != ego or original.frame != frame or original["tail"]
                or obs.split["recordings"][str(record)]["split"] != "train"):
            raise ValueError(f"Invalid Train window {row['instance_id']}")
        if not overlap:
            yield row


def example(world, history, frame):
    world.frame = frame
    sample = observe(world, history)
    offset, heading = sample["offset"], sample["heading"]
    anchor = np.r_[sample["position"] - offset * tangent(heading), heading]
    times = frame + 2.5 * np.arange(1, 81)
    a = np.floor(times).astype(int).clip(max=FRAMES - 1)
    b = np.ceil(times).astype(int).clip(max=FRAMES - 1)
    valid = (times <= FRAMES - 1) & world.present[a, 0] & world.present[b, 0]
    pose = world.trace[a, 0, :3].copy()
    delta = world.trace[b, 0, :3] - pose
    delta[:, 2] = wrap(delta[:, 2])
    pose += (times - np.floor(times))[:, None] * delta
    curb, normal, distance = curb_labels(world.scene, pose[:30], anchor)
    pose[:, :2] -= offset * tangent(pose[:, 2])
    return {**inputs(sample), "target": local_poses(pose, anchor).astype(np.float32), "valid": valid,
            "curb": curb, "normal": normal, "clearance": distance,
            "observed_commands": world.trace[frame + 1:frame + 6, 0, 4:6].astype(np.float32)}


def prepare_recording(rows, folder):
    obs = Observations("inD", WORLD)
    record = rows[0]["recording_id"]
    if obs.split["recordings"][str(record)]["split"] != "train":
        raise ValueError("Only Train observations may enter the training cache")
    block = folder / f"{record:02d}.npz"
    index = folder / f"{record:02d}.csv"
    expected = [(row["instance_id"], frame) for row in rows for frame in ANCHORS]
    if block.is_file() and index.is_file():
        table = pd.read_csv(index)
        if list(zip(table.instance_id, table.anchor)) != expected:
            raise ValueError(f"Cached training identities differ in recording {record}")
        return table.to_dict("records")
    actors_by_slot = actor_slots(WORLD, record)
    roster, examples = [], []
    for row in rows:
        slot = row["slot_index"]
        scene, raw, _ = obs.scene(record, slot)
        world = recorded_world(scene, raw)
        history = native_history("inD", record, row["frame"], actors_by_slot[slot, :len(scene.size)])
        for frame in ANCHORS:
            roster.append({**{key: row[key] for key in ("recording_id", "ego_id", "task", "instance_id", "site_id", "frame")},
                           "anchor": frame, "block": block.name, "index": len(examples)})
            examples.append(example(world, history, frame))
    part = block.with_suffix(".part.npz")
    np.savez(part, **{key: np.stack([row[key] for row in examples]) for key in examples[0]})
    part.replace(block)
    part = index.with_suffix(".part")
    pd.DataFrame(roster).to_csv(part, index=False)
    part.replace(index)
    print(f"VectorPlanner Train recording {record:02d}: {len(examples)} anchors", flush=True)
    return roster


def prepare(obs, folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    rows = list(train_roster(obs))
    groups = [[row for row in rows if row["recording_id"] == record]
              for record in sorted({row["recording_id"] for row in rows})]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(prepare_recording, groups, repeat(folder)) for row in batch]
    table = pd.DataFrame(rows)
    blocks = table.block.unique()
    parts = []
    for block in blocks:
        with np.load(folder / block, allow_pickle=False) as archive:
            parts.append(dict(archive))
    arrays = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    if len(next(iter(arrays.values()))) != len(table) or table.duplicated(["instance_id", "anchor"]).any():
        raise ValueError("The filled training cache does not bind one-to-one to the cohort")
    return table, arrays, {block: sha256(folder / block) for block in blocks}
