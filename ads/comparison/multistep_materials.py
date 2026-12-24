"""从已封存交还轨迹 (.npz) 现场构造三处非直道原生多步损失所需的全部张量并校验动力学。"""

import numpy as np
import torch
from torch.nn import functional as F

from ads.carl.exiD import handback as exid_native
from ads.carl.exiD import highway_training as exid_train
from ads.carl.exiD.highway_materials import reached
from ads.common import handback_lqr
from ads.common.curved_execution_loss import advance, flow_commands
from ads.common.new_ads_adaptation_data import local_poses
from ads.common.observations import to_local
from ads.comparison.protocol import sha256
from ads.flow_planner.rounD.flow_lqr import lqr_rollout
from ads.vector_planner.inD import materials as ind_materials
from ads.vector_planner.inD import model as ind_model
from hierarchical_world_model.exid_ind.curved_world import tangent
from process_dataset.shared.geometry import wrap

EXID_POSE_ATOL = 5e-5
LQR_CMD_ATOL = 2e-4
IND_CMD_ATOL = 2e-4
IND_STATE_ATOL = 5e-5
ROUND_DT = 0.04


def exid_multistep_material(item, path, row, adapter, assets):
    """构造连续两步 10 Hz 决策与 5 步 25 Hz 运动学后继姿态（用于 aligned()）。"""
    _, scene, _, past = item
    assert row["trace_sha256"] == sha256(path)
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    assert row["digest"] == exid_native.digest(data)

    trace, present = data["trace"], data["present"]
    actions = data["actions"]
    world = reached(scene, trace, present)
    inputs = exid_native.WorldInput(world, past)
    adapter.reset(
        inputs,
        exid_native.PolicyRandomContext("carl", exid_train.SEED, "training", row["instance_id"]),
    )
    observations = []
    for i, action in enumerate(actions):
        world.frame = exid_native.FRAMES[i]
        features, _ = adapter.encode(inputs.build(history=adapter.history))
        observations.append(features)
        adapter.action = action.astype(np.float32)

    start = int(row["start"])
    end = start + int(row["count"]) if row["arm"] != "full" else len(actions)
    if row["arm"] != "full":
        assert end < len(actions) and exid_native.FRAMES[end] == int(row["returned"])

    examples = []
    corrected = 0
    for i in range(start, len(actions) - 1):
        frame = exid_native.FRAMES[i]
        next_frame = exid_native.FRAMES[i + 1]
        if frame + 5 >= len(trace):
            continue
        hold = next_frame - frame
        if hold not in (2, 3):
            raise ValueError(f"exiD 非法决策步间隔 {hold} at {row['instance_id']}")
        poses = trace[frame + 1 : frame + 6, 0]
        initial_pose = trace[frame, 0]
        future = np.column_stack(
            (local_poses(poses[:, :3], initial_pose[:3]), poses[:, 3])
        ).astype(np.float32)
        entry = {
            key: np.stack([observations[i][key], observations[i + 1][key]])
            for key in exid_train.FEATURE_KEYS
        }
        entry.update(
            initial=initial_pose[3:].astype(np.float32),
            target=np.asarray([actions[i], actions[i + 1]], dtype=np.float32),
            hold=np.int64(hold),
            length=np.float32(scene.size[0, 0]),
            future=future,
        )
        examples.append(entry)
        if i < end:
            corrected += 1

    assert examples and corrected > 0, f"exiD 多步锚点为空 {row['instance_id']}"
    batch = {key: np.stack([e[key] for e in examples]) for key in examples[0]}
    for value in batch.values():
        assert np.isfinite(value).all(), f"exiD 多步张量含非有限值 {row['instance_id']}"

    recovered = exid_train.aligned(
        torch.tensor(batch["target"], dtype=torch.float32),
        torch.tensor(batch["initial"], dtype=torch.float32),
        torch.tensor(batch["hold"], dtype=torch.int64),
        torch.tensor(batch["length"], dtype=torch.float32),
        assets.control,
        assets.speed_limit,
    )
    np.testing.assert_allclose(
        recovered.numpy(), batch["future"], atol=EXID_POSE_ATOL, rtol=0.0
    )
    return batch, corrected


def exid_multistep_loss(net, pool, samples, assets):
    """复刻 exiD/highway_training.py 的 5 步 aligned() 姿态展开与动作对齐损失。"""
    selected = [(i, j) for i, j, _ in samples]
    selected.extend((i, k) for i, _, k in samples if k >= 0)
    keys = (*exid_train.FEATURE_KEYS, "initial", "target", "hold", "length", "future")
    batch = {
        key: torch.as_tensor(
            np.stack([pool[i][0][key][j] for i, j in selected]), device="cuda"
        )
        for key in keys
    }
    features = {k: batch[k].flatten(0, 1) for k in exid_train.FEATURE_KEYS}
    actions, _ = exid_train.actor(net, features)
    actions = actions.reshape(-1, 2, 2)
    scaled = (actions - batch["target"]) * actions.new_tensor([1.0, 9.0])
    command = F.smooth_l1_loss(
        scaled, torch.zeros_like(scaled), beta=0.1, reduction="none"
    ).mean((1, 2))
    traj = exid_train.aligned(
        actions,
        batch["initial"],
        batch["hold"],
        batch["length"],
        assets.control,
        assets.speed_limit,
    )
    delta = (traj - batch["future"]) * actions.new_tensor([1.0, 8.0, 15.0, 3.0])
    pose = F.smooth_l1_loss(
        delta, torch.zeros_like(delta), beta=0.1, reduction="none"
    ).mean((1, 2))
    costs = command + pose
    n = len(samples)
    return costs[:n].mean() + 0.25 * costs[n:].sum() / n


def round_multistep_material(item, row, data, assets):
    """从 rounD 封存轨迹构造 joint.causal_execution_loss 所需的完整多步张量。"""
    assert handback_lqr.digest(data) == row["digest"]
    ctx = handback_lqr.context(item[0], len(item) == 3)
    assert ctx.identity == row["policy_stream"]

    trace, commands, actions = data["trace"], data["commands"], data["actions"]
    last = len(commands)
    assert len(trace) >= last + 1
    clocks = np.arange(last + 1) * ROUND_DT
    ego = trace[: last + 1, 0]
    angles = np.unwrap(ego[:, 2])
    speeds = ego[:, 3]
    length = float(item[1].size[0, 0])
    start = int(row["start"])
    count = int(row["count"]) if row["arm"] != "full" else len(actions)
    if row["arm"] != "full":
        assert count < len(actions) and handback_lqr.FRAMES[start + count] == int(
            row["returned"]
        )

    plan_times = np.arange(1, 81, dtype=np.float64) * 0.1
    ep_idx = np.asarray([4, 9, 14])
    samples = []
    check_rows = []
    for i in range(len(actions)):
        tick = start + i
        frame = handback_lqr.FRAMES[tick]
        if frame >= last:
            break
        obs = handback_lqr.observation(item, data, frame)
        offset = float(obs["offset"])
        rear = ego[:, :2] - offset * tangent(ego[:, 2])
        heading = float(ego[frame, 2])
        origin = ego[frame, :2] - offset * tangent(heading)
        anchor = np.r_[origin, tangent(heading)]

        seconds = clocks[frame] + plan_times
        valid = seconds <= clocks[-1] + 1e-8
        xy = np.column_stack([np.interp(seconds, clocks, rear[:, c]) for c in (0, 1)])
        ahead = np.interp(seconds, clocks, angles)
        local_xy = to_local(xy, anchor)
        target = np.column_stack((local_xy, wrap(ahead - heading))).astype(np.float32)

        ep_speed = np.interp(seconds[ep_idx], clocks, speeds)
        endpoints = np.column_stack((local_xy[ep_idx], ep_speed)).astype(np.float32)
        endpoint_valid = valid[ep_idx].copy()

        cmd = np.zeros((5, 2), dtype=np.float32)
        cmd_valid = np.zeros(5, dtype=bool)
        avail = min(5, max(0, last - frame))
        if avail > 0:
            cmd[:avail] = commands[frame : frame + avail, 0]
            cmd_valid[:avail] = True

        is_corr = i < count
        is_road = bool(row["offroad"] and not row["collision"] and is_corr)
        owner = 0 if (not is_corr or is_road) else (2 if row["mode"] == "clear" else 1)
        conflict = owner == 1
        pace_supported = owner in (0, 2)
        record = {
            "instance_id": row["instance_id"],
            "frame_id": tick * 5,
            "features": obs["features"],
            "offset": offset,
            "speed": float(ego[frame, 3]),
            "steering": float(ego[frame, 5]),
            "length": length,
            "command": cmd,
            "command_valid": cmd_valid,
            "endpoints": endpoints,
            "endpoint_valid": endpoint_valid,
            "target": target,
            "valid": valid,
            "conflict": conflict,
            "pending": False,
            "pace_supported": pace_supported,
            "owner": owner,
            "road": is_road,
            "policy_stream": (ctx.seed, ctx.mode, ctx.identity),
            "context": (ctx, tick),
        }
        assert np.isfinite(target).all() and np.isfinite(endpoints).all()
        assert np.isfinite(cmd).all()
        samples.append(record)
        if cmd_valid[0]:
            check_rows.append((record, actions[i]))

    assert samples and check_rows and count > 0
    corrected = min(count, len(samples))
    poses = torch.as_tensor(
        np.stack([a for _, a in check_rows]), dtype=torch.float64
    )
    prediction = torch.cat(
        (poses[:, :, :2], poses[:, :, 2:].cos(), poses[:, :, 2:].sin()), -1
    )
    actual, _ = lqr_rollout(
        prediction,
        torch.tensor([r["speed"] for r, _ in check_rows], dtype=torch.float64),
        torch.tensor([r["steering"] for r, _ in check_rows], dtype=torch.float64),
        torch.tensor([r["length"] for r, _ in check_rows], dtype=torch.float64),
        torch.tensor([r["offset"] for r, _ in check_rows], dtype=torch.float64),
        assets.control,
    )
    np.testing.assert_allclose(
        actual[:, 0].numpy(),
        np.stack([r["command"][0] for r, _ in check_rows]),
        atol=LQR_CMD_ATOL,
        rtol=0.0,
    )
    return samples, corrected


def ind_multistep_material(item, row, data, assets):
    """从 inD 封存轨迹构造原生 repair.executed_loss 所需的 5 步/15 步多步张量。"""
    assert handback_lqr.digest(data) == row["digest"]
    ctx = handback_lqr.context(item[0], len(item) == 3)
    assert ctx.identity == row["policy_stream"]

    trace, present, commands, actions = (
        data["trace"],
        data["present"],
        data["commands"],
        data["actions"],
    )
    last = len(commands)
    start = int(row["start"])
    count = int(row["count"]) if row["arm"] != "full" else len(actions)
    if row["arm"] != "full":
        assert count < len(actions) and handback_lqr.FRAMES[start + count] == int(
            row["returned"]
        )
    return_frame = handback_lqr.FRAMES[start + count] if row["arm"] != "full" else 10**9

    valid_pairs = []
    for i in range(len(actions)):
        frame = handback_lqr.FRAMES[start + i]
        if frame + 5 <= last and present[frame : frame + 6, 0].all():
            valid_pairs.append((i, frame))
    assert valid_pairs, f"inD 无有效 5 步多步锚点 {row['instance_id']}"

    frames = [frame for _, frame in valid_pairs]
    by_frame = {frame: i for i, frame in valid_pairs}
    samples = []
    action_list = []
    corrected = 0
    is_road_case = bool(row["offroad"] and not row["collision"])
    for frame, tensor_row in ind_materials.observation_labels(
        item[1], trace, present, commands, frames
    ):
        is_corr = frame < return_frame
        owner = 0 if not is_corr else (3 if is_road_case else (2 if row["mode"] == "clear" else 1))
        entry = {
            **tensor_row,
            "owner": owner,
            "road": bool(is_road_case and is_corr),
        }
        for key in (*ind_model.FIELDS, "target", "valid", "commands", "physical"):
            assert np.isfinite(entry[key]).all(), f"inD 非有限张量 {key} {row['instance_id']}"
        samples.append(entry)
        action_list.append(actions[by_frame[frame]])
        if is_corr:
            corrected += 1

    assert samples and corrected > 0, f"inD 多步纠正锚点为空 {row['instance_id']}"
    poses = torch.as_tensor(np.stack(action_list), dtype=torch.float64)
    prediction = torch.cat(
        (poses[:, :, :2], poses[:, :, 2:].cos(), poses[:, :, 2:].sin()), -1
    )
    ego = torch.as_tensor(np.stack([s["ego"] for s in samples]), dtype=torch.float64)
    speed = ego[:, :2].norm(dim=-1)
    recovered = flow_commands(
        prediction,
        speed,
        ego[:, 4],
        ego[:, 6:8],
        ego[:, 10],
        assets.control,
        assets.speed_limit,
    )
    np.testing.assert_allclose(
        recovered[:, 0].numpy(),
        np.stack([s["commands"][0] for s in samples]),
        atol=IND_CMD_ATOL,
        rtol=0.0,
    )
    position = torch.zeros((len(samples), 2), dtype=torch.float64)
    yaw = torch.zeros_like(speed)
    states = []
    for action in torch.as_tensor(
        np.stack([s["commands"] for s in samples]), dtype=torch.float64
    ).unbind(1):
        position, yaw, speed = advance(
            position, yaw, speed, *action.unbind(-1), ego[:, 6], assets.speed_limit
        )
        states.append(torch.column_stack((position, yaw, speed)))
    np.testing.assert_allclose(
        torch.stack(states, 1).numpy(),
        np.stack([s["physical"] for s in samples]),
        atol=IND_STATE_ATOL,
        rtol=0.0,
    )
    return samples, corrected
