"""Independent, recording-balanced Train fits. Continuations are offline labels only."""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional

from ads.common.new_ads_admission import world_assets
from hierarchical_world_model.comparison import conformal_train as source
from hierarchical_world_model.comparison import working_points as points
from hierarchical_world_model.exid_ind import curved_evaluation as evaluation
from hierarchical_world_model.exid_ind import curved_world as curved
from hierarchical_world_model.src import style_encoder as style
from hierarchical_world_model.src.scene_geometry import SceneGeometry
from hierarchical_world_model.src.stochastic_drivers.lane_trajectory import (
    LearnedLaneTrajectory,
    frenet_feedback,
)
from hierarchical_world_model.src.style_autonomous import ring_delay
from process_dataset.shared.recording_split import SEED

EPOCHS = 20
WINDOW_CAP = 48000


@lru_cache(None)
def posted_limit(record):
    path = source.high.ROOT / "process_dataset/highD/config.yaml"
    folder = source.high.resolve_data_path(
        source.high.load_config(path)["paths"]["raw_dir"], path
    )
    with (folder / f"{record:02d}_recordingMeta.csv").open() as stream:
        return max(0.0, float(next(csv.DictReader(stream))["speedLimit"]))


def domains(value):
    selected = value.split(',')
    if len(set(selected)) != len(selected) or not set(selected) <= set(source.ALL_DOMAINS):
        raise argparse.ArgumentTypeError('Expected unique names from ' + ','.join(source.ALL_DOMAINS))
    return selected


def ring_case(row, graph):
    scene, state, coords = source.observation(row, graph)
    section = np.s_[:len(scene.paths), source.HISTORY:source.HISTORY + source.N]
    log = state[section].astype(float)
    log[..., 3] = np.hypot(log[..., 3], log[..., 4])
    log[..., 4:] = coords[section][..., :2]
    valid = source.observed_frames(row)[section].astype(bool)
    return log.transpose(1, 0, 2), valid.T, scene.size, scene


def proposal(scene, slot, states, valid, domain='exiD'):
    if domain == 'rounD':
        return ring_delay(scene, slot, states, valid)
    others = np.flatnonzero(valid & (np.arange(len(valid)) != slot))
    return curved.gap_proposal(
        domain,
        scene.graph,
        scene.paths[slot],
        states[slot],
        scene.size[slot],
        [scene.paths[index] for index in others],
        states[others],
        distance_cap=72.0,
    )


def windows(domain, records):
    train = source.partition(domain)["train"]
    assert set(records) <= set(train)
    quota = WINDOW_CAP // len(train)
    if domain == "highD":
        config = points.b.load_yaml(
            points.b.PROJECT_ROOT / "hierarchical_world_model/config.yaml"
        )
        data = points.bridge.prepare_experiment_data(config, points.bridge.ROOT)
        arrays = data.bundle.arrays
        groups = np.array(
            [int(key.split("_")[1]) for key in arrays["sequence_id"][data.train_rows]]
        )
        assert set(groups) <= set(train)
    elif domain == 'rounD':
        graph = source.RoundaboutRoadGraph()
        rows = source.read_events().query("split=='train'").reset_index(drop=True)
        rows['slot_index'] = rows.index
    else:
        observations = source.observations(domain)
        assets = world_assets(observations)
        rows = observations.windows.query("split=='train' and slot_index>=0")
    for record in records:
        seen = set()
        rng = np.random.default_rng([SEED, record])
        straight = domain == "highD"
        indices = (
            data.train_rows[groups == record]
            if straight
            else rows.loc[rows.recording_id == record, "slot_index"].unique()
        )
        for index in rng.permutation(indices):
            if straight:
                scene = None
                log = points.control.straight(arrays["agent_states"][index, 24:174])
                valid = arrays["agent_valid"][index, 24:174]
                size = arrays["vehicle_dimensions"][index]
                geometry = SceneGeometry.from_map_polylines(
                    arrays["map_polylines"][index], arrays["map_polyline_valid"][index]
                )
            elif domain == 'rounD':
                log, valid, size, scene = ring_case(rows.iloc[index], graph)
            else:
                scene, raw, _ = observations.scene(record, index)
                log = evaluation.measured_replay(scene, raw)
                valid, size = curved.occupancy_mask(scene), scene.size
            for slot in rng.permutation(np.flatnonzero(valid.all(0))):
                key = (
                    record,
                    log[:, slot, 3].astype("f4").tobytes(),
                    log[:, slot, 2].astype("f4").tobytes(),
                )
                if key in seen:
                    continue
                seen.add(key)
                if straight:
                    changing = abs(log[149, slot, 1] - log[49, slot, 1]) > 1.5
                    target_lane = geometry.nearest_lane(
                        log[149 if changing else 49, slot, :2]
                    )
                    center = geometry.center_y(target_lane)
                    low_safe = geometry.lateral_bounds[0] + size[slot, 1] / 2 - center
                    high_safe = geometry.lateral_bounds[1] - size[slot, 1] / 2 - center
                    limit = posted_limit(record)
                elif domain == 'rounD':
                    limit, center = 13.89, 0.0
                    safe = max(0., 1.75 - size[slot, 1] / 2)
                    low_safe, high_safe = -safe, safe
                else:
                    center = 0.0
                    path = scene.paths[slot]
                    progress = path.to_frenet(log[49, slot, :3])[0]
                    lane = scene.graph.lanes[int(path.lane(progress))]
                    width = lane.polygon.area / lane.path.s[-1]
                    safe = max(0.0, (width - size[slot, 1]) / 2)
                    low_safe, high_safe = -safe, safe
                    limit = style.local_limit(
                        scene, slot, log[49, slot], assets.speed_limit
                    )
                yield record, example(
                    log,
                    valid,
                    size,
                    scene,
                    slot,
                    limit,
                    center,
                    low_safe,
                    high_safe,
                    domain,
                )
                if len(seen) >= quota:
                    break
            if len(seen) >= quota:
                break


def example(log, valid, size, scene, slot, limit, center, low_safe, high_safe, domain='exiD'):
    path = None if scene is None else scene.paths[slot]
    heavy = size[slot, 0] > 7 if scene is None or domain == 'rounD' else scene.classes[slot] != 0
    conflict = (
        None
        if scene is None
        else lambda states, mask: proposal(scene, slot, states, mask, domain)[1]
    )
    inputs = style.prefix(log, valid, size, slot, 49, heavy, limit, path, conflict)
    ticks = np.arange(49, 150, 5)
    own = log[ticks, slot]
    coordinates = own[:, :2] if path is None else path.to_frenet(own[:, :3])[:, :2]
    progress, lateral = (coordinates - coordinates[0]).T
    labels = []
    for index, tick in enumerate(ticks[:-1]):
        states, mask = log[tick], valid[tick]
        row, curvature, _, leader = style.observe(states, mask, size, slot, path)
        gap = 1 / row[6] if leader >= 0 else 1e4
        speed = states[leader, 3] if leader >= 0 else 0.0
        if path is None:
            distance, side = (states[:, :2] - states[slot, :2]).T
            candidates = (
                mask & (abs(side) > 1.8) & (abs(side) < 5.4) & (abs(distance) < 35)
            )
            direction = np.sign(
                side[np.where(candidates, abs(distance), np.inf).argmin()]
            )
            same = candidates & (side * direction > 0)
            front = np.where(same & (distance > 0), distance, 1e4).argmin()
            rear = np.where(same & (distance < 0), -distance, 1e4).argmin()
            target = (
                max(0.1, distance[front] - (size[front, 0] + size[slot, 0]) / 2)
                if (same & (distance > 0)).any()
                else 1e4
            )
            cost = (
                max(0.1, -distance[rear] - (size[rear, 0] + size[slot, 0]) / 2)
                if (same & (distance < 0)).any()
                else 1e4
            )
            decision = (lateral[min(index + 10, 20)] - lateral[index]) * direction > 1.5
            interaction = [
                same.any(),
                decision,
                target,
                states[front, 3],
                cost,
                states[rear, 3],
            ]
        else:
            distance, delay = proposal(scene, slot, states, mask, domain)
            interaction = [
                distance <= progress[-1] - progress[index] + 10,
                progress[-1] - progress[index] >= distance,
                min(delay, 10),
                0,
                0,
                0,
            ]
        speed_self = own[index, 3]
        error = coordinates[index, 1] - center
        yaw = 0.0
        if path is not None:
            state = own[index]
            vehicle = SimpleNamespace(
                position=state[:2], heading=state[2], LENGTH=size[slot, 0]
            )
            target_pose = path.from_frenet(
                coordinates[index, 0] + max(2.2, speed_self * 0.34),
                np.clip(0.65 * error, -0.8, 0.8),
            )
            rear_target = target_pose[:2] - vehicle.LENGTH / 2 * curved.tangent(
                target_pose[2]
            )
            steer = curved.steer_for_target(
                vehicle, rear_target, curved.Control().steering_limit
            )
            yaw = (
                2 * speed_self * np.sin(np.arctan(0.5 * np.tan(steer))) / vehicle.LENGTH
            )
        labels.append(
            [
                progress[index] + gap,
                speed,
                curvature,
                progress[index + 1],
                own[index + 1, 3],
                lateral[index + 1],
                *interaction,
                error,
                low_safe,
                high_safe,
                yaw,
                speed_self,
                row[1],
                row[6],
                row[8],
                coordinates[index + 1, 1] - center,
            ]
        )
    return *inputs, np.float32(labels)


def residual_loss(domain, theta, labels, lane):
    speed, drift, inverse, closing = labels[..., 16:20].unbind(-1)
    error, low_safe, high_safe, yaw = labels[..., 12:16].unbind(-1)
    gap = torch.where(inverse > 0, inverse.clamp_min(1e-6).reciprocal(), 1e4)
    params = theta[:, None, :].expand(-1, labels.shape[1], -1)
    acceleration = (
        style.idm.torch_idm(
            gap.reshape(-1),
            speed.reshape(-1),
            (speed - closing).reshape(-1),
            params[..., :5].reshape(-1, 5),
        )
        .reshape_as(speed)
        .clamp(-6, 4)
    )
    dt = 5 * curved.DT
    vx = (speed.square() - drift.square()).clamp_min(0).sqrt()
    if domain == "highD":
        zero = torch.zeros_like(speed)
        state = torch.stack(
            (
                zero,
                error,
                vx,
                drift,
                torch.diff(vx, prepend=vx[:, :1]) / dt,
                torch.diff(drift, prepend=drift[:, :1]) / dt,
            ),
            -1,
        )
        yaw = frenet_feedback(
            state,
            zero,
            zero,
            zero,
            frequency=lane.frequency,
            acceleration_limit=lane.acceleration_limit,
            jerk_limit=lane.jerk_limit,
        )
    features = torch.stack(
        (speed, drift, inverse, closing, error, acceleration, yaw), -1
    )
    return params, features, low_safe, high_safe


def residual_objective(model, params, features, low_safe, high_safe, labels):
    delta = model(torch.cat((params, features), -1))
    speed, drift, _, _, error, acceleration, yaw = features.unbind(-1)
    dt = 5 * curved.DT
    predicted_speed = (speed + dt * (acceleration + delta[..., 0])).clamp_min(0)
    offset = error + dt * drift + 0.5 * dt**2 * speed * (yaw + delta[..., 1])
    tracking = functional.huber_loss(offset, labels[..., 20]) + functional.huber_loss(
        predicted_speed, labels[..., 4]
    )
    boundary = (
        20.0
        * (
            functional.relu(offset - high_safe).square()
            + functional.relu(low_safe - offset).square()
        ).mean()
    )
    braking = functional.relu(delta[..., 0]) * (acceleration < -1.0).float()
    return (
        tracking
        + boundary
        + 5.0 * braking.square().mean()
        + 0.10 * (delta.square().mean() + delta.diff(dim=1).square().mean())
    )


def rollout(domain, theta, history, labels):
    speed = history[:, -1, 0].clamp_min(0)
    position = torch.zeros_like(speed)
    loss = likelihood = 0.0
    fraction = theta[:, 5] * (2 / np.pi)
    for step in labels.transpose(0, 1):
        (
            leader,
            rival,
            curvature,
            truth,
            velocity,
            side,
            mask,
            decision,
            target,
            front,
            cost,
            rear,
        ) = step[:, :12].unbind(1)
        gap = (leader - position).clamp_min(0.1)
        acceleration = style.idm.torch_idm(gap, speed, rival, theta[:, :5]).clamp(-6, 4)
        cap = (3 / curvature.clamp_min(0.0001)).sqrt()
        acceleration = torch.minimum(acceleration, 1.5 * (cap - speed)).clamp_min(-6)
        if domain == "highD":
            benefit = (
                style.idm.torch_idm(target, speed, front, theta[:, :5]).clamp(-6, 4)
                - acceleration
            )
            burden = style.idm.torch_idm(cost, rear, speed, theta[:, :5]).clamp(
                -6, 4
            ) - style.idm.torch_idm(cost * 0 + 1e4, rear, speed, theta[:, :5])
            politeness, bias = style.social(domain, fraction, curvature)
            logits = (benefit + politeness * burden + bias - 0.6) / 0.35
        else:
            _, accepted = style.social(domain, fraction, curvature)
            logits = (target - accepted) / 0.35
        likelihood = (
            likelihood
            + (
                mask
                * functional.binary_cross_entropy_with_logits(
                    logits, decision, reduction="none"
                )
            ).sum()
        )
        position = position + 0.2 * speed + 0.02 * acceleration
        speed = (speed + 0.2 * acceleration).clamp_min(0)
        loss = (
            loss
            + functional.huber_loss(position, truth)
            + functional.huber_loss(speed, velocity)
        )
    return loss / 20, likelihood / labels[:, :, 6].sum().clamp_min(1)


def extract(task):
    return list(windows(*task))


def jitter(inputs):
    inputs = inputs.clone()
    valid = inputs[..., 4:5] > 0.5
    velocity = inputs[..., :2]
    velocity.add_(0.08 * torch.randn_like(velocity) * valid)
    acceleration = inputs[..., 2:4].zero_()
    for lag in (1, 2):
        mask = valid[:, lag:] & valid[:, :-lag]
        diff = (velocity[:, lag:] - velocity[:, :-lag]) * (5.0 / lag)
        acceleration[:, lag:] = torch.where(mask, diff, acceleration[:, lag:])
    return inputs


def fit(domain, style_only=False):
    start = time.monotonic()
    torch.manual_seed(SEED)
    records = source.partition(domain)["train"]
    counts = dict.fromkeys(records, 0)
    samples = []
    if domain == "highD":
        blocks = [extract((domain, records))]
    else:
        with ProcessPoolExecutor(max_workers=14) as pool:
            blocks = list(pool.map(extract, [(domain, [record]) for record in records]))
    for block in blocks:
        for record, sample in block:
            samples.append(sample)
            counts[record] += 1
    assert 5000 <= len(samples) <= WINDOW_CAP
    assert min(counts.values()) > 0
    history, context, gates, labels = map(np.stack, zip(*samples))
    spread = []
    for vehicle in (0, 1):
        rows = history[context[:, 0] == vehicle, -1]
        variability = np.std(rows[:, 0]) / max(1, np.mean(rows[:, 0]))
        following = rows[rows[:, 5] > 0, 7]
        follow = np.log(following.clip(0.1)).std()
        acceleration = np.log(0.35 + abs(rows[:, 2])).std()
        spread.append(
            [
                variability,
                follow,
                follow,
                acceleration,
                acceleration,
                0.5 + rows[:, 10].std(),
            ]
        )
    mean, sigma = style.prior(domain, np.clip(spread, 0.08, 1.2))
    assert np.isfinite(sigma).all()
    encoder = style.Encoder(domain, mean, sigma).cuda()
    tensors = [
        torch.tensor(array, device="cuda")
        for array in (history, context, gates, labels)
    ]
    folder = style.ROOT / domain / "style_takeover"
    folder.mkdir(exist_ok=True)
    extraction = time.monotonic() - start
    stages = [('style', encoder)]
    if not style_only:
        stages.append(('residual', style.Residual().cuda()))
    for name, model in stages:
        start = time.monotonic()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        lane = LearnedLaneTrajectory() if domain == "highD" else None
        losses = []
        for _ in range(EPOCHS):
            totals = []
            for indices in torch.randperm(len(samples), device="cuda").split(512):
                inputs, static, evidence, targets = [
                    tensor[indices] for tensor in tensors
                ]
                vehicle = static[:, 0].long()
                if name == "style":
                    inputs = jitter(inputs)
                mu, sd = encoder(inputs, static, evidence)
                if name == "style":
                    ratio = sd / encoder.sd0[vehicle]
                    kl = (
                        0.5
                        * (
                            ratio.square()
                            + (
                                (mu - encoder.mu0[vehicle]) / encoder.sd0[vehicle]
                            ).square()
                            - 1
                            - 2 * ratio.log()
                        )
                        .sum(1)
                        .mean()
                    )
                    theta = encoder.decode(mu, sd, vehicle, torch.randn_like(mu))
                    motion, bce = rollout(domain, theta, inputs, targets)
                    loss = motion + bce + 0.05 * kl
                else:
                    theta = encoder.decode(mu, sd, vehicle).detach()
                    loss = residual_objective(
                        model, *residual_loss(domain, theta, targets, lane), targets
                    )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 5, error_if_nonfinite=True
                )
                optimizer.step()
                totals.append(loss.detach())
            scheduler.step()
            losses.append(torch.stack(totals).mean().item())
        stats = dict(
            train=records,
            counts=counts,
            windows=len(samples),
            seed=SEED,
            epochs=EPOCHS,
            losses=losses,
            parameters=sum(param.numel() for param in model.parameters()),
            prior_mean=mean.tolist(),
            prior_sigma=sigma.tolist(),
            seconds=time.monotonic() - start,
            extraction_seconds=extraction,
            interaction_steps=int(labels[:, :, 6].sum()),
            device=torch.cuda.get_device_name(),
        )
        torch.save(
            model.state_dict(),
            folder / ("style_encoder.pt" if name == "style" else "residual_policy.pt"),
        )
        (folder / f"{name}_training.json").write_text(
            json.dumps(stats, indent=2, allow_nan=False)
        )
        print(domain, name, losses, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--domains', type=domains, default=','.join(source.DOMAINS))
    parser.add_argument('--style-only', action='store_true')
    args = parser.parse_args()
    for dataset in args.domains:
        if (style.ROOT / dataset / 'style_takeover/style_encoder.pt').exists():
            raise FileExistsError(dataset)
        fit(dataset, args.style_only)
