"""Evaluate forced handovers, trajectory continuity and posterior sensitivity."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.common.new_ads_admission import world_assets
from hierarchical_world_model.comparison import conformal_evaluation as locked
from hierarchical_world_model.comparison import style_train as train
from hierarchical_world_model.rounD import fixed_interaction_evaluation as round_data
from hierarchical_world_model.src import style_autonomous as policy
from hierarchical_world_model.src.takeover import AlwaysAutonomous
from process_dataset.shared.recording_split import SEED

points = train.points
curved = train.curved
ROOT = locked.ROOT
OUT = ROOT / "dataset_comparison/style_takeover_pilot"
TRANSFER_OUT = OUT.parent / "style_takeover"
TEST_RECORDS = {
    'highD': {4, 8, 10, 11, 17, 21, 22, 42, 49},
    'exiD': {5, 14, 16, 30, 34, 35, 40, 46, 55, 61, 72, 75, 83, 84, 92},
}
BLIND = {'rounD': {2, 5, 8, 21}, 'inD': {4, 7, 11, 19, 26, 30}}
PRIORITY = ('conflict', 'change', 'brake', 'follow', 'free')


def variants(domain):
    return policy.VARIANTS[:2] if domain in BLIND else policy.VARIANTS


class Forced(AlwaysAutonomous):
    def _admission(self, context):
        valid, score, time, peer = super()._admission(context)
        return valid & self.targets & (context.response_index == 50), score, time, peer


@lru_cache(None)
def data(domain, split):
    assert split in ("val", "test")
    records = set(train.source.partition(domain)[split])
    if domain == "highD":
        config = points.b.load_yaml(
            points.b.PROJECT_ROOT / "hierarchical_world_model/config.yaml"
        )
        # Forced handovers construct their plans directly from the observed window.
        source = points.bridge.prepare_experiment_data(config, points.bridge.ROOT)
        arrays = source.bundle.arrays
        rows = source.validation_rows if split == "val" else source.test_rows
        assert {int(key.split("_")[1]) for key in arrays["sequence_id"][rows]} == records
        return config, arrays, rows, *points.bridge.load_shared_components()
    if domain == 'rounD':
        events = train.source.read_events().query('split==@split').reset_index(drop=True)
        control, limits, *_ = round_data.configuration()
        return events, round_data.assets(control, limits)
    observations = train.source.observations(domain)
    return observations, world_assets(observations)


def case(domain, split, index):
    if domain == "highD":
        _, arrays, rows, *_ = data(domain, split)
        row = rows[index]
        return (
            policy.straight(arrays["agent_states"][row, 24:174]),
            arrays["agent_valid"][row, 24:174],
            arrays["vehicle_dimensions"][row],
            None,
        )
    observations, _ = data(domain, split)
    if domain == 'rounD':
        row = observations.iloc[index[1]]
        assert row.recording_id == index[0] and row.split == split
        return train.ring_case(row, round_data.graph())
    assert observations.split["recordings"][str(index[0])]["split"] == split
    scene, raw, _ = observations.scene(*index)
    return (
        train.evaluation.measured_replay(scene, raw),
        curved.occupancy_mask(scene),
        scene.size,
        scene,
    )


def event(log, valid, size, scene, slot, domain='exiD'):
    if not valid[:, slot].all():
        return None
    own = log[50:, slot]
    coordinates = (
        own[:, :2] if scene is None else scene.paths[slot].to_frenet(own[:, :3])[:, :2]
    )
    change = abs(coordinates[-1, 1] - coordinates[0, 1]) > 2.5
    brake = np.min(own[10:, 3] - own[:-10, 3]) < -1.2
    best = ('free', -1) if domain in BLIND else None
    for tick in range(50, 150, 5):
        states = log[tick]
        delta = states[:, :2] - states[slot, :2]
        angle = states[slot, 2]
        distance = delta[:, 0] * np.cos(angle) + delta[:, 1] * np.sin(angle)
        lateral = delta[:, 1] * np.cos(angle) - delta[:, 0] * np.sin(angle)
        gap = distance - (size[:, 0] + size[slot, 0]) / 2
        peers = valid[tick] & (np.arange(len(size)) != slot)
        near = peers & (abs(distance) < 40) & (abs(lateral) < 6)
        close = (
            peers
            & (gap > 0)
            & (gap < max(4, states[slot, 3] * 0.9))
            & (abs(lateral) < 1.8)
        )
        if scene is not None and near.any():
            for peer in np.flatnonzero(near):
                if (
                    train.proposal(scene, slot, states, np.arange(len(size)) == peer, domain)[1]
                    < 2.4
                ):
                    return "conflict", peer
        if domain in BLIND:
            if change and near.any():
                best = ('change', int(np.where(near, abs(distance), np.inf).argmin()))
            elif brake and near.any() and best[0] != 'change':
                best = ('brake', -1)
            elif close.any() and best[0] == 'free':
                best = ('follow', -1)
            continue
        if change and near.any():
            return "change", int(np.where(near, abs(distance), np.inf).argmin())
        if brake and near.any():
            return "brake", -1
        if close.any():
            return "follow", -1
    return best


def select_record(task):
    domain, split, record, group, per_record = task
    picked = []
    for row in group.sample(frac=1, random_state=SEED).itertuples():
        log, valid, size, scene = case(
            domain,
            split,
            row.index_id if domain == "highD" else (record, row.index_id),
        )
        candidates = []
        for slot in range(1, len(size)):
            interaction = event(log, valid, size, scene, slot, domain)
            if interaction:
                kind, peer = interaction
                candidates.append(
                    dict(
                        record=record,
                        window=row.window,
                        index_id=row.index_id,
                        slot=slot,
                        kind=kind,
                        peer=peer,
                        frame=50,
                        rank=len(picked),
                    )
                )
                if domain not in BLIND or kind == 'conflict':
                    break
        if candidates:
            picked.append(min(candidates, key=lambda item: PRIORITY.index(item['kind'])))
        if domain not in BLIND and len(picked) >= per_record:
            break
    return picked


def roster(domain, split):
    assert split in ("val", "test")
    records = train.source.partition(domain)[split]
    per_record = max(24, int(np.ceil(500 / len(records))) + 40)
    path = ROOT / domain / f"style_takeover/forced_switch_roster_{split}.csv"
    if path.exists():
        result = pd.read_csv(path)
        assert set(result.record) == set(records) and result.window.nunique() == 500
        return result
    if domain == "highD":
        _, arrays, rows, *_ = data(domain, split)
        keys = arrays["sequence_id"][rows]
        pool = pd.DataFrame(
            dict(
                record=[int(key.split("_")[1]) for key in keys],
                window=keys,
                index_id=np.arange(len(keys)),
            )
        )
    else:
        observations, _ = data(domain, split)
        rows = (observations.assign(slot_index=observations.index) if domain == 'rounD'
                else observations.windows.query("split==@split and slot_index>=0"))
        pool = pd.DataFrame(
            dict(
                record=rows.recording_id,
                window=rows.recording_id.astype(str)
                + ":"
                + rows.ego_id.astype(str)
                + ":"
                + rows.frame.astype(str),
                index_id=rows.slot_index,
            )
        )
    assert set(pool.record) == set(records)
    tasks = [(domain, split, record, group, per_record) for record, group in pool.groupby("record")]
    with ProcessPoolExecutor(max_workers=12) as workers:
        picked = [row for block in workers.map(select_record, tasks) for row in block]
    candidates = pd.DataFrame(picked)
    if domain in BLIND:
        candidates['priority'] = candidates.kind.map(PRIORITY.index)
        candidates = candidates.sort_values(['priority', 'rank']).drop_duplicates('window')
        candidates['free'] = candidates.kind.eq('free')
        candidates['rank'] = candidates.groupby(['free', 'record']).cumcount()
        candidates.loc[candidates.free, 'rank'] += len(candidates)
    result = (
        candidates
        .sort_values(["rank", "record"])
        .head(500)
        .sort_values("record")
    )
    assert result.window.nunique() == min(500, len(candidates)) and set(result.record) == set(records)
    result.to_csv(path, index=False)
    return result


def high_batch(jobs, split, variants=policy.VARIANTS, shift=0.0):
    config, arrays, indices, population, fit = data("highD", split)
    rows = indices[jobs.index_id.to_numpy()]
    slots = jobs.slot.to_numpy()
    draws = points.b.scene_randomness(arrays["sequence_id"][rows], seed=SEED)
    plans = arrays["agent_states"][rows, 25:174, 1:, :2].copy()
    for batch, (row, slot) in enumerate(zip(rows, slots)):
        state = arrays["agent_states"][row, 74, slot]
        plans[batch, 50:, slot - 1] = (
            state[:2] + np.arange(1, 100)[:, None] * 0.04 * state[2:4]
        )
    for variant in variants:
        controller = Forced(
            points.bridge.sample_theta(population, draws.driver_latent),
            takeover_config=points.bridge.TakeoverConfig(**config["takeover"]),
            maneuver_latent=draws.maneuver_latent,
            **points.bridge.calibrated_mobil_parameters(fit["mobil"]),
        )
        controller.posted_limits = [
            train.posted_limit(int(key.split("_")[1]))
            for key in arrays["sequence_id"][rows]
        ]
        controller.targets = torch.arange(1, 7)[None] == torch.tensor(slots[:, None])
        start = perf_counter()
        with policy.execute("highD", variant, shift, forced=True):
            result = points.b.highway_rollout(
                arrays,
                rows,
                plans,
                draws,
                controller=controller,
                tracking_config=points.b.TrackingConfig(**config["tracking"]),
            )
        duration = (perf_counter() - start) * 1000 / len(rows)
        for batch, slot in enumerate(slots):
            assert controller.admission_frame[batch, slot - 1] == 50
            states = np.vstack(
                (result["initial_states"][batch, None], result["states"][batch])
            )
            contact = (
                result["pairs"][batch, :, slot].any(-1)
                | result["crashed"][batch, :, slot]
            )
            audit = (
                controller.styles[batch, slot - 1]["audit"]
                if variant == policy.V2
                else None
            )
            yield batch, variant, policy.straight(states), result["actions"][
                batch, :, slot - 1
            ], contact, result["offroad"][batch, :, slot], duration, audit


def curved_batch(jobs, split, domain='exiD'):
    _, assets = data(domain, split)
    for batch, job in enumerate(jobs.itertuples()):
        log, valid, size, scene = case(domain, split, (job.record, job.index_id))
        slot = job.slot
        reference = log.transpose(1, 0, 2).copy()
        reference[slot, 51:] = reference[slot, 50]
        for index, path in enumerate(scene.paths):
            reference[index, :, 4:] = path.to_frenet(reference[index, :, :3])[:, :2]
        progress = (
            reference[slot, 50, 4] + np.arange(1, 100) * 0.04 * reference[slot, 50, 3]
        )
        reference[slot, 51:, 4] = progress
        reference[slot, 51:, :3] = scene.paths[slot].from_frenet(
            progress, reference[slot, 50, 5]
        )
        for variant in variants(domain):
            start = perf_counter()
            if domain == 'rounD':
                yield from ring_batch(batch, scene, reference, assets, slot, variant, start)
                continue
            world = curved.CurvedWorld(scene, reference, assets, mode="reference")
            with policy.execute(domain, variant, forced=True):
                for frame in range(149):
                    if frame == 50:
                        world.switched[slot] = True
                    world.step()
            contact = (world.first_contact_frame[slot] >= 0) & (
                np.arange(1, 150) >= world.first_contact_frame[slot]
            )
            offroad = (world.first_offroad_frame[slot] >= 0) & (
                np.arange(1, 150) >= world.first_offroad_frame[slot]
            )
            audit = world.styles[slot]["audit"] if variant == policy.V2 else None
            yield batch, variant, world.trace, world.commands[
                :, slot
            ], contact, offroad, (perf_counter() - start) * 1000, audit


def ring_batch(batch, scene, reference, assets, slot, variant, start):
    world = policy.ring.World(scene, reference, assets, mode='reference')
    contact, offroad = np.zeros((2, 149), bool)
    with policy.execute('rounD', variant, forced=True):
        for frame in range(149):
            if frame == 50:
                world.switched[slot] = True
            world.step()
            contact[frame] = any(slot in pair for pair in world.collision_pairs)
            offroad[frame] = world.offroad[slot]
    audit = world.styles[slot]['audit'] if variant == policy.V2 else None
    yield (batch, variant, world.trace, world.commands[:, slot], contact, offroad,
           (perf_counter() - start) * 1000, audit)


def seam(domain, states, baseline, commands, frame):
    stride = 1 if domain == "highD" else 5
    equal = states[:frame].tobytes() == baseline[:frame].tobytes()
    jump = np.linalg.norm(states[frame, :2] - baseline[frame, :2])
    selected = commands[
        np.arange(max(frame - 5, frame % stride), min(frame + 6, len(commands)), stride)
    ]
    change = np.abs(np.diff(selected, axis=0))
    return dict(
        c0=jump,
        equal=equal,
        da=change[:, 0].mean() if len(change) else np.nan,
        peak=change[:, 0].max() if len(change) else np.nan,
        turn=change[:, 1].mean() if len(change) else np.nan,
    )


def headway(states, valid, size, slot):
    own = states[:, slot]
    delta = states[:, :, :2] - own[:, None, :2]
    cosine, sine = np.cos(own[:, 2, None]), np.sin(own[:, 2, None])
    distance = delta[:, :, 0] * cosine + delta[:, :, 1] * sine
    lateral = delta[:, :, 1] * cosine - delta[:, :, 0] * sine
    gap = distance - (size[None, :, 0] + size[slot, 0]) / 2
    mask = (
        valid & (gap > 0) & (gap <= 72) & (abs(lateral) < 1.8) & (own[:, 3, None] > 0.5)
    )
    values = np.where(mask, gap, np.inf).min(1) / np.maximum(0.5, own[:, 3])
    return values[np.isfinite(values)].mean() if np.isfinite(values).any() else np.nan


def conflict_order(scene, log, states, valid, slot, peer):
    actors = (slot, peer)
    paths = [scene.paths[index] for index in actors]
    start = [
        path.to_frenet(log[50, index, :3])[0] for path, index in zip(paths, actors)
    ]
    zones = ([zone[:2] for zone in policy.ring.merge_conflict_zones(
        *paths, frozenset(scene.graph.circulating))] if hasattr(scene.graph, 'circulating')
        else curved.conflict_geometry(*paths))
    gates = [
        pair
        for pair in zones
        if all(gate >= origin for gate, origin in zip(pair, start))
    ]
    if not gates:
        return np.nan
    pair = min(gates, key=sum)

    def passage(values, index, path, gate):
        poses = values[50:, index, :3]
        origin = path.from_frenet(gate)
        delta = poses[:, :2] - origin[:2]
        length, width = scene.size[index]
        occupied = (
            valid[50:, index]
            & (abs(delta @ curved.tangent(origin[2])) <= 1.45 + length / 2)
            & (abs(delta @ curved.tangent(origin[2] + np.pi / 2)) <= 1.35 + width / 2)
        )
        return np.flatnonzero(occupied)[0] if occupied.any() else len(values)

    def order(values):
        first, second = [passage(values, *args) for args in zip(actors, paths, pair)]
        return np.sign(first - second)

    truth = order(log)
    return float(order(states) == truth) if truth else np.nan


def evaluate_batch(task):
    domain, split, jobs = task
    torch.set_num_threads(1)
    outputs = high_batch(jobs, split) if domain == 'highD' else curved_batch(jobs, split, domain)
    baseline = {}
    rows = []
    for batch, variant, states, commands, contact, offroad, elapsed, audit in outputs:
        job = jobs.iloc[batch]
        slot = job.slot
        log, valid, size, scene = case(
            domain,
            split,
            job.index_id if domain == "highD" else (job.record, job.index_id),
        )
        own = states[:, slot]
        if variant == policy.V1:
            baseline[batch] = own.copy()
        row = seam(domain, own, baseline[batch], commands, 50)
        assert row["equal"] and row["c0"] < 0.0004
        error = np.linalg.norm(own[51:, :2] - log[51:, slot, :2], axis=1)
        order = np.nan
        if job.kind == "conflict":
            order = conflict_order(scene, log, states, valid, slot, job.peer)
        elif job.peer >= 0:
            common = np.flatnonzero(valid[50:, job.peer]) + 50
            if len(common) > 1:
                last = common[-1]
                heading = log[last, slot, 2]
                axis = np.array([np.cos(heading), np.sin(heading)])

                def ahead(values):
                    return (
                        values[last, slot, :2] - values[last, job.peer, :2]
                    ) @ axis > 0

                order = float(ahead(states) == ahead(log))
        stride = 1 if domain == "highD" else 5
        motion = own[50::stride]
        period = 0.04 * stride
        accel = (
            np.column_stack(
                (
                    np.diff(motion[:, 3]),
                    np.diff(np.unwrap(motion[:, 2])) * motion[:-1, 3],
                )
            )
            / period
        )
        keep = (
            ~np.maximum.accumulate(contact[50:])[: len(accel) * stride]
            .reshape(-1, stride)
            .any(1)
        )
        jerk = np.abs(np.diff(accel, axis=0))[keep[1:]] / period
        row.update(
            domain=domain,
            variant=variant,
            record=job.record,
            window=job.window,
            ade_2s=error[:50].mean(),
            fde_2s=error[49],
            ade_4s=error.mean(),
            fde_4s=error[-1],
            yield_order_acc=order,
            noncontact_jerk_long=jerk[:, 0].mean() if len(jerk) else np.nan,
            noncontact_jerk_lat=jerk[:, 1].mean() if len(jerk) else np.nan,
            speed=own[51:, 3].mean(),
            human_speed=log[51:, slot, 3].mean(),
            headway=headway(states[51:], valid[51:], size, slot),
            human_headway=headway(log[51:], valid[51:], size, slot),
            collision_rate=contact[50:].any(),
            offroad_rate=offroad[50:].any(),
            runtime_ms_per_window=elapsed,
        )
        if audit:
            row.update(zip(("e_soc", "sigma", "prior_sigma", "abs_mu_change"), audit))
        rows.append(row)
    return rows


def window_path(domain, split):
    """The pilot validation windows are stored with the comparison tables."""
    if split == "val":
        return OUT / f"{domain}_windows.csv"
    if split == "test":
        return ROOT / domain / "style_takeover" / f"{domain}_windows_test.csv"
    raise ValueError(f"Unknown evaluation split: {split}")


def forced(domain, split):
    torch.set_num_threads(1)
    locked.chosen(domain)
    jobs = roster(domain, split)
    assert jobs.window.nunique() == len(jobs) <= 500
    if split == 'test':
        assert set(jobs.record) == (TEST_RECORDS | BLIND)[domain]
    width = 32 if domain == "highD" else 10
    tasks = [
        (domain, split, jobs.iloc[start : start + width]) for start in range(0, len(jobs), width)
    ]
    with ProcessPoolExecutor(max_workers=8) as pool:
        output = pd.DataFrame(
            [row for block in pool.map(evaluate_batch, tasks) for row in block]
        )
    output.to_csv(window_path(domain, split), index=False, mode="x")


def prefix_difference(base, current):
    common = min(len(item["states"]) for item in (base, current))
    frames = {}
    for item in (base, current):
        for frame, slot in item["handover"]:
            frames[slot] = min(frames.get(slot, common), frame)
    stop = min(common, min(frames.values(), default=common) + 1)
    first, second = [item["states"][:common] for item in (base, current)]
    assert first.dtype == second.dtype and first.shape == second.shape
    assert (
        first[:stop].tobytes() == second[:stop].tobytes()
    ), "Pre-handover divergence; do not unlock"
    downstream = 0
    for slot in range(1, first.shape[1]):
        end = frames.get(slot, common) + 1
        downstream += (
            first[stop:end, slot].tobytes() != second[stop:end, slot].tobytes()
        )
    return 0.0, downstream


def diagnostics(trace):
    states = trace["states"]
    visible = trace["visible"]
    size = trace["size"]
    ego, others = states[:, :1, :4], states[:, 1:, :4]
    mask = visible[:, :1] & visible[:, 1:]
    gap = curved.oriented_box_gap(ego[..., :3], size[:1], others[..., :3], size[1:])
    delta = others[..., :2] - ego[..., :2]
    relative = ego[..., 3:] * curved.tangent(ego[..., 2]) - others[
        ..., 3:
    ] * curved.tangent(others[..., 2])
    closing = (delta * relative).sum(-1) / np.maximum(
        np.linalg.norm(delta, axis=-1), 1e-6
    )
    ttc = np.full_like(gap, np.inf)
    np.divide(gap.clip(0), closing, out=ttc, where=mask & (closing > 0))
    ttc[mask & (gap <= 0)] = 0.0
    lateral = (
        np.diff(np.unwrap(others[..., 2], axis=0), axis=0)
        * others[:-1, :, 3]
        / curved.DT
    )
    jerk = abs(np.diff(lateral, axis=0)) / curved.DT
    selected = jerk[mask[:-2] & mask[1:-1] & mask[2:]]
    return dict(
        min_clearance_m=gap[mask].min() if mask.any() else np.nan,
        min_ttc_s=ttc.min() if np.isfinite(ttc).any() else np.nan,
        lateral_jerk=selected.mean() if selected.size else np.nan,
    )


@contextmanager
def fixed_inference_batch(runtime):
    """Keep ADS tensor shapes and row positions independent of other terminations."""
    native = runtime.plans
    initial = []

    def plans(agent, episodes, decision):
        if not decision:
            initial.extend(episodes)
        active = {id(episode) for episode in episodes}
        padded = [episode if id(episode) in active else episodes[0] for episode in initial]
        if agent.algorithm == 'diffusion_planner':
            encoder = agent.network.encoder
            forward = encoder.forward

            def independent(inputs):
                embeddings = []
                for index in range(len(padded)):
                    single = {name: value[index:index+1] for name, value in inputs.items()}
                    embeddings.append(forward(single)['encoding'])
                return {'encoding': torch.cat(embeddings)}

            with patch.object(encoder, 'forward', independent):
                outputs = native(agent, padded, decision)
        else:
            outputs = native(agent, padded, decision)
        return [output for episode, output in zip(initial, outputs, strict=True) if id(episode) in active]

    with patch.object(runtime, 'plans', plans):
        yield


def stress(task):
    from hierarchical_world_model.comparison import compliant_mechanism as mechanism

    group, worker, workers = task
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    domain, _ = mechanism.panel.GROUPS[group]
    config = locked.chosen(domain)
    cases, roster_rows = mechanism.source.inputs(group, include_outcomes=False)
    keys = list(cases)[:256]
    assert len(set(keys)) == 256
    width = 16 if domain == "highD" else 4
    arms = [(locked.EMP, 0.0), (policy.V1, 0.0)] + [
        (variant, shift)
        for variant in policy.VARIANTS[1:]
        for shift in (0.0, -1.5, 1.5)
    ]
    policy.models(domain)

    def run(batch, variant, shift):
        items = [
            mechanism.source.load(domain, cases[key], roster_rows.at[key, "root"])
            for key in batch
        ]
        emp = variant == locked.EMP
        with nullcontext() if emp else locked.gate(domain, config), (
            nullcontext() if emp else policy.execute(domain, variant, shift)
        ):
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            start = perf_counter()
            if domain == 'highD':
                with fixed_inference_batch(mechanism.panel.joint.high.s):
                    outputs = list(mechanism.straight(items, 'Base'))
            else:
                outputs = list(mechanism.curved(items))
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            elapsed = perf_counter() - start
        return outputs, elapsed / len(batch)

    for variant in (locked.EMP, *policy.VARIANTS):
        run(keys[worker * width : worker * width + 1], variant, 0.0)
    for start in range(worker * width, 256, width * workers):
        batch = keys[start : start + width]
        rows, seams = [], []
        baseline = {}
        for variant, shift in arms:
            outputs, elapsed = run(batch, variant, shift)
            for result, trace, _, _ in outputs:
                key = result["instance"]
                if not shift:
                    baseline[variant, key] = trace
                diff, count = prefix_difference(baseline[variant, key], trace)
                if variant != locked.EMP and not shift:
                    reference = baseline[policy.V1, key]
                    prefix_difference(reference, trace)
                    if len(trace["handover"]):
                        earliest = min(frame for frame, _ in trace["handover"])
                        for frame, slot in trace["handover"]:
                            if frame == earliest:
                                seams.append(
                                    dict(
                                        domain=domain,
                                        variant=variant,
                                        group=group,
                                        window=key,
                                        slot=slot,
                                        frame=frame,
                                        **seam(
                                            domain,
                                            trace["states"][:, slot],
                                            reference["states"][:, slot],
                                            trace["commands"][:, slot],
                                            frame,
                                        ),
                                    )
                                )
                rows.append(
                    dict(
                        domain=domain,
                        group=group,
                        variant=variant,
                        shift=shift,
                        instance=key,
                        collisions=int(result["collision"]),
                        offroad=int(result["offroad"]),
                        violations=int(result["violation"]),
                        handovers=len(trace["handover"]),
                        pre_first_handover_max_diff=diff,
                        downstream_unswitched_diff_count=count,
                        wall_seconds=elapsed,
                        **diagnostics(trace),
                    )
                )
        assert len(rows) == len(arms) * len(batch)
        pd.DataFrame(rows).to_csv(OUT / f"{group}_stress_{start:03}.csv", index=False)
        if seams:
            pd.DataFrame(seams).to_csv(
                OUT / f"{group}_seams_{start:03}.csv", index=False
            )
        print(group, start, flush=True)


def bootstrap(frame, weights):
    def average(values):
        finite = np.isfinite(values)
        return (weights[:, finite] @ values[finite]) / weights[:, finite].sum(1).clip(1)

    estimates = {
        name: average(frame[name].to_numpy())
        for name in ("ade_2s", "fde_2s", "ade_4s", "fde_4s")
    }
    for metric in ("speed", "headway"):
        actual, human = frame[[metric, "human_" + metric]].to_numpy().T
        mask = np.isfinite(actual) & np.isfinite(human)
        actual, human = np.where(mask, actual, np.nan), np.where(mask, human, np.nan)
        covariance = average(actual * human) - average(actual) * average(human)
        variance = (average(actual**2) - average(actual) ** 2) * (
            average(human**2) - average(human) ** 2
        )
        estimates[metric + "_corr"] = covariance / np.sqrt(variance)
    return estimates


def summarize(split, domains=train.source.DOMAINS):
    summaries, audits, seams = [], [], []
    if split == "val":
        validation = pd.concat(
            pd.read_csv(path) for path in sorted(OUT.glob("*_seams_[0-9]*.csv"))
        )
    for domain in domains:
        windows = pd.read_csv(window_path(domain, split))
        if split == "val":
            validation_rows = validation[validation.domain == domain]
        for variant in variants(domain):
            frame = windows[windows.variant == variant].sort_values("window").copy()
            assert 0 < len(frame) == frame.window.nunique() <= 500
            if variant == policy.V1:
                keys = frame.window.tolist()
                records, indices = np.unique(frame.record, return_inverse=True)
                counts = np.random.default_rng(SEED).multinomial(
                    len(records), np.full(len(records), 1 / len(records)), 2000
                )
                weights = np.vstack((np.ones(len(frame)), counts[:, indices]))
            assert frame.window.tolist() == keys
            result = dict(domain=domain, variant=variant, windows=len(frame))
            estimates = bootstrap(frame, weights)
            if variant == policy.V1:
                base = {
                    name: estimates[name]
                    for name in ("ade_4s", "fde_4s", "speed_corr", "headway_corr")
                }
            for name, reference in base.items():
                estimates["delta_" + name + "_vs_v1"] = estimates[name] - reference
            for name, values in estimates.items():
                result[name] = values[0]
                result[name + "_lo"], result[name + "_hi"] = np.nanquantile(
                    values[1:], [0.025, 0.975]
                )
            result["yield_cases"] = frame.yield_order_acc.count()
            for name in (
                "yield_order_acc",
                "noncontact_jerk_long",
                "noncontact_jerk_lat",
                "collision_rate",
                "offroad_rate",
                "runtime_ms_per_window",
            ):
                result[name] = frame[name].mean()
            summaries.append(result)
            if variant == policy.V2:
                for observed in (False, True):
                    subset = frame[frame.e_soc.gt(0) == observed]
                    audits.append(
                        dict(
                            domain=domain,
                            group="e_soc>0" if observed else "e_soc==0",
                            count=len(subset),
                            **subset[["e_soc", "sigma", "prior_sigma", "abs_mu_change"]]
                            .mean()
                            .to_dict(),
                        )
                    )
            sources = [(f'{split}_forced', frame)]
            if split == 'val':
                sources.append(('generated_first_handover', validation_rows[validation_rows.variant == variant]))
            for source, items in sources:
                seams.append(
                    dict(
                        domain=domain,
                        variant=variant,
                        source=source,
                        events=len(items),
                        max_c0_jump_m=items.c0.max(),
                        mean_da_switch=items.da.mean(),
                        max_da_switch=items.peak.max(),
                        mean_dsteer_or_yaw_switch=items.turn.mean(),
                        prefix_bitwise_equal=items.equal.mean(),
                    )
                )
    for name, rows in [
        ("benchmark_a", summaries),
        ("observability_audit", audits),
        ('seam', seams),
    ]:
        save_summary(f"{name}_{split}", pd.DataFrame(rows))


def save_summary(name, table):
    domains = set(table.domain)
    if not (domains <= TEST_RECORDS.keys() or domains <= BLIND.keys()):
        raise ValueError(f"Unexpected mix of evaluation domains: {sorted(domains)}")
    # 先导验证表由实验台账引用，测试集的跨域表统一由 style_consolidate 生成。
    if name in ("benchmark_a_val", "posterior_stress"):
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
    for domain, frame in table.groupby("domain"):
        frame.to_csv(
            ROOT / domain / "style_takeover" / f"{name}.csv",
            index=False,
            float_format="%.10g",
        )


def consolidate():
    rows = pd.concat(
        [pd.read_csv(path) for path in sorted(OUT.glob("*_stress_[0-9]*.csv"))]
    )
    keys = ["domain", "group", "variant", "shift"]
    grouped = rows.groupby(keys)
    assert (
        len(grouped) == 33
        and grouped.size().eq(256).all()
        and grouped.instance.nunique().eq(256).all()
    )
    results = grouped.agg(
        collisions=("collisions", "sum"),
        collision_rate=("collisions", "mean"),
        offroad=("offroad", "sum"),
        offroad_rate=("offroad", "mean"),
        violations=("violations", "sum"),
        handovers=("handovers", "sum"),
        pre_first_handover_max_diff=("pre_first_handover_max_diff", "max"),
        downstream_unswitched_diff_count=("downstream_unswitched_diff_count", "sum"),
        mean_min_clearance_m=("min_clearance_m", "mean"),
        mean_min_ttc_s=("min_ttc_s", "mean"),
        finite_ttc_cases=("min_ttc_s", "count"),
        mean_lateral_jerk=("lateral_jerk", "mean"),
        wall_seconds=("wall_seconds", "sum"),
    ).reset_index()
    emp = results[results.variant == locked.EMP].set_index("group").wall_seconds
    results["wall_ratio_vs_emp"] = results.wall_seconds / results.group.map(emp)
    results["runtime_gate_pass"] = results.wall_ratio_vs_emp <= 1.5
    switched = rows[rows.handovers > 0].groupby(keys).agg(
        switched_scenarios=("instance", "size"),
        switched_collisions=("collisions", "sum"),
        switched_mean_min_clearance_m=("min_clearance_m", "mean"),
        switched_mean_min_ttc_s=("min_ttc_s", "mean"),
    )
    results = results.join(switched, on=keys)
    for column in ("switched_scenarios", "switched_collisions"):
        results[column] = results[column].fillna(0).astype(int)
    assert results.pre_first_handover_max_diff.eq(0).all()
    save_summary("posterior_stress", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("test",), required=True)
    parser.add_argument("--domains", type=train.domains, required=True)
    args = parser.parse_args()
    if not set(args.domains) <= BLIND.keys():
        parser.error("Only the held-out domains are valid for this evaluation")
    for dataset in args.domains:
        if (ROOT / dataset / "style_takeover/forced_switch_roster_test.csv").exists():
            raise FileExistsError(dataset)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    for dataset in args.domains:
        forced(dataset, args.split)
    summarize(args.split, args.domains)


if __name__ == "__main__":
    main()
