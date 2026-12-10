"""Fit and strictly reload the canonical Train-only inD VectorPlanner Base."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ads.common.cross_domain_admission import locked
from ads.common.curved_execution_loss import masked_mean
from ads.common.new_ads_admission import world_assets
from ads.common.new_ads_cases import freeze
from ads.flow_planner.rounD.gate_a_adapters import TRACKER_CONFIG
from ads.vector_planner.inD import data, model, recovery
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import PROJECT_ROOT, recorded_protocol

OUT = data.RUN / "base_adaptation"
ADMISSION_DIR = data.RUN / "base_admission"
FLOW_VAL = data.COHORTS / "val_outcomes.csv"
UPDATES, BATCH, LR = 9000, 72, 3.e-4
TASKS = ("through", "left", "right")
WEIGHTS = {
    "path": 1.,
    "surveyed_curb": 3.,
    "LQR_first_five_actions": .40,
    "physical_first_five_states": 2.,
    "plan_roughness": .035,
}
ADMISSION = {
    "official_fallbacks": 0,
    "all_unconstrained_progress": "three fixed Train P10–P90 envelopes",
    "site_3_right_not_worse": 1,
    "val_violation_ceiling": 24,
}


def atomic_save(payload, path):
    temp = path.with_suffix(".part")
    torch.save(payload, temp)
    temp.replace(path)


def register(obs, params):
    sources = (
        Path(__file__), Path(model.__file__), Path(recovery.__file__), Path(data.__file__),
        Path(model.native_observation.__code__.co_filename),
        Path(recovery.flow_commands.__code__.co_filename),
        PROJECT_ROOT / "process_dataset/exid_ind/lanelet_graph.py", TRACKER_CONFIG,
    )
    dest = ADMISSION_DIR / "preregistration.json"
    protocol = dict(
        model="vector_planner", dataset="inD", seed=SEED, parameter_count=params,
        architecture="route and causal agent Transformer; dense near-term queries; 80 poses at 10 Hz",
        agent_context_layers=1,
        decoder_tau_s=model.TAU, decoder_knot_times_s=list(model.KNOT_TIMES),
        initialization="random from scratch", updates=UPDATES, batch=BATCH, learning_rate=LR,
        optimizer="AdamW, 150-step warmup, cosine to 0.1x, global gradient clip 5",
        deterministic_torch=True, cuda_blas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        weights=WEIGHTS,
        train_sampling="equal maneuver counts; site-balanced within maneuver; high-curvature emphasis",
        perturbation=dict(
            probability=recovery.PROBABILITY, proposals=recovery.PROPOSALS,
            maximum_lateral_yaw_speed=list(recovery.LIMITS),
            quintic_duration_s=[.85, recovery.HORIZON],
            rejection="rotated footprint at 25 Hz on surveyed polygon; present-agent intersection; reversal",
        ),
        train_input_roster_sha256=sha256(data.TRAIN), val_cohort_sha256=sha256(data.VAL),
        old_val_sha256=sha256(FLOW_VAL), world_sha256=sha256(obs.run / "world_assets/frozen.json"),
        admission=ADMISSION, anchors=list(data.ANCHORS), physical_hz=25, plan_hz=5,
        shared_inference_shield=False,
        sources={str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in sources},
    )
    freeze(dest, recorded_protocol(dest, protocol, dataset="inD"))
    return sha256(dest)


def bank_recording(rows, feature_dir, recovery_dir):
    record = rows[0]["recording_id"]
    obs = Observations("inD", data.WORLD)
    if obs.split["recordings"][str(record)]["split"] != "train":
        raise ValueError("State perturbations can use only Train recordings")
    feature_block = feature_dir / f"{record:02d}.npz"
    if not feature_block.is_file():
        data.prepare_recording(rows, feature_dir)
    expected = [(row["instance_id"], frame) for row in rows for frame in data.ANCHORS]
    identity = pd.read_csv(feature_block.with_suffix(".csv"))
    if list(zip(identity.instance_id, identity.anchor)) != expected:
        raise ValueError(f"Sample identity and anchor differ in recording {record}")

    output = recovery_dir / feature_block.name
    if not output.is_file():
        rng = np.random.default_rng([SEED, record])
        examples = []
        for row in rows:
            scene, raw, _ = obs.scene(record, row["slot_index"])
            world = data.recorded_world(scene, raw)
            for frame in data.ANCHORS:
                world.frame = frame
                proposal, legal, phys = recovery.proposals(world, rng)
                pose = world.trace[frame, 0, :3]
                station, _, _ = scene.paths[0].to_frenet(pose)
                preview = scene.paths[0].curvature(station + np.linspace(0., 14., 29))
                examples.append((proposal, legal, phys, np.abs(preview).max()))
        part = output.with_suffix(".part.npz")
        np.savez(
            part,
            **{key: np.asarray(field) for key, field in zip(
                ("proposals", "proposal_valid", "physical", "curvature"), zip(*examples), strict=True)},
            instance=np.asarray([key for key, _ in expected]),
            anchor=np.asarray([frame for _, frame in expected]),
        )
        part.replace(output)
        print(f"VectorPlanner Train recovery {record:02d}: {len(expected)} anchors", flush=True)

    with np.load(feature_block, allow_pickle=False) as archive, np.load(output, allow_pickle=False) as additional:
        if list(zip(additional["instance"], additional["anchor"])) != expected:
            raise ValueError(f"Recovery block identities changed in recording {record}")
        fields = {key: archive[key] for key in archive.files if key not in ("instance", "task", "anchor")}
        fields.update({key: additional[key] for key in ("proposals", "proposal_valid", "physical", "curvature")})
    entries = [
        dict(instance_id=row["instance_id"], recording_id=record, site_id=row["site_id"],
             task=row["task"], anchor=frame)
        for row in rows for frame in data.ANCHORS
    ]
    return entries, fields, (feature_block.name, sha256(feature_block), sha256(output))


def prepare(obs, feature_dir, recovery_dir, workers, registration):
    rows = list(data.train_roster(obs))
    groups = [
        [row for row in rows if row["recording_id"] == record]
        for record in sorted({row["recording_id"] for row in rows})
    ]
    feature_dir.mkdir(exist_ok=True, parents=True)
    recovery_dir.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        blocks = list(pool.map(bank_recording, groups, repeat(feature_dir), repeat(recovery_dir)))
    roster = pd.DataFrame(row for entries, _, _ in blocks for row in entries)
    bank = {key: np.concatenate([b[1][key] for b in blocks]) for key in blocks[0][1]}
    if roster.duplicated(["instance_id", "anchor"]).any() or len(roster) != len(rows) * len(data.ANCHORS):
        raise ValueError("Recovery bank does not cover the registered Train-only rows one-to-one")
    roster["max_preview_curvature_per_m"] = bank.pop("curvature")
    roster["legal_recovery_proposals"] = bank["proposal_valid"].sum(-1)
    index = OUT / "training_examples.csv"
    receipt = OUT / "input_receipt.json"
    inputs = dict(anchors=len(roster), train_windows=len(rows),
                  blocks={f: dict(features=feature, recovery=added) for _, _, (f, feature, added) in blocks})
    if receipt.is_file():
        frozen = data.read(receipt)
        if (any(frozen[key] != value for key, value in inputs.items())
                or frozen["index_sha256"] != sha256(index)
                or index.read_text() != roster.to_csv(index=False)):
            raise ValueError("Frozen Train bank differs from the registered inputs")
    else:
        roster.to_csv(index, index=False)
        freeze(receipt, dict(protocol_sha256=registration, index_sha256=sha256(index), **inputs))
    return roster, bank


def schedule(roster, rng, updates=UPDATES):
    batches = []
    for task in TASKS:
        group = roster[roster.task.eq(task)]
        site_n = group.groupby("site_id").site_id.transform("size")
        probability = (site_n.to_numpy() / site_n.max())**(-.5)
        curvature = group.max_preview_curvature_per_m.to_numpy()
        probability *= 1 + .8 * np.clip(curvature / .22, 0, 1)
        probability *= np.where(group.site_id.to_numpy() == 3, 1.4, 1.)
        count = updates * (BATCH // 3)
        draws = rng.choice(group.index, size=count, p=probability / probability.sum())
        # Guarantee coverage of all logged anchors before weighted sampling.
        first = rng.permutation(group.index.to_numpy())
        draws[:len(first)] = first
        batches.append(draws.reshape(updates, -1))
    return np.column_stack(batches)


def costs(plan, batch, active, assets):
    target, valid, ego = (batch[k] for k in ("target", "valid", "ego"))
    yaw = target[..., 2]
    direction = torch.stack((yaw.cos(), yaw.sin()), -1)
    normal = torch.stack((-direction[..., 1], direction[..., 0]), -1)
    delta = plan[..., :2] - target[..., :2]
    along = (delta * direction).sum(-1)
    lateral = (delta * normal).sum(-1)
    heading_error = 1. - (plan[..., 2:4] * direction).sum(-1)
    huber = lambda value, beta: F.smooth_l1_loss(value, torch.zeros_like(value), reduction="none", beta=beta)
    near = 1. + 2. * (-torch.arange(plan.shape[1], device=plan.device) / 14.).exp()
    path = masked_mean(near * (.55 * huber(along, .5) + 2. * huber(lateral, .2) + 3. * heading_error), valid)

    def footprints(rear, heading):
        center = rear + ego[:, None, 10:11] * heading
        perpendicular = torch.stack((-heading[..., 1], heading[..., 0]), -1)
        front, side = .5 * ego[:, None, 6:7] * heading, .5 * ego[:, None, 7:8] * perpendicular
        return torch.stack((center + front + side, center - front + side, center - front - side, center + front - side), -2)

    def margin(vertices):
        return ((vertices - batch["curb"]) * batch["normal"]).sum(-1)

    distance = batch["clearance"]
    permitted = margin(footprints(target[:, :30, :2], direction[:, :30]))
    signed = margin(footprints(plan[:, :30, :2], plan[:, :30, 2:4]))
    desired = torch.minimum(distance, permitted).clamp(0., .28)
    edge = masked_mean(
        (1. + 4. * (1. - distance / .65).clamp(0., 1.)) * huber((desired - signed).clamp_min(0.), .12),
        valid[:, :30, None] & distance.gt(0.) & distance.lt(2.),
    )
    commands, states = recovery.execution_loss(plan, batch, active, assets)
    smooth = plan[..., :2].diff(n=2, dim=1).square().mean()
    return path, edge, commands, states, smooth


def run(device, workers):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("high")
    obs = Observations("inD", data.WORLD)
    assets = world_assets(obs)
    checkpoint, receipt, resume = (OUT / p for p in ("candidate.pth", "training.json", "training_state.pth"))
    network = model.VectorTransformer()
    params = sum(p.numel() for p in network.parameters())
    if not 1_000_000 <= params <= 3_000_000:
        raise ValueError(f"Candidate parameter budget differs: {params}")
    registration = register(obs, params)
    if receipt.is_file():
        saved = data.read(receipt)
        if saved["sha256"] != sha256(checkpoint) or saved["protocol_sha256"] != registration:
            raise ValueError("The strict-reload checkpoint differs from its frozen receipt")
        return checkpoint
    roster, arrays = prepare(obs, OUT / "train_inputs", OUT / "recovery_inputs", workers, registration)
    network = network.to(device).train()
    arrays = {key: torch.as_tensor(value, device=device) for key, value in arrays.items()}
    optimizer = torch.optim.AdamW(network.parameters(), lr=LR, fused=device.startswith("cuda"))
    decay = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda k: min(1., (k + 1) / 150.) * (.1 + .45 * (1. + np.cos(np.pi * k / UPDATES)))
    )
    order = schedule(roster, np.random.default_rng(SEED))
    rng = torch.Generator(device=device)
    history = []
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["protocol_sha256"] != registration:
            raise ValueError("Training resume differs from frozen protocol")
        network.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        decay.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(state["cuda_rng"], device=device)
        history = state["history"]

    for step in range(len(history), UPDATES):
        idx = torch.as_tensor(order[step], device=device)
        batch = {key: value[idx] for key, value in arrays.items()}
        rng.manual_seed(SEED + 1 + step)
        active = recovery.perturb(batch, rng)
        optimizer.zero_grad(set_to_none=True)
        plan = network(*(batch[name] for name in model.FIELDS))
        terms = costs(plan, batch, active, assets)
        loss = sum(weight * value for weight, value in zip(WEIGHTS.values(), terms, strict=True))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        decay.step()
        history.append(dict(
            update=step + 1, total=loss.item(), gradient_norm=norm.item(),
            perturbed=int(active.sum()), **{k: v.item() for k, v in zip(WEIGHTS, terms, strict=True)},
        ))
        if (step + 1) % 100 == 0:
            atomic_save(dict(
                protocol_sha256=registration, state_dict=network.state_dict(),
                optimizer=optimizer.state_dict(), scheduler=decay.state_dict(),
                torch_rng=torch.get_rng_state(), history=history,
                cuda_rng=torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
            ), resume)
            print("VectorPlanner Train", history[-1], flush=True)

    weights = {k: v.detach().cpu() for k, v in network.state_dict().items()}
    atomic_save(dict(architecture="vector_planner", state_dict=weights), checkpoint)
    restored = model.VectorPolicy("cpu", checkpoint).network.state_dict()
    if any(not torch.equal(v, restored[k]) for k, v in weights.items()):
        raise ValueError("Candidate strict reload failed")
    loss_file = OUT / "training_loss.csv"
    pd.DataFrame(history).to_csv(loss_file, index=False)
    fraction = sum(row["perturbed"] for row in history) / (UPDATES * BATCH)
    if not .50 <= fraction <= .67:
        raise ValueError(f"Actual state perturbation fraction outside the registered range: {fraction:.4f}")
    freeze(receipt, dict(
        sha256=sha256(checkpoint), protocol_sha256=registration, strict_reload=True,
        seed=SEED, updates=UPDATES, batch=BATCH, parameters=params, perturbed_fraction=fraction,
        train_windows=int(roster.instance_id.nunique()), train_anchors=len(roster),
        examples_sha256=sha256(OUT / "input_receipt.json"), loss_sha256=sha256(loss_file),
    ))
    resume.unlink(missing_ok=True)
    return checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    with locked(data.RUN / ".training.lock"):
        run(args.device, args.workers)
