"""M2-A. Train-only predictor selection, deterministic style validation and frozen regression."""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from hierarchical_world_model.comparison import conformal_train as ct
from hierarchical_world_model.comparison import style_pilot as pilot
from hierarchical_world_model.comparison import style_train as st
from hierarchical_world_model.src import frenet_conformal as fc
from hierarchical_world_model.src import style_autonomous as policy
from hierarchical_world_model.src import style_encoder as style
from process_dataset.shared.recording_split import SEED

DOMAINS = ct.ALL_DOMAINS
FIT_COUNTS = (36, 54, 12, 17)
SCOPE = "新一轮迭代冻结回归"
COMPARISON = ct.ROOT / "dataset_comparison"
OUT = COMPARISON / "handover_deepening/convergence"
RULE = "既有规则基座"
OLD = "阶段 8 变分因果风格编码器加原物理基座"
NEW = "M2-A 充分收敛变分因果风格编码器加原物理基座"
NO_GATE = "M2-A 去可观测性门控消融"


def folder(domain):
    return ct.ROOT / domain / "handover_deepening/convergence"


def write_json(path, values):
    path.write_text(
        json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def write_table(path, rows):
    pd.DataFrame(rows).assign(protocol_scope=SCOPE).to_csv(path, index=False)


def recording_split(domain):
    index = DOMAINS.index(domain)
    split = ct.partition(domain)
    order = np.random.default_rng([SEED, index]).permutation(split["train"]).tolist()
    cut = FIT_COUNTS[index]
    split.update(train_fit=order[:cut], train_es=order[cut:])
    assert set(split["train_fit"]) | set(split["train_es"]) == set(split["train"])
    for a, b in combinations(("train_fit", "train_es", "val", "test"), 2):
        assert set(split[a]).isdisjoint(split[b])
    return split


def freeze_splits():
    assert SEED == ct.SEED == 20260926
    OUT.mkdir(parents=True, exist_ok=True)
    splits = {domain: recording_split(domain) for domain in DOMAINS}
    for domain, split in splits.items():
        folder(domain).mkdir(parents=True, exist_ok=True)
        source = ct.folder(domain)
        assert json.loads((source / "training.json").read_text())["recordings"] == {
            key: split[key] for key in ct.SPLITS
        }
        for rec in split["train_fit"] + split["train_es"]:
            path = source / "samples" / f"train_{rec:02}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
    path = OUT / "splits.json"
    if path.exists():
        assert json.loads(path.read_text()) == splits
    else:
        write_json(path, splits)
    return splits


def validation_windows(domain, records, quota):
    """Mirror st.windows on Val, retaining its scene order, deduplication and labels."""
    if domain == "highD":
        points = st.points
        config = points.b.load_yaml(
            points.b.PROJECT_ROOT / "hierarchical_world_model/config.yaml"
        )
        data = points.bridge.prepare_experiment_data(config, points.bridge.ROOT)
        arrays = data.bundle.arrays
        groups = np.array(
            [
                int(key.split("_")[1])
                for key in arrays["sequence_id"][data.validation_rows]
            ]
        )
        assert set(groups) == set(records)
    elif domain == "rounD":
        graph = ct.RoundaboutRoadGraph()
        rows = ct.read_events().query("split=='val'").reset_index(drop=True)
        rows["slot_index"] = rows.index
    else:
        observations = ct.observations(domain)
        assets = st.world_assets(observations)
        rows = observations.windows.query("split=='val' and slot_index>=0")

    for record in records:
        rng = np.random.default_rng([SEED, record])
        seen = set()
        indices = (
            data.validation_rows[groups == record]
            if domain == "highD"
            else rows.loc[rows.recording_id == record, "slot_index"].unique()
        )
        for index in rng.permutation(indices):
            if domain == "highD":
                scene = None
                log = points.control.straight(arrays["agent_states"][index, 24:174])
                valid = arrays["agent_valid"][index, 24:174]
                size = arrays["vehicle_dimensions"][index]
                geometry = st.SceneGeometry.from_map_polylines(
                    arrays["map_polylines"][index], arrays["map_polyline_valid"][index]
                )
            elif domain == "rounD":
                log, valid, size, scene = st.ring_case(rows.iloc[index], graph)
            else:
                scene, raw, _ = observations.scene(record, index)
                log = st.evaluation.measured_replay(scene, raw)
                valid, size = st.curved.occupancy_mask(scene), scene.size
            for slot in rng.permutation(np.flatnonzero(valid.all(0))):
                key = tuple(log[:, slot, j].astype("f4").tobytes() for j in (3, 2))
                if key in seen:
                    continue
                seen.add(key)
                center = 0.0
                if domain == "highD":
                    changing = abs(log[149, slot, 1] - log[49, slot, 1]) > 1.5
                    lane = geometry.nearest_lane(log[149 if changing else 49, slot, :2])
                    center = geometry.center_y(lane)
                    low = geometry.lateral_bounds[0] + size[slot, 1] / 2 - center
                    high = geometry.lateral_bounds[1] - size[slot, 1] / 2 - center
                    limit = st.posted_limit(record)
                elif domain == "rounD":
                    limit = 13.89
                    high = max(0.0, 1.75 - size[slot, 1] / 2)
                    low = -high
                else:
                    path = scene.paths[slot]
                    progress = path.to_frenet(log[49, slot, :3])[0]
                    lane = scene.graph.lanes[int(path.lane(progress))]
                    width = lane.polygon.area / lane.path.s[-1]
                    high = max(0.0, (width - size[slot, 1]) / 2)
                    low = -high
                    limit = style.local_limit(
                        scene, slot, log[49, slot], assets.speed_limit
                    )
                yield (
                    record,
                    st.example(
                        log, valid, size, scene, slot, limit, center, low, high, domain
                    ),
                )
                if len(seen) >= quota:
                    break
            if len(seen) >= quota:
                break


def window_block(task):
    domain, split, records, quota = task
    windows = (
        st.windows(domain, records)
        if split == "train"
        else validation_windows(domain, records, quota)
    )
    counts = dict.fromkeys(records, 0)
    samples = []
    for record, sample in windows:
        counts[record] += 1
        samples.append(sample)
    assert all(0 < value <= quota for value in counts.values()), (domain, split, counts)
    return counts, tuple(map(np.stack, zip(*samples, strict=True)))


def style_data(domain, split, pool):
    data = {}
    for key, cap in (("train", st.WINDOW_CAP), ("val", 12000)):
        records = split[key]
        groups = [records] if domain == "highD" else [[r] for r in records]
        tasks = [(domain, key, group, cap // len(records)) for group in groups]
        counts, blocks = zip(*pool.map(window_block, tasks), strict=True)
        data[key + "_counts"] = {k: v for group in counts for k, v in group.items()}
        assert list(data[key + "_counts"]) == records
        data[key] = tuple(map(np.concatenate, zip(*blocks, strict=True)))
        print(domain, key, len(data[key][0]), flush=True)
    return data


@dataclass(frozen=True)
class Budget:
    batches: tuple
    lr: float
    warmup: int
    minimum: int
    maximum: int
    extension: int
    min_delta: float
    params: int
    align_epochs: bool = False

    def batch(self, domain):
        return self.batches[DOMAINS.index(domain)]

    def epoch_plan(self, limit, steps_per_epoch):
        full_epochs = limit // steps_per_epoch
        if self.align_epochs and full_epochs * steps_per_epoch >= self.minimum:
            return full_epochs, full_epochs * steps_per_epoch
        return math.ceil(limit / steps_per_epoch), limit

    def rate(self, step, limit):
        if step <= self.warmup:
            return self.lr * (0.01 + 0.99 * (step - 1) / (self.warmup - 1))
        phase = (step - self.warmup) / (limit - self.warmup)
        return 1e-5 + (self.lr - 1e-5) * (1 + math.cos(math.pi * phase)) / 2

    def stop(self, steps, since_best):
        return steps >= self.minimum and since_best >= 8

    def extend(self, steps, passed, *, limit, effective_limit):
        return limit == self.maximum and steps == effective_limit and not passed


PREDICTOR = Budget(
    (4096, 2048, 1024, 512),
    0.003,
    200,
    6000,
    8000,
    12000,
    1e-4,
    24328,
    align_epochs=True,
)
ENCODER = Budget((512, 512, 512, 256), 0.002, 150, 3500, 5000, 7500, 1e-3, 21268)


def convergence(losses, best_epoch):
    improvement = math.inf
    if len(losses) >= 6:
        previous = losses[-6]
        improvement = 100 * (previous - min(losses[-5:])) / max(abs(previous), 1e-12)
    return improvement, best_epoch <= 0.8 * len(losses) or improvement < 0.5


def predictor_data(domain, records):
    blocks = []
    for rec in records:
        path = ct.folder(domain) / "samples" / f"train_{rec:02}.npz"
        with np.load(path) as z:
            block = tuple(
                torch.from_numpy(z[key]).cuda() for key in ("h", "x", "target")
            )
        assert len(block[0]) > 0 and len(set(map(len, block))) == 1, path
        blocks.append(block)
    return tuple(map(torch.cat, zip(*blocks, strict=True)))


def gaussian_crps(residual_xy, scale):
    """Marginal Gaussian CRPS in meters, elementwise for the two Frenet axes."""
    z = residual_xy / scale
    phi = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + torch.special.erf(z / math.sqrt(2.0)))
    return scale * (z * (2.0 * cdf - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


def wrapped_heading(residual):
    return torch.atan2(torch.sin(residual[..., 2]), torch.cos(residual[..., 2]))


def predictor_terms(model, data):
    h, x, target = data
    mean, scale = model(h, x)
    residual = target - mean
    dpsi = wrapped_heading(residual)
    nll = 0.5 * (residual[..., :2] / scale).square() + scale.log()
    loss = (scale.detach() * nll).mean() + 0.5 * (dpsi / 0.04).square().mean()
    return loss, residual[..., :2], scale, dpsi, nll


def predictor_loss(model, data):
    return predictor_terms(model, data)[0]


@torch.inference_mode()
def predictor_validation(model, data):
    """Select on Train-ES CRPS plus heading MAE only.

    es_med_nll is the sample median of mean(0.5 * (error / sigma)**2 + log(sigma))
    over each sample's eight nodes and two axes, omitting the Gaussian constant.
    es_beta_nll includes the wrapped heading penalty from the training objective.
    """
    model.eval()
    totals = torch.zeros(4, device=data[0].device, dtype=torch.float64)
    sample_nll = []
    for block in zip(*(v.split(8192) for v in data), strict=True):
        loss, xy, scale, dpsi, nll = predictor_terms(model, block)
        crps = gaussian_crps(xy, scale).mean(dtype=torch.float64)
        mae = dpsi.abs().mean(dtype=torch.float64)
        ade = torch.linalg.vector_norm(xy, dim=-1).mean(dtype=torch.float64)
        totals += len(xy) * torch.stack((crps, mae, ade, loss))
        sample_nll.append(nll.mean((1, 2), dtype=torch.float64))
    crps, mae, ade, beta_nll = (totals / len(data[0])).tolist()
    return {
        "es_loss": crps + 0.05 * mae,
        "es_crps": crps,
        "es_mae_psi": mae,
        "es_ade_16": ade,
        "es_med_nll": torch.quantile(torch.cat(sample_nll), 0.5).item(),
        "es_beta_nll": beta_nll,
    }


def train_run(domain, model, budget, limit, train, loss_fn, validate, variant):
    batch = budget.batch(domain)
    assert sum(p.numel() for p in model.parameters()) == budget.params
    optimizer = torch.optim.AdamW(model.parameters(), lr=budget.lr, weight_decay=0.01)
    n = len(train[0])
    steps_per_epoch = math.ceil(n / batch)
    total_epochs, effective_limit = budget.epoch_plan(limit, steps_per_epoch)
    best, best_epoch, steps = math.inf, 0, 0
    rows, losses = [], []
    start = time.monotonic()
    for epoch in range(1, total_epochs + 1):
        model.train()
        total = torch.zeros((), device="cuda", dtype=torch.float64)
        seen = 0
        for indices in torch.randperm(n, device="cuda").split(batch):
            steps += 1
            rate = budget.rate(steps, effective_limit)
            optimizer.param_groups[0]["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, tuple(array[indices] for array in train))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, error_if_nonfinite=True
            )
            optimizer.step()
            total += loss.detach() * len(indices)
            seen += len(indices)
            if steps == effective_limit:
                break
        scores = validate(model)
        value = scores["val_total" if variant else "es_loss"]
        if not math.isfinite(value):
            raise ValueError((domain, epoch, scores))
        losses.append(value)
        improved = value < best - budget.min_delta
        if improved:
            best, best_epoch = value, epoch
            state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in model.state_dict().items()
            }
        row = {"domain": domain}
        if variant:
            row["variant"] = variant
        row.update(
            epoch=epoch,
            cum_steps=steps,
            lr=rate,
            train_loss=float(total / seen),
            **scores,
            is_best=improved,
            elapsed_s=time.monotonic() - start,
        )
        rows.append(row)
        if epoch % 10 == 0:
            print(
                domain,
                variant or "Predictor",
                epoch,
                steps,
                value,
                row["elapsed_s"],
                flush=True,
            )
        if budget.stop(steps, epoch - best_epoch):
            break
    improvement, passed = convergence(losses, best_epoch)
    stats = {
        "m2a_steps": steps,
        "batch_size": batch,
        "best_epoch": best_epoch,
        "total_epochs": epoch,
        "best_loss": best,
        "final_train_loss": rows[-1]["train_loss"],
        "last5_rel_improv_pct": improvement,
        "extended": limit == budget.extension,
        "converged_pass": passed,
        "params": budget.params,
    }
    extend = budget.extend(steps, passed, limit=limit, effective_limit=effective_limit)
    return rows, state, stats, extend


def fit(
    domain,
    name,
    stem,
    checkpoint,
    budget,
    make_model,
    train,
    loss_fn,
    validate,
    stage8_steps,
    variant=None,
    *,
    refresh=False,
):
    dest = folder(domain)
    if refresh and (budget is not PREDICTOR or checkpoint != "predictor.pt"):
        raise ValueError("Only Predictor checkpoints can be refreshed")
    if not refresh and (dest / checkpoint).exists():
        raise FileExistsError(dest / checkpoint)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    for limit in (budget.maximum, budget.extension):
        torch.manual_seed(SEED)
        rows, state, stats, extend = train_run(
            domain,
            make_model().cuda(),
            budget,
            limit,
            train,
            loss_fn,
            validate,
            variant,
        )
        summary = dict(domain=domain, model=name, stage8_steps=stage8_steps, **stats)
        print(summary, flush=True)
        if not extend:
            break
        if not refresh:
            write_table(dest / f"{stem}_curve_initial.csv", rows)
    write_table(dest / f"{stem}_curve.csv", rows)
    torch.save(state, dest / checkpoint)
    return summary


def fit_predictor(domain, split, *, refresh=False):
    train = predictor_data(domain, split["train_fit"])
    es = predictor_data(domain, split["train_es"])
    old = pd.read_csv(ct.folder(domain) / "train.csv")
    n = len(train[0]) + len(es[0])
    assert old.samples.eq(n).all() and len(old) == ct.EPOCHS
    return fit(
        domain,
        "Predictor",
        "predictor",
        "predictor.pt",
        PREDICTOR,
        fc.Predictor,
        train,
        predictor_loss,
        lambda model: predictor_validation(model, es),
        len(old) * math.ceil(n / 4096),
        refresh=refresh,
    )


def training_prior(domain, history, context):
    spread = []
    for vehicle in (0, 1):
        rows = history[context[:, 0] == vehicle, -1]
        variability = np.std(rows[:, 0]) / max(1, np.mean(rows[:, 0]))
        follow = np.log(rows[rows[:, 5] > 0, 7].clip(0.1)).std()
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
    assert np.isfinite(mean).all() and np.isfinite(sigma).all()
    return mean, sigma


class NoGateEncoder(style.Encoder):
    """Keep observed evidence in the context and audit, replacing only the gates."""

    def forward(self, history, context, gates):
        return super().forward(history, context, torch.ones_like(gates))


def style_objective(encoder, data, *, jitter, rollout):
    inputs, static, gates, labels = data
    vehicle = static[:, 0].long()
    if jitter:
        inputs = st.jitter(inputs)
    mu, sd = encoder(inputs, static, gates)
    ratio = sd / encoder.sd0[vehicle]
    kl = (
        0.5
        * (
            ratio.square()
            + ((mu - encoder.mu0[vehicle]) / encoder.sd0[vehicle]).square()
            - 1
            - 2 * ratio.log()
        )
        .sum(1)
        .mean()
    )
    theta = encoder.decode(
        mu, sd, vehicle, shift=torch.randn_like(mu) if jitter else 0.0
    )
    motion, bce = rollout(encoder.domain, theta, inputs, labels)
    return motion + bce + 0.05 * kl, motion, bce, kl


@torch.inference_mode()
def style_validation(encoder, data):
    # A single reduction over Val preserves the denominator of the masked BCE.
    encoder.eval()
    values = style_objective(encoder, data, jitter=False, rollout=st.rollout)
    keys = ("val_total", "val_motion", "val_bce", "val_kl")
    return dict(zip(keys, torch.stack(values).tolist(), strict=True))


def training_rollout(domain, train):
    """Capture only the fixed-size deterministic rollout, outside sampling and AdamW."""
    batch = ENCODER.batch(domain)
    theta = torch.ones(batch, 6, device="cuda", requires_grad=True)
    args = (theta, train[0][:batch].clone(), train[3][:batch].clone())

    def evaluate(parameters, inputs, labels):
        return st.rollout(domain, parameters, inputs, labels)

    graph = torch.cuda.make_graphed_callables(evaluate, args)
    for fn in (evaluate, graph):
        values = fn(*args)
        (gradient,) = torch.autograd.grad(sum(values), theta)
        if fn is evaluate:
            reference = (*values, gradient)
        else:
            for a, b in zip(reference, (*values, gradient), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def rollout(dataset, parameters, inputs, labels):
        assert dataset == domain
        if len(inputs) == batch:
            return graph(parameters, inputs, labels)
        return evaluate(parameters, inputs, labels)

    return rollout


def fit_encoders(domain, data):
    dest = folder(domain)
    old = json.loads((ct.ROOT / domain / "style_takeover/style_training.json").read_text())
    assert {str(k): v for k, v in data["train_counts"].items()} == old["counts"]
    mean, sigma = training_prior(domain, *data["train"][:2])
    checks = {}
    for key, value in (("prior_mean", mean), ("prior_sigma", sigma)):
        checks[key + "_max_abs_diff"] = float(np.max(np.abs(value - old[key])))
        np.testing.assert_allclose(value, old[key], atol=1e-7, rtol=1e-7)
    train, val = (
        tuple(torch.from_numpy(x).cuda() for x in data[key]) for key in ("train", "val")
    )
    assert len(train[0]) == old["windows"] and len(val[0]) <= 12000
    stage8_steps = old["epochs"] * math.ceil(old["windows"] / 512)
    rollout = training_rollout(domain, train)

    def loss_fn(model, batch):
        return style_objective(model, batch, jitter=True, rollout=rollout)[0]

    summaries = []
    for variant, cls, name, stem, checkpoint in (
        (NEW, style.Encoder, "StyleEncoder", "style", "style_encoder.pt"),
        (
            NO_GATE,
            NoGateEncoder,
            "StyleEncoder-NoGate",
            "style_nogate",
            "style_encoder_nogate.pt",
        ),
    ):
        summary = fit(
            domain,
            name,
            stem,
            checkpoint,
            ENCODER,
            lambda cls=cls: cls(domain, mean, sigma),
            train,
            loss_fn,
            lambda model: style_validation(model, val),
            stage8_steps,
            variant,
        )
        write_json(
            dest / f"{stem}_training.json",
            dict(
                **summary,
                variant=variant,
                seed=SEED,
                device=torch.cuda.get_device_name(),
                train_counts=data["train_counts"],
                val_counts=data["val_counts"],
                train_windows=len(train[0]),
                val_windows=len(val[0]),
                prior_mean=mean.tolist(),
                prior_sigma=sigma.tolist(),
                stage8_prior_check=checks,
                protocol_scope=SCOPE,
            ),
        )
        summaries.append(summary)
    return summaries


@dataclass(frozen=True)
class ScorePaths:
    """Route evaluate_record's two input paths and its sole output separately."""

    domain: str

    @property
    def parent(self):
        return ct.ROOT / self.domain

    def __truediv__(self, name):
        if name == "samples":
            return self.parent / "conformal_handover/samples"
        if name.endswith("_scores.npz"):
            return folder(self.domain) / name
        raise ValueError(name)


STEP_METRICS = (
    "ade",
    "fde",
    "mae_s",
    "mae_d",
    "mae_psi",
    "beta_nll",
    "gaussian_nll",
    "cov_1sigma_s",
    "cov_1sigma_d",
    "cov_2sigma_s",
    "cov_2sigma_d",
    "crps",
)
HORIZONS = (1, 3, 5, 7)


def step_sums(residual, sigma, sample_nll=None):
    """Sum additive metrics and retain axis-mean NLLs for the exact split median.

    Both position NLLs omit the same Gaussian constant as Train.
    """
    distance = torch.linalg.vector_norm(residual[..., :2], dim=-1)
    standardized = residual[..., :2] / sigma
    nll = 0.5 * standardized.square() + sigma.log()
    mean_nll = nll.mean(-1)
    if sample_nll is not None:
        sample_nll[:] = mean_nll[:, HORIZONS].numpy()
    data = torch.cat(
        (
            (distance.cumsum(1) / torch.arange(1, 9)).unsqueeze(-1),
            distance.unsqueeze(-1),
            residual[..., :2].abs(),
            wrapped_heading(residual).abs().unsqueeze(-1),
            (sigma * nll).mean(-1, keepdim=True),
            mean_nll.unsqueeze(-1),
            standardized.abs() <= 1,
            standardized.abs() <= 2,
            gaussian_crps(residual[..., :2], sigma).mean(-1, keepdim=True),
        ),
        dim=-1,
    )
    return data[:, HORIZONS].sum(0, dtype=torch.float64).numpy()


@torch.inference_mode()
def audit_record(job):
    domain, split, rec = job
    assert split in ("val", "test")
    original = ct.load(domain)
    with patch.object(ct, "folder", folder):
        model = ct.load(domain)
    with np.load(ct.folder(domain) / "samples" / f"{split}_{rec:02}.npz") as z:
        h, x, y = [torch.from_numpy(z[key]) for key in ("h", "x", "target")]
    totals = np.zeros((2, len(HORIZONS), len(STEP_METRICS)))
    sample_nll = np.empty((2, len(h), len(HORIZONS)))
    for start in range(0, len(h), 4096):
        batch = slice(start, start + 4096)
        for i, predictor in enumerate((original, model)):
            mean, sd = predictor(h[batch], x[batch])
            totals[i] += step_sums(
                y[batch].double() - mean, sd.double(), sample_nll[i, batch]
            )
    with (
        patch.object(ct, "folder", ScorePaths),
        patch.object(ct, "load", lambda _: model),
    ):
        path = ct.evaluate_record(job)
    assert path.parent == folder(domain)
    return path, totals, sample_nll


def score_split(pool, domain, split, records):
    jobs = [(domain, split, rec) for rec in records]
    paths, totals, nll_blocks = zip(*pool.map(audit_record, jobs), strict=True)
    sample_nll = np.concatenate(nll_blocks, axis=1)
    del nll_blocks
    samples = sample_nll.shape[1]
    averages = np.sum(totals, axis=0) / samples
    medians = np.median(sample_nll, axis=1, overwrite_input=True)
    del sample_nll
    rows = []
    for version, metrics, median in zip(
        ("阶段 8", "M2-A"), averages, medians, strict=True
    ):
        for node, values, med in zip(HORIZONS, metrics, median, strict=True):
            rows.append(
                dict(
                    domain=domain,
                    model_version=version,
                    split=split,
                    horizon_s=fc.NODES[node] * fc.DT,
                    samples=samples,
                    **dict(zip(STEP_METRICS, values, strict=True)),
                    median_gaussian_nll=med,
                )
            )
    blocks = []
    for path in paths:
        with np.load(path) as z:
            blocks.append(z["scores"])
    values = np.concatenate(blocks)
    dest = folder(domain)
    if split == "val":
        quantiles = [
            {
                "alpha_pct": p,
                "q": fc.quantile(values[:, 0], p),
                "radius_factor": fc.quantile(values[:, 2], p),
                "box_q": fc.quantile(values[:, 4], p),
                "pairs": len(values),
            }
            for p in fc.ALPHAS
        ]
        write_json(
            dest / "calibration.json",
            {
                "domain": domain,
                "weights": ct.sha256(dest / "predictor.pt"),
                "quantiles": quantiles,
            },
        )
    else:
        with (
            patch.object(ct, "folder", folder),
            patch.object(ct, "scope_label", lambda _: SCOPE),
        ):
            ct.test_summary(domain, paths, blocks, values)
        for path in (dest / "coverage.csv", dest / "coverage_by_recording.csv"):
            frame = pd.read_csv(path, float_precision="round_trip")
            write_table(path, frame.drop(columns="evaluation", errors="ignore"))
    return rows


def coverage_comparison():
    old = pd.read_csv(
        COMPARISON / "conformal_handover/coverage.csv", float_precision="round_trip"
    )
    old = old.set_index(["domain", "alpha_pct"], verify_integrity=True)
    rows = []
    for domain in DOMAINS:
        table = pd.read_csv(
            folder(domain) / "coverage.csv", float_precision="round_trip"
        )
        assert tuple(table.alpha_pct) == fc.ALPHAS
        for row in table.itertuples():
            ref = old.loc[(domain, row.alpha_pct)]
            assert row.pairs == ref.pairs and row.parallel == ref.parallel
            delta = row.margin_m - ref.margin_m
            rows.append(
                {
                    "domain": domain,
                    "alpha_pct": row.alpha_pct,
                    "stage8_q": ref.q,
                    "m2a_q": row.q,
                    "pairs": row.pairs,
                    "stage8_coverage": ref.coverage,
                    "m2a_coverage": row.coverage,
                    "stage8_margin_m": ref.margin_m,
                    "m2a_margin_m": row.margin_m,
                    "delta_margin_m": delta,
                    "delta_margin_pct": 100 * delta / ref.margin_m,
                    "static_matched_m": row.static_matched_m,
                    "parallel": row.parallel,
                    "point": row.point,
                    "stage8_directional": ref.directional,
                    "m2a_directional": row.directional,
                    "omnidirectional": row.omnidirectional,
                    "m2a_reduction": row.reduction,
                    "stage8_selected": ref.selected,
                }
            )
    write_table(OUT / "conformal_coverage_comparison.csv", rows)


def audit_predictors(splits):
    rows = []
    with ProcessPoolExecutor(9) as pool:
        for split in ("val", "test"):
            for domain in DOMAINS:
                rows.extend(score_split(pool, domain, split, splits[domain][split]))
    write_table(OUT / "predictor_stepwise_audit.csv", rows)
    coverage_comparison()


def refresh_predictors():
    """Refit only the four predictors before opening Val for calibration and Test for audit."""
    torch.set_num_threads(1)
    assert SEED == ct.SEED == 20260926
    splits = json.loads((OUT / "splits.json").read_text())
    if splits != {domain: recording_split(domain) for domain in DOMAINS}:
        raise ValueError(
            "Frozen M2-A recording splits differ from the training protocol"
        )

    path = OUT / "convergence_summary.csv"
    rows = pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
    models = ("Predictor", "StyleEncoder", "StyleEncoder-NoGate")
    expected = {(domain, model) for domain in DOMAINS for model in models}
    if (
        len(rows) != len(expected)
        or {(r["domain"], r["model"]) for r in rows} != expected
    ):
        raise ValueError("Expected one convergence row per domain and model")
    if any(row["protocol_scope"] != SCOPE for row in rows):
        raise ValueError("Unexpected convergence summary scope")
    for i, row in enumerate(rows):
        if row["model"] == "Predictor":
            domain = row["domain"]
            rows[i] = fit_predictor(domain, splits[domain], refresh=True)
    write_table(path, rows)
    audit_predictors(splits)


VARIANTS = (RULE, OLD, NEW, NO_GATE)


@lru_cache(None)
def evaluation_encoder(domain, variant):
    if variant == OLD:
        return style.load_encoder(domain)
    cls, name = {
        NEW: (style.Encoder, "style_encoder.pt"),
        NO_GATE: (NoGateEncoder, "style_encoder_nogate.pt"),
    }[variant]
    state = torch.load(folder(domain) / name, map_location="cpu", weights_only=True)
    model = cls(domain, state["mu0"], state["sd0"])
    model.load_state_dict(state)
    return model.eval()


def benchmark_batch(task):
    """Keep the physical rollouts and seam reference together in one worker."""
    domain, jobs = task
    straight = domain == "highD"
    name = "high_batch" if straight else "curved_batch"
    simulate = getattr(pilot, name)

    def batches(*args):
        for variant in VARIANTS:
            base = policy.V1 if variant == RULE else policy.V2

            def encoder_for(dataset, variant=variant):
                assert dataset == domain
                return evaluation_encoder(dataset, variant)

            with (
                patch.object(policy, "encoder_for", encoder_for),
                patch.object(pilot, "variants", lambda _, base=base: (base,)),
            ):
                outputs = (
                    simulate(*args, variants=(base,)) if straight else simulate(*args)
                )
                for batch, actual, *values in outputs:
                    assert actual == base
                    yield batch, variant, *values

    assert RULE == policy.V1
    with patch.object(pilot, name, batches):
        return pilot.evaluate_batch((domain, "test", jobs))


def benchmark_roster(domain, split):
    """只读强制移交测试名单，避免重选窗口或混入其他录像。"""
    roster = pd.read_csv(ct.ROOT / domain / "style_takeover/forced_switch_roster_test.csv")
    if not (
        len(roster) == roster.window.nunique() == 500
        and set(roster.record) == set(split["test"])
        and roster.frame.eq(50).all()
    ):
        raise ValueError(f"{domain} 强制移交测试名单的窗口、录像或移交帧不符")
    return roster


def benchmark_batches(domain, roster):
    width = 32 if domain == "highD" else 10
    for start in range(0, len(roster), width):
        yield roster.iloc[start : start + width]


def benchmark_windows(domain, split):
    roster = benchmark_roster(domain, split)
    tasks = [(domain, batch) for batch in benchmark_batches(domain, roster)]
    with ProcessPoolExecutor(min(24, len(tasks))) as pool:
        frame = pd.DataFrame(
            row for block in pool.map(benchmark_batch, tasks) for row in block
        )
    assert len(frame) == 2000 and set(frame.variant) == set(VARIANTS)
    write_table(folder(domain) / "benchmark_a_windows.csv", frame)
    print(domain, "Benchmark A", len(frame), flush=True)


def estimates(frame, weights):
    scores = pilot.bootstrap(frame, weights)
    for name in (
        "yield_order_acc",
        "noncontact_jerk_long",
        "noncontact_jerk_lat",
        "collision_rate",
        "offroad_rate",
    ):
        values = frame[name].to_numpy(dtype=float)
        mask = np.isfinite(values)
        valid = weights[:, mask]
        scores[name] = (valid @ values[mask]) / valid.sum(1).clip(1)
    return scores


def interval(row, name, samples):
    row[name] = samples[0]
    row[name + "_lo"], row[name + "_hi"] = np.nanquantile(samples[1:], [0.025, 0.975])


def summarize_domain(domain):
    path = folder(domain) / "benchmark_a_windows.csv"
    windows = pd.read_csv(path)
    frames = {
        v: windows[windows.variant == v].sort_values("window").reset_index(drop=True)
        for v in VARIANTS
    }
    base = frames[RULE]
    records, indices = np.unique(base.record, return_inverse=True)
    counts = np.random.default_rng(SEED).multinomial(
        len(records), np.full(len(records), 1 / len(records)), 2000
    )
    weights = np.vstack((np.ones(len(base)), counts[:, indices]))
    metrics = {v: estimates(frame, weights) for v, frame in frames.items()}
    summaries, seams, audits = [], [], []
    evidence = frames[OLD].e_soc
    assert evidence.between(0, 1).all()
    for variant, frame in frames.items():
        assert len(frame) == frame.window.nunique() == 500
        assert frame[["window", "record"]].equals(base[["window", "record"]])
        if variant != RULE:
            assert frame.e_soc.equals(evidence)
        result = {"domain": domain, "variant": variant, "windows": len(frame)}
        for key, samples in metrics[variant].items():
            interval(result, key, samples)
            for ref, label in ((RULE, "rule"), (OLD, "stage8"), (NEW, "m2a")):
                interval(result, f"delta_{key}_vs_{label}", samples - metrics[ref][key])
        result["yield_cases"] = frame.yield_order_acc.count()
        summaries.append(result)
        seams.append(
            {
                "domain": domain,
                "variant": variant,
                "source": "test_forced",
                "events": len(frame),
                "max_c0_jump_m": frame.c0.max(),
                "mean_da_switch": frame.da.mean(),
                "max_da_switch": frame.peak.max(),
                "mean_dsteer_or_yaw_switch": frame.turn.mean(),
                "prefix_bitwise_equal": frame.equal.mean(),
            }
        )
        # The rule has no posterior. Group its matched windows by the same observed prefix.
        for group, mask in (("e_soc==0", evidence == 0), ("e_soc>0", evidence > 0)):
            subset = frame[mask]
            assert len(subset)
            audits.append(
                {
                    "domain": domain,
                    "variant": variant,
                    "group": group,
                    "count": len(subset),
                    "e_soc": evidence[mask].mean(),
                    "sigma": subset.sigma.mean(),
                    "prior_sigma": subset.prior_sigma.mean(),
                    "abs_mu_change": subset.abs_mu_change.mean(),
                    "ade_4s": subset.ade_4s.mean(),
                    "fde_4s": subset.fde_4s.mean(),
                }
            )
    return summaries, seams, audits


def summarize_style():
    tables = [summarize_domain(domain) for domain in DOMAINS]
    for i, name in enumerate(("benchmark_a", "seam", "observability")):
        write_table(
            OUT / f"style_{name}_comparison.csv",
            [row for results in tables for row in results[i]],
        )


def main():
    torch.set_num_threads(1)
    splits = freeze_splits()
    for domain in DOMAINS:
        for name in ("predictor.pt", "style_encoder.pt", "style_encoder_nogate.pt"):
            path = folder(domain) / name
            if path.exists():
                raise FileExistsError(path)
    summaries = []
    with ProcessPoolExecutor(22) as pool:
        for domain in DOMAINS:
            data = style_data(domain, splits[domain], pool)
            summaries.append(fit_predictor(domain, splits[domain]))
            summaries.extend(fit_encoders(domain, data))
    write_table(OUT / "convergence_summary.csv", summaries)
    audit_predictors(splits)
    for domain in DOMAINS:
        benchmark_windows(domain, splits[domain])
    summarize_style()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-predictors",
        action="store_true",
        help="Refresh Predictor checkpoints and audits using the frozen M2-A splits",
    )
    if parser.parse_args().refresh_predictors:
        refresh_predictors()
    else:
        main()
