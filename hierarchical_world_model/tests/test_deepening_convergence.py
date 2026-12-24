"""Convergence split, checkpoint, objective and evidence contracts."""

import json
import math
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from hierarchical_world_model.comparison import deepening_convergence as m


@pytest.mark.parametrize("domain, width", [("highD", 32), ("rounD", 10)])
def test_benchmark_batches_preserve_frozen_order(domain, width, tmp_path, monkeypatch):
    monkeypatch.setattr(m.ct, "ROOT", tmp_path)
    path = tmp_path / domain / "style_takeover/forced_switch_roster_test.csv"
    path.parent.mkdir(parents=True)
    split = {"test": [3, 5]}
    rows = pd.DataFrame({"window": range(499, -1, -1), "record": [3, 5] * 250, "frame": 50})
    rows.to_csv(path, index=False)
    batches = list(m.benchmark_batches(domain, m.benchmark_roster(domain, split)))
    assert all(len(batch) == width for batch in batches[:-1])
    assert len(batches[-1]) == (len(rows) % width or width)
    pd.testing.assert_frame_equal(pd.concat(batches), rows)
    for column, value in (("record", 6), ("window", 0), ("frame", 51)):
        invalid = rows.copy()
        invalid.loc[0, column] = value
        invalid.to_csv(path, index=False)
        with pytest.raises(ValueError, match=domain):
            m.benchmark_roster(domain, split)


@pytest.mark.parametrize(
    "domain, sizes",
    [
        ("highD", (36, 6, 9, 9)),
        ("exiD", (54, 10, 14, 15)),
        ("rounD", (12, 3, 3, 4)),
        ("inD", (17, 4, 6, 6)),
    ],
)
def test_recording_partition(domain, sizes):
    original = m.ct.partition(domain)
    split = m.recording_split(domain)
    groups = [split[key] for key in ("train_fit", "train_es", "val", "test")]
    assert tuple(map(len, groups)) == sizes
    assert all(set(a).isdisjoint(b) for a, b in combinations(groups, 2))
    assert set(groups[0]) | set(groups[1]) == set(original["train"])
    for key in ("train", "val", "test"):
        assert split[key] == original[key]
    shuffled = original["train"].copy()
    np.random.default_rng([20260926, m.DOMAINS.index(domain)]).shuffle(shuffled)
    assert groups[0] + groups[1] == shuffled


def sample():
    rng = torch.Generator().manual_seed(1234)
    history = torch.rand(6, 10, 11, generator=rng)
    context = torch.zeros(6, 4)
    context[1::2, 0] = 1
    gates = torch.ones(6, 3)
    gates[:, 2] = 0
    labels = torch.rand(6, 20, 21, generator=rng)
    labels[:, :, 6:8] = labels[:, :, 6:8].round()
    return history, context, gates, labels


def make_encoder(cls):
    return cls("rounD", np.zeros((2, 6)), np.full((2, 6), 0.5))


@pytest.mark.parametrize("cls", [m.style.Encoder, m.NoGateEncoder])
def test_deterministic_validation(cls, monkeypatch):
    encoder = make_encoder(cls)
    data = sample()

    def forbidden(*args):
        pytest.fail("Validation must neither jitter nor sample")

    monkeypatch.setattr(m.st, "jitter", forbidden)
    monkeypatch.setattr(torch, "randn_like", forbidden)
    state = torch.random.get_rng_state()
    first = m.style_validation(encoder, data)
    second = m.style_validation(encoder, data)
    assert torch.equal(state, torch.random.get_rng_state())
    assert first == second and np.isfinite(list(first.values())).all()
    assert first["val_total"] == pytest.approx(
        first["val_motion"] + first["val_bce"] + 0.05 * first["val_kl"]
    )


def test_no_social_evidence_inference(monkeypatch):
    encoder = make_encoder(m.style.Encoder)
    without = make_encoder(m.NoGateEncoder)
    with torch.no_grad():
        encoder.head[-1].weight.zero_()
        encoder.head[-1].bias.fill_(1)
    without.load_state_dict(encoder.state_dict(), strict=True)
    history, context, gates, _ = sample()
    vehicle = context[:, 0].long()
    mean, sd = encoder(history, context, gates)
    assert torch.equal(mean[:, 5], encoder.mu0[vehicle, 5])
    assert torch.equal(sd[:, 5], encoder.sd0[vehicle, 5])
    mean, sd = without(history, context, gates)
    assert (mean[:, 5] != without.mu0[vehicle, 5]).all()
    assert (sd[:, 5] < without.sd0[vehicle, 5]).all()
    inputs = [array[0].numpy() for array in (history, context, gates)]
    monkeypatch.setattr(m.policy, "encoder_for", lambda domain: without)
    _, (evidence, sigma, prior, drift) = m.policy.infer("rounD", inputs, 0.0)
    assert evidence == 0.0 and sigma < prior and drift > 0


@pytest.mark.parametrize("budget", [m.PREDICTOR, m.ENCODER])
def test_step_limits_and_single_extension(budget):
    assert budget.rate(1, budget.maximum) == 0.01 * budget.lr
    assert budget.rate(budget.warmup, budget.maximum) == budget.lr
    for limit in (budget.maximum, budget.extension):
        assert budget.rate(limit, limit) == 1e-5
    assert not budget.stop(budget.minimum - 1, 8)
    assert not budget.stop(budget.minimum, 7)
    assert budget.stop(budget.minimum, 8)
    limits = dict(limit=budget.maximum, effective_limit=budget.maximum)
    assert not budget.extend(budget.minimum, False, **limits)
    assert not budget.extend(budget.maximum, True, **limits)
    assert budget.extend(budget.maximum, False, **limits)
    assert not budget.extend(
        budget.extension,
        False,
        limit=budget.extension,
        effective_limit=budget.extension,
    )


@pytest.mark.parametrize(
    "domain,samples,steps,epochs,limit",
    [
        ("highD", 1540603, 377, 21, 7917),
        ("exiD", 859822, 420, 19, 7980),
        ("rounD", 131737, 129, 62, 7998),
        ("inD", 59011, 116, 68, 7888),
    ],
)
def test_predictor_full_epochs(domain, samples, steps, epochs, limit):
    budget = m.PREDICTOR
    assert math.ceil(samples / budget.batch(domain)) == steps
    assert budget.epoch_plan(8000, steps) == (epochs, limit)
    assert 6000 <= limit == epochs * steps <= 8000
    assert budget.rate(limit, limit) == 1e-5
    assert budget.extend(limit, False, limit=8000, effective_limit=limit)
    assert not budget.extend(limit, True, limit=8000, effective_limit=limit)
    assert not budget.extend(limit - steps, False, limit=8000, effective_limit=limit)
    _, extended = budget.epoch_plan(12000, steps)
    assert extended % steps == 0
    assert not budget.extend(extended, False, limit=12000, effective_limit=extended)


def test_epoch_alignment_preserves_minimum_and_encoder_schedule():
    assert m.PREDICTOR.epoch_plan(8000, 4500) == (2, 8000)
    assert m.ENCODER.epoch_plan(5000, 94) == (54, 5000)


def test_convergence_boundaries():
    assert m.convergence([5, 4, 3, 1, 2], 4) == (np.inf, True)
    assert m.convergence([5, 4, 3, 2, 1], 5) == (np.inf, False)
    assert m.convergence([200, 202, 201, 200, 199, 200], 5) == (0.5, False)
    improvement, passed = m.convergence([-100, -100, -100, -100, -100, -100.4], 6)
    assert improvement == pytest.approx(0.4) and passed
    assert m.convergence([10, 9, 8, 7, 6, 5], 6) == (50, False)


def test_gaussian_crps_linear_tails_and_finite_at_scale_floor():
    errors = torch.tensor([0, -0.01, 0.1, -75, 75, -144, 144, 150], dtype=torch.float32)
    scales = torch.full_like(errors, m.fc.FLOOR)
    scores = m.gaussian_crps(errors, scales)
    assert torch.isfinite(scores).all() and (scores >= 0).all()
    assert scores[0].item() == pytest.approx(
        m.fc.FLOOR * (math.sqrt(2) - 1) / math.sqrt(math.pi)
    )
    torch.testing.assert_close(
        scores[3:], errors[3:].abs() - scales[3:] / math.sqrt(math.pi)
    )
    assert (scores[-1] - scores[4]).item() == pytest.approx(75)


def test_gaussian_crps_selects_true_subunit_scale():
    # Deterministic Gaussian quadrature for residuals drawn from N(0, 0.04**2).
    nodes, weights = np.polynomial.hermite.hermgauss(64)
    weights = torch.from_numpy(weights / math.sqrt(math.pi))
    errors = torch.from_numpy(nodes * math.sqrt(2) * 0.04)
    scales = torch.tensor([0.03, 0.039, 0.04, 0.041, 0.1, 0.35], dtype=torch.float64)[
        :, None
    ]
    crps = m.gaussian_crps(errors, scales) @ weights
    assert crps[2].item() == pytest.approx(0.04 / math.sqrt(math.pi))
    assert (crps[2] < crps[[0, 1, 3, 4, 5]]).all()
    beta = (scales * (0.5 * (errors / scales).square() + scales.log())) @ weights
    assert beta[-1] < beta[2]


class FixedPredictor(torch.nn.Module):
    def forward(self, mean, scale):
        return mean, scale


def test_predictor_wraps_heading_and_detaches_beta_weight():
    target = torch.zeros(2, 8, 3, dtype=torch.float64)
    target[0, :, 2] = 2 * math.pi
    target[1, :, 2] = -2 * math.pi
    scale = torch.full_like(target[..., :2], 0.04, requires_grad=True)
    loss = m.predictor_loss(FixedPredictor(), (torch.zeros_like(target), scale, target))
    assert loss.item() == pytest.approx(0.04 * math.log(0.04))
    loss.backward()
    torch.testing.assert_close(scale.grad, torch.full_like(scale, 1 / scale.numel()))


def test_predictor_validation_uses_all_samples_and_wrapped_heading():
    # The two outliers form a separate block. The middle ranks have NLLs 0 and 0.5.
    target = torch.zeros(8194, 8, 3, dtype=torch.float64)
    target[4097:, 7, 0] = 4
    target[-2:, 7, 0] = 144
    target[:, :, 2] = 2 * math.pi - 0.2
    scale = torch.ones_like(target[..., :2])
    data = torch.zeros_like(target), scale, target
    model = FixedPredictor()
    scores = m.predictor_validation(model, data)
    crps = m.gaussian_crps(target[..., :2], scale).mean().item()
    assert scores == pytest.approx(
        dict(
            es_loss=crps + 0.01,
            es_crps=crps,
            es_mae_psi=0.2,
            es_ade_16=(4095 * 4 + 2 * 144) / (8194 * 8),
            es_med_nll=0.25,
            es_beta_nll=m.predictor_loss(model, data).item(),
        )
    )


def test_stepwise_distances_and_likelihood():
    error = torch.zeros(1, 8, 3, dtype=torch.float64)
    error[0, 1] = torch.tensor([3, 4, 1])
    sigma = torch.full((1, 8, 2), 2.0)
    values = m.step_sums(error, sigma.double())
    assert values[:, 0] == pytest.approx([2.5, 1.25, 5 / 6, 5 / 8])
    assert values[:, 1] == pytest.approx([5, 0, 0, 0])
    assert values[0, 2:5] == pytest.approx([3, 4, 1])
    assert values[0, 6] == pytest.approx(25 / 16 + np.log(2))
    assert values[0, 5] == pytest.approx(2 * values[0, 6])
    assert values[0, 7:11] == pytest.approx([0, 0, 1, 1])
    expected = sum(
        z * math.erf(z / math.sqrt(2))
        + (math.sqrt(2) * math.exp(-(z**2) / 2) - 1) / math.sqrt(math.pi)
        for z in (1.5, 2.0)
    )
    assert values[0, m.STEP_METRICS.index("crps")] == pytest.approx(expected)


def test_split_medians_pool_samples_across_recordings(tmp_path, monkeypatch):
    def audit(job):
        _, _, rec = job
        path = tmp_path / f"val_{rec}_scores.npz"
        np.savez(path, scores=np.ones((100, 5)))
        offsets = [100] if rec == 1 else [0, 2, 4]
        residual = torch.zeros(len(offsets), 8, 3, dtype=torch.float64)
        residual[:, m.HORIZONS, 0] = residual.new_tensor(offsets)[
            :, None
        ] * torch.arange(1, 5)
        nll = np.empty((2, len(offsets), 4))
        sums = [
            m.step_sums(residual * factor, torch.ones_like(residual[..., :2]), nll[i])
            for i, factor in enumerate((1, 2))
        ]
        return path, sums, nll

    monkeypatch.setattr(m, "audit_record", audit)
    monkeypatch.setattr(m, "folder", lambda domain: tmp_path)
    (tmp_path / "predictor.pt").write_bytes(b"fixture")
    rows = m.score_split(SimpleNamespace(map=map), "highD", "val", [1, 2])
    assert len(rows) == 8
    for row in rows:
        factor = {"阶段 8": 1, "M2-A": 2}[row["model_version"]]
        multiplier = factor * row["horizon_s"] / 0.4
        assert row["samples"] == 4
        assert row["median_gaussian_nll"] == pytest.approx(2.5 * multiplier**2)
        assert row["gaussian_nll"] == pytest.approx(10020 / 16 * multiplier**2)


def test_refresh_only_replaces_predictors(tmp_path, monkeypatch):
    splits = {domain: {"train_fit": [1], "train_es": [2]} for domain in m.DOMAINS}
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    path = tmp_path / "convergence_summary.csv"
    models = ("Predictor", "StyleEncoder", "StyleEncoder-NoGate")
    rows = [
        f"{domain},{model},0.012345678901234567,{m.SCOPE}"
        for domain in m.DOMAINS
        for model in models
    ]
    path.write_text("domain,model,best_loss,protocol_scope\n" + "\n".join(rows) + "\n")
    trained = []

    def fit(domain, split, *, refresh):
        assert refresh and split == splits[domain]
        trained.append(domain)
        return dict(domain=domain, model="Predictor", best_loss=0.03)

    def audit(frozen):
        assert trained == list(m.DOMAINS) and frozen == splits

    monkeypatch.setattr(m, "OUT", tmp_path)
    monkeypatch.setattr(m.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(m, "recording_split", splits.__getitem__)
    monkeypatch.setattr(m, "fit_predictor", fit)
    monkeypatch.setattr(m, "audit_predictors", audit)
    m.refresh_predictors()
    updated = path.read_text().splitlines()[1:]
    assert [r for r in updated if "Style" in r] == [r for r in rows if "Style" in r]
    assert updated[::3] == [f"{d},Predictor,0.03,{m.SCOPE}" for d in m.DOMAINS]


def test_score_paths_separate_sealed_inputs_and_outputs():
    for domain in m.DOMAINS:
        paths = m.ScorePaths(domain)
        assert paths / "samples" == m.ct.folder(domain) / "samples"
        assert paths.parent == m.ct.folder(domain).parent
        assert paths / "val_01_scores.npz" == m.folder(domain) / "val_01_scores.npz"
        with pytest.raises(ValueError):
            paths / "predictor.pt"


@pytest.mark.parametrize("domain", ["highD", "exiD", "rounD", "inD"])
def test_benchmark_encoder_scope(domain, monkeypatch):
    original = m.policy.encoder_for, m.pilot.variants
    name = "high_batch" if domain == "highD" else "curved_batch"
    calls = []

    def fake_batch(jobs, split, *args, variants=None):
        assert split == "test"
        (source,) = variants or m.pilot.variants(domain)
        if source == m.policy.V2:
            calls.append(m.policy.encoder_for(domain))
        yield 0, source

    def evaluate(task):
        dataset, split, jobs = task
        assert dataset == domain
        return [v for _, v in getattr(m.pilot, name)(jobs, split)]

    monkeypatch.setattr(
        m, "evaluation_encoder", lambda dataset, variant: (dataset, variant)
    )
    monkeypatch.setattr(m.pilot, name, fake_batch)
    monkeypatch.setattr(m.pilot, "evaluate_batch", evaluate)
    assert m.benchmark_batch((domain, None)) == list(m.VARIANTS)
    assert calls == [(domain, v) for v in (m.OLD, m.NEW, m.NO_GATE)]
    assert original == (m.policy.encoder_for, m.pilot.variants)
    assert getattr(m.pilot, name) is fake_batch
