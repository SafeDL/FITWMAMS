"""CPU 合成场景覆盖匹配验收、断点与统计，不构造 GPU 模型或物理世界。"""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from ads.comparison import matched_scale_repair_eval as matched
from ads.comparison.highD import support306_retrain as support

STUDIES = (matched.ROUND, support.STUDY)


class Noise:
    def __init__(self, identity):
        self.identity = identity

    def as_dict(self):
        return {"noise": self.identity}


class Source:
    def __init__(self, domain, prior, stream):
        self.domain, self.prior = domain, prior
        self.rng = np.random.default_rng(stream)
        self.index = self.draws = self.generation_physics_steps = 0
        self.rejections = []

    def sample(self, n=None):
        if n is None:
            i = self.draws
            self.draws += 1
            return (i, self.rng.random()), f"root-{self.prior}-{i}"
        start = self.index
        self.index += n
        self.generation_physics_steps += n * 149
        return [
            SimpleNamespace(
                purpose="final_test",
                instance_hash=f"item-{self.prior}-{i}",
                root_sample_id=f"root-{self.prior}-{i}",
                source_metadata={"prior_draw_index": i},
                event=SimpleNamespace(
                    exogenous_state=Noise(f"noise-{self.prior}-{i}"), soft_reference=i
                ),
            )
            for i in range(start, self.index)
        ]

    def prepare(self, latent, row, meter):
        i, risk = latent
        meter.paid["background"] = 149
        meta = dict(
            root_id=row["root_id"],
            instance_id=f"item-{self.prior}-{i}",
            physical_key=f"physical-{self.prior}-{i}",
            reference_identity=f"noise-{self.prior}-{i}",
            policy_random_id=row["root_id"],
            policy_mode="development",
            policy_seed=0,
        )
        row.update(
            **meta,
            risk=risk,
            root_sha256=meta["physical_key"],
            exogenous_sha256=meta["reference_identity"],
        )
        return meta, SimpleNamespace(routes=(), anchors=(), physical=(), activity=()), None


def capture(self, items, arm):
    for item in reversed(items):
        if self.domain == "highD":
            key = uid = item.instance_hash
            alg = "carl"
        else:
            uid, key = item[0]["instance_id"], item[0]["root_id"]
            alg = "diffusion_planner"
        i = int(uid.split("-")[-1])
        updated = arm in ("306", "463")
        collision = i in ((3, 7) if updated else (1, 2, 3, 6))
        offroad = updated and i == 4
        row = dict.fromkeys(matched.stage.METRICS, 0)
        row.update(
            instance=uid,
            steps=149,
            violation=collision or offroad,
            collision=collision,
            offroad=offroad,
            causal_class="social_game",
            world_valid_prefix=i != 6,
            truncated=i == 7,
            min_ttc=np.inf,
            progress_m=12.5 if updated else 14.0,
            policy_stream=matched.PolicyRandomContext(alg, 20260926, "final_test", key).identity,
        )
        yield row


@pytest.fixture
def synthetic(monkeypatch):
    def frozen(domain):
        fields = {key: set() for key in matched.exclusions.FIELDS}
        forbidden = {"item-tail-0", "item-natural-0"}
        return matched.exclusions.Exclusions(
            fields, forbidden, {"domains": {domain: {"sha256": "locked"}}}
        )

    monkeypatch.setattr(matched.exclusions, "load_exclusions", frozen)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock L4")
    monkeypatch.setattr(matched.intake, "CORE", 7)
    monkeypatch.setattr(matched.intake, "BATCH", 3)
    monkeypatch.setattr(matched, "source_for", Source)
    controls = matched.intake.controls
    monkeypatch.setattr(
        controls.high, "physical", lambda it: it.instance_hash.replace("item", "physical")
    )
    monkeypatch.setattr(controls.high, "array_hash", lambda x, _: x.get("noise", "ref"))
    monkeypatch.setattr(controls.high, "probe_risk", lambda values: [0.9] * len(values))
    monkeypatch.setattr(controls, "decode", lambda domain, it, obs: it)
    monkeypatch.setattr(
        matched, "weights", lambda study, _: {a: "digest-" + a for a in matched.ARMS[study]}
    )
    monkeypatch.setattr(matched.traffic, "integrated_world", lambda d: nullcontext())
    monkeypatch.setattr(matched.traffic, "flow_decoder_graph", lambda *args: nullcontext())
    monkeypatch.setattr(matched.stage.models, "policy", lambda *args: object())
    monkeypatch.setattr(matched.training, "load_policy", lambda *args: object())
    monkeypatch.setattr(matched.training.high, "policy", lambda *args: object())
    monkeypatch.setattr(
        matched.PairedExecutor, "capture", lambda self, items, arm: list(capture(self, items, arm))
    )


@pytest.mark.parametrize("study", STUDIES)
def test_admit_resume_four_arm_pairing(synthetic, tmp_path, study, monkeypatch):
    pool, out = tmp_path / "pool", tmp_path / "eval"
    replace = matched.os.replace

    def interrupt(src, dest):
        if dest.name == "001.pkl.gz":
            raise InterruptedError
        replace(src, dest)

    for prior in matched.audit.PRIORS:
        with monkeypatch.context() as patch:
            patch.setattr(matched.os, "replace", interrupt)
            with pytest.raises(InterruptedError):
                matched.admit(study, prior, 7, 3, pool)
        first = pool / prior / "000.pkl.gz"
        assert (pool / prior / "001.pkl.pending.gz").exists()
        digest = matched.sha256(first)
        matched.admit(study, prior, 7, 3, pool)
        assert matched.sha256(first) == digest
        frame = pd.read_csv(pool / prior / "admission.csv.gz")
        assert frame.proposal_index.tolist() == list(range(8))
        assert frame.admitted.tolist() == [False] + [True] * 7
        assert frame.reason[0] == "identity_overlap"
        assert frame.loc[frame.admitted, "overlap_count"].eq(0).all()
        spec = matched.read(pool / "protocol.json")
        stream = matched.seed("matched_scale_repair_pool", study, matched.domain_of(study), prior)
        assert spec["streams"][prior] == stream
        if study == matched.ROUND:
            np.testing.assert_allclose(frame.risk, np.random.default_rng(stream).random(8))
    for prior in matched.audit.PRIORS:
        with monkeypatch.context() as patch:
            patch.setattr(matched.os, "replace", interrupt)
            with pytest.raises(InterruptedError):
                matched.eval_weights(study, prior, pool, out)
        first = out / prior / "000.pkl.gz"
        digest = matched.sha256(first)
        matched.eval_weights(study, prior, pool, out)
        assert matched.sha256(first) == digest
        assert not list((out / prior).glob("*.pending.gz"))
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "get_device_name", lambda: "mock 4090 D")
        matched.eval_weights(study, "tail", pool, out)
    matched.summarize(study, pool, out)
    summary = pd.read_csv(out / "supplementary_paired.csv")
    assert len(summary) == 18 and summary.table.str.contains("补充材料独立验证表").all()
    assert set(summary[summary.primary].control) == {matched.ARMS[study][-2]}
    assert set(summary.policy.astype(str)) == {matched.ARMS[study][-1]}
    row = summary[summary.primary & summary.endpoint.eq("violation")].iloc[0]
    assert (row.pairs, row.invalid, row.truncated, row.common_safe_pairs) == (5, 1, 1, 1)
    assert row.safe_progress_change_m == -1.5
    assert row.difference_pp == -20 and row.relative_change_pct == pytest.approx(-100 / 3)
    for key, value in matched.audit._statistics(5, 3, 2, 2, 1).items():
        assert row[key] == pytest.approx(value)
    cost = pd.read_csv(out / "cost.csv")
    assert cost.ads_steps.tolist() == [7 * 4 * 149] * 2
    assert cost.background_steps.tolist() == [8 * 149] * 2
    assert not cost.nonfinite_count.any()
    assert cost.gpu_family.tolist() == ["mock L4", "mock L4"]
    mixed_out = tmp_path / "mixed_eval"
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "get_device_name", lambda: "mock 4090 D")
        for prior in matched.audit.PRIORS:
            matched.eval_weights(study, prior, pool, mixed_out)
    matched.summarize(study, pool, mixed_out)
    mixed_cost = pd.read_csv(mixed_out / "cost.csv")
    assert mixed_cost.gpu_family.tolist() == ["mock 4090 D+mock L4", "mock 4090 D+mock L4"]
    sharded_out = tmp_path / "sharded_eval"
    for prior in matched.audit.PRIORS:
        matched.eval_weights(study, prior, pool, sharded_out, batch_mod="1/2")
        assert not (sharded_out / prior / "seal.json").exists()
        assert (sharded_out / prior / "001.pkl.gz").exists()
        assert not (sharded_out / prior / "000.pkl.gz").exists()
        matched.eval_weights(study, prior, pool, sharded_out, batch_mod="0/2")
        assert not (sharded_out / prior / "seal.json").exists()
        matched.eval_weights(study, prior, pool, sharded_out, batch_mod="0/1")
        assert (sharded_out / prior / "seal.json").exists()
    matched.summarize(study, pool, sharded_out)
    sharded_summary = pd.read_csv(sharded_out / "supplementary_paired.csv")
    pd.testing.assert_frame_equal(sharded_summary, summary)
    with monkeypatch.context() as patch:
        patch.setattr(
            matched, "weights", lambda study, _: {a: "other-" + a for a in matched.ARMS[study]}
        )
        with pytest.raises(ValueError):
            matched.eval_weights(study, "tail", pool, out)
    with first.open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises((ValueError, AssertionError, OSError)):
        matched.summarize(study, pool, out)


def test_train_receipt_and_draws(tmp_path, monkeypatch):
    roster = pd.DataFrame({"root_id": [f"r{i}" for i in range(306)]})
    path = tmp_path / "roster.csv"
    roster.to_csv(path, index=False)
    pool = [([None, None], 1)] * 306
    monkeypatch.setattr(
        support, "select_support306", lambda: (roster, {"original_mean_exposure": 2000 / 348})
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock L4")
    monkeypatch.setattr(matched.traffic, "integrated_world", lambda d: nullcontext())
    monkeypatch.setattr(support.training, "load_multistep_pool", lambda *args: pool)

    def save(planner, dest, cases):
        assert planner == "carl" and cases is pool
        dest.mkdir()
        draws = list(support.training.fit.draws(cases, 8, 250))
        log = [dict(update=i, correction=1.0, seconds=i) for i in range(1, 251)]
        support.training.fit.save(dest, {"x": torch.zeros(1, device="cpu")}, draws, log)

    monkeypatch.setattr(support.high, "train", save)
    dest = tmp_path / "training"
    receipt = support.train(path, dest)
    assert receipt["weight_sha256"] == matched.sha256(dest / "weights.pth")
    assert receipt["protocol"] == matched.sha256(dest / "protocol.json")
    assert receipt["correction_draws"] == 2000 and receipt["keep_draws"] == 4000
    assert receipt["min_exposure"] == 6 and receipt["max_exposure"] == 7
    assert receipt["mean_exposure"] == pytest.approx(2000 / 306)
    assert receipt["attribution"] == support.BOUNDARY and receipt["checkpoint"] == "last"
    assert matched.weights(support.STUDY, dest / "weights.pth")["306"] == receipt["weight"]
    with pytest.raises(FileExistsError):
        support.train(path, dest)
    roster.iloc[::-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="有序名单"):
        support.train(path, tmp_path / "changed")


def test_reject_mixed_identity_and_nonfinite():
    assert matched.nonfinite_count({"min_ttc": np.inf, "progress_m": np.nan}) == 1
    assert matched.nonfinite_count({"min_ttc": np.inf, "risk": 0.0}) == 0
    rows = [
        dict.fromkeys(matched.FIELDS, "a") | {"policy": arm} for arm in matched.ARMS[matched.ROUND]
    ]
    rows[-1]["policy_stream"] = "other"
    with pytest.raises(ValueError, match="随机流"):
        list(matched.paired_statistics(matched.ROUND, "tail", pd.DataFrame(rows)))


def test_output_guards(tmp_path):
    for path in (
        tmp_path / "acceptance",
        support.selection.selection_dir("carl"),
        support.ROOT / matched.ROUND / "pool",
    ):
        with pytest.raises(ValueError):
            support.check_output(path, support.STUDY)
    with pytest.raises(ValueError):
        matched.admit(matched.ROUND, "tail", 5, 5, support.ROOT / matched.ROUND / "pool")
    with pytest.raises(ValueError, match="support306-weights"):
        matched.weights(support.STUDY, None)


def test_cross_prior_overlap_and_missing_batch(synthetic, tmp_path, monkeypatch):
    pool = tmp_path / "pool"
    matched.admit(support.STUDY, "tail", 7, 3, pool)
    high = matched.intake.controls.high
    physical = high.physical
    monkeypatch.setattr(
        high,
        "physical",
        lambda it: "physical-tail-1" if it.instance_hash == "item-natural-1" else physical(it),
    )
    matched.admit(support.STUDY, "natural", 7, 3, pool)
    rows = pd.read_csv(pool / "natural/admission.csv.gz")
    assert rows.reason[1] == "identity_overlap"
    assert rows.admitted.sum() == 7 and len(rows) == 9
    (pool / "tail/001.pkl.gz").unlink()
    with pytest.raises(ValueError, match="缺批"):
        matched.admit(support.STUDY, "tail", 7, 3, pool)


def test_cannot_publish_smoke(synthetic, tmp_path):
    pool = tmp_path / "pool"
    for prior in matched.audit.PRIORS:
        matched.admit(matched.ROUND, prior, 3, 3, pool)
        if prior == "tail":
            with pytest.raises(FileNotFoundError):
                matched.eval_weights(matched.ROUND, prior, pool, tmp_path / "eval")
    matched.eval_weights(matched.ROUND, "tail", pool, tmp_path / "eval")
    with pytest.raises(ValueError, match="缩小规模"):
        matched.summarize(matched.ROUND, pool, tmp_path / "eval")
