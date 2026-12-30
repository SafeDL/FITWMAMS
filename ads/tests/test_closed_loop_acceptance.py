"""冻结验收、配对归因、交通世界切换与图件契约。"""

import json
import re
from contextlib import contextmanager, nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ads.common import counterfactual_world as traffic
from ads.comparison import acceptance_power
from ads.comparison import closed_loop_acceptance as study
from ads.comparison import closed_loop_acceptance_report as report
from ads.comparison import closed_loop_figures as figures
from ads.comparison import cross_world_robustness as cross
from ads.comparison.protocol import ADS, sha256
from tools import figure_paths


def test_retired_checkpoint_only_for_sealed_reports(tmp_path, monkeypatch):
    group, name = "carl", study.OFFLINE
    root = tmp_path / "closed_loop"
    dest = root / "training" / name
    dest.mkdir(parents=True)
    protocol = dest.parent / "protocol.json"
    protocol.write_text("{}")
    weights = dest / "weights.pth"
    weights.write_bytes(b"original")
    digest = sha256(weights)
    receipt = dict(
        group=group, candidate=name, selected=32, weight=digest, weight_sha256=digest,
        protocol=sha256(protocol), shield=False, all_finite=True,
        updates=study.training.UPDATES["highD"],
    )
    path = dest / "receipt.json"
    path.write_text(json.dumps(receipt))
    pd.DataFrame([receipt]).to_csv(root / "training_summary.csv", index=False)
    monkeypatch.setattr(study, "TABLES", tmp_path)
    monkeypatch.setattr(study, "baseline_weights", lambda _: {})
    monkeypatch.setattr(study, "names", lambda _: (name,))
    monkeypatch.setattr(study.training, "training", lambda _: dest.parent)
    monkeypatch.setattr(study.training, "CANDIDATES", (name,))
    assert study.weights(group) == {name: digest}
    weights.write_bytes(b"changed")
    with pytest.raises(AssertionError):
        study.weights(group, required=())
    weights.unlink()
    assert study.weights(group, required=()) == {name: digest}
    with pytest.raises(FileNotFoundError):
        study.weights(group)
    with pytest.raises(FileNotFoundError):
        study.policy(group, name)
    path.write_text(json.dumps(dict(receipt, weight="changed", weight_sha256="changed")))
    with pytest.raises(ValueError, match="训练回执"):
        study.weights(group, required=())


def test_cross_world_verification_never_simulates_missing_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(cross, "panel_ids", lambda _: (("a",), {"a": "root"}, "digest"))
    monkeypatch.setattr(cross, "get_context", lambda *_: pytest.fail("只读复核禁止启动仿真"))
    with pytest.raises(FileNotFoundError, match="封存批次"):
        cross._execute("carl", "Base", "weight", 1, 1, tmp_path, verify=True)
    assert not list(tmp_path.iterdir())


def _scenes(n):
    return pd.DataFrame(
        {
            "root_id": [f"{i:04d}" for i in range(n)],
            "prior": "tail",
            "policy": "Base",
            "risk_band": "B1",
            "causal_class": traffic.CAUSAL_CLASSES[0],
            "world_valid_prefix": True,
            "truncated": False,
            "violation": False,
            "collision": False,
            "offroad": False,
            "progress_m": np.arange(n, dtype=float),
        }
    )


def test_base_anchors_joint_and_marginal_strata():
    cells = [cell for i, cell in enumerate(traffic.CELLS, 1) for _ in range(i)]
    base = _scenes(len(cells))
    base["risk_band"], base["causal_class"] = zip(*cells, strict=True)
    adaptive = base.assign(
        policy=figures.ADAPTIVE, causal_class=traffic.CAUSAL_CLASSES[-1]
    )
    adaptive.loc[0, ["violation", "offroad"]] = True
    offline = base.assign(
        policy=figures.OFFLINE, causal_class=traffic.CAUSAL_CLASSES[1]
    )
    offline.loc[1, ["violation", "collision"]] = True
    _, strata = report.effects(pd.concat([base, adaptive, offline.iloc[::-1]]))
    subset = strata.query("endpoint == 'violation' and contrast == 'curation'")
    assert subset.anchor_policy.eq("Base").all()
    assert subset.groupby("stratum_type").roots.sum().to_dict() == dict.fromkeys(
        ("joint_12", "m1_marginal", "m2_marginal"), len(cells)
    )
    joint = subset[subset.stratum_type.eq("joint_12")].set_index(
        ["risk_band", "causal_class"]
    )
    assert joint.roots.to_dict() == {cell: i for i, cell in enumerate(traffic.CELLS, 1)}
    assert joint.at[cells[0], "eliminated"] == joint.at[cells[1], "added"] == 1
    assert subset.query("stratum_type=='m2_marginal'").roots.tolist() == [
        15,
        18,
        21,
        24,
    ]
    assert subset.query("stratum_type=='m1_marginal'").roots.tolist() == [10, 26, 42]


def test_worst_bound_uses_union_and_common_safe_progress():
    base = _scenes(200)
    candidate = base.assign(policy=figures.OFFLINE, progress_m=base.progress_m + 2)
    base.loc[:24, ["violation", "collision"]] = True
    base.loc[25:36, "world_valid_prefix"] = False
    candidate.loc[31:44, "truncated"] = True
    candidate.loc[45, ["violation", "offroad"]] = True
    row = report.paired_effect(base, candidate, "violation")
    assert row["pairs"] == 180 and row["missing_pairs"] == 20
    assert row["high99"] == acceptance_power.paired_bounds(1, 25, 180)[1] < 0
    assert row["worst_high99"] == acceptance_power.paired_bounds(21, 25, 200)[1] > 0
    assert row["pair_safe"] == 154 and row["safe_progress_change_m"] == 2
    table, _ = report.effects(pd.concat([base, candidate]))
    assert not table.primary_pass.any()
    base.world_valid_prefix = True
    candidate.truncated = False
    tail = pd.concat([base, candidate])
    table, _ = report.effects(pd.concat([tail, tail.assign(prior="natural")]))
    assert table[table.primary_pass][["prior", "endpoint"]].values.tolist() == [
        ["tail", "violation"]
    ]


@pytest.mark.parametrize("high,worst", [(0.0, -0.1), (-0.1, 0.0)])
def test_strict_primary_gate(monkeypatch, high, worst):
    base = _scenes(1)
    monkeypatch.setattr(
        report, "paired_effect", lambda *args: {"high99": high, "worst_high99": worst}
    )
    totals, _ = report.effects(pd.concat([base, base.assign(policy=figures.OFFLINE)]))
    assert not totals.primary_pass.any()


def test_protocol_and_smoke_boundaries(tmp_path):
    assert sum(len(study.names(g)) for g in study.GROUPS) == 38
    assert sum(len(cross.names(g)) for g in study.GROUPS) == 23
    for group in study.GROUPS:
        assert set(cross.names(group)) <= set(study.names(group))
        assert ("matched_keep" in study.names(group)) == (group in ("rounD", "inD"))
        assert ("DP-B" in study.names(group)) == (group == "diffusion_planner")
    with pytest.raises(ValueError):
        study.run(["inD"], ADS, 1, True)
    with pytest.raises(ValueError):
        cross.run(limit=16)
    source = tmp_path / "000.pkl.gz"
    source.write_bytes(b"sealed")
    job = study.Job(
        "carl", "Base", "abc", source, sha256(source), tmp_path / "result.pkl.gz", ()
    )
    pd.to_pickle(({**job.header(), "world": cross.LEGACY}, []), job.dest)
    with pytest.raises(ValueError):
        study.evaluate(job)
    pd.to_pickle((job.header(), []), job.dest)
    study.evaluate(job)
    source.write_bytes(b"changed")
    with pytest.raises(AssertionError):
        study.read_batch(job)


@pytest.mark.parametrize("engine", ["acceptance", "cross_world"])
def test_round_decoder_once_across_batches(monkeypatch, tmp_path, engine):
    events = []
    agent = SimpleNamespace(wrapped=False)

    @contextmanager
    def decoder(domain, model):
        assert domain == "rounD" and model is agent and not model.wrapped
        events.append("enter")
        model.wrapped = True
        try:
            yield
        finally:
            events.append("exit")
            model.wrapped = False

    exits = []

    def finalize(obj, callback, args, exitpriority):
        assert exitpriority > 0
        exits.append(lambda: callback(*args))

    def run(items, domain, model):
        assert model is agent and model.wrapped
        events.append(items[0])
        return [
            {
                "instance_id": items[0],
                "violation": False,
                "collision": False,
                "offroad": False,
            }
        ]

    def rollout(executor, items, name, quota):
        assert quota == set() and len(items) == 1
        case = items[0][0]["instance_id"]
        model = executor.agents[name]
        (row,) = run([case], executor.domain, model)
        yield {
            **dict.fromkeys(study.METRICS, 0),
            **row,
            "instance": case,
            "policy_stream": case,
            "steps": 149,
            "causal_class": traffic.CAUSAL_CLASSES[0],
        }

    monkeypatch.setattr(study, "Finalize", finalize)
    monkeypatch.setattr(study, "worker_weights", lambda _: {"Base": "weight"})
    monkeypatch.setattr(study, "policy", lambda *_: agent)
    monkeypatch.setattr(traffic, "flow_decoder_graph", decoder)
    monkeypatch.setattr(traffic, "integrated_world", lambda _: nullcontext())
    monkeypatch.setattr(
        traffic,
        "classify_risk_band",
        lambda *_: {"risk_band": "B1", "risk_band_raw": "B1"},
    )
    monkeypatch.setattr(study.Executor, "rollouts", rollout)
    monkeypatch.setattr(
        study.panel.intake.controls, "decode", lambda d, item, obs: item
    )
    monkeypatch.setattr(
        cross,
        "_panel",
        lambda g: ({"one": "one", "two": "two"}, {"one": "1", "two": "2"}, "panel"),
    )
    monkeypatch.setattr(cross.mechanism, "load", lambda d, case, root: case)
    monkeypatch.setattr(cross, "_world", lambda *_: nullcontext())
    monkeypatch.setattr(cross, "_curved", run)
    monkeypatch.setattr(
        cross,
        "torch",
        SimpleNamespace(
            cuda=Mock(
                **{
                    k + ".return_value": 0
                    for k in (
                        "memory_allocated",
                        "memory_reserved",
                        "max_memory_allocated",
                        "max_memory_reserved",
                    )
                }
            )
        ),
    )
    monkeypatch.setattr(study, "torch", cross.torch)
    study.engine.cache_clear()
    study.worker_policy.cache_clear()
    try:
        for i, case in enumerate(("one", "two")):
            if engine == "acceptance":
                source = tmp_path / f"{i:03d}.pkl.gz"
                record = {
                    "instance_id": case,
                    "root_id": case,
                    "risk": 0.2,
                    "layer": "tail",
                    "prior": "tail",
                }
                pd.to_pickle((None, [(record,)]), source)
                job = study.Job(
                    "rounD",
                    "Base",
                    "weight",
                    source,
                    sha256(source),
                    tmp_path / "results" / source.name,
                    (record,),
                )
                study.evaluate(job)
                study.evaluate(job)
                assert study.read_batch(job)[0]["instance_id"] == case
            else:
                job = cross.Batch(
                    "rounD",
                    "Base",
                    "weight",
                    list(cross.WORLDS)[i],
                    i,
                    (case,),
                    (str(i + 1),),
                    tmp_path,
                    "panel",
                )
                cross.run_batch(job)
        assert events == ["enter", "one", "two"] and len(exits) == 1
    finally:
        for exit_graph in exits:
            exit_graph()
        study.engine.cache_clear()
        study.worker_policy.cache_clear()
    assert events[-1] == "exit" and not agent.wrapped


def test_direction_uses_only_three_formal_worlds():
    data = []
    for world, name in product(cross.WORLDS, ("Base", study.OFFLINE)):
        violation = (world == cross.LEGACY) == (name == study.OFFLINE)
        data.append(
            _scenes(1).assign(
                group="carl",
                world=world,
                policy=name,
                instance_id="instance",
                policy_stream="stream",
                weight=name,
                violation=violation,
                collision=violation,
                npc_npc_collision=False,
                batch_share_s=1,
                handovers=1,
                **dict.fromkeys(cross.MEMORY, 0),
            )
        )
    frame = pd.concat(data, ignore_index=True)
    _, effects = cross.summarize(frame)
    assert effects.consistent_formal_worlds.all()
    assert effects.loc[effects.endpoint.eq("violation"), "benefit_formal_worlds"].all()
    change = frame.world.eq("full_autonomous")
    frame.loc[change, ["violation", "collision"]] = ~frame.loc[
        change, ["violation", "collision"]
    ]
    _, effects = cross.summarize(frame)
    assert not effects.loc[
        effects.endpoint.eq("violation"), "consistent_formal_worlds"
    ].any()
    with pytest.raises(ValueError):
        cross.summarize(frame.iloc[1:])


def _figure_inputs(root):
    def save(name, keys, rows):
        pd.DataFrame(rows, columns=keys.split()).to_csv(
            root / (name + ".csv"), index=False
        )

    save(
        "discovery_development_summary",
        "domain method failure_distinct",
        [
            (d, m, 50 + i)
            for d in ("exiD", "rounD")
            for i, m in enumerate(("adaptive_default", "submodular_handback"))
        ],
    )
    save(
        "handback_pilot_summary",
        "model collision_net offroad_net violation_net",
        [
            ("full_coverage_" + model, -4, 1, -3)
            for model in ("full_teacher", "fixed_k1", "fixed_k4", "minimal_k_star")
        ],
    )
    pair = (figures.ADAPTIVE, figures.OFFLINE)
    save(
        "supply_capacity",
        "group candidate unique_roots covered_cells_12 utility_F",
        [(g, k, 24, 8, 14.1) for g, k in product(study.GROUPS, pair)],
    )
    save(
        "acceptance_paired_effects",
        "group policy prior control endpoint difference",
        [
            (*keys, "violation", -0.015)
            for keys in product(
                study.GROUPS, study.training.CANDIDATES, figures.PRIORS, cross.CONTROLS
            )
        ],
    )
    save(
        "acceptance_risk_causal_strata",
        "group prior policy control endpoint stratum_type risk_band causal_class pairs difference",
        [
            (
                g,
                p,
                figures.OFFLINE,
                "Base",
                "violation",
                "joint_12",
                b,
                c,
                n,
                n / 1000 if n else np.nan,
            )
            for g, p in product(study.GROUPS, figures.PRIORS)
            for n, (b, c) in enumerate(traffic.CELLS)
        ],
    )
    save(
        "cross_world_paired_effects",
        "group policy world control endpoint difference",
        [
            (*keys, "Base", "violation", 0.01)
            for keys in product(study.GROUPS, pair, cross.WORLDS)
        ],
    )


def test_export_rejects_external_path_and_closes_figure(tmp_path):
    pyplot, figure = Mock(), Mock()
    with pytest.raises(ValueError, match="project directory"):
        figures._save(pyplot, figure, tmp_path, "external.png")
    figure.savefig.assert_not_called()
    pyplot.close.assert_called_once_with(figure)


def test_figures(tmp_path, monkeypatch):
    source = Path(figures.__file__).read_text()
    assert not re.search(
        r"errorbar|forest|scatter|pointplot|intervalplot|\.plot\(|[hv]lines|stem\(|[臂]",
        source,
        re.IGNORECASE,
    )
    assert not re.search(r"\b(?:Emp|Det|Nom|R|A|arm|M2-Final)\b", source)
    _figure_inputs(tmp_path)
    out = tmp_path / "figures"
    monkeypatch.setattr(figure_paths, "FIGURES", out)
    paths = figures.render_all(tmp_path, out)
    assert {p.name for p in paths} == set(figures.EXPECTED_FIGURES) and len(paths) == 4
    for path in paths:
        assert path.parent == out and path.stat().st_size > 10240
        with Image.open(path) as png:
            assert png.format == "PNG" and png.info["dpi"] == pytest.approx(
                (300, 300), abs=0.01
            )
            png.verify()
