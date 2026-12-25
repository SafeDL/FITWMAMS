"""验证交叉熵搜索、覆盖选材、多步标签、冻结分片与开发集隔离。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ads.carl import repair_samples
from ads.common import counterfactual_world
from ads.comparison import (
    closed_loop_supply as supply,
)
from ads.comparison import (
    closed_loop_training as legacy_training,
)
from ads.comparison import (
    discovery_alignment as align,
)
from ads.comparison import (
    natural_repair_dev_gate as dev_gate,
)
from ads.comparison import (
    natural_repair_eval as eval_mod,
)
from ads.comparison import (
    natural_repair_selection as selection,
)
from ads.comparison import (
    natural_repair_training as training,
)
from ads.comparison.curved_intake import LaneSource
from ads.comparison.protocol import ADS
from hierarchical_world_model.src.randomness import WorldExogenousState


@pytest.mark.parametrize(
    "domain,planner",
    [("highD", "carl"), ("highD", "diffusion_planner"), ("inD", "vector_planner")],
)
def test_cem_extended_domains_update_distribution(domain, planner):
    source = SimpleNamespace(
        flow=SimpleNamespace(count=3), stream=10, draws=0, rng=np.random.default_rng(10)
    )
    source.sample = LaneSource.sample.__get__(source)
    state = align.AlignmentAllocation(domain, planner, 10, "cem")
    state.initial = 8
    saw_parent = False
    for i in range(180):
        row = {"attempt": i, "site_id": 0}
        z = state.propose(source, row)
        root = row.get("root_id", str(i))
        saw_parent |= row.get("parent") is not None
        q = i % 7 == 0
        row.update(
            root_id=root,
            eligible=i % 9 != 1,
            score=1.0 if q else 0.5,
            outcome_sha256=str(i) if q else None,
            physical_steps=300,
            background_steps=149,
            witness_steps=100 if q else 0,
            ads_steps=51 if q else 149,
            violation=q,
            maneuver="front_tracking" if domain == "highD" else "turn",
            collision=q,
            offroad=False,
            F=q,
            Q=q,
            world_valid_prefix=True,
            reason="test",
        )
        item = None
        if domain == "highD":
            omega = z["omega"] if z else WorldExogenousState.sample(1, seed=i)
            omega.validate()
            item = SimpleNamespace(
                root_sample_id=root, event=SimpleNamespace(exogenous_state=omega)
            )
        trace = {
            "shape": {
                "ego": np.zeros((31, 2)),
                "npc": np.zeros((31, 1, 2)),
                "duration_s": 1.0,
            }
        }
        state.register(row, z, item, trace)
    assert saw_parent and not state.shared
    assert len(state.elite.history) >= 8


def test_natural_repair_selection_zero_marginal_gain(tmp_path):
    summary = selection.build_all(supply_root=ADS, out_root=tmp_path)
    counts = summary.set_index(["group", "candidate"])["selected"].to_dict()
    assert counts == {
        ("carl", "minimal_k_star_natural"): 348,
        ("diffusion_planner", "minimal_k_star_natural"): 309,
        ("exiD", "minimal_k_star_natural"): 343,
        ("rounD", "minimal_k_star_natural"): 463,
        ("rounD", "fixed_k1_natural"): 91,
        ("inD", "minimal_k_star_natural"): 435,
        ("inD", "full_teacher_natural"): 229,
    }
    assert (summary["unique_roots"] == summary["eligible_roots"]).all()
    assert (summary["covered_cells_12"] == summary["eligible_cells_12"]).all()
    assert (summary["utility_F"] - summary["full_pool_utility_F"]).abs().max() <= 1e-12


def test_core_manifest_and_result_identity(tmp_path):
    report = eval_mod.stage_report
    registry = report.sealed_registry("highD", eval_mod.CORE_N)
    assert registry.groupby("prior").size().to_dict() == {"tail": 5000, "natural": 5000}
    first = registry[registry.layer.eq("tail") & registry.batch.eq(0)]
    group = "diffusion_planner"
    weights = eval_mod.new_weights(group)
    root = ADS.joinpath(*supply.GROUPS[group], "closed_loop/natural_repair/acceptance")
    rows = list(report._sealed_rows(group, root, first, weights, report.CORE_WORLD))
    assert [row["instance_id"] for row in rows] == list(first.instance_id)
    path = tmp_path / selection.MAIN_CANDIDATE / "tail/000.pkl.gz"
    path.parent.mkdir(parents=True)
    header, _ = pd.read_pickle(root / path.relative_to(tmp_path))
    pd.to_pickle(({**header, "input_sha256": "0" * 64}, rows), path)
    with pytest.raises(ValueError, match="身份不符"):
        list(report._sealed_rows(group, tmp_path, first, weights, report.CORE_WORLD))


def test_sealed_registry_rejects_modified_input(monkeypatch, tmp_path):
    report = eval_mod.stage_report
    design = "quota_design.json"
    (tmp_path / design).write_bytes((report.OUTPUT / design).read_bytes())
    (tmp_path / "quota_pool.csv").write_text("instance_id\n")
    monkeypatch.setattr(report, "OUTPUT", tmp_path)
    with pytest.raises(ValueError, match="准入清单摘要"):
        report.sealed_registry("rounD")


def test_exid_retention_loads_native_replay():
    recipe, draws, native = legacy_training.exid.inputs()
    _, identities, _ = legacy_training._exid_retention()
    assert len(identities) == 3522 and len(draws) == recipe["updates"]
    sample = native[draws[0]["native"][0]]
    batch = repair_samples.collate([sample], "cpu")
    assert batch["target"].shape == (1, 2)


def test_highway_mechanism_ids_verify_new_batches():
    cross = eval_mod.cross
    group = "diffusion_planner"
    keys, roots, digest = cross.panel_ids(group)
    assert len(keys) == len(roots) == cross.PANEL_SIZE
    policy = selection.MAIN_CANDIDATE
    weight = eval_mod.new_weights(group)[policy]
    path = eval_mod._cw_path(ADS, group, policy, cross.FINAL, 0)
    rows = pd.read_pickle(path)
    batch = keys[: len(rows)]
    job = cross.Batch(
        group,
        policy,
        weight,
        cross.FINAL,
        0,
        batch,
        tuple(roots[k] for k in batch),
        ADS,
        digest,
    )
    assert cross._check(job, rows, path=path) == rows
    rows[0]["weight"] = "0" * 64
    with pytest.raises(ValueError, match="冻结身份"):
        cross._check(job, rows, path=path)


def test_dev_gate_isolation_and_non_overwrite_paths(tmp_path):
    iso = dev_gate.verify_all_isolation()
    assert iso["overlap_test7500"].eq(0).all()
    assert iso["overlap_supply"].eq(0).all()
    assert iso["overlap_mechanism1024"].eq(0).all()

    for group in align.GROUPS:
        path = align.folder(tmp_path, group, "alignment", "cem", 0)
        assert "alignment" in path.parts and "development" not in path.parts
        assert "supply" not in path.parts
    for group in supply.GROUPS:
        assert "natural_repair" in selection.selection_dir(group, tmp_path).parts
        assert "natural_repair" in training.train_dir(group, tmp_path).parts
        cw_path = eval_mod._cw_path(
            tmp_path, group, selection.MAIN_CANDIDATE, "integrated_m2_final", 0
        )
        assert "natural_repair" in cw_path.parts
    with pytest.raises(ValueError, match="仓库外"):
        align.Campaign("carl", "cem", stage="smoke", limit=100, out_root=Path.cwd())


@pytest.mark.parametrize(
    "group,candidate",
    [
        ("exiD", "minimal_k_star_natural"),
        ("rounD", "minimal_k_star_natural"),
        ("rounD", "fixed_k1_natural"),
        ("inD", "minimal_k_star_natural"),
        ("inD", "full_teacher_natural"),
    ],
)
def test_multistep_materials_sample_dynamics(tmp_path, group, candidate):
    domain = supply.GROUPS[group][0]
    selection.build_group(group, supply_root=ADS, out_root=tmp_path)
    roster = selection.load_roster(group, candidate, out_root=tmp_path)
    subset = pd.concat([roster.head(3), roster.tail(2)]).drop_duplicates("instance_id")
    with supply.typed_inputs(), counterfactual_world.integrated_world(domain):
        inputs = legacy_training.runtime(group)
        pool = training.load_multistep_pool(group, subset, *inputs, supply_root=ADS)
    assert len(pool) == len(subset)
    for data, count in pool:
        assert count > 0 and len(data) >= count
