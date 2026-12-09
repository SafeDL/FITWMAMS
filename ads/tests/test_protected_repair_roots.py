"""Dangerous validation is observed by search but excluded from all learning."""

from dataclasses import replace

import pytest

from ads.common.demonstrations import DemonstrationCache
from ads.common.instances import UsageLedger
from ads.diffusion_planner.sampling import BalancedSampler


def test_search_ancestor_can_be_held_out_before_repair(instance, tmp_path):
    ledger = UsageLedger(tmp_path / "usage.sqlite")
    ledger.register(instance, "search")
    ledger.protect_roots([instance.root_sample_id])
    ledger.register(instance, "development")
    child = replace(instance, parent_id=instance.instance_hash)
    with pytest.raises(ValueError, match="Protected"):
        ledger.register(child, "repair")
    cache = DemonstrationCache(
        tmp_path / "experts",
        None,
        algorithm="diffusion_planner",
        candidate_budget=128,
        ledger=ledger,
    )
    with pytest.raises(ValueError, match="Protected"):
        cache.get(child)
    with pytest.raises(ValueError, match="Protected"):
        BalancedSampler(
            [{"scene_id": child.root_sample_id}],
            0,
            protected_roots=[instance.root_sample_id],
        )


def test_ancestor_cannot_be_relabelled_validation_after_learning(instance, tmp_path):
    ledger = UsageLedger(tmp_path / "usage.sqlite")
    ledger.register(instance, "repair")
    with pytest.raises(ValueError, match="already used for repair"):
        ledger.protect_roots([instance.root_sample_id])
