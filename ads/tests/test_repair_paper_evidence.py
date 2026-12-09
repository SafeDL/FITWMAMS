"""Paper summaries must retain regressions and distinguish traffic-wide repair."""

from ads.diffusion_planner.repair_paper_evidence import (
    choose_cases,
    outcome,
    paired_summary,
)


def record(*, collision=False, offroad=False, background=False, progress=100):
    return dict(
        collision=collision,
        offroad=offroad,
        collision_or_offroad=collision or offroad,
        full_traffic_safe=not (collision or offroad or background),
        avoidable_stop=False,
        stalled=False,
        progress_m=progress,
    )


def test_avoiding_ego_contact_is_not_clean_repair_with_background_failure():
    before = record(collision=True)
    assert outcome(before, record()) == "repaired"
    assert outcome(before, record(background=True)) == "persistent"
    assert outcome(before, record(offroad=True)) == "persistent"
    assert outcome(record(), record(collision=True)) == "regression"
    assert outcome(record(), record(offroad=True)) == "regression"


def test_progress_retention_excludes_original_collision_censoring():
    before = [record(collision=True, progress=5), record(progress=100)]
    after = [record(progress=90), record(progress=90)]
    result = paired_summary(before, after)
    assert result["progress"]["paired_mean_change_m"] > 0
    assert result["progress_on_original_safe_inputs"]["n"] == 1
    assert result["progress_on_original_safe_inputs"]["paired_mean_change_m"] == -10
    assert result["progress_on_original_safe_inputs"]["cases_losing_more_than_5m"] == 1


def test_gif_selection_keeps_adverse_cases_and_is_order_invariant():
    identities = [{"instance_id": name} for name in ("b", "a", "c", "d")]
    contexts = [
        dict(instance_id=r["instance_id"], contexts=["rear_closing"])
        for r in identities
    ]
    before = [
        record(collision=True),
        record(collision=True),
        record(collision=True),
        record(),
    ]
    after = [
        record(progress=110),
        record(progress=80),
        record(collision=True),
        record(collision=True),
    ]
    selected, coverage = choose_cases(
        "tail_generated", identities, contexts, dict(official=before, recent=after)
    )
    reverse, _ = choose_cases(
        "tail_generated",
        identities[::-1],
        contexts[::-1],
        dict(official=before[::-1], recent=after[::-1]),
    )
    assert selected == reverse
    assert [r["identity"]["instance_id"] for r in selected] == ["a", "c", "d"]
    assert {r["outcome"] for r in selected} == {"repaired", "persistent", "regression"}
    assert any(r["eligible"] == 0 for r in coverage)
