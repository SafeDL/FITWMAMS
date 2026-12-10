"""Read back the frozen roundabout interaction evidence and paired effects."""

import json

import pandas as pd

from ads.common.instances import file_hash
from hierarchical_world_model.rounD.fixed_interaction_evaluation import EVIDENCE
from hierarchical_world_model.rounD.handover_calibration import OUTPUT
from process_dataset.shared.risk_construction import cluster_rate_interval

CONTROL = "always_reference"
CANDIDATE = "selective_handover"
ABLATION = "selective_handover_no_error_bank"
KEYS = ["recording_id", "event_id", "target_slot", "stimulus_frame"]


def paired_collision(rows, source=CONTROL):
    key = rows.set_index([*KEYS, "mode"])
    contacts = (key.target_collision & key.target_collision_frame.ge(key.index.get_level_values("stimulus_frame"))).unstack("mode")
    control, candidate = contacts[source], contacts[CANDIDATE]
    delta = candidate.astype(int) - control.astype(int)
    recording = delta.groupby(level="recording_id")
    ci = cluster_rate_interval(recording.sum(), recording.size())
    return {"windows": len(contacts), "control_contacts": int(control.sum()), "selective_contacts": int(candidate.sum()),
            "eliminated": int((control & ~candidate).sum()), "introduced": int((candidate & ~control).sum()),
            "difference": float(delta.mean()), "descriptive_cl95": list(map(float, ci))}


def no_prior_contact(factual):
    subset = factual.loc[factual["mode"].isin([CONTROL, CANDIDATE])].copy()
    subset["supports"] = ~(subset.collision | subset.offroad | subset.background_collision | subset.background_offroad.gt(0))
    by_mode = subset.pivot(index="event_id", columns="mode", values="supports")
    return by_mode.index[by_mode.all(axis=1)]


def handover_readout(rows):
    matrix = rows.pivot(index=KEYS, columns="mode", values="handover_frame")
    begin = matrix.index.get_level_values("stimulus_frame")
    full, nominal = matrix[CANDIDATE], matrix[ABLATION]
    both = full.ge(begin) & nominal.ge(begin)
    delta = (nominal - full)[both]
    selects = rows.loc[rows["mode"].eq(CANDIDATE)]
    absent = selects.visible_constraint_change_frame.lt(0)
    triggered = selects.handover_frame.ge(selects.stimulus_frame)
    return {"post_stimulus_handover": int(full.ge(begin).sum()), "nominal_handover": int(nominal.ge(begin).sum()),
            "common_handover": int(both.sum()), "full_earlier": int(delta.gt(0).sum()), "full_later": int(delta.lt(0).sum()),
            "full_handover_without_nominal_change": int((absent & triggered).sum()),
            "targets_with_unrelated_deferral": int(selects.target_unrelated_deferred_count.gt(0).sum())}


def negative_overlap(rows):
    current = rows.loc[rows["mode"].eq(CANDIDATE)].set_index(KEYS)
    old = pd.read_csv(OUTPUT / "four_modes_controlled.csv").query('stimulus == "spatial_negative" and mode == @CANDIDATE').set_index(KEYS)
    key = current.index.intersection(old.index)
    a, b = old.loc[key], current.loc[key]
    begin = key.get_level_values("stimulus_frame")
    return {"matched_negative_cases": len(key), "original_handover": int(a.handover_frame.ge(begin).sum()),
            "updated_handover": int(b.handover_frame.ge(begin).sum()),
            "original_without_nominal_change": int((a.handover_frame.ge(begin) & a.visible_constraint_change_frame.lt(0)).sum()),
            "updated_without_nominal_change": int((b.handover_frame.ge(begin) & b.visible_constraint_change_frame.lt(0)).sum())}


def run():
    from hierarchical_world_model.rounD.followup_interaction_regression import freeze

    identity = freeze()
    factual = pd.read_csv(EVIDENCE / "four_modes_factual.csv")
    controlled = pd.read_csv(EVIDENCE / "four_modes_controlled.csv")
    assert factual.groupby("mode").event_id.nunique().eq(3154).all()
    assert controlled.groupby(["stimulus", *KEYS])["mode"].nunique().eq(5).all()
    assert controlled.prefix_max_state_difference.eq(0.).all()
    assert not controlled.position_step_excess_m.gt(1.e-5).any()
    clean = no_prior_contact(factual)
    outcomes = {}
    for label, group in controlled.groupby("stimulus"):
        supported = group.loc[group.event_id.isin(clean)]
        outcomes[label] = {"full": paired_collision(group), "bank_ablation": paired_collision(group, ABLATION),
                           "clean_factual_support": paired_collision(supported) if len(supported) else None,
                           "handover": handover_readout(group)}
    report = {"freeze_sha256": identity, "fixed_recordings": sorted(factual.recording_id.unique().tolist()),
              "verified_zero_paired_prefix_difference": True, "contact_scope": "First target contact at or after the scripted change.",
              "clean_factual_support_scope": "Always-reference and selected modes both complete the unstimulated replay without collision or off-road, including backgrounds.",
              "stimuli": outcomes,
              "common_negative_control": negative_overlap(controlled.query('stimulus == "spatial_negative"')),
              "source_sha256": {name: file_hash(EVIDENCE / name) for name in ("four_modes_factual.csv", "four_modes_controlled.csv")}}
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
