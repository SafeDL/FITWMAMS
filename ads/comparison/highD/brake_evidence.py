"""Separate matched development regressions from enriched protective-action records."""

import pandas as pd

from ads.comparison.highD.braking import FIT, REPORT, SOURCE
from ads.diffusion_planner.front_brake_policy import RULE
from ads.diffusion_planner.repair_cohorts import read


def logged_training():
    keys = ["instance_id", "root", "partition", "action", "frame"]

    def load(path):
        data = pd.json_normalize(read(path / "development_actions.json")["rows"])
        return data.set_index(keys, verify_integrity=True).sort_index()

    pure = load(FIT)
    combined = load(SOURCE / "front_braking_preservation")
    if not pure.index.equals(combined.index) or not pure[
        "official.acceleration"
    ].equals(combined["official.acceleration"]):
        raise ValueError("Different observations")
    frame = pure[
        ["official.acceleration", "label.acceleration", "candidate.acceleration"]
    ].copy()
    frame["release"] = frame["candidate.acceleration"] - frame["official.acceleration"]
    frame["fallback_changed_action"] = combined["candidate.acceleration"].ne(
        frame["candidate.acceleration"]
    )
    frame.reset_index().query("partition=='train'").to_csv(
        REPORT / "archived_train_actions.csv", index=False
    )


def regressions():
    cases = pd.read_csv(REPORT / "shard_outcomes.csv")
    actions = pd.read_csv(REPORT / "shard_actions.csv.gz")
    if (
        cases.duplicated(["instance", "arm"]).any()
        or actions.duplicated(["instance", "arm", "frame"]).any()
    ):
        raise ValueError("Repeated development record")
    records = []
    for name, block in cases.groupby("arm"):
        if name == "base":
            continue
        decisions = actions[actions.arm == name]
        if not set(block.instance) == set(decisions.instance) or len(block) != 1024:
            raise ValueError("Incomplete action history")
        for event, group in block.groupby("added_collision"):
            steps = decisions[decisions.instance.isin(group.instance)]
            closing = steps.ttc_s.le(RULE["front_ttc_s"])
            guard = steps[steps.would_retain]
            if len(guard) != group.triggers.sum():
                raise ValueError("Decision count mismatch")
            records.append(
                {
                    "arm": name,
                    "added_collision": event,
                    "n": len(group),
                    "collision": group.collision.sum(),
                    "offroad": group.offroad.sum(),
                    "front": group.contact.eq("front").sum(),
                    "rear": group.contact.eq("rear").sum(),
                    "mixed": group.contact.eq("mixed").sum(),
                    "flag_only": group.contact.eq("flag_only").sum(),
                    "triggered": guard.instance.nunique(),
                    "closing": steps[closing].instance.nunique(),
                    "trigger_steps": len(guard),
                    "mean_trigger_release_mps2": guard.release.mean(),
                    "mean_trigger_gap_m": guard.gap_m.mean(),
                    "mean_trigger_ttc_s": guard.ttc_s.mean(),
                    "nonclosing_release_mps2": steps[~closing].release.mean(),
                }
            )
    result = pd.DataFrame(records)
    result.to_csv(REPORT / "regressions.csv", index=False)
    print(result.to_string())


if __name__ == "__main__":
    logged_training()
    regressions()
