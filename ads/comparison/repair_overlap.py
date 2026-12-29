"""Evaluate the same scenes under three background models using frozen rollouts."""

import numpy as np
import pandas as pd

from ads.comparison.closed_loop_figures import DATA_DIR, GROUPS

CSV = DATA_DIR / "repair_overlap.csv"
WORLDS = ("integrated_m2_final", "litsim_deterministic", "full_autonomous")
STATES = ("excluded", "eliminated", "added", "persistent", "safe")


def patterns():
    """Check instance, root, policy stream and both weights before matching worlds."""
    from ads.comparison import natural_repair_eval as study

    rows = study.read_cross_world()
    main = study.selection.MAIN_CANDIDATE
    rows = rows[rows.policy.isin(["Base", main])]
    study.cross.summarize(rows, formal_only=True)
    keys = ["group", "instance_id", "world"]
    columns = ["world_valid_prefix", "truncated", "violation"]
    flags = rows.pivot(index=keys, columns="policy", values=columns)
    valid = flags.world_valid_prefix.all(axis=1) & ~flags.truncated.any(axis=1)
    before, after = flags.violation["Base"], flags.violation[main]
    states = np.select(
        [~valid, before & ~after, ~before & after, before & after],
        STATES[:-1],
        default="safe",
    )
    matched = pd.Series(states, index=flags.index).unstack("world")
    if matched.isna().any().any() or set(matched) != set(WORLDS):
        raise ValueError("Incomplete three-world panel")
    return (
        matched.reset_index()
        .groupby(["group", *WORLDS])
        .size()
        .reset_index(name="scenes")
    )


def counts(frame=None):
    """Retain environment-specific paired denominators as an independent check."""
    if frame is None:
        frame = pd.read_csv(CSV)
    original = pd.read_csv(DATA_DIR / "cross_world_score_statistics.csv")
    score = original[
        (original.control == "Base") & (original.endpoint == "violation")
    ].set_index(["group", "world"], verify_integrity=True)
    if (
        set(frame.group) != set(GROUPS)
        or not frame[list(WORLDS)].isin(STATES).all().all()
        or not frame.scenes.gt(0).all()
        or not pd.api.types.is_integer_dtype(frame.scenes)
        or frame.duplicated(["group", *WORLDS]).any()
    ):
        raise ValueError("Invalid joint outcome counts")
    records = []
    for group in GROUPS:
        part = frame.loc[frame.group == group]
        n = part.scenes
        states = part[list(WORLDS)]
        common = ~states.eq("excluded").any(axis=1)
        record = {"group": group, "common": n[common].sum()}
        for world in WORLDS:
            observed = states[world]
            paired = observed.ne("excluded")
            gained, lost = observed.eq("eliminated"), observed.eq("added")
            reference = score.loc[group, world]
            if (
                reference.roots != n.sum()
                or reference.roots != 1024
                or reference.pairs != n[paired].sum()
                or reference.eliminated != n[gained].sum()
                or reference.added != n[lost].sum()
                or reference.before
                != n[observed.isin(["eliminated", "persistent"])].sum()
                or reference.after != n[observed.isin(["added", "persistent"])].sum()
            ):
                raise ValueError(
                    f"Mismatch with per-world paired statistics for {group}, {world}"
                )
            record[world] = n[common & lost].sum() - n[common & gained].sum()
        eliminated = states.eq("eliminated").sum(axis=1)
        for k in (1, 2, 3):
            record[f"in_{k}"] = n[common & (eliminated == k)].sum()
        record["opposed"] = n[
            common & (eliminated > 0) & states.eq("added").any(axis=1)
        ].sum()
        records.append(record)
    return pd.DataFrame(records).set_index("group")


if __name__ == "__main__":
    data = patterns()
    print(counts(data).to_string())
    data.to_csv(CSV, index=False)
