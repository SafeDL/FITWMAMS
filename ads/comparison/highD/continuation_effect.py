"""Root-paired policy contrasts with the same resampling weights across worlds."""

import pandas as pd

from ads.comparison.highD.continuation_modes import OUT, audit, bind
from ads.comparison.intervals import Clusters, interval

ARMS = ("Base", "conservative", "B")
MODES = ("Det", "Emp")


def summarize(records):
    group = {
        (a, m): t.set_index(
            ["root", "instance", "stream"], verify_integrity=True
        ).sort_index()
        for (a, m), t in records.groupby(["arm", "mode"])
    }
    base = group["Base", "Det"]
    assert len(base) == 1024 and len(group) == 6
    assert all(base.index.equals(v.index) for v in group.values())
    assert all(v.violation.equals(v.offroad | v.collision) for v in group.values())
    labels = group["Base", "Det"].violation.astype(int) + 2 * group[
        "Base", "Emp"
    ].violation.astype(int)
    layers = pd.DataFrame(index=base.index)
    layers["stratum"] = labels.map(
        dict(enumerate(("neither", "only_Det", "only_Emp", "both")))
    )
    assert labels.value_counts().to_dict() == {0: 865, 1: 135, 2: 2, 3: 22}
    for (a, m), t in group.items():
        for key in (
            "violation",
            "world_valid_prefix",
            "collision",
            "offroad",
            "progress_m",
            "physical_steps",
        ):
            layers[f"{a}_{m}_{key}"] = t[key]
    added = (
        (labels == 0)
        & group["conservative", "Det"].violation
        & group["conservative", "Emp"].violation
    )
    assert added.sum() == 34
    layers["original_both_added"] = added
    report, paired = [], []
    for name, mask in [
        ("all", labels >= 0),
        ("original_both_added", added),
        *[(k, layers.stratum.eq(k)) for k in layers.stratum.unique()],
    ]:
        n = mask.sum()
        cluster = Clusters(
            layers.index.get_level_values("root")[mask], "highD", "student_modes", name
        )
        for a in ARMS:
            deltas = []
            for mode in MODES:
                x = group[a, mode][mask]
                ref = group["Base", mode][mask]
                common = (
                    ~ref.violation
                    & ~x.violation
                    & ref.world_valid_prefix
                    & x.world_valid_prefix
                    & (ref.physical_steps == x.physical_steps)
                )
                delta = 100 * (x.violation.astype(int) - ref.violation.astype(int))
                deltas.append(delta)
                progress = (x.progress_m - ref.progress_m).where(common)
                stats = pd.DataFrame(
                    {
                        "delta": delta,
                        "progress": progress,
                        "violation": x.violation.astype(float) * 100,
                    }
                ).reset_index()
                boot = cluster.means(stats, "root", ["delta", "progress", "violation"])
                report.append(
                    dict(
                        stratum=name,
                        arm=a,
                        mode=mode,
                        n=n,
                        violations=x.violation.sum(),
                        invalid=(~x.world_valid_prefix).sum(),
                        rate_pct=x.violation.mean() * 100,
                        eliminated=(delta < 0).sum(),
                        added=(delta > 0).sum(),
                        collisions=x.collision.sum(),
                        offroad=x.offroad.sum(),
                        delta_pp=delta.mean(),
                        progress_m=x.progress_m.mean(),
                        common_safe=common.sum(),
                        common_safe_delta_m=progress.mean(),
                        **{
                            f"{k}_{s}": v
                            for k in boot
                            for s, v in zip(("lo", "hi"), interval(boot[k]))
                        },
                    )
                )
            det, emp = deltas
            interaction = emp - det
            boot = cluster.means(
                interaction.rename("delta").reset_index(), "root", ["delta"]
            )
            lo, hi = interval(boot.delta)
            paired.append(
                {
                    "stratum": name,
                    "arm": a,
                    "n": n,
                    "interaction_pp": interaction.mean(),
                    "lo": lo,
                    "hi": hi,
                    "both_eliminated": ((det < 0) & (emp < 0)).sum(),
                    "both_added": ((det > 0) & (emp > 0)).sum(),
                    "only_Det_flip": ((det != 0) & (emp == 0)).sum(),
                    "only_Emp_flip": ((emp != 0) & (det == 0)).sum(),
                    "opposite": (emp * det < 0).sum(),
                    "both_violations": (
                        group[a, "Det"].violation[mask]
                        & group[a, "Emp"].violation[mask]
                    ).sum(),
                }
            )
    return layers.reset_index(), pd.DataFrame(report), pd.DataFrame(paired)


def main():
    bind()
    original = pd.read_csv(audit.FOLDER / "outcomes.csv.gz")
    new = pd.read_csv(OUT / "outcomes.csv.gz")
    records = pd.concat([original[original.arm.isin(ARMS[:2])], new[new.arm == "B"]])
    tables = summarize(records[records["mode"].isin(MODES)])
    for frame, tag in zip(
        tables, ("paired_roots", "effects", "interaction"), strict=True
    ):
        frame.to_csv(OUT / f"{tag}.csv", index=False)
        if tag != "paired_roots":
            print(frame[frame.stratum == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
