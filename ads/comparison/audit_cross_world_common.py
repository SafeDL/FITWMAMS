"""三世界、两策略共用身份交集，保留各世界原有效分母。"""

import pandas as pd

from ads.comparison import submission_audit as frozen
from ads.comparison.audit_safety_transitions import check, paired_rows, save
from ads.comparison.natural_repair_eval import read_cross_world

KEYS = ["instance_id", "root_id", "policy_stream"]


def aligned(data, control):
    pairs = {}
    common = None
    for world in frozen.WORLDS:
        a, b = [
            data[(data.world == world) & (data.policy == p)]
            .set_index(KEYS, verify_integrity=True)
            .sort_index()
            for p in (control, frozen.MAIN)
        ]
        valid = frozen._valid(a, b)[0]
        if common is not None:
            pd.testing.assert_index_equal(common.index, valid.index)
            common &= valid
        else:
            common = valid.copy()
        pairs[world] = (a, b, valid)
    return pairs, common


def main():
    data = read_cross_world()
    assert not data[KEYS].isna().any().any()
    reference = frozen._read(
        frozen.OUTPUT / "cross_world_score_statistics.csv"
    ).set_index(["group", "control", "world", "endpoint"], verify_integrity=True)
    rows, checks = [], {}
    for control in frozen.CONTROLS:
        sizes = []
        for group in frozen.GROUPS:
            pairs, common = aligned(data[data.group == group], control)
            assert len(common) == 1024
            sizes.append(int(common.sum()))
            for world, (a, b, valid) in pairs.items():
                tag = {
                    "group": group,
                    "control": control,
                    "world": world,
                    "world_pairs": int(valid.sum()),
                    "common_pairs": int(common.sum()),
                }
                for scope, mask in [("original", valid), ("common", common)]:
                    for row in paired_rows(a, b, mask, dict(**tag, scope=scope)):
                        if scope == "original":
                            ref = reference.loc[group, control, world, row["endpoint"]]
                            assert all(row[k] == ref[k] for k in frozen.COUNTS)
                        rows.append(row)
        net = [
            r["net"]
            for r in rows
            if r["control"] == control
            and r["scope"] == "common"
            and r["endpoint"] == "violation"
        ]
        checks[control + "_decrease_equal_increase"] = check(
            [sum(x < 0 for x in net), net.count(0), sum(x > 0 for x in net)],
            [14, 1, 0] if control == "Base" else [13, 2, 0],
        )
        if control == "Base":
            checks["Base_common"] = check(sizes, [1022, 1022, 974, 833, 918])
        else:
            checks["keep_inD"] = check(sizes[-1], 919)
    save(
        frozen.OUTPUT / "cross_world_common_valid_audit",
        {"paired": rows},
        checks,
        groups=list(frozen.GROUPS),
        identity=KEYS,
        candidate=frozen.MAIN,
        source="natural_repair_eval.read_cross_world",
    )


if __name__ == "__main__":
    main()
