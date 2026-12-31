"""核心层预分配有效性和共同可用安全结局转移。"""

import json

import numpy as np
import pandas as pd

from ads.comparison import submission_audit as frozen

STATES = ("safe", "collision_only", "offroad_only", "both")


def check(actual, expected):
    return {
        "actual": actual,
        "expected": expected,
        "status": "MATCH" if actual == expected else "DIFF",
    }


def save(folder, tables, checks, **metadata):
    """仅写指定审计目录。分母为零的未定义统计量须由调用者显式标注。"""
    summary = dict(
        master=frozen.SEED, new_physical_steps=0, anchor_checks=checks, **metadata
    )
    encoded = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    frames = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    for name, frame in frames.items():
        if (
            frame.empty
            or frame.isna().any().any()
            or frame.isin([np.inf, -np.inf]).any().any()
        ):
            raise ValueError(f"空表或非有限值 {name}")
    folder.mkdir(exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(folder / f"{name}.csv", index=False)
    (folder / "summary.json").write_text(encoded + "\n", encoding="utf-8")
    print(folder, {k: v for k, v in checks.items() if v["status"] == "DIFF"})


def paired_rows(left, right, mask, tag):
    for endpoint in frozen.ENDPOINTS:
        stats = frozen._paired(left, right, endpoint, mask)
        if not stats["before"]:
            stats["relative_change_pct"] = "undefined"
        yield dict(**tag, endpoint=endpoint, **stats)


def transitions(left, right):
    usable, _, _ = frozen._valid(left, right)

    # 行列分别为对照与修复组，保留有效性和截尾的完整联合分布。
    def encode(x):
        return 2 * x.world_valid_prefix.astype(int) + x.truncated.astype(int)

    def safety(x):
        return x.collision.astype(int) + 2 * x.offroad.astype(int)

    def matrix(a, b):
        return np.bincount(4 * a + b, minlength=16).reshape(4, 4)

    flags = matrix(encode(left), encode(right))
    counts = matrix(safety(left[usable]), safety(right[usable]))
    assert flags.sum() == len(left) and flags[2, 2] == counts.sum() == usable.sum()
    return flags, counts, usable


def main():
    design, registry = frozen._registry()
    validity, matrices, stats, checks = [], [], [], {}
    for group, (domain, _) in frozen.GROUPS.items():
        _, policies = frozen._policies(
            group, registry[registry.domain == domain], design
        )
        for prior in frozen.PRIORS:
            for control in frozen.CONTROLS:
                tag = {"group": group, "prior": prior, "control": control}
                left, right = [
                    policies[k].loc[policies[k].prior == prior]
                    for k in (control, frozen.MAIN)
                ]
                flags, m, usable = transitions(left, right)
                stats.extend(paired_rows(left, right, usable, tag))
                for i, j in np.ndindex(4, 4):
                    matrices.append(
                        dict(**tag, before=STATES[i], after=STATES[j], n=m[i, j])
                    )
                    validity.append(
                        dict(
                            **tag,
                            before_valid=i // 2,
                            after_valid=j // 2,
                            before_truncated=i % 2,
                            after_truncated=j % 2,
                            n=flags[i, j],
                        )
                    )
                if group == "rounD" and control == "Base":
                    net = m[:, 2:].sum() - m[2:, :].sum()
                    checks[
                        prior + "_safe_collision_to_offroad_only_and_net_offroad"
                    ] = check(
                        [int(m[0, 2]), int(m[1, 2]), int(net)],
                        [47, 31, 42] if prior == "tail" else [38, 9, 31],
                    )
                    if prior == "tail":
                        checks["rounD_tail_pairs"] = check(int(m.sum()), 4920)
    keys = ["group", "prior", "control", "endpoint"]
    pairs = pd.DataFrame(stats).set_index(keys, verify_integrity=True)
    ref = frozen._read(frozen.OUTPUT / "paired_score_statistics.csv").set_index(
        keys, verify_integrity=True
    )
    pd.testing.assert_frame_equal(
        pairs[list(frozen.COUNTS)].sort_index(),
        ref[list(frozen.COUNTS)].sort_index(),
        check_exact=True,
    )
    v = pd.DataFrame(validity)
    v["any_invalid"] = 1 - v.before_valid * v.after_valid
    v["any_truncated"] = v[["before_truncated", "after_truncated"]].max(axis=1)
    keys = ["group", "prior", "control"]

    def four(a, b):
        return v.groupby(keys + [a, b], as_index=False).n.sum()

    save(
        frozen.OUTPUT / "safety_transition_audit",
        {
            "validity_joint": v,
            "exclusion_overlap": four("any_invalid", "any_truncated"),
            "validity": four("before_valid", "after_valid"),
            "truncation": four("before_truncated", "after_truncated"),
            "transitions": matrices,
            "paired": stats,
        },
        checks,
        candidate=frozen.MAIN,
        source="submission_audit._policies / core 5000 per prior",
        states=STATES,
    )


if __name__ == "__main__":
    main()
