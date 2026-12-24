"""Retrospective diagnostics on frozen panels. Does not execute or select policies."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ads.comparison.highD.safety_stream import CACHE
from ads.comparison.mechanism_tables import PANELS, TABLES, sha256
from process_dataset.shared.contact_time import projected_gap

MODES = ("Emp", "Det")
KEY = ["root", "instance"]


def response_bounds(emp, det):
    """Exact extrema for at most k changes from Emp, keeping each policy pair intact."""
    delta = np.asarray(det, dtype=int) - np.asarray(emp, dtype=int)
    upper = np.r_[0, np.cumsum(np.sort(delta.clip(min=0))[::-1])]
    lower = np.r_[0, np.cumsum(np.sort(delta.clip(max=0)))]
    return emp.sum() + lower, emp.sum() + upper


def initial_group(pose, size, active):
    """Use the time-zero Det projection only, before either policy acts."""
    assert active[0]
    if not active[1:].any():
        return "no_visible"
    gaps = projected_gap(pose[active, :4], size[active])
    return "contact" if gaps.min() <= 0 else "clear"


def contexts(domain, folder):
    if domain == "highD":
        streams = pd.read_csv(folder.parents[1] / "streams.csv").query(
            "panel=='mechanism'"
        )
        for r in streams.itertuples():
            path = CACHE / (r.instance + ".npz")
            assert sha256(path) == r.file_sha256
            with np.load(path) as z:
                x = z["initial_states"]
                pose = np.column_stack(
                    (x[:, :2], np.arctan2(x[:, 3], x[:, 2]), np.hypot(x[:, 2], x[:, 3]))
                )
                yield (
                    r.instance,
                    initial_group(pose, z["vehicle_dimensions"], z["valid"]),
                )
    elif domain == "rounD":
        records = json.loads((folder / "mechanism/roots.json").read_text())["cases"]
        for r in records:
            path = folder / "mechanism/shared" / Path(r["path"]).name
            assert sha256(path) == r["sha256"]
            with np.load(path) as z:
                yield (
                    r["instance_id"],
                    initial_group(
                        z["reference"][:, 0],
                        z["physical"][:, 4:6],
                        z["activity"][:, 0] == 0,
                    ),
                )
    else:
        panel = json.loads((folder / "panel.json").read_text())
        path = folder / "references.npz"
        assert sha256(path) == panel["references_sha256"]
        with np.load(path) as z:
            for r, ref in zip(panel["panels"]["tail"], z["tail"], strict=True):
                scene = r["scene"]
                active = np.array(scene["activity"])[:, 0] == 0
                yield (
                    r["instance_id"],
                    initial_group(
                        ref[: len(active), 0], np.array(scene["size"]), active
                    ),
                )


def effects(domain, folder):
    raw = pd.read_csv(folder / "outcomes.csv.gz")
    raw = raw[raw["mode"].isin(MODES)]
    if (folder / "continuation").is_dir():
        extra = pd.read_csv(folder / "continuation/outcomes.csv.gz")
        raw = pd.concat([raw, extra[extra.arm == "B"]], ignore_index=True)
    assert raw.violation.equals(raw.collision | raw.offroad)
    roster = pd.read_csv(folder / "joint/roots.csv").set_index(
        KEY, verify_integrity=True
    )
    assert len(roster) == raw.root.nunique() == raw.instance.nunique() == 1024
    labels = dict(contexts(domain, folder))
    assert labels.keys() == set(roster.index.get_level_values("instance"))
    if "stream" in raw:
        assert (
            raw.stream.notna().all()
            and raw.groupby("root").stream.nunique().eq(1).all()
        )
    groups = {}
    for (arm, mode), frame in raw.groupby(["arm", "mode"]):
        data = frame.set_index(KEY, verify_integrity=True)
        assert data.index.sort_values().equals(roster.index.sort_values())
        groups[arm, mode] = data.loc[roster.index]
    for mode in MODES:
        base = groups["Base", mode]
        for field in ("world_valid_prefix", "violation", "collision", "offroad"):
            assert base[field].equals(roster[f"{mode}_{field}"])
    for arm in sorted(set(raw.arm) - {"Base"}):
        for outcome in ("violation", "collision", "offroad"):
            observed, low, high = {}, {}, {}
            for mode in MODES:
                b, r = groups["Base", mode], groups[arm, mode]
                vb, vr = b.world_valid_prefix, r.world_valid_prefix
                diff = r[outcome].astype(int) - b[outcome].astype(int)
                observed[mode] = diff.where(vb & vr)
                # Keep any known arm. Missing binary outcomes range independently over [0,1].
                low[mode] = (r[outcome] & vr).astype(int) - (b[outcome] | ~vb).astype(
                    int
                )
                high[mode] = (r[outcome] | ~vr).astype(int) - (b[outcome] & vb).astype(
                    int
                )
            complete = pd.DataFrame(observed).dropna().astype(int)
            e, d = complete.Emp, complete.Det
            lower, upper = response_bounds(e, d)
            by_group = complete.groupby(
                complete.index.get_level_values("instance").map(labels)
            ).sum()
            grouped_low = by_group.min(axis=1).sum()
            grouped_high = by_group.max(axis=1).sum()
            assert (
                lower[-1]
                <= grouped_low
                <= min(e.sum(), d.sum())
                <= max(e.sum(), d.sum())
                <= grouped_high
                <= upper[-1]
            )
            crossing = np.flatnonzero(upper >= 0)
            critical = int(crossing[0]) if len(crossing) else None
            lo_all = pd.DataFrame(low).min(axis=1).sum()
            hi_all = pd.DataFrame(high).max(axis=1).sum()
            assert lo_all <= lower[-1] <= upper[-1] <= hi_all
            yield {
                "arm": arm,
                "outcome": outcome,
                "total": len(roster),
                "complete": len(e),
                "emp": e.sum(),
                "det": d.sum(),
                "sensitive": (e != d).sum(),
                "fixed_both": ((e == -1) & (d == -1)).sum(),
                "fixed_emp_only": ((e == -1) & (d != -1)).sum(),
                "fixed_det_only": ((d == -1) & (e != -1)).sum(),
                "new_both": ((e == 1) & (d == 1)).sum(),
                "new_emp_only": ((e == 1) & (d != 1)).sum(),
                "new_det_only": ((d == 1) & (e != 1)).sum(),
                "opposite": ((e - d).abs() == 2).sum(),
                "groups": len(by_group),
                "group_lower": grouped_low,
                "group_upper": grouped_high,
                "lower": lower[-1],
                "upper": upper[-1],
                "k_star": critical,
                "k_star_pct": 100 * critical / len(e) if critical is not None else None,
                "all_lower": lo_all,
                "all_upper": hi_all,
            }


def prefix(emp, det):
    """Audit logged arrays only. No saved state is restored or charged as a speedup."""
    length = [len(t["states"]) - 1 for t in (emp, det)]
    common = min(length)

    def events(t):
        h = t["handover"]
        if h.dtype == bool:
            return set(zip(*np.nonzero(h), strict=True))
        return {tuple(row) for row in h}

    first = min((i for i, _ in events(emp) ^ events(det)), default=None)
    stop = common if first is None else first
    assert 0 <= stop <= common
    equal = first is not None or length[0] == length[1]
    diff = emp["states"][: stop + 1] - det["states"][: stop + 1]
    changes = np.flatnonzero(np.any(diff != 0, axis=(1, 2)))
    for name in ("states", "visible", "commands"):
        if name in emp:
            n = stop if name == "commands" else stop + 1
            equal &= np.array_equal(emp[name][:n], det[name][:n])
    return {
        "steps": sum(length),
        "no_split": first is None,
        "split_at": first,
        "prefix_match": equal,
        "first_change": changes[0] if len(changes) else None,
        "max_pos_m": np.linalg.norm(diff[:, :, :2], axis=2).max(),
        "reusable": stop if equal else 0,
    }


def candidate_pairs(folder):
    # Only the first execution of a rule is stored in both worlds. Exclude repeats.
    roots = pd.read_csv(folder / "joint/roots.csv")
    for uid in roots.loc[roots.both, "instance"]:
        _, rows, traces = pd.read_pickle(folder / "joint/traces" / f"{uid}.pkl.gz")
        for row in rows:
            if row["mode"] == "Emp" and row["repeat"] == 1:
                i = row["candidate"]
                yield prefix(traces[i, "Emp"], traces[i, "Det"])


def planner_pairs(folder, arm):
    seen = set()
    for start in range(0, 1024, 16):
        batches = [
            pd.read_pickle(
                folder / "continuation/traces" / f"{arm}_{m}_{start:04}.pkl.gz"
            )
            for m in MODES
        ]
        for batch in batches:
            batch.sort(key=lambda x: x[0]["instance"])
        paired = list(zip(*batches, strict=True))
        exit_step = min(
            (
                min(a[0]["steps"], b[0]["steps"])
                for a, b in paired
                if a[0]["steps"] != b[0]["steps"]
            ),
            default=np.inf,
        )
        for a, b in paired:
            assert all(a[0][k] == b[0][k] for k in (*KEY, "policy_stream", "arm"))
            assert a[0]["instance"] not in seen
            seen.add(a[0]["instance"])
            result = prefix(
                *(
                    {"states": s, "handover": t["takeover_started"]}
                    for _, s, t in (a, b)
                )
            )
            result["mismatch_after_exit"] = (
                not result["prefix_match"]
                and result["first_change"] is not None
                and result["first_change"] > exit_step
            )
            result["mismatch_diff_violation"] = (
                not result["prefix_match"] and a[0]["violation"] != b[0]["violation"]
            )
            yield result
    assert len(seen) == 1024


def profile(label, pairs):
    data = pd.DataFrame(pairs)
    return {
        "cohort": label,
        "pairs": len(data),
        "no_split": data.no_split.sum(),
        "split_at_zero": (data.split_at == 0).sum(),
        "split_median_if_any": data.split_at.median(),
        "mismatch": (~data.prefix_match).sum(),
        "max_pos_m": data.max_pos_m.max(),
        "mismatch_after_exit": data.mismatch_after_exit.sum()
        if "mismatch_after_exit" in data
        else None,
        "mismatch_diff_violation": data.mismatch_diff_violation.sum()
        if "mismatch_diff_violation" in data
        else None,
        "replay_steps": data.steps.sum(),
        "prefix_steps": data.reusable.sum(),
        "prefix_pct": 100 * data.reusable.sum() / data.steps.sum(),
    }


def support(domain, folder):
    assets = Path("results/hierarchical_world_model") / domain / "world_assets"
    spec = "causal_response_frozen" if domain == "exiD" else "interaction_frozen"
    dx, dv = json.loads((assets / f"{spec}.json").read_text())["thresholds"]
    history = pd.read_csv(
        Path("results/evt") / domain / "source_ranking/history.csv.gz"
    )
    tail = history.loc[
        history["tail"] & history.split.eq("train"), "acceleration"
    ].abs()
    for arm in ("fresh", "adaptive", "reallocated"):
        dest = folder.parent / "diagnostic_search/allocation/0" / arm
        attempts = pd.read_csv(dest / "attempts.csv.gz", low_memory=False)
        ref = pd.read_csv(dest / "support.csv.gz")
        run = pd.read_csv(dest / "executed_support.csv.gz")
        assert ref.attempt.equals(attempts.attempt) and run.attempt.equals(
            attempts.attempt
        )
        mask = attempts.eligible & run.speed.notna()
        assert np.allclose(ref.speed[mask], run.speed[mask])
        difference = 0.2 * (run.acceleration - ref.acceleration).abs()
        early = []
        for i in attempts.loc[attempts.eligible, "attempt"]:
            trace = pd.read_pickle(dest / "traces" / f"{i:06}.pkl.gz")["Emp"]
            if not trace["takeovers"]:
                continue
            event = min(trace["takeovers"], key=lambda e: e["frame"])
            if event["frame"] == 5:
                position = event.get(
                    "position_delta_m", event.get("trigger_pos_delta_m")
                )
                speed = event.get(
                    "speed_delta_mps", event.get("trigger_speed_delta_mps")
                )
                assert mask[i] and np.isclose(speed, difference[i], atol=1e-4)
                early.append((i, position < dx and speed >= dv))
        idx = [i for i, _ in early]
        for name, group in (
            ("admitted", attempts.eligible),
            ("F_attempts", attempts.F),
            ("D", attempts.D),
        ):
            r, x = ref[group], run[group]
            yield {
                "arm": arm,
                "group": name,
                "n": group.sum(),
                "train_tail_n": tail.count(),
                "train_tail_abs_a95": tail.quantile(0.95),
                "ref_abs_a50": r.acceleration.abs().median(),
                "ref_abs_a95": r.acceleration.abs().quantile(0.95),
                "run_abs_a50": x.acceleration.abs().median(),
                "run_abs_a95": x.acceleration.abs().quantile(0.95),
                "ref_inside": r.status.eq("inside").sum(),
                "ref_outside": r.status.eq("outside").sum(),
                "run_inside": x.status.eq("inside").sum(),
                "run_outside": x.status.eq("outside").sum(),
                "run_measured": (mask & group).sum(),
                "position_gate": dx,
                "speed_gate": dv,
                "speed_exceeded": (group & mask & difference.ge(dv)).sum(),
                "first_handover_at_5": group.loc[idx].sum(),
                "speed_only_at_5": sum(1 for i, only in early if only and group[i]),
            }


def main():
    bounds, prefixes, checks = [], [], []
    for (domain, ads), folder in PANELS.items():
        key = {"domain": domain, "ads": ads}
        bounds.extend({**key, **r} for r in effects(domain, folder))
        prefixes.append(
            {**key, **profile("joint_first_trials", candidate_pairs(folder))}
        )
        if domain == "highD" and ads == "diffusion_planner":
            for arm in ("Base", "B"):
                prefixes.append({**key, **profile(arm, planner_pairs(folder, arm))})
        if domain in ("exiD", "rounD"):
            checks.extend({**key, **r} for r in support(domain, folder))
    for name, rows in (
        ("response_sensitivity", bounds),
        ("response_prefix", prefixes),
        ("ego_reference_support", checks),
    ):
        pd.DataFrame(rows).to_csv(TABLES / f"{name}.csv", index=False, na_rep="NA")


if __name__ == "__main__":
    main()
