"""Follow each physical rear slot, censor before impact and match visible history only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ads.comparison.highD import brake_reference as ref
from ads.comparison.highD.continuation_modes import OUT, audit, modes
from ads.comparison.intervals import interval, paired
from ads.comparison.protocol import seed, sha256

DT = 0.04
KEYS = ["instance", "arm", "mode", "slot"]
H = ref.HISTORY


def first(mask):
    return int(np.argmax(mask)) if np.any(mask) else -1


def bounds(values):
    ok = values[np.isfinite(values)]
    return np.quantile(ok, [0.05, 0.95]) if len(ok) >= ref.MINIMUM else (np.nan, np.nan)


def match(support, config, feature, category, n, sim):
    ids, d = support.neighbors(category, feature)
    indices = ids[d <= config["radius"]][:50]
    pool = support.pool
    recs = pool["recording"][indices]
    ok = len(indices) >= ref.MINIMUM and len(set(recs)) >= config["minimum_recordings"]
    info = {
        "matches": len(indices),
        "recordings": len(set(recs)),
        "supported": ok,
        "distance20": d[ref.MINIMUM - 1] if len(d) >= ref.MINIMUM else np.inf,
        "indices": " ".join(map(str, indices)),
    }
    if not ok:
        return info
    measures = ref.metrics(*(pool[k][indices] for k in ("speed", "front", "gap")), n)
    for k, values, value in zip(ref.METRICS, measures.T, sim, strict=True):
        low, high = bounds(values)
        info[k + "_q05"] = low
        info[k + "_q95"] = high
        if np.isfinite(value) and np.isfinite(low):
            info[k + "_out"] = float(value < low or value > high)
    return info


def describe(item, episode, slot, nstop, contact, support, config):
    r, s, t = episode
    size = item.event.vehicle_dimensions
    active = item.event.valid
    speed = np.linalg.norm(s[:, :, 2:4], axis=-1).astype(float)
    a = np.diff(speed, axis=0) / DT
    own = speed[:, 0]
    gap = s[:, 0, 0] - s[:, slot, 0] - (size[slot, 0] + size[0, 0]) / 2
    aligned = abs(s[:, slot, 1] - s[:, 0, 1]) <= (size[slot, 1] + size[0, 1]) / 2
    behind = aligned & (s[:, slot, 0] < s[:, 0, 0])
    closing = speed[:, slot] - own
    signal = (own[H:] - own[:-H]) / (H * DT)
    detected = first(signal <= -1)
    start = H + max(0, detected)
    end = min(start + ref.WINDOW, nstop)
    j = slot - 1
    info = {
        "instance": r["instance"],
        "root": r["root"],
        "mode": r["mode"],
        "arm": r["arm"],
        "slot": slot,
        "flagged": t["crashed"][-1, slot],
        "det_partner": slot == contact,
        "initial_rear": behind[0],
        "steps": r["steps"],
        "terminal": r["violation"],
        "common_stop": nstop,
        "contact_step": first(t["crashed"][:, slot]),
        "overlap_step": first(t["collision_pairs"][:, 0, slot]),
        "handover": first(t["takeover_started"][:, j]),
        "first_prediction": first(t["takeover_score"][:, j] >= 1 / 16)
        if r["mode"] != "Det"
        else None,
        "interaction_step": first(
            t["takeover_interaction_score"][:, j] >= 0.8392310738563538
        ),
        "brake_step": first(a[:, slot] <= -1),
        "ego_brake_step": first(a[:, 0] <= -1),
        "constraint_change": first(behind & (gap < gap[0] - 0.5)),
        "ttc_alert": first(behind & (closing > 0) & (gap <= 1.5 * closing)),
        "limit_frames": int((a[:nstop, slot] <= -7.99).sum()),
        "abnormal": int(((a[:nstop, slot] < -8.01) | (a[:nstop, slot] > 4.01)).sum()),
        "supported": False,
        "matches": 0,
        "recordings": 0,
        "anchor": start,
        "n": end - start,
    }
    if start >= nstop or end - start < 5:
        return dict(info, status="short")
    if not behind[start] or gap[start] <= 0:
        return dict(info, status="outside_corridor")
    lateral = abs(s[start, :, 1] - s[start, slot, 1])
    occupied = bool(
        (
            active
            & (lateral > 2)
            & (lateral < 6)
            & (abs(s[start, :, 0] - s[start, slot, 0]) <= 30)
        ).any()
    )
    category = int(size[slot, 0] >= 8) * 4 + int(size[0, 0] >= 8) * 2 + int(occupied)
    feature = np.array(
        [speed[start, slot], gap[start], closing[start], signal[start - H]]
    )
    n = end - start
    window = slice(start - H, end + 1)
    metrics = ref.metrics(
        speed[None, window, slot], own[None, window], gap[None, window], n
    )[0]
    info.update(
        dict(zip(ref.FEATURES, feature)),
        category=category,
        **dict(zip(ref.METRICS, metrics)),
    )
    info.update(match(support, config, feature, category, n, metrics))
    return dict(info, status="matched" if info["supported"] else "unknown")


def describe_root(item, group, support, config):
    result = []
    for arm in ("Base", "B"):
        data = {r["mode"]: (r, s, t) for r, s, t in group if r["arm"] == arm}
        det = data["Det"][0]
        common = min(r["steps"] - int(r["violation"]) for r, _, _ in data.values())
        contact = det["unique_crashed_slot"]
        for slot in np.flatnonzero(item.event.valid[1:]) + 1:
            for episode in data.values():
                res = describe(item, episode, slot, common, contact, support, config)
                res.update(det=det["violation"], emp=data["Emp"][0]["violation"])
                result.append(res)
    return result


def comparisons(data, support):
    subset = data[data.status.isin(["unknown", "matched"])].copy()
    subset["unknown"] = ~subset.supported
    rows = []
    rng = np.random.default_rng(seed("highD", "rear", "recordings"))
    recs = np.unique(support.pool["recording"])
    weights = rng.multinomial(len(recs), np.full(len(recs), 1 / len(recs)), size=500)
    for arm, part in subset.groupby("arm"):
        for mode in ("Det", "Nom") if arm == "Base" else ("Det",):
            g = part[part["mode"].isin([mode, "Emp"])]
            for key in ["unknown", *(k + "_out" for k in ref.METRICS)]:
                if key not in g:
                    continue
                wide = g.pivot(
                    index=["root", "slot"], columns="mode", values=key
                ).dropna()
                if wide.empty:
                    continue
                means = wide.astype(float).groupby(level=0).mean()
                delta = (means.Emp - means[mode]) * 100
                lo, hi = paired(delta, arm, mode, key)[:, 0]
                rows.append(
                    {
                        "arm": arm,
                        "comparator": mode,
                        "metric": key,
                        "slots": len(wide),
                        "roots": len(delta),
                        "emp_pct": 100 * means.Emp.mean(),
                        "other_pct": 100 * means[mode].mean(),
                        "delta_pp": delta.mean(),
                        "lo": lo,
                        "hi": hi,
                    }
                )
    references = []
    for rec, rows_in_rec in pd.DataFrame(
        {
            "recording": support.pool["recording"],
            "stimulus": support.pool["features"][:, 3],
        }
    ).groupby("recording"):
        references.append(
            {
                "recording": rec,
                "n": len(rows_in_rec),
                "strong": (rows_in_rec.stimulus <= -3).sum(),
                "severe": (rows_in_rec.stimulus <= -5).sum(),
            }
        )
    refs = pd.DataFrame(references).set_index("recording").loc[recs]
    rates = []
    for key in ("strong", "severe"):
        lo, hi = interval(100 * (weights @ refs[key]) / (weights @ refs.n))
        rates.append(
            {
                "event": key,
                "n": refs.n.sum(),
                "count": refs[key].sum(),
                "pct": 100 * refs[key].sum() / refs.n.sum(),
                "lo": lo,
                "hi": hi,
            }
        )
    pd.DataFrame(rates).to_csv(OUT / "following_stimuli.csv", index=False)
    return pd.DataFrame(rows)


def main():
    config = json.loads((OUT / "following.json").read_text())
    assert config["source"] == sha256(Path(ref.__file__))
    support = ref.Support(ref.read(config["train"]))
    roster = pd.read_csv(modes.DEST / "streams.csv").query("panel=='mechanism'")
    rows = []
    for start in range(0, 1024, 16):
        batch = {
            r["instance"]: []
            for r in roster.iloc[start : start + 16].to_dict("records")
        }
        for arm, mode in (
            ("B", "Det"),
            ("B", "Emp"),
            ("Base", "Emp"),
            ("Base", "Det"),
            ("Base", "Nom"),
        ):
            for episode in pd.read_pickle(
                OUT / "traces" / f"{arm}_{mode}_{start:04}.pkl.gz"
            ):
                batch[episode[0]["instance"]].append(episode)
        for record in roster.iloc[start : start + 16].to_dict("records"):
            item = audit.load_case(record)
            group = batch[record["instance"]]
            assert len(group) == 5
            rows.extend(describe_root(item, group, support, config))
    data = pd.DataFrame(rows)
    assert not data.duplicated(KEYS).any()
    paired_roots = pd.read_csv(OUT / "paired_roots.csv")
    data = data.merge(
        paired_roots[
            [
                "instance",
                "stratum",
                "Base_Emp_violation",
                "Base_Det_violation",
                "B_Emp_violation",
                "B_Det_violation",
            ]
        ],
        on="instance",
        validate="m:1",
    )
    data["change"] = np.where(
        data["mode"] == "Nom",
        np.nan,
        np.where(
            data["mode"] == "Emp",
            data.B_Emp_violation.astype(int) - data.Base_Emp_violation.astype(int),
            data.B_Det_violation.astype(int) - data.Base_Det_violation.astype(int),
        ),
    )
    data.to_csv(OUT / "rear_slots.csv.gz", index=False)
    summary = (
        data.groupby(["arm", "mode", "stratum", "change", "status"], dropna=False)
        .agg(
            slots=("slot", "size"),
            roots=("root", "nunique"),
            limit_frames=("limit_frames", "sum"),
            abnormal=("abnormal", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "rear_support.csv", index=False)
    contrasts = comparisons(data, support)
    contrasts.to_csv(OUT / "rear_contrasts.csv", index=False)
    print(data.groupby(["arm", "mode", "status"]).size())
    print(
        data.query("arm=='Base' and stratum=='only_Det' and det_partner")
        .groupby(["mode", "status"])
        .size()
    )


if __name__ == "__main__":
    main()
