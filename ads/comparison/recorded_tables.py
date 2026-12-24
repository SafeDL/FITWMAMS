"""Non-blind recorded groups. Keep failures to align and qualify in every list."""

import json
from itertools import combinations

import pandas as pd

from ads.comparison import opponent_pilot as pilot
from ads.comparison.protocol import TABLES


def groups(roster, data, rounds):
    keys = ["window", "group"]
    assert not roster.duplicated(["pool", "ranking", "group"]).any()
    assert not data.duplicated(["window", "method", "iteration"]).any()
    assert data.admitted.equals(data.reason.eq("admitted"))
    assert data.loc[data.admitted, ["valid", "violation"]].notna().all().all()
    assert (data.ads_steps.gt(0) == data.admitted).all()
    data = data.assign(
        unaligned=data.reason.eq("unaligned"),
        invalid=data.admitted & data.valid.eq(False),
        failure=data.valid.eq(True) & data.violation.eq(True),
        cost=data.ads_steps + data.background_steps,
        selected_score=data.method.eq("scored") & data.selected.notna(),
    )
    grouped = data.groupby([*keys, "method"], as_index=False).agg(
        executions=("admitted", "sum"),
        attempts=("iteration", "size"),
        unaligned=("unaligned", "any"),
        admitted=("admitted", "any"),
        invalid=("invalid", "any"),
        failure=("failure", "any"),
        steps=("cost", "sum"),
        selection_s=("selection_s", "sum"),
        scored=("selected_score", "sum"),
        nonzero=("score_nonzero", "sum"),
        changed=("changed", "sum"),
    )
    paired = roster.query("pool=='pair' and ranking=='random'")
    tables = []
    for method, x in grouped.groupby("method"):
        original = method == "original"
        entries = roster if original else paired
        assert set(entries.window) == set(x.window)
        assert x.attempts.between(1, 1 if original else rounds).all()
        joined = entries.merge(x, on=keys, validate="m:1", how="left")
        assert joined.attempts.notna().all()
        tables.append(joined)
    return pd.concat(tables, ignore_index=True)


def compare(data):
    x = data.query("pool=='pair' and ranking=='random'")
    a = x.pivot(index=["group", "window"], columns="method", values="failure")
    assert a.notna().all().all()
    for control, test in combinations(("original", "fallback", "scored"), 2):
        yield {
            "control": control,
            "test": test,
            "groups": len(a),
            "common": (a[control] & a[test]).sum(),
            "gained": (~a[control] & a[test]).sum(),
            "lost": (a[control] & ~a[test]).sum(),
        }


def summary():
    records = []
    pairs = []
    for d in ("rounD", "exiD"):
        folder = pilot.ROOTS[d] / "recorded"
        spec = json.loads((folder / "protocol.json").read_text())
        df = groups(
            pd.read_csv(folder / "lists.csv"),
            pd.read_csv(folder / "outcomes.csv"),
            spec["rounds"],
        )
        assert df.window.nunique() == spec["windows"]
        assert len(df.query("method=='scored'")) == spec["paired"]
        pairs.extend(dict(domain=d, **row) for row in compare(df))
        records.append(df.assign(domain=d))
    data = pd.concat(records, ignore_index=True)
    keys = ["domain", "pool", "ranking", "method"]
    metrics = [
        "attempts",
        "executions",
        "admitted",
        "unaligned",
        "invalid",
        "failure",
        "steps",
        "selection_s",
        "scored",
        "nonzero",
        "changed",
    ]
    for name, fields in (
        ("recorded_regression", keys),
        ("recorded_by_recording", keys + ["recording_id"]),
    ):
        grouped = data.groupby(fields)
        result = grouped[metrics].sum().assign(groups=grouped.size())
        result.to_csv(TABLES / (name + ".csv"))
        if fields == keys:
            print(result.to_string())
    pd.DataFrame(pairs).to_csv(TABLES / "recorded_pairs.csv", index=False)


if __name__ == "__main__":
    summary()
