"""Root-paired decomposition of qualification and policy effects across traffic modes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ads.comparison.intervals import paired
from ads.comparison.protocol import ADS, TABLES, sha256

EXID = ADS / "exiD/carl"
IMITATION = EXID / "imitation"
PANELS = {
    ("highD", agent): ADS / "highD/safety/mechanism" / agent
    for agent in ["carl", "diffusion_planner"]
}
PANELS.update(
    {
        (domain, agent): ADS / domain / agent / "mechanism"
        for domain, agent in [
            ("exiD", "carl"),
            ("inD", "vector_planner"),
            ("rounD", "flow_planner"),
        ]
    }
)
MODES = ["R", "A", "Route-IDM", "Det", "Emp"]


def cross(a, b, prefix):
    assert a.index.equals(b.index) and a.notna().all() and b.notna().all()
    return {
        f"{prefix}_{key}": int(value.sum())
        for key, value in zip(
            ("both", "lost", "gained", "neither"),
            (a & b, a & ~b, ~a & b, ~a & ~b),
            strict=True,
        )
    }


def decompose(ref, emp, tag):
    common = ref.eligible & emp.eligible
    change = emp.verified.astype(int) - ref.verified.astype(int)
    lo, hi = paired(change * 1000, tag, "qualification")[:, 0]
    assert ((~ref.verified | ref.eligible) & (~emp.verified | emp.eligible)).all()
    flips = cross(ref.verified, emp.verified, "q")
    assert change.sum() == flips["q_gained"] - flips["q_lost"]
    row = dict(
        n=len(ref),
        common_eligible=common.sum(),
        net=change.sum(),
        common_net=change[common].sum(),
        exclusive_net=change[~common].sum(),
        per1000=change.mean() * 1000,
        lo=lo,
        hi=hi,
        gain_per1000=flips["q_gained"] * 1000 / len(ref),
        loss_per1000=flips["q_lost"] * 1000 / len(ref),
        **flips,
        **cross(ref.violation, emp.violation, "v"),
        **cross(ref.eligible, emp.eligible, "eligible"),
        **cross(ref.reproduced, emp.reproduced, "replay"),
        **cross(ref.verified[common], emp.verified[common], "common_q"),
    )
    if "start" in ref:
        both = ref.verified & emp.verified & ref.start.notna() & emp.start.notna()
        row.update(
            starts_known=both.sum(),
            different_start=(both & (ref.start != emp.start)).sum(),
        )
    for name, x in [("other", ref), ("emp", emp)]:
        cens = x.reason.eq("budget_censored")
        row[name + "_budget_censored"] = cens.sum()
        row[name + "_censored_flip"] = (cens & change.ne(0)).sum()
    return row


def paired_policy(before, after, tag):
    assert before.index.equals(after.index)
    delta = after.violation.astype(int) - before.violation.astype(int)
    safe = (
        ~before.violation
        & ~after.violation
        & (before.physical_steps == after.physical_steps)
    )
    lo, hi = paired(delta * 100, tag, "policy")[:, 0]
    return {
        "n": len(delta),
        "eliminated": delta.eq(-1).sum(),
        "added": delta.eq(1).sum(),
        "delta_pp": delta.mean() * 100,
        "lo": lo,
        "hi": hi,
        "collision_delta": (after.collision.sum() - before.collision.sum()),
        "offroad_delta": (after.offroad.sum() - before.offroad.sum()),
        "background_invalid_delta": (
            before.world_valid_prefix.sum() - after.world_valid_prefix.sum()
        ),
        "progress_n": safe.sum(),
        "progress_delta_m": (after.progress_m - before.progress_m)[safe].mean(),
    }


def open_loop(path, base):
    data = pd.read_csv(path / "open_loop.csv.gz")
    assert set(data.instance) == set(base.index[base.eligible])
    assert (
        data.groupby("instance").size().eq(2).all()
        and not data.duplicated(["instance", "family"]).any()
    )
    assert (data.full_pass == data.replay_steps.gt(0)).all()
    agg = []
    for stage in ("preview_pass", "full_pass"):
        cut = (
            data.steps.lt(data.start + data.preview_steps) & data.truncated
            if stage == "preview_pass"
            else data.truncated
        )
        known = data.open_pass.notna() & ~cut
        ok = data.open_pass.eq(True)
        result = data[stage]
        counts = pd.DataFrame(
            {
                "open_only": known & ok & ~result,
                "closed_only": known & ~ok & result,
                "both": known & ok & result,
                "neither": known & ~ok & ~result,
                "short_plan": data.open_pass.isna(),
                "truncated": cut,
                "unresolved": ~known,
                "execution_steps": data.steps,
                "replay_steps": data.replay_steps,
            }
        )
        by = counts.groupby(data.instance).sum()
        by.assign(horizon=stage).to_csv(path / (stage + "_roots.csv"))
        for key, mask in [
            ("all", np.ones(len(data), bool)),
            ("yield", data.family.eq("yield")),
            ("clear", data.family.eq("clear")),
        ]:
            part = counts[mask]
            agg.append(
                dict(
                    horizon=stage,
                    family=key,
                    n=len(part),
                    roots=data[mask].instance.nunique(),
                    **part.sum().to_dict(),
                )
            )
    pd.DataFrame(agg).to_csv(path / "preview_summary.csv", index=False)


def summarize(data, alignment, key):
    base = data.query("arm=='Base'").copy()
    base[["eligible", "reproduced", "verified"]] = base[
        ["eligible", "reproduced", "verified"]
    ].astype(bool)
    assert (base.verified <= base.reproduced).all() and (
        base.eligible <= base.violation
    ).all()
    arms = {
        name: x.set_index("instance").sort_index() for name, x in base.groupby("mode")
    }
    emp = arms["Emp"]
    qualified = []
    policies = []
    differences = []
    for name, x in arms.items():
        if name != "Emp":
            qualified.append(dict(comparator=name, **decompose(x, emp, (*key, name))))
    for arm, rows in data[data.arm != "Base"].groupby("arm"):
        effects = {}
        assert set(rows["mode"]) == {"Emp", "Det"}
        for name, q in rows.groupby("mode"):
            before = arms[name]
            after = q.set_index("instance").sort_index()
            policies.append(
                dict(
                    arm=arm,
                    mode=name,
                    **paired_policy(before, after, (*key, arm, name)),
                )
            )
            effects[name] = after.violation.astype(int) - before.violation.astype(int)
        contrast = (effects["Emp"] - effects["Det"]) * 100
        lo, hi = paired(contrast, *key, arm, "interaction")[:, 0]
        differences.append(
            {
                "arm": arm,
                "n": len(emp),
                "emp_pp": effects["Emp"].mean() * 100,
                "det_pp": effects["Det"].mean() * 100,
                "difference_pp": contrast.mean(),
                "lo": lo,
                "hi": hi,
                "favorable": contrast.lt(0).sum(),
                "adverse": contrast.gt(0).sum(),
            }
        )
    totals = []
    for (mode, arm), q in data.groupby(["mode", "arm"]):
        row = {
            "mode": mode,
            "arm": arm,
            "n": len(q),
            "violation": q.violation.sum(),
            "collision": q.collision.sum(),
            "offroad": q.offroad.sum(),
            "progress_m": q.progress_m.mean(),
            "physical_steps": q.physical_steps.sum(),
            "background_invalid": (~q.world_valid_prefix).sum(),
        }
        if arm == "Base":
            a = alignment[alignment["mode"] == mode]
            assert set(a.instance) == set(emp.index) and len(a) == len(emp)
            row.update(
                **q[["eligible", "reproduced", "verified", "witness_steps", "attempts"]]
                .sum()
                .to_dict(),
                common_steps=a.common.mean(),
                action_changes=a.first_action.count(),
                first_action_step=a.first_action.mean(),
                max_dv=a.max_dv.max(),
                deviation_m=a.deviation.mean(),
                deviation_n=a.deviation.count(),
                pre_deviation_m=a.pre_deviation.mean(),
                pre_n=a.pre_deviation.count(),
                budget_censored=q.reason.eq("budget_censored").sum(),
            )
        totals.append(row)
    return {
        "totals": pd.DataFrame(totals),
        "qualification": pd.DataFrame(qualified),
        "effects": pd.DataFrame(policies),
        "interaction": pd.DataFrame(differences),
        "reasons": base.groupby(["mode", "reason"], dropna=False)
        .size()
        .reset_index(name="n"),
    }


def mechanism(key, path):
    frame = pd.read_csv(path / "outcomes.csv.gz")
    aligned = pd.read_csv(path / "alignment.csv.gz")
    target = 13 if key == ("highD", "carl") else 11 if key[0] == "highD" else 7
    assert (
        len(frame) == 1024 * target
        and frame.root.nunique() == frame.instance.nunique() == 1024
    )
    assert frame.groupby("instance").root.nunique().eq(1).all()
    assert not frame.duplicated(["instance", "mode", "arm"]).any()
    assert (
        set(frame["mode"]) == set(MODES)
        and frame.groupby(["mode", "arm"]).size().eq(1024).all()
    )
    assert (frame.violation == (frame.collision | frame.offroad)).all()
    info = summarize(frame, aligned, key)
    if key[0] == "exiD":
        open_loop(
            path, frame.query("arm=='Base' and mode=='Emp'").set_index("instance")
        )
    for name, t in info.items():
        t.insert(0, "ads", key[1])
        t.insert(0, "domain", key[0])
        t.to_csv(path / (name + ".csv"), index=False)
    return info


def pilot():
    p = IMITATION / "pilot"
    prefix = pd.read_csv(p / "prefix.csv")
    assert len(prefix) == 1344 and prefix.prefix_verified.all()
    q = pd.read_csv(p / "qualification.csv")
    arms = {m: x.set_index("instance").sort_index() for m, x in q.groupby("mode")}
    assert len(q) == 896 and q.instance.nunique() == 448
    out = decompose(arms["R"], arms["Emp"], "pilot")
    pd.DataFrame([out]).to_csv(p / "decomposition.csv", index=False)
    q.groupby(["mode", "reason"]).agg(
        n=("instance", "size"),
        failures=("violation", "sum"),
        eligible=("eligible", "sum"),
        reproduced=("reproduced", "sum"),
        qualified=("verified", "sum"),
        collisions=("collision", "sum"),
        offroad=("offroad", "sum"),
        steps=("steps", "sum"),
        witness=("witness_steps", "sum"),
        attempts=("attempts", "sum"),
    ).to_csv(p / "reasons.csv")
    rows = []
    rules = pd.read_csv(p / "common_start.csv")
    assert len(rules) == 448 * 4 and rules.duplicate.all()
    for rule, t in prefix.groupby("rule"):
        row = {
            "rule": rule,
            "n": len(t),
            "handover": t.handover.count(),
            "first_state": t.state.count(),
            "command": t.command.count(),
            "ego": t.ego_command.count(),
            "constraint": t.constraint_difference.count(),
            "state_prior": t.state.lt(t.handover).sum(),
            "command_prior": t.command.lt(t.handover).sum(),
        }
        if rule != "Base":
            x = rules[rules.family == rule]
            lr = x.pivot(index="instance", columns="mode", values="safe")
            row.update(
                **cross(lr.R, lr.Emp, "safe"),
                steps=x.steps.sum(),
                repeat=x.replay_steps.sum(),
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(p / "common_summary.csv", index=False)
    anchors = pd.read_csv(p / "anchors.csv")
    assert anchors.groupby("instance").size().eq(2).all()
    anchors.groupby(["family", "arm"]).agg(
        n=("instance", "size"),
        censored=("censored", "sum"),
        position_m=("position_m", "mean"),
        yaw_rad=("yaw_rad", "mean"),
        speed_mps=("speed_mps", "mean"),
    ).to_csv(p / "anchor_summary.csv")


def training():
    raw = pd.read_csv(IMITATION / "raw_roster.csv")
    selected = raw[raw.draw_order.notna()]
    assert (
        len(selected) == 500
        and not selected.duplicated(["recording_id", "ego_id"]).any()
    )
    m = json.loads((EXID / "repair/materials.json").read_text())
    cases = {}
    for file, digest in m["ledger_sha256"].items():
        assert sha256(Path(file)) == digest
        t = pd.read_csv(file).query("qualified==True")
        for r in t.itertuples():
            cases.setdefault(r.instance_id, r.root_id)
    summary = []
    action = None
    for name in ["Raw-Tail-BC", "Action-Only", "Full"]:
        folder = IMITATION / name
        draws = pd.read_csv(folder / "draws.csv")
        updates = pd.read_csv(folder / "updates.csv")
        assert (
            draws.groupby("step").size().eq(12).all()
            and len(draws) == 3000
            and len(updates) == 250
        )
        observed = name == "Raw-Tail-BC"
        if observed:
            assert set(draws.instance) == set(selected.instance_id)
        else:
            assert set(draws.instance) <= cases.keys()
            assert (
                draws.instance.map(cases).nunique()
                == m["distinct_search_roots_selected"]
            )
        changed = None
        if name == "Action-Only":
            action = draws
        if name == "Full":
            cols = ["step", "instance", "draw", "alternative"]
            pd.testing.assert_frame_equal(draws[cols], action[cols])
            changed = (draws.chosen != action.chosen).sum()
        grad = draws[draws.action_gradient_norm > 0]
        summary.append(
            dict(
                arm=name,
                n=draws.instance.nunique(),
                updates=len(updates),
                slots=len(draws),
                repeated=len(draws) - draws.instance.nunique(),
                alternate=draws.alternative.sum(),
                changed_from_action=changed,
                nonzero_draws=len(grad),
                nonzero_instances=grad.instance.nunique(),
                nonzero_updates=updates.tail_gradient.gt(0).sum(),
                train_s=updates.seconds.iloc[-1],
                search_roots=draws.instance.map(cases).nunique()
                if not observed
                else None,
                gradient_roots=grad.instance.map(cases).nunique()
                if not observed
                else None,
                **(
                    {k: 0 for k in m["physical_steps"]}
                    if observed
                    else m["physical_steps"]
                ),
            )
        )
    pd.DataFrame(summary).to_csv(IMITATION / "training_cost.csv", index=False)


if __name__ == "__main__":
    pilot()
    training()
    outputs = [mechanism(k, p) for k, p in PANELS.items()]
    for name in outputs[0]:
        pd.concat([o[name] for o in outputs], ignore_index=True).to_csv(
            TABLES / ("mechanism_" + name + ".csv"), index=False
        )
