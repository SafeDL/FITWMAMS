"""单因素级联分片及最终编码器的社会证据门控离线核验。"""

import numpy as np
import pandas as pd
import torch

from ads.comparison import submission_audit as frozen
from ads.comparison.audit_safety_transitions import check, save
from hierarchical_world_model.comparison import style_evaluation as observed
from hierarchical_world_model.src import style_encoder as style

DOMAINS = ("highD", "exiD", "rounD", "inD")
METHODS = ("hop1", "hop2", "unbounded")


def efficiency(a, b):
    delta = int(b.handovers.sum() - a.handovers.sum())
    x, y = a.npc_npc_collision, b.npc_npc_collision
    eliminated = int((x & ~y).sum())
    added = int((~x & y).sum())
    net = eliminated - added
    return {
        "extra_handovers": delta,
        "eliminated": eliminated,
        "added": added,
        "net_saved": net,
        "per_net": delta / net if net > 0 else "undefined",
        "per_eliminated": delta / eliminated if eliminated else "undefined",
        "net_background_saved": int(
            a.background_invalid.sum() - b.background_invalid.sum()
        ),
    }


def cascade():
    rows, changes, panels = [], [], []
    for domain in DOMAINS[1:]:
        path = frozen.WORLD / domain / "handover_deepening/cascade"
        data = pd.read_csv(path / f"{domain}_scenarios.csv.gz")
        events = pd.read_csv(path / f"{domain}_events.csv.gz")
        assert set(data.method) == set(events.method) == set(METHODS)
        assert not events.duplicated(["method", "instance", "slot"]).any()
        for method in METHODS:
            part = data[data.method == method].set_index(
                "instance", verify_integrity=True
            )
            e = events[events.method == method]
            assert set(e.instance) <= set(part.index)
            assert part.handovers.equals(
                e.groupby("instance").size().reindex(part.index, fill_value=0)
            )
            assert e.source.eq(0).equals(e.hop.eq(1))
            assert len(part) == 1024
            sources = e[e.source > 0].drop_duplicates(["instance", "source"])
            panels.append(
                part.assign(
                    domain=domain,
                    active_npc_sources=sources.groupby("instance")
                    .size()
                    .reindex(part.index, fill_value=0),
                    hop2_sources=e[e.hop == 2]
                    .groupby("instance")
                    .source.nunique()
                    .reindex(part.index, fill_value=0),
                ).reset_index()
            )
    all_data = pd.concat(panels)
    for domain, frame in [*all_data.groupby("domain"), ("pooled", all_data)]:
        previous = None
        for method in METHODS:
            s = (
                frame[frame.method == method]
                .set_index(["domain", "instance", "root"], verify_integrity=True)
                .sort_index()
            )
            rows.append(
                dict(
                    domain=domain,
                    method=method,
                    n=len(s),
                    cases_with_npc_sources=(s.active_npc_sources > 0).sum(),
                    **{
                        k: s[k].sum()
                        for k in (
                            "handovers",
                            "triggers_hop1",
                            "triggers_hop2",
                            "triggers_hop3plus",
                            "active_npc_sources",
                            "hop2_sources",
                            "npc_npc_collision",
                            "background_invalid",
                        )
                    },
                )
            )
            if previous is not None:
                pd.testing.assert_index_equal(s.index, previous.index)
                changes.append(
                    dict(domain=domain, to_method=method, **efficiency(previous, s))
                )
            previous = s
    checks = {
        k: check([int(r[k]) for r in rows[-3:]], v)
        for k, v in {
            "handovers": [1246, 1369, 1381],
            "npc_npc_collision": [69, 37, 35],
            "background_invalid": [74, 43, 41],
        }.items()
    }
    checks["hop2_events"] = check(int(rows[-2]["triggers_hop2"]), 149)
    for r, expected in zip(changes[-2:], [[123, 32, 3.84], [12, 2, 6.0]], strict=True):
        checks[r["to_method"]] = check(
            [
                r["extra_handovers"],
                r["net_saved"],
                round(r["per_net"], 2) if r["net_saved"] > 0 else "undefined",
            ],
            expected,
        )
    r = changes[-2]
    checks["eliminated"] = check(
        [
            r["eliminated"],
            round(r["per_eliminated"], 2) if r["eliminated"] else "undefined",
        ],
        [34, 3.62],
    )
    save(
        frozen.BENCH / "upgrades/cascade_marginal_audit",
        {"totals": rows, "marginal": changes},
        checks,
        source="handover_deepening/cascade/*_{scenarios,events}.csv.gz",
        unit="独立偏离源按域、场景、触发移交的非自车 source 去重。单跳→两跳→无界。",
    )


def prefix(domain, r):
    straight = domain == "highD"
    index = r.index_id if straight else (r.record, r.index_id)
    log, valid, size, scene = observed.case(domain, "test", index)
    slot = r.slot
    path = None if straight else scene.paths[slot]
    heavy = size[slot, 0] > 7
    if straight:
        limit = observed.train.posted_limit(r.record)
    elif domain == "rounD":
        limit = 13.89
    else:
        heavy = scene.classes[slot] != 0
        limit = style.local_limit(
            scene,
            slot,
            log[r.frame, slot],
            observed.data(domain, "test")[1].speed_limit,
        )

    def conflict(states, mask):
        return observed.train.proposal(scene, slot, states, mask, domain)[1]

    return style.prefix(
        log[: r.frame + 1],
        valid[: r.frame + 1],
        size,
        slot,
        r.frame,
        heavy,
        limit,
        path,
        None if straight else conflict,
    )


@torch.inference_mode()
def intervene(model, h, c, g):
    vehicle = c[:, 0].long()
    values = {}
    for label, level in (("zero", 0.0), ("observed", g[:, 2]), ("one", 1.0)):
        gates = g.clone()
        gates[:, 2] = level
        mu, sd = model(h, c, gates)
        angle = model.decode(mu, sd, vehicle)[:, -1]
        values[label] = torch.stack([mu[:, -1], sd[:, -1], angle], 1)
        other = torch.cat([mu[:, :5], sd[:, :5]], 1)
        if label == "zero":
            fixed = other
        else:
            assert torch.equal(other, fixed)
    prior = torch.stack([model.mu0[vehicle, 5], model.sd0[vehicle, 5]], 1)
    return (values["zero"][:, :2] - prior).abs().amax(0).tolist(), values


def gate():
    selected = pd.read_csv(frozen.BENCH / "upgrades/seam_lambda_selection.csv")
    rows, checks, weights = [], {}, {}
    for domain in DOMAINS:
        assert selected.loc[
            (selected.domain == domain) & selected.selected, "lambda_seam"
        ].tolist() == [0.25]
        root = frozen.WORLD / domain
        path = root / "handover_deepening/seam_smooth/style_0.25.pt"
        weights[domain] = frozen.sha256(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = style.Encoder(domain, state["mu0"], state["sd0"])
        model.load_state_dict(state)
        roster = pd.read_csv(root / "style_takeover/forced_switch_roster_test.csv")
        assert (
            len(roster) == roster.window.nunique() == 500 and roster.frame.eq(50).all()
        )
        samples = [prefix(domain, r) for r in roster.itertuples()]
        h, c, g = [torch.from_numpy(np.stack(x)) for x in zip(*samples, strict=True)]
        drift, values = intervene(model.eval(), h, c, g)
        checks[domain + "_max_abs_mu_sigma_drift"] = check(drift, [0.0, 0.0])
        for level in ("observed", "one"):
            delta = (values[level] - values["zero"]).numpy()
            for j, k in enumerate(("mu6", "sigma6", "angle_rad")):
                v = delta[:, j]
                rows.append(
                    {
                        "domain": domain,
                        "gate": level,
                        "metric": k,
                        "n": len(v),
                        "active": int((g[:, 2] > 0).sum()),
                        "zero_mean": float(values["zero"][:, j].mean()),
                        "mean_delta": v.mean(),
                        "mean_abs": np.abs(v).mean(),
                        "p95_abs": np.quantile(np.abs(v), 0.95),
                        "max_abs": np.abs(v).max(),
                    }
                )
    save(
        frozen.BENCH / "style_gate_audit",
        {"response": rows},
        checks,
        weight_sha256=weights,
        source="seam_smooth/style_0.25.pt + style_takeover/forced_switch_roster_test.csv",
        intervention="实录第 50 帧及此前历史，固定 context（含原社会证据）及前两路门控。对照 e_soc=0，分别代入观测门控与 1，后验均值解码，shift=0。",
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cascade()
    gate()
