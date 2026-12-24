"""Check the frozen policy and summarize handovers in the Step 2 panels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from time import perf_counter

import pandas as pd
import torch

from hierarchical_world_model.comparison import compliant_mechanism as mech
from hierarchical_world_model.comparison import conformal_evaluation as locked
from hierarchical_world_model.comparison import style_evaluation as pilot
from hierarchical_world_model.src import style_autonomous as policy
from process_dataset.shared.recording_split import SEED

GROUPS = ('carl', 'diffusion_planner', 'exiD')
BLIND_GROUPS = {'rounD': 4, 'inD': 6}
# The pilot highway panels wrote 16 scenarios per file. All other panels wrote one.
WIDTH = {'carl': 16, 'diffusion_planner': 16, 'exiD': 1, 'rounD': 1, 'inD': 1}
EMP = locked.EMP
V1 = "路线 Frenet 定向共形移交加既有规则基座"
V2 = "路线 Frenet 定向共形移交加变分因果风格编码器"
DP = locked.LABELS["diffusion_planner"]


def folder(group):
    return pilot.ROOT / mech.panel.GROUPS[group][0] / "style_takeover"


def methods(group):
    pairs = [(name, "Base") for name in (EMP, V1, V2)]
    if group == "diffusion_planner":
        pairs.extend([(V2, "conservative"), (V2, "B")])
    return pairs


def verify_dp():
    joint = mech.panel.joint
    spec = joint.lane.read(mech.continuation.OUT / "protocol.json")
    assert (
        mech.sha256(mech.continuation.student_gate.checkpoints()["B"])
        == spec["weights"]
    )
    original = joint.lane.read(
        joint.PANELS["highD", "diffusion_planner"] / "execution.json"
    )
    assert (
        mech.sha256(joint.high.paths("diffusion_planner")["conservative"])
        == original["deployments"]["conservative"]
    )


def first_events(domain, key, reference, trace):
    pilot.prefix_difference(reference, trace)
    first = min((frame for frame, _ in trace["handover"]), default=None)
    for frame, slot in trace["handover"]:
        if frame == first:
            yield dict(
                instance=key,
                frame=frame,
                slot=slot,
                **pilot.seam(
                    domain,
                    trace["states"][:, slot],
                    reference["states"][:, slot],
                    trace["commands"][:, slot],
                    frame,
                ),
            )


def atomic(table, path):
    pending = path.with_suffix(".pending")
    table.to_csv(
        pending, index=False, compression="gzip" if path.suffix == ".gz" else None
    )
    pending.replace(path)


def mechanism_worker(task):
    group, worker, workers, sanity = task
    if group not in BLIND_GROUPS:
        raise ValueError(f"Sealed pilot group: {group}")
    domain, _ = mech.panel.GROUPS[group]
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    config = locked.chosen(domain)
    cases, roster = mech.source.inputs(group)
    assert len(cases) == roster.root.nunique() == 1024
    if group == "diffusion_planner":
        verify_dp()
    assert torch.cuda.is_available()
    width = WIDTH[group]
    keys = list(cases)
    emp_rule = locked.variants(domain, config)[EMP]
    batches = []
    for start in range(worker * width, 1 if sanity else 1024, workers * width):
        batch = keys[start : start + width]
        items = [
            mech.source.load(domain, cases[key], roster.at[key, "root"])
            for key in batch
        ]
        empirical, reference, rows, events = {}, {}, [], []
        for name, deployment in methods(group):
            emp = name == EMP
            variant = policy.V1 if name == V1 else policy.V2
            with locked.gate(domain, emp_rule if emp else config), (
                nullcontext() if emp else policy.execute(domain, variant, shift=0.0)
            ), (
                pilot.fixed_inference_batch(mech.panel.joint.high.s)
                if not emp and domain == "highD"
                else nullcontext()
            ):
                begin = perf_counter()
                outputs = list(
                    mech.straight(items, deployment)
                    if domain == "highD"
                    else mech.curved(items)
                )
                duration = perf_counter() - begin
            assert sorted(batch) == sorted(result[0]["instance"] for result in outputs)
            for result, trace, counter, target in outputs:
                key = result["instance"]
                row = mech.measure(
                    result,
                    trace,
                    counter,
                    target,
                    empirical.get(key) if deployment == "Base" else None,
                )
                if emp:
                    empirical[key] = trace
                    row["archive_match"] = all(
                        row[field] == roster.at[key, "Emp_" + field]
                        for field in mech.panel.FIELDS
                        if field != "progress_m"
                    )
                else:
                    if domain == 'rounD':
                        row['candidate_triggers'] = row['cf_triggers']
                        row['cf_triggers'] = sum(bool(event['paired']) for event in counter.takeovers)
                    row["auxiliary_only"] = row["handovers"] - row["cf_triggers"]
                    assert row["auxiliary_only"] >= 0
                    if deployment == "Base":
                        if name == V1:
                            reference[key] = trace
                        events.extend(
                            dict(method=name, **event)
                            for event in first_events(
                                domain, key, reference[key], trace
                            )
                        )
                rows.append(
                    dict(
                        instance=key,
                        root=roster.at[key, "root"],
                        method=name,
                        policy=deployment,
                        batch_share_s=duration / width,
                        **row,
                    )
                )
            if sanity:
                differences = sum(not row["archive_match"] for row in rows)
                print(group, "start=0 archive_differences=", differences, flush=True)
                assert differences == 0
                assert torch.cuda.memory_allocated() > 0
                atomic(pd.DataFrame([dict(domain=domain, start=start, batch=width,
                       workers=BLIND_GROUPS[group], device=torch.cuda.get_device_name(),
                       archive_differences=differences)]), folder(group) / 'sanity.csv')
                return
        batches.append((start, rows, events))
        if worker == 0:
            print(group, start, flush=True)
    return batches


def mechanism(group):
    outcomes = folder(group) / f"{group}_benchmark_b.csv.gz"
    handovers = folder(group) / f"{group}_handover_events.csv"
    for path in (outcomes, handovers):
        if path.exists():
            raise FileExistsError(path)
    sanity = pd.read_csv(folder(group) / 'sanity.csv').iloc[0]
    assert sanity.domain == group and sanity.archive_differences == sanity.start == 0
    workers = BLIND_GROUPS[group]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(
            mechanism_worker,
            [(group, index, workers, False) for index in range(workers)],
        )
        batches = sorted((batch for worker in results for batch in worker), key=lambda b: b[0])
    if [start for start, _, _ in batches] != list(range(0, 1024, WIDTH[group])):
        raise ValueError(f"{group} 接管批次不完整")
    raw = pd.DataFrame(row for _, rows, _ in batches for row in rows)
    events = pd.DataFrame(event for _, _, records in batches for event in records)
    grouped = raw.groupby(["method", "policy"])
    assert set(grouped.groups) == set(methods(group))
    assert grouped.size().eq(1024).all() and grouped.root.nunique().eq(1024).all()
    check_events(events, raw)
    atomic(events, handovers)
    atomic(raw, outcomes)


def check_events(events, outcomes):
    keys = ["instance", "frame", "slot"]
    expected = outcomes[
        outcomes.policy.eq("Base")
        & outcomes.method.isin((V1, V2))
        & outcomes.handovers.gt(0)
    ]
    if (
        events.empty
        or set(events.method) != {V1, V2}
        or events[keys].isna().any().any()
        or set(zip(events.instance, events.method, strict=True))
        != set(zip(expected.instance, expected.method, strict=True))
        or events.duplicated([*keys, "method"]).any()
        or not events.groupby(keys).size().eq(2).all()
    ):
        raise ValueError("自然首次接管事件与机制场景未正确配对")


def summarize_seams(group):
    events = locked.mechanism_csv(folder(group) / f"{group}_handover_events.csv")
    outcomes = locked.mechanism_csv(folder(group) / f"{group}_benchmark_b.csv.gz")
    check_events(events, outcomes)
    domain, planner = mech.panel.GROUPS[group]
    return [
        dict(
            domain=domain,
            planner=locked.LABELS[planner],
            method=name,
            events=len(data),
            max_c0_jump_m=data.c0.max(),
            mean_da_switch=data.da.mean(),
            max_da_switch=data.peak.max(),
            mean_dsteer_or_yaw_switch=data.turn.mean(),
            prefix_bitwise_equal=data.equal.eq(True).mean(),
        )
        for name, data in events.groupby("method", sort=False)
    ]


def mechanism_summary(groups):
    old = pd.read_csv(pilot.OUT.parent / "conformal_handover/mechanism.csv")
    static = old[(old.method == locked.STATIC) & (old.policy == "Base")].set_index(
        ["domain", "planner"], verify_integrity=True
    )
    rows = []
    for group in groups:
        domain, planner = mech.panel.GROUPS[group]
        label = locked.LABELS[planner]
        raw = locked.mechanism_csv(folder(group) / f"{group}_benchmark_b.csv.gz")
        panels = {
            pair: data.set_index("instance", verify_integrity=True).sort_index()
            for pair, data in raw.groupby(["method", "policy"])
        }
        emp = panels[EMP, "Base"]
        base = panels[V2, "Base"]
        for name, deployment in methods(group):
            data = panels[name, deployment]
            assert len(data) == data.root.nunique() == 1024 and data.root.equals(
                emp.root
            )
            assert data.violation.equals(data.collision | data.offroad)
            added = data.collision & ~emp.collision
            known = data.target > 0
            change = data.violation.astype(int) - base.violation.astype(int)
            comparable = deployment == "Base"
            seconds = data.batch_share_s.mean()
            rows.append(
                dict(
                    domain=domain,
                    planner=label,
                    method=name,
                    policy="Continuation B" if deployment == "B" else deployment,
                    scenarios=len(data),
                    steps=data.physical_steps.sum(),
                    invalid=(~data.world_valid_prefix).sum(),
                    collisions=data.collision.sum(),
                    offroad=data.offroad.sum(),
                    violations=data.violation.sum(),
                    delta_vs_base_pp=100 * change.mean() if name == V2 else None,
                    added_violations=(change > 0).sum() if name == V2 else None,
                    removed_violations=(change < 0).sum() if name == V2 else None,
                    new_collisions=added.sum() if comparable else None,
                    removed_collisions=(
                        (emp.collision & ~data.collision).sum() if comparable else None
                    ),
                    missed=(
                        (added & known & (data.target_at < 0)).sum()
                        if comparable
                        else None
                    ),
                    unknown_target=(added & ~known).sum() if comparable else None,
                    all_collisions_without_prior_transfer=(
                        data.collision & known & (data.target_at < 0)
                    ).sum(),
                    late=(
                        (
                            added
                            & known
                            & (data.emp_target_at >= 0)
                            & (data.target_at > data.emp_target_at)
                        ).sum()
                        if comparable
                        else None
                    ),
                    handovers=data.handovers.sum(),
                    conflict=data.cf_triggers.sum() if name != EMP else None,
                    auxiliary_only=data.auxiliary_only.sum(min_count=1),
                    archive_differences=(
                        (~data.archive_match.eq(True)).sum() if name == EMP else None
                    ),
                    seconds=seconds,
                    wall_ratio_vs_emp=seconds / emp.batch_share_s.mean(),
                    static_missed=static.at[(domain, label), "missed"],
                )
            )
    return pd.DataFrame(rows)


def fidelity(base, winner):
    return (
        winner.delta_ade_4s_vs_v1_hi < 0
        and winner.delta_fde_4s_vs_v1_hi < 0
        and winner.delta_speed_corr_vs_v1 > 0
        and winner.yield_order_acc >= base.yield_order_acc - 0.015
        and winner.collision_rate <= base.collision_rate + 0.01
        and winner.offroad_rate <= base.offroad_rate + 0.005
    )


def continuous(base, winner):
    return (
        all(
            row.events > 0
            and row.max_c0_jump_m < 0.0004
            and row.prefix_bitwise_equal == 1
            for row in (base, winner)
        )
        and winner.mean_da_switch <= base.mean_da_switch
        and winner.mean_dsteer_or_yaw_switch <= base.mean_dsteer_or_yaw_switch
    )


def domain_table(domain, name):
    path = pilot.ROOT / domain / "style_takeover" / f"{name}.csv"
    table = pd.read_csv(path, float_precision="round_trip")
    if set(table.domain) != {domain}:
        raise ValueError(f"风格接管汇总表数据集不符 {path}")
    return table


def gates(mechanism_table, seams):
    def read(name):
        return pd.concat([domain_table(d, name) for d in pilot.TEST_RECORDS], ignore_index=True)

    test = read("benchmark_a_test").set_index(
        ["domain", "variant"], verify_integrity=True
    )
    forced = (
        read("seam_test")
        .query("source=='test_forced'")
        .set_index(["domain", "variant"], verify_integrity=True)
    )
    audit = (
        read("observability_audit_test")
        .query("group=='e_soc==0'")
        .set_index("domain", verify_integrity=True)
    )
    stress = read("posterior_stress")
    paired = seams.set_index(["domain", "planner", "method"], verify_integrity=True)
    panel = mechanism_table.set_index(
        ["domain", "planner", "method", "policy"], verify_integrity=True
    ).sort_index()
    checks = {
        name: []
        for name in (
            "Gate_A_Test_Fidelity",
            "Gate_B_Seam_Continuity",
            "Gate_C_Mechanism_Ordering",
            "Gate_D_Runtime_Budget",
            "Gate_E_Prefix_Observability",
        )
    }

    def check(index, label, passed):
        if not passed:
            list(checks.values())[index].append(label)

    for domain in pilot.TEST_RECORDS:
        check(
            0,
            domain,
            fidelity(test.loc[domain, policy.V1], test.loc[domain, policy.V2]),
        )
        check(
            1,
            domain + "/forced",
            continuous(forced.loc[domain, policy.V1], forced.loc[domain, policy.V2]),
        )
        prior = audit.loc[domain]
        check(
            4,
            domain,
            prior["count"] > 0
            and prior.e_soc == prior.abs_mu_change == 0
            and prior.sigma == prior.prior_sigma,
        )
    for domain, planner in locked.PLANNERS:
        label = locked.LABELS[planner]
        key = domain + "/" + label
        check(
            1,
            key,
            continuous(paired.loc[domain, label, V1], paired.loc[domain, label, V2]),
        )
        emp = panel.loc[domain, label, EMP, "Base"]
        winner = panel.loc[domain, label, V2, "Base"]
        check(2, key + "/archive", emp.archive_differences == 0)
        check(2, key + "/invalid", winner.invalid <= emp.invalid)
        if domain == "highD" and label == DP:
            check(
                2,
                key + "/policy_invalid",
                (panel.invalid.loc["highD", DP, V2] <= emp.invalid).all(),
            )
        check(2, key + "/missed", winner.missed <= winner.static_missed)
        check(3, key, 0 < winner.wall_ratio_vs_emp <= 1.5)
    check(2, "coverage", len(panel) == 11 and panel.scenarios.eq(1024).all())
    counts = panel.violations.loc["highD", DP, V2]
    check(
        2,
        "ordering",
        counts["conservative"] > counts["Base"] > counts["Continuation B"],
    )
    check(
        4,
        "stress",
        len(stress) == 33 and stress.pre_first_handover_max_diff.eq(0).all(),
    )
    return pd.DataFrame(
        [
            dict(gate=name, passed=not failures, failures=";".join(failures))
            for name, failures in checks.items()
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--groups", required=True)
    args = parser.parse_args()
    groups = args.groups.split(",")
    if len(set(groups)) != len(groups) or not set(groups) <= BLIND_GROUPS.keys():
        parser.error('Only blind groups can be executed')
    for group in groups:
        if (folder(group) / 'sanity.csv').exists() and args.sanity:
            raise FileExistsError(group)
    if args.sanity:
        with ProcessPoolExecutor(max_workers=len(groups)) as pool:
            list(pool.map(mechanism_worker, [(group, 0, 1, True) for group in groups]))
    else:
        for group in groups:
            mechanism(group)
        seams = pd.DataFrame([row for group in groups for row in summarize_seams(group)])
        summary = mechanism_summary(groups)
        for name, table in [
            ("benchmark_b_mechanism", summary),
            ("benchmark_b_seams", seams),
        ]:
            for domain, subset in table.groupby("domain"):
                atomic(subset, pilot.ROOT / domain / "style_takeover" / f"{name}.csv")
