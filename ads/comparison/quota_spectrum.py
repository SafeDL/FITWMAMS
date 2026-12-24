"""M1 site-standardized band contrasts and the natural-prior Base execution.

The tail M1 bank is sealed elsewhere. This module only reads its outcomes, and
seals and executes the natural acceptance bank once so that the low-risk base
B0 (R_SEI <= u) joins the observed-support bands on every dataset.
"""

import argparse
import fcntl
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.stats import fisher_exact, norm

from ads.comparison import acceptance as study
from ads.comparison import matching_search as matching
from ads.comparison import quota_scale
from ads.comparison.protocol import ADS, DOMAINS, SEED, freeze, sha256
from ads.comparison.quota_scale import OUTPUT, scales
from process_dataset.shared import risk_bands

SIZE = 7500
OUTCOMES = {"composite": "violation", "collision": "collision", "offroad": "offroad"}
TAIL_BANDS = ("B1", "B2", "B3", "extrapolation", "OOS")
SPECTRUM = (
    "B0_natural",
    "B0_tail",
    "B1_tail",
    "B2",
    "B3",
    "extrapolation",
    "OOS",
)
LOCK = OUTPUT / "natural_design.json"
POOL = OUTPUT / "natural_pool.csv"
FRONT = OUTPUT / "natural_admission.csv"
BASE = OUTPUT / "natural_base"
BANDS = OUTPUT / "quota_band_decomposition.csv"
SWAPPED = OUTPUT / "quota_swapped_contrasts.csv"
SPECTRUM_TABLE = OUTPUT / "quota_full_spectrum.csv"


def ratio(a, b):
    if b:
        return a / b
    return np.inf if a else np.nan


def cmh_one_sided(frame, group_col, target, reference, outcome_col, site_col="topology"):
    """One-sided Cochran-Mantel-Haenszel test that target exceeds reference within sites."""
    excess = variance = 0.0
    for _, rows in frame.groupby(site_col):
        up = rows[rows[group_col] == target][outcome_col].astype(int)
        down = rows[rows[group_col] == reference][outcome_col].astype(int)
        n1, n0 = len(up), len(down)
        n = n1 + n0
        if n1 == 0 or n0 == 0 or n < 2:
            continue
        m1 = int(up.sum() + down.sum())
        m0 = n - m1
        excess += up.sum() - n1 * m1 / n
        variance += n1 * n0 * m1 * m0 / (n * n * (n - 1))
    if variance <= 0:
        return {"z": np.nan, "p": np.nan}
    z = excess / np.sqrt(variance)
    return {"z": float(z), "p": float(norm.sf(z))}


def standardized_rate(frame, group_col, group, outcome_col, weights, site_col="topology"):
    """Percent rate with each site weighted by its share in the reference mix."""
    rows = frame[frame[group_col] == group]
    rate = rows.groupby(site_col)[outcome_col].mean()
    sites = rate.index.intersection(weights.index)
    if not len(sites):
        return np.nan
    w = weights.loc[sites] / weights.loc[sites].sum()
    return float(100 * (w * rate.loc[sites]).sum())


def pooled_contrast(events_a, n_a, events_b, n_b):
    if not n_a or not n_b:
        return {"rr": np.nan, "pp": np.nan, "p": np.nan}
    p = fisher_exact(
        [[events_a, n_a - events_a], [events_b, n_b - events_b]],
        alternative="greater",
    ).pvalue
    return {
        "rr": ratio(events_a / n_a, events_b / n_b),
        "pp": 100 * (events_a / n_a - events_b / n_b),
        "p": p,
    }


def site_standardized_contrast(
    frame, group_col, target, reference, outcome_col, weights, site_col="topology"
):
    """Contrast restricted to sites observed in both groups and in the weights."""
    both = frame[frame[group_col].isin([target, reference])]
    seen = both.groupby(site_col)[group_col].nunique()
    sites = seen.index[seen.eq(2)].intersection(weights.index)
    both = both[both[site_col].isin(sites)]
    w = weights.loc[sites] / weights.loc[sites].sum() if len(sites) else weights.iloc[:0]
    rates = {
        g: 100 * float((w * both[both[group_col] == g].groupby(site_col)[outcome_col].mean().loc[sites]).sum())
        for g in (target, reference)
    } if len(sites) else {target: np.nan, reference: np.nan}
    a = both[both[group_col] == target][outcome_col].astype(int)
    b = both[both[group_col] == reference][outcome_col].astype(int)
    pooled = pooled_contrast(int(a.sum()), len(a), int(b.sum()), len(b))
    cmh = cmh_one_sided(both, group_col, target, reference, outcome_col, site_col)
    return {
        "target_pct": rates[target],
        "reference_pct": rates[reference],
        "rr": ratio(rates[target], rates[reference]),
        "pp": rates[target] - rates[reference],
        "fisher_p": pooled["p"],
        "cmh_z": cmh["z"],
        "cmh_p": cmh["p"],
    }


def classify_full_spectrum(risk, prior, threshold, limits):
    """Label risks on the shared B0 -> B1 -> B2 -> B3 scale of the POT threshold u."""
    values = np.asarray(risk, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite reference risk")
    if prior == "natural":
        return np.where(values <= threshold, "B0_natural", "natural_above_u")
    if prior != "tail":
        raise ValueError("Unknown prior")
    labels = np.full(values.shape, "B0_tail", dtype=object)
    labels[values > threshold] = "B1_tail"
    labels[values > limits[0]] = "B2"
    labels[values > limits[1]] = "B3"
    labels[values > limits[2]] = "extrapolation"
    labels[values >= limits[3]] = "OOS"
    return labels


def groups():
    return dict(study.GROUPS)


def tail_outcomes(group):
    data = pd.read_csv(OUTPUT / f"{group}_quota_execution.csv.gz")
    for column in OUTCOMES.values():
        data[column] = data[column].astype(bool)
    return data


def band_decomposition():
    rows = []
    for group, (domain, planner) in groups().items():
        data = tail_outcomes(group)
        observed = data[data.evt.isin(["B1", "B2", "B3"])]
        weights = observed.topology.value_counts(normalize=True).sort_index()
        for name, column in OUTCOMES.items():
            low = data[data.evt == "B1"]
            for band in TAIL_BANDS:
                part = data[data.evt == band]
                row = dict(
                    domain=domain,
                    planner=planner,
                    outcome=name,
                    band=band,
                    n=len(part),
                    events=int(part[column].sum()),
                    pooled_pct=100 * part[column].mean() if len(part) else np.nan,
                    site_std_pct=standardized_rate(data, "evt", band, column, weights),
                )
                if band != "B1":
                    pooled = pooled_contrast(
                        row["events"], len(part), int(low[column].sum()), len(low)
                    )
                    std = site_standardized_contrast(
                        data, "evt", band, "B1", column, weights
                    )
                    row.update(
                        pooled_vs_B1_rr=pooled["rr"],
                        pooled_vs_B1_pp=pooled["pp"],
                        pooled_vs_B1_p=pooled["p"],
                        std_vs_B1_rr=std["rr"],
                        std_vs_B1_pp=std["pp"],
                        cmh_vs_B1_z=std["cmh_z"],
                        cmh_vs_B1_p=std["cmh_p"],
                    )
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(BANDS, index=False)
    return table


def swapped_contrasts():
    roster = pd.read_csv(OUTPUT / "quota_roster.csv")
    rows = []
    for group, (domain, planner) in groups().items():
        data = tail_outcomes(group).set_index("root_id")
        part = roster[roster.domain == domain]
        for (size, method), cells in part.groupby(["size", "method"]):
            if method == "free":
                continue
            sets = {p: set(c.root_id) for p, c in cells.groupby("profile")}
            deep = sorted(sets["1:2:3"] - sets["3:2:1"])
            light = sorted(sets["3:2:1"] - sets["1:2:3"])
            assert len(deep) == len(light) == size // 3
            frame = pd.concat(
                [
                    data.loc[deep].assign(arm="B3"),
                    data.loc[light].assign(arm="B1"),
                ]
            )
            counts = frame.groupby(["topology", "arm"]).size().unstack(fill_value=0)
            assert counts.B1.equals(counts.B3)
            for name, column in OUTCOMES.items():
                up = frame[frame.arm == "B3"][column]
                down = frame[frame.arm == "B1"][column]
                pooled = pooled_contrast(int(up.sum()), len(up), int(down.sum()), len(down))
                cmh = cmh_one_sided(frame, "arm", "B3", "B1", column)
                rows.append(
                    dict(
                        domain=domain,
                        planner=planner,
                        size=size,
                        method=method,
                        outcome=name,
                        swapped_n=len(up),
                        b1_events=int(down.sum()),
                        b3_events=int(up.sum()),
                        b1_pct=100 * down.mean(),
                        b3_pct=100 * up.mean(),
                        rr=pooled["rr"],
                        pp=pooled["pp"],
                        fisher_p=pooled["p"],
                        cmh_z=cmh["z"],
                        cmh_p=cmh["p"],
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(SWAPPED, index=False)
    return table


def natural_history(domain, planner):
    root = ADS / domain / planner
    if domain == "highD":
        base = root / "repair/independent"
        cols = ["instance_id", "root", "exogenous_sha256", "policy_stream_id"]
        if planner == "carl":
            return pd.read_csv(base / "paired.csv", usecols=cols + ["panel"]).query(
                "panel=='natural_generated'"
            )[cols]
        return pd.read_csv(base / "natural_generated.csv", usecols=cols)
    if domain == "rounD":
        panel = json.loads((root / "independent/sealed_panels.json").read_text())[
            "cohorts"
        ]["natural"]
        return pd.DataFrame(panel)[
            ["instance_id", "root_id", "physical_key", "reference_identity"]
        ]
    path = root / (
        "independent/Base.csv" if domain == "exiD" else f"evaluation/{SEED}/Base.csv"
    )
    return (
        pd.read_csv(
            path, usecols=["source", "instance_id", "root_sha256", "exogenous_sha256"]
        )
        .query("source=='natural'")
        .drop(columns="source")
    )


def natural_isolation(domain, bank):
    keys = matching.identities(bank)
    result = {}
    for group, (d, planner) in study.GROUPS.items():
        if d != domain:
            continue
        panel = natural_history(d, planner)
        assert (
            len(panel) == panel.instance_id.nunique() == 5000
            and panel.notna().all().all()
        )
        overlaps = {k: len(keys.intersection(panel[k])) for k in panel}
        assert not any(overlaps.values()), (group, overlaps)
        result[group] = {"stage_3_2": len(panel), "overlap": overlaps}
    reserved = matching.verify(domain)
    assert keys <= reserved
    tail = pd.read_csv(OUTPUT / "quota_pool.csv", dtype=str).query("domain==@domain")
    denied = study.trial.previous(domain, "formal")
    denied.update(matching.identities(tail))
    root = matching.root(domain)
    for folder in (root, root.parent / "formal"):
        for file in folder.rglob("attempts.csv.gz"):
            denied.update(matching.keys(file))
        for file in folder.rglob("progress.pkl"):
            if not (file.parent / "attempts.csv.gz").exists():
                denied.update(
                    matching.identities(pd.DataFrame(pd.read_pickle(file)["rows"]))
                )
    if domain in study.native.DOMAINS:
        denied.update(
            matching.keys(study.intake.folder(domain).parent / "uniform_intake.csv.gz")
        )
    for file in OUTPUT.glob(f"{domain}_conditional_knots/*.csv"):
        denied.update(matching.keys(file))
    assert keys.isdisjoint(denied), (domain, len(keys & denied))
    return {
        "groups": result,
        "identities": len(keys),
        "reserved": len(keys & reserved),
        "development_search_repair_overlap": len(keys & denied),
    }


def natural_stock(domain):
    registry = study.inputs(domain, SIZE)
    bank = registry[registry.paired & registry.prior.eq("natural")].copy()
    assert len(bank) == SIZE and bank.topology.nunique() == study.intake.SITES[domain]
    charges = []
    for layer, group in bank.groupby("layer", sort=False):
        path = study.intake.folder(domain) / layer
        cost = pd.read_csv(path / "cost.csv")
        cost = cost[cost.batch.isin(group.batch)].copy()
        assert cost.admitted.sum() == len(group)
        for row in cost.itertuples():
            assert sha256(path / f"{row.batch:03d}.pkl.gz") == row.sha256
        charges.append(
            cost.assign(
                domain=domain, layer=layer, rejected=cost.proposed - cost.admitted
            )
        )
    model, _ = study.intake.levels(domain)
    limits = scales(domain)["evt"]
    cols = ["layer", "batch", "ordinal", "topology", "risk", *study.intake.IDENTITIES]
    x = bank[cols].assign(domain=domain)
    x["spectrum"] = classify_full_spectrum(x.risk, "natural", float(model.u), limits)
    return x, pd.concat(charges), natural_isolation(domain, bank)


def lock_files():
    files = [POOL, FRONT, Path(__file__), Path(quota_scale.__file__)]
    files.extend(
        Path(m.__file__)
        for m in (
            study,
            study.intake,
            study.execution,
            study.execution.end_risk,
            study.execution.retention,
            study.execution.lane,
            study.execution.lane.native,
            study.execution.lane.vector,
            study.execution.controls,
            study.execution.controls.curves.ring,
            risk_bands,
        )
    )
    return files


def register_natural():
    pools, charges, audit = [], [], {}
    for d in DOMAINS:
        x, cost, audit[d] = natural_stock(d)
        print(d, audit[d], flush=True)
        pools.append(x)
        charges.append(cost)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path, frame in [(POOL, pd.concat(pools)), (FRONT, pd.concat(charges))]:
        if path.exists():
            assert frame.to_csv(index=False) == path.read_text()
        else:
            frame.to_csv(path, index=False)
    freeze(
        LOCK,
        {
            "master": SEED,
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "world": "Emp",
            "shield": False,
            "purpose": "final_test",
            "batch": study.WIDTH,
            "per_domain": SIZE,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "selection": "acceptance.paired natural: 5000 core + 2500 extension",
            "threshold": {
                d: float(study.intake.levels(d)[0].u) for d in DOMAINS
            },
            "scales": {d: quota_scale.manifest(d) for d in DOMAINS},
            "isolation": audit,
            "weights": {
                g: study.execution.weights(*dm)["Base"] for g, dm in groups().items()
            },
            "files": {str(p): sha256(p) for p in lock_files()},
        },
    )


def check_natural(group):
    lock = json.loads(LOCK.read_text())
    for file, digest in lock["files"].items():
        assert sha256(Path(file)) == digest, file
    assert (
        study.execution.weights(*study.GROUPS[group])["Base"] == lock["weights"][group]
    )
    assert (
        lock["batch"] == study.WIDTH and lock["world"] == "Emp" and not lock["shield"]
    )
    assert lock["master"] == SEED and lock["purpose"] == study.execution.MODE
    return lock, sha256(LOCK)


def natural_batches(group):
    d, _ = study.GROUPS[group]
    pool = pd.read_csv(POOL, float_precision="round_trip").query("domain==@d")
    cost = pd.read_csv(FRONT).query("domain==@d").set_index(["layer", "batch"])
    for (layer, b), rows in pool.groupby(["layer", "batch"], sort=False):
        src = study.intake.folder(d) / layer / f"{b:03d}.pkl.gz"
        dest = BASE / group / layer
        for start in range(0, len(rows), study.WIDTH):
            yield (
                dest / f"{b:03d}-{start:03d}.pkl.gz",
                src,
                cost.loc[(layer, b), "sha256"],
                start,
                rows.iloc[start : start + study.WIDTH],
            )


def execute_natural(group, worker, workers):
    assert 0 <= worker < workers
    d, m = study.GROUPS[group]
    spec, digest = check_natural(group)
    assert spec["device"] == torch.cuda.get_device_name() and spec["torch"] == str(
        torch.__version__
    )
    engine = study.execution.Executor(d, m, arms=("Base",))
    current = None
    for index, (file, src, checksum, start, rows) in enumerate(natural_batches(group)):
        if index % workers != worker or file.exists():
            continue
        file.parent.mkdir(parents=True, exist_ok=True)
        pending = file.with_suffix(".pending.gz")
        with pending.open("a+b") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if file.exists():
                continue
            if current != src:
                assert sha256(src) == checksum
                items = pd.read_pickle(src)[1]
                current = src
            part = items[start : start + study.WIDTH]
            ids = [
                i.instance_hash if d == "highD" else i[0]["instance_id"] for i in part
            ]
            assert ids == rows.instance_id.tolist()
            batch = [study.intake.controls.decode(d, i, engine.obs) for i in part]
            before = perf_counter()
            values = list(engine.rollouts(batch, "Base", set(ids)))
            elapsed = perf_counter() - before
            assert sorted(ids) == sorted(r["instance"] for r in values)
            for r in values:
                assert 0 < r["steps"] <= 149 and np.isfinite(r["progress_m"])
                assert r["violation"] == (r["collision"] or r["offroad"])
                assert not r.get("verified") or (
                    r["world_valid_prefix"] and r["violation"]
                )
                r.update(
                    arm="Base",
                    weight=spec["weights"][group],
                    batch_share_s=elapsed / len(values),
                )
            pd.to_pickle((digest, values), pending)
            pending.replace(file)
            print(group, index, round(elapsed, 2), flush=True)


def natural_complete(group):
    return all(path.exists() for path, *_ in natural_batches(group))


def natural_outcomes(group):
    _, digest = check_natural(group)
    records = []
    for path, _, _, _, rows in natural_batches(group):
        stamp, results = pd.read_pickle(path)
        assert stamp == digest and sorted(rows.instance_id) == sorted(
            r["instance"] for r in results
        )
        for row in results:
            assert row["arm"] == "Base"
            row.pop("shape", None)
            records.append(row)
    x = pd.DataFrame(records).rename(columns={"instance": "instance_id"})
    assert len(x) == x.instance_id.nunique() == SIZE
    x["usable"] = x.world_valid_prefix & ~x.truncated
    x["failure"] = x.violation & x.usable
    x["qualified"] = x.verified.eq(True)
    domain = study.GROUPS[group][0]
    pool = pd.read_csv(POOL, float_precision="round_trip").query("domain==@domain")
    return pool.merge(x, on="instance_id", validate="1:1")


def full_spectrum_report():
    if not LOCK.exists():
        return None
    rows = []
    for group, (domain, planner) in groups().items():
        if not natural_complete(group):
            continue
        natural = natural_outcomes(group)
        natural.to_csv(OUTPUT / f"{group}_natural_execution.csv.gz", index=False)
        tail = tail_outcomes(group)
        model, _ = study.intake.levels(domain)
        u = float(model.u)
        tail["band"] = classify_full_spectrum(tail.risk, "tail", u, scales(domain)["evt"])
        natural["band"] = natural.spectrum
        tail["prior"], natural["prior"] = "tail", "natural"
        for column in OUTCOMES.values():
            natural[column] = natural[column].astype(bool)
        cols = ["topology", "band", "prior", *OUTCOMES.values()]
        data = pd.concat([natural[cols], tail[cols]], ignore_index=True)
        observed = data[data.band.isin(["B1_tail", "B2", "B3"])]
        weights = observed.topology.value_counts(normalize=True).sort_index()
        data["total"] = data.prior.map({"natural": "natural_all", "tail": "tail_all"})
        for name, column in OUTCOMES.items():
            base = data[data.band == "B0_natural"]
            for band in (*SPECTRUM, "natural_above_u"):
                part = data[data.band == band]
                row = dict(
                    group=group,
                    domain=domain,
                    planner=planner,
                    outcome=name,
                    band=band,
                    n=len(part),
                    events=int(part[column].sum()),
                    pooled_pct=100 * part[column].mean() if len(part) else np.nan,
                    site_std_pct=standardized_rate(data, "band", band, column, weights),
                )
                if band != "B0_natural" and len(part):
                    pooled = pooled_contrast(
                        row["events"], len(part), int(base[column].sum()), len(base)
                    )
                    std = site_standardized_contrast(
                        data, "band", band, "B0_natural", column, weights
                    )
                    row.update(
                        pooled_vs_B0_rr=pooled["rr"],
                        pooled_vs_B0_pp=pooled["pp"],
                        pooled_vs_B0_p=pooled["p"],
                        std_vs_B0_rr=std["rr"],
                        std_vs_B0_pp=std["pp"],
                        cmh_vs_B0_z=std["cmh_z"],
                        cmh_vs_B0_p=std["cmh_p"],
                    )
                rows.append(row)
            whole = site_standardized_contrast(
                data, "total", "tail_all", "natural_all", column, weights
            )
            rows.append(
                dict(
                    group=group,
                    domain=domain,
                    planner=planner,
                    outcome=name,
                    band="tail_all_vs_natural_all",
                    n=int((data.total == "tail_all").sum()),
                    site_std_pct=whole["target_pct"],
                    std_vs_B0_rr=whole["rr"],
                    std_vs_B0_pp=whole["pp"],
                    pooled_vs_B0_p=whole["fisher_p"],
                    cmh_vs_B0_z=whole["cmh_z"],
                    cmh_vs_B0_p=whole["cmh_p"],
                )
            )
    if not rows:
        return None
    table = pd.DataFrame(rows)
    table.to_csv(SPECTRUM_TABLE, index=False)
    return table


def report():
    band_decomposition()
    swapped_contrasts()
    full_spectrum_report()


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="report", choices=["report", "seal", *study.GROUPS])
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "report":
        report()
    elif args.stage == "seal":
        register_natural()
    else:
        execute_natural(args.stage, args.worker, args.workers)
