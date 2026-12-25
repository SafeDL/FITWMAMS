"""Apply calibrated Val rules to the 1,024 common mechanism scenarios per group."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from ads.common.randomness import PolicyRandomContext
from ads.comparison import nominal_mechanism as panel
from ads.comparison.protocol import SEED, freeze, sha256
from hierarchical_world_model.comparison import paired_validation as val
from tools.artifact_paths import relocated_source_digest


def inputs(group, *, include_outcomes=True):
    domain, planner = panel.GROUPS[group]
    folder = panel.joint.PANELS[domain, planner]
    spec = panel.joint.lane.read(folder / "execution.json")
    if domain == "highD":
        source = Path(panel.joint.high.__file__)
        spec = dict(spec, source=relocated_source_digest(source, spec["source"]))
    cases, assets = panel.joint.inputs(domain, planner, folder, spec)
    if include_outcomes:
        roster = panel.joint.roster(folder).set_index("instance", verify_integrity=True)
    else:
        # Replays need only the sealed scene identities, independent of old outcomes.
        roots = {}
        for key, case in cases.items():
            if domain == "highD":
                roots[key] = case["root"]
            elif domain == "rounD":
                roots[key] = case["root_id"]
            else:
                roots[key] = case[0]["root_sha256"]
        roster = pd.DataFrame({"root": roots}).rename_axis("instance")
    assert len(cases) == roster.root.nunique() == 1024 and set(cases) == set(roster.index)
    panel.domain, panel.planner, panel.assets = domain, planner, assets
    panel.threshold = spec["threshold" if domain == "rounD" else "det_m"]
    if domain == "highD":
        field = "carl_stream" if planner == "carl" else "stream"
        streams = {key: case[field] for key, case in cases.items()}
        for key, stream in streams.items():
            expected = PolicyRandomContext(planner, SEED, "development", key).identity
            if stream != expected or roster.at[key, "root"] != cases[key]["root"]:
                raise ValueError(f"{group} 机制场景或策略随机源不符 {key}")
        if include_outcomes:
            previous = pd.read_csv(folder / "outcomes.csv.gz").query("arm=='Base'")
            assert previous.groupby("instance").stream.nunique().eq(1).all()
            assert dict(zip(previous.instance, previous.stream, strict=True)) == streams
        panel.streams = streams
    return cases, roster


def load(domain, record, root):
    if domain == "highD":
        item = panel.high_audit.load_case(record)
        assert item.root_sample_id == root
    elif domain == "rounD":
        item = panel.joint.traffic.entry(record)
        assert item[0]["root_id"] == root
    else:
        item = record
        assert item[0]["root_sha256"] == root
    return item


def execute(group, worker, workers):
    domain, planner = panel.GROUPS[group]
    val.register(domain)
    dest = val.folder(domain)
    rule = val.chosen(domain)
    cases, roster = inputs(group)
    width = {"highD": 16, "rounD": 8}.get(domain, 1)
    folder = dest / planner
    freeze(
        folder / "protocol.json",
        {
            "master": SEED,
            "rule": sha256(dest / "rule.json"),
            "width": width,
            "group": group,
            "source": sha256(Path(__file__)),
            "execution": sha256(Path(panel.__file__)),
            "roster": sha256(panel.joint.PANELS[domain, planner] / "outcomes.csv.gz"),
            "replay": "new Emp and alternatives in identical batches, log archived discrepancies",
            "original": sha256(panel.joint.PANELS[domain, planner] / "execution.json"),
            "arms": list(val.ARMS),
        },
    )
    keys = list(cases)
    assert 0 <= worker < workers
    start = perf_counter()
    for offset in range(worker * width, len(keys), workers * width):
        file = folder / f"{offset:04d}.csv"
        if file.exists():
            continue
        batch = keys[offset : offset + width]
        rows = {k: {"instance": k, "root": roster.at[k, "root"]} for k in batch}
        items = [load(domain, cases[k], rows[k]["root"]) for k in batch]
        reference = {}
        for name, config in val.settings(rule).items():
            counts = Counter()

            def record(b, f, i, decision, counts=counts):
                counts["decisions"] += 1
                counts["preexisting"] += int(decision.preexisting)
                counts["anomalies"] += int(decision.infeasible_both)

            with val.gate(domain, config, record):
                begin = perf_counter()
                output = list(panel.replay(items, "Emp"))
                duration = perf_counter() - begin
            assert sorted(r["instance"] for r, _ in output) == sorted(batch)
            for result, trace in output:
                key = result["instance"]
                assert result["violation"] == (result["collision"] or result["offroad"])
                fields = {k: result[k] for k in panel.FIELDS}
                fields.update(
                    handovers=len(trace["handover"]), batch_share_s=duration / width
                )
                if name == "Emp":
                    reference[key] = trace
                    for k in (
                        "world_valid_prefix",
                        "violation",
                        "collision",
                        "offroad",
                        "physical_steps",
                    ):
                        fields["archived_" + k] = roster.at[key, "Emp_" + k]
                    fields["archive_match"] = all(
                        fields[k.removeprefix("archived_")] == v
                        for k, v in fields.items()
                        if k.startswith("archived_")
                    )
                else:
                    fields.update(panel.compare(reference[key], trace))
                if key == batch[0]:
                    fields.update({"batch_" + k: v for k, v in counts.items()})
                rows[key].update({name + "_" + k: v for k, v in fields.items()})
        pending = file.with_suffix(".pending")
        pd.DataFrame(rows.values()).to_csv(pending, index=False)
        pending.replace(file)
        if offset % 32 == worker * width % 32:
            print(group, offset, perf_counter() - start, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=panel.GROUPS)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    execute(args.group, args.worker, args.workers)
