"""Apply calibrated Val rules to the 1,024 common mechanism scenarios per group."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from ads.comparison import nominal_mechanism as panel
from ads.comparison.protocol import SEED, freeze, sha256
from hierarchical_world_model.comparison import paired_validation as val


def inputs(group):
    domain, planner = panel.GROUPS[group]
    folder = panel.joint.PANELS[domain, planner]
    spec = panel.joint.lane.read(folder / "execution.json")
    if domain == "highD":
        # The old witness call omitted the evaluation purpose. Compare the
        # entire runner with that two-call change reverted in memory.
        source = Path(panel.joint.high.__file__)
        code = source.read_bytes()
        call = b"execute_candidate(item, factory, candidate, purpose=item.purpose)"
        assert code.count(call) == 2
        old = code.replace(call, b"execute_candidate(item, factory, candidate)")
        assert hashlib.sha256(old).hexdigest() == spec["source"]
        spec = dict(spec, source=sha256(source))
    cases, assets = panel.joint.inputs(domain, planner, folder, spec)
    roster = panel.joint.roster(folder).set_index("instance", verify_integrity=True)
    assert len(cases) == 1024 and set(cases) == set(roster.index)
    panel.domain, panel.planner, panel.assets = domain, planner, assets
    panel.threshold = spec["threshold" if domain == "rounD" else "det_m"]
    if domain == "highD":
        previous = pd.read_csv(folder / "outcomes.csv.gz").query("arm=='Base'")
        assert previous.groupby("instance").stream.nunique().eq(1).all()
        panel.streams = dict(zip(previous.instance, previous.stream, strict=True))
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
