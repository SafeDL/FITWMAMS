"""Reconcile observed-route registrations with Git blobs, without touching the gates."""

import hashlib
import io
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE = Path("results/ads/rounD/flow_planner")
SEARCH = BASE / "search/observed_routes"
WITNESS = BASE / "witness_gate_observed_routes"
WORLD = Path("results/hierarchical_world_model/rounD/gate_a")
OLD = "ed744a05f45fa52306d86f47e8e0c6a472354d9e"
REFACTOR = "a64e327fee5fe69f517a1aa56898e91bc23cafb7"
VERSIONS = [OLD, REFACTOR, "worktree"]


def blob(version, path):
    if version == "worktree":
        return (ROOT / path).read_bytes() if (ROOT / path).is_file() else None
    obj = f"{version}:{path}"
    if subprocess.run(
        ["git", "cat-file", "-e", obj], check=False, cwd=ROOT, stderr=subprocess.DEVNULL
    ).returncode:
        return None
    return subprocess.check_output(["git", "cat-file", "blob", obj], cwd=ROOT)


def changes(old, new, key=""):
    if old == new:
        return []
    if isinstance(old, dict) and isinstance(new, dict):
        return [
            field
            for k in sorted(old.keys() | new.keys())
            for field in changes(old.get(k), new.get(k), f"{key}.{k}" if key else k)
        ]
    return [key]


def audit(version):
    rows = []

    def check(path, role, registered="", source="", declared=""):
        raw = blob(version, path)
        past = blob(OLD, path)
        if role == "missing_execution":
            if raw is not None:
                raise ValueError(f"Re-audit newly available execution evidence: {path}")
            rows.append(
                {
                    "version": version,
                    "path": str(path),
                    "role": role,
                    "status": "absent",
                }
            )
            return
        sha = hashlib.sha256(raw).hexdigest()
        mismatch = registered and sha != registered
        if mismatch != (role == "witness" and version != OLD) and registered:
            raise ValueError(f"Broken registration: {version} {path}")
        data = json.loads(raw) if path.suffix == ".json" else raw
        changed = (
            changes(json.loads(past), data)
            if path.suffix == ".json"
            else ([] if past == raw else ["bytes"])
        )
        if version == "worktree" and raw != blob(REFACTOR, path):
            raise ValueError(f"Live file differs from refactor: {path}")
        rows.append(
            {
                "version": version,
                "path": str(path),
                "role": role,
                "status": "mismatch"
                if mismatch
                else ("match" if registered else "anchor"),
                "registered_by": str(source),
                "declared_path": declared,
                "registered_sha256": registered,
                "actual_sha256": sha,
                "same_bytes_as_old": raw == past,
                "changed_fields_vs_old": "|".join(changed),
            }
        )
        return data

    gate_path = SEARCH / "search_gate.json"
    gate = check(gate_path, "gate")
    proto = SEARCH / "experiment.json"
    plan = check(proto, "protocol", gate["search_protocol_sha256"], gate_path)
    if rows[-1]["changed_fields_vs_old"] != (
        "" if version == OLD else "witness_gate_sha256"
    ):
        raise ValueError("Unexpected protocol change")
    roots = check(
        SEARCH / "shared_roots_admission.csv",
        "admission",
        plan["admission_sha256"],
        proto,
    )
    admitted = pd.read_csv(io.BytesIO(roots))
    if (
        plan["roots"] != 80
        or admitted.selected.sum() != 80
        or admitted[admitted.selected].root_id.nunique() != 80
    ):
        raise ValueError("Unexpected shared admission")
    gate_w = WITNESS / "witness_gate.json"
    witness = check(gate_w, "witness", plan["witness_gate_sha256"], proto)
    protocol_w = WITNESS / "protocol.json"
    inputs = check(protocol_w, "witness_protocol", witness["protocol_sha256"], gate_w)
    check(
        WORLD / "deployment.json",
        "deployment",
        inputs["gate_a_deployment_sha256"],
        protocol_w,
    )
    for declared, sha in inputs["sources_sha256"].items():
        path = (
            BASE / "audit/audit_gate.json"
            if declared.endswith("/audit_gate.json")
            else WORLD / "flow_full_native_lqr_outcomes.csv"
        )
        check(path, "witness_input", sha, protocol_w, declared)
    for name, sha in witness["evidence_sha256"].items():
        check(WITNESS / name, "witness_evidence", sha, gate_w)
    for name, sha in gate["evidence_sha256"].items():
        check(SEARCH / name, "evidence", sha, gate_path)
        if not rows[-1]["same_bytes_as_old"]:
            raise ValueError("Search evidence changed")
    ledger = pd.read_csv(
        io.BytesIO(blob(version, SEARCH / "equal_cost_summary.csv"))
    ).set_index(["method", "repetition", "endpoint"], verify_integrity=True)
    for rep in plan["repetitions"]:
        check(SEARCH / f"common_{rep}.json", "missing_execution")
        for method in plan["methods"]:
            key = f"{method}_{rep}"
            check(SEARCH / f"{key}.csv", "missing_execution")
            name = key + "_summary.json"
            receipt = check(
                SEARCH / name, "receipt", gate["arm_receipts_sha256"][name], gate_path
            )
            scope = receipt["scope"]
            matched = scope["protocol_sha256"] == gate["search_protocol_sha256"]
            if (
                scope["method"] != method
                or scope["repetition"] != rep
                or matched != (version == OLD or method == "uniform_subset")
                or rows[-1]["changed_fields_vs_old"]
                != ("" if version == OLD else "scope.protocol_sha256")
                or sum(receipt["costs"].values()) != receipt["physical_steps"]
                or receipt["physical_steps"] != plan["credits_per_arm"]
                or plan["credits_per_arm"] != 450000
            ):
                raise ValueError("Unexpected receipt content")
            for item in receipt["diversity"]:
                registered = ledger.loc[(method, rep, item["endpoint"])]
                for k, v in {
                    **item,
                    **receipt["costs"],
                    "physical_steps": receipt["physical_steps"],
                }.items():
                    if k != "endpoint" and abs(registered[k] - v) > 1e-9:
                        raise ValueError(f"{name} differs from summary at {k}")
            rows[-1].update(
                embedded_protocol=scope["protocol_sha256"],
                actual_protocol=gate["search_protocol_sha256"],
                protocol_match=matched,
                physical_steps=receipt["physical_steps"],
            )
    table = pd.DataFrame(rows)
    if (
        table.role.value_counts().to_dict()
        != {
            "gate": 1,
            "protocol": 1,
            "admission": 1,
            "witness": 1,
            "witness_protocol": 1,
            "deployment": 1,
            "witness_input": 2,
            "witness_evidence": 3,
            "evidence": 5,
            "receipt": 9,
            "missing_execution": 12,
        }
        or gate["status"] != "pass"
        or witness["status"] != "pass"
    ):
        raise ValueError("Incomplete historical gates")
    return table


def main():
    rows = pd.concat([audit(v) for v in VERSIONS], ignore_index=True)
    rows["physical_steps"] = rows.physical_steps.astype("Int64")
    rows.to_csv(ROOT / SEARCH.parent / "receipt_history.csv", index=False)
    print(rows.query("role == 'receipt'").groupby(["version", "protocol_match"]).size())


if __name__ == "__main__":
    main()
