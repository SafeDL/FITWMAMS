"""FITWMAMS Colab 产物本机四道入库验核与原子晋升工具。"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from tools.colab_bundle import atomic_write_json, safe_extract_tar, sha256_file
from tools.colab_runner import MASTER_SEED

PROTECTED_EXACT_FILES = frozenset(
    {
        "results/README.md",
        "results/evt/highD/evt_model.json",
        "results/ads/dataset_comparison/closed_loop/paired_score_statistics.csv",
        "results/ads/dataset_comparison/closed_loop/cross_world_score_statistics.csv",
        "results/ads/dataset_comparison/closed_loop/risk_enrichment_across_worlds.csv",
        "results/ads/dataset_comparison/closed_loop/handback_intersection_summary.csv",
        "results/ads/dataset_comparison/closed_loop/natural_repair_capacity.csv",
        "results/ads/dataset_comparison/closed_loop/efficiency_summary.csv",
        "results/ads/dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv",
        "results/ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv",
        "results/ads/dataset_comparison/closed_loop/observed_support_sensitivity.csv",
        "results/ads/dataset_comparison/closed_loop/round_b1_risk_decomposition.csv",
        "results/ads/dataset_comparison/closed_loop/round_b1_social_sensitivity.csv",
        "results/ads/dataset_comparison/closed_loop/strata_12cell_table.csv",
    }
)
PROTECTED_GLOBS = (
    "results/evt/*/evt_population.json",
    "results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/*",
)
PAIR_COUNT_KEYS = ("pairs", "before", "after", "eliminated", "added")
STAT_TOL = 1e-12


def _is_protected_path(rel_posix: str) -> bool:
    if rel_posix in PROTECTED_EXACT_FILES:
        return True
    return any(fnmatch.fnmatch(rel_posix, pat) for pat in PROTECTED_GLOBS)


def _check_json_finite(value: Any, location: str, errors: list[str]) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            errors.append(f"非有限数值（NaN/Inf）：{location} = {value!r}")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _check_json_finite(item, f"{location}[{idx}]", errors)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _check_json_finite(item, f"{location}.{key}", errors)


def _try_float(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped.upper() == "NA":
            return None
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


def _check_paired_row(row: dict[str, Any], location: str, errors: list[str], atol: float) -> int:
    if not all(k in row for k in PAIR_COUNT_KEYS):
        return 0
    raw_counts = [_try_float(row[k]) for k in PAIR_COUNT_KEYS]
    if any(v is None for v in raw_counts):
        return 0
    if any(not math.isfinite(v) or not float(v).is_integer() for v in raw_counts if v is not None):
        errors.append(f"配对计数非整数或非有限值：{location} {dict(zip(PAIR_COUNT_KEYS, raw_counts))}")
        return 0
    pairs, before, after, eliminated, added = (int(v) for v in raw_counts if v is not None)
    a = before - eliminated
    d = pairs - a - eliminated - added
    if pairs <= 0 or min(a, eliminated, added, d) < 0 or a + added != after:
        errors.append(
            f"配对四格计数不守恒：{location} pairs={pairs}, before={before}, after={after}, "
            f"eliminated={eliminated}, added={added}"
        )
        return 0

    from ads.comparison import submission_audit

    expected: dict[str, float] = {
        "difference_pp": 100.0 * (added - eliminated) / pairs,
        "mcnemar_exact_p": submission_audit.mcnemar_exact(added, eliminated),
    }
    for level, alpha in ((95, 0.05), (99, 0.01)):
        t_lo, t_hi = submission_audit.tango_interval(pairs, added, eliminated, alpha=alpha)
        n_lo, n_hi = submission_audit.newcombe_interval(a, eliminated, added, d, alpha=alpha)
        expected[f"tango_low{level}_pp"] = t_lo
        expected[f"tango_high{level}_pp"] = t_hi
        expected[f"newcombe_low{level}_pp"] = n_lo
        expected[f"newcombe_high{level}_pp"] = n_hi

    checked = 0
    for key, exp_val in expected.items():
        if key not in row:
            continue
        actual = _try_float(row[key])
        if actual is None:
            continue
        checked += 1
        err = abs(actual - exp_val)
        if err > atol:
            errors.append(f"统计复算超差：{location}.{key} actual={actual:.15g} expected={exp_val:.15g} err={err:.3e}")
    return checked


def _scan_table_records(
    extracted_dir: Path,
    shard_id: str,
    budget_steps: int | None,
    errors_g2: list[str],
    errors_g3: list[str],
    atol: float,
) -> int:
    stats_checked = 0
    steps_sum = 0
    saw_steps = False

    for path in sorted(extracted_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(extracted_dir).as_posix()
        suffix = path.suffix.lower()

        if suffix == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors_g2.append(f"JSON 解析失败：{shard_id}/{rel}: {exc}")
                continue
            _check_json_finite(data, f"{shard_id}/{rel}", errors_g2)
            rows = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
            for idx, item in enumerate(rows):
                if isinstance(item, dict):
                    if "physical_steps" in item:
                        val = _try_float(item["physical_steps"])
                        if val is not None:
                            steps_sum += int(val)
                            saw_steps = True
                    stats_checked += _check_paired_row(item, f"{shard_id}/{rel}[{idx}]", errors_g3, atol)
        elif suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row_idx, row in enumerate(reader, start=2):
                    for col, raw in row.items():
                        val = _try_float(raw)
                        if val is not None and not math.isfinite(val):
                            errors_g2.append(f"CSV 非有限数值：{shard_id}/{rel}:L{row_idx}.{col}={raw!r}")
                    if "physical_steps" in row:
                        val = _try_float(row["physical_steps"])
                        if val is not None and math.isfinite(val):
                            steps_sum += int(val)
                            saw_steps = True
                    stats_checked += _check_paired_row(row, f"{shard_id}/{rel}:L{row_idx}", errors_g3, atol)

    if budget_steps is not None and saw_steps and steps_sum > budget_steps:
        errors_g2.append(f"发现物理步超预算：{shard_id} total={steps_sum} > limit={budget_steps}")
    return stats_checked


def verify_staging(
    manifest_path: Path,
    staging_dir: Path,
    *,
    repo_root: Path,
    allow_mixed_gpu: bool = True,
    skip_submission_audit: bool = False,
    atol: float = STAT_TOL,
) -> dict[str, Any]:
    """Run four-gate verification against a pulled Colab checkpoint staging directory."""
    repo = repo_root.resolve()
    manifest_path = manifest_path.resolve()
    staging_dir = staging_dir.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = sha256_file(manifest_path)

    gate1_errors: list[str] = []
    gate1_warnings: list[str] = []
    gate2_errors: list[str] = []
    gate3_errors: list[str] = []
    gate4_errors: list[str] = []

    target_rel = Path(manifest["target_results_dir"]).as_posix().strip("/")
    target_abs = (repo / target_rel).resolve()
    results_root = (repo / "results").resolve()
    if not target_abs.is_relative_to(results_root) or target_abs == results_root:
        gate2_errors.append(f"非法目标目录（须严格位于 results/ 子目录内）：{target_rel}")
    if _is_protected_path(target_rel):
        gate2_errors.append(f"目标目录命中白名单封存路径：{target_rel}")

    code_shas: set[str] = set()
    git_commits: set[str] = set()
    gpu_by_pairing: dict[str, set[str]] = {}
    verified_archives: list[dict[str, Any]] = []
    checked_stats_total = 0

    # Gate 1: completeness, checksums, code provenance, and same-pairing GPU family.
    for shard in manifest["shards"]:
        shard_id = shard["shard_id"]
        done_path = staging_dir / f"{shard_id}.done.json"
        archive_path = staging_dir / f"{shard_id}.tar.gz"
        tmp_archive = staging_dir / f"{shard_id}.tar.gz.tmp"
        tmp_done = staging_dir / f"{shard_id}.done.json.tmp"

        if tmp_archive.exists() or tmp_done.exists():
            gate1_errors.append(f"存在未清理残留 .tmp 文件：{shard_id}")
        if not done_path.is_file():
            gate1_errors.append(f"缺失分片完成回执：{shard_id}.done.json")
            continue
        if not archive_path.is_file():
            gate1_errors.append(f"缺失分片归档文件：{shard_id}.tar.gz")
            continue

        done = json.loads(done_path.read_text(encoding="utf-8"))
        if done.get("status") != "ok":
            gate1_errors.append(f"分片状态异常：{shard_id} status={done.get('status')!r}")
        if done.get("manifest_sha256") != manifest_sha:
            gate1_errors.append(f"分片 manifest 哈希不匹配：{shard_id}")
        actual_sha = sha256_file(archive_path)
        if actual_sha != done.get("output_sha256"):
            gate1_errors.append(f"分片归档 sha256 被篡改或损坏：{shard_id}")
            continue

        if done.get("code_sha256"):
            code_shas.add(str(done["code_sha256"]))
        if done.get("git_commit"):
            git_commits.add(str(done["git_commit"]))
        pair_key = str(done.get("pairing_key") or shard.get("pairing_key") or shard_id)
        gpu_family = str(done.get("gpu_family") or "UNKNOWN")
        gpu_by_pairing.setdefault(pair_key, set()).add(gpu_family)

        # Gate 2 header checks.
        if done.get("master_seed") != MASTER_SEED:
            gate2_errors.append(f"主种子不符：{shard_id} master_seed={done.get('master_seed')!r} != {MASTER_SEED}")
        if ("shield" in shard or "shield" in done) and done.get("shield") is not False:
            gate2_errors.append(f"违反无护盾不变量：{shard_id} shield={done.get('shield')!r}")

        verified_archives.append({"shard": shard, "done": done, "archive_path": archive_path})

    if len(code_shas) > 1:
        gate1_errors.append(f"不同分片使用了不一致的 code_sha256：{sorted(code_shas)}")
    if len(git_commits) > 1:
        gate1_errors.append(f"不同分片使用了不一致的 git_commit：{sorted(git_commits)}")
    for pair_key, families in sorted(gpu_by_pairing.items()):
        if len(families) > 1:
            msg = f"同一配对键 {pair_key} 跨 GPU 族混拼：{sorted(families)}"
            if allow_mixed_gpu:
                gate1_warnings.append(msg)
            else:
                gate1_errors.append(msg)

    # Gates 2 & 3 content checks inside a temporary extraction directory.
    with tempfile.TemporaryDirectory(prefix="fitwmams_verify_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        for item in verified_archives:
            shard = item["shard"]
            shard_id = shard["shard_id"]
            extract_dir = tmp_root / shard_id
            try:
                rel_files = safe_extract_tar(item["archive_path"], extract_dir)
            except ValueError as exc:
                gate2_errors.append(f"分片归档安全检查失败：{shard_id}: {exc}")
                continue

            for rel in rel_files:
                dest_rel = f"{target_rel}/{shard_id}/{rel}"
                if _is_protected_path(dest_rel):
                    gate2_errors.append(f"试图写入白名单封存文件：{dest_rel}")
                dest_full = repo / dest_rel
                if dest_full.is_file() and dest_full.stat().st_size > 0:
                    gate2_errors.append(f"目标路径已存在非空文件（禁止覆写）：{dest_rel}")

            budget_steps = shard.get("budget_physical_steps")
            checked_stats_total += _scan_table_records(
                extract_dir,
                shard_id,
                int(budget_steps) if budget_steps is not None else None,
                gate2_errors,
                gate3_errors,
                atol,
            )

    # Gate 4: baseline white-listed submission tables remain untouched.
    if not skip_submission_audit:
        proc = subprocess.run(
            [sys.executable, "-m", "ads.comparison.submission_audit", "--verify"],
            cwd=repo,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[:400]
            gate4_errors.append(f"submission_audit --verify 失败（rc={proc.returncode}）：{detail}")

    passed = not (gate1_errors or gate2_errors or gate3_errors or gate4_errors)
    return {
        "schema": "fitwmams.ingest_verification.v1",
        "exp_id": manifest["exp_id"],
        "manifest_sha256": manifest_sha,
        "target_results_dir": target_rel,
        "shard_count": manifest["shard_count"],
        "verified_shards": len(verified_archives),
        "checked_statistics": checked_stats_total,
        "passed": passed,
        "gates": {
            "gate1_provenance_and_gpu": {"passed": not gate1_errors, "errors": gate1_errors, "warnings": gate1_warnings},
            "gate2_invariants_and_safety": {"passed": not gate2_errors, "errors": gate2_errors},
            "gate3_independent_stats": {"passed": not gate3_errors, "errors": gate3_errors, "atol": atol},
            "gate4_submission_audit": {
                "passed": not gate4_errors,
                "skipped": skip_submission_audit,
                "errors": gate4_errors,
            },
        },
    }


def ingest_staging(
    manifest_path: Path,
    staging_dir: Path,
    *,
    repo_root: Path,
    allow_mixed_gpu: bool = True,
    skip_submission_audit: bool = False,
    atol: float = STAT_TOL,
) -> dict[str, Any]:
    report = verify_staging(
        manifest_path,
        staging_dir,
        repo_root=repo_root,
        allow_mixed_gpu=allow_mixed_gpu,
        skip_submission_audit=skip_submission_audit,
        atol=atol,
    )
    if not report["passed"]:
        return report

    repo = repo_root.resolve()
    manifest = json.loads(manifest_path.resolve().read_text(encoding="utf-8"))
    target_dir = repo / report["target_results_dir"]
    target_dir.mkdir(parents=True, exist_ok=True)
    promoted_files: list[str] = []

    with tempfile.TemporaryDirectory(prefix="fitwmams_ingest_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        for shard in manifest["shards"]:
            shard_id = shard["shard_id"]
            archive_path = staging_dir.resolve() / f"{shard_id}.tar.gz"
            extract_dir = tmp_root / shard_id
            rel_files = safe_extract_tar(archive_path, extract_dir)
            for rel in rel_files:
                src = extract_dir / rel
                dst = target_dir / shard_id / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp_dst = dst.with_name(f"{dst.name}.tmp")
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, dst)
                promoted_files.append(dst.relative_to(repo).as_posix())

    report["ingested"] = True
    report["promoted_file_count"] = len(promoted_files)
    receipt_path = repo / "results/colab_staging/ingested" / f"{manifest['exp_id']}.receipt.json"
    atomic_write_json(receipt_path, report)
    report["receipt_path"] = str(receipt_path)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FITWMAMS Colab 产物四道入库验核与晋升工具")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name, help_text in (
        ("verify", "执行四道入库验核（只读，不迁入结果目录）"),
        ("ingest", "通过全部四道验核后原子迁入目标新子目录并保存回执"),
    ):
        p = sub.add_parser(cmd_name, help=help_text)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--staging-dir", type=Path, required=True)
        p.add_argument("--allow-mixed-gpu", dest="allow_mixed_gpu", action="store_true", default=True)
        p.add_argument("--strict-same-gpu", dest="allow_mixed_gpu", action="store_false")
        p.add_argument("--skip-submission-audit", action="store_true")
        p.add_argument("--atol", type=float, default=STAT_TOL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    fn = verify_staging if args.command == "verify" else ingest_staging
    report = fn(
        args.manifest,
        args.staging_dir,
        repo_root=args.repo_root,
        allow_mixed_gpu=args.allow_mixed_gpu,
        skip_submission_audit=args.skip_submission_audit,
        atol=args.atol,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
