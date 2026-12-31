"""FITWMAMS Colab 声明式原子分片、云端自举、确定性冒烟与软超时自停执行器。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tools.colab_bundle import (
    EXPERIMENT_PACKS,
    atomic_write_json,
    safe_extract_tar,
    sha256_file,
    validate_drive_root,
)

MASTER_SEED = 20260926
DISCOVERY_STEP_BUDGET = 450_000
REFINE_STEP_CAP = 16_688
DEFAULT_WALL_HOURS_12H = 11.2
DEFAULT_SAFETY_MARGIN_MIN = 25.0
DEFAULT_EST_SHARD_MIN = 15.0
HARD_CODED_REPO_LINK = Path("/home/hp/FITWMAMS")
DEFAULT_MANIFEST_DIR = Path("results/colab_staging/manifests")

_STOP_REQUESTED = False


def derive_seed(*keys: Any) -> int:
    """Derive a deterministic 32-bit seed anchored at MASTER_SEED."""
    payload = "/".join(map(str, (MASTER_SEED, *keys))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def normalize_gpu_family(gpu_name: str | None) -> str:
    if not gpu_name:
        return "CPU"
    upper = gpu_name.upper()
    for token, family in (
        ("4090 D", "RTX_4090_D"),
        ("4090", "RTX_4090"),
        ("A100", "A100"),
        ("H100", "H100"),
        ("L4", "L4"),
        ("T4", "T4"),
        ("G4", "G4"),
        ("V100", "V100"),
    ):
        if token in upper:
            return family
    return re_sanitize(upper)


def re_sanitize(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_") or "UNKNOWN"


CLOSED_LOOP = "results/ads/dataset_comparison/closed_loop"
CONTROLLED_METHODS = (
    "adaptive_default", "cem", "no_cost", "plain_Q", "plain_F",
    "cem_novelty_matched", "uniform_op",
)


def _shard(shard_id, domain, pairing_key, **params):
    return dict(
        shard_id=shard_id, domain=domain, pairing_key=pairing_key,
        master_seed=MASTER_SEED, shield=False, command=None, **params,
    )


def _build_p0_2_shards():
    return [
        _shard(
            f"p0_2_{domain}", domain, f"{domain}:p0_2",
            scenarios=1024, braking=512, cut_in=512, branches=4,
            budget_physical_steps=1024 * 4 * 149,
        )
        for domain in ("highD", "exiD", "rounD", "inD")
    ]


def _build_p0_6_shards():
    return [
        _shard(
            f"p0_6_{domain}_{method}_run{run}", domain, f"{domain}:run{run}",
            method=method, run=run, stream_seed=derive_seed("p0_6", domain, run),
            budget_physical_steps=DISCOVERY_STEP_BUDGET,
        )
        for domain in ("exiD", "rounD")
        for run in range(3)
        for method in CONTROLLED_METHODS
    ]


def _matched_pool(exp_id, domain, policy, weights, **training):
    # Keep pool admission and all four paired evaluations in one worker.
    return [_shard(
        f"{exp_id}_{policy}", domain, f"{domain}:{exp_id}", policy=policy,
        weights=["Base", "Natural-Keep-Only", *weights], tail=5000, natural=5000,
        zero_overlap=True, evaluation_step_cap=10_000 * 4 * 149, **training,
    )]


def _build_p0_7_shards():
    return _matched_pool("p0_7", "rounD", "rounD_fp", ("keep_verify", "463"))


def _build_p1_1_shards():
    return _matched_pool(
        "p1_1", "highD", "highD_carl", ("348", "306"),
        support_only=True, train_size=306, train_steps=250, train_seed=MASTER_SEED,
        correction_batch=8, retention_batch=16,
    )


def _build_p1_2_shards():
    shards = []
    for domain, total, count in (("exiD", 1307, 10), ("rounD", 1761, 14)):
        for index in range(count):
            start, stop = index * total // count, (index + 1) * total // count
            shards.append(_shard(
                f"p1_2_{domain}_{index:02d}", domain, f"{domain}:p1_2",
                methods=["cem", "adaptive_default"], deduplicate_by="instance_id",
                start=start, stop=stop, q_count=stop - start,
                refine_step_cap=REFINE_STEP_CAP, subtask="Q_to_H_to_K_d_star",
            ))
    return shards


def _build_p1_3_shards():
    return [
        _shard(
            f"p1_3_{policy}", policy.split("_")[0], f"{policy}:p1_3",
            policy=policy, q_count=100, exhausted_count=exhausted,
            additional_actions=8, repeats=2, recheck_original=True,
            budget_physical_steps=(100 + exhausted) * 2533 + 100 * 298,
        )
        for policy, exhausted in (
            ("highD_carl", 1), ("highD_dp", 2), ("exiD_carl", 100),
            ("rounD_fp", 100), ("inD_vp", 100),
        )
    ]


def _formal_spec(exp_id, title, target, builder):
    return {
        "exp_id": exp_id,
        "priority": exp_id[:2].upper(),
        "title": title,
        "default_gpu": "L4",
        "target_results_dir": target,
        "required_packs": EXPERIMENT_PACKS[exp_id],
        "build_shards": builder,
    }


EXPERIMENT_SPECS: dict[str, dict[str, Any]] = {
    "p0_2": _formal_spec(
        "p0_2", "四域受控反事实冲突检出面板",
        "results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit",
        _build_p0_2_shards,
    ),
    "p0_6": _formal_spec(
        "p0_6", "复杂路网七组同步受控搜索消融",
        f"{CLOSED_LOOP}/search_controlled_ablation", _build_p0_6_shards,
    ),
    "p0_7": _formal_spec(
        "p0_7", "rounD Flow-Planner 匹配保持对照与四权重配对",
        f"{CLOSED_LOOP}/matched_scale_repair_verification/rounD_keep_verify",
        _build_p0_7_shards,
    ),
    "p1_1": _formal_spec(
        "p1_1", "highD CaRL 支持内 306 重训与四权重配对",
        f"{CLOSED_LOOP}/matched_scale_repair_verification/highD_support306",
        _build_p1_1_shards,
    ),
    "p1_2": _formal_spec(
        "p1_2", "全池去重 Q 交还精炼与覆盖归集",
        f"{CLOSED_LOOP}/search_to_handback_conversion", _build_p1_2_shards,
    ),
    "p1_3": _formal_spec(
        "p1_3", "五套 ADS 等配额可避免性复验库嵌套审计",
        f"{CLOSED_LOOP}/avoidability_library_audit", _build_p1_3_shards,
    ),
}


def build_manifest(
    exp_id: str,
    *,
    code_manifest_path: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    if exp_id not in EXPERIMENT_SPECS:
        raise KeyError(f"未知实验编号：{exp_id}（可选：{', '.join(EXPERIMENT_SPECS)}）")
    spec = EXPERIMENT_SPECS[exp_id]
    shards = spec["build_shards"]()

    code_channel = "bundle"
    code_sha256 = None
    git_commit = None
    if code_manifest_path is not None:
        code_meta = json.loads(code_manifest_path.read_text(encoding="utf-8"))
        code_channel = code_meta.get("channel", "bundle")
        code_sha256 = code_meta.get("tree_sha256") or code_meta.get("archive_sha256")
        git_commit = code_meta.get("git_commit") or code_meta.get("git_head")

    manifest: dict[str, Any] = {
        "schema": "fitwmams.colab_manifest.v1",
        "exp_id": exp_id,
        "priority": spec["priority"],
        "title": spec["title"],
        "master_seed": MASTER_SEED,
        "default_gpu": spec["default_gpu"],
        "shield": False,
        "target_results_dir": spec["target_results_dir"],
        "secondary_results_dirs": [],
        "required_packs": list(spec["required_packs"]),
        "local_only_subtasks": [],
        "code_channel": code_channel,
        "code_sha256": code_sha256,
        "git_commit": git_commit,
        "shard_count": len(shards),
        "shards": shards,
        "created_at_epoch": round(time.time(), 3),
    }
    if out_path is not None:
        atomic_write_json(out_path.resolve(), manifest)
    return manifest


def parse_shard_mod(spec: str | None) -> tuple[int, int]:
    if not spec:
        return 0, 1
    if "/" not in spec:
        raise ValueError(f"--shard-mod 格式须为 K/M（实际：{spec!r}）")
    left, right = spec.split("/", 1)
    mod_k, mod_m = int(left), int(right)
    if mod_m < 1 or not (0 <= mod_k < mod_m):
        raise ValueError(f"--shard-mod 须满足 0 <= K < M（实际：{spec!r}）")
    return mod_k, mod_m


def _ensure_repo_symlink(work_root: Path, link_path: Path = HARD_CODED_REPO_LINK) -> bool:
    if work_root.resolve() == link_path.resolve():
        return False
    if link_path.exists() or link_path.is_symlink():
        return False
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(work_root.resolve())
    return True


def _copy_tree_contents(src: Path, dst: Path) -> int:
    copied = 0
    for root, dirnames, filenames in os.walk(src):
        dirnames[:] = sorted(dirnames)
        root_path = Path(root)
        rel_dir = root_path.relative_to(src)
        target_dir = dst / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in sorted(filenames):
            src_file = root_path / fname
            dst_file = target_dir / fname
            shutil.copy2(src_file, dst_file)
            copied += 1
    return copied


def bootstrap_workspace(
    *,
    work_root: Path,
    code_source: str,
    code_archive: Path | None = None,
    code_manifest: Path | None = None,
    github_spec: Path | None = None,
    drive_datasets_dir: Path | None = None,
    packs: list[str] | None = None,
    install_deps: bool = False,
    create_home_link: bool = True,
    link_path: Path = HARD_CODED_REPO_LINK,
    verify_upstream: bool = True,
) -> dict[str, Any]:
    """Hydrate code and read-only asset packs into fast local SSD workspace."""
    work_root = work_root.resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    actions: list[str] = []

    if code_source == "bundle":
        if code_archive is None or not code_archive.is_file():
            raise FileNotFoundError(f"bundle 模式缺少代码快照包：{code_archive}")
        if code_manifest is not None and code_manifest.is_file():
            meta = json.loads(code_manifest.read_text(encoding="utf-8"))
            expected = meta.get("archive_sha256")
            if expected and sha256_file(code_archive) != expected:
                raise ValueError(f"代码快照 sha256 校验失败：{code_archive}")
        safe_extract_tar(code_archive, work_root)
        actions.append(f"extracted_code_bundle:{code_archive.name}")
    elif code_source == "github":
        if github_spec is None or not github_spec.is_file():
            raise FileNotFoundError(f"github 模式缺少规格 JSON：{github_spec}")
        spec = json.loads(github_spec.read_text(encoding="utf-8"))
        remote_url = spec["remote_url"]
        commit = spec["git_commit"]
        token = os.environ.get("GITHUB_TOKEN", "")
        env = dict(os.environ)
        env["GIT_TERMINAL_PROMPT"] = "0"
        if token and remote_url.startswith("https://"):
            auth_header = "Authorization: Bearer " + token
            git_prefix = ["git", "-c", f"http.extraHeader={auth_header}"]
        else:
            git_prefix = ["git"]
        if not (work_root / ".git").exists():
            subprocess.run([*git_prefix, "clone", "--no-checkout", remote_url, str(work_root)], check=True, env=env)
        subprocess.run([*git_prefix, "-C", str(work_root), "fetch", "--all", "--tags"], check=True, env=env)
        subprocess.run(["git", "-C", str(work_root), "checkout", "--detach", commit], check=True, env=env)
        actions.append(f"checked_out_github:{commit[:12]}")
    else:
        raise ValueError(f"未知代码通道：{code_source!r}")

    if drive_datasets_dir is not None and packs:
        drive_root = drive_datasets_dir.resolve()
        for pack_name in packs:
            safe_name = pack_name.replace(":", "_")
            tar_candidate = drive_root / f"{safe_name}.tar.gz"
            manifest_candidate = drive_root / f"{safe_name}.manifest.json"
            dir_candidate = drive_root / safe_name
            if tar_candidate.is_file():
                if manifest_candidate.is_file():
                    meta = json.loads(manifest_candidate.read_text(encoding="utf-8"))
                    expected = meta.get("archive_sha256")
                    if expected and sha256_file(tar_candidate) != expected:
                        raise ValueError(f"资产包 sha256 校验失败：{tar_candidate}")
                safe_extract_tar(tar_candidate, work_root)
                actions.append(f"extracted_pack:{pack_name}")
            elif dir_candidate.is_dir():
                count = _copy_tree_contents(dir_candidate, work_root)
                actions.append(f"copied_mirror_pack:{pack_name}:{count}_files")
            else:
                raise FileNotFoundError(f"在 Drive 底座目录中未找到资产包 {pack_name}（检查 {tar_candidate} 或 {dir_candidate}）")

    linked = _ensure_repo_symlink(work_root, link_path) if create_home_link else False
    if linked:
        actions.append(f"symlink:{link_path}->{work_root}")

    if install_deps:
        installer = ["uv", "pip", "install", "--system"] if shutil.which("uv") else [sys.executable, "-m", "pip", "install"]
        subprocess.run([*installer, "--no-deps", "-e", str(work_root / "HighwayEnv")], check=True)
        nuplan_dir = work_root / "external_resources/upstream_code/nuplan-devkit"
        if nuplan_dir.is_dir():
            subprocess.run([*installer, "--no-deps", "-e", str(nuplan_dir)], check=True)
        actions.append("installed_editable_packages")

    upstream_status: dict[str, str] = {}
    if verify_upstream:
        checkouts = work_root / "external_resources/upstream_code/checkouts.json"
        if checkouts.is_file():
            sys_path_added = False
            if str(work_root) not in sys.path:
                sys.path.insert(0, str(work_root))
                sys_path_added = True
            try:
                from tools import upstream_source

                catalog = json.loads(checkouts.read_text(encoding="utf-8"))
                for name, release in catalog.items():
                    upstream_status[name] = upstream_source.verify_upstream_checkout(name, release["commit"])
            finally:
                if sys_path_added:
                    sys.path.remove(str(work_root))
            actions.append("verified_upstream_source")

    return {
        "work_root": str(work_root),
        "code_source": code_source,
        "symlink_created": linked,
        "upstream_verified": upstream_status,
        "actions": actions,
    }


def collect_hardware_fingerprint() -> dict[str, Any]:
    gpu_name = None
    vram_mib = None
    cuda_version = None
    torch_version = None
    numpy_version = None
    try:
        import numpy as np

        numpy_version = np.__version__
    except ImportError:
        numpy_version = None
    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_mib = round(props.total_memory / (1024 * 1024), 1)
    except ImportError:
        torch_version = None

    disk = shutil.disk_usage(Path.cwd())
    return {
        "hostname": platform.node(),
        "python_version": platform.python_version(),
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "numpy_version": numpy_version,
        "gpu_name": gpu_name,
        "gpu_family": normalize_gpu_family(gpu_name),
        "vram_mib": vram_mib,
        "cpu_count": os.cpu_count(),
        "disk_free_gb": round(disk.free / (1024**3), 2),
    }


def run_smoke(
    *,
    repo_root: Path,
    local_only: bool = False,
    drive_root: Path | None = None,
    exp_name: str = "fitwmams-smoke",
    out_receipt: Path | None = None,
) -> dict[str, Any]:
    repo = repo_root.resolve()
    fingerprint = collect_hardware_fingerprint()
    added_path = False
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
        added_path = True

    try:
        from ads.comparison import submission_audit
        from tools import evt, upstream_source

        checkouts_path = repo / "external_resources/upstream_code/checkouts.json"
        upstream_ok: dict[str, str] = {}
        if checkouts_path.is_file():
            catalog = json.loads(checkouts_path.read_text(encoding="utf-8"))
            for name, release in catalog.items():
                upstream_ok[name] = upstream_source.verify_upstream_checkout(name, release["commit"])

        # Fixed numerical reference checks anchored at MASTER_SEED.
        import math

        evt_exp = evt.return_level_from_params(period=100.0, u=2.0, xi=0.0, beta=0.5, exceedance_rate=0.2)
        expected_evt_exp = 2.0 + 0.5 * math.log(20.0)
        evt_err = abs(float(evt_exp) - expected_evt_exp)
        if evt_err > 1e-12:
            raise AssertionError(f"EVT 数值冒烟失败：err={evt_err}")

        tango_lo, tango_hi = submission_audit.tango_interval(1000, 10, 40, alpha=0.05)
        newcombe_lo, newcombe_hi = submission_audit.newcombe_interval(60, 40, 10, 890, alpha=0.05)
        p_val = submission_audit.mcnemar_exact(10, 40)
        if not (tango_lo < -3.0 < tango_hi < 0.0 and newcombe_lo < -3.0 < newcombe_hi < 0.0 and 0.0 < p_val < 1e-4):
            raise AssertionError("Tango/Newcombe/McNemar 冒烟区间或 p 值异常")

        drive_probe = "skipped_local_only"
        if not local_only:
            if drive_root is None:
                raise ValueError("非 --local-only 模式必须指定 --drive-root")
            validate_drive_root(drive_root.name)
            probe_dir = drive_root / "logs" / exp_name
            probe_dir.mkdir(parents=True, exist_ok=True)
            probe_file = probe_dir / "smoke_probe.json"
            probe_payload = {"seed": MASTER_SEED, "timestamp": round(time.time(), 3), "gpu": fingerprint["gpu_family"]}
            atomic_write_json(probe_file, probe_payload)
            reloaded = json.loads(probe_file.read_text(encoding="utf-8"))
            if reloaded != probe_payload:
                raise AssertionError("Drive 原子写入回读不一致")
            drive_probe = str(probe_file)
    finally:
        if added_path:
            sys.path.remove(str(repo))

    receipt = {
        "schema": "fitwmams.smoke_receipt.v1",
        "status": "ok",
        "master_seed": MASTER_SEED,
        "local_only": local_only,
        "fingerprint": fingerprint,
        "upstream_verified": upstream_ok,
        "evt_abs_err": evt_err,
        "tango_95_pp": [tango_lo, tango_hi],
        "newcombe_95_pp": [newcombe_lo, newcombe_hi],
        "mcnemar_p": p_val,
        "drive_probe": drive_probe,
        "created_at_epoch": round(time.time(), 3),
    }
    if out_receipt is not None:
        atomic_write_json(out_receipt.resolve(), receipt)
    return receipt


def _is_shard_done(checkpoint_dir: Path, shard_id: str, manifest_sha: str) -> bool:
    done_path = checkpoint_dir / f"{shard_id}.done.json"
    archive_path = checkpoint_dir / f"{shard_id}.tar.gz"
    if not done_path.is_file() or not archive_path.is_file():
        return False
    try:
        done = json.loads(done_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if done.get("status") != "ok":
        return False
    if done.get("manifest_sha256") != manifest_sha:
        return False
    expected_sha = done.get("output_sha256")
    if not expected_sha:
        return False
    return sha256_file(archive_path) == expected_sha


def _cleanup_shard_tmp(checkpoint_dir: Path, shard_id: str) -> None:
    for suffix in (".tar.gz.tmp", ".done.json.tmp"):
        tmp_path = checkpoint_dir / f"{shard_id}{suffix}"
        if tmp_path.is_file():
            tmp_path.unlink()


def _format_command(template: list[str] | str, values: dict[str, str]) -> list[str]:
    tokens = shlex.split(template) if isinstance(template, str) else list(template)
    return [tok.format(**values) for tok in tokens]


def _archive_directory(src_dir: Path, dest_tar: Path) -> None:
    dest_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = dest_tar.with_name(f"{dest_tar.name}.tmp")
    with tarfile.open(tmp_tar, mode="w:gz", compresslevel=1) as tar:
        for path in sorted(src_dir.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=path.relative_to(src_dir).as_posix(), recursive=False)
    os.replace(tmp_tar, dest_tar)


def _atomic_copy_verified(src: Path, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected_sha = sha256_file(src)
    tmp_dest = dest.with_name(f"{dest.name}.tmp")
    shutil.copy2(src, tmp_dest)
    actual_sha = sha256_file(tmp_dest)
    if actual_sha != expected_sha:
        tmp_dest.unlink(missing_ok=True)
        raise OSError(f"分片原子提交校验失败：{dest.name} ({actual_sha} != {expected_sha})")
    os.replace(tmp_dest, dest)
    return expected_sha


def _handle_stop_signal(_signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def run_manifest(
    *,
    manifest_path: Path,
    checkpoint_dir: Path,
    work_dir: Path,
    shard_mod: str | None = None,
    max_wall_hours: float = DEFAULT_WALL_HOURS_12H,
    safety_margin_min: float = DEFAULT_SAFETY_MARGIN_MIN,
    est_shard_min: float = DEFAULT_EST_SHARD_MIN,
    command_override: str | None = None,
    clock: Callable[[], float] = time.monotonic,
    dry_run: bool = False,
) -> dict[str, Any]:
    global _STOP_REQUESTED
    _STOP_REQUESTED = False

    manifest_path = manifest_path.resolve()
    checkpoint_dir = checkpoint_dir.resolve()
    work_dir = work_dir.resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = sha256_file(manifest_path)
    mod_k, mod_m = parse_shard_mod(shard_mod)

    assigned = [
        shard
        for idx, shard in enumerate(manifest["shards"])
        if idx % mod_m == mod_k
    ]
    progress_name = "progress.json" if mod_m == 1 else f"progress_worker_{mod_k}_of_{mod_m}.json"
    progress_path = checkpoint_dir / progress_name
    fingerprint = collect_hardware_fingerprint()

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)

    start_time = clock()
    max_wall_sec = max_wall_hours * 3600.0
    safety_margin_sec = safety_margin_min * 60.0
    est_shard_sec = est_shard_min * 60.0

    completed: list[str] = []
    skipped: list[str] = []
    remaining: list[str] = []
    durations: list[float] = []
    stopped_soft = False

    def _write_progress(state: str) -> None:
        atomic_write_json(
            progress_path,
            {
                "exp_id": manifest["exp_id"],
                "manifest_sha256": manifest_sha,
                "shard_mod": f"{mod_k}/{mod_m}",
                "state": state,
                "assigned": len(assigned),
                "completed": completed,
                "skipped": skipped,
                "remaining": remaining,
                "elapsed_seconds": round(clock() - start_time, 3),
                "updated_at_epoch": round(time.time(), 3),
            },
        )

    try:
        pending: list[dict[str, Any]] = []
        for shard in assigned:
            shard_id = shard["shard_id"]
            if _is_shard_done(checkpoint_dir, shard_id, manifest_sha):
                skipped.append(shard_id)
            else:
                _cleanup_shard_tmp(checkpoint_dir, shard_id)
                pending.append(shard)

        if dry_run:
            remaining = [s["shard_id"] for s in pending]
            return {
                "state": "dry_run",
                "exp_id": manifest["exp_id"],
                "assigned": len(assigned),
                "skipped": skipped,
                "remaining": remaining,
            }

        for idx, shard in enumerate(pending):
            shard_id = shard["shard_id"]
            avg_sec = (sum(durations) / len(durations)) if durations else 0.0
            predicted_sec = max(est_shard_sec, avg_sec)
            elapsed = clock() - start_time
            if _STOP_REQUESTED or (elapsed + predicted_sec + safety_margin_sec > max_wall_sec):
                stopped_soft = True
                remaining = [s["shard_id"] for s in pending[idx:]]
                _write_progress("checkpoint_stop")
                break

            cmd_template = command_override if command_override is not None else shard.get("command")
            if not cmd_template:
                raise ValueError(
                    f"分片 {shard_id} 尚未绑定具体实验入口命令（请填写 manifest command 或传入 --command-override）"
                )

            out_dir = work_dir / "out" / manifest["exp_id"] / shard_id
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            cmd = _format_command(
                cmd_template,
                {
                    "work_root": str(work_dir),
                    "out_dir": str(out_dir),
                    "shard_id": shard_id,
                    "exp_id": manifest["exp_id"],
                },
            )
            env = dict(os.environ)
            env.update(
                {
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                    "PYTHONUTF8": "1",
                    "FITWMAMS_MASTER_SEED": str(MASTER_SEED),
                    "FITWMAMS_SHARD_ID": shard_id,
                    "FITWMAMS_SHARD_OUT_DIR": str(out_dir),
                }
            )

            t0 = clock()
            subprocess.run(cmd, check=True, env=env)
            wall_sec = clock() - t0
            durations.append(wall_sec)

            local_tar = work_dir / "tmp" / f"{shard_id}.tar.gz"
            _archive_directory(out_dir, local_tar)
            dest_tar = checkpoint_dir / f"{shard_id}.tar.gz"
            output_sha = _atomic_copy_verified(local_tar, dest_tar)
            output_bytes = local_tar.stat().st_size
            local_tar.unlink(missing_ok=True)

            done_payload: dict[str, Any] = {
                "schema": "fitwmams.shard_done.v1",
                "exp_id": manifest["exp_id"],
                "shard_id": shard_id,
                "status": "ok",
                "manifest_sha256": manifest_sha,
                "code_sha256": manifest.get("code_sha256"),
                "git_commit": manifest.get("git_commit"),
                "output_sha256": output_sha,
                "output_bytes": output_bytes,
                "wall_seconds": round(wall_sec, 4),
                "gpu_name": fingerprint["gpu_name"],
                "gpu_family": fingerprint["gpu_family"],
                "cuda_version": fingerprint["cuda_version"],
                "torch_version": fingerprint["torch_version"],
                "numpy_version": fingerprint["numpy_version"],
                "master_seed": shard.get("master_seed", MASTER_SEED),
                "pairing_key": shard.get("pairing_key", shard_id),
                "created_at_epoch": round(time.time(), 3),
            }
            if "shield" in shard:
                done_payload["shield"] = shard["shield"]
            if shard.get("budget_physical_steps") is not None:
                done_payload["budget_physical_steps"] = shard["budget_physical_steps"]

            atomic_write_json(checkpoint_dir / f"{shard_id}.done.json", done_payload)
            completed.append(shard_id)
            remaining = [s["shard_id"] for s in pending[idx + 1 :]]
            _write_progress("running")

        final_state = "checkpoint_stop" if stopped_soft else "completed"
        _write_progress(final_state)
        if hasattr(os, "sync"):
            os.sync()

        if stopped_soft:
            print(
                f"[CHECKPOINT_STOP] completed={len(completed)} skipped={len(skipped)} "
                f"remaining={len(remaining)} shard_mod={mod_k}/{mod_m}"
            )
        return {
            "state": final_state,
            "exp_id": manifest["exp_id"],
            "assigned": len(assigned),
            "completed": completed,
            "skipped": skipped,
            "remaining": remaining,
        }
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FITWMAMS Colab 声明式分片与零白跑执行器")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan-manifest", help="生成指定实验的声明式 manifest.json")
    p_plan.add_argument("exp_id", choices=tuple(EXPERIMENT_SPECS))
    p_plan.add_argument("--code-manifest", type=Path, default=None)
    p_plan.add_argument("--out", type=Path, default=None)
    p_plan.add_argument("--dry-run", action="store_true")

    p_boot = sub.add_parser("bootstrap", help="在 Colab 容器高速 SSD 上自举代码与只读底座")
    p_boot.add_argument("--work-root", type=Path, default=Path("/content/work/FITWMAMS"))
    p_boot.add_argument("--code-source", choices=("bundle", "github"), default="bundle")
    p_boot.add_argument("--code-archive", type=Path, default=None)
    p_boot.add_argument("--code-manifest", type=Path, default=None)
    p_boot.add_argument("--github-spec", type=Path, default=None)
    p_boot.add_argument("--drive-datasets-dir", type=Path, default=None)
    p_boot.add_argument("--packs", default="", help="逗号分隔资产包名")
    p_boot.add_argument("--install-deps", action="store_true")
    p_boot.add_argument("--no-home-link", action="store_true")
    p_boot.add_argument("--skip-upstream-verify", action="store_true")

    p_smoke = sub.add_parser("smoke", help="运行确定性数值、上游检出与可选 Drive 写入冒烟")
    p_smoke.add_argument("--repo-root", type=Path, default=Path.cwd())
    p_smoke.add_argument("--local-only", action="store_true")
    p_smoke.add_argument("--drive-root", type=Path, default=None)
    p_smoke.add_argument("--exp-name", default="fitwmams-smoke")
    p_smoke.add_argument("--out-receipt", type=Path, default=None)

    p_run = sub.add_parser("run", help="按原子分片与软超时自停执行 manifest.json")
    p_run.add_argument("--manifest", type=Path, required=True)
    p_run.add_argument("--checkpoint-dir", type=Path, required=True)
    p_run.add_argument("--work-dir", type=Path, default=Path("/content/work"))
    p_run.add_argument("--shard-mod", default=None, help="K/M 无锁多实例切分")
    p_run.add_argument("--max-wall-hours", type=float, default=DEFAULT_WALL_HOURS_12H)
    p_run.add_argument("--safety-margin-min", type=float, default=DEFAULT_SAFETY_MARGIN_MIN)
    p_run.add_argument("--est-shard-min", type=float, default=DEFAULT_EST_SHARD_MIN)
    p_run.add_argument("--command-override", default=None)
    p_run.add_argument("--dry-run", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "plan-manifest":
        out_path = None if args.dry_run else (args.out or (DEFAULT_MANIFEST_DIR / f"{args.exp_id}.manifest.json"))
        manifest = build_manifest(
            args.exp_id,
            code_manifest_path=args.code_manifest,
            out_path=out_path,
        )
        tag = "[DRY-RUN]" if args.dry_run else "[OK]"
        print(
            f"{tag} manifest {manifest['exp_id']} ({manifest['priority']}): "
            f"{manifest['shard_count']} shards, gpu={manifest['default_gpu']}, "
            f"seed={manifest['master_seed']}, shield={manifest['shield']}, "
            f"target={manifest['target_results_dir']}"
        )
        if out_path is not None:
            print(f"  saved: {out_path}")
        return 0

    if args.command == "bootstrap":
        packs = [p.strip() for p in args.packs.split(",") if p.strip()]
        result = bootstrap_workspace(
            work_root=args.work_root,
            code_source=args.code_source,
            code_archive=args.code_archive,
            code_manifest=args.code_manifest,
            github_spec=args.github_spec,
            drive_datasets_dir=args.drive_datasets_dir,
            packs=packs,
            install_deps=args.install_deps,
            create_home_link=not args.no_home_link,
            verify_upstream=not args.skip_upstream_verify,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "smoke":
        receipt = run_smoke(
            repo_root=args.repo_root,
            local_only=args.local_only,
            drive_root=args.drive_root,
            exp_name=args.exp_name,
            out_receipt=args.out_receipt,
        )
        print("[OK] FITWMAMS Colab 冒烟校验通过")
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        return 0

    if args.command == "run":
        result = run_manifest(
            manifest_path=args.manifest,
            checkpoint_dir=args.checkpoint_dir,
            work_dir=args.work_dir,
            shard_mod=args.shard_mod,
            max_wall_hours=args.max_wall_hours,
            safety_margin_min=args.safety_margin_min,
            est_shard_min=args.est_shard_min,
            command_override=args.command_override,
            dry_run=args.dry_run,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"未知子命令：{args.command}")


if __name__ == "__main__":
    sys.exit(main())
