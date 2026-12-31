"""FITWMAMS 双通道代码同步与分层只读数据底座打包工具。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

FORBIDDEN_PREFIXES = ("manuscript", "figures", ".git", "results/colab_staging")
FORBIDDEN_DRIVE_ROOTS = ("av-causal-risk", "meta-learning-av-testing")
CODE_INCLUDE_DIRS = (
    "ads",
    "diffusion",
    "hierarchical_world_model",
    "normalizing_flow",
    "process_dataset",
    "HighwayEnv",
    "tools",
    "external_resources/upstream_code",
)
CODE_INCLUDE_FILES = ("pytest.ini", "external_resources/README.md")
CODE_EXCLUDE_DIRS = ("__pycache__", ".pytest_cache", ".git", ".ipynb_checkpoints")
CODE_EXCLUDE_EXTS = (
    ".pth",
    ".pt",
    ".ckpt",
    ".npz",
    ".npy",
    ".pkl",
    ".parquet",
    ".h5",
    ".hdf5",
    ".onnx",
    ".safetensors",
    ".tar.gz",
    ".zip",
    ".gif",
    ".mp4",
    ".pyc",
)
DEFAULT_OUT_DIR = Path("results/colab_staging/bundles")
MAP_IMAGE_EXCLUDES = ("**/*.png", "**/*.tif", "**/*.tiff", "**/*.jpg", "**/*.jpeg")
EVAL_CORE_REQUIRED_FILES = ("cost.csv", "admission.csv.gz", "protocol.json")
EVAL_CORE_DIRS = {
    "highD": "results/ads/highD/safety/acceptance",
    "exiD": "results/ads/exiD/carl/diagnostic_search/acceptance",
    "rounD": "results/ads/rounD/flow_planner/diagnostic_search/acceptance",
    "inD": "results/ads/inD/vector_planner/diagnostic_search/acceptance",
}


def _required_packs(*domains: str) -> list[str]:
    packs = ["maps-schema", "ads-pretrained", "m1-m2-frozen", "m3-comparison"]
    for domain in domains:
        packs.append(f"m3-domain:{domain}")
        packs.append("highd-prepared-full" if domain == "highD" else f"hwm-slots:{domain}")
    return packs


EXPERIMENT_PACKS = {
    "p0_2": _required_packs("highD", "exiD", "rounD", "inD"),
    "p0_6": _required_packs("exiD", "rounD"),
    "p0_7": _required_packs("rounD"),
    "p1_1": _required_packs("highD"),
    "p1_2": _required_packs("exiD", "rounD"),
    "p1_3": _required_packs("highD", "exiD", "rounD", "inD"),
}
ASSET_PACKS: dict[str, dict[str, Any]] = {
    "maps-schema": {
        "description": "四域路网矢量地图（.osm/.xodr）与 highD 场景条件 schema（不含未使用航拍底图）",
        "default_mode": "tar.gz",
        "roots": [
            "natural_dataset/exiD/maps",
            "natural_dataset/inD/maps",
            "natural_dataset/rounD/maps",
            "natural_dataset/highD/prepared/scenario_conditions",
            "natural_dataset/highD/prepared/data_usage_audit.json",
            "natural_dataset/highD/prepared/README.md",
        ],
        "include_globs": [
            "natural_dataset/*/maps/**/*.osm",
            "natural_dataset/*/maps/**/*.xodr",
            "natural_dataset/highD/prepared/scenario_conditions/*",
            "natural_dataset/highD/prepared/data_usage_audit.json",
            "natural_dataset/highD/prepared/README.md",
        ],
        "exclude_globs": list(MAP_IMAGE_EXCLUDES),
        "conditional": False,
    },
    "ads-pretrained": {
        "description": "三套随代码存放的 ADS 预训练基础权重（CaRL / Diffusion Planner / Flow-Planner）",
        "default_mode": "tar.gz",
        "roots": [
            "ads/carl/artifacts",
            "ads/diffusion_planner/artifacts",
            "ads/flow_planner/artifacts",
        ],
        "include_globs": ["ads/*/artifacts/*.pth"],
        "exclude_globs": [],
        "conditional": False,
    },
    "m1-m2-frozen": {
        "description": "M1/M2 冻结底座（EVT、Flow、Diffusion 与四域 HWM 核心模型及表，排除独立拆包的 slots/execution）",
        "default_mode": "tar.gz",
        "roots": [
            "results/evt",
            "results/normalizing_flow",
            "results/diffusion",
            "results/hierarchical_world_model/dataset_comparison",
            "results/hierarchical_world_model/highD",
            "results/hierarchical_world_model/exiD",
            "results/hierarchical_world_model/rounD",
            "results/hierarchical_world_model/inD",
        ],
        "include_globs": [],
        "exclude_globs": [
            "results/hierarchical_world_model/*/slots/**",
            "results/hierarchical_world_model/*/execution/**",
            "**/__pycache__/**",
            "**/*.pyc",
        ],
        "conditional": False,
    },
    "hwm-slots:exiD": {
        "description": "exiD 全量分层世界槽位窗口资产（不打折扣原样同步）",
        "default_mode": "mirror",
        "roots": ["results/hierarchical_world_model/exiD/slots"],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "hwm-slots:rounD": {
        "description": "rounD 全量分层世界执行录像缓存（不打折扣原样同步）",
        "default_mode": "mirror",
        "roots": ["results/hierarchical_world_model/rounD/execution"],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "hwm-slots:inD": {
        "description": "inD 全量分层世界槽位窗口资产（不打折扣原样同步）",
        "default_mode": "mirror",
        "roots": ["results/hierarchical_world_model/inD/slots"],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "hwm-slots-all": {
        "description": "聚合包：exiD/inD slots + rounD execution 全量资产",
        "default_mode": "mirror",
        "expand": ["hwm-slots:exiD", "hwm-slots:rounD", "hwm-slots:inD"],
        "conditional": False,
    },
    "m3-comparison": {
        "description": "ADS 跨策略汇总、白名单统计表与隔离清单（results/ads/dataset_comparison）",
        "default_mode": "tar.gz",
        "roots": ["results/ads/dataset_comparison"],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "m3-domain:highD": {
        "description": "highD 两套 ADS 全部冻结权重、供材、发现与修复资产",
        "default_mode": "mirror",
        "roots": ["results/ads/highD"],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "m3-domain:exiD": {
        "description": "exiD CaRL 全部冻结权重、供材、发现与修复资产",
        "default_mode": "mirror",
        "roots": ["results/ads/exiD"],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "m3-domain:rounD": {
        "description": "rounD Flow-Planner 全部冻结权重（含 keep_verify）、供材、发现与修复资产",
        "default_mode": "mirror",
        "roots": ["results/ads/rounD"],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "m3-domain:inD": {
        "description": "inD VectorPlanner 全部冻结权重、供材、发现与修复资产",
        "default_mode": "mirror",
        "roots": ["results/ads/inD"],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "m3-ads-all": {
        "description": "聚合包：results/ads/dataset_comparison 与四域全部 ADS 冻结资产",
        "default_mode": "mirror",
        "expand": [
            "m3-comparison",
            "m3-domain:highD",
            "m3-domain:exiD",
            "m3-domain:rounD",
            "m3-domain:inD",
        ],
        "conditional": False,
    },
    "natural-tracks:highD": {
        "description": "highD 全量原始自然驾驶轨迹 CSV（不打折扣原样同步）",
        "default_mode": "mirror",
        "roots": ["natural_dataset/highD/data"],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "natural-tracks:exiD": {
        "description": "exiD 全量原始自然驾驶轨迹 CSV（不打折扣原样同步）",
        "default_mode": "mirror",
        "roots": ["natural_dataset/exiD/data"],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "natural-tracks:inD": {
        "description": "inD 全量原始自然驾驶轨迹 CSV（不打折扣原样同步）",
        "default_mode": "mirror",
        "roots": ["natural_dataset/inD/data"],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "natural-tracks:rounD": {
        "description": "rounD 全量原始自然驾驶轨迹 CSV（不打折扣原样同步）",
        "default_mode": "mirror",
        "roots": ["natural_dataset/rounD/data"],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "natural-tracks-all": {
        "description": "聚合包：四域全量原始自然驾驶轨迹 CSV（约 12.0 GB）",
        "default_mode": "mirror",
        "expand": [
            "natural-tracks:highD",
            "natural-tracks:exiD",
            "natural-tracks:inD",
            "natural-tracks:rounD",
        ],
        "conditional": False,
    },
    "highd-prepared-full": {
        "description": "highD 完整预处理时序缓存与驾驶行为数据（sequence_cache + driver_behavior）",
        "default_mode": "mirror",
        "roots": [
            "natural_dataset/highD/prepared/sequence_cache",
            "natural_dataset/highD/prepared/driver_behavior",
        ],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": False,
    },
    "eval-core-440": {
        "description": "四域 5,000+5,000 核心层 440 个验收输入批次（本地缺失时显式报错提醒补齐/恢复）",
        "default_mode": "mirror",
        "roots": [f"{base}/{layer}" for base in EVAL_CORE_DIRS.values() for layer in ("tail", "natural")],
        "include_globs": [],
        "exclude_globs": [],
        "conditional": True,
    },
}


def required_by(pack_name: str) -> list[str]:
    return [key for key, packs in EXPERIMENT_PACKS.items() if pack_name in packs]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp")
    with tmp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, dest)


def atomic_write_json(dest: Path, payload: dict[str, Any]) -> None:
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n").encode("utf-8")
    atomic_write_bytes(dest, encoded)


def validate_drive_root(drive_root: str) -> str:
    cleaned = drive_root.strip().rstrip("/")
    parts = [part for part in cleaned.split("/") if part]
    if not parts or ".." in parts:
        raise ValueError(f"非法的 Drive 根目录：{drive_root!r}")
    for forbidden in FORBIDDEN_DRIVE_ROOTS:
        if forbidden in parts:
            raise ValueError(f"跨项目隔离拦截：禁止访问兄弟项目目录 {forbidden!r}（输入：{drive_root!r}）")
    return cleaned


def safe_pack_filename(pack_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", pack_name).strip("_")


def safe_extract_tar(archive_path: Path, dest_dir: Path) -> list[str]:
    """Safely extract a tar archive on Python 3.10+ without path traversal or external links."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []

    with tarfile.open(archive_path, mode="r:*") as archive:
        members = archive.getmembers()
        for member in members:
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"归档路径穿越被拦截：{member.name}")
            if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                raise ValueError(f"归档包含禁止的特殊设备节点：{member.name}")
            target = (dest_root / member_path).resolve()
            if target != dest_root and not target.is_relative_to(dest_root):
                raise ValueError(f"归档目标越界被拦截：{member.name}")
            if member.issym() or member.islnk():
                link_target = Path(member.linkname)
                if link_target.is_absolute():
                    raise ValueError(f"归档禁止绝对路径链接：{member.name} -> {member.linkname}")
                resolved_link = (target.parent / link_target).resolve() if member.issym() else (dest_root / link_target).resolve()
                if resolved_link != dest_root and not resolved_link.is_relative_to(dest_root):
                    raise ValueError(f"归档链接越界被拦截：{member.name} -> {member.linkname}")

        for member in members:
            archive.extract(member, path=dest_root)
            if member.isfile():
                extracted.append(member.name)
    return extracted


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    normalized = pattern.replace("\\", "/")
    parts: list[str] = ["^"]
    idx = 0
    while idx < len(normalized):
        if normalized.startswith("**/", idx):
            parts.append("(?:.*/)?")
            idx += 3
        elif normalized.startswith("**", idx):
            parts.append(".*")
            idx += 2
        elif normalized[idx] == "*":
            parts.append("[^/]*")
            idx += 1
        elif normalized[idx] == "?":
            parts.append("[^/]")
            idx += 1
        else:
            parts.append(re.escape(normalized[idx]))
            idx += 1
    parts.append("$")
    return re.compile("".join(parts))


def _matches_any(rel_posix: str, patterns: list[str] | tuple[str, ...]) -> bool:
    for pattern in patterns:
        if _glob_to_regex(pattern).match(rel_posix):
            return True
    return False


def _is_forbidden_rel(rel_posix: str) -> bool:
    for prefix in FORBIDDEN_PREFIXES:
        if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
            return True
    return False


def _has_excluded_ext(rel_posix: str) -> bool:
    lower = rel_posix.lower()
    return any(lower.endswith(ext) for ext in CODE_EXCLUDE_EXTS)


def _strip_url_credentials(url: str) -> str:
    if not url or "://" not in url:
        return url
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    return urlunsplit((parsed.scheme, host, parsed.path, parsed.query, parsed.fragment))


def _git_output(repo_root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def compute_files_tree_digest(repo_root: Path, rel_paths: list[str]) -> str:
    digest = hashlib.sha256()
    for rel in sorted(rel_paths):
        full = repo_root / rel
        size = full.stat().st_size
        entry = ("file", rel, size, sha256_file(full))
        digest.update(json.dumps(entry, ensure_ascii=True, separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


def compute_listing_digest(repo_root: Path, rel_paths: list[str]) -> str:
    digest = hashlib.sha256()
    for rel in sorted(rel_paths):
        st = (repo_root / rel).stat()
        entry = ("entry", rel, st.st_size, st.st_mtime_ns)
        digest.update(json.dumps(entry, ensure_ascii=True, separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


def collect_code_files(repo_root: Path) -> list[str]:
    repo = repo_root.resolve()
    selected: set[str] = set()

    for rel_file in CODE_INCLUDE_FILES:
        path = repo / rel_file
        if path.is_file():
            rel_posix = path.relative_to(repo).as_posix()
            if not _is_forbidden_rel(rel_posix) and not _has_excluded_ext(rel_posix):
                selected.add(rel_posix)

    for rel_dir in CODE_INCLUDE_DIRS:
        base = repo / rel_dir
        if not base.is_dir():
            continue
        for root, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in CODE_EXCLUDE_DIRS)
            root_path = Path(root)
            for fname in sorted(filenames):
                full = root_path / fname
                if not full.is_file() or full.is_symlink():
                    continue
                rel_posix = full.relative_to(repo).as_posix()
                if _is_forbidden_rel(rel_posix) or _has_excluded_ext(rel_posix):
                    continue
                selected.add(rel_posix)

    result = sorted(selected)
    for rel in result:
        if _is_forbidden_rel(rel):
            raise ValueError(f"代码快照安全断言失败：包含禁止路径 {rel}")
    return result


def build_code_snapshot(
    repo_root: Path,
    out_dir: Path,
    *,
    dry_run: bool = False,
    compress_level: int = 1,
) -> dict[str, Any]:
    repo = repo_root.resolve()
    files = collect_code_files(repo)
    total_bytes = sum((repo / rel).stat().st_size for rel in files)
    tree_sha = compute_files_tree_digest(repo, files)

    git_head = "unknown"
    dirty_files: list[str] = []
    if (repo / ".git").exists():
        try:
            git_head = _git_output(repo, "rev-parse", "HEAD")
            status_raw = _git_output(repo, "status", "--porcelain")
            dirty_files = [line for line in status_raw.splitlines() if line.strip()]
        except subprocess.CalledProcessError:
            git_head = "unknown"

    short_head = git_head[:8] if git_head != "unknown" else "nogit"
    bundle_id = f"code_{short_head}_{tree_sha[:8]}"
    archive_name = f"{bundle_id}.tar.gz"
    manifest_name = f"{bundle_id}.manifest.json"

    manifest: dict[str, Any] = {
        "schema": "fitwmams.code_bundle.v1",
        "channel": "bundle",
        "bundle_id": bundle_id,
        "git_head": git_head,
        "dirty_file_count": len(dirty_files),
        "dirty_files": dirty_files[:200],
        "tree_sha256": tree_sha,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "archive_name": archive_name,
        "archive_sha256": None,
        "archive_bytes": None,
        "created_at_epoch": round(time.time(), 3),
        "excluded_prefixes": list(FORBIDDEN_PREFIXES),
        "excluded_exts": list(CODE_EXCLUDE_EXTS),
    }

    if dry_run:
        return {"dry_run": True, "manifest": manifest, "archive_path": None, "manifest_path": None}

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / archive_name
    tmp_archive = out_dir / f"{archive_name}.tmp"
    with tarfile.open(tmp_archive, mode="w:gz", compresslevel=compress_level) as tar:
        for rel in files:
            tar.add(repo / rel, arcname=rel, recursive=False)
    os.replace(tmp_archive, archive_path)

    manifest["archive_sha256"] = sha256_file(archive_path)
    manifest["archive_bytes"] = archive_path.stat().st_size
    manifest_path = out_dir / manifest_name
    atomic_write_json(manifest_path, manifest)
    return {
        "dry_run": False,
        "manifest": manifest,
        "archive_path": str(archive_path),
        "manifest_path": str(manifest_path),
    }


def build_github_spec(
    repo_root: Path,
    *,
    git_ref: str = "HEAD",
    remote: str = "origin",
    out_path: Path | None = None,
) -> dict[str, Any]:
    repo = repo_root.resolve()
    commit = _git_output(repo, "rev-parse", git_ref)
    remote_url = _strip_url_credentials(_git_output(repo, "remote", "get-url", remote))
    status_raw = _git_output(repo, "status", "--porcelain")
    dirty_lines = [line for line in status_raw.splitlines() if line.strip()]
    spec: dict[str, Any] = {
        "schema": "fitwmams.code_bundle.v1",
        "channel": "github",
        "remote": remote,
        "remote_url": remote_url,
        "git_ref": git_ref,
        "git_commit": commit,
        "workspace_dirty": bool(dirty_lines),
        "dirty_file_count": len(dirty_lines),
        "auth_note": "私有仓库令牌仅通过 Colab Secrets 或运行时环境变量 GITHUB_TOKEN 注入，严禁写入本文件",
        "created_at_epoch": round(time.time(), 3),
    }
    if out_path is not None:
        atomic_write_json(out_path.resolve(), spec)
    return spec


def expand_pack_names(pack_name: str) -> list[str]:
    if pack_name not in ASSET_PACKS:
        raise KeyError(f"未知资产包：{pack_name}（可选：{', '.join(sorted(ASSET_PACKS))}）")
    spec = ASSET_PACKS[pack_name]
    if "expand" in spec:
        expanded: list[str] = []
        for child in spec["expand"]:
            expanded.extend(expand_pack_names(child))
        return expanded
    return [pack_name]


def inspect_eval_core_missing(repo_root: Path) -> list[str]:
    repo = repo_root.resolve()
    missing: list[str] = []
    for domain, rel_base in EVAL_CORE_DIRS.items():
        for layer in ("tail", "natural"):
            layer_dir = repo / rel_base / layer
            if not layer_dir.is_dir():
                missing.append(f"{rel_base}/{layer} (目录缺失，domain={domain})")
                continue
            for req in EVAL_CORE_REQUIRED_FILES:
                if not (layer_dir / req).is_file():
                    missing.append(f"{rel_base}/{layer}/{req}")
            if not any(layer_dir.glob("*.pkl.gz")):
                missing.append(f"{rel_base}/{layer}/*.pkl.gz (核心批次缺失)")
    return missing


def collect_pack_files(repo_root: Path, pack_name: str) -> tuple[list[str], list[str]]:
    """Return (matched_relative_files, missing_inputs) for a concrete or aggregate asset pack."""
    repo = repo_root.resolve()
    concrete_names = expand_pack_names(pack_name)
    selected: set[str] = set()
    missing: list[str] = []

    if pack_name == "eval-core-440" or "eval-core-440" in concrete_names:
        missing.extend(inspect_eval_core_missing(repo))

    for name in concrete_names:
        spec = ASSET_PACKS[name]
        includes = spec.get("include_globs", [])
        excludes = spec.get("exclude_globs", [])
        for rel_root in spec["roots"]:
            root_path = repo / rel_root
            if not root_path.exists():
                if spec.get("conditional"):
                    continue
                missing.append(rel_root)
                continue
            candidates: list[Path]
            if root_path.is_file():
                candidates = [root_path]
            else:
                candidates = []
                for dirpath, dirnames, filenames in os.walk(root_path):
                    dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
                    dp = Path(dirpath)
                    for fname in sorted(filenames):
                        full = dp / fname
                        if full.is_file() and not full.is_symlink():
                            candidates.append(full)
            for full in candidates:
                rel_posix = full.relative_to(repo).as_posix()
                if _is_forbidden_rel(rel_posix):
                    continue
                if includes and not _matches_any(rel_posix, includes):
                    continue
                if excludes and _matches_any(rel_posix, excludes):
                    continue
                selected.add(rel_posix)

    return sorted(selected), sorted(set(missing))


def build_asset_pack(
    repo_root: Path,
    pack_name: str,
    out_dir: Path,
    *,
    mode: str = "auto",
    dry_run: bool = False,
    compress_level: int = 1,
    hash_contents: bool = False,
) -> dict[str, Any]:
    if pack_name not in ASSET_PACKS:
        raise KeyError(f"未知资产包：{pack_name}")
    spec = ASSET_PACKS[pack_name]
    resolved_mode = spec["default_mode"] if mode == "auto" else mode
    if resolved_mode not in ("tar.gz", "mirror"):
        raise ValueError(f"不支持的打包模式：{resolved_mode!r}（仅支持 auto / tar.gz / mirror）")

    repo = repo_root.resolve()
    files, missing = collect_pack_files(repo, pack_name)
    total_bytes = sum((repo / rel).stat().st_size for rel in files)
    safe_name = safe_pack_filename(pack_name)

    manifest: dict[str, Any] = {
        "schema": "fitwmams.asset_pack.v1",
        "pack_name": pack_name,
        "description": spec["description"],
        "mode": resolved_mode,
        "required_by": required_by(pack_name),
        "conditional": bool(spec.get("conditional", False)),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "missing_inputs": missing,
        "listing_sha256": None,
        "tree_sha256": None,
        "archive_name": None,
        "archive_sha256": None,
        "files_from_name": None,
        "created_at_epoch": round(time.time(), 3),
    }

    if missing and not dry_run:
        hint = (
            "；请先在本地恢复或按 ads/README.md 补齐四域核心层 440 输入批次。"
            if spec.get("conditional")
            else "；请核对本地路径完整性。"
        )
        raise FileNotFoundError(
            f"资产包 {pack_name} 缺少必要输入（共 {len(missing)} 项）：{missing[:5]}{hint}"
        )

    if dry_run:
        return {
            "dry_run": True,
            "manifest": manifest,
            "artifact_path": None,
            "manifest_path": None,
        }

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest["listing_sha256"] = compute_listing_digest(repo, files)
    if hash_contents:
        manifest["tree_sha256"] = compute_files_tree_digest(repo, files)

    if resolved_mode == "tar.gz":
        archive_name = f"{safe_name}.tar.gz"
        archive_path = out_dir / archive_name
        tmp_archive = out_dir / f"{archive_name}.tmp"
        with tarfile.open(tmp_archive, mode="w:gz", compresslevel=compress_level) as tar:
            for rel in files:
                tar.add(repo / rel, arcname=rel, recursive=False)
        os.replace(tmp_archive, archive_path)
        manifest["archive_name"] = archive_name
        manifest["archive_sha256"] = sha256_file(archive_path)
        manifest["archive_bytes"] = archive_path.stat().st_size
        artifact_path = archive_path
    else:
        files_from_name = f"{safe_name}.files_from.txt"
        files_from_path = out_dir / files_from_name
        payload = ("\n".join(files) + ("\n" if files else "")).encode("utf-8")
        atomic_write_bytes(files_from_path, payload)
        manifest["files_from_name"] = files_from_name
        artifact_path = files_from_path

    manifest_path = out_dir / f"{safe_name}.manifest.json"
    atomic_write_json(manifest_path, manifest)
    return {
        "dry_run": False,
        "manifest": manifest,
        "artifact_path": str(artifact_path),
        "manifest_path": str(manifest_path),
    }


def _human_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FITWMAMS Colab 代码与全量只读数据底座打包器")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(), help="仓库根目录")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-packs", help="列出全部只读数据底座包")

    p_code = sub.add_parser("code-snapshot", help="生成本地纯代码只读快照包")
    p_code.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_code.add_argument("--dry-run", action="store_true")
    p_code.add_argument("--compress-level", type=int, default=1)

    p_git = sub.add_parser("github-spec", help="生成冻结期 GitHub commit/tag 拉取规格 JSON")
    p_git.add_argument("--git-ref", default="HEAD")
    p_git.add_argument("--remote", default="origin")
    p_git.add_argument("--out", type=Path, default=None)

    p_asset = sub.add_parser("asset-pack", help="生成分层只读数据底座包或 rclone files-from 清单")
    p_asset.add_argument("pack_name", choices=sorted(ASSET_PACKS))
    p_asset.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_asset.add_argument("--mode", choices=("auto", "tar.gz", "mirror"), default="auto")
    p_asset.add_argument("--dry-run", action="store_true")
    p_asset.add_argument("--compress-level", type=int, default=1)
    p_asset.add_argument("--hash-contents", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()

    if args.command == "list-packs":
        rows = []
        for name, spec in ASSET_PACKS.items():
            kind = "aggregate" if "expand" in spec else spec["default_mode"]
            cond = " (条件)" if spec.get("conditional") else ""
            rows.append(
                f"{name:22s}  mode={kind:9s}  reqs={','.join(required_by(name))}{cond}\n"
                f"                        {spec['description']}"
            )
        print("\n".join(rows))
        return 0

    if args.command == "code-snapshot":
        result = build_code_snapshot(
            repo_root,
            args.out_dir,
            dry_run=args.dry_run,
            compress_level=args.compress_level,
        )
        m = result["manifest"]
        tag = "[DRY-RUN]" if result["dry_run"] else "[OK]"
        print(
            f"{tag} code-snapshot {m['bundle_id']}: {m['file_count']} files, "
            f"{_human_bytes(m['total_bytes'])}, git={m['git_head'][:8]}, "
            f"dirty={m['dirty_file_count']}, tree_sha256={m['tree_sha256'][:12]}"
        )
        if not result["dry_run"]:
            print(f"  archive:  {result['archive_path']} ({_human_bytes(m['archive_bytes'])})")
            print(f"  manifest: {result['manifest_path']}")
        return 0

    if args.command == "github-spec":
        spec = build_github_spec(
            repo_root,
            git_ref=args.git_ref,
            remote=args.remote,
            out_path=args.out,
        )
        print(json.dumps(spec, ensure_ascii=False, indent=2))
        return 0

    if args.command == "asset-pack":
        result = build_asset_pack(
            repo_root,
            args.pack_name,
            args.out_dir,
            mode=args.mode,
            dry_run=args.dry_run,
            compress_level=args.compress_level,
            hash_contents=args.hash_contents,
        )
        m = result["manifest"]
        tag = "[DRY-RUN]" if result["dry_run"] else "[OK]"
        print(
            f"{tag} asset-pack {m['pack_name']} (mode={m['mode']}): "
            f"{m['file_count']} files, {_human_bytes(m['total_bytes'])}"
        )
        if m["missing_inputs"]:
            print(f"  [WARN] 缺失输入 ({len(m['missing_inputs'])}): {m['missing_inputs'][:5]}")
        if not result["dry_run"]:
            print(f"  artifact: {result['artifact_path']}")
            print(f"  manifest: {result['manifest_path']}")
        return 0

    raise ValueError(f"未知子命令：{args.command}")


if __name__ == "__main__":
    sys.exit(main())
