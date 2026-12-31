"""Offline unit tests for FITWMAMS Colab workflow controller, bundler, runner, and verifier."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from ads.comparison import submission_audit
from tools import colab_bundle, colab_runner, colab_verify

REPO_ROOT = Path(__file__).resolve().parents[2]
CTL_SCRIPT = REPO_ROOT / "tools/colab_ctl.sh"


def _make_stub_env(tmp_path: Path) -> tuple[dict[str, str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_file = tmp_path / "calls.log"

    colab_stub = bin_dir / "colab"
    colab_stub.write_text(
        f"#!/usr/bin/env bash\necho \"COLAB $*\" >> {log_file}\n",
        encoding="utf-8",
    )
    colab_stub.chmod(colab_stub.stat().st_mode | stat.S_IEXEC)

    rclone_stub = bin_dir / "rclone"
    rclone_stub.write_text(
        "#!/usr/bin/env bash\n"
        "if [ \"$1\" = \"listremotes\" ]; then echo \"gdrive:\"; exit 0; fi\n"
        "if [ \"$1\" = \"config\" ] && [ \"$2\" = \"dump\" ]; then "
        "echo '{\"gdrive\":{\"token\":\"dummy\"}}'; exit 0; fi\n"
        f"echo \"RCLONE $*\" >> {log_file}\n",
        encoding="utf-8",
    )
    rclone_stub.chmod(rclone_stub.stat().st_mode | stat.S_IEXEC)

    env = dict(os.environ)
    env["COLAB_BIN"] = str(colab_stub)
    env["RCLONE_BIN"] = str(rclone_stub)
    env.pop("PYTHONPATH", None)
    return env, log_file


def _run_ctl(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(CTL_SCRIPT), *args],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )


def _init_fake_repo(root: Path) -> Path:
    (root / "tools").mkdir(parents=True)
    (root / "tools/demo.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "tools/__pycache__").mkdir()
    (root / "tools/__pycache__/demo.cpython-310.pyc").write_bytes(b"pyc")
    (root / "ads/carl/artifacts").mkdir(parents=True)
    (root / "ads/carl/artifacts/official.pth").write_bytes(b"weight")
    (root / "manuscript").mkdir()
    (root / "manuscript/draft.docx").write_bytes(b"manuscript")
    (root / "figures").mkdir()
    (root / "figures/fig1.png").write_bytes(b"fig")
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (root / "natural_dataset/rounD/data").mkdir(parents=True)
    (root / "natural_dataset/rounD/data/00_tracks.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (root / "natural_dataset/exiD/maps/lanelet2/0_demo").mkdir(parents=True)
    (root / "natural_dataset/exiD/maps/lanelet2/0_demo/location0.osm").write_text("<osm/>", encoding="utf-8")
    (root / "natural_dataset/inD/maps/lanelets/01_demo").mkdir(parents=True)
    (root / "natural_dataset/inD/maps/lanelets/01_demo/location1.osm").write_text("<osm/>", encoding="utf-8")
    (root / "natural_dataset/rounD/maps/lanelets/0_neuweiler").mkdir(parents=True)
    (root / "natural_dataset/rounD/maps/lanelets/0_neuweiler/location0.osm").write_text("<osm/>", encoding="utf-8")
    (root / "natural_dataset/rounD/maps/backgrounds").mkdir(parents=True)
    (root / "natural_dataset/rounD/maps/backgrounds/bg.png").write_bytes(b"png")
    (root / "natural_dataset/highD/prepared/scenario_conditions").mkdir(parents=True)
    (root / "natural_dataset/highD/prepared/scenario_conditions/dataset_schema.json").write_text("{}", encoding="utf-8")
    (root / "natural_dataset/highD/prepared/data_usage_audit.json").write_text("{}", encoding="utf-8")
    (root / "natural_dataset/highD/prepared/README.md").write_text("# readme\n", encoding="utf-8")
    (root / "results/hierarchical_world_model/exiD/slots").mkdir(parents=True)
    (root / "results/hierarchical_world_model/exiD/slots/windows.csv").write_text("x\n1\n", encoding="utf-8")
    return root


def _make_paired_csv_text(pairs: int, before: int, eliminated: int, added: int, *, bad_tango: bool = False) -> str:
    after = before - eliminated + added
    a = before - eliminated
    d = pairs - a - eliminated - added
    t_lo95, t_hi95 = submission_audit.tango_interval(pairs, added, eliminated, alpha=0.05)
    t_lo99, t_hi99 = submission_audit.tango_interval(pairs, added, eliminated, alpha=0.01)
    n_lo95, n_hi95 = submission_audit.newcombe_interval(a, eliminated, added, d, alpha=0.05)
    if bad_tango:
        t_lo95 += 0.25
    diff = 100.0 * (added - eliminated) / pairs
    pval = submission_audit.mcnemar_exact(added, eliminated)
    return (
        "pairs,before,after,eliminated,added,difference_pp,"
        "tango_low95_pp,tango_high95_pp,tango_low99_pp,tango_high99_pp,"
        "newcombe_low95_pp,newcombe_high95_pp,mcnemar_exact_p\n"
        f"{pairs},{before},{after},{eliminated},{added},{diff:.16g},"
        f"{t_lo95:.16g},{t_hi95:.16g},{t_lo99:.16g},{t_hi99:.16g},"
        f"{n_lo95:.16g},{n_hi95:.16g},{pval:.16g}\n"
    )


def _create_verified_manifest_and_staging(
    tmp_path: Path,
    *,
    target_rel: str = "results/ads/dataset_comparison/closed_loop/unit_test_exp",
    csv_text: str | None = None,
    json_payload: dict | None = None,
    gpu_family_by_shard: dict[str, str] | None = None,
    master_seed: int = colab_runner.MASTER_SEED,
    shield: bool = False,
    budget_steps: int | None = None,
) -> tuple[Path, Path]:
    manifest_path = tmp_path / "manifest.json"
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "fitwmams.colab_manifest.v1",
        "exp_id": "unit_test_exp",
        "priority": "P0",
        "title": "unit test",
        "master_seed": master_seed,
        "default_gpu": "L4",
        "shield": shield,
        "target_results_dir": target_rel,
        "secondary_results_dirs": [],
        "required_packs": [],
        "local_only_subtasks": [],
        "code_channel": "bundle",
        "code_sha256": "abc123",
        "git_commit": "def456",
        "shard_count": 2,
        "shards": [
            {
                "shard_id": "s0",
                "pairing_key": "pair0",
                "master_seed": master_seed,
                "shield": shield,
                "budget_physical_steps": budget_steps,
            },
            {
                "shard_id": "s1",
                "pairing_key": "pair0",
                "master_seed": master_seed,
                "shield": shield,
                "budget_physical_steps": budget_steps,
            },
        ],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    manifest_sha = colab_bundle.sha256_file(manifest_path)

    for shard_id in ("s0", "s1"):
        payload_dir = tmp_path / f"payload_{shard_id}"
        payload_dir.mkdir(parents=True, exist_ok=True)
        if csv_text is not None:
            (payload_dir / "paired.csv").write_text(csv_text, encoding="utf-8")
        if json_payload is not None:
            (payload_dir / "metrics.json").write_text(json.dumps(json_payload), encoding="utf-8")
        if csv_text is None and json_payload is None:
            (payload_dir / "paired.csv").write_text(_make_paired_csv_text(1000, 100, 40, 10), encoding="utf-8")

        tar_path = staging_dir / f"{shard_id}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tar:
            for item in sorted(payload_dir.iterdir()):
                tar.add(item, arcname=item.name)

        done = {
            "schema": "fitwmams.shard_done.v1",
            "exp_id": "unit_test_exp",
            "shard_id": shard_id,
            "status": "ok",
            "manifest_sha256": manifest_sha,
            "code_sha256": "abc123",
            "git_commit": "def456",
            "output_sha256": colab_bundle.sha256_file(tar_path),
            "output_bytes": tar_path.stat().st_size,
            "gpu_family": (gpu_family_by_shard or {}).get(shard_id, "L4"),
            "master_seed": master_seed,
            "shield": shield,
            "pairing_key": "pair0",
        }
        (staging_dir / f"{shard_id}.done.json").write_text(json.dumps(done), encoding="utf-8")
    return manifest_path, staging_dir


def test_colab_ctl_isolation_and_new_subcommands(tmp_path):
    env, log_file = _make_stub_env(tmp_path)

    res = _run_ctl(["session-name", "p0_6"], env)
    assert res.returncode == 0
    assert res.stdout.strip() == "fitwmams-p0_6"

    assert _run_ctl(["stop", "--all"], env).returncode != 0
    assert _run_ctl(["new", "p0_6", "-s", "other-exp"], env).returncode != 0
    assert _run_ctl(["ssh", "p0_6"], env).returncode != 0
    assert _run_ctl(["ls", "av-causal-risk"], env).returncode != 0
    assert _run_ctl(["ls", "meta-learning-av-testing/datasets"], env).returncode != 0

    bad_env = dict(env, COLAB_GDRIVE_ROOT="av-causal-risk")
    assert _run_ctl(["session-name", "p0_6"], bad_env).returncode != 0

    manifest_list = tmp_path / "files.txt"
    manifest_list.write_text("a.txt\n", encoding="utf-8")
    assert _run_ctl(["push-files", str(manifest_list), "av-causal-risk", str(tmp_path)], env).returncode != 0
    assert _run_ctl(["push-files", str(manifest_list), "datasets/demo", str(tmp_path), "--dry-run"], env).returncode == 0
    assert _run_ctl(["ssh", "p0_6", "--", "nvidia-smi"], env).returncode == 0
    assert _run_ctl(["upload", "p0_6", str(manifest_list), "/content/a.txt"], env).returncode == 0
    assert _run_ctl(["download", "p0_6", "/content/a.txt", str(tmp_path / "b.txt")], env).returncode == 0
    assert _run_ctl(["install", "p0_6", "scipy"], env).returncode == 0
    assert _run_ctl(["url", "p0_6"], env).returncode == 0
    assert _run_ctl(["log", "p0_6", "-n", "5"], env).returncode == 0
    assert _run_ctl(["drivemount", "p0_6"], env).returncode == 0

    logged = log_file.read_text(encoding="utf-8")
    assert "RCLONE copy" in logged and "--files-from" in logged and "--dry-run" in logged
    assert "COLAB ssh -s fitwmams-p0_6 -- nvidia-smi" in logged
    assert "COLAB upload -s fitwmams-p0_6" in logged
    assert "COLAB download -s fitwmams-p0_6" in logged
    assert "COLAB install -s fitwmams-p0_6 scipy" in logged
    assert "COLAB url -s fitwmams-p0_6" in logged
    assert "COLAB log -s fitwmams-p0_6 -n 5" in logged
    assert "COLAB drivemount -s fitwmams-p0_6" in logged


def test_colab_bundle_code_snapshot_github_spec_and_asset_packs(tmp_path):
    repo = _init_fake_repo(tmp_path / "repo")
    out_dir = tmp_path / "bundles"

    snap = colab_bundle.build_code_snapshot(repo, out_dir, dry_run=False)
    manifest = snap["manifest"]
    archive_path = Path(snap["archive_path"])
    assert archive_path.is_file()
    assert manifest["archive_sha256"] == colab_bundle.sha256_file(archive_path)
    with tarfile.open(archive_path, "r:gz") as tar:
        names = set(tar.getnames())
    assert "tools/demo.py" in names and "pytest.ini" in names
    assert "manuscript/draft.docx" not in names
    assert "figures/fig1.png" not in names
    assert "ads/carl/artifacts/official.pth" not in names
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "pytest.ini"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "remote", "add", "origin", "https://user:secret_pat@github.com/org/repo.git"],
        cwd=repo,
        check=True,
    )
    spec = colab_bundle.build_github_spec(repo, git_ref="HEAD")
    assert spec["remote_url"] == "https://github.com/org/repo.git"
    assert "secret_pat" not in json.dumps(spec)

    maps = colab_bundle.build_asset_pack(repo, "maps-schema", out_dir, dry_run=False)
    with tarfile.open(maps["artifact_path"], "r:gz") as tar:
        map_names = set(tar.getnames())
    assert any(n.endswith("location0.osm") for n in map_names)
    assert not any(n.endswith(".png") for n in map_names)

    tracks = colab_bundle.build_asset_pack(repo, "natural-tracks:rounD", out_dir, dry_run=False)
    assert tracks["manifest"]["mode"] == "mirror"
    listed = Path(tracks["artifact_path"]).read_text(encoding="utf-8").splitlines()
    assert listed == ["natural_dataset/rounD/data/00_tracks.csv"]

    with pytest.raises(FileNotFoundError, match="eval-core-440"):
        colab_bundle.build_asset_pack(repo, "eval-core-440", out_dir, dry_run=False)

    with pytest.raises(ValueError, match="跨项目隔离拦截"):
        colab_bundle.validate_drive_root("meta-learning-av-testing")


def test_colab_runner_bootstrap_smoke_and_fault_tolerant_run(tmp_path):
    # Bootstrap with bundle and symlink.
    repo = _init_fake_repo(tmp_path / "src_repo")
    snap = colab_bundle.build_code_snapshot(repo, tmp_path / "bundles")
    work_root = tmp_path / "colab_work/FITWMAMS"
    fake_link = tmp_path / "home_link/FITWMAMS"
    boot = colab_runner.bootstrap_workspace(
        work_root=work_root,
        code_source="bundle",
        code_archive=Path(snap["archive_path"]),
        code_manifest=Path(snap["manifest_path"]),
        create_home_link=True,
        link_path=fake_link,
        verify_upstream=False,
    )
    assert boot["symlink_created"] is True
    assert fake_link.resolve() == work_root.resolve()
    assert (work_root / "tools/demo.py").is_file()

    # Local-only deterministic smoke check on the real repository.
    smoke = colab_runner.run_smoke(repo_root=REPO_ROOT, local_only=True)
    assert smoke["status"] == "ok" and smoke["evt_abs_err"] <= 1e-12

    # Atomic run, resume skip, tamper re-run, soft-timeout stop, and shard-mod disjoint coverage.
    manifest_path = tmp_path / "run_manifest.json"
    mini_manifest = {
        "exp_id": "mini",
        "code_sha256": "c1",
        "git_commit": "g1",
        "shards": [
            {"shard_id": f"shard_{i}", "pairing_key": "p", "master_seed": colab_runner.MASTER_SEED, "shield": False}
            for i in range(4)
        ],
    }
    manifest_path.write_text(json.dumps(mini_manifest), encoding="utf-8")
    ckpt_dir = tmp_path / "ckpt"
    run_work = tmp_path / "work"
    cmd = (
        f"{sys.executable} -c \"import pathlib, json; "
        "d = pathlib.Path('{out_dir}'); d.mkdir(parents=True, exist_ok=True); "
        "(d / 'res.json').write_text(json.dumps({{'id': '{shard_id}'}}))\""
    )

    first = colab_runner.run_manifest(
        manifest_path=manifest_path,
        checkpoint_dir=ckpt_dir,
        work_dir=run_work,
        shard_mod="0/2",
        max_wall_hours=1.0,
        safety_margin_min=0.0,
        est_shard_min=0.0,
        command_override=cmd,
    )
    assert first["completed"] == ["shard_0", "shard_2"]
    assert not list(ckpt_dir.glob("*.tmp"))

    second = colab_runner.run_manifest(
        manifest_path=manifest_path,
        checkpoint_dir=ckpt_dir,
        work_dir=run_work,
        shard_mod="0/2",
        max_wall_hours=1.0,
        safety_margin_min=0.0,
        est_shard_min=0.0,
        command_override=cmd,
    )
    assert second["skipped"] == ["shard_0", "shard_2"] and second["completed"] == []

    # Tamper shard_0 archive -> runner must re-execute shard_0 and keep shard_2 skipped.
    (ckpt_dir / "shard_0.tar.gz").write_bytes(b"corrupted")
    repaired = colab_runner.run_manifest(
        manifest_path=manifest_path,
        checkpoint_dir=ckpt_dir,
        work_dir=run_work,
        shard_mod="0/2",
        max_wall_hours=1.0,
        safety_margin_min=0.0,
        est_shard_min=0.0,
        command_override=cmd,
    )
    assert repaired["completed"] == ["shard_0"] and repaired["skipped"] == ["shard_2"]

    # Soft timeout stops cleanly with exit state checkpoint_stop.
    stopped = colab_runner.run_manifest(
        manifest_path=manifest_path,
        checkpoint_dir=ckpt_dir,
        work_dir=run_work,
        shard_mod="1/2",
        max_wall_hours=0.1,
        safety_margin_min=5.0,
        est_shard_min=10.0,
        command_override=cmd,
    )
    assert stopped["state"] == "checkpoint_stop"
    assert stopped["remaining"] == ["shard_1", "shard_3"]

    third = colab_runner.run_manifest(
        manifest_path=manifest_path,
        checkpoint_dir=ckpt_dir,
        work_dir=run_work,
        shard_mod="1/2",
        max_wall_hours=1.0,
        safety_margin_min=0.0,
        est_shard_min=0.0,
        command_override=cmd,
    )
    assert third["completed"] == ["shard_1", "shard_3"]
    assert {f"shard_{i}" for i in range(4)} == {p.name.removesuffix(".done.json") for p in ckpt_dir.glob("*.done.json")}


def test_colab_verify_four_gates_and_rejection_cases(tmp_path):
    fake_repo = tmp_path / "repo"
    (fake_repo / "results").mkdir(parents=True)

    manifest_path, staging = _create_verified_manifest_and_staging(tmp_path / "ok")
    report = colab_verify.ingest_staging(
        manifest_path,
        staging,
        repo_root=fake_repo,
        skip_submission_audit=True,
    )
    assert report["passed"] is True and report["ingested"] is True
    assert report["checked_statistics"] >= 14
    assert Path(report["receipt_path"]).is_file()
    assert (fake_repo / report["target_results_dir"] / "s0/paired.csv").is_file()

    # Overwriting existing non-empty file is blocked by Gate 2.
    re_verify = colab_verify.verify_staging(
        manifest_path,
        staging,
        repo_root=fake_repo,
        skip_submission_audit=True,
    )
    assert re_verify["gates"]["gate2_invariants_and_safety"]["passed"] is False

    # Mixed GPU family within one pairing_key passes by default with a Gate 1 warning;
    # strict same-GPU mode remains opt-in via allow_mixed_gpu=False.
    m_gpu, s_gpu = _create_verified_manifest_and_staging(
        tmp_path / "gpu",
        gpu_family_by_shard={"s0": "L4", "s1": "A100"},
    )
    r_gpu = colab_verify.verify_staging(m_gpu, s_gpu, repo_root=fake_repo, skip_submission_audit=True)
    assert r_gpu["gates"]["gate1_provenance_and_gpu"]["passed"] is True
    assert r_gpu["gates"]["gate1_provenance_and_gpu"]["warnings"]
    r_gpu_strict = colab_verify.verify_staging(
        m_gpu, s_gpu, repo_root=fake_repo, allow_mixed_gpu=False, skip_submission_audit=True
    )
    assert r_gpu_strict["gates"]["gate1_provenance_and_gpu"]["passed"] is False

    # Tampered sha256 blocked by Gate 1.
    m_sha, s_sha = _create_verified_manifest_and_staging(tmp_path / "sha")
    (s_sha / "s0.tar.gz").write_bytes(b"bad")
    r_sha = colab_verify.verify_staging(m_sha, s_sha, repo_root=fake_repo, skip_submission_audit=True)
    assert r_sha["gates"]["gate1_provenance_and_gpu"]["passed"] is False

    # NaN payload, shield=True, budget exceeded, and protected path blocked by Gate 2.
    m_nan, s_nan = _create_verified_manifest_and_staging(
        tmp_path / "nan",
        json_payload={"metric": float("nan")},
    )
    r_nan = colab_verify.verify_staging(m_nan, s_nan, repo_root=fake_repo, skip_submission_audit=True)
    assert r_nan["gates"]["gate2_invariants_and_safety"]["passed"] is False

    m_sh, s_sh = _create_verified_manifest_and_staging(tmp_path / "shield", shield=True)
    r_sh = colab_verify.verify_staging(m_sh, s_sh, repo_root=fake_repo, skip_submission_audit=True)
    assert r_sh["gates"]["gate2_invariants_and_safety"]["passed"] is False

    m_step, s_step = _create_verified_manifest_and_staging(
        tmp_path / "steps",
        json_payload={"physical_steps": 450_001},
        budget_steps=450_000,
    )
    r_step = colab_verify.verify_staging(m_step, s_step, repo_root=fake_repo, skip_submission_audit=True)
    assert r_step["gates"]["gate2_invariants_and_safety"]["passed"] is False

    m_prot, s_prot = _create_verified_manifest_and_staging(
        tmp_path / "prot",
        target_rel="results/evt/highD/evt_model.json",
    )
    r_prot = colab_verify.verify_staging(m_prot, s_prot, repo_root=fake_repo, skip_submission_audit=True)
    assert r_prot["gates"]["gate2_invariants_and_safety"]["passed"] is False

    # Path traversal archive blocked by Gate 2.
    traversal_tar = s_sha / "s0.tar.gz"
    with tarfile.open(traversal_tar, "w:gz") as tar:
        evil = tmp_path / "evil.txt"
        evil.write_text("x", encoding="utf-8")
        tar.add(evil, arcname="../escape.txt")
    done_obj = json.loads((s_sha / "s0.done.json").read_text(encoding="utf-8"))
    done_obj["output_sha256"] = colab_bundle.sha256_file(traversal_tar)
    (s_sha / "s0.done.json").write_text(json.dumps(done_obj), encoding="utf-8")
    r_trav = colab_verify.verify_staging(m_sha, s_sha, repo_root=fake_repo, skip_submission_audit=True)
    assert r_trav["gates"]["gate2_invariants_and_safety"]["passed"] is False

    # Bad Tango CI or inconsistent counts blocked by Gate 3.
    m_stat, s_stat = _create_verified_manifest_and_staging(
        tmp_path / "stat",
        csv_text=_make_paired_csv_text(1000, 100, 40, 10, bad_tango=True),
    )
    r_stat = colab_verify.verify_staging(m_stat, s_stat, repo_root=fake_repo, skip_submission_audit=True)
    assert r_stat["gates"]["gate3_independent_stats"]["passed"] is False


def test_formal_experiment_manifests():
    targets = {
        "p0_2": (4, "conformal_audit"),
        "p0_6": (42, "search_controlled_ablation"),
        "p0_7": (1, "matched_scale_repair_verification/rounD_keep_verify"),
        "p1_1": (1, "matched_scale_repair_verification/highD_support306"),
        "p1_2": (24, "search_to_handback_conversion"),
        "p1_3": (5, "avoidability_library_audit"),
    }
    assert colab_runner.EXPERIMENT_SPECS.keys() == targets.keys() == colab_bundle.EXPERIMENT_PACKS.keys()
    assert colab_bundle.required_by("hwm-slots:rounD") == ["p0_2", "p0_6", "p0_7", "p1_2", "p1_3"]
    assert colab_bundle.required_by("m3-domain:highD") == ["p0_2", "p1_1", "p1_3"]
    assert not colab_bundle.required_by("eval-core-440")
    plans = {}
    for key, (count, suffix) in targets.items():
        manifest = colab_runner.build_manifest(key)
        root = (
            "results/hierarchical_world_model/dataset_comparison/handover_deepening"
            if key == "p0_2" else "results/ads/dataset_comparison/closed_loop"
        )
        assert manifest["target_results_dir"] == f"{root}/{suffix}"
        assert manifest["default_gpu"] == "L4" and manifest["priority"] == key[:2].upper()
        assert set(manifest["required_packs"]) <= colab_bundle.ASSET_PACKS.keys()
        assert "eval-core-440" not in manifest["required_packs"]
        shards = plans[key] = manifest["shards"]
        assert manifest["shard_count"] == len({s["shard_id"] for s in shards}) == count
        assert all(s["master_seed"] == 20260926 and s["shield"] is False for s in shards)

    assert {s["pairing_key"] for s in plans["p0_2"]} == {
        f"{d}:p0_2" for d in ("highD", "exiD", "rounD", "inD")
    }
    assert all(s["scenarios"] == 1024 and s["branches"] == 4 for s in plans["p0_2"])
    methods = {
        "adaptive_default", "cem", "no_cost", "plain_Q", "plain_F",
        "cem_novelty_matched", "uniform_op",
    }
    for d in ("exiD", "rounD"):
        for run in range(3):
            group = [s for s in plans["p0_6"] if s["domain"] == d and s["run"] == run]
            assert {s["method"] for s in group} == methods
            assert {s["pairing_key"] for s in group} == {f"{d}:run{run}"}
            assert {s["budget_physical_steps"] for s in group} == {450000}
            assert len({s["stream_seed"] for s in group}) == 1
    for key, weights in (("p0_7", ["keep_verify", "463"]), ("p1_1", ["348", "306"])):
        shard, = plans[key]
        assert shard["weights"] == ["Base", "Natural-Keep-Only", *weights]
        assert shard["tail"] == shard["natural"] == 5000 and shard["zero_overlap"]
    assert plans["p1_1"][0]["train_size"] == 306
    for domain, total in (("exiD", 1307), ("rounD", 1761)):
        parts = [s for s in plans["p1_2"] if s["domain"] == domain]
        assert [i for s in parts for i in range(s["start"], s["stop"])] == list(range(total))
        assert all(s["refine_step_cap"] == 16688 for s in parts)
    assert sum(s["q_count"] for s in plans["p1_3"]) == 500
    assert {s["policy"]: s["exhausted_count"] for s in plans["p1_3"]} == {
        "highD_carl": 1, "highD_dp": 2, "exiD_carl": 100, "rounD_fp": 100, "inD_vp": 100,
    }
    assert sum(s["budget_physical_steps"] for s in plans["p1_3"]) == 2182999


def test_missing_shard_command(tmp_path):
    path = tmp_path / "manifest.json"
    colab_runner.build_manifest("p0_6", out_path=path)
    with pytest.raises(ValueError, match="尚未绑定"):
        colab_runner.run_manifest(
            manifest_path=path, checkpoint_dir=tmp_path / "ckpt", work_dir=tmp_path,
        )
    assert not list((tmp_path / "ckpt").glob("*.done.json"))
