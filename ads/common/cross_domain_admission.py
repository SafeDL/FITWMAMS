"""Common development and independent admission checks for the three repair arms."""

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ads.common.independent_power import choose_sample_size
from ads.failure_search.paired_statistics import binary_summary
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import read_artifact_json as read

ARMS = ("Official", "Natural-Keep-Only", "Pure-Weight Tail-Repaired")
STRATA = ("tail", "natural")
ENDPOINTS = ("collision", "offroad", "violation")


@contextmanager
def locked(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def atomic_json(path, payload):
    """Publish fully written immutable JSON, including across concurrent worker starts."""
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Conflicting final data at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, prefix=".pending-", delete=False) as temporary:
        json.dump(payload, temporary, allow_nan=False, separators=(",", ":"))
        temporary.write("\n")
    candidate = Path(temporary.name)
    try:
        try:
            os.link(candidate, path)
        except FileExistsError as error:
            if read(path) != payload:
                raise ValueError(f"Concurrent final data differs at {path}") from error
    finally:
        candidate.unlink(missing_ok=True)


def content_digest(value):
    data = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def root_digest(scene):
    """Hash scene structure, size and C0 without future knots or draws."""
    return content_digest({k: v for k, v in scene.items() if k != "k"})


def exogenous_digest(reference_seed):
    return content_digest(["masked_frenet_diffusion", int(reference_seed)])


def exact_align(tables, stratum):
    if set(tables) != set(ARMS):
        raise ValueError("Expected the official, matched natural keep and pure-weight arms")
    aligned = {}
    for arm, frame in tables.items():
        candidates = frame.loc[frame["source"].eq(stratum)].set_index("instance_id", verify_integrity=True).sort_index()
        if candidates.empty:
            raise ValueError(f"No cases for {arm} in {stratum}")
        if not all(candidates[endpoint].isin((0, 1)).all() for endpoint in ENDPOINTS):
            raise ValueError(f"Missing {arm} safety outcomes")
        if not candidates.violation.eq(candidates.collision.astype(bool) | candidates.offroad.astype(bool)).all():
            raise ValueError(f"Inconsistent composite endpoint in {arm}")
        if candidates[["root_sha256", "exogenous_sha256"]].isna().any().any():
            raise ValueError(f"{arm} evidence lacks root/exogenous identity")
        aligned[arm] = candidates
    base = aligned[ARMS[0]]
    if any(not part.index.equals(base.index) or not part[["root_sha256", "exogenous_sha256"]].equals(
            base[["root_sha256", "exogenous_sha256"]]) for part in aligned.values()):
        raise ValueError(f"Pairing differs across arms in {stratum}")
    return [aligned[arm] for arm in ARMS]


def transitions(official, repaired):
    safe_a, safe_b = ~official.violation.astype(bool), ~repaired.violation.astype(bool)
    mechanisms = set(official.loc[official.collision.astype(bool), "collision_sector"]).union(
        repaired.loc[repaired.collision.astype(bool), "collision_sector"])
    changes = {label: int((repaired.collision_sector == label).sum() - (official.collision_sector == label).sum())
               for label in sorted(mechanisms)}
    return {
        "collision_to_safe": int((official.collision.astype(bool) & safe_b).sum()),
        "safe_to_collision": int((safe_a & repaired.collision.astype(bool)).sum()),
        "offroad_to_collision": int((official.offroad.astype(bool) & ~official.collision.astype(bool) & repaired.collision.astype(bool)).sum()),
        "collision_sector_count_change": changes,
        "common_safe_progress_m": float((repaired.progress_m - official.progress_m)[safe_a & safe_b].mean()),
        "common_safe_pairs": int((safe_a & safe_b).sum()),
    }


def paired_endpoints(a, b):
    return {endpoint: binary_summary(a[endpoint], b[endpoint]) for endpoint in ENDPOINTS}


def assess_development(tables, native_ade_change_m, candidate_sizes):
    statistics, changes, power_endpoints = {}, {}, {}
    for source in STRATA:
        official, keep, corrected = exact_align(tables, source)
        if len(official) < 256:
            raise ValueError(f"Development requires at least 256 paired {source} cases")
        statistics[source] = {"versus_official": paired_endpoints(official, corrected),
                              "versus_natural_keep": paired_endpoints(keep, corrected)}
        changes[source] = transitions(official, corrected)
        for endpoint in ("violation", "collision"):
            if source == "tail" or endpoint == "violation":
                power_endpoints[f"{source}/{endpoint}/Official"] = (official[endpoint], corrected[endpoint])
            if source == "tail":
                power_endpoints[f"{source}/{endpoint}/Natural-Keep-Only"] = (keep[endpoint], corrected[endpoint])
    power = choose_sample_size(power_endpoints, candidate_sizes)

    def delta(source, compared, endpoint):
        return statistics[source][compared][endpoint]["difference_after_minus_before"]

    criteria = {
        "violation_and_collision_reduce": all(delta(s, "versus_official", e) < 0
                                              for s in STRATA for e in ("violation", "collision")),
        "offroad_does_not_increase": all(delta(s, "versus_official", "offroad") <= 0. for s in STRATA),
        "net_elimination_and_collision_mechanisms": all(
            changes[s]["collision_to_safe"] > 0 and changes[s]["collision_to_safe"] >= 2 * changes[s]["safe_to_collision"]
            and all(diff <= 0 for diff in changes[s]["collision_sector_count_change"].values()) for s in STRATA),
        "beats_matched_natural_keep": all(delta("tail", "versus_natural_keep", e) < 0 for e in ("violation", "collision")),
        "natural_common_safe_progress": changes["natural"]["common_safe_progress_m"] >= -.5,
        "native_nuplan_retention_ade": bool(np.isfinite(native_ade_change_m) and native_ade_change_m <= .03),
        "same_interval_power": power["selected_pairs_per_layer"] is not None,
    }
    return {"passed": all(criteria.values()), "criteria": criteria, "paired": statistics, "transitions": changes,
            "native_ade_change_m": native_ade_change_m, "power": power, "road_conflict_forecast": None}


def seal_independent(tables, exclusions, output, pairs_per_layer, *, world_freeze, policy_freeze):
    """Persist each fresh scene and exogenous stream before any policy execution."""
    if any(not Path(path).is_file() for path in (*exclusions, world_freeze, policy_freeze)):
        raise FileNotFoundError("Independent sealing requires complete history and freeze manifests")
    if set(tables) != set(STRATA):
        raise ValueError("Expected both independently generated strata")
    history_roots, history_streams = set(), set()
    for path in exclusions:
        data = json.loads(Path(path).read_text())
        for row in data["identities"]:
            history_roots.add(row["root_sha256"])
            history_streams.add(row["exogenous_sha256"])
    assigned_roots, assigned_streams = set(), set()
    for name, cases in tables.items():
        if len(cases) != pairs_per_layer:
            raise ValueError(f"{name} allocation does not match predeclared sample size")
        for row in cases:
            root, stream = root_digest(row["scene"]), exogenous_digest(row["reference_seed"])
            if root in history_roots | assigned_roots or stream in history_streams | assigned_streams:
                raise ValueError("Independent allocation overlaps a historical or newly allocated identity")
            if (row.get("root_sha256"), row.get("exogenous_sha256")) != (root, stream):
                raise ValueError("Independent allocation has inconsistent content identity")
            assigned_roots.add(root)
            assigned_streams.add(stream)
    receipt = {"panels": tables, "pairs_per_layer": pairs_per_layer, "policy_executions_before_seal": 0,
               "world_freeze_sha256": sha256(Path(world_freeze)), "policy_freeze_sha256": sha256(Path(policy_freeze)),
               "history_sha256": {str(path): sha256(Path(path)) for path in exclusions},
               "root_count": len(assigned_roots), "exogenous_count": len(assigned_streams)}
    with Path(output).open("x") as file:
        json.dump(receipt, file, indent=2)
        file.write("\n")
    return receipt


def assess_independent(tables):
    def paired_upper(table, endpoint):
        result = table[endpoint]
        return result["confidence_interval"][1] < 0 and result["one_sided_upper"] < 0

    outcome, criteria = {}, {}
    for source in STRATA:
        official, keep, corrected = exact_align(tables, source)
        if official.root_sha256.duplicated().any() or official.exogenous_sha256.duplicated().any():
            raise ValueError("Exact pair inference requires independent generated roots and streams")
        compare = paired_endpoints(official, corrected)
        matched = paired_endpoints(keep, corrected)
        shift = transitions(official, corrected)
        outcome[source] = {"versus_official": compare, "versus_keep": matched, "transitions": shift}
        if source == "tail":
            criteria["tail_versus_official"] = all(paired_upper(compare, e) for e in ("violation", "collision"))
            criteria["tail_versus_matched_keep"] = all(paired_upper(matched, e) for e in ("violation", "collision"))
        else:
            criteria["natural_violation"] = paired_upper(compare, "violation")
            criteria["natural_collision_holds"] = compare["collision"]["difference_after_minus_before"] <= 0.
            criteria["natural_progress_holds"] = shift["common_safe_progress_m"] >= -.5
    return {"passed": all(criteria.values()), "criteria": criteria, "evidence": outcome}
