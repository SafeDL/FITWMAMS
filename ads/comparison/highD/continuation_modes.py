"""Pure B continuation checkpoint loader on the fixed mechanism roster."""

from functools import lru_cache
from types import SimpleNamespace

from ads.common.instances import file_hash
from ads.common.setup import load_policy
from ads.comparison.highD import nominal_base_audit as audit
from ads.diffusion_planner.repair_cohorts import OUTPUT as DP_OUTPUT
from ads.diffusion_planner.repair_cohorts import read, verify

OUT = audit.FOLDER / "continuation"
MODEL = audit.MODEL
FIT = DP_OUTPUT / "action_aligned/tracking_execution_retention"
DEST = DP_OUTPUT / "braking/student"
FIELDS = (
    "takeover_started",
    "takeover_owned",
    "takeover_reason",
    "takeover_score",
    "takeover_conflict_time_s",
    "takeover_influencer",
    "takeover_following_score_s",
    "takeover_release_score_per_s",
    "takeover_interaction_score",
    "controller_realized_leader_index",
    "offroad",
    "crashed",
    "collision_pairs",
)


def checkpoints():
    """The independent result is bound to the originally accepted B checkpoint."""
    paths = {
        "base": verify(read(FIT / "protocol.json")["official"]),
        "B": DEST / "B/candidate.pth",
    }
    original = read(DEST / "independent/protocol.json")
    if original["shield"] or any(
        file_hash(p) != original["arms"][k] for k, p in paths.items()
    ):
        raise ValueError("Invalid frozen Base/B deployment")
    return paths


student_gate = SimpleNamespace(checkpoints=checkpoints)


@lru_cache(None)
def student():
    return load_policy(MODEL, checkpoints()["B"], device="cuda")
