"""按已发生的临界击穿时刻选点，复验学生策略交还后的闭环安全性。"""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from ads.common.handback import (
    CAP,
    COUNTS,
    FIXED,
    GAPS,
    HORIZON,
    MODES,
    Intervention,
    Result,
    Study,
    refine,
    withdraw,
)

ONLINE_HANDBACK_CAP = 2400
SUPERVISIONS = ("full_teacher", "fixed_k1", "fixed_k4", "minimal_k_star")


@dataclass(frozen=True)
class GateResult:
    qualified_hb: bool
    steps_spent: int
    trials: list[dict]
    winner_spec: Intervention | None
    winner_record: Result | None
    anchor_mode: str


def starts_at(frames, terminal, anchor_frame):
    if terminal <= 0 or frames[0] != 0 or np.any(np.diff(frames) <= 0):
        raise ValueError("无有效失效前决策点或决策时间不递增")

    def preceding(frame):
        return max(0, int(np.searchsorted(frames, frame, side="right")) - 1)

    if anchor_frame is not None and anchor_frame >= 0:
        index = preceding(min(anchor_frame, terminal - 1))
        starts = [max(0, index - offset) for offset in (0, 2, 4)]
    else:
        gaps = GAPS if anchor_frame is None else (15, 35)
        starts = [preceding(max(0, terminal - gap)) for gap in gaps]
    return tuple(dict.fromkeys(i for i in starts if frames[i] < terminal))


def _finite_grid(frames, starts, counts):
    for count, start, mode in product(counts, starts, MODES):
        if start + count < len(frames):
            yield Intervention(start, count, mode)


def _verify(spec, execute, frame, phase, cost):
    # 每次调用前由调用方预留两个完整窗口，首跑失效时只计实际执行步。
    first = execute(spec)
    repeat = None
    valid = (
        first.reason == "safe" and 0 < first.returned < first.steps
        if phase == "online"
        else first.eligible(spec)
    )
    if valid:
        repeat = execute(spec)
        if (
            repeat.reason != first.reason
            or first.digest != repeat.digest
            or first.energy != repeat.energy
            or first.steps != repeat.steps
            or first.returned != repeat.returned
        ):
            raise ValueError("同一实例双次闭环复验不一致")
    replay_steps = repeat.steps if repeat else 0
    if not 0 < first.steps <= HORIZON:
        raise ValueError("执行器返回的物理步数超出窗口")
    row = {
        **asdict(spec),
        "phase": phase,
        "frame": int(frame),
        "reason": first.reason,
        "steps": first.steps,
        "replay_steps": replay_steps,
        "returned": first.returned,
        "energy": first.energy,
        "digest": first.digest,
        "qualified": repeat is not None,
        "cumulative": cost + first.steps + replay_steps,
    }
    return row, repeat


def online_handback_gate(frames, terminal, execute, *, t_breach=-1, cap=ONLINE_HANDBACK_CAP):
    """仅对新行为签名调用。预算只计交还复验，发现时已计学生原始执行。"""
    if cap < 0:
        raise ValueError("物理步预算不得为负")
    starts = starts_at(frames, terminal, t_breach)
    mode = "breach" if t_breach >= 0 else "fallback_offset"
    trials = []
    cost = 0
    for spec in _finite_grid(frames, starts, (1, 2, 4)):
        if cost + 2 * HORIZON > min(cap, ONLINE_HANDBACK_CAP):
            break
        row, verified = _verify(spec, execute, frames[spec.start], "online", cost)
        trials.append(row)
        cost = row["cumulative"]
        if verified is not None:
            return GateResult(True, cost, trials, spec, verified, mode)
    return GateResult(False, cost, trials, None, None, mode)


class AnchoredStudy(Study):
    """同一候选表服务四类监督。成本含复现原失效所用的物理步。"""

    def __init__(self, frames, terminal, execute, cap=CAP, *, anchor_frame=None):
        if cap < terminal:
            raise ValueError("预算不足以复现学生原始失效")
        super().__init__(frames, terminal, execute, cap)
        self.starts = starts_at(frames, terminal, anchor_frame)

    def admit(self, spec, phase):
        if spec in self.records:
            return self.records[spec]["qualified"]
        if self.cap - self.cost < 2 * HORIZON:
            self.censored = True
            return None
        row, verified = _verify(
            spec, self.execute, self.frames[spec.start], phase, self.cost
        )
        self.records[spec] = row
        self.cost = row["cumulative"]
        if verified is None:
            return False
        rank = (spec.count, row["energy"], spec.start, MODES.index(spec.mode), spec.strength)
        groups = ["full_teacher"] if spec.full else ["minimal_k_star"]
        if spec.count in (1, FIXED):
            groups.append(f"fixed_k{spec.count}")
        for name in groups:
            if name not in self.winners or rank < self.winners[name][0]:
                self.winners[name] = (rank, spec, verified.trace)
        return True

    def run(self):
        teachers = [Intervention(0, 0, mode) for mode in MODES]
        local = _finite_grid(self.frames, self.starts, COUNTS)
        for spec in (*teachers, *local):
            if self.admit(spec, "coarse") is None:
                break
        key = "minimal_k_star"
        if key not in self.winners:
            return self
        center = self.winners[key][1]
        for spec in refine(center, self.frames, self.terminal):
            # 保留首步、末步和幅度三项回撤的复验预算。
            if spec not in self.records and self.cap - self.cost < 8 * HORIZON:
                self.censored = True
                break
            self.admit(spec, "fine")
        while True:
            best = self.winners[key][1]
            self.audit = {"first": False, "last": False} if best.count == 1 else {}
            for name, spec in withdraw(best):
                self.audit[name] = self.admit(spec, "withdraw")
            if self.winners[key][1] == best:
                return self

    def reason(self, name):
        if name not in SUPERVISIONS:
            raise ValueError(name)
        if name in self.winners:
            return "qualified"
        if self.censored:
            return "budget_censored"
        if name == "full_teacher":
            return "no_full_teacher"
        if all(r["steps"] <= 1 for r in self.records.values()):
            return "initial_deadlock_in_library"
        if any(
            0 < row["returned"] < row["steps"]
            and row["reason"] in ("collision", "offroad")
            and (name == "minimal_k_star" or name == f"fixed_k{spec.count}")
            for spec, row in self.records.items()
            if not spec.full
        ):
            return "post_handback_relapse"
        return "no_verified_response_in_grid"
