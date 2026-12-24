"""Search verified finite interventions at native decision indices."""

from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np

ARMS = ("full", "single", "fixed", "minimal")
MODES = ("brake", "yield", "clear")
COUNTS = (1, 2, 4, 8)
GAPS = (15, 40, 70)
FIXED = 4
HORIZON = 149
CAP = HORIZON * 112


@dataclass(frozen=True)
class Intervention:
    start: int
    count: int
    mode: str
    strength: float = 1.0

    @property
    def full(self):
        return self.count == 0


@dataclass
class Result:
    steps: int
    reason: str
    returned: int
    energy: float
    digest: str
    trace: object = None

    def eligible(self, spec):
        return (
            self.reason == "safe"
            and (spec.full or 0 < self.returned < self.steps)
            and np.isfinite(self.energy)
            and self.energy > 0
        )


def coarse(frames, terminal):
    starts = dict.fromkeys(
        int(np.searchsorted(frames, max(0, terminal - gap), side="right") - 1)
        for gap in GAPS
    )
    for mode in MODES:
        yield Intervention(0, 0, mode)
    for count, start, mode in product(COUNTS, starts, MODES):
        if start + count < len(frames):
            yield Intervention(start, count, mode)


def refine(spec, frames, terminal):
    for start in (spec.start - 1, spec.start, spec.start + 1):
        if start < 0 or frames[start] >= terminal:
            continue
        for count in range(1, spec.count + 1):
            if start + count >= len(frames):
                continue
            for amplitude in (1.0, 0.5):
                yield replace(spec, start=start, count=count, strength=amplitude)


def withdraw(spec):
    if spec.count > 1:
        yield "first", replace(spec, start=spec.start + 1, count=spec.count - 1)
        yield "last", replace(spec, count=spec.count - 1)
    if spec.strength > 0.25:
        yield "amplitude", replace(spec, strength=spec.strength * 0.5)


class Study:
    """All four selectors share one costed candidate table per physical instance."""

    def __init__(self, frames, terminal, execute, cap=CAP):
        assert frames[0] == 0 and np.all(np.diff(frames) > 0) and terminal > 0
        self.frames = frames
        self.terminal = terminal
        self.execute = execute
        self.cap = cap
        self.cost = terminal
        self.censored = False
        self.records = {}
        self.winners = {}
        self.audit = {}

    def admit(self, spec, phase):
        if spec in self.records:
            return self.records[spec]["qualified"]
        if self.cap - self.cost < 2 * HORIZON:
            self.censored = True
            return None
        first = self.execute(spec)
        self.cost += first.steps
        repeat = None
        if first.eligible(spec):
            repeat = self.execute(spec)
            self.cost += repeat.steps
            if (
                first.digest != repeat.digest
                or first.energy != repeat.energy
                or first.steps != repeat.steps
                or first.returned != repeat.returned
                or not repeat.eligible(spec)
            ):
                raise ValueError("Closed-loop duplicate changed on a locked instance")
        row = {
            **asdict(spec),
            "phase": phase,
            "frame": self.frames[spec.start],
            "reason": first.reason,
            "steps": first.steps,
            "replay_steps": repeat.steps if repeat else 0,
            "returned": first.returned,
            "energy": first.energy,
            "digest": first.digest,
            "qualified": repeat is not None,
            "cumulative": self.cost,
        }
        self.records[spec] = row
        if repeat is not None:
            for arm in ARMS:
                if (
                    (arm == "full" and spec.full)
                    or (arm == "single" and spec.count == 1)
                    or (arm == "fixed" and spec.count == FIXED)
                    or (arm == "minimal" and not spec.full)
                ):
                    rank = (
                        spec.count,
                        first.energy,
                        spec.start,
                        MODES.index(spec.mode),
                        spec.strength,
                    )
                    if arm not in self.winners or rank < self.winners[arm][0]:
                        self.winners[arm] = (rank, spec, repeat.trace)
        assert self.cost <= self.cap
        return repeat is not None

    def run(self):
        for spec in coarse(self.frames, self.terminal):
            if self.admit(spec, "coarse") is None:
                break
        if "minimal" in self.winners:
            center = self.winners["minimal"][1]
            for spec in refine(center, self.frames, self.terminal):
                # Reserve independent repeats for leave-one-out checks.
                if spec not in self.records and self.cap - self.cost < 8 * HORIZON:
                    self.censored = True
                    break
                self.admit(spec, "fine")
            while True:
                best = self.winners["minimal"][1]
                self.audit = {"first": False, "last": False} if best.count == 1 else {}
                for name, spec in withdraw(best):
                    self.audit[name] = self.admit(spec, "withdraw")
                if self.winners["minimal"][1] == best:
                    break
        return self

    def reason(self, arm):
        if arm in self.winners:
            return "qualified"
        if self.censored:
            return "budget_censored"
        if arm == "full":
            return "no_full_teacher"
        trials = [
            r
            for s, r in self.records.items()
            if not s.full
            and (arm == "minimal" or s.count == (1 if arm == "single" else FIXED))
        ]
        if "full" in self.winners and any(r["returned"] >= 0 for r in trials):
            return "post_handback_relapse"
        if all(r["steps"] <= 1 for r in self.records.values()):
            return "initial_deadlock_in_library"
        return "no_verified_response_in_grid"
