"""Qualified MAP-Elites state, two-sided gains and sequential resource records.

This module contains no simulator shortcuts: qualifications belong to one full
instance, while physical failures and actual supervision have separate keys.
"""

import math
from collections import Counter, deque
from dataclasses import asdict, dataclass

import numpy as np


class BudgetExceeded(RuntimeError):
    """The next complete call cannot fit the remaining declared hard caps."""


@dataclass(frozen=True)
class Qualification:
    valid: bool
    failed: bool
    safe: bool
    labels: bool | None = None

    @property
    def frontier(self):
        return self.valid and self.safe and (not self.failed or self.labels is True)

    @property
    def output(self):
        return self.valid and self.failed and self.safe and self.labels is True

    @property
    def status(self):
        if not self.valid:
            return "invalid"
        if not self.safe:
            return "not_verified_within_budget"
        if not self.failed:
            return "safe_stepping_stone"
        if self.labels is None:
            return "tracking_pending"
        return "qualified_failure" if self.labels else "labels_failed"


@dataclass(frozen=True)
class PairedSeed:
    instance_id: str
    root_id: str
    failure_hash: str
    cell: str
    known_behavior: bool
    risk: float
    summary: tuple[float, ...]
    qualification: Qualification
    supervision_group: str = ""
    supervision_exact: str = ""
    conditions: frozenset[str] = frozenset()

    def __post_init__(self):
        if not self.instance_id or not self.root_id or not self.failure_hash:
            raise ValueError("seed identities cannot be empty")
        if not np.isfinite(self.risk) or self.risk < 0:
            raise ValueError("risk must be finite and nonnegative")
        if not self.summary or not np.isfinite(self.summary).all():
            raise ValueError("a finite normalized trace summary is required")
        if self.qualification.output and not (
            self.supervision_group and self.supervision_exact
        ):
            raise ValueError("qualified failures require actual supervision keys")

    @property
    def score(self):
        return 1.0 if self.qualification.failed else self.risk / (1 + self.risk)


class PairedFrontier:
    """Two representatives per cell, updated only from requalified instances."""

    def __init__(self):
        self.cells = {}

    def insert(self, seed):
        if not seed.qualification.frontier:
            return False
        candidates = {s.instance_id: s for s in self.cells.get(seed.cell, ())}
        candidates[seed.instance_id] = seed
        first = min(candidates.values(), key=lambda s: (-s.score, s.instance_id))
        others = [s for s in candidates.values() if s.instance_id != first.instance_id]
        slots = [first]
        if others:
            second = min(
                others,
                key=lambda s: (
                    s.root_id == first.root_id,
                    -float(np.linalg.norm(np.asarray(s.summary) - first.summary)),
                    s.instance_id,
                ),
            )
            slots.append(second)
        self.cells[seed.cell] = tuple(slots)
        return any(s.instance_id == seed.instance_id for s in slots)


@dataclass(frozen=True)
class GainConfig:
    saturation: int = 2
    quantity: float = 1.0
    behavior: float = 1.0
    supervision: float = 1.0
    root_cell_decay: bool = False

    def __post_init__(self):
        if isinstance(self.saturation, bool) or not isinstance(self.saturation, int):
            raise TypeError("saturation must be an integer")
        if self.saturation < 1 or any(
            not math.isfinite(w) or w < 0
            for w in (self.quantity, self.behavior, self.supervision)
        ):
            raise ValueError("invalid gain weights or saturation")


class QualifiedArchive:
    def __init__(self, config=None):
        self.config = GainConfig() if config is None else config
        self.outputs = {}
        self.groups, self.cells = Counter(), Counter()
        self.exact_supervision, self.conditions = set(), set()
        self.realized_gains = []
        self.root_cells = Counter()

    def insert(self, seed):
        # Qualification is checked BEFORE deduplication. A collision hash never
        # transfers a witness to an unverified exogenous realization.
        if not seed.qualification.output or seed.failure_hash in self.outputs:
            return 0.0
        c = self.config
        gain = c.quantity * (self.groups[seed.supervision_group] < c.saturation)
        if seed.known_behavior:
            n = self.cells[seed.cell]
            gain += c.behavior * math.log((n + 2) / (n + 1))
            self.cells[seed.cell] += 1
        gain += c.supervision * len(seed.conditions - self.conditions)
        root_cell = (seed.root_id, seed.cell)
        if c.root_cell_decay:
            gain /= 1 + math.log1p(self.root_cells[root_cell])
        self.root_cells[root_cell] += 1
        self.outputs[seed.failure_hash] = seed
        self.groups[seed.supervision_group] += 1
        self.exact_supervision.add(seed.supervision_exact)
        self.conditions.update(seed.conditions)
        self.realized_gains.append(float(gain))
        return float(gain)

    @property
    def objective(self):
        c = self.config
        if c.root_cell_decay:
            return sum(self.realized_gains)
        return (
            c.quantity * sum(min(n, c.saturation) for n in self.groups.values())
            + c.behavior * sum(math.log1p(n) for n in self.cells.values())
            + c.supervision * len(self.conditions)
        )


class AttemptScheduler:
    """Recent realized gains / complete cost, with exploration and fresh roots."""

    def __init__(self, *, window=32, epsilon=0.15, root_fraction=0.2, seed=20260926):
        if window < 1 or not 0 <= epsilon <= 1 or not 0 < root_fraction <= 1:
            raise ValueError("invalid scheduler settings")
        self.window, self.epsilon, self.root_fraction = window, epsilon, root_fraction
        self.rng = np.random.default_rng(seed)
        self.history = {}
        self.selected, self.roots = 0, 0

    def choose(self, branches):
        branches = sorted(set(branches) - {"new_root"})
        self.selected += 1
        # A deterministic cumulative floor gives roots even with unlucky draws.
        if not branches or self.roots < math.ceil(self.selected * self.root_fraction):
            self.roots += 1
            return "new_root"
        unseen = [e for e in branches if not self.history.get(e)]
        if unseen:
            return unseen[0]
        if self.rng.random() < self.epsilon:
            return branches[int(self.rng.integers(len(branches)))]
        return min(branches, key=lambda e: (-self.index(e), e))

    def index(self, branch):
        history = self.history.get(branch, ())
        return sum(r for r, _ in history) / sum(c for _, c in history) if history else 0

    def record(self, branch, reward, cost):
        if (
            not math.isfinite(reward)
            or reward < 0
            or not math.isfinite(cost)
            or cost <= 0
        ):
            raise ValueError(
                "attempt reward/cost must be finite and nonnegative/positive"
            )
        self.history.setdefault(branch, deque(maxlen=self.window)).append(
            (float(reward), float(cost))
        )

    def state(self):
        return {
            "window": self.window,
            "epsilon": self.epsilon,
            "root_fraction": self.root_fraction,
            "selected": self.selected,
            "roots": self.roots,
            "history": {k: list(v) for k, v in sorted(self.history.items())},
            "rng_state": self.rng.bit_generator.state,
        }


@dataclass(frozen=True)
class ResourceCaps:
    generation_attempts: int
    ads_executions: int
    verification_executions: int
    physics_steps: int

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in asdict(self).values()):
            raise ValueError("hard resource caps must be nonnegative integers")


class ResourceLedger:
    """Reserve worst-case physics before a call, settle only on observed evidence.

    An interrupted call retains its reservation and cannot be silently rerun.
    Wall/CPU timings are observations, not promised hard real-time guarantees.
    """

    def __init__(self, caps):
        self.caps = caps
        self.used = Counter()
        self.calls = []
        self.pending = None

    def reserve(self, kind, *, physics_limit=0, instance_id=""):
        if kind not in ("generation", "ads", "witness", "tracking"):
            raise ValueError("unknown call kind")
        if self.pending is not None:
            raise RuntimeError("an unresolved call is still reserved")
        if type(physics_limit) is not int or physics_limit < 0:
            raise ValueError("invalid physics reservation")
        counter = {
            "generation": "generation_attempts",
            "ads": "ads_executions",
            "witness": "verification_executions",
            "tracking": "verification_executions",
        }[kind]
        request = {counter: 1, "physics_steps": physics_limit}
        for key, amount in request.items():
            if self.used[key] + amount > getattr(self.caps, key):
                raise BudgetExceeded(key)
        self.used.update(request)
        self.pending = len(self.calls)
        self.calls.append(
            {
                "index": self.pending,
                "kind": kind,
                "instance_id": instance_id,
                "reserved": request,
                "status": "reserved",
            }
        )
        return self.pending

    def settle(self, token, *, physics_steps, wall_s, cpu_s, status="complete"):
        if token != self.pending or self.pending is None:
            raise ValueError("call is not the active reservation")
        row = self.calls[token]
        if (
            type(physics_steps) is not int
            or not 0 <= physics_steps <= row["reserved"]["physics_steps"]
        ):
            raise ValueError("observed physics exceeded its reservation")
        if any(not math.isfinite(t) or t < 0 for t in (wall_s, cpu_s)):
            raise ValueError("invalid measured resource time")
        if status not in ("complete", "rejected", "failed"):
            raise ValueError("invalid settled call state")
        self.used["physics_steps"] += physics_steps - row["reserved"]["physics_steps"]
        self.used["wall_s"] += wall_s
        self.used["cpu_s"] += cpu_s
        row.update(
            status=status, physics_steps=physics_steps, wall_s=wall_s, cpu_s=cpu_s
        )
        self.pending = None

    def state(self):
        return {
            "caps": asdict(self.caps),
            "used": dict(self.used),
            "calls": self.calls,
            "pending": self.pending,
        }
