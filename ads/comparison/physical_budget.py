"""Count successful HighwayEnv advances, including partially paid replays."""

from collections import Counter
from unittest.mock import patch


class Exhausted(Exception):
    """The next physical step would exceed the registered budget."""


class Meter:
    def __init__(self, remaining):
        self.remaining = remaining
        self.paid = Counter()
        self.stage = "background"
        self.runs = []
        self.current = None

    def monitor(self, cls):
        step = cls.step

        def advance(world, *args, **kwargs):
            if self.current is not world:
                self.current = world
                self.runs.append(dict(stage=self.stage, steps=0))
            if not self.remaining:
                raise Exhausted
            f = world.frame
            result = step(world, *args, **kwargs)
            assert world.frame == f + 1
            self.remaining -= 1
            self.paid[self.stage] += 1
            self.runs[-1]["steps"] += 1
            return result

        return patch.object(cls, "step", advance)
