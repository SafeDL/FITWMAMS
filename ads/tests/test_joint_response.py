import numpy as np
import pytest

from ads.comparison import joint_response as joint
from ads.comparison.joint_mechanism import verify
from ads.comparison.physical_budget import Exhausted, Meter


def example(family, index, *, speed=4.0, usable=True, rear=False):
    return {
        "family": family,
        "candidate": index,
        "speed_1s": speed,
        "usable": usable,
        "reproduced": usable,
        "background": False,
        "collision": not usable,
        "offroad": False,
        "rear_hit": rear,
    }


def test_qualification_needs_distinct_directions():
    rows = [example("yield", 0), example("clear", 1)]
    assert not joint.eligible("exiD", rows, True)
    rows[1]["speed_1s"] = 5.0
    assert joint.eligible("exiD", rows, True) == {0: "dual", 1: "dual"}
    rows[1]["reproduced"] = False
    assert not joint.eligible("exiD", rows, True)


def test_exhaustion_requires_all_clean_and_matched_for_ramp():
    rows = [example("clear", 0)] + [
        example("yield", i + 1, usable=False, rear=True) for i in range(5)
    ]
    assert joint.eligible("exiD", rows, True) == {0: "rear_exhausted"}
    assert not joint.eligible("exiD", rows[:-1], True)
    rows[1]["rear_hit"] = False
    assert not joint.eligible("exiD", rows, True)
    assert joint.eligible("inD", rows, True) == {0: "opposite_exhausted"}
    rows[2]["background"] = True
    assert not joint.eligible("inD", rows, True)
    rows.append(example("geometry", 6))
    assert joint.eligible("inD", rows, False) == {6: "geometry"}
    assert not joint.eligible("inD", rows, True)


def test_common_evidence_is_not_two_single_world_successes(monkeypatch):
    def trial(domain, entry, assets, mode, threshold, candidate):
        ok = candidate in (joint.ring.YIELD[0], joint.ring.PACE[0]) and (
            mode == "Emp" if candidate == joint.ring.YIELD[0] else mode == "Det"
        )
        return {"safe": ok, "usable": ok, "steps": 149}, {
            "states": np.zeros((150, 2, 4)),
            "visible": np.ones((150, 2)),
        }

    monkeypatch.setattr(joint, "trial", trial)
    result, rows, _ = joint.diagnose("rounD", None, None, 0, {"Emp": True, "Det": True})
    assert (result["emp"], result["det"], result["common"]) == (0, 1, -1)
    assert result["exhausted"] and not result["censored"]
    verify(result, rows)
    with pytest.raises(AssertionError):
        verify(dict(result, common=0), rows)
    with pytest.raises(AssertionError):
        verify(result, rows[:-1])


def test_meter_charges_partial_repeat_and_restores_original():
    class World:
        frame = 0

        def step(self):
            self.frame += 1
            return True

    meter = Meter(3)
    world = World()
    other = World()
    with meter.monitor(World):
        world.step()
        world.step()
        meter.stage = "replay"
        other.step()
        with pytest.raises(Exhausted):
            other.step()
    assert other.frame == 1
    assert meter.paid == {"background": 2, "replay": 1}
    assert other.step() and other.frame == 2


def test_changed_commands_fail_repeat_check(monkeypatch):
    calls = 0

    def trial(*args):
        nonlocal calls
        calls += 1
        return {"safe": True, "usable": True, "steps": 149}, {
            "states": np.zeros((150, 2, 4)),
            "visible": np.ones((150, 2)),
            "commands": np.full((149, 2), calls),
        }

    monkeypatch.setattr(joint, "trial", trial)
    with pytest.raises(AssertionError):
        joint.diagnose("rounD", None, None, 0, {"Emp": True, "Det": True})
