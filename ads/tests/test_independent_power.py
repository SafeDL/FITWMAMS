import numpy as np
import pytest

from ads.common.independent_power import exact_paired_power, rejection_boundary
from ads.search.paired_statistics import binary_interval


@pytest.mark.parametrize("upper_only", [False, True])
def test_power_boundary_agrees_with_terminal_interval(upper_only):
    n = 45
    boundary = rejection_boundary(n, upper_only=upper_only)
    for discordant in range(n + 1):
        for added in {max(0, boundary[discordant]), min(discordant, boundary[discordant] + 1)}:
            delta = np.r_[np.ones(added), -np.ones(discordant - added), np.zeros(n - discordant)]
            interval = binary_interval(delta, upper_only=upper_only)
            upper = interval if upper_only else interval[1]
            assert (upper < 0) == (added <= boundary[discordant])


def test_power_respects_shrinkage_and_uses_discordance_direction():
    before = np.r_[np.ones(40), np.zeros(216)]
    after = np.r_[np.zeros(40), np.ones(16), np.zeros(200)]
    forward = exact_paired_power(before, after, 2000)
    reverse = exact_paired_power(after, before, 2000)
    full = exact_paired_power(before, after, 2000, shrinkage=1.)
    assert reverse["power"] < forward["power"] < full["power"]
