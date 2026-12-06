"""
The density of the host that a fit compares with the one of the star (alexfitter/observables.py: calc_rho_host).

It is computed in every likelihood call, so it must be cheap. It used to be computed with astropy units (~4 ms per call, more than the
transit model of an only_planets fit): the reference below is that computation, and the new one must give the same number.
"""
import time

import numpy as np
import pytest
from astropy import units as u
from astropy.constants import G

from alexfitter.observables import calc_rho_host

pytestmark = pytest.mark.unit


def reference_with_units(P, radius_1, rr, rho_comp):
    """The computation of calc_rho_host before it was rewritten without units."""
    P = P * u.d
    rho_comp = rho_comp * u.g / (u.cm) ** 3
    return ((3 * np.pi) / (G * P ** 2) * (1. / radius_1) ** 3 - rr ** 3 * rho_comp).decompose().cgs.value


@pytest.mark.parametrize("seed", range(5))
def test_the_density_is_the_one_computed_with_units(seed):
    rng = np.random.default_rng(seed)
    for _ in range(40):
        P = 10 ** rng.uniform(-0.5, 2.5)                  # 0.3 to 300 days
        radius_1 = 10 ** rng.uniform(-2.5, -0.5)          # R_star / a
        rr = rng.uniform(0.005, 0.3)
        rho_comp = rng.choice([0., rng.uniform(0.1, 30.)])
        assert calc_rho_host(P, radius_1, rr, rho_comp) == pytest.approx(reference_with_units(P, radius_1, rr, rho_comp), rel=1e-12)


def test_it_works_on_arrays_and_does_not_change_its_inputs():
    P = np.array([1.5, 5.4, 30.])
    before = P.copy()
    result = calc_rho_host(P, np.array([0.1, 0.03, 0.01]), 0.05, 0.)
    assert result.shape == (3,) and np.array_equal(P, before)
    assert result == pytest.approx([reference_with_units(p, r, 0.05, 0.) for p, r in zip(P, [0.1, 0.03, 0.01])], rel=1e-12)


def test_an_unknown_unit_is_not_implemented():
    assert calc_rho_host(5.4, 0.03, 0.07, 0., return_unit="solar") is None


@pytest.mark.perf
def test_it_costs_a_fraction_of_the_computation_with_units():
    """Relative to the old computation measured in the same process, not seconds (they describe the machine)."""
    def best(function, repeats):
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            function()
            times.append(time.perf_counter() - start)
        return min(times)
    old = best(lambda: reference_with_units(5.43, 0.03, 0.07, 0.), 30)
    new = best(lambda: calc_rho_host(5.43, 0.03, 0.07, 0.), 300)
    assert new < old / 50
