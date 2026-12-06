"""The pure functions of lightcurves.py: limb darkening spaces and the geometry of an orbit."""
import numpy as np
import pytest

from alexfitter import lightcurves as lc


@pytest.mark.parametrize("q", [[0.5, 0.5], [0.3, 0.4], [0.9, 0.1], [0.05, 0.95]])
def test_the_limb_darkening_of_the_kipping_space_goes_to_the_physical_one_and_back(q):
    u = lc.translate_limb_darkening_from_q_to_u(q, "quad")
    assert lc.translate_limb_darkening_from_u_to_q(u, "quad") == pytest.approx(q, abs=1e-12)


@pytest.mark.parametrize("q", [[0.5, 0.5], [0.3, 0.4], [0.9, 0.1], [0.05, 0.95]])
def test_every_point_of_the_kipping_space_is_a_physical_limb_darkening(q):
    """The reason to sample q1, q2 uniformly: u1 + u2 < 1, u1 > 0 and u1 + 2 u2 > 0 (a positive, decreasing profile)."""
    u1, u2 = lc.translate_limb_darkening_from_q_to_u(q, "quad")
    assert u1 + u2 < 1 and u1 > 0 and u1 + 2 * u2 > 0


def test_the_linear_law_is_the_identity_and_no_law_is_none():
    assert lc.translate_limb_darkening_from_q_to_u(0.3, "lin") == 0.3
    assert lc.translate_limb_darkening_from_u_to_q(0.3, "lin") == 0.3
    assert lc.translate_limb_darkening_from_q_to_u([0.3, 0.4], None) is None


def test_the_radius_of_the_host_over_the_semi_major_axis():
    assert lc.get_Rhost_over_a(0.1, 0.2) == pytest.approx(0.2 / 1.1)


def test_a_circular_orbit_has_no_eccentricity_and_its_occultation_is_at_half_a_period():
    ecc, esinw, ecosw = lc.get_ecc_esinw_ecosw(0.0, 0.0)
    assert (ecc, esinw, ecosw) == (0.0, 0.0, 0.0)
    assert lc.get_epoch_occ(1.0, 4.0, 0.0, 0.0) == pytest.approx(3.0)


@pytest.mark.parametrize("f_s, f_c", [(0.0, 0.5), (0.3, 0.4), (-0.2, 0.1)])
def test_the_eccentricity_is_the_square_of_the_sqrt_parametrisation(f_s, f_c):
    ecc, esinw, ecosw = lc.get_ecc_esinw_ecosw(f_s, f_c)
    assert ecc == pytest.approx(f_s ** 2 + f_c ** 2)
    assert esinw ** 2 + ecosw ** 2 == pytest.approx(ecc ** 2)


def test_the_first_epoch_is_placed_at_the_start_of_the_data():
    time = np.array([10.0, 20.0])
    for epoch in (1.0, 9.5, 10.0, 25.0, -40.0):
        first = lc.get_first_epoch(time, epoch, 3.0)
        assert 10.0 <= first < 13.0
        assert (first - epoch) / 3.0 == pytest.approx(round((first - epoch) / 3.0))  # it is still an epoch of the same planet


def test_the_ranges_are_cropped_with_their_indices_and_mask():
    values, indices, mask = lc.mask_ranges(np.arange(20), [2, 10], [4, 12])
    assert list(values) == [2, 3, 4, 10, 11, 12]
    assert list(indices) == [2, 3, 4, 10, 11, 12]
    assert mask.sum() == 6
