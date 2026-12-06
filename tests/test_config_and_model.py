"""
The crash course (tests/data/crash_course: one transiting planet, one photometric instrument) through the interfaces of a fit,
without the sampler: how the directory is parsed and what the model computed with ellc is.
"""
import numpy as np
import pytest

import alexfitter

pytestmark = pytest.mark.integration

TIME = np.linspace(0.0, 8.5, 4000)


def model_for(rr=None):
    from alexfitter import config
    basement = config.BASEMENT
    theta = np.array([basement.params[key] for key in basement.fitkeys], dtype=float)
    if rr is not None:
        theta[list(basement.fitkeys).index("b_rr")] = rr
    params = alexfitter.update_params(theta)
    return params, alexfitter.calculate_model(params, "Leonardo", "flux", xx=TIME)


def test_the_directory_of_the_fit_is_parsed(basement):
    assert list(basement.settings["companions_phot"]) == ["b"]
    assert list(basement.settings["inst_phot"]) == ["Leonardo"]
    assert basement.ndim == 9
    assert list(basement.fitkeys[:5]) == ["b_rr", "b_rsuma", "b_cosi", "b_epoch", "b_period"]
    assert basement.params["b_period"] == pytest.approx(3.41)
    assert basement.params["b_rr"] == pytest.approx(0.1)


def test_the_data_of_the_instrument_is_read_and_is_consistent(basement):
    data = basement.data["Leonardo"]
    n = len(data["time"])
    assert 0 < n <= 767  # the fast fit keeps the points around the transits
    assert len(data["flux"]) == n and len(data["err_scales_flux"]) == n if "err_scales_flux" in data else len(data["flux"]) == n
    assert np.all(np.diff(data["time"]) > 0)


def test_the_directory_is_not_written_outside_of_its_results(crash_course, basement):
    import os
    assert sorted(os.listdir(crash_course)) == ["Leonardo.csv", "params.csv", "results", "settings.csv"]


def test_updating_the_parameters_does_not_change_the_ones_that_were_read(basement):
    before = dict(basement.params)
    theta = np.array([basement.params[key] for key in basement.fitkeys], dtype=float) * 0.99
    alexfitter.update_params(theta)
    assert dict(basement.params) == before


def test_the_model_is_deterministic(basement):
    _, first = model_for()
    _, second = model_for()
    assert np.array_equal(first, second)


def test_the_star_is_flat_out_of_the_transit_and_the_transit_is_centred_on_the_ephemeris(basement):
    params, flux = model_for()
    epoch, period = params["b_epoch"], params["b_period"]
    offset = np.abs(((TIME - epoch + period / 2) % period) - period / 2)  # distance to the nearest mid-transit
    assert np.allclose(flux[offset > 0.3], 1.0, rtol=0, atol=1e-12)
    assert flux.min() < 1.0
    assert offset[np.argmin(flux)] < 0.01
    assert flux[offset < 0.01].mean() < 0.99


def test_the_depth_of_a_transit_scales_with_the_square_of_the_radius_ratio(basement):
    depths = {rr: 1 - model_for(rr)[1].min() for rr in (0.05, 0.1, 0.15)}
    assert depths[0.1] / depths[0.05] == pytest.approx(4.0, rel=0.1)
    assert depths[0.15] / depths[0.05] == pytest.approx(9.0, rel=0.1)
    for rr, depth in depths.items():
        assert rr ** 2 < depth < 1.6 * rr ** 2  # limb darkening makes the centre deeper than the mean, and only so much


@pytest.mark.regression
def test_the_depth_of_the_initial_guess_of_the_crash_course_is_the_validated_one(basement):
    """1.3024 % for the first tutorial (rr 0.1, quadratic law q1 = q2 = 0.5) with ellc 1.9.1. Change it only with a reason."""
    _, flux = model_for()
    assert 1 - flux.min() == pytest.approx(0.013024, abs=5e-5)
