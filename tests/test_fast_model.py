"""
``only_planets,True``: the analytic transit model (batman) instead of ellc (alexfitter/fast_model.py).

What is asserted is relative to the depth of the transit and to the noise a point can have, not to the clock: how close the two models are,
that a fit that the analytic model cannot reproduce is refused, and that the default (``only_planets,False``) is untouched.
"""
import copy

import numpy as np
import pytest

batman = pytest.importorskip("batman")

from alexfitter import computer, config  # noqa: E402
from alexfitter.fast_model import LD_LAWS, check_only_planets  # noqa: E402

pytestmark = pytest.mark.integration

#: ellc integrates over a grid, so even its finest grid is ~5e-4 of the depth away from the analytic transit
DEPTH_FRACTION = 1e-3


def thetas(basement, **changes):
    theta = {key: basement.params[key] for key in basement.fitkeys}
    theta.update(changes)
    return np.array([theta[key] for key in basement.fitkeys], dtype=float)


def both(basement, times, settings_changes=None, params_changes=None, t_exp=None, n_int=None, **theta_changes):
    """
    The flux of the same system with ellc (very fine grid) and with the analytic model, through flux_subfct_ellc. Each result is
    (flux of the system, flux of the star, flux of the planet), as return_fluxes=True gives them.
    """
    params = computer.update_params(thetas(basement, **theta_changes))
    for key, value in (params_changes or {}).items():
        params[key] = value
    fluxes = []
    for only_planets in (False, True):
        settings = copy.deepcopy(basement.settings)
        settings.update(settings_changes or {})
        settings.update(only_planets=only_planets, host_grid_Leonardo="very_fine", b_grid_Leonardo="very_fine")
        fluxes.append(computer.flux_subfct_ellc(dict(params), "Leonardo", "b", xx=times, settings=settings, t_exp=t_exp,
                                                n_int=n_int, return_fluxes=True))
    return fluxes[0], fluxes[1], params


def time_around_transit(params, step=2 / 1440, half_window=0.3):
    return params["b_epoch"] + np.arange(-half_window, half_window, step)


@pytest.mark.parametrize("rr", [0.03, 0.07, 0.15])
@pytest.mark.parametrize("cosi", [0.0, 0.03, 0.06])
def test_the_transit_of_a_circular_planet_is_the_one_of_ellc(basement, rr, cosi):
    params = computer.update_params(thetas(basement))
    times = time_around_transit(params)
    ellc_flux, analytic, _ = both(basement, times, b_rr=rr, b_cosi=cosi)
    depth = 1 - ellc_flux[0].min()
    assert depth > 0
    assert np.abs(ellc_flux[0] - analytic[0]).max() < DEPTH_FRACTION * depth
    assert np.allclose(analytic[2], 0.0)                       # sbratio 0: the planet gives no light


@pytest.mark.parametrize("ld_law,coefficients", [(None, None), ("lin", 0.4), ("quad", [0.4, 0.2])])
def test_the_limb_darkening_laws_it_accepts_are_the_ones_of_ellc(basement, ld_law, coefficients):
    params = computer.update_params(thetas(basement))
    times = time_around_transit(params)
    changes = {"host_ld_law_Leonardo": ld_law}
    extra = {"host_ldc_Leonardo": coefficients}
    ellc_flux, analytic, _ = both(basement, times, settings_changes=changes, params_changes=extra)
    depth = 1 - ellc_flux[0].min()
    assert np.abs(ellc_flux[0] - analytic[0]).max() < DEPTH_FRACTION * depth


@pytest.mark.parametrize("sbratio", [0.01, 0.5])
@pytest.mark.parametrize("eccentric", [(0.0, 0.0), (0.4, 0.3), (-0.5, 0.2), (0.1, -0.6)])
def test_the_light_of_the_planet_and_its_occultation_are_the_ones_of_ellc(basement, sbratio, eccentric):
    f_c, f_s = eccentric
    params = computer.update_params(thetas(basement))
    period = params["b_period"]
    # follow the occultation too: it is at half a period for a circular orbit and elsewhere for an eccentric one
    times = params["b_epoch"] + np.arange(-0.3, period + 0.3, 2 / 1440)
    ellc_flux, analytic, params = both(basement, times, params_changes={"b_sbratio_Leonardo": sbratio, "b_f_c": f_c, "b_f_s": f_s})
    depth = 1 - ellc_flux[1].min()
    for index in (1, 2):                                       # the star and the planet
        assert np.abs(ellc_flux[index] - analytic[index]).max() < DEPTH_FRACTION * max(depth, sbratio * params["b_rr"] ** 2)
    assert np.abs(ellc_flux[0] - analytic[0]).max() < DEPTH_FRACTION * depth + 1e-5   # eccentric epoch convention: < 5 s


@pytest.mark.parametrize("n_int", [3, 5, 11])
def test_the_integration_over_the_exposure_is_the_one_of_ellc(basement, n_int):
    params = computer.update_params(thetas(basement))
    times = time_around_transit(params, step=10 / 1440, half_window=0.2)
    ellc_flux, analytic, _ = both(basement, times, t_exp=10 / 1440, n_int=n_int)
    depth = 1 - ellc_flux[0].min()
    assert np.abs(ellc_flux[0] - analytic[0]).max() < DEPTH_FRACTION * depth
    # and the integration does matter: it is not the flux at the middle of the exposure
    _, midpoint, _ = both(basement, times)
    assert np.abs(analytic[0] - midpoint[0]).max() > 5 * DEPTH_FRACTION * depth


def test_the_models_of_a_set_of_times_are_built_once(basement):
    from alexfitter import fast_model
    params = computer.update_params(thetas(basement))
    times = time_around_transit(params)
    settings = copy.deepcopy(basement.settings)
    settings["only_planets"] = True
    fast_model._CACHE.clear()
    computer.flux_subfct_ellc(params, "Leonardo", "b", xx=times, settings=settings)
    entries = list(fast_model._CACHE.values())
    computer.flux_subfct_ellc(params, "Leonardo", "b", xx=times, settings=settings)
    assert list(fast_model._CACHE.values()) == entries and len(entries) == 1
    for _ in range(3 * fast_model.CACHE_SIZE):                   # the arrays of a plot are new every time: the cache stays small
        computer.flux_subfct_ellc(params, "Leonardo", "b", xx=times.copy(), settings=settings)
    assert len(fast_model._CACHE) <= fast_model.CACHE_SIZE


def test_the_parameters_of_the_model_follow_the_ones_of_the_call(basement):
    """A cached model must not keep the parameters of the previous call."""
    params = computer.update_params(thetas(basement))
    times = time_around_transit(params)
    settings = copy.deepcopy(basement.settings)
    settings["only_planets"] = True
    shallow = computer.flux_subfct_ellc(computer.update_params(thetas(basement, b_rr=0.05)), "Leonardo", "b", xx=times, settings=settings)
    deep = computer.flux_subfct_ellc(computer.update_params(thetas(basement, b_rr=0.15)), "Leonardo", "b", xx=times, settings=settings)
    again = computer.flux_subfct_ellc(computer.update_params(thetas(basement, b_rr=0.05)), "Leonardo", "b", xx=times, settings=settings)
    assert deep.min() < shallow.min() - 0.01
    assert np.array_equal(shallow, again)


@pytest.mark.parametrize("change,expected", [
    ({"phase_curve": True}, "phase_curve"),
    ({"N_flares": 2}, "N_flares"),
    ({"fit_ttvs": True}, "fit_ttvs"),
    ({"host_shape_Leonardo": "roche"}, "host_shape_Leonardo"),
    ({"b_shape_Leonardo": "roche"}, "b_shape_Leonardo"),
    ({"host_ld_law_Leonardo": "sqrt"}, "host_ld_law_Leonardo"),
    ({"b_ld_law_Leonardo": "quad"}, "b_ld_law_Leonardo"),
])
def test_a_fit_that_the_analytic_model_cannot_reproduce_is_refused_with_its_reason(basement, change, expected):
    settings = copy.deepcopy(basement.settings)
    settings.update(change)
    with pytest.raises(ValueError, match=expected):
        check_only_planets(settings, basement.params)


def test_every_reason_is_in_one_message(basement):
    settings = copy.deepcopy(basement.settings)
    settings.update(phase_curve=True, N_flares=1)
    with pytest.raises(ValueError) as error:
        check_only_planets(settings, basement.params)
    assert "phase_curve" in str(error.value) and "N_flares" in str(error.value)


def test_the_crash_course_is_accepted_and_the_laws_of_the_check_are_the_ones_of_the_model(basement):
    check_only_planets(basement.settings, basement.params)
    assert set(LD_LAWS) == {None, "lin", "quad"}


def test_the_default_is_ellc(basement):
    assert basement.settings["only_planets"] is False


def test_the_setting_is_read_from_settings_csv_and_the_fit_uses_the_analytic_model(crash_course):
    """
    The setting goes through the file, not only through a dict: a name that starts with "planets" is renamed to "companions..." by the
    old-keyword rule of Basement.load_settings (this setting was first called planets_only and was silently ignored).
    """
    import os
    from alexfitter import fast_model
    with open(os.path.join(crash_course, "settings.csv"), "a") as settings:
        settings.write("\nonly_planets,True\n")
    config.init(crash_course, quiet=True)
    assert config.BASEMENT.settings["only_planets"] is True
    assert not any(key.startswith("companions_only") for key in config.BASEMENT.settings)
    fast_model._CACHE.clear()
    theta = np.array([config.BASEMENT.params[key] for key in config.BASEMENT.fitkeys], dtype=float)
    flux = computer.calculate_model(computer.update_params(theta), "Leonardo", "flux")
    assert flux.min() < 1.0 and len(fast_model._CACHE) == 1          # the model that was used is the analytic one


def test_the_file_of_a_fit_that_cannot_use_it_is_refused_when_the_fit_starts(crash_course):
    import os
    with open(os.path.join(crash_course, "settings.csv"), "a") as settings:
        settings.write("\nonly_planets,True\nN_flares,2\n")
    with pytest.raises(ValueError, match="N_flares"):
        config.init(crash_course, quiet=True)
