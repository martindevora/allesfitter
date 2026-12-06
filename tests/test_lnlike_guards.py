"""
The likelihood returns -inf, not an error and not a number, for a model that has a NaN or an infinity (the guards that used to be Python's
`any(np.isnan(...))` over the array, now numpy reductions: the result must be the same, it is only cheaper).
"""
import numpy as np
import pytest

from alexfitter import computer

pytestmark = pytest.mark.integration


def lnlike(basement):
    theta = np.array([basement.params[key] for key in basement.fitkeys], dtype=float)
    return computer.calculate_lnlike_total(computer.update_params(theta))


def test_a_model_without_problems_has_a_finite_likelihood(basement):
    assert np.isfinite(lnlike(basement))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_model_with_a_nan_or_an_infinity_gives_minus_infinity(basement, monkeypatch, bad):
    real = computer.calculate_model

    def broken(params, inst, key, xx=None, settings=None):
        model = real(params, inst, key, xx=xx, settings=settings)
        if key == "flux":
            model = np.array(model, dtype=float)
            model[len(model) // 2] = bad
        return model

    monkeypatch.setattr(computer, "calculate_model", broken)
    assert lnlike(basement) == -np.inf


def test_a_nan_in_the_data_gives_minus_infinity(basement):
    time_before = basement.data["Leonardo"]["flux"].copy()
    basement.data["Leonardo"]["flux"][3] = np.nan
    try:
        assert lnlike(basement) == -np.inf
    finally:
        basement.data["Leonardo"]["flux"][:] = time_before
