"""
The noise estimation (``estimate_noise_out_of_transit``): celerite's Matern-3/2 process as a Kalman filter (alexfitter/gp_matern32.py).

The reference is celerite itself, and the algebra of the dense matrices where celerite fails. The tests of the likelihood in blocks need
an NVIDIA GPU and ``cupy`` and are skipped without them (the CI): run them on a machine with a GPU before a release.
"""
import os

import numpy as np
import pytest

celerite = pytest.importorskip("celerite")

from alexfitter import gp_matern32  # noqa: E402
from test_gpu_model import needs_gpu  # noqa: E402

pytestmark = pytest.mark.integration

#: log_sigma, log_rho, log_error: a usual light curve, fast noise, a trend much longer than the data, noise alone and a process alone
PARAMETERS = [(-6.7, -.6, -6.4), (-5, -4, -6), (-7, 3, -7), (-14, -1, -5), (-5, 0, -9)]


def curve(n=600, seed=1):
    """Two stretches with a long gap, uneven sampling and uneven errors."""
    random = np.random.default_rng(seed)
    t = np.sort(np.concatenate([random.uniform(0, 12, n//2), random.uniform(700, 712, n - n//2)])) + 2500
    return t, 1e-3*np.sin(3*t) + 2e-3*random.normal(size=n), random.uniform(.7, 1.4, n)


def process(t, scale, parameters):
    gp = celerite.GP(celerite.terms.Matern32Term(log_sigma=parameters[0], log_rho=parameters[1]))
    gp.compute(t, yerr=np.exp(parameters[2])*scale)
    return gp


@pytest.mark.parametrize("parameters", PARAMETERS)
def test_the_curve_and_its_error_are_the_ones_of_the_dense_algebra(parameters):
    t, y, scale = curve()
    keep = np.ones(len(t), dtype=bool)
    keep[100:160] = False                                                  # a masked transit: the curve is wanted there too
    x = np.sort(np.concatenate([t, np.linspace(t[0] - 1, t[-1] + 1, 50)]))
    mean, variance = gp_matern32.predict(t[keep], y[keep], np.exp(parameters[2])*scale[keep], x, *parameters[:2])
    kernel = celerite.terms.Matern32Term(log_sigma=parameters[0], log_rho=parameters[1])
    covariance = lambda a, b: kernel.get_value(a[:, None] - b[None, :])
    K = covariance(t[keep], t[keep]) + np.diag((np.exp(parameters[2])*scale[keep])**2)
    cross, total = covariance(x, t[keep]), np.exp(2*parameters[0])
    dense = total - np.einsum('ij,ji->i', cross, np.linalg.solve(K, cross.T))
    assert np.allclose(mean, cross @ np.linalg.solve(K, y[keep]), rtol=0, atol=1e-6*np.sqrt(total))
    assert np.allclose(variance, dense, rtol=1e-5, atol=1e-9*total)


def test_the_order_of_the_points_asked_for_does_not_matter():
    t, y, scale = curve()
    x = np.random.default_rng(0).permutation(np.concatenate([t, t[:20]]))
    mean, variance = gp_matern32.predict(t, y, 2e-3*scale, x, -6.5, -.5)
    ordered, _ = gp_matern32.predict(t, y, 2e-3*scale, np.sort(x), -6.5, -.5)
    assert np.array_equal(mean, ordered[np.argsort(np.argsort(x, kind="stable"), kind="stable")])
    assert (variance >= 0).all()


@needs_gpu
@pytest.mark.parametrize("n", [5, 97, 600, 5000])
@pytest.mark.parametrize("blocks", [1, 7, 128])
def test_the_blocks_give_the_log_likelihood_of_celerite(n, blocks):
    t, y, scale = curve(n)
    random = np.random.default_rng(2)
    # celerite itself loses digits, above all if the process is much larger than the errors: up to 0.04 in lnL with 5000 points, against a
    # filter with 60 digits that the blocks reproduce to 1e-11. So the process is not more than ~20 times the errors here
    sigma = random.uniform(-14, 2, 40)
    wide = np.stack([sigma, random.uniform(-8, 14, 40), sigma + random.uniform(-3, 8, 40)], axis=1)
    theta = np.concatenate([PARAMETERS, wide])
    cpu = np.array([process(t, scale, row).log_likelihood(y) for row in theta])
    gpu = gp_matern32.BatchLikelihood(t, y, scale, blocks)(theta)
    assert (np.abs(gpu - cpu) < 1e-4 + 1e-5*np.abs(cpu)).all()


@needs_gpu
def test_the_gpu_walks_the_same_chain_as_the_cpu(crash_course):
    """The same sampler with the same random numbers: the noise of the GPU is the one of the CPU, not only compatible with it."""
    from alexfitter import estimate_noise_out_of_transit
    from test_gpu_model import set_up
    rows = {}
    for gpu in ("False", "True"):
        set_up(crash_course, settings={"gpu": gpu, "fast_fit": "True", "fast_fit_width": "0.3"})
        np.random.seed(5)
        estimate_noise_out_of_transit(crash_course, nwalkers=20, pre_run_steps=60, burn_steps=100, total_steps=200, thin_by=10)
        rows[gpu] = np.genfromtxt(os.path.join(crash_course, "priors", "summary_phot.csv"), delimiter=",", skip_header=1)[1:]
    assert np.isfinite(rows["True"]).all() and len(rows["True"]) == 9
    assert np.allclose(rows["True"], rows["False"], rtol=1e-5)


@needs_gpu
def test_a_likelihood_that_differs_stops_the_estimation(monkeypatch, tmp_path):
    from alexfitter.exoworlds_rdx.lightcurves import gp_decor
    t, y, scale = curve()
    right = gp_matern32.BatchLikelihood.__call__
    monkeypatch.setattr(gp_matern32.BatchLikelihood, "__call__", lambda self, theta: right(self, theta) + 5)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        gp_decor(t, y + 1, outdir=str(tmp_path), fname="x", gpu=True)


def test_the_gpu_is_only_for_celerite(tmp_path):
    pytest.importorskip("george")
    from alexfitter.exoworlds_rdx.lightcurves import gp_decor
    with pytest.raises(ValueError, match="celerite"):
        gp_decor(*curve()[:2], outdir=str(tmp_path), fname="x", gpu=True, gp_code="george")
