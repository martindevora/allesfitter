"""
``gpu,True``: nested sampling in batches (alexfitter/gpu_model.py).

The batched random walk, the settings that are refused and the default are tested everywhere. The kernels need an NVIDIA GPU and
``cupy``: those tests are skipped without them (the CI has none), so run them on a machine with a GPU before a release.
"""
import os
import warnings

import numpy as np
import pytest

dynesty = pytest.importorskip("dynesty")

from alexfitter import config  # noqa: E402
from alexfitter.gpu_model import GPS, BatchLikelihood, BatchPool, import_cupy  # noqa: E402
from alexfitter.nested_sampling import ns_lnlike, ns_prior_transform  # noqa: E402

pytestmark = pytest.mark.integration


def gpu_available():
    try:
        return import_cupy().cuda.runtime.getDeviceCount() > 0
    except (ImportError, RuntimeError):
        return False


needs_gpu = pytest.mark.skipif(not gpu_available(), reason="no NVIDIA GPU with cupy")

GP = ("baseline_gp_matern32_lnsigma_flux_Leonardo,-7,1,uniform -10 -4,s,,\n"
      "baseline_gp_matern32_lnrho_flux_Leonardo,0,1,uniform -2 4,r,,\n")
OFFSET = "baseline_offset_flux_Leonardo,0,1,uniform -0.003 0.003,o,,\n"
ECCENTRIC = "b_f_c,0,1,uniform -0.7 0.7,fc,,\nb_f_s,0,1,uniform -0.7 0.7,fs,,\n"
PLANET_C = ("c_rr,0.05,1,uniform 0.02 0.12,r,,\nc_rsuma,0.1,1,uniform 0.05 0.2,s,,\nc_cosi,0.01,1,uniform 0 0.15,c,,\n"
            "c_epoch,2.0,1,uniform 1.9 2.1,t,,\nc_period,5.1,1,uniform 5.0 5.2,p,,\n")


def set_up(directory, params="", settings=None, star=None):
    """The crash course with other parameters and settings."""
    path = os.path.join(directory, "params.csv")
    text = open(path).read().rstrip("\n")
    if params:
        text = "\n".join(line for line in text.split("\n") if not line.startswith("baseline_offset"))
    new = {row.split(",")[0] for row in params.splitlines()}
    if any("_ldc_u" in key for key in new):
        new |= {"host_ldc_q1_Leonardo", "host_ldc_q2_Leonardo"}
    text = "\n".join(line for line in text.split("\n") if line.split(",")[0] not in new)
    open(path, "w").write(text + "\n" + params)
    path = os.path.join(directory, "settings.csv")
    values = {"only_planets": "True", "gpu": "True", "multiprocess": "False", "print_progress": "False", **(settings or {})}
    lines = [line for line in open(path).read().split("\n") if line.split(",")[0] not in values]
    open(path, "w").write("\n".join(lines + ["%s,%s" % item for item in values.items()]) + "\n")
    if star:
        open(os.path.join(directory, "params_star.csv"), "w").write(star)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        config.init(directory, quiet=True)
    return config.BASEMENT


SHO = ("%(p)s_gp_sho_lnS0_flux%(i)s,-14,1,uniform -18 -10,s,,\n%(p)s_gp_sho_lnQ_flux%(i)s,0,1,uniform -3 3,q,,\n"
       "%(p)s_gp_sho_lnomega0_flux%(i)s,1,1,uniform -1 3,w,,\n")
NO_BASELINE = ECCENTRIC

CASES = {
    "offset": (OFFSET, {}),
    "eccentric with a Gaussian process": (ECCENTRIC + GP, {"baseline_flux_Leonardo": "sample_GP_Matern32"}),
    "Gaussian process with an offset": (GP + "baseline_gp_offset_flux_Leonardo,0,1,uniform -0.002 0.002,g,,\n",
                                        {"baseline_flux_Leonardo": "sample_GP_Matern32"}),
    "linear baseline": (OFFSET + "baseline_slope_flux_Leonardo,0,1,uniform -0.002 0.002,l,,\n",
                        {"baseline_flux_Leonardo": "sample_linear"}),
    "occultation": (ECCENTRIC + OFFSET + "b_sbratio_Leonardo,0.1,1,uniform 0 0.5,b,,\n", {"secondary_eclipse": "True"}),
    "real Gaussian process": ("baseline_gp_real_lna_flux_Leonardo,-12,1,uniform -16 -8,s,,\n"
                              "baseline_gp_real_lnc_flux_Leonardo,0,1,uniform -3 3,r,,\n", {"baseline_flux_Leonardo": "sample_GP_real"}),
    "complex Gaussian process": ("baseline_gp_complex_lna_flux_Leonardo,-12,1,uniform -14 -8,s,,\n"
                                 "baseline_gp_complex_lnb_flux_Leonardo,-16,1,uniform -20 -15,s,,\n"
                                 "baseline_gp_complex_lnc_flux_Leonardo,0,1,uniform -2 3,s,,\n"
                                 "baseline_gp_complex_lnd_flux_Leonardo,0,1,uniform -2 1,r,,\n",
                                 {"baseline_flux_Leonardo": "sample_GP_complex"}),
    # from overdamped to a clear oscillation: the two forms of the kernel
    "oscillator": (SHO % {"p": "baseline", "i": "_Leonardo"}, {"baseline_flux_Leonardo": "sample_GP_SHO"}),
    "hybrid offset": (NO_BASELINE, {"baseline_flux_Leonardo": "hybrid_offset"}),
    "hybrid line": (NO_BASELINE, {"baseline_flux_Leonardo": "hybrid_poly_1"}),
    "hybrid polynomial of order 6": (NO_BASELINE, {"baseline_flux_Leonardo": "hybrid_poly_6"}),
    "hybrid spline": (NO_BASELINE, {"baseline_flux_Leonardo": "hybrid_spline"}),
    "stellar variability": (SHO % {"p": "stellar_var", "i": ""}, {"baseline_flux_Leonardo": "hybrid_poly_2", "stellar_var_flux": "sample_GP_SHO"}),
    "linear stellar variability": (GP + "stellar_var_offset_flux,0,1,uniform -0.002 0.002,o,,\nstellar_var_slope_flux,0,1,uniform -0.002 0.002,l,,\n",
                                   {"baseline_flux_Leonardo": "sample_GP_Matern32", "stellar_var_flux": "sample_linear"}),
    "long exposures": (ECCENTRIC + OFFSET, {"t_exp_Leonardo": "0.02", "t_exp_n_int_Leonardo": "7"}),
    "diluted": (OFFSET + "dil_Leonardo,0.2,1,uniform 0 0.5,d,,\n", {}),
    "two planets": (OFFSET + PLANET_C, {"companions_phot": "b c"}),
    "no limb darkening": (OFFSET, {"host_ld_law_Leonardo": "none"}),
    "linear limb darkening": (OFFSET, {"host_ld_law_Leonardo": "lin"}),
    "coefficients u1, u2": (OFFSET + "host_ldc_u1_Leonardo,0.3,1,uniform 0 0.6,u,,\nhost_ldc_u2_Leonardo,0.2,1,uniform 0 0.3,u,,\n",
                            {"host_ld_space_Leonardo": "u"}),
    "tidal prior": (ECCENTRIC + OFFSET, {"use_tidal_eccentricity_prior": "True"}),
    "normal priors": (OFFSET + "b_period,3.41,1,normal 3.4 0.01,p,,\nb_rr,0.1,1,trunc_normal 0.05 0.15 0.1 0.02,r,,\n", {}),
}


@needs_gpu
@pytest.mark.parametrize("case", CASES)
def test_the_gpu_gives_the_log_likelihood_of_the_cpu(crash_course, case):
    basement = set_up(crash_course, *CASES[case])
    batch = BatchLikelihood(basement, size=64)
    u = np.random.default_rng(1).random((150, basement.ndim))                    # more than two batches, the last one not full
    theta = batch.prior_transform(u)
    assert np.allclose(theta, [ns_prior_transform(row) for row in u], rtol=1e-12)
    gpu, cpu = batch(theta), np.array([ns_lnlike(row) for row in theta])
    finite = np.isfinite(cpu)
    assert finite.sum() > 30
    assert (np.isfinite(gpu) == finite).all()
    # two numbers decide a step of a walk: an error well under 1 in lnL where the model fits, and relative where it is far from it
    assert (np.abs(gpu - cpu)[finite] < 1e-2 + 1e-5*np.abs(cpu[finite])).all()


def second_instrument(directory):
    """The second half of the data, every other point, as another instrument whose errors are not all the same."""
    data = np.genfromtxt(os.path.join(directory, "Leonardo.csv"), delimiter=",")
    other = data[len(data)//2::2].copy()
    other[:, 0] += 0.001
    other[:, 2] *= np.linspace(.7, 1.6, len(other))
    np.savetxt(os.path.join(directory, "Donatello.csv"), other, delimiter=",")
    return {"inst_phot": "Leonardo Donatello", "host_ld_law_Donatello": "quad", "error_flux_Donatello": "sample"}


@needs_gpu
@pytest.mark.parametrize("baseline", ["sample_GP_Matern32", "hybrid_offset", "hybrid_spline", "hybrid_poly_3"])
@pytest.mark.parametrize("stellar", ["none", "sample_GP_Matern32", "sample_GP_real"])
def test_two_instruments_with_uneven_errors(crash_course, baseline, stellar):
    if baseline in GPS and stellar in GPS:
        pytest.skip("the CPU cannot compute two Gaussian processes either")
    params = ("host_ldc_q1_Donatello,0.5,1,uniform 0 1,q,,\nhost_ldc_q2_Donatello,0.5,1,uniform 0 1,q,,\n"
              "ln_err_flux_Donatello,-6,1,uniform -7 -5,e,,\n")
    if baseline in GPS:
        params += GP + GP.replace("Leonardo", "Donatello")
    if stellar in GPS:
        short, keys = GPS[stellar]
        params += "".join("stellar_var_gp_%s_%s_flux,-7,1,uniform -9 -1,k,,\n" % (short, key) for key in keys)
    basement = set_up(crash_course, params, {**second_instrument(crash_course), "stellar_var_flux": stellar,
                                             "baseline_flux_Leonardo": baseline, "baseline_flux_Donatello": baseline})
    batch = BatchLikelihood(basement, size=64)
    theta = batch.prior_transform(np.random.default_rng(3).random((64, basement.ndim)))
    gpu, cpu = batch(theta), np.array([ns_lnlike(row) for row in theta])
    finite = np.isfinite(cpu)
    assert finite.sum() > 30 and (np.isfinite(gpu) == finite).all()
    assert (np.abs(gpu - cpu)[finite] < 1e-2 + 1e-5*np.abs(cpu[finite])).all()


@needs_gpu
def test_a_spline_that_is_not_a_polynomial_is_computed_on_the_cpu(crash_course):
    """Residuals over the smoothing factor, which relative fluxes never reach: FITPACK adds knots then."""
    basement = set_up(crash_course, NO_BASELINE, {"baseline_flux_Leonardo": "hybrid_spline"})
    data = basement.data["Leonardo"]
    data["flux"] = data["flux"] + 3*np.sin(6*data["time"])
    batch = BatchLikelihood(basement, size=8)
    theta = np.array([basement.theta_0]*3)
    assert np.allclose(batch(theta), ns_lnlike(theta[0]), rtol=1e-12)


@needs_gpu
def test_the_host_density_prior_is_the_one_of_the_cpu(crash_course):
    star = "#R_star,R_star_lerr,R_star_uerr,M_star,M_star_lerr,M_star_uerr,Teff_star,Teff_star_lerr,Teff_star_uerr\n" \
           "1,0.1,0.1,1,0.1,0.1,5700,100,100\n"
    basement = set_up(crash_course, OFFSET, {"use_host_density_prior": "True"}, star)
    assert "host_density" in basement.external_priors
    theta = np.array([ns_prior_transform(u) for u in np.random.default_rng(2).random((60, basement.ndim))])
    cpu = np.array([ns_lnlike(row) for row in theta])
    gpu, finite = BatchLikelihood(basement, size=60)(theta), np.isfinite(cpu)
    assert finite.sum() > 20
    # the CPU's log(exp(-x)) underflows to -inf far from the density of the star; the GPU computes the logarithm directly
    assert (np.abs(gpu - cpu)[finite] < 1e-2 + 1e-5*np.abs(cpu[finite])).all()
    assert (gpu[~finite] < cpu[finite].max() - 500).all()


@needs_gpu
def test_a_likelihood_that_differs_stops_the_fit(crash_course):
    batch = BatchLikelihood(set_up(crash_course, OFFSET), size=32)
    batch.compare(ns_lnlike)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        batch.compare(lambda theta: ns_lnlike(theta)*1.01)


@pytest.mark.parametrize("settings, reason", [
    ({"only_planets": "False"}, "only_planets is False"),
    ({"baseline_flux_Leonardo": "hybrid_spline 0.001"}, "baseline_flux_Leonardo is hybrid_spline_s"),
    ({"baseline_flux_Leonardo": "hybrid_GP"}, "baseline_flux_Leonardo is hybrid_GP"),
    ({"ns_sample": "slice"}, "ns_sample is slice"),
])
def test_a_fit_that_the_gpu_cannot_compute_is_refused_with_its_reason(crash_course, settings, reason):
    with pytest.raises(ValueError, match=reason):
        set_up(crash_course, "", settings)


def test_the_default_is_the_cpu(basement):
    assert basement.settings["gpu"] is False and basement.settings["ns_walks"] is None


class Gaussian:
    """A correlated Gaussian inside the unit cube: its evidence is known. The interface of BatchLikelihood, without a GPU."""

    def __init__(self, ndim, size):
        self.size = size
        axes = np.linalg.qr(np.random.default_rng(0).normal(size=(ndim, ndim)))[0]
        sigma = np.geomspace(.005, .04, ndim)
        self.inverse = axes @ np.diag(sigma**-2) @ axes.T
        self.lnz = .5*ndim*np.log(2*np.pi) + np.log(sigma).sum()
        self.batches = []

    def prior_transform(self, u):
        return np.array(u)

    def __call__(self, v):
        self.batches.append(len(v))
        return -.5*np.einsum("ni,ij,nj->n", v - .5, self.inverse, v - .5)


def test_the_batched_walks_give_a_known_evidence():
    target = Gaussian(5, 200)

    def lnlike(v):
        return float(target(np.atleast_2d(v))[0])

    def unit(u):
        return np.array(u)

    pool = BatchPool(target, lnlike)
    sampler = dynesty.NestedSampler(lnlike, unit, 5, nlive=200, bound="single", sample="rwalk", walks=40, pool=pool,
                                    queue_size=pool.size, rstate=np.random.default_rng(5))
    sampler.run_nested(dlogz=.05, print_progress=False)
    results = sampler.results
    assert abs(results.logz[-1] - target.lnz) < 5*results.logzerr[-1]
    assert np.mean(target.batches) > 100                                         # the likelihoods were computed in batches


def test_the_steps_adapt_within_a_batch():
    """
    dynesty corrects the size of the steps once per batch, by exp(1/ndim) at most. With hundreds of walks per batch that is too slow, and
    the walks got stuck in the worse solutions of a posterior that has several: a batch has to find the size on its own.
    """
    from types import SimpleNamespace
    ndim, size = 5, 200
    target = Gaussian(ndim, size)
    axes = np.linalg.cholesky(np.linalg.inv(target.inverse))*2
    start = .5 + .1*(axes @ np.random.default_rng(1).normal(size=(ndim, size))).T
    for scale in (1., 30.):                                                      # 30: hardly any step would be accepted
        items = [SimpleNamespace(u=u, loglstar=-4., axes=axes, scale=scale, rseed=3, kwargs={"walks": 60}) for u in start]
        blobs = [getattr(walk, "tuning_info", walk[4]) for walk in BatchPool(target, None)._walk(items)]
        assert .3 < blobs[0]["scale"] < 3
        assert .35 < blobs[0]["accept"]/(blobs[0]["accept"] + blobs[0]["reject"]) < .65
