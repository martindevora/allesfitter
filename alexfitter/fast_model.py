"""
The analytic transit model of the setting ``only_planets`` (setting ``only_planets``, see docs/AGENTS_USER.md).

``ellc`` models every kind of eclipsing system and costs microseconds per point whatever the system is. For a planet around a
spherical star it is not needed: the transit and the occultation of the planet are analytic, and ``batman`` computes them
hundreds of times faster. With ``only_planets,True`` the flux of ``flux_subfct_ellc`` comes from here instead of from
``ellc.fluxes``; everything else (baseline, errors, dilution, priors, samplers, outputs) is the same code.

What the model reproduces from ``ellc`` (each point has a test in tests/test_fast_model.py that compares the two):

* the primary transit with no, linear or quadratic limb darkening of the host;
* the occultation of the planet by the star, with the surface-brightness ratio ``sbratio``: a uniform disc whose flux relative
  to the star's is ``sbratio * rr**2``, as in ellc (the two fluxes add to 1 out of eclipse);
* eccentric orbits, given as ``f_c = sqrt(e) cos(w)`` and ``f_s = sqrt(e) sin(w)``, with ellc's convention for ``w``;
* the integration over the exposure time (``t_exp``, ``n_int``), with the trapezoid rule that ellc uses.

What it does not model (``check_only_planets`` refuses these settings when the fit starts): phase curves, flares, TTVs, stellar
shapes other than a sphere, limb-darkening laws other than none, linear and quadratic, limb darkening of the planet's disc, spots,
planetary heating, and the change of the orbit with time. For those keep ``only_planets,False``.

``batman`` is imported only when the setting is on, so that it stays an optional dependency (``pip install alexfitter[fast]``).
"""
from collections import OrderedDict

import numpy as np

#: how many sets of times are kept (the data of an instrument; the arrays of a plot are built again every time)
CACHE_SIZE = 8
_CACHE = OrderedDict()

#: batman's name for the limb-darkening laws that this model accepts, and the number of coefficients of each
LD_LAWS = {None: ('uniform', 0), 'lin': ('linear', 1), 'quad': ('quadratic', 2)}


def import_batman():
    try:
        import batman
    except ImportError as error:
        raise ImportError("only_planets,True needs the package batman: pip install batman-package (or pip install "
                          "alexfitter[fast])") from error
    return batman


def check_only_planets(settings, params):
    """
    Refuses, with every reason in one message, the settings and parameters of a fit that the analytic model cannot reproduce.
    Called once when the fit is set up; it never changes anything.
    """
    problems = []

    def need(condition, text):
        if not condition:
            problems.append(text)

    need(not settings['phase_curve'], "phase_curve is True")
    need(settings['N_flares'] == 0, "N_flares is %s (flares)" % settings['N_flares'])
    need(not settings['fit_ttvs'], "fit_ttvs is True")
    for inst in settings['inst_phot']:
        need(settings['host_shape_' + inst] == 'sphere', "host_shape_%s is %s" % (inst, settings['host_shape_' + inst]))
        need(settings['host_ld_law_' + inst] in LD_LAWS,
             "host_ld_law_%s is %s (only none, lin and quad)" % (inst, settings['host_ld_law_' + inst]))
        need(not params.get('host_spots_' + inst), "host_spots_%s is set" % inst)
        for key in ('didt_' + inst, 'domdt_' + inst):
            need(not params.get(key), "%s is not zero" % key)
        for companion in settings['companions_phot']:
            need(settings[companion + '_shape_' + inst] == 'sphere',
                 "%s_shape_%s is %s" % (companion, inst, settings[companion + '_shape_' + inst]))
            need(settings[companion + '_ld_law_' + inst] is None,
                 "%s_ld_law_%s is %s (the planet is a uniform disc)" % (companion, inst, settings[companion + '_ld_law_' + inst]))
            need(not params.get(companion + '_spots_' + inst), "%s_spots_%s is set" % (companion, inst))
            need(not params.get(companion + '_heat_' + inst), "%s_heat_%s is not zero" % (companion, inst))
    if problems:
        raise ValueError("only_planets,True cannot model this fit (" + "; ".join(problems) + "). Use only_planets,False, which "
                         "uses ellc, or change those settings.")
    import_batman()


class _Model:
    """The batman models of one set of times: built once, because building them is most of the cost of a call."""

    def __init__(self, xx, t_exp, n_int):
        batman = import_batman()
        self.xx = xx                                    # kept so that its id cannot be reused while this entry lives
        n = 1 if (t_exp is None or not n_int or int(n_int) <= 1) else int(n_int)
        self.n = n
        if n > 1:
            # ellc integrates the exposure with the trapezoid rule over n points, the ends included
            offsets = np.linspace(-0.5, 0.5, n)
            weights = np.ones(n)
            weights[[0, -1]] = 0.5
            self.weights = weights / weights.sum()
            self.times = (np.asarray(xx, dtype=float)[:, None] + offsets[None, :] * t_exp).ravel()
        else:
            self.weights = None
            self.times = np.ascontiguousarray(xx, dtype=float)
        self.primary_params = batman.TransitParams()
        self.secondary_params = batman.TransitParams()
        self.primary = None
        self.secondary = None
        self.ld_law = None

    def build(self, ld_law, secondary):
        batman = import_batman()
        if self.primary is None or self.ld_law != ld_law:
            p = self.primary_params
            p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w = 0., 1., 0.1, 10., 90., 0., 90.
            p.limb_dark, n_coefficients = LD_LAWS[ld_law][0], LD_LAWS[ld_law][1]
            p.u = [0.3] * n_coefficients
            self.primary = batman.TransitModel(p, self.times)
            self.ld_law = ld_law
        if secondary and self.secondary is None:
            p = self.secondary_params
            p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w, p.fp = 0., 1., 0.1, 10., 90., 0., 90., 1e-4
            p.t_secondary = 0.5
            p.u = []
            p.limb_dark = 'uniform'
            self.secondary = batman.TransitModel(p, self.times, transittype='secondary')

    def integrate(self, flux):
        if self.n == 1:
            return flux
        return flux.reshape(-1, self.n) @ self.weights


def _model_for(xx, t_exp, n_int):
    key = (id(xx), len(xx), t_exp, n_int)
    model = _CACHE.get(key)
    if model is None:
        model = _Model(xx, t_exp, n_int)
        _CACHE[key] = model
        while len(_CACHE) > CACHE_SIZE:
            _CACHE.popitem(last=False)
    else:
        _CACHE.move_to_end(key)
    return model


def planet_fluxes(params, inst, companion, xx, t_exp, n_int, settings):
    """
    The two fluxes that ``ellc.fluxes`` returns for a planet: ``model_flux1`` of the star (with its transit) and ``model_flux2`` of
    the planet (with its occultation), both relative to the star's and planet's light together, so that out of eclipse they add
    to 1. ``params`` have been through ``update_params``.
    """
    model = _model_for(xx, t_exp, n_int)
    rr = params[companion + '_rr']
    sbratio = params[companion + '_sbratio_' + inst]
    ld_law = settings['host_ld_law_' + inst]
    has_planet_light = sbratio is not None and sbratio > 0
    model.build(ld_law, has_planet_light)

    f_c, f_s = params[companion + '_f_c'], params[companion + '_f_s']
    ecc = float(f_c * f_c + f_s * f_s)
    omega = float(np.degrees(np.arctan2(f_s, f_c))) if ecc > 0 else 90.
    inv_radius_1 = 1. / params[companion + '_radius_1']                       # a / R_star

    p = model.primary_params
    p.t0, p.per, p.rp, p.a = float(params[companion + '_epoch']), float(params[companion + '_period']), float(rr), inv_radius_1
    p.inc, p.ecc, p.w = float(params[companion + '_incl']), ecc, omega
    ldc = params['host_ldc_' + inst]
    if ld_law is not None:
        p.u = [float(ldc)] if ld_law == 'lin' else [float(x) for x in ldc]
    transit = model.primary.light_curve(p)

    if not has_planet_light:
        return model.integrate(transit), np.zeros(len(xx))

    # the planet's light relative to the star's, out of eclipse: sbratio * rr^2 (ellc), and ellc's fluxes add to 1
    ratio = float(sbratio) * float(rr) ** 2
    q = model.secondary_params
    q.t0, q.per, q.rp, q.a, q.inc, q.ecc, q.w, q.fp = p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w, ratio
    q.t_secondary = float(model.primary.get_t_secondary(p))
    occultation = model.secondary.light_curve(q)                                # 1 + ratio * (visible part of the planet)
    flux1 = model.integrate(transit) / (1. + ratio)
    flux2 = model.integrate(occultation - 1.) / (1. + ratio)
    return flux1, flux2
