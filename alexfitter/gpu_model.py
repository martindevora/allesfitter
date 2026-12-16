"""
Nested sampling on a GPU: the setting ``gpu,True`` (see docs/AGENTS_USER.md).

A likelihood call of a planet fit is too short to be worth a trip to the GPU: what is fast there is to compute many at once. So this
module has two parts:

* ``BatchLikelihood``: the log-likelihood of many parameter vectors in one go. The transit is computed in single precision (its error
  is orders of magnitude below the noise of a point) and the Gaussian process and the sums in double precision.
* ``BatchPool``: the object that ``dynesty`` takes as its pool. Where a pool of processes walks one random walk per process, this one
  moves all of them a step at a time, so that each step is one batch. The proposals and the acceptance rule are dynesty's.

It is the same model as ``only_planets,True`` (fast_model.py) with the baselines in ``BASELINES``; ``check_gpu`` refuses the rest when
the fit starts. ``cupy`` is imported only when the setting is on (``pip install cupy-cuda12x`` or ``cupy-cuda13x``).
"""
import numpy as np
from scipy.special import ndtri
from scipy.stats import truncnorm

#: the parameters of celerite's kernels, as they are called in params.csv
GPS = {'sample_GP_real': ('real', ('lna', 'lnc')), 'sample_GP_complex': ('complex', ('lna', 'lnb', 'lnc', 'lnd')),
       'sample_GP_Matern32': ('matern32', ('lnsigma', 'lnrho')), 'sample_GP_SHO': ('sho', ('lnS0', 'lnQ', 'lnomega0'))}
#: the baselines that are a least-squares fit to the residuals of every model. hybrid_spline is here because the smoothing that
#: computer.py gives it (s = the sum of the weights, ~ the number of points, for residuals in relative flux) is met by the first
#: thing FITPACK tries, a cubic polynomial: see _fallback
POLYNOMIALS = dict([('hybrid_poly_%d' % order, order) for order in range(7)] + [('hybrid_spline', 3)])
BASELINES = ('none', 'sample_offset', 'sample_linear', 'hybrid_offset') + tuple(POLYNOMIALS) + tuple(GPS)
STELLAR_VARIABILITY = ('none', 'sample_linear') + tuple(GPS)

#: steps of each random walk if ``ns_walks`` is not given. dynesty's own default (20 + ndim, at least 25) gives the same evidence, but
#: with free eccentricity rsuma, f_c and f_s still moved between runs by a good part of their error; with 100 they did not
DEFAULT_WALKS = 100

_KERNELS = r'''
#define NODES 20
#define PI 3.141592653589793
static __constant__ const float SN[NODES] = {@SN@};
static __constant__ const float CW[NODES] = {@CW@};

// area of the star that the planet covers, weighted with the limb darkening, relative to the light of the star.
// Integral over r of I(r) * 2 r * (half angle of the arc of radius r under the planet); r = mid + half*sin(x) removes the
// square roots at both ends, so that a few Gauss-Legendre nodes are enough
__device__ inline float blocked(float z, float k, float u1, float u2) {
  if (z >= 1.f + k) return 0.f;
  if (z < 1e-6f) z = 1e-6f;
  float s = 0.f;
  if (k < 1.f + z) {
    float lo = fabsf(z - k), hi = fminf(z + k, 1.f), mid = .5f*(hi + lo), half = .5f*(hi - lo);
    for (int i = 0; i < NODES; i++) {
      float r = mid + half*SN[i];
      float c = (z*z + r*r - k*k)/(2.f*z*r);
      float m = 1.f - sqrtf(fmaxf(0.f, 1.f - r*r));
      s += CW[i]*half*(1.f - m*(u1 + u2*m))*2.f*r*acosf(fmaxf(-1.f, fminf(1.f, c)));
    }
  }
  if (z < k) {                                        // the planet covers the centre: the full discs inside r = k - z
    float q = fminf(k - z, 1.f), m2 = 1.f - q*q;
    s += (float)PI*((1.f - u1 - u2)*q*q + (u1 + 2.f*u2)*(2.f/3.f)*(1.f - m2*sqrtf(m2)) - .5f*u2*(1.f - m2*m2));
  }
  return s/((float)PI*(1.f - u1/3.f - u2/6.f));
}

// fraction of the planet's uniform disc (radius k) that the star (radius 1) hides
__device__ inline float hidden(float z, float k) {
  if (z >= 1.f + k) return 0.f;
  if (z <= 1.f - k) return 1.f;
  if (z <= k - 1.f) return 1.f/(k*k);
  float a = acosf(fmaxf(-1.f, fminf(1.f, (z*z + k*k - 1.f)/(2.f*z*k))));
  float b = acosf(fmaxf(-1.f, fminf(1.f, (z*z + 1.f - k*k)/(2.f*z))));
  float c = .5f*sqrtf(fmaxf(0.f, (1.f + k - z)*(z + k - 1.f)*(z + 1.f - k)*(z + k + 1.f)));
  return (k*k*a + b - c)/((float)PI*k*k);
}

// adds to depth[n*K + walker] the light that one planet takes. P: epoch, period, rr, a/R, incl, ecc, w, u1, u2, ratio, 1 - dilution
extern "C" __global__ void add_planet(const double* t, const double* P, float* depth, int N, int K, double t_exp, int n_int) {
  long id = (long)blockIdx.x*blockDim.x + threadIdx.x;
  if (id >= (long)N*K) return;
  const double* p = P + (id % K)*11;
  const double time = t[id/K];
  const float k = p[2], a = p[3], e = p[5], w = p[6], ratio = p[9];
  if (!(k > 0.f)) return;
  const float ci = cos(p[4]), f0 = (float)(PI/2) - w, ep = sqrtf(1.f + e), em = sqrtf(1.f - e);
  const float E0 = 2.f*atan2f(em*sinf(.5f*f0), ep*cosf(.5f*f0)), M0 = E0 - e*sinf(E0);
  float sum = 0.f;
  for (int j = 0; j < n_int; j++) {
    double ph = n_int > 1 ? (time + (-.5 + (double)j/(n_int - 1))*t_exp - p[0])/p[1] : (time - p[0])/p[1];
    ph -= floor(ph + .5);
    float M = (float)(ph*2.*PI) + M0;
    float E = M + e*sinf(M);
    if (e > 0.f) for (int i = 0; i < 10; i++) {
      float s, c; sincosf(E, &s, &c);
      float d = (E - e*s - M)/(1.f - e*c);
      E -= d;
      if (fabsf(d) < 1e-6f) break;
    }
    float f = 2.f*atan2f(ep*sinf(.5f*E), em*cosf(.5f*E)), s, c;
    sincosf(f + w, &s, &c);
    float z = a*(1.f - e*cosf(E))*sqrtf(c*c + s*s*ci*ci);
    float x = s > 0.f ? blocked(z, k, p[7], p[8]) : (ratio > 0.f ? ratio*hidden(z, k) : 0.f);
    sum += (n_int > 1 && (j == 0 || j == n_int - 1)) ? .5f*x : x;     // the trapezoid rule of ellc
  }
  if (n_int > 1) sum /= (n_int - 1);
  depth[id] += sum/(1.f + ratio)*(float)p[10];
}

// independent errors. Q: error scale, offset, slope
extern "C" __global__ void white(const double* x, const double* y, const double* scale, const double* Q, const float* depth,
                                 double* out, int N, int K) {
  int b = blockIdx.x*blockDim.x + threadIdx.x;
  if (b >= K) return;
  const double* q = Q + b*3;
  double chi = 0.;
  for (int n = 0; n < N; n++) {
    double r = (y[n] - 1. + (double)depth[(long)n*K + b] - q[1] - q[2]*x[n])/(q[0]*scale[n]);
    chi += r*r;
  }
  out[b] = -.5*chi - N*log(q[0]);
}

// exp(-h), h >= 0
__device__ inline double decay(double h) {
  return h < .03 ? 1. - h*(1. - h/2.*(1. - h/3.*(1. - h/4.*(1. - h/5.*(1. - h/6.*(1. - h/7.)))))) : exp(-h);
}

// celerite's likelihood (Foreman-Mackey et al. 2017) of a kernel of rank 2: one complex term (a, b, c, d), or two real ones
// (a, c) and (b, d). T: mean, kind (0 complex, 1 real), a, b, c, d. E: squared error scale of each instrument; which: the
// instrument of each point. With shared, C and S have cos(d t) and sin(d t), which are then the same for every walker
extern "C" __global__ void celerite(const double* t, const double* y, const double* scale, const int* which, const double* C,
                                    const double* S, const double* T, const double* E, const float* depth, double* out, int N, int K,
                                    int I, int shared) {
  int w = blockIdx.x*blockDim.x + threadIdx.x;
  if (w >= K) return;
  const double *p = T + w*6, *e2 = E + w*I;
  const bool real = p[1] > .5;
  const double mean = p[0], a = p[2], b = p[3], c = p[4], d = p[5], diag = real ? a + b : a;
  double S00 = 0., S01 = 0., S11 = 0., W0 = 0., W1 = 0., D = 0., g0 = 0., g1 = 0., z = 0., chi = 0., lndet = 0., det = 1.;
  double cs = 1., sn = 1., U0 = a, U1 = b;
  for (int n = 0; n < N; n++) {
    if (!real) {
      if (shared) { cs = C[n]; sn = S[n]; } else sincos(d*(t[n] - t[0]), &sn, &cs);
      U0 = a*cs + b*sn; U1 = a*sn - b*cs;
    }
    if (n) {
      const double dt = t[n] - t[n - 1], f0 = decay(c*dt), f1 = real ? decay(d*dt) : f0, d0 = D*W0, d1 = D*W1;
      S00 = f0*f0*(S00 + d0*W0); S01 = f0*f1*(S01 + d0*W1); S11 = f1*f1*(S11 + d1*W1);
      g0 = f0*(g0 + W0*z); g1 = f1*(g1 + W1*z);
    }
    const double k0 = U0*S00 + U1*S01, k1 = U0*S01 + U1*S11;
    D = e2[which[n]]*scale[n]*scale[n] + diag - (k0*U0 + k1*U1);
    if (!(D > 0.)) { out[w] = log(0.); return; }
    const double inv = 1./D;
    W0 = (cs - k0)*inv; W1 = (sn - k1)*inv;
    z = y[n] - 1. + (double)depth[(long)n*K + w] - mean - (U0*g0 + U1*g1);
    chi += z*z*inv;
    det *= D;                                         // the logarithm is slow: one every few points, before det can underflow
    if ((n & 7) == 7) { lndet += log(det); det = 1.; }
  }
  out[w] = -.5*(chi + lndet + log(det));
}
'''


def import_cupy():
    try:
        import cupy
        cupy.cuda.runtime.getDeviceCount()
    except ImportError as error:
        raise ImportError("gpu,True needs the package cupy for the CUDA of this machine: pip install cupy-cuda12x[ctk] or "
                          "cupy-cuda13x[ctk]") from error
    except Exception as error:
        raise RuntimeError("gpu,True needs an NVIDIA GPU, and cupy cannot use one here (%s). Use gpu,False." % error) from error
    return cupy


def check_gpu(settings):
    """Refuses, with every reason in one message, the settings of a fit that the GPU cannot compute. It never changes anything."""
    problems = []
    if not settings['only_planets']:
        problems.append("only_planets is False (the GPU has the analytic transit model, not ellc)")
    if settings['ns_sample'] != 'rwalk':
        problems.append("ns_sample is %s (only rwalk)" % settings['ns_sample'])
    if settings['inst_rv'] or settings['inst_rv2']:
        problems.append("there are radial velocities")
    stellar = settings['stellar_var_flux']
    if stellar not in STELLAR_VARIABILITY:
        problems.append("stellar_var_flux is %s (only %s)" % (stellar, ', '.join(STELLAR_VARIABILITY)))
    if stellar == 'sample_linear' and len(settings['inst_phot']) > 1:
        problems.append("stellar_var_flux is sample_linear with several instruments")
    if stellar in GPS and any(settings['baseline_flux_' + inst] in GPS for inst in settings['inst_phot']):
        problems.append("stellar_var_flux and a baseline are both Gaussian processes")
    for inst in settings['inst_phot']:
        if settings['baseline_flux_' + inst] not in BASELINES:
            problems.append("baseline_flux_%s is %s (only %s)" % (inst, settings['baseline_flux_' + inst], ', '.join(BASELINES)))
    if problems:
        raise ValueError("gpu,True cannot compute this fit (" + "; ".join(problems) + "). Use gpu,False, or change those settings.")


class BatchLikelihood:
    """``ns_lnlike`` and ``ns_prior_transform`` of a ``config.BASEMENT`` for an array of parameter vectors, at most ``size`` per batch."""

    def __init__(self, basement, size):
        check_gpu(basement.settings)
        cp = self.cp = import_cupy()
        self.basement, self.size = basement, int(size)
        self.settings = basement.settings
        x, w = np.polynomial.legendre.leggauss(20)
        source = _KERNELS
        for name, values in (('@SN@', np.sin(x*np.pi/2)), ('@CW@', np.cos(x*np.pi/2)*w*np.pi/2)):
            source = source.replace(name, ','.join('%.10ef' % value for value in values))
        module = cp.RawModule(code=source)
        self.add_planet, self.white, self.celerite = [module.get_function(n) for n in ('add_planet', 'white', 'celerite')]
        self.index = {key: i for i, key in enumerate(basement.fitkeys)}
        self.coupled = {key: other for key, other in zip(basement.allkeys, basement.coupled_with)
                        if isinstance(other, str) and len(other) > 0}
        self.stellar = self.settings['stellar_var_flux']
        everything = basement.data['inst_phot']
        self.data = {}
        for inst in self.settings['inst_phot']:
            data = basement.data[inst]
            t = np.asarray(data['time'], dtype=float)
            scale = np.broadcast_to(np.asarray(data['err_scales_flux'], dtype=float), t.shape).copy()
            against = t
            if self.settings['baseline_flux_' + inst + '_against'] == 'custom_series':
                against = np.asarray(data['custom_series'], dtype=float)
            self.data[inst] = self._upload(t, data['flux'], scale, np.zeros(len(t)))
            self.data[inst].update(x=cp.asarray((against - against[0])/(against[-1] - against[0])), lnscale=np.log(scale).sum(),
                                   depth=cp.empty(len(t)*self.size, dtype='f4'))
            self.data[inst].update(self._least_squares(self.settings['baseline_flux_' + inst], against, scale))
            if self.stellar == 'sample_linear':
                first, last = everything['time'][0], everything['time'][-1]
                self.data[inst]['stellar_x'] = cp.asarray((t - first)/(last - first))[:, None]
        if self.stellar in GPS:                                            # one process for all the instruments, in order of time
            order, instruments = everything['ind_sort'], self.settings['inst_phot']
            scale = np.concatenate([cp.asnumpy(self.data[inst]['scale']) for inst in instruments])[order]
            which = np.concatenate([np.full(self.data[inst]['n'], i) for i, inst in enumerate(instruments)])[order]
            self.joint = self._upload(np.asarray(everything['time'], dtype=float), np.ones(len(order)), scale, which)
            self.joint['order'] = cp.asarray(order)

    def _upload(self, t, y, scale, which):
        cp, arrays = self.cp, dict(t=t, y=y, scale=scale, cos=np.cos(.01*(t - t[0])), sin=np.sin(.01*(t - t[0])))
        data = {key: cp.asarray(np.asarray(value, dtype=float)) for key, value in arrays.items()}
        data.update(n=len(t), constant=-.5*len(t)*np.log(2*np.pi), which=cp.asarray(which.astype('i4')))
        return data

    def _least_squares(self, baseline, against, scale):
        """The baselines of the residuals r are ``synthesis @ (analysis @ r)``: both matrices are the same for every walker."""
        if baseline == 'hybrid_offset':                                    # np.average with the weights of computer.py (1 / error)
            analysis, synthesis = (1/scale/np.sum(1/scale))[None, :], np.ones((len(scale), 1))
        elif baseline in POLYNOMIALS:
            x = 2*(against - against.min())/(against.max() - against.min()) - 1
            q, _ = np.linalg.qr(np.polynomial.legendre.legvander(x, POLYNOMIALS[baseline])/scale[:, None])
            analysis, synthesis = (q/scale[:, None]).T, q*scale[:, None]
        else:
            return {}
        return dict(analysis=self.cp.asarray(np.ascontiguousarray(analysis)), synthesis=self.cp.asarray(np.ascontiguousarray(synthesis)))

    def prior_transform(self, u):
        theta = np.empty_like(u)
        for i, bound in enumerate(self.basement.bounds):
            if bound[0] == 'uniform':
                theta[:, i] = u[:, i]*(bound[2] - bound[1]) + bound[1]
            elif bound[0] == 'normal':
                theta[:, i] = bound[1] + bound[2]*ndtri(u[:, i])
            elif bound[0] == 'trunc_normal':
                low, high, mean, std = bound[1:5]
                theta[:, i] = truncnorm.isf(u[:, i], (low - mean)/std, (high - mean)/std, loc=mean, scale=std)
            else:
                raise ValueError('Bounds have to be "uniform", "normal" and "trunc_normal". Input was "%s".' % bound[0])
        return theta

    def __call__(self, theta):
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        return np.concatenate([self._batch(theta[i:i + self.size]) for i in range(0, len(theta), self.size)])

    def _batch(self, theta):
        cp, settings, n = self.cp, self.settings, len(theta)

        def get(key, default=0.):
            key = self.coupled.get(key, key)
            if key in self.index:
                return theta[:, self.index[key]]
            value = self.basement.params.get(key)
            return np.full(n, default if value is None else float(value))

        lnprior, orbits = np.zeros(n), {}
        density = self.basement.external_priors.get('host_density') if settings['use_host_density_prior'] is True else None
        with np.errstate(all='ignore'):
            for companion in settings['companions_all']:
                rr, rsuma, f_c, f_s = [get(companion + '_' + key) for key in ('rr', 'rsuma', 'f_c', 'f_s')]
                radius_1, ecc, period = rsuma/(1 + rr), f_c**2 + f_s**2, get(companion + '_period')
                lnprior[~((ecc < 1) & (ecc < 1 - rsuma))] = -np.inf
                if settings['use_tidal_eccentricity_prior'] is True:
                    lnprior[~(ecc < 1 - 3*radius_1)] = -np.inf
                if density is not None and companion in settings['companions_phot']:
                    from .observables import calc_rho_host
                    rho, used = calc_rho_host(P=period, radius_1=radius_1, rr=rr, rho_comp=0.), (rr > 0) & (rr**3 < .01)
                    if density[0] == 'uniform':
                        lnprior[used & ~((density[1] <= rho) & (rho <= density[2]))] = -np.inf
                    else:
                        ln = -.5*((rho - density[1])/density[2])**2 - np.log(np.sqrt(2*np.pi)*density[2])
                        lnprior += np.where(used, ln, 0.)
                orbits[companion] = [get(companion + '_epoch'), period, rr, 1/radius_1, np.arccos(get(companion + '_cosi')), ecc,
                                     np.where(ecc > 0, np.arctan2(f_s, f_c), np.pi/2)]
            for inst in settings['inst_all']:
                lnprior[get('dil_' + inst) > .999] = -np.inf

        good = np.isfinite(lnprior)
        result = np.full(n, -np.inf)
        if not good.any():
            return result
        m = int(good.sum())
        total, rough, errors, residuals = cp.zeros(m), cp.zeros(m, dtype=bool), [], []
        threads = lambda number, block: (((number + block - 1)//block,), (block,))
        for inst in settings['inst_phot']:
            data, N = self.data[inst], self.data[inst]['n']
            depth = data['depth'][:N*m]
            depth.fill(0)
            u1, u2 = self._limb_darkening(get, inst, n)
            t_exp, n_int = settings['t_exp_' + inst], settings['t_exp_n_int_' + inst]
            n_int = 1 if t_exp is None or not n_int or int(n_int) <= 1 else int(n_int)
            for companion in settings['companions_phot']:
                ratio = np.maximum(get(companion + '_sbratio_' + inst), 0)*orbits[companion][2]**2
                P = np.stack(orbits[companion] + [u1, u2, ratio, 1 - get('dil_' + inst)], axis=1)[good]
                self.add_planet(*threads(N*m, 256), (data['t'], cp.asarray(P), depth, np.int32(N), np.int32(m),
                                                     np.float64(t_exp or 0.), np.int32(n_int)))
            baseline, zero = settings['baseline_flux_' + inst], np.zeros(n)
            error = np.exp(get('ln_err_flux_' + inst))
            offset = get('baseline_offset_flux_' + inst) if baseline in ('sample_offset', 'sample_linear') else zero
            slope = get('baseline_slope_flux_' + inst) if baseline == 'sample_linear' else zero
            y = data['y']
            if 'analysis' in data or self.stellar != 'none':
                # what is left after the model and the baseline, instead of the light that the planets take: the kernels add it to y - 1
                r = (y - 1)[:, None] + depth.reshape(N, m)
                if 'analysis' in data:
                    r -= data['synthesis'] @ (data['analysis'] @ r)
                    if baseline == 'hybrid_spline':
                        weights = data['scale'].mean()/data['scale']       # FITPACK takes the polynomial if this sum is below s
                        rough |= ((r*weights[:, None])**2).sum(axis=0) > weights.sum()
                r -= cp.asarray(offset[good]) + cp.asarray(slope[good])*data['x'][:, None]
                offset = slope = zero
                if self.stellar == 'sample_linear':
                    r -= cp.asarray(get('stellar_var_offset_flux')[good]) + cp.asarray(get('stellar_var_slope_flux')[good])*data['stellar_x']
                depth, y = r.astype('f4').ravel(), cp.ones(N)
            errors.append(error)
            if self.stellar in GPS:
                residuals.append(depth.reshape(N, m))
            elif baseline in GPS:
                total += self._gaussian_process(data, y, depth, baseline, 'baseline_gp', '_flux_' + inst, [error], get, good)
            else:
                Q, out = cp.asarray(np.stack([error, offset, slope], axis=1)[good]), cp.empty(m)
                self.white(*threads(m, 64), (data['x'], y, data['scale'], Q, depth, out, np.int32(N), np.int32(m)))
                total += out + data['constant'] - data['lnscale']
        if self.stellar in GPS:
            depth = cp.ascontiguousarray(cp.concatenate(residuals)[self.joint['order']]).ravel()
            total += self._gaussian_process(self.joint, self.joint['y'], depth, self.stellar, 'stellar_var_gp', '_flux', errors, get, good)
        values = cp.asnumpy(total) + lnprior[good]
        result[good] = np.where(np.isfinite(values), values, -np.inf)
        return self._fallback(theta, result, np.flatnonzero(good)[cp.asnumpy(rough)])

    @staticmethod
    def _fallback(theta, result, rows):
        """hybrid_spline is a cubic polynomial unless its residuals are larger than its smoothing: those vectors go to the CPU."""
        if len(rows):
            from .nested_sampling import ns_lnlike
            result[rows] = [ns_lnlike(theta[row]) for row in rows]
        return result

    def _gaussian_process(self, data, y, depth, name, prefix, suffix, errors, get, good):
        cp, (short, keys), m = self.cp, GPS[name], int(good.sum())
        p = [get(prefix + '_' + short + '_' + key + suffix) for key in keys]
        kind, zero = np.zeros(len(good)), np.zeros(len(good))
        with np.errstate(all='ignore'):
            if short == 'matern32':
                c = np.sqrt(3)*np.exp(-p[1])
                terms = [np.exp(2*p[0]), np.exp(2*p[0])*c/.01, c, np.full(len(good), .01)]
            elif short == 'complex':
                terms = [np.exp(x) for x in p]
            elif short == 'real':
                kind, terms = kind + 1, [np.exp(p[0]), zero, np.exp(p[1]), zero]
            else:
                power, quality, w0 = [np.exp(x) for x in p]                # celerite's SHOTerm: two real terms if it is overdamped
                f, over, a = np.sqrt(np.abs(4*quality**2 - 1)), quality < .5, power*w0*quality
                kind = over.astype(float)
                terms = [np.where(over, .5*a*(1 + 1/f), a), np.where(over, .5*a*(1 - 1/f), a/f),
                         np.where(over, .5*w0/quality*(1 - f), .5*w0/quality), np.where(over, .5*w0/quality*(1 + f), .5*w0/quality*f)]
        T = cp.asarray(np.stack([get(prefix + '_offset' + suffix), kind] + terms, axis=1)[good])
        E, out = cp.asarray(np.stack(errors, axis=1)[good]**2), cp.empty(m)
        cos, sin = (data['cos'], data['sin']) if short == 'matern32' else (cp.zeros(0), cp.zeros(0))
        self.celerite((((m + 63)//64,)), (64,), (data['t'], y, data['scale'], data['which'], cos, sin, T, E, depth, out,
                                                 np.int32(data['n']), np.int32(m), np.int32(len(errors)), np.int32(short == 'matern32')))
        return out + data['constant']

    def _limb_darkening(self, get, inst, n):
        law, names = self.settings['host_ld_law_' + inst], 'host_ldc_%s%d_' + inst
        space = self.settings['host_ld_space_' + inst]
        if law is None:
            return np.zeros(n), np.zeros(n)
        first = get(names % (space, 1))
        if law == 'lin':
            return first, np.zeros(n)
        second = get(names % (space, 2))
        return (first, second) if space == 'u' else (2*np.sqrt(first)*second, np.sqrt(first)*(1 - 2*second))

    def compare(self, lnlike, number=32, seed=0):
        """Stops the fit if the GPU does not give the log-likelihood of ``lnlike`` (the CPU's) on vectors drawn from the prior."""
        u = np.random.default_rng(seed).random((self.size, len(self.basement.bounds)))
        theta = self.prior_transform(u)
        gpu = self(theta)                                                  # a full batch, as in the fit
        theta, gpu = theta[:number], gpu[:number]
        cpu = np.array([lnlike(row) for row in theta])
        both = np.isfinite(cpu) & np.isfinite(gpu)
        if (np.isfinite(cpu) != np.isfinite(gpu)).any() or (np.abs(cpu - gpu)[both] > .05 + 1e-4*np.abs(cpu[both])).any():
            raise RuntimeError("The GPU does not reproduce the log-likelihood of the CPU for this fit. Use gpu,False, and please report it "
                               "(CPU: %s; GPU: %s)." % (cpu, gpu))


class BatchPool:
    """What ``dynesty`` takes as ``pool``, with ``queue_size=pool.size``: every ``map`` that computes likelihoods is done in batches."""

    def __init__(self, batch, lnlike):
        import dynesty
        self.version = int(dynesty.__version__.split('.')[0])
        if self.version not in (2, 3):
            raise ImportError("gpu,True works with dynesty 2 and 3, and this is %s" % dynesty.__version__)
        self.batch, self.size, self.lnlike = batch, batch.size, lnlike

    def map(self, function, items):
        items = list(items)
        inner = getattr(function, 'func', function)                        # dynesty wraps the user's functions
        if not items:
            return []
        if inner is self.lnlike:
            return [float(x) for x in self.batch(np.array(items))]
        name = getattr(inner, '__qualname__', '')
        if name in ('sample_rwalk', 'RWalkSampler.sample'):                # dynesty 2, dynesty 3
            return self._walk(items)
        if name == 'sample_unif':
            u = np.array([item.u for item in items])
            v = self.batch.prior_transform(u)
            return [self._point(u[i], v[i], value, 1, None) for i, value in enumerate(self.batch(v))]
        if name == 'UnitCubeSampler.sample':
            return self._cube(items)
        return [function(item) for item in items]

    def _point(self, u, v, lnl, calls, tuning):
        """A new point, as each version of dynesty wants it."""
        from dynesty.utils import LoglOutput
        lnl = LoglOutput(float(lnl), False)
        if self.version == 2:
            return u, v, lnl, calls, tuning
        from dynesty.internal_samplers import SamplerReturn
        stats = dict(n_proposals=calls) if tuning is None else dict(n_accept=tuning['accept'], n_reject=tuning['reject'])
        return SamplerReturn(u=u, v=v, logl=lnl, ncalls=calls, evaluation_history=[], tuning_info=tuning, proposal_stats=stats)

    def _cube(self, items):
        """dynesty 3 draws from the whole prior, for every item, until the point is above the limit."""
        n, random = len(items), np.random.default_rng(items[0].rseed)
        limit = np.array([float(item.loglstar) for item in items])
        u, lnl, calls, left = np.empty((n, items[0].kwargs['ndim'])), np.empty(n), np.zeros(n, dtype=int), np.arange(n)
        while len(left):
            u[left] = random.random((len(left), u.shape[1]))
            lnl[left] = self.batch(self.batch.prior_transform(u[left]))
            calls[left] += 1
            left = left[~(lnl[left] > limit[left])]
        v = self.batch.prior_transform(u)
        return [self._point(u[i], v[i], lnl[i], int(calls[i]), None) for i in range(n)]

    def _walk(self, items):
        """dynesty's generic_random_walk (without periodic or reflective parameters) for all the walks at the same time.

        dynesty corrects the size of the steps once each time that its queue is empty, by a factor of at most exp(1/ndim): enough with
        one walk per core, but with hundreds the likelihood contour shrinks as fast as that between two corrections, and the walks end
        up stuck with steps that are too long. So the size is corrected here after every step of the first half of the walks, with
        dynesty's rule and the acceptance of all of them, and it is fixed in the second half.
        """
        n, options = len(items), items[0].kwargs
        u = np.array([item.u for item in items], dtype=float)
        ndim, walks = u.shape[1], options.get('walks', 25)
        limit, scale = np.array([float(item.loglstar) for item in items]), np.array([item.scale for item in items])
        axes = np.array([item.axes for item in items])
        random = np.random.default_rng(items[0].rseed)
        lnl, accepted = np.full(n, np.nan), np.zeros(n, dtype=int)
        target, factor, tuning, tuned = options.get('facc', .5), 1., walks//2, 0
        for number in range(walks):
            step = random.normal(size=(n, ndim))                           # uniform in the unit ball
            step *= (random.random(n)**(1/ndim)/np.linalg.norm(step, axis=1))[:, None]
            proposal = u + factor*scale[:, None]*np.einsum('nij,nj->ni', axes, step)
            inside = np.flatnonzero(((proposal > 0) & (proposal < 1)).all(axis=1))
            moved = inside[:0]
            if len(inside):
                value = self.batch(self.batch.prior_transform(proposal[inside]))
                better = value > limit[inside]
                moved = inside[better]
                u[moved], lnl[moved] = proposal[moved], value[better]
                accepted[moved] += 1
            if number < tuning:
                factor *= np.exp((len(moved)/n - target)/ndim/target)
                tuned += len(moved)
        still = np.flatnonzero(accepted == 0)
        v = self.batch.prior_transform(u)
        if len(still):
            lnl[still] = self.batch(v[still])
        # dynesty goes on from this size, with the acceptance that it had in the second half (the mean of the walks: it adds them up)
        accept = (accepted.sum() - tuned)/n
        blob = {'accept': accept, 'reject': walks - tuning - accept, 'scale': float(np.mean(scale))*factor}
        return [self._point(u[i], v[i], lnl[i], walks, dict(blob)) for i in range(n)]
