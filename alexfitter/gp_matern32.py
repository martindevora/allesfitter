"""
The Matern-3/2 process of celerite (``celerite.terms.Matern32Term``) as a state-space model, for the estimation of the noise.

celerite's kernel ``a exp(-c t) (cos(d t) + c/d sin(d t))``, with ``d = eps = 0.01``, is the one of a process whose state is its value and
its slope. Written like that it is a Kalman filter with two numbers of state, and it allows two things that celerite does not do:

* ``predict``: the curve **and its variance** in a time proportional to the number of points. ``celerite.GP.predict(return_var=True)``
  solves one system per point: minutes for tens of thousands of points.
* ``BatchLikelihood``: the likelihood on a GPU. A filter goes from one point to the next, which is slow on a GPU. Here the light curve is
  cut in blocks that are filtered at the same time, each as a function of the unknown state at its start, and then they are joined. It is
  not an approximation: the result is celerite's log-likelihood.
"""
import math

import numpy as np

EPS = .01

_KERNELS = r'''
// exp(-h), h >= 0
__device__ inline double decay(double h) {
  return h < .03 ? 1. - h*(1. - h/2.*(1. - h/3.*(1. - h/4.*(1. - h/5.*(1. - h/6.*(1. - h/7.)))))) : exp(-h);
}

// The filter of one block for one set of parameters, with the state before its first point as an unknown x: the state after its last point
// is normal (mean A x + b, covariance C) and the log-likelihood of its points is -cc/2 + e.x - x.J.x/2.
// step: for each point, dt, cos(d dt), sin(d dt)/d, 1 - sin(2 d dt)/(2 d dt), 1 - (sin(d dt)/(d dt))^2. T: a, c, squared error scale
extern "C" __global__ void filter(const double* step, const double* y, const double* scale2, const double* T, double* out, int N, int K,
                                  int B, double d) {
  int id = blockIdx.x*blockDim.x + threadIdx.x;
  if (id >= K*B) return;
  const int block = id % B;
  const double *p = T + (id/B)*3, a = p[0], c = p[1], w2 = c*c + d*d;
  const int first = (int)((long)N*block/B), last = (int)((long)N*(block + 1)/B);
  double A00 = 1., A01 = 0., A10 = 0., A11 = 1., b0 = 0., b1 = 0., C00 = 0., C01 = 0., C11 = 0.;
  double e0 = 0., e1 = 0., J00 = 0., J01 = 0., J11 = 0., cc = 0., det = 1.;
  for (int n = first; n < last; n++) {
    const double *q = step + 5*(long)n, h = c*q[0], cs = c*q[2], f = decay(h), E = f*f;
    const double F00 = f*(q[1] + cs), F01 = f*q[2], F10 = -w2*F01, F11 = f*(q[1] - cs);
    // the variance that the process gains in dt; the first one would be lost in the rounding if it were written as a difference
    const double g = 2.*h;
    const double Q00 = a*((g < .1 ? E*g*g*g/6.*(1. + g/4.*(1. + g/5.*(1. + g/6.*(1. + g/7.*(1. + g/8.*(1. + g/9.))))))
                                  : 1. - E*(1. + g + .5*g*g)) + E*(g*q[3] + .5*g*g*q[4]));
    const double Q01 = 2.*a*E*w2*c*q[2]*q[2], Q11 = a*w2*(1. - E*(1. - 2.*cs*q[1] + 2.*cs*cs));
    double x = F00*b0 + F01*b1; b1 = F10*b0 + F11*b1; b0 = x;
    x = F00*A00 + F01*A10; A10 = F10*A00 + F11*A10; A00 = x;
    x = F00*A01 + F01*A11; A11 = F10*A01 + F11*A11; A01 = x;
    const double G00 = F00*C00 + F01*C01, G01 = F00*C01 + F01*C11, G10 = F10*C00 + F11*C01, G11 = F10*C01 + F11*C11;
    C00 = G00*F00 + G01*F01 + Q00; C01 = G00*F10 + G01*F11 + Q01; C11 = G10*F10 + G11*F11 + Q11;
    const double R = p[2]*scale2[n], inv = 1./(C00 + R), v = y[n] - b0, k0 = C00*inv, k1 = C01*inv, a0 = A00, a1 = A01;
    J00 += a0*a0*inv; J01 += a0*a1*inv; J11 += a1*a1*inv; e0 += a0*v*inv; e1 += a1*v*inv;
    cc += v*v*inv; det *= inv;
    if (((n - first) & 7) == 7) { cc -= log(det); det = 1.; }              // the logarithm is slow
    b0 += k0*v; b1 += k1*v; A00 -= k0*a0; A01 -= k0*a1; A10 -= k1*a0; A11 -= k1*a1;
    C11 -= k1*C01; C00 = k0*R; C01 = k1*R;
  }
  double* o = out + 15*(long)id;
  o[0] = A00; o[1] = A01; o[2] = A10; o[3] = A11; o[4] = b0; o[5] = b1; o[6] = C00; o[7] = C01; o[8] = C11;
  o[9] = e0; o[10] = e1; o[11] = J00; o[12] = J01; o[13] = J11; o[14] = cc - log(det);
}

// joins the blocks: integrates over the state between each one and the next. The state starts with the variance of the process
extern "C" __global__ void join(const double* blocks, const double* T, double* out, int K, int B, double d) {
  int id = blockIdx.x*blockDim.x + threadIdx.x;
  if (id >= K) return;
  const double *p = T + id*3;
  double m0 = 0., m1 = 0., P00 = p[0], P01 = 0., P11 = p[0]*(p[1]*p[1] + d*d), sum = 0.;
  for (int n = 0; n < B; n++) {
    const double *o = blocks + 15*((long)id*B + n), J00 = o[11], J01 = o[12], J11 = o[13];
    const double r0 = o[9] - J00*m0 - J01*m1, r1 = o[10] - J01*m0 - J11*m1;
    // the covariance once the block is known: (1 + P J)^-1 P
    const double M00 = 1. + P00*J00 + P01*J01, M01 = P00*J01 + P01*J11, M10 = P01*J00 + P11*J01, M11 = 1. + P01*J01 + P11*J11;
    const double det = M00*M11 - M01*M10;
    const double S00 = (M11*P00 - M01*P01)/det, S01 = (M11*P01 - M01*P11)/det, S11 = (M00*P11 - M10*P01)/det;
    sum += -.5*(o[14] + log(det)) + o[9]*m0 + o[10]*m1 - .5*(J00*m0*m0 + 2.*J01*m0*m1 + J11*m1*m1)
         + .5*(S00*r0*r0 + 2.*S01*r0*r1 + S11*r1*r1);
    m0 += S00*r0 + S01*r1; m1 += S01*r0 + S11*r1;
    const double x = o[0]*m0 + o[1]*m1 + o[4]; m1 = o[2]*m0 + o[3]*m1 + o[5]; m0 = x;
    const double G00 = o[0]*S00 + o[1]*S01, G01 = o[0]*S01 + o[1]*S11, G10 = o[2]*S00 + o[3]*S01, G11 = o[2]*S01 + o[3]*S11;
    P00 = G00*o[0] + G01*o[1] + o[6]; P01 = G00*o[2] + G01*o[3] + o[7]; P11 = G10*o[2] + G11*o[3] + o[8];
  }
  out[id] = sum;
}
'''


def _steps(t):
    dt = np.diff(t, prepend=t[0])
    x = EPS*dt
    small = x < .05
    z = np.where(small, 1., x)
    one = np.where(small, 2/3*x**2*(1 - x**2/5*(1 - 2*x**2/21)), 1 - np.sin(2*z)/(2*z))
    two = np.where(small, x**2/3*(1 - 2*x**2/15*(1 - x**2/14)), 1 - (np.sin(z)/z)**2)
    return np.stack([dt, np.cos(x), np.sin(x)/EPS, one, two], axis=1)


class BatchLikelihood:
    """celerite's log-likelihood of ``y`` (zero mean) for many rows (log_sigma, log_rho, log_error) at once, on the GPU. The errors are
    ``exp(log_error)*scale``."""

    def __init__(self, t, y, scale, blocks=128):
        from .gpu_model import import_cupy
        cp = self.cp = import_cupy()
        t, y, scale = [np.asarray(x, dtype=float) for x in (t, y, scale)]
        if (np.diff(t) < 0).any():
            raise ValueError("The times have to be in order.")
        self.n, self.blocks = len(t), max(1, min(blocks, len(t)//8))
        module = cp.RawModule(code=_KERNELS)
        self.filter, self.join = module.get_function('filter'), module.get_function('join')
        self.data = [cp.asarray(x) for x in (np.ascontiguousarray(_steps(t)), y, scale**2)]

    def __call__(self, theta):
        cp, theta, k, b = self.cp, np.atleast_2d(theta), len(np.atleast_2d(theta)), self.blocks
        T = cp.asarray(np.stack([np.exp(2*theta[:, 0]), np.sqrt(3)*np.exp(-theta[:, 1]), np.exp(2*theta[:, 2])], axis=1))
        blocks, out = cp.empty(k*b*15), cp.empty(k)
        self.filter(((k*b + 127)//128,), (128,), (*self.data, T, blocks, np.int32(self.n), np.int32(k), np.int32(b), np.float64(EPS)))
        self.join(((k + 63)//64,), (64,), (blocks, T, out, np.int32(k), np.int32(b), np.float64(EPS)))
        return cp.asnumpy(out) - .5*self.n*np.log(2*np.pi)


def predict(t, y, yerr, x, log_sigma, log_rho):
    """Mean and variance at ``x`` of the process (zero mean) given ``y`` at ``t``: ``celerite.GP.predict(y, x, return_var=True)``, with
    a Kalman filter over all the times and the smoother that comes back."""
    t, y, x = [np.asarray(v, dtype=float) for v in (t, y, x)]
    yerr = np.broadcast_to(np.asarray(yerr, dtype=float), t.shape)
    times = np.unique(np.concatenate([t, x]))
    # points at the same time are one point with their weighted mean
    where, weight, value = np.searchsorted(times, t), np.zeros(len(times)), np.zeros(len(times))
    np.add.at(weight, where, 1/yerr**2)
    np.add.at(value, where, y/yerr**2)
    a, c = math.exp(2*log_sigma), math.sqrt(3)*math.exp(-log_rho)
    w2 = c*c + EPS**2
    dt, cos, sin, one, two = _steps(times).T
    h, g, f, E = c*dt, 2*c*dt, np.exp(-c*dt), np.exp(-2*c*dt)
    series = E*g**3/6*(1 + g/4*(1 + g/5*(1 + g/6*(1 + g/7*(1 + g/8*(1 + g/9))))))
    Q00 = a*(np.where(g < .1, series, 1 - E*(1 + g + .5*g*g)) + E*(g*one + .5*g*g*two))
    Q01, Q11 = 2*a*E*w2*c*sin**2, a*w2*(1 - E*(1 - 2*c*sin*cos + 2*(c*sin)**2))
    columns = [v.tolist() for v in (f*(cos + c*sin), f*sin, -w2*f*sin, f*(cos - c*sin), Q00, Q01, Q11, weight, value)]
    # information form of the smoother (Bryson-Frazier): no covariance has to be inverted
    m0, m1, P00, P01, P11 = 0., 0., a, 0., a*w2
    kept = []
    for F00, F01, F10, F11, q00, q01, q11, w, wy in zip(*columns):
        m0, m1 = F00*m0 + F01*m1, F10*m0 + F11*m1
        G00, G01, G10, G11 = F00*P00 + F01*P01, F00*P01 + F01*P11, F10*P00 + F11*P01, F10*P01 + F11*P11
        P00, P01, P11 = G00*F00 + G01*F01 + q00, G00*F10 + G01*F11 + q01, G10*F10 + G11*F11 + q11
        kept.append((m0, m1, P00, P01, P11))
        if w > 0:
            shrink = 1/(1 + P00*w)
            innovation = (wy - w*m0)*shrink
            m0, m1 = m0 + P00*innovation, m1 + P01*innovation
            P00, P01, P11 = P00*shrink, P01*shrink, P11 - P01*P01*w*shrink
    mean, variance = [0.]*len(times), [0.]*len(times)
    l0 = l1 = L00 = L01 = L11 = 0.                                         # what the later points say of the state
    for n in range(len(times) - 1, -1, -1):
        F00, F01, F10, F11, _, _, _, w, wy = [column[n] for column in columns]
        m0, m1, P00, P01, P11 = kept[n]
        if w > 0:
            s = w/(1 + P00*w)                                              # 1 / (variance of the innovation)
            k0, k1 = P00*s, P01*s
            # L <- H'H s + (1 - K H)' L (1 - K H), l <- H' s v + (1 - K H)' l
            b00, b10 = 1 - k0, -k1
            X0, X1 = L00*b00 + L01*b10, L01*b00 + L11*b10
            l0 = b00*l0 + b10*l1 + s*(wy/w - m0)
            L00, L01 = b00*X0 + b10*X1 + s, X1
        mean[n] = m0 + P00*l0 + P01*l1
        variance[n] = P00 - (P00*P00*L00 + 2*P00*P01*L01 + P01*P01*L11)
        l0, l1 = F00*l0 + F10*l1, F01*l0 + F11*l1
        G00, G01, G10, G11 = L00*F00 + L01*F10, L00*F01 + L01*F11, L01*F00 + L11*F10, L01*F01 + L11*F11
        L00, L01, L11 = F00*G00 + F10*G10, F00*G01 + F10*G11, F01*G01 + F11*G11
    where = np.searchsorted(times, x)
    return np.array(mean)[where], np.maximum(np.array(variance)[where], 0.)
