"""Crossed (exchange) contraction, static vertex, fixed-occupation density change:
   D_cross = -8 U0^2 int_{|q|<Lam} int_{|p|<Lam} int_Kt [F_4p - F_4h] / E^2
Legs: Kt +- v1, Kt +- v2 with v1 = (p+q)/2, v2 = (p-q)/2;  E = 2|Kt|^2 + v1^2 + v2^2 - 4 mu.
d^2q d^2p = 4 d^2v1 d^2v2;  rotate v1 to the x axis: d^2v1 d^2v2 -> 2 pi v1 dv1 v2 dv2 dbeta.
Constraint |q|,|p| < Lam  <=>  v1^2 + v2^2 + 2 v1 v2 |cos beta| < Lam^2.
Angular measure in alpha (direction of Kt) = exact intersection of the two bands |cos(alpha - phi_j)| < X_j."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pt_core import gl01

def _ov(d, w1, w2):
    return np.maximum(0.0, np.minimum(w1, d + w2) - np.maximum(-w1, d - w2))

def band_measure(X1, X2, delta):
    """Measure (out of 2pi) of {alpha: |cos alpha| < X1, |cos(alpha-beta)| < X2}; delta = folded beta in [0, pi/2]."""
    w1 = np.arcsin(np.clip(X1, 0, 1)); w2 = np.arcsin(np.clip(X2, 0, 1))
    m = (X1 > 0) & (X2 > 0)
    return np.where(m, 2 * (_ov(delta, w1, w2) + _ov(np.pi - delta, w1, w2)), 0.0)

def X_pp(kap, v, kF, K):
    lo = (kap**2 + v**2 - kF**2) / (2 * kap * v)
    up = (K**2 - kap**2 - v**2) / (2 * kap * v)
    return np.minimum(lo, up)

def X_hh(kap, v, kF):
    return (kF**2 - kap**2 - v**2) / (2 * kap * v)

def inner_kappa(v1, v2, delta, mu, K, epsrel=1e-9):
    """int kappa dkappa [Phi_pp - Phi_hh] / E^2  (Phi in radians); windows by adaptive Gauss-Kronrod."""
    from scipy.integrate import quad
    kF = np.sqrt(2 * mu)
    c0 = v1**2 + v2**2 - 4 * mu
    E = lambda kap: 2 * kap**2 + c0
    vmax, vmin = max(v1, v2), min(v1, v2)
    def win(a, b, f, pts):
        pts = sorted(p for p in pts if a < p < b)
        r, err = quad(f, a, b, points=pts or None, limit=400, epsabs=0.0, epsrel=epsrel)
        return r
    f_pp = lambda x: x * float(band_measure(X_pp(x, v1, kF, K), X_pp(x, v2, kF, K), delta)) / E(x)**2
    f_hh = lambda x: x * float(band_measure(X_hh(x, v1, kF), X_hh(x, v2, kF), delta)) / E(x)**2
    a_pp = np.sqrt(kF**2 - vmin**2); b_pp = kF + vmax
    res_pp = win(a_pp, b_pp, f_pp, [kF + vmin])
    res_pp += (2 * np.pi / 4) * (1 / E(kF + vmax) - 1 / E(K - vmax))
    a_up = K - vmax; b_up = np.sqrt(K**2 - vmin**2)
    res_pp += win(a_up, b_up, f_pp, [K - vmin, np.sqrt(K**2 - vmax**2)])
    res_hh = (2 * np.pi / 4) * (-1 / E(kF - vmax) + 1 / E(0.0))
    a_h = kF - vmax; b_h = np.sqrt(kF**2 - vmax**2)
    res_hh += win(a_h, b_h, f_hh, [kF - vmin])
    return res_pp - res_hh

def D_cross_static(Lam, K, mu=0.5, nv=12, nb=12, epsrel=1e-9):
    """D_cross per Delta^2 (U0 = 1). Outer Gauss-Legendre with quadratic grading toward beta = 0 and v2 = v1."""
    u, w = gl01(nv); ub, wb = gl01(nb)
    tot = 0.0
    for x1, w1 in zip(u, w):
        v1 = Lam * x1
        for xb, wbb in zip(ub, wb):
            beta = 0.5 * np.pi * xb**2; jb = 0.5 * np.pi * 2 * xb   # graded toward beta = 0
            cb = np.cos(beta)
            v2max = -v1 * cb + np.sqrt(v1**2 * cb**2 - v1**2 + Lam**2)
            m = min(v1, v2max)
            for a, b, toward in [(0.0, m, 'b'), (m, v2max, 'a')]:
                if b - a <= 0: continue
                for x2, w2 in zip(u, w):
                    if toward == 'b':
                        v2 = b - (b - a) * (1 - x2)**2; j2 = 2 * (b - a) * (1 - x2)
                    else:
                        v2 = a + (b - a) * x2**2; j2 = 2 * (b - a) * x2
                    val = inner_kappa(v1, v2, beta, mu, K, epsrel)
                    tot += (Lam * w1) * (jb * wbb) * (j2 * w2) * v1 * v2 * val
    tot *= 4
    pref = -8.0 * 4.0 * (2 * np.pi) / (2 * np.pi)**4 / (2 * np.pi)**2
    return pref * tot

if __name__ == "__main__":
    import time
    for v1, v2, beta in [(0.08, 0.02, 0.2), (0.05, 0.03, 0.7), (0.06, 0.05, 0.05)]:
        print(v1, v2, beta, inner_kappa(v1, v2, beta, 0.5, 2.0))
    for nv, nb in [(6, 6), (10, 10), (14, 14)]:
        t = time.time()
        print(nv, nb, D_cross_static(0.1, 2.0, nv=nv, nb=nb), time.time() - t)
