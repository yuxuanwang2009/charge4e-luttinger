"""
Core quadrature for the second-order (Delta_4e^2) perturbative evaluation of n - V_FS
for the weak-coupling charge-4e model of Gnezdilov & Wang (draft Eqs. 8-10).

Conventions (see perturbative_check.md):
  G0(w,k) = 1/(i w - xi_k), xi_k = k^2/2 - mu, m = 1, k_F = sqrt(2 mu).
  n_sigma = int dw/2pi d^2k/(2pi)^2 G(w,k) e^{i w 0^+}.
  G^{-1} = G0^{-1} - Sigma.  Sigma_sigma(p) = delta(Omega^(2)/V)/delta G_sigma(p).
  Omega^(2)/V = -U0^2 int (theta_ac - theta_ad)^2 G_a G_b G_c G_d   (a,b spin up; c,d spin down)
  Direct part : -2 U0^2 int_Q theta_Q P(Q) P(-Q),    P(Omega,q) = int d^2k/(2pi)^2 s_k /(e_k - i Omega)
  e_k = xi_{k+q/2} + xi_{-k+q/2} = k^2 + q^2/4 - 2 mu ; s = +1 (both legs empty), -1 (both filled), 0 (mixed).
All legs restricted to |k_i| <= K.  Units: U0 = Delta_4e / k_F^2 = 1  -> results are per Delta_4e^2.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
from numpy.polynomial.legendre import leggauss

_GL = {}
def gl01(n):
    if n not in _GL:
        x, w = leggauss(n)
        _GL[n] = ((x + 1) / 2, w / 2)
    return _GL[n]

def panel(a, b, n, kind="plain"):
    u, w = gl01(n)
    L = b - a
    if kind == "plain":
        return a + L * u, L * w
    if kind == "sqrtR":     # sqrt-type endpoint singularity at b
        return b - L * (1 - u) ** 2, 2 * L * (1 - u) * w
    if kind == "sqrtL":     # sqrt-type endpoint singularity at a
        return a + L * u ** 2, 2 * L * u * w
    raise ValueError(kind)

def graded(a, b, n, toward, nlev=40, ratio=0.5, kind_last="plain"):
    """Geometric panels on [a,b] refined toward endpoint `toward` ('a' or 'b')."""
    L = b - a
    xs, ws = [], []
    edges = [L * ratio ** j for j in range(nlev)] + [0.0]
    for j in range(nlev):
        lo, hi = edges[j + 1], edges[j]
        if toward == "a":
            x, w = panel(a + lo, a + hi, n)
        else:
            x, w = panel(b - hi, b - lo, n)
        xs.append(x); ws.append(w)
    return np.concatenate(xs), np.concatenate(ws)

def cat(parts):
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

def pair_nodes(q, mu, K, n=12, nlev=40):
    """Nodes (k, weight, e, s) for the pair density: weight = k dk phi(k)/(2pi)^2, phi = angular measure.
    pp: both legs |k +- q/2| in (k_F, K];  hh: both legs < k_F."""
    kF = np.sqrt(2 * mu)
    k1 = np.sqrt(kF ** 2 - q ** 2 / 4)
    kmax = np.sqrt(K ** 2 - q ** 2 / 4)
    out = []
    # ---- pp
    a, b = k1, kF + q / 2
    m = 0.5 * (a + b)
    parts = [graded(a, m, n, "a", nlev), panel(m, b, n, "sqrtR")]
    # smooth region, graded toward kF+q/2 (e ~ q scale) on geometric scale
    lo, hi = kF + q / 2, K - q / 2
    edges = [lo]
    step = max(q, 1e-3)
    while edges[-1] + step < hi:
        edges.append(edges[-1] + step); step *= 2
    edges.append(hi)
    for i in range(len(edges) - 1):
        parts.append(panel(edges[i], edges[i + 1], n))
    m2 = 0.5 * (hi + kmax)
    parts += [panel(hi, m2, n, "sqrtL"), panel(m2, kmax, n)]
    k, w = cat(parts)
    Xlo = (k ** 2 + q ** 2 / 4 - kF ** 2) / (k * q)
    Xup = (K ** 2 - k ** 2 - q ** 2 / 4) / (k * q)
    X = np.clip(np.minimum(Xlo, Xup), 0, 1)
    phi = 4 * np.arcsin(X)
    out.append((k, w * k * phi / (2 * np.pi) ** 2, np.maximum((k - k1) * (k + k1), 0.0), np.ones_like(k)))
    # ---- hh
    hi = kF - q / 2
    edges = [hi]
    step = max(q, 1e-3)
    while edges[-1] - step > 0:
        edges.append(edges[-1] - step); step *= 2
    edges.append(0.0)
    parts = [panel(edges[i + 1], edges[i], n) for i in range(len(edges) - 1)]
    m = 0.5 * (hi + k1)
    parts += [panel(hi, m, n, "sqrtL"), graded(m, k1, n, "b", nlev)]
    k, w = cat(parts)
    with np.errstate(divide="ignore"):
        X = (kF ** 2 - k ** 2 - q ** 2 / 4) / (k * q)
    X = np.clip(X, 0, 1)
    phi = 4 * np.arcsin(X)
    out.append((k, w * k * phi / (2 * np.pi) ** 2, np.minimum((k - k1) * (k + k1), 0.0), -np.ones_like(k)))
    k = np.concatenate([o[0] for o in out]); w = np.concatenate([o[1] for o in out])
    e = np.concatenate([o[2] for o in out]); s = np.concatenate([o[3] for o in out])
    return k, w, e, s

def omega_nodes(LamW, n=12, nlev=45):
    """Nodes on (0, LamW]; LamW = np.inf -> (0, inf) with tail handled by caller via Omega_max."""
    if np.isfinite(LamW):
        return graded(0.0, LamW, n, "a", nlev)
    # static: (0, 2^20] geometric both ways from 1, plus caller adds 1/Omega^2 tail
    x1, w1 = graded(0.0, 1.0, n, "a", nlev)
    parts = [(x1, w1)]
    a = 1.0
    for j in range(20):
        parts.append(panel(a, 2 * a, n)); a *= 2
    x, w = cat(parts)
    return x, w

def q_nodes(Lam, n=12, nlev=35):
    return graded(0.0, Lam, n, "a", nlev)

def A_avg(Om, q, kF):
    """< 1/(i Om - xi_{q-k}) >_theta for |k| = k_F, xi_{q-k} = q^2/2 - k_F q cos(theta)."""
    z = 1j * Om - q ** 2 / 2
    b = kF * q
    return 1.0 / (z * np.sqrt(1 - (b / z) ** 2))
