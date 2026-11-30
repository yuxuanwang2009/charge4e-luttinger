"""Direct (bubble x bubble) contraction at order Delta_4e^2, both vertex variants, plus the
number-conserving pair-hopping control (static vertex g theta(|q|<Lam) B_q^dag B_q, skeleton term).
All results per Delta_4e^2 (U0 = Delta/k_F^2 = 1, k_F = 1 at mu = 1/2); pair-hopping per g^2."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pt_core import pair_nodes, omega_nodes, q_nodes, A_avg

TWO_PI = 2 * np.pi

def direct_quantities(Lam, K, mu=0.5, LamW=None, n=12, nlev_k=40, nlev_w=45, nlev_q=35):
    """LamW = pair-frequency cutoff (variant i: LamW = Lam; static: np.inf).
    Returns per-volume quantities (U0 = 1, g = 1).
      Omega     : direct second-order grand potential
      Dfix      : -d Omega/d mu at fixed occupation numbers (no Fermi-surface motion)
      Sigma     : direct self-energy Sigma(i0, |k| = k_F) (per spin)
      *_lad     : same for the pair-hopping control."""
    if LamW is None: LamW = Lam
    kF = np.sqrt(2 * mu)
    qs, wq = q_nodes(Lam, n, nlev_q)
    Om, wO = omega_nodes(LamW, n, nlev_w)
    static = not np.isfinite(LamW)
    Ommax = float(Om.max())
    acc = dict(Omega=0.0, Dfix=0.0, Sigma=0.0, Omega_lad=0.0, Dfix_lad=0.0, Sigma_lad=0.0)
    for q, wqq in zip(qs, wq):
        k, w, e, s = pair_nodes(q, mu, K, n, nlev_k)
        ws = w * s
        inv = 1.0 / (e[:, None] - 1j * Om[None, :])
        P = ws @ inv
        P2 = ws @ (inv * inv)
        A = A_avg(Om, q, kF)
        f = wqq * q / TWO_PI
        I_PP = 2 * np.sum(wO * np.abs(P) ** 2) / TWO_PI
        I_PP2 = 2 * np.sum(wO * np.real(np.conj(P) * P2)) / TWO_PI
        I_PA = 2 * np.sum(wO * np.real(np.conj(P) * A)) / TWO_PI
        L_PP = 2 * np.sum(wO * np.real(P * P)) / TWO_PI
        L_PP2 = 2 * np.sum(wO * np.real(P * P2)) / TWO_PI
        L_PA = 2 * np.sum(wO * np.real(P * A)) / TWO_PI
        if static:  # analytic 1/Om^2 tails beyond Ommax: P ~ M0/(-i Om), A ~ 1/(i Om)
            M0 = ws.sum()
            I_PP += 2 * M0 ** 2 / (TWO_PI * Ommax)
            I_PA += 2 * (-M0) / (TWO_PI * Ommax)
            L_PP += 2 * (-M0 ** 2) / (TWO_PI * Ommax)
            L_PA += 2 * (M0) / (TWO_PI * Ommax)
        acc["Omega"] += f * (-2.0) * I_PP
        acc["Dfix"] += f * 8.0 * I_PP2
        acc["Sigma"] += f * (-4.0) * I_PA
        acc["Omega_lad"] += f * (-0.5) * L_PP
        acc["Dfix_lad"] += f * 2.0 * L_PP2
        acc["Sigma_lad"] += f * (-1.0) * L_PA
    return acc

# ---------- static e-space (Laplace) cross-checks -------------
def _ang_avg_static(e, q, kF):
    """< theta(xi_c e > 0) / (xi_c + e) >_theta, xi_c = q^2/2 - kF q cos(theta); closed form."""
    e = np.asarray(e, float)
    alpha = e + q ** 2 / 2; b = kF * q
    A = alpha - b; C = alpha + b
    t0 = np.tan(0.5 * np.arccos(q / (2 * kF)))
    out = np.zeros_like(e)
    pos = e > 0
    Ap, Cp = A[pos], C[pos]
    r = np.empty_like(Ap)
    m1 = Ap > 0
    r[m1] = 2 / np.sqrt(Ap[m1] * Cp[m1]) * (np.pi / 2 - np.arctan(t0 * np.sqrt(Cp[m1] / Ap[m1])))
    m2 = Ap < 0
    sa, sc = np.sqrt(-Ap[m2]), np.sqrt(Cp[m2])
    r[m2] = -1 / (sa * sc) * np.log((t0 * sc - sa) / (t0 * sc + sa))
    m3 = Ap == 0
    r[m3] = 2 / (Cp[m3] * t0)
    out[pos] = 2 * r / (2 * np.pi)
    neg = e < 0
    An, Cn = A[neg], C[neg]
    r = np.empty_like(An)
    m1 = Cn > 0
    sa, sc = np.sqrt(-An[m1]), np.sqrt(Cn[m1])
    r[m1] = 1 / (sa * sc) * np.log((sa - t0 * sc) / (sa + t0 * sc))
    m2 = Cn < 0
    sa, sc = np.sqrt(-An[m2]), np.sqrt(-Cn[m2])
    r[m2] = -2 / (sa * sc) * np.arctan(t0 * sc / sa)
    m3 = Cn == 0
    r[m3] = -2 * t0 / (-An[m3])
    out[neg] = 2 * r / (2 * np.pi)
    return out

def static_espace(Lam, K, mu=0.5, n=12, nlev_k=40, nlev_q=35, nu=500):
    """Static vertex, frequency integrals done exactly:
       Omega = -2 int_q [sum_pp,pp 1/(e+e') + sum_hh,hh 1/|e+e'|]   (Laplace transform in t)
       Dfix  = +8 int_q [sum_pp,pp 1/(e+e')^2 - sum_hh,hh 1/(e+e')^2]
       Sigma = 4 int_q sum_pair <theta(xi_c e>0)/(xi_c+e)>  (three-particle / three-hole)."""
    kF = np.sqrt(2 * mu)
    qs, wq = q_nodes(Lam, n, nlev_q)
    u = np.linspace(-20, 50, nu); du = u[1] - u[0]; t = np.exp(u)
    acc = dict(Omega=0.0, Dfix=0.0, Sigma=0.0)
    for q, wqq in zip(qs, wq):
        k, w, e, s = pair_nodes(q, mu, K, n, nlev_k)
        f = wqq * q / TWO_PI
        pp, hh = s > 0, s < 0
        rp = np.exp(-np.outer(t, e[pp])) @ w[pp]
        rh = np.exp(np.outer(t, e[hh])) @ w[hh]
        Ip = np.sum(t * rp ** 2) * du; Ih = np.sum(t * rh ** 2) * du
        Jp = np.sum(t * t * rp ** 2) * du; Jh = np.sum(t * t * rh ** 2) * du
        acc["Omega"] += f * (-2.0) * (Ip + Ih)
        acc["Dfix"] += f * 8.0 * (Jp - Jh)
        acc["Sigma"] += f * 4.0 * np.sum(w * _ang_avg_static(e, q, kF))
    return acc
