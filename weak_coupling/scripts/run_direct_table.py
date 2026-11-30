"""Direct-contraction table: for each (Lambda, K, vertex variant)
  dn      = -dOmega/dmu, 4th-order central difference, h = 2e-3 and 4e-3 (difference = FD error)
  dV      = -2 nu0 Sigma(i0, k_F)
  Dfix    = fixed-occupation density change (should equal dn - dV)
  pair-hopping control (static and frequency-cutoff): dn_lad, dV_lad, Dfix_lad
Quadrature error = |standard - refined| (refined: n=16, more geometric levels)."""
import sys, os, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pt_direct import direct_quantities, static_espace
nu0 = 1 / (2 * np.pi)

def fd(Lam, K, LamW, h, **kw):
    mus = 0.5 + h * np.array([-2, -1, 1, 2]); c = np.array([1, -8, 8, -1]) / (12 * h)
    O = []; OL = []
    for mu in mus:
        r = direct_quantities(Lam, K, mu=mu, LamW=LamW, **kw); O.append(r["Omega"]); OL.append(r["Omega_lad"])
    return -np.dot(c, O), -np.dot(c, OL)

def entry(Lam, K, variant, full=True):
    LamW = np.inf if variant == "static" else Lam
    r0 = direct_quantities(Lam, K, LamW=LamW)
    r1 = direct_quantities(Lam, K, LamW=LamW, n=16, nlev_k=55, nlev_w=60, nlev_q=50)
    out = dict(Lambda=Lam, K=K, variant=variant,
               Dfix=r0["Dfix"], Dfix_quad_err=abs(r0["Dfix"] - r1["Dfix"]),
               Sigma=r0["Sigma"], Sigma_quad_err=abs(r0["Sigma"] - r1["Sigma"]),
               dV=-2 * nu0 * r0["Sigma"], Omega=r0["Omega"])
    if full:
        dn2, dnl2 = fd(Lam, K, LamW, 2e-3); dn4, dnl4 = fd(Lam, K, LamW, 4e-3)
        out.update(dn=dn2, dn_fd_err=abs(dn2 - dn4),
                   D_fd=dn2 - out["dV"],
                   lad_dn=dnl2, lad_dV=-2 * nu0 * r0["Sigma_lad"], lad_Dfix=r0["Dfix_lad"],
                   lad_dn_fd_err=abs(dnl2 - dnl4))
        if variant == "static":
            es = static_espace(Lam, K)
            out.update(espace_Dfix=es["Dfix"], espace_Sigma=es["Sigma"], espace_Omega=es["Omega"])
    return out

if __name__ == "__main__":
    res = []
    t0 = time.time()
    for variant in ["static", "freqcut"]:
        for K in [2.0, 4.0]:
            for Lam in [0.05, 0.1, 0.2]:
                res.append(entry(Lam, K, variant, True)); print(res[-1]["variant"], K, Lam, f"{time.time()-t0:.0f}s", flush=True)
    json.dump(res, open("../results/direct_main.json", "w"), indent=1)
    ext = []
    for variant in ["static", "freqcut"]:
        for K in [np.sqrt(2), 1.5, 2.0, 3.0, 4.0, 8.0]:
            for Lam in [0.0125, 0.025, 0.05, 0.1, 0.2, 0.4]:
                ext.append(entry(Lam, K, variant, False))
        print("ext", variant, f"{time.time()-t0:.0f}s", flush=True)
    json.dump(ext, open("../results/direct_scan.json", "w"), indent=1)
    print("done", time.time() - t0)
