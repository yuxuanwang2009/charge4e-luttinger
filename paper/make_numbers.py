"""Generate numbers.tex: every number that appears in the manuscript text.

Inputs (in results/):
  scan_t0025.json         lattice SYK_4e scan at t = 0.025 J, n = 0.5268757, beta J = 1200, L = 60, N_omega = 8192
                          (produced by results/scan_t0025.py with the double-precision solver syk4e_solver.py)
  dot_growth_mu0.02.json  single-dot solutions at mu = 0.02 J, beta J = 10240 (growth of the asymmetry)
  clo_facts_t0025.json    leading-order coefficient c_LO at t = 0.025 J, Delta = 0: L = 60, L = 120, beta J = 2400
                          (record of the derivation note syk4e_log_note, Sec. 8.2)
Model parameters (t, n, beta, L, N_omega) are inputs and are copied from the scan script, not computed.
Usage: python make_numbers.py  -> writes numbers.tex
"""
import json, os
import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda f: os.path.join(HERE, '..', 'data', f)
J = 1.0

# ---- model parameters of the lattice check (inputs) ----
n0, t, betaJ, Llat, Nw = 0.5268757, 0.025, 1200, 60, 8192
W = 8 * t
Wstar0 = W**2 / J                     # renormalized bandwidth at leading order (U -> J)
Lwin = np.log(J / Wstar0)             # width of the conformal window, L = ln(J/W*) = ln(J^2/W^2)

# ---- analytic formulas ----
n_of = lambda th: 1 - 2 * th / np.pi - np.sin(2 * th) / 2           # GPS relation, both spins
theta0 = brentq(lambda th: n_of(th) - n0, -np.pi / 4 + 1e-12, np.pi / 4 - 1e-12)
C = -2 * np.log(np.sin(2 * theta0)) - np.pi * np.log(np.tan(theta0)) - np.pi * np.cos(2 * theta0)
slope = 2 / np.pi * np.tan(2 * theta0)                               # coefficient in the leading log
Dc = np.sqrt(J**2 * C / (4 * Lwin))                                  # Fermi surface disappears
D0lead = np.sqrt(n0 / (slope * Lwin))                                # where the leading order would reach V_FS = 0

def ell_of(phi, phi0, D):                                            # trajectory, phi = 2 theta
    return J**2 / (4 * D**2) * (2 * np.log(np.sin(phi) / np.sin(phi0))
                                + np.pi * np.log(np.tan(phi / 2) / np.tan(phi0 / 2))
                                + np.pi * (np.cos(phi) - np.cos(phi0)))

def theta_end(D, L=Lwin):
    if D == 0: return theta0
    if ell_of(np.pi / 2 - 1e-13, 2 * theta0, D) < L: return np.pi / 4
    return brentq(lambda p: ell_of(p, 2 * theta0, D) - L, 2 * theta0, np.pi / 2 - 1e-13) / 2

V_flow = lambda D: n_of(theta_end(D))
V_lead = lambda D: n0 - slope * Lwin * D**2 / J**2

def kappa_exact(D):                                                  # root of the linearized kernel
    lam = (J**2 - 3 * D**2) / (J**2 + D**2)
    if D == 0: return 0.0
    f = lambda k: 1 / np.tan(np.pi / 2 * (k - 0.5)) / (2 * k - 1) - 1 / lam
    return brentq(f, 1e-12, 0.5 - 1e-12)
kappa_lo = lambda D: 4 / (np.pi + 2) * D**2 / J**2

# self-check of the kernel root against its small-Delta expansion
assert abs(kappa_exact(0.02) / kappa_lo(0.02) - 1) < 1e-2

# ---- lattice scan ----
S = json.load(open(R('scan_t0025.json')))
Ds = sorted(float(k) for k in S)
rec = {D: S[[k for k in S if float(k) == D][0]] for D in Ds}
for D in Ds: assert abs(rec[D]['n'] - n0) < 1e-8
V_lat = {D: n0 - rec[D]['I2_tau'] for D in Ds}
tol0 = 1e-6
gapless = [D for D in Ds if V_lat[D] > tol0]
gapped = [D for D in Ds if V_lat[D] <= tol0]
maxdev = max(abs(V_lat[D] - V_flow(D)) for D in Ds)
mats_rel = max(abs(rec[D]['I2_mats'] / rec[D]['I2_tau'] - 1) for D in Ds if D > 0)
direct_dev = max(abs(rec[D]['V_area_w0extrap'] - V_lat[D]) for D in gapless)
grid0 = abs(n0 - rec[0.0]['V_area_w0extrap'])
assert max(gapless) < Dc < min(gapped)

# ---- Fermi-surface contours, Fig. 3(a): area enclosed by eps_k + Re Sigma(i0,k) - mu = 0 ----
from scipy.interpolate import RegularGridInterpolator
FS = json.load(open(R('fs_contours_t0025.json')))
contour_dev = 0.0
for Dk, v in FS['data'].items():
    S0 = np.array(v['ReS0']); m = S0.shape[0]; k = np.linspace(0, np.pi, m)
    f = RegularGridInterpolator((k, k), S0)
    kf = (np.arange(600) + 0.5) * np.pi / 600; KX, KY = np.meshgrid(kf, kf, indexing='ij')
    g = -2 * t * (np.cos(KX) + np.cos(KY)) + f(np.stack([KX, KY], -1)) - v['mu']
    V_area = 2 * np.mean(g < 0)
    contour_dev = max(contour_dev, abs(V_area - (v['n'] - v['I2'])))
FS_D = sorted(float(x) for x in FS['data'])

# ---- convergence of c_LO (Delta = 0) ----
F = json.load(open(R('clo_facts_t0025.json')))
cL_rel = abs(F['L120'] / F['L60'] - 1)
cb_rel = abs(F['b2400'] / F['L60'] - 1)

# ---- dot growth fits ----
G = json.load(open(R('dot_growth_mu0.02.json')))
tau = np.array(G['0.0']['tau']); l0 = np.log(np.array(G['0.0']['r']))
fitdev = []
for Dk in ['0.3', '0.5']:
    Rr = np.log(np.array(G[Dk]['r'])) / l0
    for lo, hi in [(10, 100), (30, 300)]:
        m = (tau >= lo) & (tau <= hi)
        k = np.polyfit(np.log(tau[m]), np.log(Rr[m]), 1)[0]
        fitdev.append(abs(k / kappa_exact(float(Dk)) - 1))
lo_dev_03 = abs(kappa_lo(0.3) / kappa_exact(0.3) - 1)

# ---- compressibility at n = n0 (HiPerGator sweep; results/compressibility_n0527.json) ----
CP = json.load(open(R('compressibility_n0527.json'))); dm = {float(k): v for k, v in CP['dmudn'].items()}
Dk = sorted(dm); i_neg = next(i for i, D in enumerate(Dk) if dm[D] < 0)
D_lo, D_hi = Dk[i_neg - 1], Dk[i_neg]
Dsign = brentq(lambda D: np.interp(D, [D_lo, D_hi], [dm[D_lo], dm[D_hi]]), D_lo, D_hi)
assert all(dm[D] < 0 for D in Dk if D >= D_hi)

# ---- formatting ----
def sci(x, d=1):
    e = int(np.floor(np.log10(abs(x)))); m = x / 10**e
    if round(m, d) >= 10: m /= 10; e += 1
    return f"{m:.{d}f}\\times10^{{{e}}}"
pct = lambda x: f"{100 * x:.0f}"

macros = dict(
    nDens=f"{n0:.3f}", nDensFull=f"{n0:.7f}", thetaZero=f"{theta0:.3f}", Cbracket=f"{C:.2f}",
    slopeLL=f"{slope:.3f}", tHop=f"{t:g}", Wband=f"{W:g}", betaJ=f"{betaJ:d}", betaWstar=f"{betaJ * Wstar0:.0f}",
    Llat=f"{Llat:d}", Llatdouble=f"{2 * Llat:d}", Nw=f"{Nw:d}", Lwin=f"{Lwin:.2f}", DcPred=f"{Dc:.3f}",
    DlastGapless=f"{max(gapless):.2f}", DfirstGapped=f"{min(gapped):.2f}", DzeroLead=f"{D0lead:.2f}",
    maxDev=sci(maxdev), matsRel=pct(mats_rel), directDev=sci(direct_dev), gridZero=sci(grid0),
    cLrel=sci(cL_rel, 0), cbRel=f"{100 * cb_rel:.1f}", betaJdouble=f"{2 * betaJ:d}",
    kappaFitDev=pct(max(fitdev)), kappaLOdev=pct(lo_dev_03), kappaLOD="0.3",
    contourDev=sci(contour_dev), FSDmax=f"{max(FS_D):.2f}",
    dotBeta=f"{G['0.0']['beta']:d}", dotMu="0.02",
    DsignMu=f"{Dsign:.2f}", FSDstab=f"{max(D for D in FS_D if dm.get(D, -1) > 0):.2f}", dmuFour=f"{dm[0.4]:.2f}", dmuFourB=f"{CP['check_betaJ2400_D0.40']:.2f}", dnStep=f"{CP['dn']:g}", DmuCheck="0.40",
    gKapC="0.5",   # Guo, arXiv:2611.07601, Table VIII: narrowest form factors kappa <= 0.5 k_F at K = 2 k_F
)
with open(os.path.join(HERE, 'numbers.tex'), 'w') as fh:
    fh.write('% numbers.tex -- generated by make_numbers.py; do not edit by hand.\n')
    for k, v in macros.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
# data for Fig. 3 (lattice points and predictions), written next to the numbers
with open(R('fig3_data.json'), 'w') as fh:
    Dg = np.linspace(0, max(Ds), 221)
    json.dump(dict(D_lat=Ds, V_lat=[V_lat[D] for D in Ds], D=list(Dg), V_flow=[V_flow(D) for D in Dg],
                   V_lead=[V_lead(D) for D in Dg], Dc=Dc, n=n0, L=Lwin), fh)
for k, v in macros.items(): print(k, v)
