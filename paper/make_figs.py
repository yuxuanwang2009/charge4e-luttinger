import os
HERE = os.path.dirname(os.path.abspath(__file__))
D_ = lambda f: os.path.join(HERE, '..', 'data', f)
F_ = lambda f: os.path.join(HERE, '..', 'figures', f)
os.environ['PATH']='/Library/TeX/texbin:'+os.environ.get('PATH','')
"""Figures of the manuscript: fig2 (Fig. 2), fig_kappa (Fig. 3), fig3 (Fig. 4), figA_pairplane (Fig. 5),
written to ../figures. Inputs in ../data: fig3_data.json (written by make_numbers.py), fs_contours_t0025.json,
compressibility_n0527.json, vfs_t0.0015625.json. Run make_numbers.py first."""
import json, numpy as np, scipy.fft as sfft, matplotlib as mpl, matplotlib.pyplot as plt
mpl.rcParams.update({'font.size': 10, 'axes.labelsize': 10, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 10, 'lines.linewidth': 0.8, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'], 'text.latex.preamble': r'\usepackage{amsmath}',
                     'pdf.fonttype': 42})
cmap = mpl.cm.viridis
FSD_ALL = [0.0, 0.2, 0.3, 0.35, 0.4]   # colour scale (shared with Fig. 2(a))
FSD = [0.0, 0.2, 0.3, 0.35]           # Fermi surfaces drawn only where dmu/dn > 0 (0.40J has dmu/dn < 0)
col = lambda D: cmap(FSD_ALL.index(D) / (len(FSD_ALL) - 0.5))
def letter(ax, s, x=-0.2, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, va='bottom', ha='left')

# ---------------- Fig. 2: flow of theta, growth exponent, stability threshold ----------------
from scipy.optimize import brentq
f3 = json.load(open(D_('fig3_data.json'))); Lw = f3['L']; n0 = f3['n']
n_of = lambda th: 1 - 2 * th / np.pi - np.sin(2 * th) / 2
th_of_n = lambda n: brentq(lambda th: n_of(th) - n, -np.pi / 4 + 1e-12, np.pi / 4 - 1e-12)
th0 = th_of_n(n0)
def Dstar(th):  # closed form, App. A Eq. (Dstar)
    c = np.cos(2 * th); pi = np.pi
    a = 3 * (8 + (3 * pi - 4) * c**2); b = 2 * (4 + 6 * pi - 8 * c + (4 - 3 * pi) * c**2 + 4 * c**3)
    cc = -c**2 * (8 * c - 4 + 3 * pi)
    return np.sqrt((-b + np.sqrt(b * b - 4 * a * cc)) / (2 * a))
def ell(th, D):  # Eq. (traj), phi = 2 theta
    p, p0 = 2 * th, 2 * th0
    return (2 * np.log(np.sin(p) / np.sin(p0)) + np.pi * np.log(np.tan(p / 2) / np.tan(p0 / 2))
            + np.pi * (np.cos(p) - np.cos(p0))) / (4 * D**2)
C_of = lambda t0: -2 * np.log(np.sin(2 * t0)) - np.pi * np.log(np.tan(t0)) - np.pi * np.cos(2 * t0)
Dc_of_n = lambda n: np.sqrt(C_of(th_of_n(n)) / (4 * Lw))
fig, a1 = plt.subplots(1, 1, figsize=(2.7, 2.6))
a1.set_box_aspect(1)   # square plot box, as in Figs. 3 and 4
for D in (0.2, 0.3, 0.4):
    th = np.linspace(th0, np.pi / 4 - 1e-6, 2000)
    a1.plot(ell(th, D), th, color=col(D), label=rf'$\Delta_{{4e}}={D:.1f}J$')
a1.axhline(np.pi / 4, color='0.6', lw=0.6, ls=':')
a1.plot([Lw], [0.25], marker='^', color='k', ms=5, clip_on=False, zorder=5)
a1.annotate(r'$\ell=L$', (Lw, 0.25), xytext=(4, 6), textcoords='offset points', fontsize=10)
a1.set_xlim(0, 5); a1.set_ylim(0.25, 0.82)
a1.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, np.pi / 4]); a1.set_yticklabels(['0.3', '0.4', '0.5', '0.6', '0.7', r'$\pi/4$'])
a1.set_xlabel(r'$\ell=\ln(J\tau)$'); a1.set_ylabel(r'$\theta$')
a1.legend(frameon=False, loc='upper left', handlelength=1.2, fontsize=9)
fig.tight_layout()
fig.savefig(F_('fig2.pdf')); fig.savefig(F_('fig2.png'), dpi=300)

# ---------------- Fig. 3: Fermi surfaces and V_FS(Delta) ----------------
fsd = json.load(open(D_('fs_contours_t0025.json'))); L = fsd['L']; Lh = L // 2; tt = fsd['t']
a = np.arange(Lh + 1); wa = np.full(Lh + 1, 2.0); wa[0] = wa[-1] = 1.0
kf = np.linspace(-np.pi, np.pi, 801); C = np.cos(np.outer(kf, a)) * wa[None]
eps = -2 * tt * (np.cos(kf)[:, None] + np.cos(kf)[None, :])
Wf = 5.3; side = 1.92; lm = 0.55; gap = 0.72; bm = 0.45; tm = 0.22   # two panels at 0.75 textwidth, unit scale so fonts match the other figures
Hf = bm + side + tm
fig = plt.figure(figsize=(Wf, Hf))
b1 = fig.add_axes([lm / Wf, bm / Hf, side / Wf, side / Hf])
b2 = fig.add_axes([(lm + side + gap) / Wf, bm / Hf, side / Wf, side / Hf])
for D in FSD:
    r = fsd['data']['%.2f' % D]; Sr = sfft.dctn(np.array(r['ReS0']), type=1) / L**2
    e = eps + C @ Sr @ C.T - r['mu']
    b1.contour(kf / np.pi, kf / np.pi, e, levels=[0], colors=[col(D)], linewidths=0.8)
b1.set_xlim(-1, 1); b1.set_ylim(-1, 1); b1.set_aspect('equal')
b1.set_xticks([-1, 0, 1]); b1.set_yticks([-1, 0, 1])
b1.set_xlabel(r'$k_x/\pi$', labelpad=1); b1.set_ylabel(r'$k_y/\pi$', labelpad=0)
letter(b1, '(a)', x=-0.26, y=1.0)
b1.text(0.5, 1.03, r'$t=%gJ$' % tt, transform=b1.transAxes, ha='center', va='bottom', fontsize=8)
D = np.array(f3['D']); m = D <= max(f3['D_lat']) + 1e-9
cpd = {float(k): v for k, v in json.load(open(D_('compressibility_n0527.json')))['dmudn'].items()}
kk = sorted(cpd); i0 = next(i for i, x in enumerate(kk) if cpd[x] < 0)
Dneg = brentq(lambda x: np.interp(x, [kk[i0 - 1], kk[i0]], [cpd[kk[i0 - 1]], cpd[kk[i0]]]), kk[i0 - 1], kk[i0])  # dmu/dn = 0
VF = np.array(f3['V_flow']); ms_ = m & (D <= Dneg); mu_ = m & (D >= Dneg)
b2.plot(D[ms_], VF[ms_], color='k', label='Eq. (39)')   # eq:VFSflow; check number after edits
b2.plot(D[mu_], VF[mu_], color='k', ls='--')
for x, v in zip(f3['D_lat'], f3['V_lat']):   # only the stable lattice points whose Fermi surfaces are in (a)
    if any(abs(x - y) < 1e-9 for y in FSD):
        b2.plot([x], [v], 'o', color=col(x), ms=3.6, mew=0, zorder=4)
b2.plot([], [], 'o', color='0.4', ms=3.4, mew=0, label='lattice')
# wider nFL window: t = 0.0015625 J (L = 8.76), beta W* = 54, stable Fermi-surface points (dmu/dn > 0 on the whole branch)
from scipy.integrate import solve_ivp
gl = json.load(open(D_('vfs_t0.0015625.json'))); Lg = gl['L']; gray = '0.6'
F1 = lambda th: 2 * np.tan(2 * th) / (2 + np.pi * np.cos(2 * th))
evx = lambda x, y: y[0] - np.pi / 4 * (1 - 1e-7); evx.terminal = True
sx = solve_ivp(lambda x, y: [F1(y[0])], [0, 1], [th0], dense_output=True, rtol=1e-11, atol=1e-12, max_step=1e-3, events=evx)
XCg = sx.t_events[0][0]; Dcg = np.sqrt(XCg / Lg)
Dg = np.linspace(0, Dcg, 600); Vg = [n_of(sx.sol(min(d * d * Lg, XCg))[0]) for d in Dg]
b2.plot(Dg, Vg, color=gray, zorder=2)
b2.plot(gl['D_lat'], gl['V_lat'], 'o', color=gray, ms=3.0, mew=0, zorder=3)
b2.plot([Dcg], [0], marker='^', color=gray, ms=4, clip_on=False, zorder=5)
b2.text(0.03, 0.34, r'$L=%.2f$' % Lg, color='0.45', fontsize=8, ha='left')
b2.text(0.43, 0.30, r'$L=%.2f$' % Lw, color='k', fontsize=8, ha='left')
b2.plot([f3['Dc']], [0], marker='^', color='k', ms=4, clip_on=False, zorder=5)
b2.annotate(r'$\Delta_c$', (f3['Dc'], 0), xytext=(1, 5), textcoords='offset points', ha='left', fontsize=10)
b2.set_xlim(0, 0.58); b2.set_ylim(-0.015, 0.56); b2.set_xticks([0, 0.2, 0.4]); b2.set_yticks([0, 0.2, 0.4])
b2.set_xlabel(r'$\Delta_{4e}/J$', labelpad=1); b2.set_ylabel(r'$V_{\rm FS}$', labelpad=1)
b2.legend(frameon=False, loc='lower left', handlelength=1.1, fontsize=8, borderaxespad=0.2, labelspacing=0.2, handletextpad=0.4)
letter(b2, '(b)', x=-0.26, y=1.0)
fig.savefig(F_('fig3.pdf')); fig.savefig(F_('fig3.png'), dpi=300)

# ---------------- Fig. 4: growth exponent kappa (single panel, square box like Fig. 2) ----------------
figK, b3 = plt.subplots(1, 1, figsize=(2.7, 2.6))
b3.set_box_aspect(1)
def kappa_lin(D, J=1.0):   # growth exponent from the linearized kernel at half filling, Eq. (kernel)
    lam = (J**2 - 3 * D**2) / (J**2 + D**2)
    if D == 0: return 0.0
    if lam <= 0: return 0.5
    f = lambda x: 1 / np.tan(np.pi * x / 2) / (2 * x)
    return brentq(lambda x: f(x) - 1 / lam, -0.5, -1e-12) + 0.5
Dk = np.round(np.linspace(0, 0.5770, 200), 5)
k = {'D': Dk, 'k': np.array([kappa_lin(D) for D in Dk])}; Dth = 1 / np.sqrt(3); mk = k['D'] <= Dth + 1e-9
b3.plot(k['D'][mk], k['k'][mk], color='k', label='linearized kernel')
b3.plot([Dth], [0.5], 'o', color='k', ms=3.5)
b3.annotate(r'$J/\sqrt{3}$', (Dth, 0.5), xytext=(-6, -2), textcoords='offset points', fontsize=10, va='top', ha='right')
for D_, k1, k2 in [(0.3, 0.078, 0.067), (0.5, 0.269, 0.242)]:   # single-dot fits, tab_growth.tex (two tau ranges)
    b3.plot([D_, D_], [k1, k2], 'o', mfc='none', mec='C3', ms=4, mew=0.8)
b3.plot([], [], 'o', mfc='none', mec='C3', ms=4, mew=0.8, label='numerics')
b3.set_xlim(0, 0.7); b3.set_ylim(0, 0.55); b3.set_xticks([0, 0.2, 0.4, 0.6]); b3.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])   # tick at the upper bound kappa = 1/2
b3.set_xlabel(r'$\Delta_{4e}/J$', labelpad=1); b3.set_ylabel(r'$\kappa$', labelpad=1)
b3.legend(frameon=False, loc='center left', handlelength=1.1, fontsize=9, borderaxespad=0.2, labelspacing=0.2, handletextpad=0.4)
figK.tight_layout()
figK.savefig(F_('fig_kappa.pdf')); figK.savefig(F_('fig_kappa.png'), dpi=300)

# ---------------- Fig. A (App. A): pair-energy plane of the leading weak-coupling term
from matplotlib.patches import Rectangle
eF, eT = 1.0, 2.4                     # schematic: band top above the Fermi level
A_, Bh = 2 * eT, 2 * eF
cP, cH = "#3b6fb6", "#d9822b"
figA, axA = plt.subplots(figsize=(2.7, 2.6))
axA.add_patch(Rectangle((0, 0), A_, A_, fc=cP, alpha=0.35, ec="none"))
axA.add_patch(Rectangle((-Bh, -Bh), Bh, Bh, fc=cH, alpha=0.45, ec="none"))
axA.add_patch(Rectangle((0, 0), Bh, Bh, fc="none", ec=cH, hatch="////", lw=0.8))
axA.axhline(0, color="k", lw=0.6); axA.axvline(0, color="k", lw=0.6)
axA.text(-Bh / 2, -Bh / 2, "four\nholes", ha="center", va="center", fontsize=8)
axA.text(Bh / 2, Bh / 2, "cancels", ha="center", va="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=0.5))
axA.text((Bh + A_) / 2 + 0.1, (Bh + A_) / 2 + 0.1, "four\nparticles", ha="center", va="center", fontsize=8)
axA.set_xlim(-Bh, A_); axA.set_ylim(-Bh, A_)   # frame = [-2 eps_F, 2 eps_top]
tk = [-Bh, 0, Bh, A_]; tl = [r"$-2\epsilon_F$", "0", r"$2\epsilon_F$", r"$2\epsilon_{\rm top}$"]
axA.set_xticks(tk); axA.set_xticklabels(tl); axA.set_yticks(tk); axA.set_yticklabels(tl)
axA.set_xlabel(r"$\varepsilon$", labelpad=1); axA.set_ylabel(r"$\varepsilon'$", labelpad=1)
axA.set_aspect("equal"); figA.tight_layout(pad=0.3)
figA.savefig(F_('figA_pairplane.pdf'))
