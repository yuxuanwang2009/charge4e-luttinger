"""Plot d mu/d n against Delta_4e for the homogeneous lattice SYK_4e solution
(t = 0.025 J, n = 0.5268757, beta J = 1200, 60x60 lattice, 8192 Matsubara frequencies)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = json.load(open(os.path.join(HERE, "..", "data", "compressibility_n0527.json")))
D = sorted(float(k) for k in d["dmudn"])
y = [d["dmudn"][k] for k in sorted(d["dmudn"], key=float)]
plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm"})
fig, ax = plt.subplots(figsize=(3.4, 2.5), constrained_layout=True)
ax.axhline(0, color="0.6", lw=0.8)
ax.plot(D, y, "o-", color="k", ms=3.5, lw=1, label=r"$\beta J=1200$")
ax.plot([0.40], [d["check_betaJ2400_D0.40"]], "s", mfc="none", mec="C3", ms=5, label=r"$\beta J=2400$")
ax.set_xlabel(r"$\Delta_{4e}/J$")
ax.set_ylabel(r"$\partial\mu/\partial n\ (J)$")
ax.legend(frameon=False, loc="lower left")
out = os.path.join(HERE, "..", "figures", "compressibility")
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=200)
