"""Collect chain_*.jsonl -> compressibility.json; dmu/dn, Maxwell construction, bistability; figure."""
import json, glob, sys, os
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "compress/results"
recs = []
for fn in sorted(glob.glob(os.path.join(src, "chain_*.jsonl"))):
    for line in open(fn):
        if line.strip():
            recs.append(json.loads(line))
N0 = 0.5268757
out = {"records": recs, "meta": dict(t=0.025, J=1.0, beta=1200.0, L=60, nf=8192, n0=N0, tol=1e-9)}

# ---------- run 1: centred difference ----------
def r1(cid):
    return {round(r["D"], 3): r for r in recs if r["chain"] == cid}
R = {k: r1(k) for k in ("r1_m4", "r1_m2", "r1_0", "r1_p2", "r1_p4")}
tab = []
for D in sorted(R["r1_0"]):
    row = dict(D=D, mu0=R["r1_0"][D]["mu"], V_FS=R["r1_0"][D]["V_FS"], I2=R["r1_0"][D]["I2_tau"])
    if D in R["r1_m2"] and D in R["r1_p2"]:
        a, b = R["r1_m2"][D], R["r1_p2"][D]
        row["dmudn_2"] = (b["mu"] - a["mu"]) / (b["n"] - a["n"])
        row["mu_m2"], row["mu_p2"] = a["mu"], b["mu"]
        row["conv2"] = a["converged"] and b["converged"]
    if D in R["r1_m4"] and D in R["r1_p4"]:
        a, b = R["r1_m4"][D], R["r1_p4"][D]
        row["dmudn_4"] = (b["mu"] - a["mu"]) / (b["n"] - a["n"])
    row["conv0"] = R["r1_0"][D]["converged"]
    tab.append(row)
out["run1"] = tab

# ---------- run 2: mu(n), f(n), Maxwell ----------
def maxwell(n, mu):
    """equal-area construction on a single-valued, sorted mu(n) curve with one van der Waals loop.
    Returns (mu_c, n1, n2) or None if mu is monotonic."""
    d = np.diff(mu)
    if np.all(d >= 0):
        return None
    lo, hi = mu.min(), mu.max()
    # mu range of the loop: between local min and local max
    imax = np.where((d[:-1] > 0) & (d[1:] < 0))[0] + 1
    imin = np.where((d[:-1] < 0) & (d[1:] > 0))[0] + 1
    if len(imax) == 0 or len(imin) == 0:
        return dict(note="mu decreasing at an edge of the grid; loop not closed", mu_c=None)
    a, b = mu[imin[0]], mu[imax[0]]
    from scipy.interpolate import interp1d
    from scipy.optimize import brentq
    fine = np.linspace(n[0], n[-1], 20001)
    m = np.interp(fine, n, mu)
    def area(mc):
        s = np.sign(m - mc)
        idx = np.where(np.diff(s) != 0)[0]
        if len(idx) < 3:
            return np.nan, None, None
        n1, n2 = fine[idx[0]], fine[idx[-1]]
        sel = (fine >= n1) & (fine <= n2)
        return np.trapezoid(m[sel] - mc, fine[sel]), n1, n2
    lo_, hi_ = min(a, b) + 1e-12, max(a, b) - 1e-12
    try:
        mc = brentq(lambda x: area(x)[0], lo_, hi_)
    except Exception as e:
        return dict(note=f"no root: {e}", mu_c=None, mu_min=float(a), mu_max=float(b))
    _, n1, n2 = area(mc)
    return dict(mu_c=float(mc), n1=float(n1), n2=float(n2), mu_min=float(a), mu_max=float(b))

run2 = {}
for D in ("0.25", "0.30", "0.35", "0.40"):
    entry = {}
    for direc in ("up", "down"):
        rr = [r for r in recs if r["chain"] == f"r2_{D}_{direc}" and r["label"].startswith("run2")]
        rr.sort(key=lambda r: r["n"])
        if not rr:
            continue
        n = np.array([r["n"] for r in rr]); mu = np.array([r["mu"] for r in rr])
        f = np.concatenate([[0], np.cumsum(0.5 * (mu[1:] + mu[:-1]) * np.diff(n))])
        entry[direc] = dict(n=n.tolist(), mu=mu.tolist(), f=f.tolist(),
                            V_FS=[r["V_FS"] for r in rr], I2=[r["I2_tau"] for r in rr],
                            G_half=[r["G_half_r0"] for r in rr], converged=[r["converged"] for r in rr],
                            maxwell=maxwell(n, mu))
    # differences between branches
    if "up" in entry and "down" in entry:
        mu_u, mu_d = np.array(entry["up"]["mu"]), np.array(entry["down"]["mu"])
        if len(mu_u) == len(mu_d):
            dmu = mu_u - mu_d
            entry["hysteresis_n"] = [entry["up"]["n"][i] for i in np.where(np.abs(dmu) > 1e-5)[0]]
            entry["max_branch_dmu"] = float(np.max(np.abs(dmu)))
    run2[D] = entry
out["run2"] = run2

# ---------- run 3: branches ----------
br = {}
for lab in ("run3_up", "run3_down_a", "run3_down_b"):
    rr = sorted([r for r in recs if r["label"] == lab], key=lambda r: r["D"])
    br[lab] = [dict(D=r["D"], mu=r["mu"], V_FS=r["V_FS"], I2=r["I2_tau"], V_area=r["V_area_w0"],
                    G_half=r["G_half_r0"], conv=r["converged"], n_iter=r["n_iter"]) for r in rr]
out["run3"] = br

# ---------- run 4 ----------
r4 = {round(r["n_target"] - N0, 4): r for r in recs if r["label"] == "run4"}
if 0.002 in r4 and -0.002 in r4:
    a, b = r4[-0.002], r4[0.002]
    out["run4"] = dict(beta=b["beta"], nf=b["nf"], L=b["L"], dmudn=(b["mu"] - a["mu"]) / (b["n"] - a["n"]),
                       mu=[a["mu"], r4.get(0.0, {}).get("mu"), b["mu"]],
                       V_FS=[a["V_FS"], r4.get(0.0, {}).get("V_FS"), b["V_FS"]],
                       converged=[a["converged"], r4.get(0.0, {}).get("converged"), b["converged"]])
json.dump(out, open("compress/compressibility.json", "w"), indent=1)
print("records", len(recs))
