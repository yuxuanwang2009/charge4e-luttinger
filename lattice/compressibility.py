"""Compressibility, mu(n) hysteresis and bistability of the homogeneous lattice SYK_4e solution.
t = 0.025 J, J = 1, beta J = 1200, L = 60, nf = 8192 unless a chain says otherwise.
Usage: python compressibility.py <chain_id> <outdir>
Each chain is an independent warm-started sequence of fixed-density solves; one JSON line per solve.
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from syk4e_solver import SYK4e

N0 = 0.5268757
T, BETA, L, NF = 0.025, 1200.0, 60, 8192
TOL, MAXIT, MIX = 1e-9, 1500, 0.5

run1_D = [round(0.05 * i, 3) for i in range(8)] + [round(0.36 + 0.01 * i, 3) for i in range(7)]  # 0..0.35, 0.36..0.42
run3_up = [round(0.400 + 0.002 * i, 3) for i in range(16)]   # 0.400 .. 0.430
run3_dn = run3_up[::-1]
ramp = lambda Dmax: [round(x, 3) for x in np.arange(0.0, Dmax - 1e-9, 0.05)]  # 0, 0.05, ... < Dmax
n_grid = [round(0.35 + 0.01 * i, 4) for i in range(41)]       # 0.35 .. 0.75


def chain_plan(cid):
    """list of (label, D, n, beta, nf) steps; a change of beta/nf means a new solver warm-started from the old one"""
    P = []
    if cid in ("r1_m2", "r1_0", "r1_p2", "r1_m4", "r1_p4"):
        dn = {"r1_m2": -0.002, "r1_0": 0.0, "r1_p2": 0.002, "r1_m4": -0.004, "r1_p4": 0.004}[cid]
        P = [("run1", D, N0 + dn, BETA, NF) for D in run1_D]
    elif cid == "r3_up":  # ramp to 0.40, sweep up to 0.43, then back down to 0.40
        P = [("ramp", D, N0, BETA, NF) for D in ramp(0.40)]
        P += [("run3_up", D, N0, BETA, NF) for D in run3_up]
        P += [("run3_down_a", D, N0, BETA, NF) for D in run3_dn[1:]]
    elif cid == "r3_dn":  # independent downward branch: ramp past the vanishing point to 0.45, then down 0.43 -> 0.40
        P = [("ramp", D, N0, BETA, NF) for D in ramp(0.45) + [0.45]]
        P += [("run3_down_b", D, N0, BETA, NF) for D in run3_dn]
    elif cid == "r4":  # beta doubled at Delta = 0.40 on L = 60
        P = [("ramp", D, N0, BETA, NF) for D in ramp(0.40) + [0.40]]
        P += [("run4", 0.40, N0 + dn, 2 * BETA, 2 * NF) for dn in (0.0, 0.002, -0.002)]
    elif cid.startswith("r2_"):  # r2_<D>_<up|down>
        _, Ds, direc = cid.split("_")
        D = float(Ds)
        ns = n_grid if direc == "up" else n_grid[::-1]
        P = [("ramp", d, ns[0], BETA, NF) for d in ramp(D)]
        P += [("run2_" + direc, D, n, BETA, NF) for n in ns]
    else:
        raise ValueError(cid)
    return P


def record(s, label, cid, n_target, wall):
    Gt = s.G_tau_r(s.mu)
    I2D, I2J = s.I2_tau(Gt)
    fs = s.fs_counts()
    n = float(s.density(s.mu))
    I2 = float(I2D + I2J)
    return dict(chain=cid, label=label, D=float(s.D), n_target=float(n_target), n=n, mu=float(s.mu),
                beta=float(s.beta), nf=int(s.nf), L=int(s.L), t=float(s.t),
                n_iter=int(s.n_iter), last_diff=float(s.last_diff), converged=bool(s.last_diff < TOL),
                I2_tau=I2, I2_tau_D=float(I2D), V_FS=n - I2,
                V_grid_w0=float(fs["V_grid_w0"]), V_area_w0=float(fs["V_area_w0"]),
                G_half_r0=float(Gt[s.M // 2, 0, 0]), wall_s=wall)


def main():
    cid, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    fn = os.path.join(outdir, f"chain_{cid}.jsonl")
    s = None
    with open(fn, "w") as f:
        for (label, D, n, beta, nf) in chain_plan(cid):
            if s is None:
                s = SYK4e(t=T, J=1.0, D=D, beta=beta, L=L, nf=nf)
            elif s.beta != beta or s.nf != nf:
                s2 = SYK4e(t=T, J=1.0, D=D, beta=beta, L=L, nf=nf)
                s2.load_guess(other=s)
                s = s2
            s.D = D
            t0 = time.time()
            s.solve(n_target=n, mix=MIX, tol=TOL, max_iter=MAXIT, verbose=False)
            rec = record(s, label, cid, n, time.time() - t0)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(cid, label, D, n, rec["mu"], rec["V_FS"], rec["n_iter"], flush=True)


if __name__ == "__main__":
    main()
