"""Finite-Delta_4e scan of the lattice SYK_4e model at t = 0.025 J (W = 8t = 0.2, W* = W^2/U),
n fixed at the paper's 0.5268757, beta = 1200 (beta W* = 48 at Delta = 0), L = 60, nf = 8192.
Warm start from the previous Delta. Records n, mu, Fermi-surface volume estimators, I_2 (tau and Matsubara)."""
import os, sys, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from syk4e_solver import SYK4e
N = 0.5268757
Ds = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0]
out = {}
s = SYK4e(t=0.025, J=1.0, D=0.0, beta=1200.0, L=60, nf=8192)
for D in Ds:
    t0 = time.time()
    s.D = D
    s.solve(n_target=N, mix=0.5, tol=1e-9, max_iter=800, verbose=False)
    fs = s.fs_counts()
    I2D, I2J = s.I2_tau()
    I2M = s.I2_matsubara()
    rec = dict(D=D, mu=float(s.mu), n=float(s.density(s.mu)), n_iter=int(s.n_iter), last_diff=float(s.last_diff),
               I2_tau=float(I2D + I2J), I2_tau_D=float(I2D), I2_mats=float(I2M),
               **{k: float(v) for k, v in fs.items()}, wall_s=time.time() - t0)
    out[str(D)] = rec
    print(json.dumps(rec), flush=True)
    json.dump(out, open(os.path.join(HERE, '..', 'data', 'scan_t0025.json'), 'w'), indent=1)
