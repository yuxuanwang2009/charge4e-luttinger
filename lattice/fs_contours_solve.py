"""Re-solve the lattice SYK_4e model at t=0.025J, n=0.5268757 (beta J=1200, L=60, nf=8192, as scan_t0025.py)
and save Re Sigma(i w_0 -> 0, k) for Fermi-surface contours. Warm start in Delta."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from syk4e_solver import SYK4e
N = 0.5268757; Ds = [0.0, 0.2, 0.3, 0.35, 0.4]
s = SYK4e(t=0.025, J=1.0, D=0.0, beta=1200.0, L=60, nf=8192)
out = {}
for D in Ds:
    s.D = D; s.solve(n_target=N, mix=0.5, tol=1e-9, max_iter=800, verbose=False)
    S = s.Sig; x = s.wn[:3]**2; y = S[:3].real
    l = [x[1]*x[2]/((x[0]-x[1])*(x[0]-x[2])), x[0]*x[2]/((x[1]-x[0])*(x[1]-x[2])), x[0]*x[1]/((x[2]-x[0])*(x[2]-x[1]))]
    ReS0 = l[0]*y[0] + l[1]*y[1] + l[2]*y[2]
    I2D, I2J = s.I2_tau()
    out["%.2f" % D] = dict(mu=float(s.mu), ReS0=ReS0.tolist(), I2=float(I2D+I2J), n=float(s.density(s.mu)))
    print(D, out["%.2f" % D]['I2'], flush=True)
json.dump(dict(t=0.025, beta=1200.0, L=60, nf=8192, n=N, data=out), open(os.path.join(HERE, '..', 'data', 'fs_contours_t0025.json'), 'w'))
