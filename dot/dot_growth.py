"""Local SYK_4e dot: growth of the spectral asymmetry with tau at small mu, for several Delta/J.
r(tau) = G(tau)/G(beta - tau) = A_+/A_- ; ln r measures 2*theta_eff for small theta.
Linear prediction: theta_eff ~ tau^kappa, kappa = 1 - h, with ((J^2-3D^2)/(J^2+D^2)) cot(pi x/2)/(2x) = 1, h = 1/2 - x."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from local_syk4e import solve
mu = float(sys.argv[1]); Ds = [float(x) for x in sys.argv[2:]]
betas = [10, 40, 160, 640, 2560, 10240]; M = 2**19
out = {}
for D in Ds:
    prev = None
    for b in betas:
        tau, Gt, prev, it, diff = solve(mu, D, beta=b, M=M, prev=prev, iters=6000, tol=1e-10)
    taus = np.unique(np.round(np.logspace(0, np.log10(b / 4), 40) / b * M).astype(int))
    r = Gt[taus] / Gt[M - taus]
    out[str(D)] = dict(beta=b, tau=(taus * b / M).tolist(), r=r.tolist(), G=Gt[taus].tolist(), n=float(-Gt[-1]), iters=it, resid=float(diff))
    print(D, it, '%.1e' % diff, 'n=%.4f' % (-Gt[-1]), np.round(np.log(r[::8]), 4).tolist(), flush=True)
    json.dump(out, open(os.path.join(HERE, '..', 'data', f'dot_growth_mu{mu}.json'), 'w'))
