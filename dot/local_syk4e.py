"""Local (t=0) SYK_4e dot, same Schwinger-Dyson equations as the paper's Eq. (SD2):
G(iw) = 1/(iw + mu - Sigma(iw)),  Sigma(tau) = -J^2 G(tau)^2 G(-tau) - D^2 G(-tau)^3.
Measures A_+/A_- = G(tau)/G(beta - tau) in the window 1/J << tau << beta.
Conformal analysis predicts A_+/A_- = const (any value) at D = 0 and -> 1 for D != 0.
Annealed in beta with adaptive mixing."""
import numpy as np, json

def solve(mu, D, J=1.0, beta=100.0, M=2**16, iters=20000, tol=1e-11, prev=None):
    j = np.arange(M + 1); tau = j * beta / M; dt = beta / M
    wn = np.pi * (2 * np.arange(M) + 1) / beta
    ph_t = np.exp(-1j * np.pi * np.arange(M) / M); ph_w = np.conj(ph_t)
    def w2t(Giw):
        s = ph_t * np.fft.fft(Giw - 1.0 / (1j * wn))
        Gt = np.empty(M + 1); Gt[:M] = (2.0 / beta) * s.real - 0.5; Gt[M] = -1.0 - Gt[0]
        return Gt
    def t2w(St):
        a = St[:M].copy(); a[0] *= 0.5
        return dt * (M * np.fft.ifft(a * ph_w) - 0.5 * St[M])
    if prev is None:
        Giw = 1.0 / (1j * wn + mu)
    else:
        w0, S0 = prev
        Sr = np.interp(wn, w0, S0.real)
        Si = np.where(wn <= w0[-1], np.interp(wn, w0, S0.imag), S0.imag[-1] * w0[-1] / wn)
        Giw = 1.0 / (1j * wn + mu - (Sr + 1j * Si))
    diff, mix = 1e9, 0.3
    for it in range(iters):
        Gt = w2t(Giw); Gm = -Gt[::-1]
        St = -J**2 * Gt**2 * Gm - D**2 * Gm**3
        Gnew = 1.0 / (1j * wn + mu - t2w(St))
        dnew = np.max(np.abs(Gnew - Giw))
        mix = max(mix * 0.7, 0.02) if dnew > diff else min(mix * 1.05, 0.6)
        diff = dnew; Giw = (1 - mix) * Giw + mix * Gnew
        if diff < tol: break
    Sig = 1j * wn + mu - 1.0 / Giw
    return tau, w2t(Giw), (wn, Sig), it, diff

def anneal(mu, D, betas, M=2**16):
    prev = None
    for b in betas:
        tau, Gt, prev, it, diff = solve(mu, D, beta=b, M=M, prev=prev)
    return b, tau, Gt, it, diff

if __name__ == "__main__":
    betas = [5, 10, 20, 40, 80, 160, 320, 640]; out = {}
    for mu in [0.0, 0.15]:
        for D in [0.0, 0.2, 0.4]:
            b, tau, Gt, it, diff = anneal(mu, D, betas)
            r = {}
            for s in [5, 10, 20, 40, 80]:
                i = int(round(s / b * (len(tau) - 1)))
                r[str(s)] = float(Gt[i] / Gt[len(tau) - 1 - i])
            out[f"mu={mu},D={D}"] = dict(beta=b, ratio=r, density_per_flavor_spin=float(-Gt[-1]), iters=it, resid=float(diff))
            print(mu, D, {k: round(v, 4) for k, v in r.items()}, "n=%.4f" % (-Gt[-1]), it, "%.1e" % diff, flush=True)
    json.dump(out, open("syk_conf/asym.json", "w"), indent=1)
