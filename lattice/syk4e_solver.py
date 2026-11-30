"""
Independent double-precision solver for the lattice SYK model with a charge-4e term
(Sec. III B of Gnezdilov & Wang draft, Eqs. (25)-(26)):

    G(iw_n, k)   = 1 / (i w_n + mu - eps_k - Sigma(iw_n, k)),   eps_k = -2t (cos kx + cos ky)
    Sigma(tau,r) = -J^2 G(tau,r)^2 G(-tau,r) - D^2 G(-tau,r)^3          (all lattice separations r)

Conventions: G(tau) = -<T c(tau) c^dag(0)>,  G(tau) = T sum_n e^{-i w_n tau} G(iw_n),
Sigma(iw_n) = int_0^beta dtau e^{i w_n tau} Sigma(tau). Density n counts both spins (0..2).

Design (not a port of the authors' code):
 * mirror symmetry kx->-kx, ky->-ky: arrays live on the quarter grid a,b = 0..L/2;
   k <-> r transforms are 2D type-I DCTs (exact for even functions on the L x L torus).
 * only positive Matsubara frequencies are stored (G(-iw) = G(iw)^*).
 * G(iw) -> G(tau): the first two high-frequency moments are subtracted analytically,
   m1/(iw) + m2(k)/(iw)^2 with m1 = 1, m2 = eps_k - mu, whose tau-transforms are
   -1/2 and (2 tau - beta)/4; the remainder ~ 1/(iw)^3 is summed by FFT. This gives the
   correct jump of G(tau) at tau = 0 (G(0+) - G(0-) = -1).
 * Sigma(tau) -> Sigma(iw): the jump c1 = -(S(0+)+S(beta-)) and the derivative jump
   c2 = S'(0+)+S'(beta-) are removed analytically (transforms c1/iw, c2/(iw)^2), and the
   C^1 antiperiodic remainder is integrated by the trapezoid rule via FFT.
 * density at fixed n: at every iteration mu is re-solved (secant) with Sigma frozen.
"""
import numpy as np
import scipy.fft as sfft
from scipy.special import polygamma
import time, json, os

WORKERS = int(os.environ.get("SYK_WORKERS", "6"))


def quarter_weights(L):
    Lh = L // 2
    w = np.full(Lh + 1, 2.0)
    w[0] = 1.0
    w[Lh] = 1.0
    return np.outer(w, w)  # sums to L^2


def step(e, tol=1e-12):
    """occupation of a k point with effective energy e at T=0: 1 below, 0 above, 1/2 exactly on the surface"""
    return np.where(e < -tol, 1.0, np.where(e > tol, 0.0, 0.5))


class SYK4e:
    def __init__(self, t=0.1, J=1.0, D=0.0, beta=300.0, L=120, nf=2048, M=None):
        assert L % 2 == 0
        self.t, self.J, self.D, self.beta, self.L, self.nf = t, J, D, beta, L, nf
        self.M = 2 * nf if M is None else M  # number of tau intervals on [0, beta)
        Lh = L // 2
        self.Lh = Lh
        k = 2 * np.pi * np.arange(Lh + 1) / L
        self.kq = k
        self.eps = -2 * t * (np.cos(k)[:, None] + np.cos(k)[None, :])  # (Lh+1, Lh+1)
        self.wq = quarter_weights(L)  # multiplicities, same for k and r
        self.wn = np.pi * (2 * np.arange(nf) + 1) / beta
        self.iw = 1j * self.wn
        self.tau = np.arange(self.M + 1) * beta / self.M
        self.dtau = beta / self.M
        self.SigJ = np.zeros((nf, Lh + 1, Lh + 1), complex)
        self.SigD = np.zeros((nf, Lh + 1, Lh + 1), complex)
        self.mu = None

    # ---------- basic objects ----------
    @property
    def Sig(self):
        return self.SigJ + self.SigD

    def kavg(self, X):
        """average over the full L x L Brillouin zone of a quarter-grid array (..., Lh+1, Lh+1)"""
        return np.tensordot(X, self.wq, axes=([-2, -1], [0, 1])) / self.L**2

    def rsum(self, X):
        """sum over all L x L lattice sites of a quarter-grid real-space array"""
        return np.tensordot(X, self.wq, axes=([-2, -1], [0, 1]))

    def G_iw(self, mu, Sig=None):
        Sig = self.Sig if Sig is None else Sig
        return 1.0 / (self.iw[:, None, None] + mu - self.eps[None] - Sig)

    def density_k(self, mu, Sig=None):
        """per-spin occupation n_sigma(k) with analytic 1/w^2 tail"""
        G = self.G_iw(mu, Sig)
        xi = self.eps - mu
        rem = G.real + xi[None] / self.wn[:, None, None] ** 2   # ~ a(k)/w^4
        s = 2.0 / self.beta * np.sum(rem, axis=0)
        # tail of the remainder beyond the grid: a(k) * sum_{n>=nf} 1/w_n^4, a from the last point
        a = rem[-1] * self.wn[-1] ** 4
        tail = (self.beta / np.pi) ** 4 * polygamma(3, self.nf + 0.5) / 96.0
        s = s + 2.0 / self.beta * a * tail
        return 0.5 + s - xi * self.beta / 4.0

    def density(self, mu, Sig=None):
        return 2.0 * self.kavg(self.density_k(mu, Sig))

    def solve_mu(self, n_target, mu0, Sig=None, tol=1e-12):
        """find mu with density(mu) = n_target at frozen Sigma (secant + bisection safeguard)"""
        f = lambda m: self.density(m, Sig) - n_target
        a, fa = mu0, f(mu0)
        step = 0.01
        b = mu0 + (step if fa < 0 else -step)
        fb = f(b)
        it = 0
        while fa * fb > 0 and it < 60:
            a, fa = b, fb
            step *= 1.6
            b = b + (step if fb < 0 else -step)
            fb = f(b)
            it += 1
        # now bracketed [a,b]; Illinois regula falsi
        lo, flo, hi, fhi = (a, fa, b, fb) if a < b else (b, fb, a, fa)
        side = 0
        for _ in range(100):
            m = (lo * fhi - hi * flo) / (fhi - flo)
            fm = f(m)
            if abs(fm) < tol:
                return m
            if fm * fhi > 0:
                hi, fhi = m, fm
                if side == -1:
                    flo /= 2
                side = -1
            else:
                lo, flo = m, fm
                if side == 1:
                    fhi /= 2
                side = 1
            if hi - lo < 1e-15:
                return m
        return m

    # ---------- transforms ----------
    def G_tau_r(self, mu):
        """G(tau_j, r) on j = 0..M (tau in [0+, beta-]) on the quarter real-space grid."""
        nf, M, beta = self.nf, self.M, self.beta
        G = self.G_iw(mu)
        xi = self.eps - mu
        R = G - 1.0 / self.iw[:, None, None] - xi[None] / self.iw[:, None, None] ** 2
        del G
        # third moment estimated from the last frequency: R ~ m3(k)/(iw)^3
        m3k = (R[-1] * self.iw[-1] ** 3).real
        R -= m3k[None] / self.iw[:, None, None] ** 3
        Rr = sfft.dctn(R, type=1, axes=(1, 2), workers=WORKERS) / self.L**2
        del R
        m3r = sfft.dctn(m3k, type=1) / self.L**2
        sh = Rr.shape[1:]
        Rr = Rr.reshape(nf, -1)
        buf = np.zeros((M, Rr.shape[1]), complex)
        buf[:nf] = Rr
        F = sfft.fft(buf, axis=0, workers=WORKERS)
        del buf
        j = np.arange(M)
        Rtau = np.empty((M + 1, Rr.shape[1]))
        Rtau[:M] = (2.0 / beta) * (np.exp(-1j * np.pi * j / M)[:, None] * F).real
        Rtau[M] = -Rtau[0]
        del F
        Rtau = Rtau.reshape((M + 1,) + sh)
        # analytic tail: m1(r) = delta_{r0}, m2(r) = -mu delta_{r0} - t delta_{|r|=1}
        m2 = np.zeros(sh)
        m2[0, 0] = -mu
        m2[1, 0] = m2[0, 1] = -self.t
        Gt = Rtau + ((2 * self.tau - beta) / 4.0)[:, None, None] * m2[None]
        Gt += (self.tau * (beta - self.tau) / 4.0)[:, None, None] * m3r[None]
        Gt[:, 0, 0] += -0.5
        return Gt

    def tau_to_iw(self, S):
        """S(tau_j, r), j = 0..M  ->  S(iw_n, r), n = 0..nf-1"""
        M, d, beta = self.M, self.dtau, self.beta
        sh = S.shape[1:]
        S = S.reshape(M + 1, -1)
        c1 = -(S[0] + S[M])
        d0 = (-25 * S[0] + 48 * S[1] - 36 * S[2] + 16 * S[3] - 3 * S[4]) / (12 * d)
        dM = (25 * S[M] - 48 * S[M - 1] + 36 * S[M - 2] - 16 * S[M - 3] + 3 * S[M - 4]) / (12 * d)
        c2 = d0 + dM
        Q = S[:M] - (-0.5 * c1[None]) - ((2 * self.tau[:M] - beta) / 4.0)[:, None] * c2[None]
        j = np.arange(M)
        F = sfft.ifft(Q * np.exp(1j * np.pi * j / M)[:, None], axis=0, workers=WORKERS) * M
        out = d * F[: self.nf] + c1[None] / self.iw[:, None] + c2[None] / self.iw[:, None] ** 2
        return out.reshape((self.nf,) + sh)

    def r_to_k(self, Sr):
        return sfft.dctn(Sr, type=1, axes=(1, 2), workers=WORKERS)

    def new_sigma(self, mu):
        Gt = self.G_tau_r(mu)
        Gm = -Gt[::-1]  # G(-tau_j) = -G(beta - tau_j)
        SJt = -self.J**2 * Gt**2 * Gm
        SDt = -self.D**2 * Gm**3
        SJ = self.r_to_k(self.tau_to_iw(SJt)) if self.J != 0 else np.zeros_like(self.SigJ)
        SD = self.r_to_k(self.tau_to_iw(SDt)) if self.D != 0 else np.zeros_like(self.SigD)
        return SJ, SD, Gt

    # ---------- self-consistency ----------
    def solve(self, mu=None, n_target=None, mix=0.5, tol=1e-9, max_iter=400, verbose=True, min_iter=3):
        assert (mu is None) != (n_target is None) or (mu is not None)
        if mu is None:
            mu = self.mu if self.mu is not None else 0.0
        hist = []
        t0 = time.time()
        for it in range(max_iter):
            if n_target is not None:
                mu = self.solve_mu(n_target, mu)
            SJ, SD, _ = self.new_sigma(mu)
            dJ = np.max(np.abs(SJ - self.SigJ))
            dD = np.max(np.abs(SD - self.SigD))
            diff = max(dJ, dD)
            self.SigJ = (1 - mix) * self.SigJ + mix * SJ
            self.SigD = (1 - mix) * self.SigD + mix * SD
            hist.append(diff)
            if verbose and (it % 10 == 0 or diff < tol):
                print(f"  it {it:3d} diff {diff:.3e} mu {mu:.10f}  ({time.time()-t0:.0f}s)", flush=True)
            if diff < tol and it >= min_iter:
                break
        if n_target is not None:
            mu = self.solve_mu(n_target, mu)
        self.mu = mu
        self.n_iter = it + 1
        self.last_diff = diff
        return mu

    # ---------- observables ----------
    def fs_counts(self, fine=10):
        """Fermi-surface volume (both spins, fraction of BZ x 2) by several estimators."""
        mu = self.mu
        S = self.Sig
        out = {}
        # (a) authors' proxy: eps + Re Sigma(i w_0) - mu < 0 counted on the grid
        e0 = self.eps + S[0].real - mu
        out["V_grid_w0"] = 2 * self.kavg(step(e0))
        # (b) Re Sigma extrapolated to w = 0: quadratic polynomial in w^2 through w_0, w_1, w_2
        x = self.wn[:3] ** 2
        y = S[:3].real
        # Lagrange at x = 0
        l0 = x[1] * x[2] / ((x[0] - x[1]) * (x[0] - x[2]))
        l1 = x[0] * x[2] / ((x[1] - x[0]) * (x[1] - x[2]))
        l2 = x[0] * x[1] / ((x[2] - x[0]) * (x[2] - x[1]))
        ReS0 = l0 * y[0] + l1 * y[1] + l2 * y[2]
        e00 = self.eps + ReS0 - mu
        out["V_grid_w0extrap"] = 2 * self.kavg(step(e00))
        # (c) sub-grid area: Fourier-interpolate Re Sigma(k) to a fine grid (fine*L per axis)
        for key, ReSk in (("w0", S[0].real), ("w0extrap", ReS0)):
            Sr = sfft.dctn(ReSk, type=1) / self.L**2  # real-space Re Sigma(r) (quarter grid)
            nfine = fine * self.L // 2
            kf = (np.arange(nfine) + 0.5) * np.pi / nfine  # midpoints of (0, pi)
            a = np.arange(self.Lh + 1)
            wa = np.full(self.Lh + 1, 2.0)
            wa[0] = 1.0
            wa[-1] = 1.0  # Nyquist term: cos(k L/2) symmetric extension
            C = np.cos(np.outer(kf, a)) * wa[None]
            Sf = C @ Sr @ C.T
            ef = -2 * self.t * (np.cos(kf)[:, None] + np.cos(kf)[None, :]) + Sf - mu
            out["V_area_" + key] = 2 * np.mean(step(ef))
        return out

    def I2_matsubara(self, which="total"):
        """I2 = 2 T sum_{n in Z} int_k G(iw_n,k) d_{iw} Sigma(iw_n,k), central differences in w_n.
        d_{iw} = -i d_w;  dw between n+1 and n-1 is 4 pi T. Uses n = 0..nf-2 and their mirrors."""
        S = {"total": self.Sig, "J": self.SigJ, "D": self.SigD}[which]
        G = self.G_iw(self.mu)
        T = 1.0 / self.beta
        # extend to n = -1 via Sigma(-iw_0) = conj(Sigma(iw_0))
        Sext = np.concatenate([np.conj(S[:1]), S], axis=0)  # index 0 -> n=-1
        dS = -1j * (Sext[2:] - Sext[:-2]) / (4 * np.pi * T)  # for n = 0..nf-2
        term = G[: self.nf - 1] * dS
        # negative frequencies give the complex conjugate (G(-iw) dS(-iw) = conj(...))
        return 2 * T * 2 * self.kavg(term.real.sum(axis=0))

    def I2_tau(self, Gt=None):
        """I2 = 2 D^2 sum_r int_{-beta/2}^{beta/2} dtau tau G(tau,r)^4 (symmetric window),
        plus the J part -2 J^2 sum_r int tau G(tau)^2 G(-tau)^2 (identically zero on a symmetric window)."""
        if Gt is None:
            Gt = self.G_tau_r(self.mu)
        M = self.M
        assert M % 2 == 0
        h = M // 2
        tau = self.tau
        # positive half: tau in [0, beta/2]; negative half: tau-beta for tau in [beta/2, beta], G(tau - beta) = -G(tau)
        Gp = Gt[: h + 1]
        Gn = -Gt[h:]  # G(s) for s = tau - beta in [-beta/2, 0]
        sp = tau[: h + 1]
        sn = tau[h:] - self.beta
        from scipy.integrate import simpson
        def trap(y, x):  # composite Simpson (h = M/2 intervals, even when nf is even); O(dtau^4)
            return simpson(y, x=x, axis=0) if not getattr(self, "_use_trapezoid", False) else np.trapezoid(y, x, axis=0)
        fD = trap(sp[:, None, None] * Gp**4, sp) + trap(sn[:, None, None] * Gn**4, sn)
        I2D = 2 * self.D**2 * self.rsum(fD)
        Gm_p = -Gt[::-1][: h + 1]  # G(-s) for s in [0, beta/2]
        # for s<0, G(-s) = Gt at index j' with tau = -s in [0, beta/2]
        Gm_n = Gt[: h + 1][::-1]
        fJ = trap(sp[:, None, None] * Gp**2 * Gm_p**2, sp) + trap(sn[:, None, None] * Gn**2 * Gm_n**2, sn)
        I2J = -2 * self.J**2 * self.rsum(fJ)
        return I2D, I2J

    def summary(self):
        G0r = None
        out = dict(t=self.t, J=self.J, D=self.D, beta=self.beta, L=self.L, nf=self.nf, M=self.M, mu=self.mu,
                   n=self.density(self.mu), n_iter=self.n_iter, last_diff=float(self.last_diff))
        out.update(self.fs_counts())
        return out

    def save(self, fname, nkeep=None):
        nkeep = self.nf if nkeep is None else nkeep
        np.savez_compressed(fname, SigJ=self.SigJ[:nkeep], SigD=self.SigD[:nkeep], mu=self.mu,
                            params=json.dumps(dict(t=self.t, J=self.J, D=self.D, beta=self.beta, L=self.L, nf=self.nf, M=self.M)))

    def load_guess(self, fname=None, other=None):
        """warm start from a saved file or another solver (interpolating in frequency and lattice if needed)"""
        if other is not None:
            SJ, SD, mu, beta0 = other.SigJ, other.SigD, other.mu, other.beta
            L0 = other.L
        else:
            d = np.load(fname)
            SJ, SD, mu = d["SigJ"], d["SigD"], float(d["mu"])
            p = json.loads(str(d["params"]))
            beta0, L0 = p["beta"], p["L"]
        if L0 != self.L:  # go through real space, keep |r| <= min(L0,L)/2
            def relat(S):
                Sr = sfft.dctn(S, type=1, axes=(1, 2)) / L0**2
                m = min(L0, self.L) // 2
                out = np.zeros((S.shape[0], self.Lh + 1, self.Lh + 1), complex)
                out[:, : m + 1, : m + 1] = Sr[:, : m + 1, : m + 1]
                return sfft.dctn(out, type=1, axes=(1, 2))
            SJ, SD = relat(SJ), relat(SD)
        w0 = np.pi * (2 * np.arange(SJ.shape[0]) + 1) / beta0
        def interp(S):
            out = np.empty((self.nf,) + S.shape[1:], complex)
            flat = S.reshape(S.shape[0], -1)
            o = out.reshape(self.nf, -1)
            wmax = w0[-1]
            inside = self.wn <= wmax
            for c in range(flat.shape[1]):
                o[inside, c] = np.interp(self.wn[inside], w0, flat[:, c].real) + 1j * np.interp(self.wn[inside], w0, flat[:, c].imag)
            # beyond: 1/(iw) tail matched at wmax
            if (~inside).any():
                coef = flat[-1] * (1j * wmax)
                o[~inside] = coef[None] / (1j * self.wn[~inside, None])
            return out
        self.SigJ = interp(SJ) * (self.J != 0)
        self.SigD = interp(SD) * (self.D != 0)
        self.mu = mu
