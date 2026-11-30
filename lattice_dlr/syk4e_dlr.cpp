// syk4e_dlr.cpp -- lattice SYK_4e solver on a discrete Lehmann representation (DLR) grid.
//
// Model (same as job_c4e/syk4e_solver.py):
//   G(iw,k)      = 1/(iw + mu - eps_k - Sigma(iw,k)),  eps_k = -2t(cos kx + cos ky)
//   Sigma(tau,r) = -J^2 G(tau,r)^2 G(-tau,r) - D^2 G(-tau,r)^3,  G(-tau) = -G(beta-tau)
// Conventions: G(tau) = -<T c(tau) c^dag>; G(tau) = sum_l g_l K(tau,w_l), K = -e^{-w tau}/(1+e^{-beta w});
//   G(iw) = sum_l g_l/(iw - w_l). Density n counts both spins. J = 1.
// Lattice: L x L torus, mirror-symmetric quarter grid (L/2+1)^2, k<->r by 2D type-I DCT (exact).
// Time/frequency: DLR with cutoff Lambda = beta*wmax and accuracy eps (Kaye, Chen, Parcollet, PRB 105, 235115
//   (2022)); the rank grows like log(Lambda) log(1/eps), so the cost grows only logarithmically with beta.
//
// usage: syk4e_dlr t beta n0 dn L wmax eps tol mix D1 D2 ...   (one JSON line per D on stdout)
//   for each D: solve at n0 (warm start from the previous D), then at n0+dn and n0-dn (from the n0 solution).
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>

typedef std::complex<double> cd;
typedef std::vector<double> vd;
typedef std::vector<cd> vc;
static const double PI = 3.14159265358979323846;

// ---------------- small dense linear algebra ----------------
template <class T> struct LU {   // LU with partial pivoting, n x n row-major
  int n = 0; std::vector<T> a; std::vector<int> p;
  void factor(const std::vector<T>& A, int n_) {
    n = n_; a = A; p.resize(n);
    for (int i = 0; i < n; i++) p[i] = i;
    for (int k = 0; k < n; k++) {
      int m = k; double best = std::abs(a[k * n + k]);
      for (int i = k + 1; i < n; i++) if (std::abs(a[i * n + k]) > best) { best = std::abs(a[i * n + k]); m = i; }
      if (m != k) { for (int j = 0; j < n; j++) std::swap(a[k * n + j], a[m * n + j]); std::swap(p[k], p[m]); }
      for (int i = k + 1; i < n; i++) {
        T f = a[i * n + k] / a[k * n + k]; a[i * n + k] = f;
        for (int j = k + 1; j < n; j++) a[i * n + j] -= f * a[k * n + j];
      }
    }
  }
  void solve(std::vector<T>& B, int ncol) const {   // A X = B, B row-major n x ncol, in place
    std::vector<T> X(B.size());
    for (int i = 0; i < n; i++) for (int c = 0; c < ncol; c++) X[(size_t)i * ncol + c] = B[(size_t)p[i] * ncol + c];
    for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) { T f = a[i * n + j]; for (int c = 0; c < ncol; c++) X[(size_t)i * ncol + c] -= f * X[(size_t)j * ncol + c]; }
    for (int i = n - 1; i >= 0; i--) {
      for (int j = i + 1; j < n; j++) { T f = a[i * n + j]; for (int c = 0; c < ncol; c++) X[(size_t)i * ncol + c] -= f * X[(size_t)j * ncol + c]; }
      T d = a[i * n + i]; for (int c = 0; c < ncol; c++) X[(size_t)i * ncol + c] /= d;
    }
    B.swap(X);
  }
};

// Householder QR of a full-rank m x n real matrix (row-major): least-squares solves and transposed solves
struct HQR {
  int m = 0, n = 0; std::vector<double> R; std::vector<std::vector<double>> V; std::vector<double> bh;
  void factor(std::vector<double> A, int m_, int n_) {
    m = m_; n = n_; V.clear(); bh.clear();
    for (int k = 0; k < n; k++) {
      double nr = 0; for (int i = k; i < m; i++) nr += A[i * n + k] * A[i * n + k]; nr = std::sqrt(nr);
      double a0 = A[k * n + k], al = a0 > 0 ? -nr : nr;
      std::vector<double> v(m, 0.0); v[k] = a0 - al; for (int i = k + 1; i < m; i++) v[i] = A[i * n + k];
      double vn = 0; for (int i = k; i < m; i++) vn += v[i] * v[i];
      double b = vn > 0 ? 2.0 / vn : 0.0;
      for (int j = k; j < n; j++) { double d = 0; for (int i = k; i < m; i++) d += v[i] * A[i * n + j]; d *= b; for (int i = k; i < m; i++) A[i * n + j] -= d * v[i]; }
      V.push_back(v); bh.push_back(b);
    }
    R.assign((size_t)n * n, 0.0);
    for (int i = 0; i < n; i++) for (int j = i; j < n; j++) R[i * n + j] = A[i * n + j];
  }
  // B: m x ncol (row-major) -> X: n x ncol least-squares solution
  void solve(const std::vector<double>& B, int ncol, std::vector<double>& X) const {
    std::vector<double> W(B);
    std::vector<double> d(ncol);
    for (int k = 0; k < n; k++) {
      std::fill(d.begin(), d.end(), 0.0);
      for (int i = k; i < m; i++) { double vi = V[k][i]; if (vi != 0) { const double* w = &W[(size_t)i * ncol]; for (int c = 0; c < ncol; c++) d[c] += vi * w[c]; } }
      for (int c = 0; c < ncol; c++) d[c] *= bh[k];
      for (int i = k; i < m; i++) { double vi = V[k][i]; if (vi != 0) { double* w = &W[(size_t)i * ncol]; for (int c = 0; c < ncol; c++) w[c] -= d[c] * vi; } }
    }
    X.assign((size_t)n * ncol, 0.0);
    for (int i = n - 1; i >= 0; i--) {
      double* x = &X[(size_t)i * ncol]; const double* w = &W[(size_t)i * ncol];
      for (int c = 0; c < ncol; c++) x[c] = w[c];
      for (int j = i + 1; j < n; j++) { double rij = R[i * n + j]; const double* xj = &X[(size_t)j * ncol]; for (int c = 0; c < ncol; c++) x[c] -= rij * xj[c]; }
      double rii = R[i * n + i]; for (int c = 0; c < ncol; c++) x[c] /= rii;
    }
  }
  // weights c (length m) with c^T b = f^T x(b) for the least-squares solution x(b): c = Q1 R^{-T} f
  std::vector<double> tweights(const std::vector<double>& f) const {
    std::vector<double> y(m, 0.0);
    for (int i = 0; i < n; i++) { double s = f[i]; for (int j = 0; j < i; j++) s -= R[j * n + i] * y[j]; y[i] = s / R[i * n + i]; }
    for (int k = n - 1; k >= 0; k--) { double d = 0; for (int i = k; i < m; i++) d += V[k][i] * y[i]; d *= bh[k]; for (int i = k; i < m; i++) y[i] -= d * V[k][i]; }
    return y;
  }
};

// ---------------- DLR construction ----------------
struct Tau { double x, xr; };   // tau/beta stored with 1 - tau/beta, so both ends keep full relative precision
static inline double cj(double x) { return x; }
static inline cd cj(cd x) { return std::conj(x); }
static inline double kern(const Tau& t, double w) {
  if (w >= 0) return -std::exp(-w * t.x) / (1.0 + std::exp(-w));
  return -std::exp(w * t.xr) / (1.0 + std::exp(w));
}
static inline double fermi(double w) { return w >= 0 ? std::exp(-w) / (1.0 + std::exp(-w)) : 1.0 / (1.0 + std::exp(w)); }
static vd cheb_nodes(double a, double b, int p) {
  vd x(p);
  for (int i = 0; i < p; i++) x[i] = 0.5 * (a + b) + 0.5 * (b - a) * std::cos(PI * (2 * i + 1) / (2.0 * p));
  return x;
}
// pivoted modified Gram-Schmidt on the columns of an m x n column-major matrix; returns the chosen columns
template <class T> static std::vector<int> pivoted_gs(std::vector<T> A, int m, int n, double eps, int rmax) {
  std::vector<double> nrm(n); double n0 = 0;
  for (int j = 0; j < n; j++) { double s = 0; for (int i = 0; i < m; i++) s += std::norm(A[(size_t)j * m + i]); nrm[j] = s; n0 = std::max(n0, s); }
  std::vector<int> piv; std::vector<std::vector<T>> Q; std::vector<char> used(n, 0);
  for (int k = 0; k < rmax; k++) {
    int jb = -1; double best = -1;
    for (int j = 0; j < n; j++) if (!used[j] && nrm[j] > best) { best = nrm[j]; jb = j; }
    if (jb < 0 || std::sqrt(best) <= eps * std::sqrt(n0)) break;
    used[jb] = 1; piv.push_back(jb);
    std::vector<T> q(A.begin() + (size_t)jb * m, A.begin() + (size_t)(jb + 1) * m);
    for (int pass = 0; pass < 2; pass++)
      for (auto& qq : Q) { T d = 0; for (int i = 0; i < m; i++) d += cj(qq[i]) * q[i]; for (int i = 0; i < m; i++) q[i] -= d * qq[i]; }
    double s = 0; for (int i = 0; i < m; i++) s += std::norm(q[i]); s = std::sqrt(s);
    for (int i = 0; i < m; i++) q[i] /= s;
    for (int j = 0; j < n; j++) if (!used[j]) {
      T* c = &A[(size_t)j * m]; T d = 0;
      for (int i = 0; i < m; i++) d += cj(q[i]) * c[i];
      double ss = 0; for (int i = 0; i < m; i++) { c[i] -= d * q[i]; ss += std::norm(c[i]); }
      nrm[j] = ss;
    }
    Q.push_back(q);
  }
  return piv;
}
struct DLR {
  int r = 0; double Lam = 0; vd w; std::vector<Tau> tau; std::vector<long long> nm;
  void build(double Lam_, double eps, int p = 24) {
    Lam = Lam_;
    vd wf; std::vector<std::pair<double, double>> pan; pan.push_back({0, 1});
    for (double a = 1; a < Lam; a *= 2) pan.push_back({a, std::min(2 * a, Lam)});
    for (auto& q : pan) for (double x : cheb_nodes(q.first, q.second, p)) { wf.push_back(x); wf.push_back(-x); }
    std::vector<Tau> tf; double a = 0.5;
    while (a > 0.1 / Lam) a /= 2;
    std::vector<std::pair<double, double>> tp; tp.push_back({0, a});
    for (double b = a; b < 0.5; b *= 2) tp.push_back({b, 2 * b});
    for (auto& q : tp) for (double x : cheb_nodes(q.first, q.second, p)) { tf.push_back({x, 1 - x}); tf.push_back({1 - x, x}); }
    int nt = tf.size(), nw = wf.size();
    std::vector<double> A((size_t)nt * nw);
    for (int j = 0; j < nw; j++) for (int i = 0; i < nt; i++) A[(size_t)j * nt + i] = kern(tf[i], wf[j]);
    std::vector<int> cols = pivoted_gs(A, nt, nw, eps, 1000);
    r = cols.size(); w.resize(r);
    for (int l = 0; l < r; l++) w[l] = wf[cols[l]];
    std::sort(w.begin(), w.end());
    std::vector<double> B((size_t)r * nt);
    for (int i = 0; i < nt; i++) for (int l = 0; l < r; l++) B[(size_t)i * r + l] = kern(tf[i], w[l]);
    std::vector<int> rows = pivoted_gs(B, r, nt, 0.0, r);
    tau.clear(); for (int i : rows) tau.push_back(tf[i]);
    std::sort(tau.begin(), tau.end(), [](const Tau& u, const Tau& v) { return u.x < v.x; });
    std::vector<long long> nc;
    const int NC = getenv("SYK_NC") ? atoi(getenv("SYK_NC")) : 1024, NO = getenv("SYK_NO") ? atoi(getenv("SYK_NO")) : 128;
    for (long long n = -NC; n < NC; n++) nc.push_back(n);
    for (double b = NC; b < 4 * Lam; b *= 2)
      for (int i = 0; i < NO; i++) { long long n = (long long)std::llround(b * std::pow(2.0, i / (double)NO)); nc.push_back(n); nc.push_back(-n - 1); }
    std::sort(nc.begin(), nc.end()); nc.erase(std::unique(nc.begin(), nc.end()), nc.end());
    std::vector<cd> C((size_t)r * nc.size());
    for (size_t i = 0; i < nc.size(); i++) for (int l = 0; l < r; l++) C[i * r + l] = 1.0 / (cd(0, (2 * nc[i] + 1) * PI) - w[l]);
    std::vector<int> mr = pivoted_gs(C, r, nc.size(), 0.0, r);
    nm.clear(); for (int i : mr) nm.push_back(nc[i]);
    std::sort(nm.begin(), nm.end());
  }
};

// ---------------- the lattice model ----------------
struct Model {
  double t, J = 1, D = 0, beta; int L, Lh, K;
  DLR dlr; int r;
  vd eps, wq, Ct;                 // eps_k, multiplicities, DCT-I matrix Ct[a*N+c] = w_c cos(pi a c/Lh)
  vc iw, Mm;                      // i w_m at the Matsubara nodes; Mm[m*r+l] = 1/(i w_m - w_l/beta)
  LU<cd> luM; LU<double> luT;
  HQR qrM;                        // QR of [Re Mm; Im Mm]: real DLR coefficients from Matsubara data
  vd Kt, Ktr;                     // K(tau_i, w_l), K(beta - tau_i, w_l)
  vc cdens;                       // n_sigma(k) = Re sum_m cdens_m G(i w_m, k)
  vc Sig;                         // Sigma(i w_m, k), r x K
  double mu = 0; int n_iter = 0; double last_diff = 0; bool verbose = false; bool cold = false;

  void init(double t_, double beta_, int L_, double wmax, double epsdlr) {
    t = t_; beta = beta_; L = L_; Lh = L / 2; K = (Lh + 1) * (Lh + 1);
    dlr.build(beta * wmax, epsdlr); r = dlr.r;
    int N = Lh + 1; eps.resize(K); wq.resize(K); Ct.resize(N * N);
    for (int a = 0; a <= Lh; a++) for (int b = 0; b <= Lh; b++) {
      eps[a * N + b] = -2 * t * (std::cos(2 * PI * a / L) + std::cos(2 * PI * b / L));
      wq[a * N + b] = ((a == 0 || a == Lh) ? 1 : 2) * ((b == 0 || b == Lh) ? 1 : 2);
      Ct[a * N + b] = ((b == 0 || b == Lh) ? 1.0 : 2.0) * std::cos(PI * a * b / Lh);
    }
    iw.resize(r); Mm.resize(r * r);
    for (int m = 0; m < r; m++) iw[m] = cd(0, (2 * dlr.nm[m] + 1) * PI / beta);
    for (int m = 0; m < r; m++) for (int l = 0; l < r; l++) Mm[m * r + l] = 1.0 / (iw[m] - dlr.w[l] / beta);
    luM.factor(Mm, r);
    { vd A2((size_t)2 * r * r); for (int m = 0; m < r; m++) for (int l = 0; l < r; l++) { A2[m * r + l] = Mm[m * r + l].real(); A2[(r + m) * r + l] = Mm[m * r + l].imag(); }
      qrM.factor(A2, 2 * r, r); }
    Kt.resize(r * r); Ktr.resize(r * r);
    for (int i = 0; i < r; i++) for (int l = 0; l < r; l++) {
      Kt[i * r + l] = kern(dlr.tau[i], dlr.w[l]);
      Ktr[i * r + l] = kern(Tau{dlr.tau[i].xr, dlr.tau[i].x}, dlr.w[l]);
    }
    luT.factor(Kt, r);
    { vd f(r); for (int l = 0; l < r; l++) f[l] = fermi(dlr.w[l]);   // n_k = sum_m [Re cdens_m Re G_m + Im cdens_m Im G_m]
      vd c = qrM.tweights(f); cdens.resize(r); for (int m = 0; m < r; m++) cdens[m] = cd(c[m], c[r + m]); }
    Sig.assign((size_t)r * K, 0.0);
  }
  template <class T> void dct2(std::vector<T>& X, int nrow, double scale) const {   // X <- C X C^T * scale, per row
    int N = Lh + 1; std::vector<T> tmp(N * N), out(N * N);
    for (int q = 0; q < nrow; q++) {
      T* x = &X[(size_t)q * K];
      for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) { T s = 0; for (int c = 0; c < N; c++) s += Ct[a * N + c] * x[c * N + b]; tmp[a * N + b] = s; }
      for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) { T s = 0; for (int c = 0; c < N; c++) s += tmp[a * N + c] * Ct[b * N + c]; out[a * N + b] = s * scale; }
      std::copy(out.begin(), out.end(), x);
    }
  }
  double density(double m_) const {
    double s = 0;
    for (int k = 0; k < K; k++) {
      cd acc = 0;
      double a = 0;
      for (int m = 0; m < r; m++) { cd g = 1.0 / (iw[m] + m_ - eps[k] - Sig[(size_t)m * K + k]); a += cdens[m].real() * g.real() + cdens[m].imag() * g.imag(); }
      s += wq[k] * a;
    }
    return 2 * s / (L * (double)L);
  }
  double solve_mu(double n_target, double mu0) const {
    auto f = [&](double m) { return density(m) - n_target; };
    double a = mu0, fa = f(a), st = 0.01, b = mu0 + (fa < 0 ? st : -st), fb = f(b);
    for (int it = 0; fa * fb > 0 && it < 60; it++) { a = b; fa = fb; st *= 1.6; b += (fb < 0 ? st : -st); fb = f(b); }
    double lo = a, flo = fa, hi = b, fhi = fb; if (lo > hi) { std::swap(lo, hi); std::swap(flo, fhi); }
    int side = 0; double m = lo;
    for (int it = 0; it < 200; it++) {
      m = (lo * fhi - hi * flo) / (fhi - flo); double fm = f(m);
      if (std::abs(fm) < 1e-14) return m;
      if (fm * fhi > 0) { hi = m; fhi = fm; if (side == -1) flo /= 2; side = -1; }
      else { lo = m; flo = fm; if (side == 1) fhi /= 2; side = 1; }
      if (hi - lo < 1e-16 * std::max(1.0, std::abs(m))) return m;
    }
    return m;
  }
  void fitM(const vc& X, vd& g) const {   // X: r x K Matsubara values -> real DLR coefficients g: r x K
    vd B((size_t)2 * r * K);
    for (int m = 0; m < r; m++) for (int k = 0; k < K; k++) { B[(size_t)m * K + k] = X[(size_t)m * K + k].real(); B[(size_t)(r + m) * K + k] = X[(size_t)m * K + k].imag(); }
    qrM.solve(B, K, g);
  }
  void Gcoef_r(double m_, vd& gr) const {   // real-space DLR coefficients g_l(r)
    vc G((size_t)r * K);
    for (int m = 0; m < r; m++) for (int k = 0; k < K; k++) G[(size_t)m * K + k] = 1.0 / (iw[m] + m_ - eps[k] - Sig[(size_t)m * K + k]);
    if (verbose) {
      double gmx = 0; int im = 0, kk = 0;
      for (int m = 0; m < r; m++) for (int k = 0; k < K; k++) { double a = std::abs(G[(size_t)m * K + k]); if (a > gmx) { gmx = a; im = m; kk = k; } }
      cd sg = Sig[(size_t)im * K + kk];
      fprintf(stderr, "    max|G|=%.3e at n=%lld k=%d  w=%.3e  Sig=(%.6e,%.6e) mu-eps=%.6e\n", gmx, dlr.nm[im], kk, iw[im].imag(), sg.real(), sg.imag(), m_ - eps[kk]);
    }
    fitM(G, gr);
    dct2(gr, r, 1.0 / (L * (double)L));
  }
  void new_sigma(double m_, vc& Snew) const {
    vd gr; Gcoef_r(m_, gr);
    vd Gt((size_t)r * K, 0.0), Gb((size_t)r * K, 0.0);
    for (int i = 0; i < r; i++) for (int l = 0; l < r; l++) {
      double a = Kt[i * r + l], b = Ktr[i * r + l]; const double* g = &gr[(size_t)l * K];
      double* x = &Gt[(size_t)i * K]; double* y = &Gb[(size_t)i * K];
      for (int k = 0; k < K; k++) { x[k] += a * g[k]; y[k] += b * g[k]; }
    }
    vd S((size_t)r * K);
    for (size_t i = 0; i < S.size(); i++) { double gm = -Gb[i]; S[i] = -J * J * Gt[i] * Gt[i] * gm - D * D * gm * gm * gm; }
    luT.solve(S, K);
    dct2(S, r, 1.0);
    Snew.assign((size_t)r * K, 0.0);
    for (int m = 0; m < r; m++) for (int l = 0; l < r; l++) {
      cd a = Mm[m * r + l]; const double* s = &S[(size_t)l * K]; cd* o = &Snew[(size_t)m * K];
      for (int k = 0; k < K; k++) o[k] += a * s[k];
    }
  }
  // fixed point with adaptive linear mixing; Anderson acceleration (depth mA) only once diff < 1e-4,
  // and the history is reset whenever the residual grows.
  void solve(double n_target, double mix0, double tol, int max_iter) {
    if (!cold && getenv("SYK_NEWTON")) { if (newton(n_target, tol)) { mu = solve_mu(n_target, mu); return; } }
    // cold starts: adaptive linear mixing, Anderson only near convergence; warm starts: Anderson (depth 6) throughout
    vc Sn; std::vector<vc> Xh, Fh; const bool cl = cold || getenv("SYK_COLD"); const int mA = cl ? 5 : (getenv("SYK_MAW") ? atoi(getenv("SYK_MAW")) : 20); const double athr = cl ? 1e-4 : 1e300;
    double mix = mix0, prev = 1e300;
    for (int it = 0; it < max_iter; it++) {
      mu = solve_mu(n_target, mu);
      new_sigma(mu, Sn);
      double diff = 0; bool bad = !(mu == mu); vc F(Sig.size());
      for (size_t i = 0; i < Sig.size(); i++) { F[i] = Sn[i] - Sig[i]; double a = std::abs(F[i]); if (!(a == a)) bad = true; diff = std::max(diff, a); }
      if (bad) { fprintf(stderr, "NaN in iteration %d\n", it); exit(2); }
      last_diff = diff; n_iter = it + 1;
      if (verbose && (it % 10 == 0 || it < 40)) fprintf(stderr, "  it %d diff %.3e mu %.12f mix %.3f\n", it, diff, mu, mix);
      if (diff < tol && it >= 2) break;
      if (cl) { if (diff > prev) { mix = std::max(0.02, 0.5 * mix); Xh.clear(); Fh.clear(); } else mix = std::min(mix0, 1.1 * mix); }
      prev = diff;
      vc x = Sig; for (size_t i = 0; i < x.size(); i++) x[i] += mix * F[i];
      if (mA > 0 && diff < athr) {
        Xh.push_back(Sig); Fh.push_back(F);
        if ((int)Xh.size() > mA + 1) { Xh.erase(Xh.begin()); Fh.erase(Fh.begin()); }
        int h = Xh.size() - 1;
        if (h >= 1) {
          std::vector<double> A(h * h), b(h); std::vector<vc> dF(h);
          for (int j = 0; j < h; j++) { dF[j].resize(F.size()); for (size_t i = 0; i < F.size(); i++) dF[j][i] = F[i] - Fh[j][i]; }
          for (int p = 0; p < h; p++) {
            for (int q = 0; q < h; q++) { double s = 0; for (size_t i = 0; i < F.size(); i++) s += (std::conj(dF[p][i]) * dF[q][i]).real(); A[p * h + q] = s; }
            double s = 0; for (size_t i = 0; i < F.size(); i++) s += (std::conj(dF[p][i]) * F[i]).real(); b[p] = s;
          }
          for (int p = 0; p < h; p++) A[p * h + p] *= 1 + 1e-10;
          LU<double> lu; lu.factor(A, h); lu.solve(b, 1);
          for (int j = 0; j < h; j++) for (size_t i = 0; i < x.size(); i++) x[i] -= b[j] * ((Sig[i] - Xh[j][i]) + mix * dF[j][i]);
        }
      }
      Sig.swap(x);
    }
    mu = solve_mu(n_target, mu);
  }
  // Jacobian-free Newton-Krylov (GMRES) on F(Sig) = Sigma_new(Sig) - Sig, mu re-solved at fixed n inside F.
  // Robust against the near-marginal (soft) modes of the SYK fixed point at beta*J >> 1.
  double resid(double n_target, const vc& x, vc& F) {
    Sig = x; mu = solve_mu(n_target, mu); vc Sn; new_sigma(mu, Sn);
    F.resize(x.size()); double mx = 0;
    for (size_t i = 0; i < x.size(); i++) { F[i] = Sn[i] - x[i]; mx = std::max(mx, std::abs(F[i])); if (!(mx == mx)) return NAN; }
    return mx;
  }
  static double dotr(const vc& a, const vc& b) { double s = 0; for (size_t i = 0; i < a.size(); i++) s += (std::conj(a[i]) * b[i]).real(); return s; }
  bool newton(double n_target, double tol, int max_newton = 30, int mK = 40) {
    vc x = Sig, F; double mu0 = mu;
    double fm = resid(n_target, x, F);
    for (int it = 0; it < max_newton; it++) {
      last_diff = fm; n_iter = it;
      if (verbose) fprintf(stderr, "  newton %d max|F| %.3e mu %.12f\n", it, fm, mu);
      if (!(fm == fm)) return false;
      if (fm < tol) { Sig = x; return true; }
      double muF = mu;
      // GMRES for J d = -F
      double bn = std::sqrt(dotr(F, F));
      std::vector<vc> Vk; Vk.push_back(F); for (auto& v : Vk[0]) v *= -1.0 / bn;
      std::vector<std::vector<double>> H(mK + 1, std::vector<double>(mK, 0.0));
      std::vector<double> g(mK + 1, 0.0), cs(mK), sn(mK); g[0] = bn;
      int k = 0; double xn = std::sqrt(dotr(x, x));
      for (; k < mK; k++) {
        const vc& v = Vk[k];
        double e = 1e-7 * (1 + xn);
        vc xp = x; for (size_t i = 0; i < x.size(); i++) xp[i] += e * v[i];
        vc Fp; mu = muF; resid(n_target, xp, Fp);
        vc w(x.size()); for (size_t i = 0; i < x.size(); i++) w[i] = (Fp[i] - F[i]) / e;
        for (int j = 0; j <= k; j++) { double h = dotr(Vk[j], w); H[j][k] = h; for (size_t i = 0; i < w.size(); i++) w[i] -= h * Vk[j][i]; }
        double hn = std::sqrt(dotr(w, w)); H[k + 1][k] = hn;
        for (int j = 0; j < k; j++) { double a = cs[j] * H[j][k] + sn[j] * H[j + 1][k]; H[j + 1][k] = -sn[j] * H[j][k] + cs[j] * H[j + 1][k]; H[j][k] = a; }
        double den = std::hypot(H[k][k], H[k + 1][k]); cs[k] = H[k][k] / den; sn[k] = H[k + 1][k] / den;
        H[k][k] = den; H[k + 1][k] = 0; g[k + 1] = -sn[k] * g[k]; g[k] = cs[k] * g[k];
        if (std::abs(g[k + 1]) < 1e-3 * bn || hn < 1e-14) { k++; break; }
        for (auto& c : w) c /= hn; Vk.push_back(w);
      }
      std::vector<double> y(k, 0.0);
      for (int i = k - 1; i >= 0; i--) { double s = g[i]; for (int j = i + 1; j < k; j++) s -= H[i][j] * y[j]; y[i] = s / H[i][i]; }
      vc d(x.size(), 0.0); for (int j = 0; j < k; j++) for (size_t i = 0; i < d.size(); i++) d[i] += y[j] * Vk[j][i];
      // backtracking line search on max|F|
      double lam = 1; vc xn2, Fn; double fn = 0; bool ok = false;
      for (int ls = 0; ls < 8; ls++) {
        xn2 = x; for (size_t i = 0; i < x.size(); i++) xn2[i] += lam * d[i];
        mu = muF; fn = resid(n_target, xn2, Fn);
        if (fn == fn && fn < fm) { ok = true; break; }
        lam *= 0.5;
      }
      if (verbose) fprintf(stderr, "    gmres k=%d lam=%.3g\n", k, lam);
      if (!ok) { Sig = x; mu = muF; return false; }
      x = xn2; F = Fn; fm = fn;
    }
    Sig = x; (void)mu0; return fm < tol;
  }
  double Gat(const vd& gr, const Tau& tt, int kr) const { double s = 0; for (int l = 0; l < r; l++) s += kern(tt, dlr.w[l]) * gr[(size_t)l * K + kr]; return s; }
  // I2 = 2 D^2 sum_r int_{-beta/2}^{beta/2} tau G(tau,r)^4 = 2 D^2 beta^2 sum_r int_0^{1/2} x [G(x)^4 - G(1-x)^4] dx
  double I2(const vd& gr) const {
    static const double gx[8] = {0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438, 0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499};
    static const double gw[8] = {0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767, 0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541};
    std::vector<std::pair<double, double>> pan; double a = 0.5;
    while (a > 1e-3 / dlr.Lam) { pan.push_back({a / 2, a}); a /= 2; }
    pan.push_back({0, a});
    vd acc(K, 0.0), kl(r), kr(r);
    for (auto& q : pan) {
      double c = 0.5 * (q.first + q.second), h = 0.5 * (q.second - q.first);
      for (int s = -1; s <= 1; s += 2) for (int j = 0; j < 8; j++) {
        double x = c + s * h * gx[j]; Tau tl{x, 1 - x}, tr{1 - x, x};
        for (int l = 0; l < r; l++) { kl[l] = kern(tl, dlr.w[l]); kr[l] = kern(tr, dlr.w[l]); }
        for (int k = 0; k < K; k++) {
          double g1 = 0, g2 = 0; for (int l = 0; l < r; l++) { double g = gr[(size_t)l * K + k]; g1 += kl[l] * g; g2 += kr[l] * g; }
          acc[k] += gw[j] * h * x * (g1 * g1 * g1 * g1 - g2 * g2 * g2 * g2);
        }
      }
    }
    double s = 0; for (int k = 0; k < K; k++) s += wq[k] * acc[k];
    return 2 * D * D * beta * beta * s;
  }
  // Fermi-surface volume (both spins): count of eps_k + Re Sigma(i nu, k) - mu < 0 on a 10x finer k grid
  double Varea(double nu) const {
    vd S; fitM(Sig, S);
    vd ReS(K, 0.0);
    for (int l = 0; l < r; l++) { cd f = 1.0 / (cd(0, nu) - dlr.w[l] / beta); for (int k = 0; k < K; k++) ReS[k] += (S[(size_t)l * K + k] * f).real(); }
    vd Sr = ReS; dct2(Sr, 1, 1.0 / (L * (double)L));
    int nfine = 10 * L / 2, N = Lh + 1; vd Cf((size_t)nfine * N);
    for (int i = 0; i < nfine; i++) { double kf = (i + 0.5) * PI / nfine; for (int b = 0; b < N; b++) Cf[i * N + b] = ((b == 0 || b == Lh) ? 1.0 : 2.0) * std::cos(kf * b); }
    vd tmp((size_t)nfine * N, 0.0);
    for (int i = 0; i < nfine; i++) for (int b = 0; b < N; b++) { double s = 0; for (int c = 0; c < N; c++) s += Cf[i * N + c] * Sr[c * N + b]; tmp[i * N + b] = s; }
    double cnt = 0;
    for (int i = 0; i < nfine; i++) for (int j = 0; j < nfine; j++) {
      double s = 0; for (int b = 0; b < N; b++) s += tmp[i * N + b] * Cf[j * N + b];
      double e = -2 * t * (std::cos((i + 0.5) * PI / nfine) + std::cos((j + 0.5) * PI / nfine)) + s - mu;
      cnt += (e < 0) ? 1.0 : (e == 0 ? 0.5 : 0.0);
    }
    return 2 * cnt / ((double)nfine * nfine);
  }
};

// map Sigma(iw,k) of model A onto the Matsubara nodes of model B through A's DLR coefficients
static void transfer(const Model& A, Model& B) {
  vd S; A.fitM(A.Sig, S);
  B.Sig.assign((size_t)B.r * B.K, 0.0);
  for (int m = 0; m < B.r; m++) for (int l = 0; l < A.r; l++) {
    cd f = 1.0 / (B.iw[m] - A.dlr.w[l] / A.beta);
    for (int k = 0; k < B.K; k++) B.Sig[(size_t)m * B.K + k] += f * S[(size_t)l * A.K + k];
  }
  B.mu = A.mu;
}

int main(int argc, char** argv) {
  if (argc < 11) { fprintf(stderr, "usage: %s t beta n0 dn L wmax eps tol mix D1 [D2 ...]\n", argv[0]); return 1; }
  double t = atof(argv[1]), beta = atof(argv[2]), n0 = atof(argv[3]), dn = atof(argv[4]);
  int L = atoi(argv[5]); double wmax = atof(argv[6]), epsd = atof(argv[7]), tol = atof(argv[8]), mix = atof(argv[9]);
  auto T0 = std::chrono::steady_clock::now();
  Model M; M.init(t, beta, L, wmax, epsd);
  fprintf(stderr, "DLR: Lambda=%.3g eps=%.1e rank=%d built in %.2fs\n", beta * wmax, epsd, M.r,
          std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count());
  if (getenv("SYK_DUMP")) {
    FILE* f = fopen(getenv("SYK_DUMP"), "w");
    for (int l = 0; l < M.r; l++) fprintf(f, "%.17g %.17g %.17g %lld\n", M.dlr.w[l], M.dlr.tau[l].x, M.dlr.tau[l].xr, M.dlr.nm[l]);
    fclose(f); return 0;
  }
  if (getenv("SYK_TEST")) {
    double m = getenv("SYK_TMU") ? atof(getenv("SYK_TMU")) : -0.2, ex = 0;
    for (int k = 0; k < M.K; k++) ex += M.wq[k] * 1.0 / (std::exp(beta * (M.eps[k] - m)) + 1.0);
    ex *= 2.0 / (L * (double)L);
    fprintf(stderr, "free density: dlr %.15f exact %.15f\n", M.density(m), ex);
    vd gr; M.Gcoef_r(m, gr);
    double x = 0.3, e = M.eps[0] - m, Gex = -std::exp(-e * x * beta) / (1 + std::exp(-beta * e));
    // G(tau, r=0) exact = average over k
    double G0 = 0; for (int k = 0; k < M.K; k++) { double ek = M.eps[k] - m; G0 += M.wq[k] * (ek >= 0 ? -std::exp(-ek * x * beta) / (1 + std::exp(-beta * ek)) : -std::exp(ek * (1 - x) * beta) / (1 + std::exp(beta * ek))); }
    G0 /= (L * (double)L);
    fprintf(stderr, "G(0.3beta, r=0): dlr %.15f exact %.15f (k0 single %.6f)\n", M.Gat(gr, Tau{x, 1 - x}, 0), G0, Gex);
    return 0;
  }
  M.mu = -0.2; M.verbose = getenv("SYK_VERBOSE") != nullptr;
  {  // anneal in beta from ~50 (factor 4 per step) so the cold start lands on the right solution
    std::vector<double> bs; { double fa = getenv("SYK_AF") ? atof(getenv("SYK_AF")) : 4; for (double b = beta / fa; b > 1000; b /= fa) bs.push_back(b); }
    std::reverse(bs.begin(), bs.end());
    if (!bs.empty()) {
      M.D = atof(argv[10]);
      Model P; P.init(t, bs[0], L, wmax, epsd); P.mu = -0.2; P.D = M.D; P.cold = true;
      for (size_t i = 0; i < bs.size(); i++) {
        if (i > 0) { Model Q; Q.init(t, bs[i], L, wmax, epsd); Q.D = M.D; transfer(P, Q); P = Q; P.cold = false; }
        P.solve(n0, mix, tol, 3000);
        fprintf(stderr, "anneal beta=%.4g mu=%.12f iters=%d diff=%.2e\n", bs[i], P.mu, P.n_iter, P.last_diff);
      }
      transfer(P, M);
    } else M.cold = true;
  }
  for (int a = 10; a < argc; a++) {
    double D = atof(argv[a]); M.D = D;
    auto t1 = std::chrono::steady_clock::now();
    M.solve(n0, mix, tol, 3000); M.cold = false;
    vc Sig0 = M.Sig; double mu0 = M.mu; int it0 = M.n_iter; double d0 = M.last_diff;
    vd gr; M.Gcoef_r(mu0, gr);
    double I2 = M.I2(gr), Va = M.Varea(0.0), Vw = M.Varea(PI / beta), Ghalf = M.Gat(gr, Tau{0.5, 0.5}, 0), nchk = M.density(mu0);
    M.solve(n0 + dn, mix, tol, 3000); double mup = M.mu; int itp = M.n_iter;
    M.Sig = Sig0; M.mu = mu0;
    M.solve(n0 - dn, mix, tol, 3000); double mum = M.mu; int itm = M.n_iter;
    M.Sig = Sig0; M.mu = mu0;
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    printf("{\"t\": %.10g, \"beta\": %.10g, \"L\": %d, \"rank\": %d, \"D\": %.6g, \"n\": %.12g, \"mu\": %.15g, \"mu_p\": %.15g, \"mu_m\": %.15g, "
           "\"dmudn\": %.10g, \"n_iter\": [%d, %d, %d], \"last_diff\": %.3e, \"I2\": %.12g, \"V_n_minus_I2\": %.12g, \"V_area_0\": %.8g, "
           "\"V_area_w0\": %.8g, \"G_half_r0\": %.10g, \"wall_s\": %.3f}\n",
           t, beta, L, M.r, D, nchk, mu0, mup, mum, (mup - mum) / (2 * dn), it0, itp, itm, d0, I2, n0 - I2, Va, Vw, Ghalf, wall);
    fflush(stdout);
  }
  return 0;
}
