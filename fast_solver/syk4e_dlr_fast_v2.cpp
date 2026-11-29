#include <functional>
#include <string>
// syk4e_dlr_fast.cpp -- faster drop-in replacement for syk4e_dlr_fmu2.cpp (same CLI, same JSONL, same model).
//
// Model (unchanged): G(iw,k) = 1/(iw + mu - eps_k - Sigma(iw,k)), eps_k = -2t(cos kx + cos ky),
// Sigma(tau,r) = -J^2 G(tau,r)^2 G(-tau,r) - D^2 G(-tau,r)^3, DLR in tau/iw, L x L torus, n counts both spins.
//
// What changed relative to fmu2 (see speedup_report.md):
//  1. k and r sums on the irreducible 1/8 wedge of the square lattice (kx <-> ky on top of the mirror quarter grid
//     used before): K = (L/2+1)(L/2+2)/2 = 231 instead of 441 points at L = 40. The 2D DCT-I acts on the wedge
//     as one K x K matrix (exact, same transform).
//  2. All r x r x K transforms (Matsubara fit by real QR, DCT, tau evaluation, tau->coefficient LU solve,
//     coefficient->Matsubara) are BLAS-3 calls (dgemm/dtrsm). The QR least-squares fit keeps the same
//     algorithm (Householder QR of [Re M; Im M]), applied as R^{-1} Q1^T with an explicitly formed Q1.
//  3. Anderson mixing in O(depth * N) per iteration (consecutive-difference form with an incrementally updated
//     Gram matrix; same affine subspace, same 1e-10 diagonal regularisation) instead of O(depth^2 * N).
//  4. Fixed-mu outer loop: secant slope reused across solves (dn/dmu from the previous solve), Sigma linearly
//     extrapolated in mu between outer steps (a failed extrapolated start is retried exactly as fmu2 would),
//     the dn solves start from mu0 +- dn*(dmu/dn) with Sigma extrapolated, and near the target density
//     (|n-n0| < 1e-5) the inner tolerance is tightened to tol/10 (never loosened), which removes the
//     noise-limited secant wandering seen in fmu2 (n(mu) noise ~5e-8 > ntol at tol = 1e-9).
//     Far from the target (|n-n0| > 1e-3, cold starts) the inner solves use an inexact-secant tolerance
//     min(1e-6, 1e-4|n-n0|); the outer loop only exits after an inner solve at tol (or tol/10), as before.
//  5. OpenMP over k / frequency blocks and in the DLR construction; all reductions use a fixed chunking so the
//     result does not depend on the thread count except through BLAS.
// Env switches: SYK_FAST_OUTER=0 disables item 4 (pure fmu2 outer logic); SYK_FAST_TIGHT=0 disables only the
// tolerance tightening; SYK_FAST_INEXACT=0 disables only the inexact cold-start tolerance; SYK_ANDERSON_OLD=1 uses the fmu2 O(depth^2 N) Anderson.
//
// v2 (merge of the large-L changes of dlr2/fmu3/syk4e_dlr_fmu7.cpp): SYK_MAXIT, SYK_AMIN, SYK_TFIX, SYK_SAVE,
// SYK_LOAD (state files in the fmu7 format: 6 doubles t beta D mu r K, then Sigma r x K complex on the mirror
// quarter grid K=(L/2+1)^2, k = a*(L/2+1)+b; v2 appends a DLR-node trailer that fmu7 ignores), the target beta as the last step-back anneal step (always on),
// SYK_AREG/SYK_ARESET, SYK_JAC/SYK_JACOUT/SYK_JACEPS (Arnoldi on the fixed-mu map; runs on the quarter grid unless
// SYK_GRID=wedge, so its eigenvalues include modes odd under kx<->ky), SYK_PROJ. SYK_GRID=quarter runs the whole
// solver on the quarter grid (no kx<->ky reduction), as fmu7.
// usage: syk4e_dlr_fast t beta n0 dn L wmax eps tol mix D1 D2 ... (one JSON line per D on stdout)
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef std::complex<double> cd;
typedef std::vector<double> vd;
typedef std::vector<cd> vc;
static const double PI = 3.14159265358979323846;

extern "C" {
void dgemm_(const char* ta, const char* tb, const int* m, const int* n, const int* k, const double* alpha, const double* a,
            const int* lda, const double* b, const int* ldb, const double* beta, double* c, const int* ldc);
void dtrsm_(const char* side, const char* uplo, const char* ta, const char* diag, const int* m, const int* n,
            const double* alpha, const double* a, const int* lda, double* b, const int* ldb);
}
// row-major C (M x N) = alpha op(A) op(B) + beta C
static void gemm_rm(bool tA, bool tB, int M, int N, int Kd, double alpha, const double* A, int lda, const double* B, int ldb,
                    double beta, double* C, int ldc) {
char a = tA ? 'T' : 'N', b = tB ? 'T' : 'N';
dgemm_(&b, &a, &N, &M, &Kd, &alpha, B, &ldb, A, &lda, &beta, C, &ldc);
}
// row-major X (n x ncol): X <- T^{-1} X for a row-major n x n triangular T. upper: T upper (else unit lower).
static void trsm_left_rm(bool upper, bool unit, int n, int ncol, const double* T, double* X) {
// column-major view: X_cm (ncol x n) = X^T, T_cm = T^T. Solve X_cm T^T = B_cm  -> side R; T^T is lower if T upper.
char side = 'R', uplo = upper ? 'L' : 'U', ta = 'N', dg = unit ? 'U' : 'N'; double one = 1.0;
dtrsm_(&side, &uplo, &ta, &dg, &ncol, &n, &one, T, &n, X, &ncol);
}
static bool env_on(const char* name, bool def) { const char* v = getenv(name); if (!v) return def; return atoi(v) != 0; }

// deterministic chunked reductions (independent of the OpenMP thread count)
static const int NCH = 64;
static int MAXIT = 3000; // inner iteration cap (SYK_MAXIT)
static double g_init_s = 0; static int g_init_n = 0; // time spent building DLR grids / model matrices
static inline void chunk_range(size_t n, int c, size_t& lo, size_t& hi) { lo = n * c / NCH; hi = n * (c + 1) / NCH; }

// ---------------- small dense linear algebra ----------------
template <class T> struct LU { // LU with partial pivoting, n x n row-major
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
void solve(std::vector<T>& B, int ncol) const { // A X = B, B row-major n x ncol, in place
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
struct Tau { double x, xr; }; // tau/beta stored with 1 - tau/beta, so both ends keep full relative precision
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
// pivoted modified Gram-Schmidt on the columns of an m x n column-major matrix; returns the chosen columns.
// Verbatim fmu2/fmu7 code (only an OpenMP pragma added on the independent column updates): the Matsubara-node
// selection has near-ties and is rounding-sensitive, so it must be the same code built with the same flags as fmu7
// for SYK_LOAD of fmu7 state files to sample Sigma at the same frequencies.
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
#pragma omp parallel for schedule(static)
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
#pragma omp parallel for schedule(static)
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
double t, J = 1, D = 0, beta; int L, Lh, N, K; // K = number of grid points (wedge 0 <= a <= b <= L/2, or quarter)
bool wedge = true;   // kx <-> ky reduction (false: mirror quarter grid as in fmu2/fmu7)
DLR dlr; int r;
std::vector<int> wa, wb; // wedge point -> (a, b)
vd eps, wq;              // eps_k and multiplicity of each wedge point on the L x L torus
vd Ct;                   // DCT-I matrix Ct[a*N+c] = w_c cos(pi a c/Lh)
vd Dw;                   // DCT-I on the wedge, K x K row-major (symmetric input -> symmetric output)
vc iw, Mm;               // i w_m at the Matsubara nodes; Mm[m*r+l] = 1/(i w_m - w_l/beta)
vd MmRI;                 // [Re Mm; Im Mm], 2r x r
LU<double> luT;          // LU of Kt (row pivoting as in fmu2)
HQR qrM;                 // QR of [Re Mm; Im Mm] (real DLR coefficients from Matsubara data)
vd Q1T, Rq;              // explicit Q1^T (r x 2r) and R (r x r) of qrM
vd Kt, Ktr, KtKtr;       // K(tau_i, w_l), K(beta - tau_i, w_l); stacked 2r x r
vc cdens;                // n_sigma(k) = Re sum_m cdens_m G(i w_m, k)
vc Sig;                  // Sigma(i w_m, k), r x K
double mu = 0; int n_iter = 0; double last_diff = 0; bool verbose = false; bool cold = false; bool hold_mu = false;
// outer-loop memory (item 4)
bool have_slope = false; double slope = 0;  // dn/dmu from the last secant
bool have_dS = false; vc dSdmu;             // dSigma/dmu from the widest converged secant pair
// work buffers
mutable vd bB, bg, bgr, bGG, bS, bSd, bSn;

void init(double t_, double beta_, int L_, double wmax, double epsdlr, int grid = -1) {
if (grid < 0) { const char* g = getenv("SYK_GRID"); wedge = !(g && std::string(g) == "quarter"); } else wedge = grid == 1;
auto T_init0 = std::chrono::steady_clock::now();
t = t_; beta = beta_; L = L_; Lh = L / 2; N = Lh + 1;
dlr.build(beta * wmax, epsdlr); r = dlr.r;
wa.clear(); wb.clear();
for (int a = 0; a <= Lh; a++) for (int b = (wedge ? a : 0); b <= Lh; b++) { wa.push_back(a); wb.push_back(b); }
K = wa.size(); eps.resize(K); wq.resize(K); Ct.resize(N * N);
for (int a = 0; a <= Lh; a++) for (int c = 0; c <= Lh; c++) Ct[a * N + c] = ((c == 0 || c == Lh) ? 1.0 : 2.0) * std::cos(PI * a * c / Lh);
for (int k = 0; k < K; k++) {
int a = wa[k], b = wb[k];
eps[k] = -2 * t * (std::cos(2 * PI * a / L) + std::cos(2 * PI * b / L));
wq[k] = ((a == 0 || a == Lh) ? 1 : 2) * ((b == 0 || b == Lh) ? 1 : 2) * ((wedge && a != b) ? 2 : 1);
}
Dw.assign((size_t)K * K, 0.0);
for (int p = 0; p < K; p++) for (int q = 0; q < K; q++) {
int a = wa[p], b = wb[p], c = wa[q], d = wb[q];
double v = Ct[a * N + c] * Ct[b * N + d]; if (wedge && c != d) v += Ct[a * N + d] * Ct[b * N + c];
Dw[(size_t)p * K + q] = v;
}
iw.resize(r); Mm.resize(r * r); MmRI.resize((size_t)2 * r * r);
for (int m = 0; m < r; m++) iw[m] = cd(0, (2 * dlr.nm[m] + 1) * PI / beta);
for (int m = 0; m < r; m++) for (int l = 0; l < r; l++) {
Mm[m * r + l] = 1.0 / (iw[m] - dlr.w[l] / beta);
MmRI[(size_t)m * r + l] = Mm[m * r + l].real(); MmRI[(size_t)(r + m) * r + l] = Mm[m * r + l].imag();
}
qrM.factor(MmRI, 2 * r, r);
{ // explicit Q1 = H_0 ... H_{r-1} [I; 0] (2r x r), stored transposed
int m2 = 2 * r; vd E((size_t)m2 * r, 0.0); for (int i = 0; i < r; i++) E[(size_t)i * r + i] = 1.0;
for (int k = r - 1; k >= 0; k--) {
const vd& v = qrM.V[k]; double bh = qrM.bh[k];
for (int j = 0; j < r; j++) { double d = 0; for (int i = k; i < m2; i++) d += v[i] * E[(size_t)i * r + j]; d *= bh; for (int i = k; i < m2; i++) E[(size_t)i * r + j] -= d * v[i]; }
}
Q1T.resize((size_t)r * m2); for (int i = 0; i < m2; i++) for (int j = 0; j < r; j++) Q1T[(size_t)j * m2 + i] = E[(size_t)i * r + j];
Rq = qrM.R;
}
Kt.resize(r * r); Ktr.resize(r * r); KtKtr.resize((size_t)2 * r * r);
for (int i = 0; i < r; i++) for (int l = 0; l < r; l++) {
Kt[i * r + l] = kern(dlr.tau[i], dlr.w[l]);
Ktr[i * r + l] = kern(Tau{dlr.tau[i].xr, dlr.tau[i].x}, dlr.w[l]);
KtKtr[(size_t)i * r + l] = Kt[i * r + l]; KtKtr[(size_t)(r + i) * r + l] = Ktr[i * r + l];
}
luT.factor(Kt, r);
{ vd f(r); for (int l = 0; l < r; l++) f[l] = fermi(dlr.w[l]);
vd c = qrM.tweights(f); cdens.resize(r); for (int m = 0; m < r; m++) cdens[m] = cd(c[m], c[r + m]); }
Sig.assign((size_t)r * K, 0.0);
g_init_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - T_init0).count(); g_init_n++;
}
// index of quarter-grid point (a, b) in this model's grid
int kidx(int a, int b) const { if (!wedge) return a * N + b; if (a > b) std::swap(a, b); return a * N - a * (a - 1) / 2 + (b - a); }
// SYK_PROJ: replace X by the Matsubara values of its real-DLR least-squares fit
void project(vc& X) const { vd g; fitM(X, g); vd Y((size_t)2 * r * K);
gemm_rm(false, false, 2 * r, K, r, 1.0, MmRI.data(), r, g.data(), K, 0.0, Y.data(), K);
const size_t off = (size_t)r * K;
#pragma omp parallel for schedule(static)
for (int m = 0; m < r; m++) for (int k = 0; k < K; k++) X[(size_t)m * K + k] = cd(Y[(size_t)m * K + k], Y[off + (size_t)m * K + k]); }
// X (nrow x K) <- X Dw^T * scale  (DCT-I on the wedge)
void dctw(const vd& X, vd& Y, int nrow, double scale) const {
Y.resize((size_t)nrow * K);
gemm_rm(false, true, nrow, K, K, scale, X.data(), K, Dw.data(), K, 0.0, Y.data(), K);
}
double density(double m_) const {
vd ak(K);
#pragma omp parallel for schedule(static)
for (int k = 0; k < K; k++) {
double a = 0;
for (int m = 0; m < r; m++) { cd g = 1.0 / (iw[m] + m_ - eps[k] - Sig[(size_t)m * K + k]); a += cdens[m].real() * g.real() + cdens[m].imag() * g.imag(); }
ak[k] = wq[k] * a;
}
double s = 0; for (int k = 0; k < K; k++) s += ak[k];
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
// stacked [Re X; Im X] (2r x K) -> real DLR coefficients g (r x K) by the QR least-squares solve g = R^{-1} Q1^T B
void fitB(const vd& B, vd& g) const {
g.resize((size_t)r * K);
gemm_rm(false, false, r, K, 2 * r, 1.0, Q1T.data(), 2 * r, B.data(), K, 0.0, g.data(), K);
trsm_left_rm(true, false, r, K, Rq.data(), g.data());
}
void fitM(const vc& X, vd& g) const {
vd B((size_t)2 * r * K);
#pragma omp parallel for schedule(static)
for (int m = 0; m < r; m++) for (int k = 0; k < K; k++) { B[(size_t)m * K + k] = X[(size_t)m * K + k].real(); B[(size_t)(r + m) * K + k] = X[(size_t)m * K + k].imag(); }
fitB(B, g);
}
void Gcoef_r(double m_, vd& gr) const { // real-space DLR coefficients g_l(r) on the wedge
vd& B = bB; B.resize((size_t)2 * r * K);
#pragma omp parallel for schedule(static)
for (int m = 0; m < r; m++) for (int k = 0; k < K; k++) {
cd g = 1.0 / (iw[m] + m_ - eps[k] - Sig[(size_t)m * K + k]);
B[(size_t)m * K + k] = g.real(); B[(size_t)(r + m) * K + k] = g.imag();
}
if (verbose) {
double gmx = 0; int im = 0, kk = 0;
for (int m = 0; m < r; m++) for (int k = 0; k < K; k++) { double a = std::abs(cd(B[(size_t)m * K + k], B[(size_t)(r + m) * K + k])); if (a > gmx) { gmx = a; im = m; kk = k; } }
cd sg = Sig[(size_t)im * K + kk];
fprintf(stderr, " max|G|=%.3e at n=%lld k=%d w=%.3e Sig=(%.6e,%.6e) mu-eps=%.6e\n", gmx, dlr.nm[im], kk, iw[im].imag(), sg.real(), sg.imag(), m_ - eps[kk]);
}
fitB(B, bg);
dctw(bg, gr, r, 1.0 / (L * (double)L));
}
void new_sigma(double m_, vc& Snew) const {
vd& gr = bgr; Gcoef_r(m_, gr);
vd& GG = bGG; GG.resize((size_t)2 * r * K);
gemm_rm(false, false, 2 * r, K, r, 1.0, KtKtr.data(), r, gr.data(), K, 0.0, GG.data(), K); // [G(tau_i); G(beta - tau_i)]
vd& S = bS; S.resize((size_t)r * K);
const double J2 = J * J, D2 = D * D; const size_t off = (size_t)r * K;
#pragma omp parallel for schedule(static)
for (int i = 0; i < r; i++) { // row i of the pivoted system holds tau_{p[i]}
const size_t src = (size_t)luT.p[i] * K, dst = (size_t)i * K;
for (int k = 0; k < K; k++) { double gt = GG[src + k], gm = -GG[off + src + k]; S[dst + k] = -J2 * gt * gt * gm - D2 * gm * gm * gm; }
}
trsm_left_rm(false, true, r, K, luT.a.data(), S.data()); // L (unit lower)
trsm_left_rm(true, false, r, K, luT.a.data(), S.data());  // U
vd& Sd = bSd; dctw(S, Sd, r, 1.0);
vd& Sn = bSn; Sn.resize((size_t)2 * r * K);
gemm_rm(false, false, 2 * r, K, r, 1.0, MmRI.data(), r, Sd.data(), K, 0.0, Sn.data(), K);
Snew.resize((size_t)r * K);
#pragma omp parallel for schedule(static)
for (int m = 0; m < r; m++) for (int k = 0; k < K; k++) Snew[(size_t)m * K + k] = cd(Sn[(size_t)m * K + k], Sn[off + (size_t)m * K + k]);
}
// ---- Anderson mixing, consecutive-difference form with incremental Gram matrix ----
struct Anderson {
int mA = 0; std::vector<vc> dX, dF; std::vector<std::vector<double>> Gm; vc Xp, Fp; bool hp = false;
void reset() { dX.clear(); dF.clear(); Gm.clear(); hp = false; }
};
static double dotr_chunked(const cd* a, const cd* b, size_t n) {
double part[NCH];
#pragma omp parallel for schedule(static)
for (int c = 0; c < NCH; c++) { size_t lo, hi; chunk_range(n, c, lo, hi); double s = 0; for (size_t i = lo; i < hi; i++) s += a[i].real() * b[i].real() + a[i].imag() * b[i].imag(); part[c] = s; }
double s = 0; for (int c = 0; c < NCH; c++) s += part[c]; return s;
}
// x already holds Sig + mix F; applies the Anderson correction in place
static void anderson_step(Anderson& A, const vc& Sg, const vc& F, double mix, vc& x, double areg = 1e-10) {
const size_t n = F.size();
if (A.hp) {
vc dx(n), df(n);
#pragma omp parallel for schedule(static)
for (long long i = 0; i < (long long)n; i++) { dx[i] = Sg[i] - A.Xp[i]; df[i] = F[i] - A.Fp[i]; }
if ((int)A.dX.size() == A.mA) { A.dX.erase(A.dX.begin()); A.dF.erase(A.dF.begin()); A.Gm.erase(A.Gm.begin()); for (auto& row : A.Gm) row.erase(row.begin()); }
A.dX.push_back(std::move(dx)); A.dF.push_back(std::move(df));
int h = A.dF.size(); const cd* dn = A.dF.back().data();
// new Gram row/column
std::vector<double> part((size_t)h * NCH);
#pragma omp parallel for schedule(static)
for (int c = 0; c < NCH; c++) { size_t lo, hi; chunk_range(n, c, lo, hi);
for (int j = 0; j < h; j++) { const cd* dj = A.dF[j].data(); double s = 0; for (size_t i = lo; i < hi; i++) s += dj[i].real() * dn[i].real() + dj[i].imag() * dn[i].imag(); part[(size_t)j * NCH + c] = s; } }
std::vector<double> row(h); for (int j = 0; j < h; j++) { double s = 0; for (int c = 0; c < NCH; c++) s += part[(size_t)j * NCH + c]; row[j] = s; }
for (int j = 0; j < h - 1; j++) A.Gm[j].push_back(row[j]);
A.Gm.push_back(row);
}
if (A.Xp.size() != n) { A.Xp.resize(n); A.Fp.resize(n); }
std::copy(Sg.begin(), Sg.end(), A.Xp.begin()); std::copy(F.begin(), F.end(), A.Fp.begin()); A.hp = true;
int h = A.dF.size(); if (h < 1) return;
std::vector<double> part((size_t)h * NCH);
#pragma omp parallel for schedule(static)
for (int c = 0; c < NCH; c++) { size_t lo, hi; chunk_range(n, c, lo, hi);
for (int j = 0; j < h; j++) { const cd* dj = A.dF[j].data(); double s = 0; for (size_t i = lo; i < hi; i++) s += dj[i].real() * F[i].real() + dj[i].imag() * F[i].imag(); part[(size_t)j * NCH + c] = s; } }
std::vector<double> Am((size_t)h * h), b(h);
for (int j = 0; j < h; j++) { double s = 0; for (int c = 0; c < NCH; c++) s += part[(size_t)j * NCH + c]; b[j] = s; }
for (int p = 0; p < h; p++) for (int q = 0; q < h; q++) Am[p * h + q] = A.Gm[p][q];
for (int p = 0; p < h; p++) Am[p * h + p] *= 1 + areg;
LU<double> lu; lu.factor(Am, h); lu.solve(b, 1);
std::vector<const cd*> px(h), pf(h); for (int j = 0; j < h; j++) { px[j] = A.dX[j].data(); pf[j] = A.dF[j].data(); }
#pragma omp parallel for schedule(static)
for (long long i = 0; i < (long long)n; i++) { cd s = 0; for (int j = 0; j < h; j++) s += b[j] * (px[j][i] + mix * pf[j][i]); x[i] -= s; }
}
// fmu2 Anderson (O(depth^2 N)), kept for A/B tests (SYK_ANDERSON_OLD=1)
static void anderson_old(std::vector<vc>& Xh, std::vector<vc>& Fh, int mA, const vc& Sg, const vc& F, double mix, vc& x, double areg = 1e-10) {
Xh.push_back(Sg); Fh.push_back(F);
if ((int)Xh.size() > mA + 1) { Xh.erase(Xh.begin()); Fh.erase(Fh.begin()); }
int h = Xh.size() - 1;
if (h >= 1) {
std::vector<double> A(h * h), b(h); std::vector<vc> dF(h);
for (int j = 0; j < h; j++) { dF[j].resize(F.size()); for (size_t i = 0; i < F.size(); i++) dF[j][i] = F[i] - Fh[j][i]; }
for (int p = 0; p < h; p++) {
for (int q = 0; q < h; q++) { double s = 0; for (size_t i = 0; i < F.size(); i++) s += (std::conj(dF[p][i]) * dF[q][i]).real(); A[p * h + q] = s; }
double s = 0; for (size_t i = 0; i < F.size(); i++) s += (std::conj(dF[p][i]) * F[i]).real(); b[p] = s;
}
for (int p = 0; p < h; p++) A[p * h + p] *= 1 + areg;
LU<double> lu; lu.factor(A, h); lu.solve(b, 1);
for (int j = 0; j < h; j++) for (size_t i = 0; i < x.size(); i++) x[i] -= b[j] * ((Sg[i] - Xh[j][i]) + mix * dF[j][i]);
}
}
// fixed point with adaptive linear mixing; Anderson acceleration (depth mA) only once diff < 1e-4 on cold starts,
// and the history is reset whenever the residual grows (cold starts). Stops when diff < tol_target; if
// tol_target < tol_accept, also stops after `patience` further iterations below tol_accept (stagnation guard).
void solve(double n_target, double mix0, double tol, int max_iter) { solve2(n_target, mix0, tol, tol, max_iter); }
void solve2(double n_target, double mix0, double tol_target, double tol_accept, int max_iter) {
if (!hold_mu && getenv("SYK_FMU")) { solve_fmu(n_target, mix0, tol_accept, max_iter); return; }
if (!hold_mu && !cold && getenv("SYK_NEWTON")) { if (newton(n_target, tol_accept)) { if (!hold_mu) mu = solve_mu(n_target, mu); return; } }
vc Sn; const bool cl = cold || getenv("SYK_COLD"); const int mA = cl ? 5 : (getenv("SYK_MAW") ? atoi(getenv("SYK_MAW")) : 20); const double athr = cl ? 1e-4 : 1e300;
const bool oldA = env_on("SYK_ANDERSON_OLD", false); const int patience = 60;
const bool proj = getenv("SYK_PROJ") != nullptr; double best = 1e300;
const double areg = getenv("SYK_AREG") ? atof(getenv("SYK_AREG")) : 1e-10, arst = getenv("SYK_ARESET") ? atof(getenv("SYK_ARESET")) : 0;
Anderson AA; AA.mA = mA; std::vector<vc> Xh, Fh;
double mix = mix0, prev = 1e300; int below = 0;
vc F(Sig.size()), x(Sig.size());
const double abort_thr = getenv("SYK_ABORT") ? atof(getenv("SYK_ABORT")) : 10.0;
for (int it = 0; it < max_iter; it++) {
if (!hold_mu) mu = solve_mu(n_target, mu);
new_sigma(mu, Sn);
const size_t n = Sig.size(); double pmax[NCH]; int pbad[NCH];
#pragma omp parallel for schedule(static)
for (int c = 0; c < NCH; c++) { size_t lo, hi; chunk_range(n, c, lo, hi); double d = 0; int bd = 0;
for (size_t i = lo; i < hi; i++) { F[i] = Sn[i] - Sig[i]; double a = std::abs(F[i]); if (!(a == a)) bd = 1; d = std::max(d, a); } pmax[c] = d; pbad[c] = bd; }
double diff = 0; bool bad = !(mu == mu); for (int c = 0; c < NCH; c++) { diff = std::max(diff, pmax[c]); if (pbad[c]) bad = true; }
if (bad) { fprintf(stderr, "NaN in iteration %d\n", it); last_diff = 1e300; n_iter = it + 1; return; }
last_diff = diff; n_iter = it + 1; if (!cold && it >= 50 && diff > abort_thr) { if (verbose) fprintf(stderr, " abort: diverging, diff %.2e at it %d\n", diff, it); last_diff = 1e300; return; }
if (verbose && (it % 10 == 0 || it < 40)) fprintf(stderr, " it %d diff %.3e mu %.12f mix %.3f\n", it, diff, mu, mix);
if (diff < tol_target && it >= 2) break;
if (diff < tol_accept && it >= 2 && ++below > patience) break;
if (!cl && arst > 0) { if (diff < best) best = diff; else if (diff > arst * best) { AA.reset(); Xh.clear(); Fh.clear(); mix = std::max(0.01, 0.5 * mix); best = diff; if (verbose) fprintf(stderr, " anderson reset at it %d, diff %.2e, mix %.3f\n", it, diff, mix); } }
if (cl) { if (diff > prev) { mix = std::max(0.02, 0.5 * mix); AA.reset(); Xh.clear(); Fh.clear(); } else mix = std::min(mix0, 1.1 * mix); }
prev = diff;
#pragma omp parallel for schedule(static)
for (long long i = 0; i < (long long)n; i++) x[i] = Sig[i] + mix * F[i];
if (mA > 0 && diff < athr) { if (oldA) anderson_old(Xh, Fh, mA, Sig, F, mix, x, areg); else anderson_step(AA, Sig, F, mix, x, areg); }
Sig.swap(x); if (proj) project(Sig);
}
if (!hold_mu) mu = solve_mu(n_target, mu);
}
bool inner_ok(double tol) const { double d = density(mu); return last_diff < 100 * tol && d == d; }
// fixed-mu mode (SYK_FMU): converge Sigma at fixed mu, then move mu by secant on n(mu) - n_target.
// As fmu2: steps capped at 0.02; a failed inner solve restores the last converged Sigma and halves the mu step
// (up to 6 times); a failure at the starting mu returns last_diff = 1e300. New (SYK_FAST_OUTER, default on):
// first step from the stored slope when available, Sigma extrapolated in mu (retried without on failure),
// inner tol tightened to tol/10 once |n - n0| < 1e-5.
void solve_fmu(double n_target, double mix0, double tol, int max_iter) {
hold_mu = true; int tot = 0;
const double ntol = getenv("SYK_FMU_NTOL") ? atof(getenv("SYK_FMU_NTOL")) : 1e-11, smax = 0.02;
const bool fast = env_on("SYK_FAST_OUTER", true), tight = fast && env_on("SYK_FAST_TIGHT", true);
const bool inexact = fast && env_on("SYK_FAST_INEXACT", true);
const double tight_thr = 1e-5, tight_fac = 0.1;
// inner tolerance for a step whose density error is about |f|: tol/10 near the target, tol in between, and for
// |f| > 1e-3 (cold starts far from the target) an inexact-secant tolerance min(1e-6, 1e-4 |f|); the loop only ends
// after an inner solve at tol or tighter, so the final state meets the same tolerance as fmu2.
auto tol_for = [&](double f) { double a = std::abs(f);
if (tight && a < tight_thr) return tol * tight_fac;
if (inexact && a > 1e-3) return std::max(tol, std::min(1e-6, 1e-4 * a));
return tol; };
vc Sg = Sig; double mg = mu;
double tt = inexact ? tol_for(density(mu) - n_target) : tol; if (tt < tol) tt = tol;
solve2(n_target, mix0, tt, tt, max_iter); tot += n_iter;
if (!inner_ok(tt)) { if (verbose) fprintf(stderr, " fmu inner failed at start mu %.12f diff %.2e\n", mu, last_diff); Sig = Sg; mu = mg; last_diff = 1e300; hold_mu = false; n_iter = tot; return; }
double m0 = mu, f0 = density(mu) - n_target, mp = m0, fp = f0;
if (tol_for(f0) < tt && std::abs(f0) > ntol) { // re-converge the starting point at the tolerance its density error calls for
double t2 = tol_for(f0); solve2(n_target, mix0, t2, std::max(t2, std::min(tt, tol)), max_iter); tot += n_iter; tt = t2; f0 = density(mu) - n_target; fp = f0;
}
if (verbose) fprintf(stderr, " fmu outer 0 mu %.12f n-n0 %.3e inner %d diff %.2e\n", mu, f0, n_iter, last_diff);
vc Sprev; bool have_prev = false; double mprev = 0; // previous converged (mu, Sigma) for extrapolation
for (int k = 1; k <= 40 && (std::abs(f0) > ntol || tt > tol); k++) {
if (std::abs(f0) <= ntol) { // converged in n, but the last inner solve was inexact: finish it at tol at the same mu
solve2(n_target, mix0, tol, tol, max_iter); tot += n_iter; tt = tol;
if (!inner_ok(tol)) { mu = m0; last_diff = 1e300; break; }
f0 = density(mu) - n_target;
if (verbose) fprintf(stderr, " fmu outer %d (finish at tol) mu %.12f n-n0 %.3e inner %d diff %.2e\n", k, mu, f0, n_iter, last_diff);
continue;
}
double m1;
if (k == 1) m1 = (fast && have_slope) ? m0 - f0 / slope : solve_mu(n_target, m0);
else m1 = m0 - f0 * (m0 - mp) / (f0 - fp);
if (!(m1 == m1)) m1 = solve_mu(n_target, m0);
if (m1 - m0 > smax) m1 = m0 + smax; if (m1 - m0 < -smax) m1 = m0 - smax;
Sg = Sig; mg = m0; bool ok = false;
tt = tol_for(f0);
bool extrap = fast && (have_prev || have_dS);
for (int h = 0; h < 6; h++) {
mu = m1;
if (extrap) {
const size_t n = Sig.size();
if (have_prev) { double c = (m1 - m0) / (m0 - mprev);
#pragma omp parallel for schedule(static)
for (long long i = 0; i < (long long)n; i++) Sig[i] = Sg[i] + c * (Sg[i] - Sprev[i]); }
else { double c = m1 - m0;
#pragma omp parallel for schedule(static)
for (long long i = 0; i < (long long)n; i++) Sig[i] = Sg[i] + c * dSdmu[i]; }
}
solve2(n_target, mix0, tt, std::max(tt, tol), max_iter); tot += n_iter;
if (inner_ok(std::max(tt, tol))) { ok = true; break; }
if (extrap) { if (verbose) fprintf(stderr, " fmu inner failed at mu %.12f diff %.2e from extrapolated Sigma, retrying from last Sigma\n", m1, last_diff); Sig = Sg; extrap = false; h--; continue; }
if (verbose) fprintf(stderr, " fmu inner failed at mu %.12f diff %.2e, halving mu step\n", m1, last_diff);
Sig = Sg; m1 = mg + 0.5 * (m1 - mg);
}
if (!ok) { mu = mg; last_diff = 1e300; break; }
if (fast && tt <= tol) {
// keep the converged pair with the widest mu separation >= 1e-7 as the dSigma/dmu estimate
if (std::abs(mu - m0) >= 1e-7) { const size_t n = Sig.size(); dSdmu.resize(n); double c = 1.0 / (mu - m0);
for (size_t i = 0; i < n; i++) dSdmu[i] = c * (Sig[i] - Sg[i]); have_dS = true; }
}
if (fast) { Sprev.swap(Sg); have_prev = true; mprev = m0; } // Sg (converged at m0) becomes the previous point
mp = m0; fp = f0; m0 = mu; f0 = density(mu) - n_target;
{ double sl = (f0 - fp) / (m0 - mp); // dn/dmu; kept from pairs at least 1e-7 apart (n(mu) noise is ~1e-8)
if (sl == sl && sl != 0 && std::abs(sl) < 1e6 && (std::abs(m0 - mp) >= 1e-7 || !have_slope)) { slope = sl; have_slope = true; } }
if (verbose) fprintf(stderr, " fmu outer %d mu %.12f n-n0 %.3e inner %d diff %.2e\n", k, mu, f0, n_iter, last_diff);
}
hold_mu = false; n_iter = tot;
}
// Jacobian-free Newton-Krylov (GMRES) on F(Sig) = Sigma_new(Sig) - Sig, mu re-solved at fixed n inside F (SYK_NEWTON).
double resid(double n_target, const vc& x, vc& F) {
Sig = x; if (!hold_mu) mu = solve_mu(n_target, mu); vc Sn; new_sigma(mu, Sn);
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
if (verbose) fprintf(stderr, " newton %d max|F| %.3e mu %.12f\n", it, fm, mu);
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
if (verbose) fprintf(stderr, " gmres k=%d lam=%.3g\n", k, lam);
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
// tabulate the quadrature points (same order as fmu2), then accumulate per k in parallel
std::vector<double> xs, ws;
for (auto& q : pan) { double c = 0.5 * (q.first + q.second), h = 0.5 * (q.second - q.first);
for (int s = -1; s <= 1; s += 2) for (int j = 0; j < 8; j++) { xs.push_back(c + s * h * gx[j]); ws.push_back(gw[j] * h); } }
const int P = xs.size(); vd KL((size_t)P * r), KR((size_t)P * r);
#pragma omp parallel for schedule(static)
for (int p = 0; p < P; p++) { Tau tl{xs[p], 1 - xs[p]}, tr{1 - xs[p], xs[p]}; for (int l = 0; l < r; l++) { KL[(size_t)p * r + l] = kern(tl, dlr.w[l]); KR[(size_t)p * r + l] = kern(tr, dlr.w[l]); } }
vd acc(K, 0.0);
#pragma omp parallel for schedule(static)
for (int k = 0; k < K; k++) { double s = 0;
for (int p = 0; p < P; p++) { double g1 = 0, g2 = 0; for (int l = 0; l < r; l++) { double g = gr[(size_t)l * K + k]; g1 += KL[(size_t)p * r + l] * g; g2 += KR[(size_t)p * r + l] * g; }
s += ws[p] * xs[p] * (g1 * g1 * g1 * g1 - g2 * g2 * g2 * g2); }
acc[k] = s; }
double s = 0; for (int k = 0; k < K; k++) s += wq[k] * acc[k];
return 2 * D * D * beta * beta * s;
}
// Fermi-surface volume (both spins): count of eps_k + Re Sigma(i nu, k) - mu < 0 on a 10x finer k grid
double Varea(double nu) const {
vd S; fitM(Sig, S);
vd ReS(K, 0.0);
for (int l = 0; l < r; l++) { cd f = 1.0 / (cd(0, nu) - dlr.w[l] / beta); for (int k = 0; k < K; k++) ReS[k] += (S[(size_t)l * K + k] * f).real(); }
vd Sw; dctw(ReS, Sw, 1, 1.0 / (L * (double)L));
vd Sr((size_t)N * N); for (int k = 0; k < K; k++) { Sr[wa[k] * N + wb[k]] = Sw[k]; if (wedge) Sr[wb[k] * N + wa[k]] = Sw[k]; }
int nfine = 10 * L / 2; vd Cf((size_t)nfine * N);
for (int i = 0; i < nfine; i++) { double kf = (i + 0.5) * PI / nfine; for (int b = 0; b < N; b++) Cf[i * N + b] = ((b == 0 || b == Lh) ? 1.0 : 2.0) * std::cos(kf * b); }
vd tmp((size_t)nfine * N, 0.0);
for (int i = 0; i < nfine; i++) for (int b = 0; b < N; b++) { double s = 0; for (int c = 0; c < N; c++) s += Cf[i * N + c] * Sr[c * N + b]; tmp[i * N + b] = s; }
double cnt = 0;
#pragma omp parallel for schedule(static) reduction(+ : cnt)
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
#pragma omp parallel for schedule(static)
for (int m = 0; m < B.r; m++) for (int l = 0; l < A.r; l++) {
cd f = 1.0 / (B.iw[m] - A.dlr.w[l] / A.beta);
for (int k = 0; k < B.K; k++) B.Sig[(size_t)m * B.K + k] += f * S[(size_t)l * A.K + k];
}
B.mu = A.mu; B.have_slope = A.have_slope; B.slope = A.slope; // the slope dn/dmu carries over; dSigma/dmu does not
}
// state files, fmu7 format: header 6 doubles (t, beta, D, mu, r, K) then Sigma(i w_m, k) as r x K complex, m-major,
// always on the mirror quarter grid K = (L/2+1)^2 with k = a*(L/2+1)+b (wedge states are expanded on save).
static void save_state(const Model& M, const std::string& f) {
FILE* o = fopen((f + ".tmp").c_str(), "wb"); if (!o) return;
const int Kq = M.N * M.N; double h[6] = {M.t, M.beta, M.D, M.mu, (double)M.r, (double)Kq};
fwrite(h, sizeof(double), 6, o);
vc S((size_t)M.r * Kq);
for (int m = 0; m < M.r; m++) for (int a = 0; a < M.N; a++) for (int b = 0; b < M.N; b++) S[(size_t)m * Kq + a * M.N + b] = M.Sig[(size_t)m * M.K + M.kidx(a, b)];
fwrite(S.data(), sizeof(cd), S.size(), o);
// trailer (ignored by fmu7's reader): the DLR grid the values refer to, so a build that selects other nodes can tell
const char tag[8] = {'D', 'L', 'R', 'N', 'O', 'D', 'E', 'S'}; long long rr = M.r; fwrite(tag, 1, 8, o); fwrite(&rr, sizeof(long long), 1, o);
for (int l = 0; l < M.r; l++) { long long v = M.dlr.nm[l]; fwrite(&v, sizeof(long long), 1, o); }
fwrite(M.dlr.w.data(), sizeof(double), M.r, o); fclose(o);
rename((f + ".tmp").c_str(), f.c_str());
}
static bool load_state(Model& M, const char* f, int L, double wmax, double epsd) {
FILE* o = fopen(f, "rb"); if (!o) return false; double h[6];
if (fread(h, sizeof(double), 6, o) != 6) { fclose(o); return false; }
M.init(h[0], h[1], L, wmax, epsd); M.D = h[2]; M.mu = h[3];
const int Kq = M.N * M.N;
if (M.r != (int)h[4] || Kq != (int)h[5]) { fprintf(stderr, "load: grid mismatch r %d/%g K %d/%g\n", M.r, h[4], Kq, h[5]); fclose(o); return false; }
vc S((size_t)M.r * Kq); size_t n = fread(S.data(), sizeof(cd), S.size(), o);
if (n != S.size()) { fclose(o); return false; }
// optional trailer written by v2: the DLR grid (Matsubara indices n_m, real nodes w_l) the stored values refer to.
// If it differs from this build's grid, Sigma is refit on the stored grid and re-evaluated on this one (exact to the
// DLR accuracy), so states move between machines and builds whose rounding selects different nodes.
std::vector<long long> nms; vd ws; int bad = -1;
{ char tag[8]; long long rr = 0;
if (fread(tag, 1, 8, o) == 8 && std::string(tag, 8) == "DLRNODES" && fread(&rr, sizeof(long long), 1, o) == 1 && rr == M.r) {
nms.resize(M.r); ws.resize(M.r);
if (fread(nms.data(), sizeof(long long), M.r, o) == (size_t)M.r && fread(ws.data(), sizeof(double), M.r, o) == (size_t)M.r) {
bad = 0; for (int l = 0; l < M.r; l++) if (nms[l] != M.dlr.nm[l] || ws[l] != M.dlr.w[l]) bad++; } } }
if (bad > 0) {
const int r = M.r; vd A2((size_t)2 * r * r);
for (int m = 0; m < r; m++) for (int l = 0; l < r; l++) { cd v = 1.0 / (cd(0, (2 * nms[m] + 1) * PI / M.beta) - ws[l] / M.beta); A2[(size_t)m * r + l] = v.real(); A2[(size_t)(r + m) * r + l] = v.imag(); }
HQR q; q.factor(A2, 2 * r, r); vd B((size_t)2 * r * Kq), g;
for (int m = 0; m < r; m++) for (int k = 0; k < Kq; k++) { B[(size_t)m * Kq + k] = S[(size_t)m * Kq + k].real(); B[(size_t)(r + m) * Kq + k] = S[(size_t)m * Kq + k].imag(); }
q.solve(B, Kq, g);
vc S2((size_t)r * Kq, 0.0);
for (int m = 0; m < r; m++) for (int l = 0; l < r; l++) { cd f = 1.0 / (M.iw[m] - ws[l] / M.beta); const double* gl = &g[(size_t)l * Kq]; cd* o2 = &S2[(size_t)m * Kq]; for (int k = 0; k < Kq; k++) o2[k] += f * gl[k]; }
S.swap(S2);
fprintf(stderr, "load: %d of %d DLR nodes in %s differ from this build's grid; Sigma refit on the stored grid and resampled\n", bad, r, f);
} else if (bad < 0) fprintf(stderr, "load: file has no DLR-node trailer (fmu7 format): Sigma is taken to be sampled on this build's grid; check the residual below\n");
fclose(o);
double asym = 0; M.Sig.assign((size_t)M.r * M.K, 0.0);
for (int m = 0; m < M.r; m++) for (int a = 0; a < M.N; a++) for (int b = 0; b < M.N; b++) {
cd v = S[(size_t)m * Kq + a * M.N + b];
if (!M.wedge || a <= b) M.Sig[(size_t)m * M.K + M.kidx(a, b)] = v;
if (a < b) asym = std::max(asym, std::abs(v - S[(size_t)m * Kq + b * M.N + a]));
}
fprintf(stderr, "load: %s t=%.10g beta=%.6g D=%.6g mu=%.12f (kx<->ky asymmetry of the stored Sigma %.2e)\n", f, h[0], h[1], h[2], h[3], asym);
return true;
}
static bool ok_state(const Model& M, double n, double tol) { double d = M.density(M.mu); return M.last_diff < 100 * tol && std::abs(d - n) < 1e-6; }

int main(int argc, char** argv) {
#ifdef _OPENMP
if (getenv("SYK_VERBOSE")) fprintf(stderr, "OpenMP threads: %d\n", omp_get_max_threads());
#endif
if (argc < 11) { fprintf(stderr, "usage: %s t beta n0 dn L wmax eps tol mix D1 [D2 ...]\n", argv[0]); return 1; }
double t = atof(argv[1]), beta = atof(argv[2]), n0 = atof(argv[3]), dn = atof(argv[4]);
int L = atoi(argv[5]); double wmax = atof(argv[6]), epsd = atof(argv[7]), tol = atof(argv[8]), mix = atof(argv[9]);
auto T0 = std::chrono::steady_clock::now();
if (getenv("SYK_JAC") && !getenv("SYK_GRID")) setenv("SYK_GRID", "quarter", 1); // Jacobian on the fmu7 grid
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
ex *= 2.0 / (L * (double)L); // sum over the wedge with multiplicities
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
{ // anneal in beta (as fmu7): cold start at small beta, or SYK_LOAD; t-path (fixed beta W*) or SYK_TFIX (fixed t).
// The target beta is the last step of the step-back anneal.
MAXIT = getenv("SYK_MAXIT") ? atoi(getenv("SYK_MAXIT")) : 3000;
const double fa = getenv("SYK_AF") ? atof(getenv("SYK_AF")) : 4, amin = getenv("SYK_AMIN") ? atof(getenv("SYK_AMIN")) : 1.02;
const bool tfix = getenv("SYK_TFIX") != nullptr; const char* sv = getenv("SYK_SAVE");
auto tb = [&](double b) { return tfix ? t : t * std::sqrt(beta / b); };
M.D = atof(argv[10]);
Model P; std::vector<double> todo; bool have = false;
if (getenv("SYK_LOAD")) {
if (!load_state(P, getenv("SYK_LOAD"), L, wmax, epsd)) { fprintf(stderr, "load failed\n"); return 4; }
{ vc Sn; P.new_sigma(P.mu, Sn); double res = 0; for (size_t i = 0; i < Sn.size(); i++) res = std::max(res, std::abs(Sn[i] - P.Sig[i]));
fprintf(stderr, "load: residual of the loaded state max|Sigma_new - Sigma| = %.3e (large values mean a different DLR grid or parameters)\n", res); }
P.verbose = M.verbose; P.cold = false; have = true;
for (double b = P.beta * fa; b < beta / 1.0001; b *= fa) todo.push_back(b);
if (P.beta < beta / 1.0001 || std::abs(P.t - t) > 1e-15) todo.push_back(beta);
} else {
std::vector<double> bs; for (double b = beta / fa; b > 1000; b /= fa) bs.push_back(b);
std::reverse(bs.begin(), bs.end());
if (!bs.empty()) {
P.init(tb(bs[0]), bs[0], L, wmax, epsd); P.mu = -0.2; P.D = M.D; P.cold = true;
P.verbose = M.verbose; P.solve(n0, mix, tol, MAXIT); have = true;
fprintf(stderr, "anneal beta=%.6g t=%.8g mu=%.12f iters=%d diff=%.2e ok=%d\n", bs[0], P.t, P.mu, P.n_iter, P.last_diff, (int)ok_state(P, n0, tol));
todo.assign(bs.begin() + 1, bs.end()); todo.push_back(beta);
}
}
if (have) {
double bprev = P.beta; P.cold = false;
while (!todo.empty()) {
double bn = todo.front();
Model Q; Q.init(tb(bn), bn, L, wmax, epsd); Q.D = M.D; Q.verbose = M.verbose; transfer(P, Q); Q.cold = false;
Q.solve(n0, mix, tol, MAXIT); bool ok = ok_state(Q, n0, tol);
fprintf(stderr, "anneal beta=%.6g t=%.8g mu=%.12f iters=%d diff=%.2e ok=%d\n", bn, Q.t, Q.mu, Q.n_iter, Q.last_diff, (int)ok);
if (ok) { P = Q; todo.erase(todo.begin()); bprev = bn; if (sv) save_state(P, std::string(sv) + ".anneal.bin"); }
else { if (bn / bprev < amin) { fprintf(stderr, "anneal: step below ratio %.4g still fails at beta %.6g, giving up\n", amin, bn); return 3; }
fprintf(stderr, "anneal: retry with beta %.6g\n", std::sqrt(bprev * bn)); todo.insert(todo.begin(), std::sqrt(bprev * bn)); }
}
transfer(P, M); M.mu = P.mu;
} else M.cold = true;
}
if (getenv("SYK_JAC")) { // Arnoldi on the Jacobian of the fixed-mu map Sigma -> Sigma_new at the current state (as fmu7)
const int m = atoi(getenv("SYK_JAC")); const std::string jo = getenv("SYK_JACOUT") ? getenv("SYK_JACOUT") : "jac";
const double fde = getenv("SYK_JACEPS") ? atof(getenv("SYK_JACEPS")) : 1e-6;
const size_t NC2 = M.Sig.size(), N = 2 * NC2; vc S0 = M.Sig, Sn0; M.new_sigma(M.mu, Sn0);
double res = 0; for (size_t i = 0; i < NC2; i++) res = std::max(res, std::abs(Sn0[i] - S0[i]));
fprintf(stderr, "jac: state t=%.10g beta=%.6g D=%.6g mu=%.12f r=%d K=%d residual %.3e grid=%s\n", M.t, M.beta, M.D, M.mu, M.r, M.K, res, M.wedge ? "wedge" : "quarter");
auto Jv = [&](const vd& v, vd& w) {
vc Sp, Sm; M.Sig = S0; for (size_t i = 0; i < NC2; i++) M.Sig[i] += fde * cd(v[i], v[NC2 + i]); M.new_sigma(M.mu, Sp);
M.Sig = S0; for (size_t i = 0; i < NC2; i++) M.Sig[i] -= fde * cd(v[i], v[NC2 + i]); M.new_sigma(M.mu, Sm);
M.Sig = S0; w.resize(N); for (size_t i = 0; i < NC2; i++) { cd d = (Sp[i] - Sm[i]) / (2 * fde); w[i] = d.real(); w[NC2 + i] = d.imag(); }
};
std::vector<vd> V; std::vector<std::vector<double>> H(m + 1, std::vector<double>(m, 0.0));
vd v0(N); unsigned long long sd = 12345; for (size_t i = 0; i < N; i++) { sd = sd * 6364136223846793005ULL + 1442695040888963407ULL; v0[i] = ((sd >> 11) * (1.0 / 9007199254740992.0)) - 0.5; }
{ double nn = 0; for (double a : v0) nn += a * a; nn = std::sqrt(nn); for (double& a : v0) a /= nn; } V.push_back(v0);
int mm = m;
for (int j = 0; j < m; j++) {
vd w; Jv(V[j], w);
for (int pass = 0; pass < 2; pass++) for (int i = 0; i <= j; i++) { double h = 0; for (size_t q = 0; q < N; q++) h += V[i][q] * w[q]; H[i][j] += h; for (size_t q = 0; q < N; q++) w[q] -= h * V[i][q]; }
double nn = 0; for (double a : w) nn += a * a; nn = std::sqrt(nn); H[j + 1][j] = nn;
if (j % 10 == 0) fprintf(stderr, "jac: arnoldi %d h_{j+1,j}=%.3e\n", j, nn);
if (nn < 1e-12) { mm = j + 1; break; }
for (double& a : w) a /= nn; V.push_back(w);
}
{ FILE* f = fopen((jo + ".H").c_str(), "w"); for (int i = 0; i <= mm; i++) { for (int j = 0; j < mm; j++) fprintf(f, "%.17g ", H[i][j]); fprintf(f, "\n"); } fclose(f); }
{ FILE* f = fopen((jo + ".V").c_str(), "wb"); for (int j = 0; j < mm; j++) fwrite(V[j].data(), sizeof(double), N, f); fclose(f); }
{ FILE* f = fopen((jo + ".meta").c_str(), "w"); fprintf(f, "%.17g %.17g %.17g %.17g %d %d %.6e %d\n", M.t, M.beta, M.D, M.mu, M.r, M.K, res, mm);
for (int l = 0; l < M.r; l++) fprintf(f, "%lld ", (long long)M.dlr.nm[l]); fprintf(f, "\n");
for (int k = 0; k < M.K; k++) fprintf(f, "%.17g ", M.wq[k]); fprintf(f, "\n");
for (int k = 0; k < M.K; k++) fprintf(f, "%.17g ", M.eps[k]); fprintf(f, "\n");
for (int l = 0; l < M.r; l++) for (int k = 0; k < M.K; k++) fprintf(f, "%.17g %.17g ", S0[(size_t)l * M.K + k].real(), S0[(size_t)l * M.K + k].imag()); fprintf(f, "\n");
fclose(f); }
fprintf(stderr, "jac: done m=%d\n", mm); return 0;
}
std::function<bool(double, double, int)> solveD = [&](double Dt, double Dp, int depth) -> bool {
vc S0 = M.Sig; double m0 = M.mu; M.D = Dt; M.solve(n0, mix, tol, MAXIT);
if (ok_state(M, n0, tol)) return true;
fprintf(stderr, "D %.5f failed (diff %.2e)\n", Dt, M.last_diff);
M.Sig = S0; M.mu = m0; M.D = Dp;
if (depth == 0 || std::abs(Dt - Dp) < 1e-6) return false;
double Dm = 0.5 * (Dt + Dp); fprintf(stderr, "D: bisect via %.5f\n", Dm);
if (!solveD(Dm, Dp, depth - 1)) return false;
return solveD(Dt, Dm, depth - 1);
};
double Dprev = atof(argv[10]);
for (int a = 10; a < argc; a++) {
double D = atof(argv[a]); M.D = D;
auto t1 = std::chrono::steady_clock::now();
if (!solveD(D, Dprev, 3)) { fprintf(stderr, "D %.5f: no converged solution, skipped\n", D); M.D = Dprev; continue; } Dprev = D; M.cold = false; if (getenv("SYK_SAVE")) { char b[64]; snprintf(b, 64, ".D%.5f.bin", D); save_state(M, std::string(getenv("SYK_SAVE")) + b); }
vc Sig0 = M.Sig; double mu0 = M.mu; int it0 = M.n_iter; double d0 = M.last_diff;
vd gr; M.Gcoef_r(mu0, gr);
double I2 = M.I2(gr), Va = M.Varea(0.0), Vw = M.Varea(PI / beta), Ghalf = M.Gat(gr, Tau{0.5, 0.5}, 0), nchk = M.density(mu0);
// dn solves. fast: start from mu0 + dn*(dmu/dn) with Sigma extrapolated along dSigma/dmu (the n0 - dn solve is
// started by reflecting the n0 + dn solution through the n0 one); a failed fast start is redone from (Sig0, mu0) as in fmu2.
const bool fast = env_on("SYK_FAST_OUTER", true);
const bool hs0 = M.have_slope; const double sl0 = M.slope; const bool hd0 = M.have_dS; const vc dS0 = M.dSdmu;
auto dn_solve = [&](double ntar, const vc* Sg, double mg, int& its) -> bool {
its = 0;
if (Sg) { M.Sig = *Sg; M.mu = mg; M.solve(ntar, mix, tol, MAXIT); its += M.n_iter; if (ok_state(M, ntar, tol)) return true;
fprintf(stderr, "D %.5f: dn solve from extrapolated start failed, redoing from the n0 solution\n", D); }
M.Sig = Sig0; M.mu = mu0; M.have_slope = hs0; M.slope = sl0; M.have_dS = hd0; M.dSdmu = dS0;
M.solve(ntar, mix, tol, MAXIT); its += M.n_iter; return ok_state(M, ntar, tol);
};
vc Sgp; const vc* pSgp = nullptr; double mgp = mu0;
if (fast && hs0) { double dm = dn / sl0; mgp = mu0 + dm; Sgp = Sig0; if (hd0) for (size_t i = 0; i < Sgp.size(); i++) Sgp[i] += dm * dS0[i]; pSgp = &Sgp; }
int itp, itm; bool okp = dn_solve(n0 + dn, pSgp, mgp, itp); double mup = M.mu; vc Sigp = M.Sig;
M.have_slope = hs0; M.slope = sl0; M.have_dS = hd0; M.dSdmu = dS0;
vc Sgm; const vc* pSgm = nullptr; double mgm = mu0;
if (fast && okp) { Sgm.resize(Sig0.size()); for (size_t i = 0; i < Sgm.size(); i++) Sgm[i] = 2.0 * Sig0[i] - Sigp[i]; mgm = 2 * mu0 - mup; pSgm = &Sgm; }
else if (fast && hs0) { double dm = -dn / sl0; mgm = mu0 + dm; Sgm = Sig0; if (hd0) for (size_t i = 0; i < Sgm.size(); i++) Sgm[i] += dm * dS0[i]; pSgm = &Sgm; }
bool okm = dn_solve(n0 - dn, pSgm, mgm, itm); double mum = M.mu;
if (!okp || !okm) fprintf(stderr, "D %.5f: dn solve failed, dmudn unreliable\n", D);
M.Sig = Sig0; M.mu = mu0; M.have_slope = hs0; M.slope = sl0; M.have_dS = hd0; M.dSdmu = dS0;
double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
printf("{\"t\": %.10g, \"beta\": %.10g, \"L\": %d, \"rank\": %d, \"D\": %.6g, \"n\": %.12g, \"mu\": %.15g, \"mu_p\": %.15g, \"mu_m\": %.15g, "
"\"dmudn\": %.10g, \"n_iter\": [%d, %d, %d], \"last_diff\": %.3e, \"I2\": %.12g, \"V_n_minus_I2\": %.12g, \"V_area_0\": %.8g, "
"\"V_area_w0\": %.8g, \"G_half_r0\": %.10g, \"wall_s\": %.3f}\n",
t, beta, L, M.r, D, nchk, mu0, mup, mum, (mup - mum) / (2 * dn), it0, itp, itm, d0, I2, n0 - I2, Va, Vw, Ghalf, wall);
fflush(stdout);
}
fprintf(stderr, "TIMING model_init %.3f s in %d builds\n", g_init_s, g_init_n);
fprintf(stderr, "TOTAL_WALL %.3f\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count());
return 0;
}
