"""Convexity, polyconvexity and strong ellipticity of the springs, and the sign of an I2 term (24 Nov 2026).

Three analyses of 24 Nov 2026: the sign of a possible I2 term; convexity, polyconvexity and strong ellipticity of the
springs; and the energy-contour figure. An evaluation: no model change, nothing is
trained; checkpoints, data and the other scripts are only read.

Springs. Every spring depends on I1 only: sigma_dev = alpha(I1) dev(b), alpha = 2 W'(I1) (ls_models, ls_node).
  AB (ours)     A (total stretch; the same file in the AB and NODE variants), B, C (elastic stretch): Arruda-Boyce with
                Cohen's Pade approximant Linv(x) = x (3 - x^2)/(1 - x^2), x = sqrt(I1/3N). It integrates exactly to
                    W   = mu/6 (I1 - 3) - mu N ln[(3N - I1)/(3N - 3)]      (neo-Hookean + Gent, locking at I1 = 3N)
                    W'  = mu/6 (9N - I1)/(3N - I1) > 0,   W'' = mu N/(3N - I1)^2 > 0,
                up to the clamp of the code, x <= x_max (B, C: XCHAIN_MAX = 1 - 1e-4; A: 1 - LINV_EPS = 1 - 1e-6),
                i.e. I1 <= I1c = 3N x_max^2. Beyond I1c the code keeps Linv(x_max):
                    W'  = mu/6 sqrt(3N/I1) Linv(x_max) ~ I1^-1/2,   W'' = -W'/(2 I1) < 0,
                    W   = W(I1c) + mu/3 sqrt(3N) Linv(x_max) (sqrt(I1) - sqrt(I1c))   (linear in |F| = sqrt(I1)).
                W' is continuous at I1c, W'' jumps (W is C1, not C2, there).
  NODE (ours)   B, C: W' = y(1) + c + 5e-7, the 16 exponential steps y <- y exp(h f(y)) of ls_node (y(0) = I1 - 3);
                W'' = prod_k exp(h f(y_k)) (1 + h y_k f'(y_k)) by the chain rule through the same 16 steps (f' of the
                tanh MLP analytically); W by Gauss-Legendre quadrature of W'. W' > 0 since y keeps the sign of I1 - 3 >= 0;
                W'' > 0 wherever every step factor 1 + h y_k f'(y_k) > 0 (checked on I1 - 3 up to 1e4). The exact ODE
                flow is monotone in I1 by construction (trajectories of a scalar ODE cannot cross); the discrete 16-step
                map is not, so its monotonicity (W'' > 0) is VERIFIED here, not guaranteed.
                Branch A of the NODE model is the AB closed form (the same file): only B and C are NODE springs.

Criteria (incompressible, W = W(I1), I1 = |F|^2 >= 3)
  * Sufficient polyconvexity condition: W' > 0 and W'' >= 0. Then W(F) = W(|F|^2) is CONVEX in F
    (|F|^2 convex, W convex and nondecreasing), hence polyconvex and rank-one convex.
  * Convexity in F, sharper: W(F) = Phi(|F|), Phi(r) = W(r^2), is convex iff Phi is convex and nondecreasing, i.e.
    W' >= 0 and W' + 2 I1 W'' >= 0. Beyond the AB clamp W' + 2 I1 W'' = 0: convex, but not strictly (linear in |F|).
  * Strong ellipticity (Legendre-Hadamard) of the incompressible spring. Along a rank-one line F + e m (x) N with
    N = F^T n and m perpendicular to n the determinant is exactly constant (det(F + a (x) N) = det F (1 + N . F^-1 a)),
    so the pressure drops out and the acoustic tensor restricted to m perpendicular to n is
        q(n, m) = d^2 W/de^2 = 2 W' (n . b n) + 4 W'' (m . b n)^2     (|n| = |m| = 1).
    Its smallest eigenvalue over all directions, divided by 2 W' (n . b n) for each n (the margin Lambda), is 1 if
    W'' >= 0 and 1 + 2 (W''/W') (lam_max - lam_min)^2 if W'' < 0 (Zee and Sternberg's condition; checked here against a
    search over 20,000 directions, and q against finite differences of W). Strongly elliptic iff W' > 0, Lambda > 0.
    Beyond the AB clamp Lambda = 1 - (lam_max - lam_min)^2 / I1 > 0 for every deformation.
    With an I2 term q gains 2 W2 (m . b^-1 m) and cross terms (evaluated by the direction search); a Mooney-Rivlin
    W = C1 (I1 - 3) + C2 (I2 - 3) with C2 < 0 stops being strongly elliptic where lam_max^2 > C1 / |C2|.

Paths. The elastic stretches lam_e = lam / lam_v of every branch along every test of predict_newdata, re-run here with
the same settings (ls_models.simulate unchanged; the states are read through a thin wrapper: ls_models.simulate calls
branch.P22 once per output sample):
uniaxial compression = our training curves at 0.001, 0.01, 0.1 and 0.5 /s (the training range of a spring is the
largest I1 it reaches on these four curves); plane strain 0.01 and 0.001 /s; tension 0.01 /s at 0/45/90 deg with the
lam_v bound off (compression and plane strain with the bound on, as trained). Check: P11 equals
results/newdata_predictions.npz where that run exists.

I2 sign. Mooney-Rivlin W = C1 (I1 - 3) + C2 (I2 - 3), beta = C2/C1, at equal true strain eps (magnitudes):
    compression  sigma = 2 (e^eps - e^-2eps)(C1 + C2 e^eps);  plane strain (lam, 1, 1/lam)  sigma = 2 (e^2eps -
    e^-2eps)(C1 + C2);  tension  sigma = 2 (e^2eps - e^-eps)(C1 + C2 e^-eps).
    r_I2(PS) = R_MR / R_NH = (1 + beta)/(1 + beta e^eps),  r_I2(T) = (1 + beta e^-eps)/(1 + beta e^eps)
  (R = test / compression at the same true strain; NH = the I1-only neo-Hookean, R_NH(T) = e^eps). For beta >= 0
  (polyconvex MR) r_I2 lies in [e^-eps, 1] (plane strain) and [e^-2eps, 1] (tension): C2 > 0 LOWERS both ratios. The
  MR is fitted to the loading branch of our compression training curves; the measured residuals (data ratio / AB
  model ratio, from fig_newdata.mode_ratio) give the beta each would need.

Figure: the NODE springs B (slow branch) and C (fast branch) of A30, A70, A95. Axes: the spring's principal
elastic stretches lam1e, lam2e (lam3e = 1/(lam1e lam2e)); colour: its free energy psi(I1e) [MJ m^-3 = MPa], log scale.

Writes: results/convexity.txt, results/convexity.csv, figures/analysis/energy_convexity.png
Run (about 70 s, 8 workers at most):  py -3.13 -B convexity_springs.py [--workers 8] [--no-figure]
"""
from __future__ import annotations

import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import ls_models as LM  # noqa: E402
import ls_newdata as ND  # noqa: E402
import ls_node as LN  # noqa: E402
import predict_newdata as PN  # noqa: E402  (the lam_v bounds only; nothing is run at import)

OUT_TXT = os.path.join(HERE, "results", "convexity.txt")
OUT_CSV = os.path.join(HERE, "results", "convexity.csv")
OUT_PNG = os.path.join(HERE, "figures", "analysis", "energy_convexity.png")
PRED_NPZ = os.path.join(HERE, "results", "newdata_predictions.npz")

MATS = ("A30 Black", "A70 Black", "A95 Grey")
TRAIN_RATES = (0.001, 0.01, 0.1, 0.5)
PS_RATES = (0.01, 0.001)
ORIENTS = (0, 45, 90)
MODELS = ("AB", "NODE")
WINDOW = 1.0                     # |eps1|, |eps2| <= WINDOW: the plane region of the margin and clamp statistics
SCAN_TOP = 1.0e4                 # W', W'' scanned on I1 - 3 in {0} U [1e-10, SCAN_TOP]
EPS_FIT_LO = 0.05                # MR fits: compression loading branch from eps 0.05 (past the seating toe) ...
MR_BETAS = (0.0, 0.25, 1.0, 4.0, math.inf)           # the sign demonstration
EPS_SHOW = (0.1, 0.2, 0.3, 0.4)


# ======================================================================================================================
# 1. Springs
# ======================================================================================================================
def pade_linv(x):
    return x * (3.0 - x * x) / (1.0 - x * x)


class EightChain:
    """Pade eight-chain spring (Gent form) with the clamp of our code: x <= x_max, i.e. Linv(x_max) kept beyond
    I1c = 3N x_max^2 (W linear in sqrt(I1) there)."""

    def __init__(self, mu, N, x_max):
        self.mu, self.N, self.x_max = float(mu), float(N), x_max
        self.I1_lock = 3.0 * self.N
        self.I1_clamp = 3.0 * self.N * x_max * x_max
        self.L_max = pade_linv(x_max)
        self.K = self.mu / 3.0 * math.sqrt(3.0 * self.N) * self.L_max   # dW/d sqrt(I1) beyond the clamp
        self.kind = "eight-chain (Pade), clamped"

    def _split(self, I1):
        I1 = np.asarray(I1, float)
        below = I1 <= self.I1_clamp
        return I1, below, ~below

    def W1(self, I1):
        I1, lo, hi = self._split(I1)
        mu, N = self.mu, self.N
        out = np.full(I1.shape, np.nan)
        out[lo] = mu / 6.0 * (9.0 * N - I1[lo]) / (3.0 * N - I1[lo])
        out[hi] = mu / 6.0 * np.sqrt(3.0 * N / I1[hi]) * self.L_max
        return out

    def W11(self, I1):
        I1, lo, hi = self._split(I1)
        out = np.full(I1.shape, np.nan)
        out[lo] = self.mu * self.N / (3.0 * self.N - I1[lo]) ** 2
        out[hi] = -self.W1(I1[hi]) / (2.0 * I1[hi])
        return out

    def _W_below(self, I1):
        mu, N = self.mu, self.N
        return mu / 6.0 * (I1 - 3.0) - mu * N * np.log((3.0 * N - I1) / (3.0 * N - 3.0))

    def W(self, I1):
        I1, lo, hi = self._split(I1)
        out = np.full(I1.shape, np.nan)
        out[lo] = self._W_below(I1[lo])
        if hi.any():
            Ic = max(self.I1_clamp, 3.0)
            Wc = float(self._W_below(np.array(Ic))) if self.I1_clamp > 3.0 else 0.0
            out[hi] = Wc + self.K * (np.sqrt(I1[hi]) - math.sqrt(Ic))
        return out


class NodeSpring:
    """Vectorized replica of ls_node.SpringNODE: W' = y(1) + c + 5e-7, and W'' through the same 16 steps."""
    kind = "NODE"
    CHUNK = 65536

    def __init__(self, sp):
        self.sp = sp
        self.W0, self.b0, self.rest = sp.f.W0[0].copy(), sp.f.b0.copy(), sp.f.rest
        self.c, self.n_steps, self.h = sp.c, sp.n_steps, sp.h
        self.I1_lock = self.I1_clamp = self.N = math.nan
        self.x_max = None
        self._tab = None

    def _f(self, y):
        h = y[:, None] * self.W0[None, :] + self.b0[None, :]
        g = np.broadcast_to(self.W0, h.shape).copy()
        for W, b in self.rest:
            a = np.tanh(h)
            g = (g * (1.0 - a * a)) @ W
            h = a @ W + b
        return h[:, 0], g[:, 0]

    def _run(self, y):
        d = np.ones_like(y)
        fac_min = np.full_like(y, np.inf)
        for _ in range(self.n_steps):
            f, fp = self._f(y)
            e = np.exp(self.h * f)
            fac = 1.0 + self.h * y * fp
            fac_min = np.minimum(fac_min, fac)
            d = d * e * fac
            y = y * e
        return y + self.c + 0.5 * LN.NODE_EPS, d, fac_min

    def W1_W11(self, I1, return_factor=False):
        I1 = np.asarray(I1, float)
        y = I1.reshape(-1) - 3.0
        parts = [self._run(y[k:k + self.CHUNK]) for k in range(0, max(y.size, 1), self.CHUNK)]
        w1, d, fac = (np.concatenate([p[i] for p in parts])[:y.size].reshape(I1.shape) for i in range(3))
        return (w1, d, fac) if return_factor else (w1, d)

    def W1(self, I1):
        return self.W1_W11(I1)[0]

    def W11(self, I1):
        return self.W1_W11(I1)[1]

    def table(self):
        """W on y = I1 - 3 in {0} U logspace(-12, 4): Gauss-Legendre (8 points) on every interval, accumulated."""
        if self._tab is None:
            y = np.concatenate([[0.0], np.logspace(-12.0, 4.0, 8001)])
            xg, wg = np.polynomial.legendre.leggauss(8)
            a, b = y[:-1], y[1:]
            nodes = 0.5 * (a[:, None] + b[:, None]) + 0.5 * (b - a)[:, None] * xg[None, :]
            vals = self.W1(3.0 + nodes.ravel()).reshape(nodes.shape)
            seg = 0.5 * (b - a) * (vals @ wg)
            self._tab = (y, np.concatenate([[0.0], np.cumsum(seg)]))
        return self._tab

    def W(self, I1):
        y, Wt = self.table()
        q = np.asarray(I1, float) - 3.0
        out = np.empty(q.shape)
        small = q < y[1]
        out[small] = float(self.W1(np.array([3.0]))[0]) * np.maximum(q[small], 0.0)
        qq = np.clip(q[~small], y[1], y[-1])
        out[~small] = np.exp(np.interp(np.log(qq), np.log(y[1:]), np.log(Wt[1:])))
        return out

    def W_exact(self, I1):
        """W by composite Gauss-Legendre (16 points) on 160 log-spaced intervals of [3, I1]."""
        q = float(I1) - 3.0
        if q <= 0.0:
            return 0.0
        edges = np.concatenate([[0.0], np.logspace(math.log10(q) - 12.0, math.log10(q), 160)])
        xg, wg = np.polynomial.legendre.leggauss(16)
        a, b = edges[:-1], edges[1:]
        nodes = 0.5 * (a[:, None] + b[:, None]) + 0.5 * (b - a)[:, None] * xg[None, :]
        vals = self.W1(3.0 + nodes.ravel()).reshape(nodes.shape)
        return float(np.sum(0.5 * (b - a) * (vals @ wg)))


def build_springs():
    """{(model, material, branch): dict(fn, code_alpha, stretch, mu, N, c, shared_with)}."""
    out = {}
    for mat in MATS:
        ab, no = LM.Model(mat), LN.ModelNODE(mat)
        A = EightChain(ab.A.mu, max(ab.A.N, 1.0), 1.0 - LM.LINV_EPS)
        for model, m in (("AB", ab), ("NODE", no)):
            out[(model, mat, "A")] = dict(fn=A, code_alpha=m.A.alpha, stretch="total", mu=ab.A.mu, N=ab.A.N,
                                          c=math.nan, shared_with="NODE A" if model == "AB" else "AB A")
        for br in "BC":
            s = getattr(ab, br).spring
            out[("AB", mat, br)] = dict(fn=EightChain(s.mu, max(s.N, 1.0), LM.XCHAIN_MAX), code_alpha=s.alpha,
                                        stretch="elastic", mu=s.mu, N=s.N, c=math.nan, shared_with="")
            s = getattr(no, br).spring
            out[("NODE", mat, br)] = dict(fn=NodeSpring(s), code_alpha=s.alpha, stretch="elastic", mu=math.nan,
                                          N=math.nan, c=s.c, shared_with="")
    return out


def uniaxial_strain_at_I1(I1t):
    """True strain magnitudes (compression, tension) of the uniaxial states with I1 = I1t (lam^2 + 2/lam = I1t)."""
    from scipy.optimize import brentq
    if not np.isfinite(I1t) or I1t <= 3.0:
        return math.nan, math.nan
    lc = brentq(lambda x: x * x + 2.0 / x - I1t, 1e-6, 1.0)
    lt = brentq(lambda x: x * x + 2.0 / x - I1t, 1.0, 1e6)
    return -math.log(lc), math.log(lt)


# ======================================================================================================================
# 2. Strong ellipticity
# ======================================================================================================================
def w1w11(fn, I1):
    """(W', W'') in one pass (one run of the 16 steps for a NODE spring)."""
    if isinstance(fn, NodeSpring):
        return fn.W1_W11(I1)
    return fn.W1(I1), fn.W11(I1)


def ellip_margin(fn, lam, w=None):
    """Lambda = 1 + 2 min(W'', 0)/W' (lam_max - lam_min)^2 for stretches lam (..., 3); NaN where W is undefined.
    w = (W', W'') at these states if already known."""
    lam = np.asarray(lam, float)
    I1 = np.sum(lam * lam, axis=-1)
    w1, w11 = w if w is not None else w1w11(fn, I1)
    spread = (np.max(lam, axis=-1) - np.min(lam, axis=-1)) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        lamb = 1.0 + 2.0 * np.minimum(w11, 0.0) / w1 * spread
    lamb = np.where(np.isfinite(w1) & (w1 > 0), lamb, np.nan)
    return lamb


def plane_stretches(e1, e2):
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    return np.stack([np.exp(e1), np.exp(e2), np.exp(-e1 - e2)], axis=-1)


def fib_sphere(n):
    """n directions on the upper half sphere (n and -n are the same direction)."""
    k = np.arange(n) + 0.5
    phi = np.arccos(1.0 - k / n)
    th = math.pi * (1.0 + 5 ** 0.5) * k
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)


_DIRS = fib_sphere(20000)


def qmin_search(lam, W1, W2=0.0, W11=0.0, W12=0.0, W22=0.0, normalized=True, dirs=None):
    """Smallest eigenvalue over unit n of the acoustic tensor restricted to m perpendicular to n,
        q(n, m) = 2 W1 (n.bn) + 2 W2 (m.b^-1 m) + 4 W11 (m.bn)^2 - 8 W12 (m.bn)(m.b^-1 n) + 4 W22 (m.b^-1 n)^2,
    for diagonal b = lam^2. With `normalized`, each n's eigenvalue is divided by 2 W1 (n.bn) (the margin Lambda)."""
    n = _DIRS if dirs is None else dirs
    b = np.asarray(lam, float) ** 2
    bn, bin_ = n * b, n / b
    nbn = np.sum(n * bn, axis=1)
    ref = np.where(np.abs(n[:, 0]) < 0.9, 0, 1)
    e = np.zeros_like(n)
    e[np.arange(len(n)), ref] = 1.0
    t1 = np.cross(n, e)
    t1 /= np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(n, t1)
    T = np.stack([t1, t2], axis=1)                                  # (k, 2, 3): orthonormal basis of the plane
    u = np.einsum("kij,kj->ki", T, bn)                              # m . b n
    v = np.einsum("kij,kj->ki", T, bin_)                            # m . b^-1 n
    Bi = np.einsum("kij,j,klj->kil", T, 1.0 / b, T)                 # m . b^-1 m
    M = (2.0 * W1 * nbn)[:, None, None] * np.eye(2)[None] + 2.0 * W2 * Bi \
        + 4.0 * W11 * u[:, :, None] * u[:, None, :] \
        - 4.0 * W12 * (u[:, :, None] * v[:, None, :] + v[:, :, None] * u[:, None, :]) \
        + 4.0 * W22 * v[:, :, None] * v[:, None, :]
    tr, det = M[:, 0, 0] + M[:, 1, 1], M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
    emin = 0.5 * tr - np.sqrt(np.maximum(0.25 * tr * tr - det, 0.0))
    val = emin / (2.0 * W1 * nbn) if normalized else emin
    k = int(np.argmin(val))
    return float(val[k]), n[k]


def checks_ellipticity(springs):
    """(1) q against finite differences of W(F + e m (x) N); (2) the closed form of Lambda against the direction
    search; (3) the clamp's Lambda = 1 - (lam_max - lam_min)^2/I1 on the actual AB springs beyond their clamp."""
    rng = np.random.default_rng(20261124)
    lines = []
    worst_fd, worst_det, n_fd = 0.0, 0.0, 0
    # 40 random states per entry, drawn in this order from one generator. A None entry draws its 40 states without
    # using them, so that every spring below and checks (2) and (3) keep the random states of the 24 Nov 2026 results.
    cases = (("AB", "A95 Grey", "C", 0.05), ("NODE", "A95 Grey", "C", 0.05), None,
             ("AB", "A30 Black", "B", 0.6), ("NODE", "A30 Black", "B", 0.6), None)
    for case in cases:
        if case is None:
            for _ in range(40):
                rng.uniform(-1.0, 1.0, 2), rng.normal(size=3), rng.normal(size=3)
            continue
        model, mat, br, amp = case
        fn = springs[(model, mat, br)]["fn"]
        Wf = (lambda I, fn=fn: fn.W_exact(I)) if isinstance(fn, NodeSpring) else \
            (lambda I, fn=fn: float(fn.W(np.array([I]))[0]))
        for _ in range(40):
            e1, e2 = rng.uniform(-amp, amp, 2)
            lam = plane_stretches(e1, e2)
            F = np.diag(lam)
            n = rng.normal(size=3)
            n /= np.linalg.norm(n)
            m = np.cross(n, rng.normal(size=3))
            m /= np.linalg.norm(m)
            N = F.T @ n
            I1 = float(lam @ lam)
            if not np.isfinite(fn.W1(np.array([I1]))[0]):
                continue
            if np.isfinite(fn.I1_clamp) and abs(I1 - fn.I1_clamp) < 2e-2 * (fn.I1_clamp - 3.0):
                continue                                             # the stencil would straddle the kink
            b = lam * lam
            q = 2 * fn.W1(np.array([I1]))[0] * float(n @ (b * n)) + \
                4 * fn.W11(np.array([I1]))[0] * float(m @ (b * n)) ** 2
            h = 1e-3 * amp
            Ws = [Wf(float(np.sum((F + s * h * np.outer(m, N)) ** 2))) for s in (-2, -1, 0, 1, 2)]
            fd = (-Ws[0] + 16 * Ws[1] - 30 * Ws[2] + 16 * Ws[3] - Ws[4]) / (12 * h * h)
            worst_det = max(worst_det, abs(np.linalg.det(F + 0.1 * np.outer(m, N)) - np.linalg.det(F)))
            worst_fd = max(worst_fd, abs(fd - q) / abs(q))
            n_fd += 1
    lines.append(f"   (1) q = 2 W' (n.bn) + 4 W'' (m.bn)^2 against a 5-point second difference of W(F + e m (x) N), N = F^T n, "
                 f"m perpendicular to n, {n_fd} random states of 4 springs (AB/NODE A95 C, AB/NODE A30 B; both sides "
                 f"of the AB clamps): max relative difference {worst_fd:.1e}; |det(F + 0.1 m (x) N) - det F| "
                 f"<= {worst_det:.1e} (the determinant is constant along these lines)")
    worst = 0.0
    for _ in range(60):
        e1, e2 = rng.uniform(-1.0, 1.0, 2)
        lam = plane_stretches(e1, e2)
        w1 = rng.uniform(0.1, 2.0)
        w11 = -rng.uniform(0.0, 1.0) * w1 / (2.0 * float(lam @ lam)) * rng.uniform(0.5, 4.0)
        closed = 1.0 + 2.0 * w11 / w1 * (lam.max() - lam.min()) ** 2
        found, _ = qmin_search(lam, w1, W11=w11)
        worst = max(worst, abs(found - closed))
    lines.append(f"   (2) Lambda = 1 + 2 (W''/W') (lam_max - lam_min)^2 (W'' < 0) against the search over 20,000 directions, 60 "
                 f"random stretches |eps| <= 1 and random W'' < 0 (both signs of Lambda): max |difference| {worst:.1e}")
    worst_c, n_c = 0.0, 0
    for key in (("AB", "A70 Black", "C"), ("AB", "A95 Grey", "C"), ("AB", "A30 Black", "B")):
        fn = springs[key]["fn"]
        for _ in range(20):
            e1, e2 = rng.uniform(-0.8, 0.8, 2)
            lam = plane_stretches(e1, e2)
            I1 = float(lam @ lam)
            if I1 <= fn.I1_clamp:
                continue
            w1, w11 = float(fn.W1(np.array([I1]))[0]), float(fn.W11(np.array([I1]))[0])
            found, _ = qmin_search(lam, w1, W11=w11)
            worst_c = max(worst_c, abs(found - (1.0 - (lam.max() - lam.min()) ** 2 / I1)))
            n_c += 1
    lines.append(f"   (3) beyond the AB clamp (AB A70 C, A95 C, A30 B; {n_c} states): search against Lambda = 1 - (lam_max - "
                 f"lam_min)^2 / I1: max |difference| {worst_c:.1e}")
    return lines, worst_fd, worst, worst_c


def check_code(springs):
    """W' of this script against the code's alpha/2 (ls_models, ls_node); I1 grids per spring kind."""
    worst = {}
    for key, s in springs.items():
        fn = s["fn"]
        if isinstance(fn, EightChain):
            I1 = np.concatenate([3.0 + np.logspace(-9, 2, 300),
                                 fn.I1_clamp * (1.0 + np.linspace(-1e-6, 1e-6, 21))])
        else:
            I1 = 3.0 + np.concatenate([[0.0], np.logspace(-9, 2, 120)])
        mine = fn.W1(I1)
        code = np.array([s["code_alpha"](float(x)) / 2.0 for x in I1])
        worst[key] = float(np.max(np.abs(mine - code) / np.abs(code)))
    return worst


# ======================================================================================================================
# 3. W', W'' scan
# ======================================================================================================================
def scan_spring(fn):
    """W', W'' and W' + 2 I1 W'' on I1 - 3 in {0} U logspace(-10, log10 SCAN_TOP) (+ points at the clamp)."""
    y = np.concatenate([[0.0], np.logspace(-10, math.log10(SCAN_TOP), 6001)])
    I1 = 3.0 + y
    extra = []
    if np.isfinite(fn.I1_clamp):
        extra = fn.I1_clamp * (1.0 + np.array([-1e-9, -1e-12, 0.0, 1e-12, 1e-9]))
    I1 = np.sort(np.concatenate([I1, extra]))
    if isinstance(fn, NodeSpring):
        w1, w11, fac = fn.W1_W11(I1, return_factor=True)
    else:
        w1, w11, fac = fn.W1(I1), fn.W11(I1), np.full(I1.shape, np.nan)
    dom = np.isfinite(w1)
    cvx = w1 + 2.0 * I1 * w11
    neg = I1[dom & (w11 < 0)]
    return dict(W1_min=float(np.min(w1[dom])), W1_max=float(np.max(w1[dom])),
                W11_min=float(np.min(w11[dom])), cvx_min=float(np.min(cvx[dom])),
                I1_W11_neg_from=float(neg.min()) if neg.size else math.nan,
                fac_min=float(np.nanmin(fac)) if np.isfinite(fac).any() else math.nan,
                I1_top=float(I1[dom].max()))


# ======================================================================================================================
# 4. Paths (workers)
# ======================================================================================================================
class _RecBC:
    """Thin wrapper of an ls_models.BranchBC: records (lam, x) every time simulate asks for P22 (once per sample)."""

    def __init__(self, br):
        self.br, self.spring, self.rec = br, br.spring, []

    def evaluate(self, lam, x, *extra):
        # the published ls_models.BranchBC.evaluate(lam, x); an extra 'acc' argument (28 Nov 2026) belonged to an option
        # of a later retraining that was not adopted and was removed (29 Nov), so only what the caller passes is
        # forwarded (3 Dec 2026)
        return self.br.evaluate(lam, x, *extra)

    def P22(self, lam, x):
        self.rec.append(np.concatenate([lam, x]))
        return self.br.P22(lam, x)


def path_list():
    out = []
    for r in TRAIN_RATES:
        out.append(dict(test="uniaxial_compression", rate=r, orientation=None, set="training"))
    for r in PS_RATES:
        out.append(dict(test="plane_strain", rate=r, orientation=None, set="held_out"))
    for o in ORIENTS:
        out.append(dict(test="tension", rate=0.01, orientation=o, set="held_out"))
    return out


def path_arrays(material, p):
    """lam1, t, simulate mode and lam_v bound of a path, exactly as predict_newdata.build_jobs."""
    if p["test"] == "uniaxial_compression":
        c = ND.training_uc(material, p["rate"])
        return c["lam"], c["t"], "uniaxial", "on"
    b = ND.block(material, p["test"], p["rate"], p["orientation"])
    if p["test"] == "plane_strain":
        return b["lam1"], b["t"], "plane_strain", "on"
    return b["lam1"], b["t"], "uniaxial", "off"


def _le(lam, x):
    lv = np.exp(np.c_[x[:, 0], x[:, 1], -x[:, 0] - x[:, 1]])
    return lam / lv


def run_path(job):
    model, mat, k = job
    p = path_list()[k]
    lam1, t, mode, bound = path_arrays(mat, p)
    t0 = time.perf_counter()
    res = dict(model=model, material=mat, k=k, **p, lam1=np.asarray(lam1, float))
    m = LM.Model(mat) if model == "AB" else LN.ModelNODE(mat)
    mm = types.SimpleNamespace(A=m.A, B=_RecBC(m.B), C=_RecBC(m.C))
    keep = (LM.X_LO, LM.X_HI)
    LM.X_LO, LM.X_HI = PN.BOUND_OFF if bound == "off" else PN.BOUND_ON
    try:
        out = LM.simulate(mm, lam1, t, mode)
    finally:
        LM.X_LO, LM.X_HI = keep
    RB, RC = np.array(mm.B.rec), np.array(mm.C.rec)
    if len(RB) != len(lam1) or len(RC) != len(lam1):
        raise RuntimeError(f"{model} {mat} {k}: {len(RB)} / {len(RC)} records for {len(lam1)} samples")
    lam = RB[:, :3]
    res["stretch"] = {"A": lam, "B": _le(lam, RB[:, 3:5]), "C": _le(lam, RC[:, 3:5])}
    red = {}
    for br in "BC":                                         # the soft tanh cap of the B, C stresses (P_SCALE)
        le = res["stretch"][br]
        I1e = np.sum(le * le, axis=1)
        al = np.array([getattr(m, br).spring.alpha(float(v)) for v in I1e])
        z = np.abs(al * (le[:, 0] ** 2 - le[:, 2] ** 2) / lam[:, 0]) / LM.P_SCALE
        with np.errstate(invalid="ignore", divide="ignore"):
            red[br] = float(np.nanmax(np.where(z > 1e-12, 1.0 - np.tanh(z) / z, 0.0)))
    res["tanh_reduction"] = red
    res["bound_hits"] = int(out["bound_hits"])
    res["P11"] = np.asarray(out["P_total"], float)
    res["run_s"] = time.perf_counter() - t0
    return res


def run_paths(workers):
    jobs = [(m, mat, k) for m in MODELS for mat in MATS for k in range(len(path_list()))]
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(run_path, jobs):
            out[(r["model"], r["material"], r["k"])] = r
    return out


def path_label(p):
    if p["test"] == "uniaxial_compression":
        return f"compression {p['rate']:g} /s (training)"
    if p["test"] == "plane_strain":
        return f"plane strain {p['rate']:g} /s"
    return f"tension {p['rate']:g} /s {p['orientation']} deg"


def check_npz(paths):
    """max |P11 - P11_model of newdata_predictions.npz| over the runs present there."""
    d = np.load(PRED_NPZ)
    worst, n = {}, 0
    for (model, mat, k), r in paths.items():
        name = f"{model}|" + ND.curve_key(mat, r["test"], r["rate"], r["orientation"]) + "|P11_model"
        if name in d.files:
            worst[(model, mat, k)] = float(np.max(np.abs(d[name] - r["P11"])))
            n += 1
    return worst, n


# ======================================================================================================================
# 5. I2 sign
# ======================================================================================================================
def r_nh(eps, mode):
    """Neo-Hookean (any I1-only spring with constant W') ratio test / compression at equal true strain."""
    e = np.asarray(eps, float)
    if mode == "plane_strain":
        return (np.exp(2 * e) - np.exp(-2 * e)) / (np.exp(e) - np.exp(-2 * e))
    return np.exp(e)


def r_i2(eps, beta, mode):
    """R_MR / R_NH at equal true strain for beta = C2/C1."""
    e = np.asarray(eps, float)
    if math.isinf(beta):
        return np.exp(-e) if mode == "plane_strain" else np.exp(-2 * e)
    if mode == "plane_strain":
        return (1.0 + beta) / (1.0 + beta * np.exp(e))
    return (1.0 + beta * np.exp(-e)) / (1.0 + beta * np.exp(e))


def beta_required(r, eps, mode):
    """beta with r_I2(eps, beta) = r; inf if r is at or below the floor (beta -> inf)."""
    den = r * math.exp(eps) - (1.0 if mode == "plane_strain" else math.exp(-eps))
    return (1.0 - r) / den if den > 0 else math.inf


def mr_loss_eps(beta):
    """True strain at which MR (C1 > 0, C2 = beta C1 < 0) stops being strongly elliptic along the three test paths:
    lam_max^2 = 1/|beta|; compression lam_max^2 = e^eps, plane strain and tension e^2eps."""
    if beta >= 0:
        return {m: math.inf for m in ("uniaxial_compression", "plane_strain", "tension")}
    L = math.log(1.0 / abs(beta))
    return {"uniaxial_compression": L, "plane_strain": L / 2.0, "tension": L / 2.0}


def _test_lam(mode, eps):
    if mode == "uniaxial_compression":
        return np.array([math.exp(-eps), math.exp(eps / 2), math.exp(eps / 2)])
    if mode == "plane_strain":
        return np.array([math.exp(-eps), 1.0, math.exp(eps)])
    return np.array([math.exp(eps), math.exp(-eps / 2), math.exp(-eps / 2)])


def check_mr_loss():
    """The closed form of mr_loss_eps against the direction search (sign of the smallest eigenvalue just below and
    just above the predicted strain), beta = -0.2, -0.5, -0.8, and beta >= 0 elliptic up to eps 1.5."""
    worst_ok = True
    for beta in (-0.2, -0.5, -0.8):
        for mode, e in mr_loss_eps(beta).items():
            below = qmin_search(_test_lam(mode, 0.98 * e), 1.0, W2=beta, normalized=False)[0]
            above = qmin_search(_test_lam(mode, 1.02 * e), 1.0, W2=beta, normalized=False)[0]
            worst_ok &= (below > 0) and (above < 0)
    for beta in (0.0, 0.5, 4.0):
        for mode in ("uniaxial_compression", "plane_strain", "tension"):
            worst_ok &= all(qmin_search(_test_lam(mode, e), 1.0, W2=beta, normalized=False)[0] > 0
                            for e in (0.25, 0.75, 1.5))
    return worst_ok


def mr_fit(material, rate, eps_hi):
    """MR fitted to the loading branch of our compression training curve on eps in [EPS_FIT_LO, eps_hi]: free least
    squares, nonnegative (C1, C2 >= 0), neo-Hookean (C2 = 0) and every fixed beta of MR_BETAS (scale only).
    sigma = 2 (1/lam - lam^2)(C1 + C2/lam), lam = e^-eps."""
    from scipy.optimize import nnls
    u = ND.training_uc(material, rate)
    L = (u["branch"] == "loading") & u["keep"]
    e, s = u["eps_true"][L], u["sigma_true"][L]
    k = (e >= EPS_FIT_LO) & (e <= eps_hi)
    e, s = e[k], s[k]
    lam = np.exp(-e)
    g = 2.0 * (1.0 / lam - lam ** 2)
    A = np.c_[g, g / lam]
    rngs = float(np.ptp(s))
    out = {}

    def rec(name, c):
        res = A @ c - s
        out[name] = dict(C1=float(c[0]), C2=float(c[1]), beta=float(c[1] / c[0]) if c[0] > 0 else math.inf,
                         nrmse=float(np.sqrt(np.mean(res ** 2)) / rngs))

    rec("free", np.linalg.lstsq(A, s, rcond=None)[0])
    rec("nonneg", nnls(A, s)[0])
    for beta in MR_BETAS:
        a = A[:, 1] if math.isinf(beta) else A[:, 0] + beta * A[:, 1]
        sc = float(a @ s / (a @ a))
        rec(f"beta={beta:g}", np.array([0.0, sc]) if math.isinf(beta) else np.array([sc, beta * sc]))
    out["n"], out["eps_range"] = int(e.size), (float(e.min()), float(e.max()))
    return out


def i2_analysis():
    import fig_newdata as FN                       # read only: its Predictions and mode_ratio (the measured residuals)
    pred = FN.Predictions()
    tests = [("plane_strain", 0.01, None), ("plane_strain", 0.001, None),
             ("tension", 0.01, 0), ("tension", 0.01, 45), ("tension", 0.01, 90)]
    fits, rows, ranges, data_ratio = {}, [], {}, {}
    for mat in MATS:
        eps_hi = max(b["eps_peak"] for b in ND.blocks(material=mat))
        for rate in PS_RATES:
            fits[(mat, rate)] = mr_fit(mat, rate, eps_hi)
        for mode, rate, ori in tests:
            mr = FN.mode_ratio(pred, mat, mode, rate, ori, eps_from=0.10)
            res = mr["models"]["AB"]["residual"]
            ranges[(mat, mode, rate, ori)] = (float(res.min()), float(res.max()), float(mr["eps_peak"]))
            rv = mr["models"]["AB"]["review"]
            data_ratio[(mat, mode, rate, ori)] = (mr["eps"], mr["data_ratio"], mr["models"]["AB"]["model_ratio"])
            for eps, r in zip(rv["eps"], rv["resid"]):
                beta = beta_required(float(r), float(eps), mode)
                floor = math.exp(-eps) if mode == "plane_strain" else math.exp(-2 * eps)
                rows.append(dict(material=mat, mode=mode, rate=rate, orientation=ori, eps=float(eps), resid=float(r),
                                 beta=beta, floor=floor, eps_peak=float(mr["eps_peak"]),
                                 loss=mr_loss_eps(beta) if np.isfinite(beta) else None))
    return fits, rows, ranges, data_ratio


# ======================================================================================================================
# 6. Figure
# ======================================================================================================================
# energy_convexity.png shows the NODE springs only (the AB springs are in the txt and csv). Rows: the
# spring of branch B and of branch C; columns: A30, A70, A95. Axes: the spring's principal elastic stretches lam1e,
# lam2e (lam3e = 1/(lam1e lam2e)); colour: its free energy psi(I1e) [MJ m^-3 = MPa] (the paper's psi; W elsewhere here).
FIG_ROWS = [  # branch of the NODE spring, stretch window of both axes, ticks and their format, row label
    dict(branch="B", lim=(0.2, 2.4), ticks=(0.5, 1.0, 1.5, 2.0), tfmt="{:.1f}", label="NODE spring B",
         sub="slow branch, stretches 0.2–2.4"),
    dict(branch="C", lim=(0.95, 1.05), ticks=(0.96, 1.0, 1.04), tfmt="{:.2f}", label="NODE spring C",
         sub="fast branch, stretches 0.95–1.05"),
]
FIG_LEVELS = (-4.0, 2.0)          # log10 psi [MJ m^-3]: one colour scale, half-decade bands, values capped to it
FIG_TESTS = ("uniaxial_compression", "plane_strain", "tension")


def figure(springs, paths, train_max, out_png):
    """Energy of the NODE springs B and C on the plane of their principal elastic stretches, with the training range
    (largest I1e on the four compression training curves) and the elastic paths of every test run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects as pe
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
    from matplotlib.lines import Line2D

    # the style of fig_newdata.py (copied: rcParams, palette, sizes; fig_newdata is not imported here)
    DARK = "#2B2B2B"
    PATH_COLOR = {"uniaxial_compression": DARK, "plane_strain": "#7E5AA6", "tension": "#D06A2C"}
    PANEL = 2.45
    FS_LABEL, FS_TICK, FS_TITLE, FS_TEXT, FS_LEGEND, FS_ROW, FS_LETTER = 12, 11, 12.5, 10.5, 11, 12.5, 12.5
    LW_PATH, LW_HALO = 2.3, 1.8
    plt.rcParams.update({
        "font.family": "Arial", "font.size": FS_TEXT,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.cal": "Arial",
        "axes.labelsize": FS_LABEL, "axes.titlesize": FS_TITLE, "axes.titlepad": 6.0,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "axes.grid": False, "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "text.color": "black",
        "legend.fontsize": FS_LEGEND, "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": DARK,
        "legend.framealpha": 1.0, "savefig.dpi": 300,
    })
    CMAP = LinearSegmentedColormap.from_list(
        "energy", ["#F3F7FB", "#D6E5F2", "#B3CFE7", "#88B3D9", "#5E95C8", "#3C77B2", "#275C97", "#18437A",
                   "#0D2D59"])
    lo, hi = FIG_LEVELS
    levels = np.arange(lo, hi + 1e-9, 0.5)
    norm = BoundaryNorm(levels, CMAP.N)

    left, right, top, bottom, wgap, hgap = 1.22, 0.25, 0.42, 1.62, 0.24, 0.64
    W = left + 3 * PANEL + 2 * wgap + right
    H = bottom + 2 * PANEL + hgap + top
    fig = plt.figure(figsize=(W, H))
    axes = np.empty((2, 3), dtype=object)
    for i in range(2):
        for j in range(3):
            x0 = left + j * (PANEL + wgap)
            y0 = bottom + (1 - i) * (PANEL + hgap)
            axes[i, j] = fig.add_axes([x0 / W, y0 / H, PANEL / W, PANEL / H])

    printed, cf = [], None
    for i, rowd in enumerate(FIG_ROWS):
        br, (a, b) = rowd["branch"], rowd["lim"]
        g = np.linspace(a, b, 601)
        L1, L2 = np.meshgrid(g, g)
        Q = L1 ** 2 + L2 ** 2 + (L1 * L2) ** -2 - 3.0               # I1e - 3 of (lam1e, lam2e, 1/(lam1e lam2e))
        for j, mat in enumerate(MATS):
            ax = axes[i, j]
            key = ("NODE", mat, br)
            psi = springs[key]["fn"].W(3.0 + Q.ravel()).reshape(Q.shape)          # MJ m^-3 = MPa
            cf = ax.contourf(L1, L2, np.clip(np.log10(np.maximum(psi, 1e-300)), lo, hi), levels=levels, cmap=CMAP,
                             norm=norm, zorder=0)
            Itr = train_max[key]
            ax.contour(L1, L2, Q, levels=[Itr - 3.0], colors=[DARK], linewidths=1.25, zorder=5)
            # test directions of the TOTAL stretch: uniaxial lam2 = lam1^-1/2 (compression lam1 < 1, tension lam1 > 1),
            # plane strain lam2 = 1 (compression, lam1 < 1)
            lc, lt = np.linspace(a, 1.0, 300), np.linspace(1.0, b, 300)
            for mode, (x, y) in (("uniaxial_compression", (lc, lc ** -0.5)), ("tension", (lt, lt ** -0.5)),
                                 ("plane_strain", (lc, np.ones_like(lc)))):
                ax.plot(x, y, color=PATH_COLOR[mode], lw=0.9, ls=(0, (3.0, 2.2)), zorder=4, dash_capstyle="butt",
                        path_effects=[pe.Stroke(linewidth=1.7, foreground="white", alpha=0.35), pe.Normal()])
            # the elastic paths of every run (compression = the 4 training rates, plane strain 2 rates, tension 3
            # orientations): white halos first, then the lines, so that overlapping runs leave no notch
            runs = {m: [] for m in FIG_TESTS}
            for k, p in enumerate(path_list()):
                le = paths[("NODE", mat, k)]["stretch"][br]
                runs[p["test"]].append(le)
            for m in FIG_TESTS:
                for le in runs[m]:
                    ax.plot(le[:, 0], le[:, 1], color="white", lw=LW_PATH + LW_HALO, solid_capstyle="round",
                            solid_joinstyle="round", zorder=6)
            for z, m in enumerate(FIG_TESTS):
                for le in runs[m]:
                    ax.plot(le[:, 0], le[:, 1], color=PATH_COLOR[m], lw=LW_PATH, solid_capstyle="round",
                            solid_joinstyle="round", zorder=7 + 0.1 * z)
            # no marker at (1, 1): every path starts there, and a dot hid the A30 tension paths (lam1e within 2 %)
            ax.set_xlim(a, b)
            ax.set_ylim(a, b)
            ax.set_aspect("equal")
            ax.set_xticks(rowd["ticks"])
            ax.set_yticks(rowd["ticks"])
            tl = [rowd["tfmt"].format(v) for v in rowd["ticks"]]
            ax.set_xticklabels(tl)
            ax.set_yticklabels(tl if j == 0 else [])
            ax.set_xlabel(r"$\lambda_{1,e}$", labelpad=2)
            if j == 0:
                ax.set_ylabel(r"$\lambda_{2,e}$")
                ax.yaxis.set_label_coords(-0.18, 0.5)          # the same place in both rows (tick labels differ)
            if i == 0:
                ax.set_title(nd_short(mat))
            # the label follows the scan of section 3 (W' > 0 and W'' >= 0 on I1e - 3 up to SCAN_TOP)
            sc = scan_spring(springs[key]["fn"])
            lab = "polyconvex" if (sc["W1_min"] > 0 and sc["W11_min"] >= 0) else "polyconvexity not verified"
            ax.text(0.965, 0.965, lab, transform=ax.transAxes, ha="right", va="top", fontsize=FS_TEXT - 0.5,
                    zorder=10, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.85))
            n_out = sum(int(np.sum((le[:, :2] < a) | (le[:, :2] > b))) for m in FIG_TESTS for le in runs[m])
            ext = "; ".join(f"{m.replace('uniaxial_', '').replace('_', ' ')} lam1e "
                            f"{min(le[:, 0].min() for le in runs[m]):.4f}-{max(le[:, 0].max() for le in runs[m]):.4f}"
                            for m in FIG_TESTS)
            printed.append(f"   panel {nd_short(mat)} {br}: window lam {a:g}-{b:g}; psi there {psi.min():.2e} - "
                           f"{psi.max():.2e} MJ m^-3 (colours capped to 1e{lo:g} - 1e{hi:g}); training I1e - 3 = "
                           f"{Itr - 3:.4g}; elastic paths: {ext}; path samples outside the window {n_out}; label "
                           f"'{lab}' (min W' {sc['W1_min']:.3g}, min W'' {sc['W11_min']:.3g} MPa)")
        bb0 = axes[i, 0].get_position()
        yc = bb0.y0 + bb0.height / 2
        fig.text(0.20 / W, yc, rowd["label"], rotation=90, ha="center", va="center", fontsize=FS_ROW,
                 fontweight="bold")
        fig.text(0.42 / W, yc, rowd["sub"], rotation=90, ha="center", va="center", fontsize=FS_TEXT)
    for k, ax in enumerate(np.ravel(axes)):
        ax.text(-0.04, 1.03, f"({chr(ord('a') + k)})", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FS_LETTER, fontweight="bold")
    # key strip: legend under columns 1-2, a short colour bar (capped, no extension arrows) under column 3
    handles = [Line2D([], [], color=PATH_COLOR["uniaxial_compression"], lw=LW_PATH),
               Line2D([], [], color=PATH_COLOR["plane_strain"], lw=LW_PATH),
               Line2D([], [], color=PATH_COLOR["tension"], lw=LW_PATH),
               Line2D([], [], color="#6E6E6E", lw=0.9, ls=(0, (3.0, 2.2))),
               Line2D([], [], color=DARK, lw=1.25)]
    labels = ["compression (training)", "plane strain", "tension", "test direction", r"training range of $I_{1,e}$"]
    bl = axes[1, 0].get_position()
    br_ = axes[1, 1].get_position()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=((bl.x0 + br_.x1) / 2, 0.74 / H), ncol=3,
               handlelength=2.2, handletextpad=0.55, columnspacing=1.1, borderpad=0.45, borderaxespad=0.0)
    b3 = axes[1, 2].get_position()
    cbw, cbh = 1.75, 0.10
    cax = fig.add_axes([(b3.x0 * W + (PANEL - cbw) / 2) / W, 0.62 / H, cbw / W, cbh / H])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal")
    dec = np.arange(lo, hi + 1e-9, 2.0)
    cb.set_ticks(dec)
    cb.set_ticklabels([("$\\leq$" if v == lo else "$\\geq$" if v == hi else "") + f"$10^{{{int(v)}}}$" for v in dec])
    cb.ax.tick_params(labelsize=FS_TICK - 1, width=0.8, length=2.5, pad=2)
    cb.outline.set_linewidth(0.8)
    cb.ax.xaxis.set_label_position("top")
    cb.set_label(r"$\psi$ [MJ m$^{-3}$]", fontsize=FS_LABEL, labelpad=4)
    fig.text((bl.x0 + b3.x1) / 2, 0.12 / H, r"polyconvex: $\partial\psi/\partial I_{1,e} > 0$ and non-decreasing in "
             r"$I_{1,e}$, verified up to $I_{1,e} - 3 = 10^{" + f"{math.log10(SCAN_TOP):.0f}" + "}$", ha="center",
             va="bottom", fontsize=FS_TEXT)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return printed


# ======================================================================================================================
# 7. Main
# ======================================================================================================================
def fmt(x, f="{:.3g}"):
    if x is None:
        return "nan"
    if isinstance(x, float) and math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return f.format(x)


def nd_short(mat):
    return ND.SHORT[mat]


def status_of(fn, sc):
    """Domain and convexity status of a spring (text)."""
    if isinstance(fn, NodeSpring):
        return (f"all I1; W' > 0 and W'' > 0 for I1 - 3 in [0, {SCAN_TOP:g}], verified for the 16-step map (step factors "
                f">= {sc['fac_min']:.3f}): polyconvex, strictly convex in F, strongly elliptic, smooth there")
    return (f"all I1 (clamp); W'' > 0 for I1 <= I1c = {fn.I1_clamp:.6g}, W'' < 0 beyond (W linear in |F|): convex in F "
            f"but not strictly beyond I1c, C1 not C2 at I1c, strongly elliptic everywhere")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()
    a.workers = min(a.workers, 8)
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    T0 = time.time()
    assert (LM.X_LO, LM.X_HI) == PN.BOUND_ON, "ls_models bound differs from the trained [0.2, 1.5]"
    springs = build_springs()
    print(f"springs built ({time.time() - T0:.1f} s)", flush=True)
    code_err = check_code(springs)
    print(f"W' against the code: max {max(code_err.values()):.1e} ({time.time() - T0:.1f} s)", flush=True)
    ell_lines, worst_fd, worst_closed, worst_clamp = checks_ellipticity(springs)
    mr_ok = check_mr_loss()
    print(f"ellipticity checks done ({time.time() - T0:.1f} s)", flush=True)
    scans = {k: scan_spring(s["fn"]) for k, s in springs.items()}
    node_tab_err = 0.0
    for k, s in springs.items():
        if isinstance(s["fn"], NodeSpring):
            for y in (1e-6, 1e-3, 0.05, 0.5, 3.0, 30.0, 300.0):
                node_tab_err = max(node_tab_err, abs(float(s["fn"].W(np.array([3.0 + y]))[0]) /
                                                     s["fn"].W_exact(3.0 + y) - 1.0))
    print(f"springs scanned ({time.time() - T0:.1f} s)", flush=True)

    paths = run_paths(a.workers)
    npz_err, n_npz = check_npz(paths)
    print(f"{len(paths)} paths re-run ({time.time() - T0:.1f} s); P11 against the npz on {n_npz} runs: max "
          f"{max(npz_err.values()):.1e} MPa", flush=True)

    # per spring: training range and path statistics
    train_max, stats = {}, {}
    for key, s in springs.items():
        model, mat, br = key
        fn = s["fn"]
        rows = []
        for k, p in enumerate(path_list()):
            r = paths[(model, mat, k)]
            le = r["stretch"][br]
            I1 = np.sum(le * le, axis=1)
            w1, w11 = w1w11(fn, I1)
            lamb = ellip_margin(fn, le, (w1, w11))
            beyond = (I1 > fn.I1_clamp) if np.isfinite(fn.I1_clamp) else np.zeros(I1.shape, bool)
            i = int(np.argmax(I1))               # the most stretched state: smallest eigenvalue over 20,000 directions
            qmin = qmin_search(le[i], float(w1[i]), W11=float(w11[i]), normalized=False)[0]
            rows.append(dict(p=p, I1_max=float(I1.max()), n_beyond_clamp=int(beyond.sum()), n=int(I1.size),
                             margin_min=float(np.nanmin(lamb)), W11_min=float(np.nanmin(w11)),
                             qmin=qmin, qmin_ref=2.0 * float(w1[i]) * float(np.min(le[i])) ** 2, w11_at=float(w11[i]),
                             tanh_red=r["tanh_reduction"].get(br, math.nan),
                             npz=npz_err.get((model, mat, k), math.nan), bound_hits=r["bound_hits"]))
        train_max[key] = max(x["I1_max"] for x in rows if x["p"]["set"] == "training")
        stats[key] = rows

    # plane statistics on |eps1|, |eps2| <= WINDOW
    g = np.linspace(-WINDOW, WINDOW, 401)
    E1, E2 = np.meshgrid(g, g)
    LAM = plane_stretches(E1, E2)
    I1p = np.sum(LAM * LAM, axis=-1)
    plane = {}
    for key, s in springs.items():
        fn = s["fn"]
        w = w1w11(fn, I1p)
        lamb = ellip_margin(fn, LAM, w)
        clamp = (I1p > fn.I1_clamp) if np.isfinite(fn.I1_clamp) else np.zeros(I1p.shape, bool)
        plane[key] = dict(margin_min=float(np.nanmin(lamb)), frac_clamp=float(np.mean(clamp)))

    # tangent jump at the AB clamp along uniaxial compression (spring alone, Cauchy stress)
    def uni_tangent(fn, lam, side):
        I1 = lam * lam + 2.0 / lam
        if side == "in":
            w1 = fn.mu / 6.0 * (9.0 * fn.N - I1) / (3.0 * fn.N - I1)
            w11 = fn.mu * fn.N / (3.0 * fn.N - I1) ** 2
        else:
            w1 = fn.mu / 6.0 * math.sqrt(3.0 * fn.N / I1) * fn.L_max
            w11 = -w1 / (2.0 * I1)
        dI1 = 2.0 * lam - 2.0 / lam ** 2                 # sigma = 2 W' (lam^2 - 1/lam)
        return 2.0 * w11 * dI1 * (lam * lam - 1.0 / lam) + 2.0 * w1 * (2.0 * lam + 1.0 / lam ** 2)

    jumps = {}
    for key, s in springs.items():
        fn = s["fn"]
        if key[0] == "AB" and isinstance(fn, EightChain) and fn.I1_clamp > 3.0:
            ec, et = uniaxial_strain_at_I1(fn.I1_clamp)
            lc = math.exp(-ec)
            jumps[key] = (ec, et, uni_tangent(fn, lc, "in") / uni_tangent(fn, lc, "out"),
                          float(fn.W1(np.array([fn.I1_clamp]))[0]) / float(fn.W1(np.array([3.0]))[0]))

    print(f"statistics done ({time.time() - T0:.1f} s); I2 analysis ...", flush=True)
    fits, i2rows, i2ranges, i2data = i2_analysis()
    print(f"I2 done ({time.time() - T0:.1f} s)", flush=True)

    # ---- CSV -----------------------------------------------------------------------------------------------------------
    import pandas as pd
    recs = []
    for key, s in springs.items():
        model, mat, br = key
        fn, sc, pl = s["fn"], scans[key], plane[key]
        ec, et = uniaxial_strain_at_I1(fn.I1_clamp)
        base = dict(model=model, material=mat, branch=br, spring_type=fn.kind, stretch=s["stretch"],
                    shared_with=s["shared_with"], mu_MPa=s["mu"], N=s["N"], c_NODE_MPa=s["c"],
                    x_max=fn.x_max if fn.x_max is not None else math.nan, I1_clamp=fn.I1_clamp,
                    I1_lock=fn.I1_lock, eps_UC_at_limit=ec, eps_T_at_limit=et,
                    W1_at_3_MPa=float(fn.W1(np.array([3.0]))[0]), W11_at_3_MPa=float(fn.W11(np.array([3.0]))[0]),
                    scan_I1_top=sc["I1_top"], W1_min=sc["W1_min"], W11_min_in_domain=sc["W11_min"],
                    W1_plus_2I1W11_min=sc["cvx_min"], I1_W11_negative_from=sc["I1_W11_neg_from"],
                    node_step_factor_min=sc["fac_min"], code_rel_err_W1=code_err[key],
                    window_margin_min=pl["margin_min"], window_frac_clamped=pl["frac_clamp"],
                    I1e_train_max=train_max[key])
        recs.append(dict(base, path="spring", set="", test="", rate_per_s=math.nan, orientation_deg="",
                         I1_max=math.nan, frac_to_lock=math.nan, frac_to_clamp=math.nan, n_beyond_clamp=0,
                         n_samples=0, frac_of_train_range=math.nan, margin_min_path=math.nan,
                         W11_min_path=math.nan, qmin_MPa_at_I1max=math.nan, qmin_2W1lammin2_MPa=math.nan,
                         tanh_reduction_max=math.nan, P11_check_MPa=math.nan, bound_hits=0))
        for x in stats[key]:
            p = x["p"]
            recs.append(dict(base, path=path_label(p), set=p["set"], test=p["test"], rate_per_s=p["rate"],
                             orientation_deg="" if p["orientation"] is None else p["orientation"],
                             I1_max=x["I1_max"],
                             frac_to_lock=(x["I1_max"] - 3) / (fn.I1_lock - 3) if np.isfinite(fn.I1_lock) else math.nan,
                             frac_to_clamp=(x["I1_max"] - 3) / (fn.I1_clamp - 3) if np.isfinite(fn.I1_clamp) else math.nan,
                             n_beyond_clamp=x["n_beyond_clamp"], n_samples=x["n"],
                             frac_of_train_range=(x["I1_max"] - 3) / (train_max[key] - 3),
                             margin_min_path=x["margin_min"], W11_min_path=x["W11_min"],
                             qmin_MPa_at_I1max=x["qmin"], qmin_2W1lammin2_MPa=x["qmin_ref"],
                             tanh_reduction_max=x["tanh_red"], P11_check_MPa=x["npz"], bound_hits=x["bound_hits"]))
    df = pd.DataFrame(recs)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        fh.write("# Convexity, polyconvexity and strong ellipticity of every spring (convexity_springs.py, 24 Nov 2026)\n")
        fh.write("# One 'spring' row per (model, material, branch), then one row per simulated path (elastic stretch of that "
                 "branch; branch A: total stretch). W1 = dW/dI1 = alpha/2, W11 = d2W/dI1^2 [MPa].\n")
        fh.write("# Sufficient polyconvexity: W1 > 0 and W11 >= 0. Convex in F: W1 >= 0 and W1 + 2 I1 W11 >= 0. Strong "
                 "ellipticity margin Lambda = 1 + 2 min(W11, 0)/W1 (lam_max - lam_min)^2 (> 0: elliptic; 1 if W11 >= 0).\n")
        fh.write(f"# window_*: the principal log-strain plane |eps1|, |eps2| <= {WINDOW:g} (eps3 = -eps1 - eps2), 401 x 401 "
                 "points. eps_UC/T_at_limit: uniaxial true strain (compression, tension) at the clamp (AB springs). "
                 "frac_to_lock = (I1_max - 3)/(I1_lock - 3); frac_to_clamp likewise; frac_of_train_range = "
                 "(I1_max - 3)/(I1e_train_max - 3), I1e_train_max = max over our 4 compression training curves "
                 "(0.001-0.5 /s).\n")
        fh.write("# Paths as predict_newdata (lam_v bound on in compression and plane strain, off in tension); "
                 "n_beyond_clamp = samples with I1 > I1_clamp (W11 < 0 there); qmin_MPa_at_I1max = smallest eigenvalue "
                 "of the acoustic tensor restricted to m "
                 "perpendicular to n, over 20,000 directions n, at the path's most stretched state (> 0: elliptic); "
                 "qmin_2W1lammin2_MPa = its closed form 2 W1 lam_min^2, exact when W11 >= 0; P11_check_MPa = max "
                 "|P11 - newdata_predictions.npz| where that run exists; tanh_reduction_max = max of 1 - tanh(z)/z, "
                 "z = |P_branch|/225 MPa (the soft stress cap of B, C).\n")
        df.to_csv(fh, index=False, float_format="%.8g", lineterminator="\n")

    # ---- TXT -----------------------------------------------------------------------------------------------------------
    L = []
    L.append("Convexity, polyconvexity and strong ellipticity of the springs, and the sign of an I2 term")
    L.append(f"convexity_springs.py, run {time.strftime('%Y-%m-%d %H:%M')} (analyses of 24 Nov "
             "2026). An evaluation: no model change, nothing trained.")
    L.append("")
    L.append("== 0. Settings")
    L.append("   Springs read from the checkpoints through ls_models (AB) and ls_node (NODE; A is the AB file). Every "
             "spring is I1-only (alpha = 2 W').")
    L.append("   Paths: every test of predict_newdata re-run with the same settings: compression = our training curves at "
             "0.001, 0.01, 0.1, 0.5 /s (bound on); plane strain 0.01, 0.001 /s (bound on); tension 0.01 /s, 0/45/90 deg "
             "(bound off). Elastic stretches lam_e = lam/lam_v read at every output sample.")
    L.append(f"   Plane statistics on |eps1|, |eps2| <= {WINDOW:g} (eps3 = -eps1 - eps2), 401 x 401 points. W', W'' scanned "
             f"on I1 - 3 in {{0}} U [1e-10, {SCAN_TOP:g}] (6001 log points + points at the clamp).")
    L.append("   Criteria and formulas: the docstring of convexity_springs.py.")
    L.append("")
    L.append("== 1. Checks")
    L.append(f"   W' of this script against the code's alpha/2 (ls_models BranchA/SpringAB, ls_node SpringNODE), every "
             f"spring, I1 - 3 from 1e-9 to 100 and around the clamp: max relative difference "
             f"{max(code_err.values()):.1e}")
    L.append(f"   NODE energy table (log-log interpolation, used by the figure) against direct Gauss-Legendre quadrature, "
             f"I1 - 3 = 1e-6 ... 300: max relative difference {node_tab_err:.1e}")
    L.extend(ell_lines)
    L.append(f"   (4) Mooney-Rivlin with C2 < 0 loses strong ellipticity exactly where lam_max^2 = C1/|C2| (beta -0.2, "
             f"-0.5, -0.8 on the three test paths, search on both sides at +-2 % of the predicted strain), and stays "
             f"elliptic for C2 >= 0 (beta 0, 0.5, 4; eps 0.25-1.5): {'confirmed' if mr_ok else 'FAILED'}")
    L.append(f"   Re-run paths: {len(paths)}; P11 against results/newdata_predictions.npz on the {n_npz} runs that exist "
             f"there: max |difference| {max(npz_err.values()):.1e} MPa; lam_v bound hits "
             f"{sum(r['bound_hits'] for r in paths.values())}")
    L.append("")
    L.append("== 2. The springs: domain, sufficient polyconvexity (W' > 0, W'' >= 0), convexity in F, strong ellipticity")
    L.append("   AB eight-chain (Pade): W = mu/6 (I1 - 3) - mu N ln[(3N - I1)/(3N - 3)], W' = mu/6 (9N - I1)/(3N - I1), "
             "W'' = mu N/(3N - I1)^2 > 0 below the lock 3N.")
    L.append("   AB beyond the clamp I1c = 3N x_max^2: W' = mu/6 sqrt(3N/I1) Linv(x_max) ~ I1^-1/2, W'' = -W'/(2 I1) < 0, "
             "W linear in |F|, W' + 2 I1 W'' = 0: convex in F, not strictly; margin Lambda = 1 - (lam_max - lam_min)^2/I1 "
             "> 0 (elliptic).")
    L.append("")
    hdr = (f"   {'model':6s} {'mat':4s} br  {'2W1(3)':>8s} {'N':>8s} {'I1c - 3':>9s} {'lock - 3':>9s} {'eps UC/T at limit':>17s} "
           f"{'min W11':>10s} {'min(W1+2I1W11)':>14s} {'margin min':>10s} {'clamp':>6s}  status")
    L.append(hdr)
    for key in springs:
        model, mat, br = key
        fn, sc, pl = springs[key]["fn"], scans[key], plane[key]
        ec, et = uniaxial_strain_at_I1(fn.I1_clamp)
        L.append(f"   {model:6s} {nd_short(mat):4s} {br:2s}  {2 * float(fn.W1(np.array([3.0]))[0]):8.4g} "
                 f"{fmt(fn.N, '{:.5f}'):>8s} {fmt(fn.I1_clamp - 3, '{:.4g}'):>9s} {fmt(fn.I1_lock - 3, '{:.4g}'):>9s} "
                 f"{(fmt(ec, '{:.3f}') + ' / ' + fmt(et, '{:.3f}')):>17s} {sc['W11_min']:10.3g} {sc['cvx_min']:14.4g} "
                 f"{fmt(pl['margin_min'], '{:.4f}'):>10s} {pl['frac_clamp']:6.1%}  "
                 f"{status_of(fn, sc)}" + ("   [the same spring as AB A]" if springs[key]["shared_with"] == "AB A" else ""))
    L.append("   2W1(3) = alpha(3) = small-strain shear modulus [MPa]; min W11 over the domain (I1 - 3 <= 1e4); margin min = "
             f"smallest Lambda on the plane window |eps| <= {WINDOW:g}; clamp = share of that window beyond the clamp; "
             "eps UC/T at limit = uniaxial compression / tension true strain where I1 reaches the clamp (AB springs).")
    L.append("")
    L.append("   The AB clamps: W' at the clamp / W'(3), and the drop of the spring's uniaxial tangent d sigma/d lam across it")
    for key, (ec, et, ratio, w1r) in jumps.items():
        model, mat, br = key
        fn = springs[key]["fn"]
        L.append(f"     AB {nd_short(mat)} {br}: I1c - 3 = {fn.I1_clamp - 3:.4g} (uniaxial eps {ec:.4f} compression, {et:.4f} "
                 f"tension); W'(I1c)/W'(3) = {w1r:.3g}; tangent below/above = {ratio:.3g}")
    L.append("")
    L.append("== 3. Where the simulated stretches go (elastic stretch of B, C; total stretch of A): largest I1 - 3 per set")
    L.append(f"   {'model':6s} {'mat':4s} br | {'train':>9s} {'PS':>9s} {'T':>9s} | {'train/limit':>11s} {'PS/limit':>8s} "
             f"{'T/limit':>8s} | {'held-out/train':>14s} | {'samples beyond the clamp (W11 < 0)':48s} | "
             f"{'margin min':>10s} | tanh cap")
    for key in springs:
        model, mat, br = key
        fn = springs[key]["fn"]
        rows = stats[key]
        tr = max(x["I1_max"] for x in rows if x["p"]["set"] == "training") - 3
        ps = max(x["I1_max"] for x in rows if x["p"]["test"] == "plane_strain") - 3
        tt = max(x["I1_max"] for x in rows if x["p"]["test"] == "tension") - 3
        lim = fn.I1_clamp - 3
        beyond = [f"{x['n_beyond_clamp']}/{x['n']} {short_path(x['p'])}" for x in rows if x["n_beyond_clamp"] > 0]
        held = max(ps, tt) / tr if tr > 0 else math.nan
        mm = min(x["margin_min"] for x in rows)
        tanh = max((x["tanh_red"] for x in rows if np.isfinite(x["tanh_red"])), default=math.nan)
        L.append(f"   {model:6s} {nd_short(mat):4s} {br:2s} | {tr:9.3g} {ps:9.3g} {tt:9.3g} | {fmt(tr / lim, '{:.3f}'):>11s} "
                 f"{fmt(ps / lim, '{:.3f}'):>8s} {fmt(tt / lim, '{:.3f}'):>8s} | {held:14.3g} | "
                 f"{('; '.join(beyond) if beyond else '-'):48s} | {mm:10.4f} | {fmt(tanh, '{:.1e}')}")
    L.append("   limit = the clamp (AB springs), as I1 - 3; held-out/train = max(PS, T) / training max (I1 - 3); "
             "margin min = smallest Lambda along all paths; tanh cap = largest relative reduction 1 - tanh(z)/z by the "
             "B/C stress cap. Per path (every rate and orientation): results/convexity.csv.")
    L.append("")
    # ---- findings (assembled from the numbers above) ------------------------------------------------------------------
    L.append("== 4. Findings: which springs lose strict convexity or ellipticity, where, and whether the paths go there")
    SETS = (("training", lambda p: p["set"] == "training"), ("plane strain", lambda p: p["test"] == "plane_strain"),
            ("tension", lambda p: p["test"] == "tension"))

    def reach(key, lim):
        """[(set name, largest I1 - 3 / (lim - 3), samples beyond the clamp)] over the three sets."""
        out = []
        for nm, sel in SETS:
            rr = [x for x in stats[key] if sel(x["p"])]
            out.append((nm, (max(x["I1_max"] for x in rr) - 3.0) / (lim - 3.0), sum(x["n_beyond_clamp"] for x in rr),
                        sum(x["n"] for x in rr)))
        return out

    L.append("   (1) Our AB closed forms lose STRICT convexity and the sufficient condition W'' >= 0 beyond their clamp I1c "
             "(W linear in |F|, W' ~ I1^-1/2); they stay convex in F and strongly elliptic there. The clamp, and how far "
             "each set of paths goes (largest I1 - 3 as a percentage of I1c - 3; samples beyond the clamp):")
    for mat in MATS:
        for br in "ABC":
            key = ("AB", mat, br)
            fn = springs[key]["fn"]
            ec, et = uniaxial_strain_at_I1(fn.I1_clamp)
            parts = [f"{nm} {100 * f:.1f} %" + (f" ({nb}/{n} samples beyond)" if nb else "")
                     for nm, f, nb, n in reach(key, fn.I1_clamp)]
            L.append(f"       AB {nd_short(mat)} {br}{' (= NODE A)' if br == 'A' else ''}: I1c - 3 = {fn.I1_clamp - 3:.4g} "
                     f"(uniaxial eps {ec:.3f} compression / {et:.3f} tension); " + ", ".join(parts))
    fac_node = min(scans[k]["fac_min"] for k in springs if k[0] == "NODE" and k[2] in "BC")
    L.append(f"   (2) NODE B, C: W' > 0 and W'' > 0 for every I1 checked (I1 - 3 up to {SCAN_TOP:g}): the sufficient "
             "polyconvexity condition holds on the whole range checked, smooth, with no clamp or lock. W' > 0 holds by "
             "construction; W'' > 0 (W' increasing in I1) was VERIFIED for the discrete 16-step map (every step factor "
             f">= {fac_node:.2f}): the exact ODE flow is monotone by construction, the 16-step map is not. Branch A of "
             "the NODE model is the AB closed form (item 1). The held-out tests stay inside each NODE spring's training "
             "range of I1 (largest held-out I1 - 3 / largest training I1 - 3):")
    parts = []
    for mat in MATS:
        for br in "BC":
            rows = stats[("NODE", mat, br)]
            tr = max(x["I1_max"] for x in rows if x["p"]["set"] == "training") - 3
            ho = max(x["I1_max"] for x in rows if x["p"]["set"] == "held_out") - 3
            parts.append(f"{nd_short(mat)} {br} {ho / tr:.3f}")
    L.append("       " + "; ".join(parts))
    margin_win = min(v["margin_min"] for v in plane.values())
    margin_paths = min(x["margin_min"] for rows in stats.values() for x in rows)
    allq = [x for rows in stats.values() for x in rows]
    q_pos = all(x["qmin"] > 0 for x in allq)
    q_dev = max(abs(x["qmin"] / x["qmin_ref"] - 1.0) for x in allq if x["w11_at"] >= 0)
    L.append(f"   (3) No spring loses strong ellipticity: margin >= {margin_win:.4f} on the plane "
             f"window (the value 1 - (lam_max - lam_min)^2/I1 at its corner, the same for every clamped spring; 1 where "
             f"W'' >= 0) and >= {margin_paths:.4f} along every path. At the most stretched state of each of the "
             f"{len(allq)} (spring, path) pairs the smallest eigenvalue over 20,000 directions is "
             f"{'positive' if q_pos else 'NOT always positive'}; where W'' >= 0 it equals 2 W' lam_min^2 within "
             f"{100 * q_dev:.2f} % (the direction grid).")
    L.append("")
    L.append("== 5. Consequences for a finite-element model (through strong ellipticity)")
    L.append("   * Every spring is strongly elliptic (margin > 0 on the whole window and on every path). The incremental "
             "elastic problem of each spring is well posed: no spring alone produces a material instability (strain "
             "localization, a mesh-dependent band).")
    L.append("   * AB clamp: the energy is defined everywhere and convex, but only C1 at I1c: the tangent jumps there (the "
             "factors in section 2), so a Newton iteration loses quadratic convergence in elements whose elastic "
             "stretch crosses I1c; beyond it the chain force no longer grows (W linear in |F|) and the spring's "
             "stiffness margin shrinks toward 0 at large stretch (Lambda -> 0 as lam_max dominates I1).")
    for key, (ec, et, ratio, w1r) in jumps.items():
        rows = stats[key]
        hit = [x for x in rows if x["n_beyond_clamp"] > 0]
        if hit:
            fn = springs[key]["fn"]
            L.append(f"     Reached on these paths only by AB {nd_short(key[1])} {key[2]} (I1c - 3 = {fn.I1_clamp - 3:.3g}, "
                     f"uniaxial eps {ec:.3f}): " + "; ".join(
                         f"{short_path(x['p'])} /s, {x['n_beyond_clamp']}/{x['n']} samples, I1 - 3 up to "
                         f"{x['I1_max'] - 3:.3g} ({(x['I1_max'] - 3) / (fn.I1_clamp - 3):.2f} x I1c - 3)" for x in hit)
                     + f". That is also {(max(x['I1_max'] for x in hit) - 3) / (fn.I1_lock - 3):.2f} x its own locking "
                     f"value 3N - 3 = {fn.I1_lock - 3:.3g}: without the clamp (the plain Pade form) the energy would be "
                     f"undefined there. An FE model of that test meets the tangent jump (factor {ratio:.3g} in the "
                     f"uniaxial tangent of the spring) in branch {key[2]} of every element that crosses it.")
    stiff = []
    for mat in MATS:
        fnc = springs[("NODE", mat, "C")]["fn"]
        stiff.append(f"{nd_short(mat)} {float(fnc.W1(np.array([3.01]))[0] / fnc.W1(np.array([3.0]))[0]):.0f}")
    a_clamp = " / ".join(f"{springs[('AB', m, 'A')]['fn'].I1_clamp - 3:.2g}" for m in MATS)
    a_reach = [100 * reach(("AB", m, "A"), springs[("AB", m, "A")]["fn"].I1_clamp)[0][1] for m in MATS]
    L.append("   * NODE springs B and C: smooth, convex and elliptic over the whole range checked (I1 - 3 up to "
             f"{SCAN_TOP:g}), with no domain limit and no tangent jump, so neither the clamp nor the lock problem arises "
             "in these two springs. W' > 0 holds by construction; W'' > 0 was verified for the discrete 16-step map "
             f"(step factors >= {fac_node:.2f}; the exact ODE flow is monotone by construction, the 16-step map is not). "
             "Outside the training range their values are an extrapolation. Branch A of the NODE model is the same "
             f"closed form as in the AB model (clamp at I1 - 3 = {a_clamp} for A30 / A70 / A95; training reaches "
             f"{min(a_reach):.0f}-{max(a_reach):.0f} % of it), so the statement holds for B and C only. The C spring "
             "stiffens steeply (W'(3.01)/W'(3) = " + ", ".join(stiff) + "): conditioning, not well-posedness.")
    L.append("   * The springs are only part of the model: the branches B and C flow (J2 viscous flow), so the incremental "
             "problem of the whole model also depends on the flow update; a full FE demonstration is a separate task.")
    L.append("")
    # ---- I2 -------------------------------------------------------------------------------------------------------------
    L.append("== 6. The sign of an I2 term (item 4): Mooney-Rivlin W = C1 (I1 - 3) + C2 (I2 - 3), beta = C2/C1")
    L.append("   At equal true strain eps, the ratio test / compression of MR relative to the I1-only neo-Hookean (any fitted "
             "scale cancels):")
    L.append("     r_I2(PS) = (1 + beta)/(1 + beta e^eps),   r_I2(T) = (1 + beta e^-eps)/(1 + beta e^eps).")
    L.append("   C2 > 0 lowers both ratios at every strain; the polyconvex range C1, C2 >= 0 spans [e^-eps, 1] (plane strain) "
             "and [e^-2eps, 1] (tension). A residual > 1 (data stiffer, relative to compression, than the I1-only model) "
             "needs C2 < 0, which is not polyconvex and loses strong ellipticity where lam_max^2 > 1/|beta|.")
    L.append("   (a) r_I2 at eps = " + " / ".join(f"{e:g}" for e in EPS_SHOW) + ":")
    for beta in MR_BETAS:
        ps = " / ".join(f"{float(r_i2(e, beta, 'plane_strain')):.3f}" for e in EPS_SHOW)
        tt = " / ".join(f"{float(r_i2(e, beta, 'tension')):.3f}" for e in EPS_SHOW)
        L.append(f"       beta {fmt(beta, '{:g}'):>5s}: plane strain {ps};  tension {tt}")
    L.append("       (neo-Hookean ratios at the same strains: PS/UC " + " / ".join(
        f"{float(r_nh(e, 'plane_strain')):.3f}" for e in EPS_SHOW) + ", T/UC " + " / ".join(
        f"{float(r_nh(e, 'tension')):.3f}" for e in EPS_SHOW) + ")")
    L.append(f"   (b) MR fitted to the loading branch of our compression training curve, eps {EPS_FIT_LO:g} to the largest "
             "peak strain of that material's plane-strain / tension tests (least squares on true stress), and the ratios "
             "it predicts (PS/UC, T/UC at eps 0.1 / 0.2 / 0.3):")
    for (mat, rate), f in fits.items():
        L.append(f"       {nd_short(mat)} {rate:g} /s (eps {f['eps_range'][0]:.2f}-{f['eps_range'][1]:.2f}, {f['n']} rows):")
        for nm in ("free", "nonneg", "beta=0", "beta=0.25", "beta=1", "beta=4", "beta=inf"):
            x = f[nm]
            b = x["beta"]
            if math.isfinite(b) or nm == "beta=inf":
                psr = " / ".join(f"{float(r_nh(e, 'plane_strain') * r_i2(e, b, 'plane_strain')):.3f}" for e in (0.1, 0.2, 0.3))
                tr_ = " / ".join(f"{float(r_nh(e, 'tension') * r_i2(e, b, 'tension')):.3f}" for e in (0.1, 0.2, 0.3))
            else:
                psr = tr_ = "-"
            tag = {"free": "free fit", "nonneg": "C1, C2 >= 0", "beta=0": "neo-Hookean"}.get(nm, nm)
            L.append(f"         {tag:12s} C1 {x['C1']:8.4g}  C2 {x['C2']:8.4g} MPa  beta {fmt(b, '{:.3g}'):>7s}  compression "
                     f"NRMSE {100 * x['nrmse']:5.1f} %  ->  PS/UC {psr};  T/UC {tr_}")
    L.append("   (c) Measured residuals (data ratio / AB model ratio, F6 logic) and the beta an MR term would need:")
    L.append(f"       {'test':30s} {'eps':>5s} {'resid':>6s} {'floor':>6s} {'beta':>8s}  verdict (C2 < 0: strain at which that MR "
             f"loses ellipticity along UC / PS / T)")
    for row in i2rows:
        tl = f"{nd_short(row['material'])} " + ("plane strain" if row["mode"] == "plane_strain" else "tension") + \
             f" {row['rate']:g} /s" + (f" {row['orientation']} deg" if row["orientation"] is not None else "")
        if row["resid"] > 1.0:
            lo_ = row["loss"]
            v = "needs C2 < 0 (not polyconvex); loses ellipticity at eps " + " / ".join(
                fmt(lo_[m], "{:.2f}") for m in ("uniaxial_compression", "plane_strain", "tension"))
        elif row["resid"] <= row["floor"]:
            v = "right sign, below the floor: no C2 >= 0 reaches it"
        else:
            v = "right sign: C2 > 0 admissible"
        L.append(f"       {tl:30s} {row['eps']:5.2f} {row['resid']:6.3f} {row['floor']:6.3f} {fmt(row['beta'], '{:.3g}'):>8s}  {v}")
    L.append("   Residual ranges over eps >= 0.10 (AB): " + "; ".join(
        f"{nd_short(m)} {'PS' if mo == 'plane_strain' else 'T'} {r:g}{'' if o is None else ' ' + str(o)} "
        f"{v[0]:.2f}-{v[1]:.2f}" for (m, mo, r, o), v in i2ranges.items()))
    L.append("   (d) Summary per material and test (AB residuals over eps >= 0.10; check points eps = 0.1, 0.2, ... up to "
             "the peak, both rates or all three orientations):")
    for mat in MATS:
        for mode in ("plane_strain", "tension"):
            rr = [r for r in i2rows if r["material"] == mat and r["mode"] == mode]
            rg = [v for (m_, mo, _, _), v in i2ranges.items() if m_ == mat and mo == mode]
            up = [r for r in rr if r["resid"] > 1.0]
            ok = [r for r in rr if r["floor"] < r["resid"] <= 1.0]
            low = [r for r in rr if r["resid"] <= r["floor"]]
            t = (f"       {nd_short(mat)} {'plane strain' if mode == 'plane_strain' else 'tension':12s}: residual "
                 f"{min(v[0] for v in rg):.2f}-{max(v[1] for v in rg):.2f}; {len(up)}/{len(rr)} points > 1")
            if up:
                t += (f" (need C2 < 0: beta {min(r['beta'] for r in up):.2f} to {max(r['beta'] for r in up):.2f}; "
                      f"that MR loses ellipticity along this test from eps {min(r['loss'][mode] for r in up):.2f})")
            if ok:
                bs = sorted(r["beta"] for r in ok)
                t += f"; {len(ok)} admissible with C2 > 0 (beta " + (
                    f"{bs[0]:.2g})" if len(bs) == 1 else f"{bs[0]:.2g} to {bs[-1]:.2g})")
            if low:
                t += f"; {len(low)} below the floor of every C2 >= 0 (" + ", ".join(
                    (f"{r['orientation']} deg" if mode == "tension" else f"{r['rate']:g} /s") + f" at eps {r['eps']:.1f}"
                    for r in low) + ")"
            L.append(t)
    L.append("       Compression alone, free MR fits, beta at 0.01 / 0.001 /s: " + "; ".join(
        f"{nd_short(m)} {fits[(m, 0.01)]['free']['beta']:.3g} / {fits[(m, 0.001)]['free']['beta']:.3g}" for m in MATS)
             + " (C2 < 0 at A95 0.01 /s: the compression curve does not fix the sign of C2).")

    def sel(mat, mode, oris=None):
        return [r for r in i2rows if r["material"] == mat and r["mode"] == mode and
                (oris is None or r["orientation"] in oris)]

    def rng_of(mat, modes, oris=None):
        """Residual range over eps >= 0.10 (continuous, as in (d)) over the tests of a group."""
        v = [x for (m_, mo, _, o), x in i2ranges.items() if m_ == mat and mo in modes and (oris is None or o in oris)]
        return f"{min(x[0] for x in v):.2f}-{max(x[1] for x in v):.2f}"

    up_all = [r for r in i2rows if r["resid"] > 1.0]
    a70 = sel("A70 Black", "plane_strain") + sel("A70 Black", "tension")
    a95t = sel("A95 Grey", "tension", (0, 45))
    a95t90 = sel("A95 Grey", "tension", (90,))
    e1 = [r for r in a95t if abs(r["eps"] - 0.1) < 1e-9]
    e2 = [r for r in a95t if abs(r["eps"] - 0.2) < 1e-9]
    f95 = fits[("A95 Grey", 0.01)]
    L.append("   (e) Reading. An admissible I2 term (C2 > 0, polyconvex) can only LOWER the plane-strain and tension stress "
             "relative to compression at equal strain. So it cannot explain any residual above 1: A30 plane strain "
             f"({sum(r['resid'] > 1 for r in sel('A30 Black', 'plane_strain'))} of "
             f"{len(sel('A30 Black', 'plane_strain'))} points), A70 plane strain and tension (all "
             f"{len(a70)} check points; {rng_of('A70 Black', ('plane_strain', 'tension'))}), A95 plane "
             f"strain at eps <= {max(r['eps'] for r in sel('A95 Grey', 'plane_strain') if r['resid'] > 1):.1f}. "
             "Those need C2 < 0 (beta down to "
             f"{min(r['beta'] for r in up_all):.2f}): not polyconvex, and that MR loses strong ellipticity inside the "
             f"tested range (A70 plane strain from eps {min(r['loss']['plane_strain'] for r in sel('A70 Black', 'plane_strain')):.2f}, "
             f"A70 tension from {min(r['loss']['tension'] for r in sel('A70 Black', 'tension')):.2f}).")
    L.append(f"       The right sign appears only in A95 tension 0/45 deg ({rng_of('A95 Grey', ('tension',), (0, 45))}) "
             f"and in {sum(r['resid'] <= 1 for r in sel('A30 Black', 'tension'))} of "
             f"{len(sel('A30 Black', 'tension'))} points of A30 tension ("
             f"{min(r['resid'] for r in sel('A30 Black', 'tension') if r['resid'] <= 1):.2f}-"
             f"{max(r['resid'] for r in sel('A30 Black', 'tension') if r['resid'] <= 1):.2f}, a few percent). "
             "For A95 0/45 deg at eps 0.1 "
             f"({min(r['resid'] for r in e1):.2f}-{max(r['resid'] for r in e1):.2f}) even a pure-I2 spring gives only "
             f"e^-0.2 = {math.exp(-0.2):.2f}; at eps 0.2 it needs beta {min(r['beta'] for r in e2):.1f}-"
             f"{max(r['beta'] for r in e2):.1f} (I2-dominated: fitted to the A95 compression at 0.01 /s, beta = 4 has NRMSE "
             f"{100 * f95['beta=4']['nrmse']:.1f} % against {100 * f95['beta=0']['nrmse']:.1f} % for neo-Hookean), while "
             f"A95 tension 90 deg of the same material ({rng_of('A95 Grey', ('tension',), (90,))}) needs beta "
             f"{min(r['beta'] for r in a95t90):.2g}-"
             f"{max(r['beta'] for r in a95t90):.2g}: an isotropic I2 term cannot give that orientation dependence.")
    L.append("")
    L.append("== 7. Figure figures/analysis/energy_convexity.png")
    figlines = []
    if not a.no_figure:
        figlines = figure(springs, paths, train_max, OUT_PNG)
    L.append("   NODE springs only (the AB springs: sections 2-5). Rows: " + "; ".join(
        f"{r['label']} ({r['sub'].replace('–', '-')})" for r in FIG_ROWS) + "; columns: A30, A70, A95.")
    L.append("   Axes: the spring's principal elastic stretches lam1e, lam2e (lam3e = 1/(lam1e lam2e), incompressible; 1 = "
             "the loading direction of the tests). Colour: the spring's free energy psi(I1e) (= W above) in MJ m^-3 "
             f"(= MPa), half-decade bands from 1e{FIG_LEVELS[0]:g} to 1e{FIG_LEVELS[1]:g}, values beyond them capped "
             "to the end bands.")
    L.append("   Dark outline: the training range, I1e = the largest I1e of that spring on the four compression training "
             "curves. Dashed: the test directions of the total stretch (uniaxial lam2 = lam1^-1/2, compression lam1 < 1 "
             "and tension lam1 > 1; plane strain lam2 = 1, lam1 < 1). Thick lines: the spring's elastic paths in every "
             "run (compression 0.001-0.5 /s = training; plane strain 0.01 and 0.001 /s; tension 0/45/90 deg); the "
             "elastic stretch reverses on unloading, so the compression paths also reach lam1e > 1. Label 'polyconvex': "
             f"W' = dpsi/dI1e > 0 and W'' > 0 (non-decreasing), verified for the 16-step map up to I1e - 3 = "
             f"{SCAN_TOP:g} (sections 2 and 4).")
    L.extend(figlines)
    L.append("")
    L.append(f"== Total {time.time() - T0:.0f} s")
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    print(f"written {OUT_TXT}, {OUT_CSV}" + ("" if a.no_figure else f", {OUT_PNG}") +
          f" ({time.time() - T0:.0f} s)", flush=True)


def short_path(p):
    if p["test"] == "uniaxial_compression":
        return f"UC {p['rate']:g}"
    if p["test"] == "plane_strain":
        return f"PS {p['rate']:g}"
    return f"T {p['orientation']}"


if __name__ == "__main__":
    main()
