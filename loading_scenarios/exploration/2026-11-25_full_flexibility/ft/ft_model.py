"""Full-flexibility refit (FT), 25 Nov 2026: a JAX (float64) differentiable simulator of the homogeneous tests of the
paper's AB visco model (A + B + C, ls_models.Model) at one material. Design: loading_scenarios/README.md, section
"Full-flexibility refit (FT)". Checkpoints, data and project modules are only read (no bytecode is written).

Model (line by line the NumPy code of ls_models.py; every cap and clip kept)
  A     P11 = alpha_A(I1) (lam_1^2 - lam_3^2) / lam_1, alpha_A of ls_models.BranchA (inverse Langevin clipped at
        1 - LINV_EPS, sqrt(max(N, 1))).
  B, C  x = ln lam_v (principal, coaxial); lam_e = lam / lam_v; s = alpha(I1e) (lam_e^2 - I1e / 3), alpha of
        ls_models.SpringAB (chain stretch clamped at XCHAIN_MAX); P11 = P_SCALE tanh(((s_1 - s_3) / lam_1) / P_SCALE);
        tau = sqrt(s:s / 2); tau_f = min(tau, lam_1 P_SCALE / sqrt 3) (the trained cap, lam_1 = loading stretch);
        gdot = tau_f softplus(clip(g([tau_f, I1v, 0, 0, Z]), G_MIN, G_MAX)), I1v = sum lam_v^2;
        d x / dt = gdot s / (sqrt 2 tau), written as phi (tau_f / tau) s / sqrt 2 (no division by tau when the cap is
        inactive; ls_models returns zero flow for tau <= 1e-12, where this flow is below 1e-11 /s).
  Free parameters (pytree): A {lmu, lN}; BC (B and C stacked on axis 0) {lmu, lN, Ws, bs}:
        mu = exp(lmu); N = N_min + exp(lN), N_min = 1.6 for A (ls_models.BranchA: N = 1.6 + softplus) and N_MIN_BC
        for B, C (ls_models.SpringAB: N = N_MIN_BC + softplus); Ws, bs = every weight and bias of the flow network
        g, with the composition input Z folded into the first bias exactly as ls_models.Head(fixed=Z, n_var=4).
        Initialized at the paper's values (ls_models.Model(material)).
Kinematics
  "uniaxial" (compression, tension): lam = (l, l^-1/2, l^-1/2); state per branch x = ln lam_v1 (lam_v2 = lam_v3 =
        lam_v1^-1/2, the symmetric manifold that the 3D flow keeps exactly).
  "plane_strain": lam = (l, 1, 1/l); state per branch (ln lam_v1, ln lam_v2), lam_v3 = 1 / (lam_v1 lam_v2).
  The bound lam_v1 in [0.2, 1.5] of ls_models.simulate (as trained, plane strain and compression) is NOT applied:
  the simulator returns min / max ln lam_v1 so that a run can show it is never reached.
Clock and path: the data rows (t, lam_1), lam_1 linear in t between rows (as ls_models.simulate), the initial
  viscous stretch equal to the total stretch at the first row; each data interval is split into N_SUB equal
  substeps, ZONE_FACTOR x N_SUB on the unloading intervals within ZONE_EPS true strain of the turning point (refined
  grid); the stress is taken at the data rows.
Time integration: 2-stage SDIRK2 (Alexander, gamma = 1 - 1/sqrt 2; L-stable, stiffly accurate, order 2) per substep,
  every implicit stage solved by a local Newton iteration with a fixed number of iterations (n_newton) from the
  better of two guesses and a step cap; the stage derivative is the implicit-function derivative
  (jax.lax.custom_root), so reverse-mode gradients never differentiate the Newton iterations.
"""
from __future__ import annotations

import math
import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
LS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))           # definitive/ft
DEF = os.path.dirname(HERE)                                 # definitive
for _p in (LS, DEF):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import ls_models as LM  # noqa: E402

# constants of the trained code (ls_models.py)
P_SCALE = LM.P_SCALE
N_MIN_BC = LM.N_MIN_BC
N_MIN_A = 1.6                     # ls_models.BranchA: N = 1.6 + softplus(raw)
XCHAIN_MAX = LM.XCHAIN_MAX
LINV_EPS = LM.LINV_EPS
G_MIN, G_MAX = LM.G_MIN, LM.G_MAX
SQRT2, SQRT3 = math.sqrt(2.0), math.sqrt(3.0)
X_LO, X_HI = math.log(0.2), math.log(1.5)      # the lam_v bound of ls_models (not applied here; reported)
GAMMA = 1.0 - 1.0 / SQRT2
C_EXPL = (1.0 - GAMMA) / GAMMA
STEP_CAP = 0.25                   # largest Newton correction of ln lam_v per iteration

# integration defaults (chosen by the identity check, ft_identity.py -> identity.txt)
N_SUB = 4
N_NEWTON = 6
ZONE_EPS = 0.1          # unloading intervals that end within this true strain of the turning point ...
ZONE_FACTOR = 4         # ... get ZONE_FACTOR x N_SUB substeps (the fast recovery right after the reversal, where the
                        # error of the uniform grid sits on every curve; identity.txt)


# ======================================================================================================================
# parameters
# ======================================================================================================================
def _head_np(h):
    """(Ws, bs) of an ls_models.Head with the fixed inputs already folded into the first bias."""
    Ws = [np.asarray(h.W0, float)] + [np.asarray(W, float) for W, _ in h.rest]
    bs = [np.asarray(h.b0, float)] + [np.asarray(b, float) for _, b in h.rest]
    return Ws, bs


def init_params(material, model=None):
    """The paper's parameters of `material` as the FT pytree (numpy float64 leaves)."""
    m = model if model is not None else LM.Model(material)
    WB, bB = _head_np(m.B.g)
    WC, bC = _head_np(m.C.g)
    return {
        "A": {"lmu": np.float64(math.log(m.A.mu)), "lN": np.float64(math.log(m.A.N - N_MIN_A))},
        "BC": {"lmu": np.array([math.log(m.B.spring.mu), math.log(m.C.spring.mu)]),
               "lN": np.array([math.log(m.B.spring.N - N_MIN_BC), math.log(m.C.spring.N - N_MIN_BC)]),
               "Ws": [np.stack([a, b]) for a, b in zip(WB, WC)],
               "bs": [np.stack([a, b]) for a, b in zip(bB, bC)]},
    }


def physical(params):
    """Spring scalars (mu, N) of A, B and C as floats."""
    p = jax.tree_util.tree_map(np.asarray, params)
    out = {"A": {"mu": float(np.exp(p["A"]["lmu"])), "N": float(N_MIN_A + np.exp(p["A"]["lN"]))}}
    for i, br in enumerate("BC"):
        out[br] = {"mu": float(np.exp(p["BC"]["lmu"][i])), "N": float(N_MIN_BC + np.exp(p["BC"]["lN"][i]))}
    return out


def branch_params(params, i):
    """Branch i (0 = B, 1 = C) as plain numpy arrays: mu, N, Ws, bs."""
    p = jax.tree_util.tree_map(np.asarray, params)["BC"]
    return dict(mu=float(np.exp(p["lmu"][i])), N=float(N_MIN_BC + np.exp(p["lN"][i])),
                Ws=[np.array(W[i]) for W in p["Ws"]], bs=[np.array(b[i]) for b in p["bs"]])


def inject(model, params):
    """Write the FT parameters into an ls_models.Model in place (numpy port: the original BranchBC.evaluate, Head
    and SpringAB code run unchanged on the new values). Returns the model."""
    ph = physical(params)
    model.A.mu, model.A.N = ph["A"]["mu"], ph["A"]["N"]
    for i, br in enumerate("BC"):
        b = branch_params(params, i)
        obj = getattr(model, br)
        obj.spring.mu, obj.spring.N = b["mu"], b["N"]
        obj.spring.sqrtN = math.sqrt(max(b["N"], 1.0))
        obj.g.W0, obj.g.b0 = b["Ws"][0], b["bs"][0]
        obj.g.rest = list(zip(b["Ws"][1:], b["bs"][1:]))
    return model


def params_to_json(params):
    p = jax.tree_util.tree_map(lambda a: np.asarray(a).tolist(), params)
    return {"A": p["A"], "BC": p["BC"], "physical": physical(params)}


def params_from_json(d):
    return {"A": {k: np.float64(d["A"][k]) for k in ("lmu", "lN")},
            "BC": {"lmu": np.asarray(d["BC"]["lmu"], float), "lN": np.asarray(d["BC"]["lN"], float),
                   "Ws": [np.asarray(W, float) for W in d["BC"]["Ws"]],
                   "bs": [np.asarray(b, float) for b in d["BC"]["bs"]]}}


# ======================================================================================================================
# the model in JAX
# ======================================================================================================================
def _softplus(x):
    return jnp.logaddexp(x, 0.0)


def _safe_sqrt(q):
    pos = q > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, q, 1.0)), 0.0)


def _inv_langevin(x):
    x = jnp.clip(x, -1.0 + LINV_EPS, 1.0 - LINV_EPS)
    return x * (3.0 - x * x) / (1.0 - x * x)


def alpha_A(I1, mu, N):
    """ls_models.BranchA.alpha."""
    lc = jnp.sqrt(I1 / 3.0)
    sqrtN = jnp.sqrt(jnp.maximum(N, 1.0))
    return (mu / 3.0) * (sqrtN / lc) * _inv_langevin(lc / sqrtN)


def alpha_AB(I1e, mu, N):
    """ls_models.SpringAB.alpha (chain stretch clamped at XCHAIN_MAX)."""
    lc = jnp.sqrt(I1e / 3.0)
    sqrtN = jnp.sqrt(jnp.maximum(N, 1.0))
    xc = jnp.clip(lc / sqrtN, 0.0, XCHAIN_MAX)
    return (mu / 3.0) * (sqrtN / lc) * _inv_langevin(xc)


def mlp(Ws, bs, v):
    """ls_models.Head.__call__: tanh MLP with a linear output."""
    h = v @ Ws[0] + bs[0]
    for W, b in zip(Ws[1:], bs[1:]):
        h = jnp.tanh(h) @ W + b
    return h


def stretches(l1, mode):
    if mode == "uniaxial":
        r = l1 ** -0.5
        return jnp.stack([l1, r, r])
    if mode == "plane_strain":
        return jnp.stack([l1, jnp.ones_like(l1), 1.0 / l1])
    raise ValueError(mode)


def ndim_state(mode):
    return 1 if mode == "uniaxial" else 2


def _lv_log(x, mode):
    if mode == "uniaxial":
        return jnp.stack([x[0], -0.5 * x[0], -0.5 * x[0]])
    return jnp.stack([x[0], x[1], -x[0] - x[1]])


def _spring(bp, lam, x, mode):
    lv = jnp.exp(_lv_log(x, mode))
    le = lam / lv
    I1e = jnp.sum(le * le)
    a = alpha_AB(I1e, jnp.exp(bp["lmu"]), N_MIN_BC + jnp.exp(bp["lN"]))
    return lv, a * (le * le - I1e / 3.0)


def branch_P11(bp, lam, x, mode):
    _, s = _spring(bp, lam, x, mode)
    return P_SCALE * jnp.tanh(((s[0] - s[2]) / lam[0]) / P_SCALE)


def branch_flow(bp, lam, x, mode):
    """d x / dt of one branch (BranchBC.evaluate)."""
    lv, s = _spring(bp, lam, x, mode)
    tau = _safe_sqrt(0.5 * jnp.sum(s * s))
    cap = lam[0] * P_SCALE / SQRT3
    tf = jnp.minimum(tau, cap)
    I1v = jnp.sum(lv * lv)
    zero = jnp.zeros_like(tf)
    gr = mlp(bp["Ws"], bp["bs"], jnp.stack([tf, I1v, zero, zero]))[0]
    phi = _softplus(jnp.clip(gr, G_MIN, G_MAX))
    over = tau > cap
    ratio = jnp.where(over, cap / jnp.where(over, tau, 1.0), 1.0)
    r = phi * ratio * s / SQRT2
    return r[:1] if mode == "uniaxial" else r[:2]


def P11_A(ap, lam):
    I1 = jnp.sum(lam * lam)
    return alpha_A(I1, jnp.exp(ap["lmu"]), N_MIN_A + jnp.exp(ap["lN"])) * (lam[0] ** 2 - lam[2] ** 2) / lam[0]


def _solve2(J, r):
    det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    return jnp.stack([J[1, 1] * r[0] - J[0, 1] * r[1], J[0, 0] * r[1] - J[1, 0] * r[0]]) / det


def _stage(bp, base, lam, hk, guess, mode, n_newton):
    """Solve X = base + hk f(lam, X) (one implicit SDIRK stage); implicit-function derivative (custom_root)."""
    k = ndim_state(mode)

    def R(x):
        return x - base - hk * branch_flow(bp, lam, x, mode)

    def newton(f, x0):
        def body(_, x):
            if k == 1:
                r, J = jax.jvp(f, (x,), (jnp.ones_like(x),))
                dx = r / J
            else:
                J, r = jax.jacfwd(lambda u: (f(u), f(u)), has_aux=True)(x)
                dx = _solve2(J, r)
            nrm = jnp.max(jnp.abs(dx))
            return x - dx * jnp.minimum(1.0, STEP_CAP / jnp.maximum(nrm, 1e-300))
        return jax.lax.fori_loop(0, n_newton, body, x0)

    def tangent_solve(g, y):
        if k == 1:
            return y / g(jnp.ones_like(y))
        e0, e1 = jnp.array([1.0, 0.0], dtype=y.dtype), jnp.array([0.0, 1.0], dtype=y.dtype)
        return _solve2(jnp.stack([g(e0), g(e1)], axis=1), y)

    return jax.lax.custom_root(R, jax.lax.stop_gradient(guess), newton, tangent_solve)


def _stage_residual(bp, base, lam, hk, x, mode):
    return jnp.max(jnp.abs(x - base - hk * branch_flow(bp, lam, x, mode)))


def _sdirk_branch(bp, xa, ra, la, lb, h, mode, n_newton, diag):
    """One SDIRK2 substep of one branch from (t_a, lam_a, x_a) to (t_a + h, lam_b); ra = last rate (for the guess)."""
    lamc = stretches(la + GAMMA * (lb - la), mode)
    lamb = stretches(lb, mode)
    hk = GAMMA * h
    sg = jax.lax.stop_gradient
    # stage 1: better of (x_a, x_a + hk * last rate)
    pred = xa + hk * ra
    r_pred = _stage_residual(sg(bp), sg(xa), lamc, hk, sg(pred), mode)
    r_xa = _stage_residual(sg(bp), sg(xa), lamc, hk, sg(xa), mode)
    g1 = jnp.where(r_pred < r_xa, pred, xa)
    X1 = _stage(bp, xa, lamc, hk, g1, mode, n_newton)
    # stage 2: X2 = x_a + (1 - gamma) h f1 + gamma h f2, f1 = (X1 - x_a) / (gamma h)
    base2 = xa + C_EXPL * (X1 - xa)
    g2a = xa + (X1 - xa) / GAMMA
    r2a = _stage_residual(sg(bp), sg(base2), lamb, hk, sg(g2a), mode)
    r2b = _stage_residual(sg(bp), sg(base2), lamb, hk, sg(X1), mode)
    g2 = jnp.where(r2a < r2b, g2a, X1)
    X2 = _stage(bp, base2, lamb, hk, g2, mode, n_newton)
    rb = sg(jnp.where(h > 0.0, (X2 - xa) / jnp.where(h > 0.0, h, 1.0), ra))
    if diag:
        res = jnp.maximum(_stage_residual(sg(bp), sg(xa), lamc, hk, sg(X1), mode),
                          _stage_residual(sg(bp), sg(base2), lamb, hk, sg(X2), mode))
        return X2, rb, res
    return X2, rb, jnp.zeros(())


def make_curve_sim(mode, n_newton=N_NEWTON, diag=False):
    """sim(params, la, lb, h, x0) -> (P11 at the G + 1 grid points, ln lam_v1 of B and C (G + 1, 2), Newton residual
    (G,)); la, lb, h: (G,) start / end loading stretch and duration of every substep; x0: (k,) initial state."""
    vb = jax.vmap(_sdirk_branch, in_axes=(0, 0, 0, None, None, None, None, None, None))

    def sim(params, la, lb, h, x0):
        pa, pbc = params["A"], params["BC"]
        k = ndim_state(mode)
        xs0 = jnp.stack([x0, x0])                        # B and C start relaxed
        r0 = jnp.zeros((2, k), dtype=x0.dtype)

        def P_total(lam1, xs):
            lam = stretches(lam1, mode)
            Pbc = jax.vmap(branch_P11, in_axes=(0, None, 0, None))(pbc, lam, xs, mode)
            return P11_A(pa, lam) + jnp.sum(Pbc)

        def body(carry, inp):
            xs, rs = carry
            a, b, hh = inp
            xn, rn, res = vb(pbc, xs, rs, a, b, hh, mode, n_newton, diag)
            return (xn, rn), (P_total(b, xn), xn[:, 0], jnp.max(res))

        _, (P, xv, res) = jax.lax.scan(body, (xs0, r0), (la, lb, h))
        P = jnp.concatenate([P_total(la[0], xs0)[None], P])
        xv = jnp.concatenate([xs0[None, :, 0], xv])
        return P, xv, res

    return sim


# ======================================================================================================================
# paths: refined grid, padding
# ======================================================================================================================
def substep_counts(lam1, t, n_sub=N_SUB, ip=None, zone_eps=ZONE_EPS, zone_factor=ZONE_FACTOR):
    """Substeps of every data interval (n - 1,): n_sub; zone_factor x n_sub on the unloading intervals (after the
    turning point ip) that end within zone_eps of the turning point's true strain |ln lam_1|; 1 where dt = 0."""
    lam1, t = np.asarray(lam1, float), np.asarray(t, float)
    dt = np.diff(t)
    if np.any(dt < 0.0):
        raise ValueError("time decreases")
    m = np.full(dt.size, int(n_sub))
    if ip is not None and zone_factor > 1:
        eps = np.abs(np.log(lam1))
        i = np.arange(1, lam1.size)
        m[(i > ip) & (np.abs(eps[1:] - eps[ip]) <= zone_eps)] = int(n_sub * zone_factor)
    m[dt <= 0.0] = 1
    return m


def refine(lam1, t, n_sub=N_SUB, ip=None, zone_eps=ZONE_EPS, zone_factor=ZONE_FACTOR):
    """Split every data interval into equal substeps (substep_counts). Returns la, lb, h (G,) and the grid index of
    every data row (n,)."""
    lam1, t = np.asarray(lam1, float), np.asarray(t, float)
    ms = substep_counts(lam1, t, n_sub, ip, zone_eps, zone_factor)
    la, lb, h, gidx = [], [], [], [0]
    for i in range(1, lam1.size):
        dt = t[i] - t[i - 1]
        m = int(ms[i - 1])
        f = np.linspace(0.0, 1.0, m + 1)
        lv = lam1[i - 1] + f * (lam1[i] - lam1[i - 1])
        la.extend(lv[:-1])
        lb.extend(lv[1:])
        h.extend([max(dt, 0.0) / m] * m)
        gidx.append(gidx[-1] + m)
    return np.asarray(la), np.asarray(lb), np.asarray(h), np.asarray(gidx)


def x_init(lam1_0, mode):
    lam = np.array(stretches(jnp.asarray(float(lam1_0)), mode))
    return np.log(lam[:ndim_state(mode)])


class Batch:
    """Several curves of one mode on refined grids, padded to one length (padding: h = 0 steps)."""

    def __init__(self, curves, mode, n_sub=N_SUB, zone_factor=ZONE_FACTOR):
        """curves: list of dicts with lam1, t (optional: ip = turning-point row for the refined zone; s, sgn, weights
        wL, wU per row)."""
        self.mode, self.n_sub, self.zone_factor = mode, n_sub, zone_factor
        grids = [refine(c["lam1"], c["t"], n_sub, c.get("ip"), ZONE_EPS, zone_factor) for c in curves]
        G = max(g[0].size for g in grids)
        n = max(np.asarray(c["lam1"]).size for c in curves)
        C = len(curves)
        self.la, self.lb, self.h = np.zeros((C, G)), np.zeros((C, G)), np.zeros((C, G))
        self.gidx = np.zeros((C, n), int)
        self.lam1, self.s, self.wL, self.wU = (np.zeros((C, n)) for _ in range(4))
        self.sgn = np.zeros(C)
        self.x0 = np.zeros((C, ndim_state(mode)))
        self.nrows = []
        for j, (c, (la, lb, h, gi)) in enumerate(zip(curves, grids)):
            g, m = la.size, gi.size
            self.la[j, :g], self.lb[j, :g], self.h[j, :g] = la, lb, h
            self.la[j, g:], self.lb[j, g:] = lb[-1], lb[-1]
            self.gidx[j, :m], self.gidx[j, m:] = gi, gi[-1]
            lam1 = np.asarray(c["lam1"], float)
            self.lam1[j, :m], self.lam1[j, m:] = lam1, lam1[-1]
            if "s" in c:
                self.s[j, :m] = c["s"]
                self.wL[j, :m], self.wU[j, :m] = c["wL"], c["wU"]
            self.sgn[j] = c.get("sgn", 1.0)
            self.x0[j] = x_init(lam1[0], mode)
            self.nrows.append(m)
        self.G = G

    def arrays(self):
        return {k: jnp.asarray(getattr(self, k)) for k in ("la", "lb", "h", "gidx", "lam1", "s", "wL", "wU", "sgn",
                                                           "x0")}


def make_batch_sim(mode, n_newton=N_NEWTON, diag=False):
    """f(params, arrays) -> (true stress sgn * P11 * lam1 at the data rows (C, n), P11 at the rows, ln lam_v1 of B and
    C at the rows (C, n, 2), largest Newton residual per curve (C,))."""
    sim = make_curve_sim(mode, n_newton, diag)
    vsim = jax.vmap(sim, in_axes=(None, 0, 0, 0, 0))

    def f(params, a):
        P, xv, res = vsim(params, a["la"], a["lb"], a["h"], a["x0"])
        Pr = jnp.take_along_axis(P, a["gidx"], axis=1)
        xr = jnp.take_along_axis(xv, a["gidx"][:, :, None], axis=1)
        sig = a["sgn"][:, None] * Pr * a["lam1"]
        return sig, Pr, xr, jnp.max(res, axis=1)

    return f


def make_loss(n_newton=N_NEWTON):
    """loss(params, arrays) -> (J, (J_L per curve, J_U per curve)); J = sum over curves of the weighted squared
    residuals (weights wL, wU per row, see ft_train.weights)."""
    f = make_batch_sim("uniaxial", n_newton, False)

    def loss(params, a):
        sig, _, _, _ = f(params, a)
        r2 = (sig - a["s"]) ** 2
        JL = jnp.sum(a["wL"] * r2, axis=1)
        JU = jnp.sum(a["wU"] * r2, axis=1)
        return jnp.sum(JL + JU), (JL, JU)

    return loss
