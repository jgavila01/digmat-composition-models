"""bc_integrator: implicit, error-controlled time integration of the viscous branches B and C of the visco models.

Shared by visco/semiclosed_flow/semiclosed_flow.ipynb and visco/nn_flow/{nn_flow, nn_flow_A_plus_B,
AB_branch_barrier, FD_branches}.ipynb (cell A7.1). Pure JAX; float64 in the notebooks (jax_enable_x64), float32 works.

The model (it lives in the notebooks)
-------------------------------------
For each spring branch X in {B, C}, the state is x = ln lam_v and, inside a data step (t_{i-1}, t_i) with lam linear in t,

    dx/dt = F(lam(t), x),      F = sqrt(2/3) * gamma_X(|tau_X|, state) * sign_dir,

where the notebook supplies F as a closure `fun(lam, x) -> (F, P)` (the branch stress P11 at (lam, x) is returned too:
it is used only to weight the error estimate). Every model ingredient (spring, flow law, clips, the TAU_TOL sign rule,
the semiclosed floor projection inside the evaluation) stays inside `fun`; this module only integrates.

The numerics
------------
* Fully implicit, L-stable, stiffly accurate one-step methods in x (`BCSettings.method`):
    "be"      backward Euler (order 1), error from step doubling (one step h against two steps h/2; the two half
              steps are kept);
    "sdirk2"  Alexander's two-stage SDIRK, gamma = 1 - 1/sqrt(2) (order 2), embedded first-order estimate
              h*gamma*(k2 - k1), filtered by 1/(1 - h*gamma*dF/dx) (stiff filter of Hairer & Wanner);
    "radau2"  two-stage Radau IIA (order 3), embedded second-order estimate with F at the step start, filtered by
              1/(1 - h*g0*dF/dx) twice (Hairer & Wanner IV.8).
* Every implicit stage is solved to convergence (next Newton correction <= newton_tol) by a safeguarded Newton
  iteration:
    scalar stages (be, sdirk2): y = w + g h F(lam*, y). The root is bracketed by [min(w, ln lam*), max(w, ln lam*)]
      (F has the sign of ln lam* - y, i.e. the flow points to lam_e = 1, so a stage can never step across lam_e = 1),
      intersected with |y - w| <= g h R (R = bound of |F|, e.g. sqrt(2/3) FLOW_CAP) and with the lam_v bounds
      [x_lo, x_hi]. Newton steps that leave the shrinking bracket (or have dG/dy <= 0) are replaced by bisection.
    radau2: 2x2 Newton with the exact Jacobian, projected on the box |X_i - x| <= h sum_j |a_ij| R and [x_lo, x_hi];
      a stage system that does not converge rejects the step.
  The iteration is a lax.while_loop (bounded by newton_max; converged when the next Newton correction is below
  newton_tol) inside lax.custom_root: the solver is never differentiated; gradients come from the implicit function
  theorem (dy = -G_theta / G_y at the root).
* Error control per data step: local error norm |e| * max(1/atol_x, |dP/dx|/atol_P) <= 1 (atol_x on ln lam_v,
  atol_P in MPa of the branch stress), standard controller h_new = h * clip(0.9 err^(-1/(q+1)), fac_min, fac_max),
  the last step size and rate carried to the next data step. The substeps of a data step run in a lax.while_loop that
  stops when the step is done, bounded by n_max attempts; if the step is not finished at the last attempt, that
  attempt integrates the rest of the step in one forced step (counted in the statistics; it never happens on the
  280 certified curves, which need at most 91 attempts: visco/certificate/results/certificate.csv).
* Reverse mode (cfg.ad = "adjoint", default): a jax.custom_vjp gives the discrete adjoint of the accepted substeps.
  The forward sweep (lax.while_loop) records every accepted substep (start state, time, h, stage roots; n_max
  slots, or recomputed in the reverse pass with adjoint_store="recompute"); the reverse sweep runs backwards over
  those substeps only, re-evaluates each one (its stages converge at the first Newton evaluation, the recorded roots
  being the guesses) and applies its vector-Jacobian product (implicit stages through the implicit function theorem),
  accumulating the cotangents of every value the rate function closes over (network parameters; all closed-over
  traced values are hoisted, see _hoist_all). Rejected attempts, step sizes and accept/reject decisions carry no gradient
  (discretise-then-differentiate); no gradient flows to lam, t or the numerical controls. cfg.ad = "unroll" gives the
  same values and gradients through JAX's own reverse mode of an unrolled n_max-attempt loop (slower; kept for checks).
* State constraints: at the start of a flowing data step and after every accepted substep x <- proj(lam, x) (default:
  clip to [x_lo, x_hi]; the semiclosed notebook adds its floor projection during loading). Data steps with
  dt <= dt_tol do not flow (x unchanged).
* Validation (visco/certificate/README.md): the 20 training curves of each of the 14 visco models against an
  independent float64 scipy Radau solution (rtol 1e-12): max error 0.025 % of the data range, no extra loading
  reversals, |dNRMSE| <= 8.3e-6 at the default settings; gradients equal to the unrolled reverse mode to 3e-12 and
  to finite differences.

Public API
----------
    BCSettings(...)                         static settings (hashable NamedTuple)
    advance(fun, x0, lam0, lam1, dt, h0, k0, cfg, rate_bound, proj=None) -> (x1, h1, k1, stats)
    METHOD_ORDER                            {method: order of the error estimate q} (controller exponent 1/(q+1))
"""
import math
from functools import partial
from typing import Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.interpreters import partial_eval as _pe       # convert_constvars_jaxpr (pinned: jax 0.11)
from jax.extend.core import ClosedJaxpr, jaxpr_as_fun

__version__ = "2026-11-02"

GAMMA_SDIRK = 1.0 - 1.0 / math.sqrt(2.0)
RADAU_A = ((5.0 / 12.0, -1.0 / 12.0), (3.0 / 4.0, 1.0 / 4.0))
RADAU_C = (1.0 / 3.0, 1.0)
RADAU_G0 = 0.25            # gamma_0 of the embedded estimate (free choice; any value gives order 2)
METHOD_ORDER = {"be": 1, "sdirk2": 1, "radau2": 2}   # order of the error ESTIMATE (controller exponent 1/(q+1))


class BCSettings(NamedTuple):
    """Static settings of the B/C integrator (hashable: usable as a static jit argument)."""
    method: str = "sdirk2"          # "be" | "sdirk2" | "radau2"
    atol_x: float = 1e-5            # local error tolerance on x = ln lam_v
    atol_P: float = 1e-3            # local error tolerance on the branch stress (MPa), through |dP/dx|; inf = off
    n_max: int = 256                # bound of the substep attempts per data step (and of the recorded substeps)
    newton_max: int = 60            # bound of the Newton / bisection iterations per stage
    newton_tol: float = 1e-13       # convergence of a stage: |dy| <= newton_tol (raised to 16 eps of the dtype)
    safety: float = 0.9
    fac_min: float = 0.2
    fac_max: float = 5.0
    x_lo: float = math.log(0.2)     # lam_v bounds of the notebooks (LAMV_MIN, LAMV_MAX)
    x_hi: float = math.log(1.5)
    dt_tol: float = 0.0             # data steps with dt <= dt_tol do not flow (semiclosed: 1e-10; nn_flow: 0)
    ad: str = "adjoint"             # reverse mode: "adjoint" (discrete adjoint of the accepted substeps) | "unroll"
    adjoint_store: str = "record"   # "adjoint": keep the record of the accepted substeps (7 n_max floats per data step;
                                    # 58 MB per 2000-point curve at n_max 256) or re-run each data step's forward sweep in
                                    # the reverse pass ("recompute": memory independent of n_max, backward ~10-20 % slower)
    remat: str = "both"             # "unroll" only: jax.checkpoint per "attempt", per data "step", or "both"

    def describe(self):
        return (f"{self.method} atol_x={self.atol_x:g} atol_P={self.atol_P:g} n_max={self.n_max} "
                f"newton_max={self.newton_max} newton_tol={self.newton_tol:g} ad={self.ad}")


def _tol(cfg, dtype):
    return max(float(cfg.newton_tol), 16.0 * float(jnp.finfo(dtype).eps))


def _safe_div(a, b):
    """a / b with b = 0 or non-finite replaced by 1 (keeps reverse-mode cotangents finite in rejected attempts)."""
    return a / jnp.where((b == 0) | ~jnp.isfinite(b), jnp.ones_like(b), b)


# ---------------------------------------------------------------------------------------------------------------------
# scalar implicit stage  y = w + gh * F(lam, y)
# ---------------------------------------------------------------------------------------------------------------------
def _newton_bracket(G_aux, lo, hi, y0, tol, it_max):
    """Root of G on [lo, hi] (G increasing through the root; G(lo) <= 0 <= G(hi) expected) by a safeguarded Newton
    iteration (rtsafe of Numerical Recipes): Newton steps that leave the shrinking bracket, or that are not at least
    halving the step before last, are replaced by bisection, so the bracket shrinks at least as fast as by bisection.
    Converged when the next Newton correction |G/G'| <= tol (or the bracket is narrower than tol).
    G_aux(y) -> (G, aux); returns (y, aux, daux, evaluations, converged), aux / daux (value / d/dy) at the returned y."""
    one = jnp.ones_like(y0)

    def evaluate(y):
        (g, aux), (dg, daux) = jax.jvp(G_aux, (y,), (one,))
        return g, dg, aux, daux

    def done_at(g, dg, lo, hi):
        return (g == 0) | ((dg > 0) & (jnp.abs(g) <= tol * dg)) | (hi - lo <= tol)

    y0 = jnp.clip(y0, lo, hi)
    g0, dg0, aux0, daux0 = evaluate(y0)
    width = hi - lo

    def cond(st):
        y, g, dg, aux, daux, lo, hi, dy, dy_old, it = st
        return (it < it_max) & jnp.logical_not(done_at(g, dg, lo, hi))

    def body(st):
        y, g, dg, aux, daux, lo, hi, dy, dy_old, it = st
        lo = jnp.where(g < 0, jnp.maximum(lo, y), lo)
        hi = jnp.where(g > 0, jnp.minimum(hi, y), hi)
        step = _safe_div(g, dg)
        yn = y - step
        ok = (dg > 0) & (yn > lo) & (yn < hi) & jnp.isfinite(yn) & (2.0 * jnp.abs(step) <= jnp.abs(dy_old))
        yn = jnp.where(ok, yn, 0.5 * (lo + hi))
        g, dg, aux, daux = evaluate(yn)
        return yn, g, dg, aux, daux, lo, hi, yn - y, dy, it + 1

    st = lax.while_loop(cond, body, (y0, g0, dg0, aux0, daux0, lo, hi, width, 2.0 * width,
                                     jnp.asarray(1, jnp.int32)))
    y, g, dg, aux, daux, lo, hi, dy, dy_old, it = st
    return y, aux, daux, it, done_at(g, dg, lo, hi)


def _stage_scalar(fun, lam, w, gh, R, guess, cfg, tol):
    """Solve y = w + gh F(lam, y) (gh > 0). Returns y (differentiable through the implicit function theorem) and
    stop-gradient diagnostics (F, P, dF/dy, dP/dy at y, iterations, converged)."""
    xs = jnp.log(lam)                                         # lam_e = 1
    lo = jnp.maximum(jnp.minimum(w, xs), w - gh * R)
    hi = jnp.minimum(jnp.maximum(w, xs), w + gh * R)
    lo = jnp.clip(lo, cfg.x_lo, cfg.x_hi)
    hi = jnp.clip(hi, cfg.x_lo, cfg.x_hi)
    lo, hi = lax.stop_gradient(lo), lax.stop_gradient(hi)

    def G(y):
        return y - w - gh * fun(lam, y)[0]

    def G_aux(y):
        F, P = fun(lam, y)
        return y - w - gh * F, (F, P)

    def solve(_G, y0):
        y, (F, P), (dF, dP), it, conv = _newton_bracket(G_aux, lo, hi, y0, tol, cfg.newton_max)
        return y, (F, P, dF, dP, it, conv)

    def tangent_solve(g, y):
        return _safe_div(y, g(jnp.ones_like(y)))

    y, aux = lax.custom_root(G, lax.stop_gradient(guess), solve, tangent_solve, has_aux=True)
    return y, jax.tree_util.tree_map(lax.stop_gradient, aux)


# ---------------------------------------------------------------------------------------------------------------------
# two-stage Radau IIA stage system  X = x + h A F(X)
# ---------------------------------------------------------------------------------------------------------------------
def _stage_radau(fun, lam_1, lam_2, x, h, R, guess, cfg, tol):
    A = jnp.asarray(RADAU_A, dtype=x.dtype)
    half_w = h * R * jnp.asarray([abs(RADAU_A[0][0]) + abs(RADAU_A[0][1]), 1.0], dtype=x.dtype)
    lo = lax.stop_gradient(jnp.clip(x - half_w, cfg.x_lo, cfg.x_hi))
    hi = lax.stop_gradient(jnp.clip(x + half_w, cfg.x_lo, cfg.x_hi))

    def rates(Z):
        F1, P1 = fun(lam_1, Z[0])
        F2, P2 = fun(lam_2, Z[1])
        return jnp.stack([F1, F2]), jnp.stack([P1, P2])

    def G(Z):
        return Z - x - h * (A @ rates(Z)[0])

    def solve(_G, Z0):
        one = jnp.ones_like(x)

        def evaluate(Z):
            (F1, P1), (dF1, dP1) = jax.jvp(lambda y: fun(lam_1, y), (Z[0],), (one,))
            (F2, P2), (dF2, dP2) = jax.jvp(lambda y: fun(lam_2, y), (Z[1],), (one,))
            Fv = jnp.stack([F1, F2])
            return Z - x - h * (A @ Fv), Fv, jnp.stack([P1, P2]), jnp.stack([dF1, dF2]), jnp.stack([dP1, dP2])

        def newton_dir(Z, Gv, dF):
            m00 = 1.0 - h * A[0, 0] * dF[0]
            m01 = -h * A[0, 1] * dF[1]
            m10 = -h * A[1, 0] * dF[0]
            m11 = 1.0 - h * A[1, 1] * dF[1]
            det = m00 * m11 - m01 * m10
            d0 = _safe_div(-(m11 * Gv[0] - m01 * Gv[1]), det)
            d1 = _safe_div(-(-m10 * Gv[0] + m00 * Gv[1]), det)
            return jnp.stack([d0, d1])

        Z0 = jnp.clip(Z0, lo, hi)
        Gv, Fv, Pv, dF, dP = evaluate(Z0)
        d0 = newton_dir(Z0, Gv, dF)

        def cond(st):
            Z, Gv, Fv, Pv, dF, dP, d, it = st
            return (it < cfg.newton_max) & (jnp.max(jnp.abs(d)) > tol)

        def body(st):
            Z, Gv, Fv, Pv, dF, dP, d, it = st
            Zn = jnp.clip(Z + d, lo, hi)
            Zn = jnp.where(jnp.all(jnp.isfinite(Zn)), Zn, 0.5 * (lo + hi))
            Gv, Fv, Pv, dF, dP = evaluate(Zn)
            dn = newton_dir(Zn, Gv, dF)
            # a correction that points out of the box at an active bound cannot be applied: count it as zero there
            dn = jnp.where(((Zn <= lo) & (dn < 0)) | ((Zn >= hi) & (dn > 0)), 0.0, dn)
            return Zn, Gv, Fv, Pv, dF, dP, dn, it + 1

        st = lax.while_loop(cond, body, (Z0, Gv, Fv, Pv, dF, dP, d0, jnp.asarray(1, jnp.int32)))
        Z, Gv, Fv, Pv, dF, dP, d, it = st
        conv = (jnp.max(jnp.abs(d)) <= tol) & (jnp.max(jnp.abs(Gv)) <= 1e3 * tol * jnp.maximum(1.0, h * R))
        return Z, (Fv, Pv, dF, dP, 2 * it, conv)

    def tangent_solve(g, y):
        return jnp.linalg.solve(jax.jacfwd(g)(y), y)

    Z, aux = lax.custom_root(G, lax.stop_gradient(guess), solve, tangent_solve, has_aux=True)
    return Z, jax.tree_util.tree_map(lax.stop_gradient, aux)


# ---------------------------------------------------------------------------------------------------------------------
# one substep of each method: (x_new, local error e, dP/dx at x_new, F at x_new, rate evaluations, converged)
# ---------------------------------------------------------------------------------------------------------------------
def _step_be(fun, lam_at, x, s, h, kF, R, cfg, tol, guess=None):
    lam_m, lam_1 = lam_at(s + 0.5 * h), lam_at(s + h)
    g_full = x + h * kF if guess is None else guess[0]
    g_mid = x + 0.5 * h * kF if guess is None else guess[1]
    x_full, a_full = _stage_scalar(fun, lam_1, x, h, R, g_full, cfg, tol)
    x_mid, a_mid = _stage_scalar(fun, lam_m, x, 0.5 * h, R, g_mid, cfg, tol)
    g_half = x_mid + 0.5 * h * a_mid[0] if guess is None else guess[2]
    x_half, a_half = _stage_scalar(fun, lam_1, x_mid, 0.5 * h, R, g_half, cfg, tol)
    e = lax.stop_gradient(x_half - x_full)
    n_eval = a_full[4] + a_mid[4] + a_half[4]
    conv = a_full[5] & a_mid[5] & a_half[5]
    stages = lax.stop_gradient(jnp.stack([x_full, x_mid, x_half]))
    return x_half, e, a_half[3], a_half[0], n_eval, conv, stages


def _step_sdirk2(fun, lam_at, x, s, h, kF, R, cfg, tol, guess=None):
    g = GAMMA_SDIRK
    lam_g, lam_1 = lam_at(s + g * h), lam_at(s + h)
    X1, a1 = _stage_scalar(fun, lam_g, x, g * h, R, x + g * h * kF if guess is None else guess[0], cfg, tol)
    k1 = (X1 - x) / (g * h)                                   # = F(X1) at convergence (differentiable form)
    w2 = x + (1.0 - g) * h * k1
    X2, a2 = _stage_scalar(fun, lam_1, w2, g * h, R, w2 + g * h * a1[0] if guess is None else guess[1], cfg, tol)
    k1s = lax.stop_gradient(k1)
    e = h * g * (a2[0] - k1s)                                 # b - b_hat = (-g, g), b_hat = (1, 0)
    e = e / jnp.maximum(1.0, 1.0 - h * g * a2[2])             # stiff filter (1 - h g J)^-1
    stages = lax.stop_gradient(jnp.stack([X1, X2, X2]))
    return X2, e, a2[3], a2[0], a1[4] + a2[4], a1[5] & a2[5], stages


def _step_radau2(fun, lam_at, x, s, h, kF, R, cfg, tol, guess=None):
    g0 = RADAU_G0
    lam_0, lam_c, lam_1 = lam_at(s), lam_at(s + RADAU_C[0] * h), lam_at(s + h)
    (F0, _), (J0, _) = jax.jvp(lambda y: fun(lam_0, y), (lax.stop_gradient(x),), (jnp.ones_like(x),))
    F0, J0 = lax.stop_gradient(F0), lax.stop_gradient(J0)
    g_Z = jnp.stack([x + RADAU_C[0] * h * kF, x + h * kF]) if guess is None else jnp.stack([guess[0], guess[1]])
    Z, (Fv, Pv, dF, dP, it, conv) = _stage_radau(fun, lam_c, lam_1, x, h, R, g_Z, cfg, tol)
    zs = lax.stop_gradient(Z) - lax.stop_gradient(x)
    filt = 1.0 / jnp.maximum(1.0, 1.0 - h * g0 * J0)
    zpart = g0 * (4.5 * zs[0] - 0.5 * zs[1])                  # g0 h (3/2 k1 - 1/2 k2) written with the stage increments
    e1 = (g0 * h * F0 - zpart) * filt
    F0b, _ = fun(lam_0, lax.stop_gradient(x) + e1)            # second filter (Hairer & Wanner IV.8)
    e2 = (g0 * h * lax.stop_gradient(F0b) - zpart) * filt
    stages = lax.stop_gradient(jnp.stack([Z[0], Z[1], Z[1]]))
    return Z[1], e2, dP[1], Fv[1], it + 2, conv, stages   # it counts the stage evaluations (2 per iteration)


_STEPS = {"be": _step_be, "sdirk2": _step_sdirk2, "radau2": _step_radau2}


class _St(NamedTuple):
    s: jnp.ndarray
    x: jnp.ndarray
    h: jnp.ndarray
    k: jnp.ndarray
    done: jnp.ndarray
    n_acc: jnp.ndarray
    n_rej: jnp.ndarray
    n_forced: jnp.ndarray
    n_eval: jnp.ndarray
    err_max: jnp.ndarray


def _make_attempt(fun, proj, lam_at, dt_s, R, cfg, tol):
    """One substep attempt of the error-controlled loop: (attempt index, state) -> (new state, record of the substep:
    accepted, x before, s before, h, s after, stage roots)."""
    step_fn = _STEPS[cfg.method]
    expo = -1.0 / (METHOD_ORDER[cfg.method] + 1.0)

    def attempt(i, st):
        s, x, h, kF = st.s, st.x, st.h, st.k
        rem = dt_s - s
        last = i == cfg.n_max - 1
        take_all = last | (h >= rem) | (rem - h < 0.05 * h)        # finish the data step (no sliver step)
        h_try = lax.stop_gradient(jnp.where(take_all, rem, h))
        x_new, e, dPdx, k_new, n_ev, conv, stages = step_fn(fun, lam_at, x, s, h_try, kF, R, cfg, tol)
        w = jnp.maximum(1.0 / cfg.atol_x, jnp.abs(dPdx) / cfg.atol_P)
        err = lax.stop_gradient(jnp.abs(e) * w)
        good = conv & jnp.isfinite(err) & jnp.isfinite(x_new)
        ok = good & (err <= 1.0)
        accept = ok | last
        fac = cfg.safety * jnp.where(err > 0, err, jnp.ones_like(err)) ** expo
        fac = jnp.where(err > 0, fac, cfg.fac_max)
        fac = jnp.clip(fac, cfg.fac_min, cfg.fac_max)
        fac = jnp.where(good, fac, cfg.fac_min)
        fac = jnp.where(accept, fac, jnp.minimum(fac, 0.9))
        h_prop = h_try * fac
        h_prop = jnp.where(accept & (h_try < h) & (fac >= 1.0), jnp.maximum(h_prop, h), h_prop)
        s_new = jnp.where(accept, jnp.where(take_all, dt_s, s + h_try), s)
        x_out = jnp.where(accept, proj(lam_at(s_new), x_new), x)
        new = _St(s=s_new, x=x_out, h=lax.stop_gradient(h_prop),
                  k=lax.stop_gradient(jnp.where(accept & jnp.isfinite(k_new), k_new, kF)),
                  done=accept & take_all,
                  n_acc=st.n_acc + accept.astype(jnp.int32),
                  n_rej=st.n_rej + jnp.logical_not(accept).astype(jnp.int32),
                  n_forced=st.n_forced + (last & jnp.logical_not(ok)).astype(jnp.int32),
                  n_eval=st.n_eval + n_ev.astype(jnp.int32),
                  err_max=jnp.maximum(st.err_max, jnp.where(accept, err, 0.0)))
        return new, (accept, x, s, h_try, s_new, stages)

    return attempt


def _step_context(x0, lam0, lam1, dt, cfg):
    dtype = x0.dtype
    active = dt > cfg.dt_tol
    dt_s = jnp.where(active, dt, jnp.ones_like(dt))
    dlam = lam1 - lam0

    def lam_at(s):
        return jnp.where(s >= dt_s, lam1, lam0 + (s / dt_s) * dlam)

    return active, dt_s, lam_at, _tol(cfg, dtype)


def _initial_state(x0, h_init, k0, active):
    zero_i = jnp.asarray(0, jnp.int32)
    return _St(s=jnp.zeros_like(h_init), x=x0, h=h_init, k=k0, done=jnp.logical_not(active), n_acc=zero_i,
               n_rej=zero_i, n_forced=zero_i, n_eval=zero_i, err_max=jnp.zeros_like(h_init))


# ---- discrete adjoint: while_loop forward, reverse sweep over the accepted substeps only ---------------------------
def _integrate_recorded(fun, proj, cfg, x0, lam0, lam1, dt, h_init, k0, R):
    """Forward sweep (lax.while_loop: stops when the data step is done) recording every accepted substep."""
    active, dt_s, lam_at, tol = _step_context(x0, lam0, lam1, dt, cfg)
    attempt = _make_attempt(fun, proj, lam_at, dt_s, R, cfg, tol)
    buf = jnp.zeros((7, cfg.n_max), x0.dtype)    # x before, s before, h, s after, 3 stage roots of accepted substeps

    def cond(c):
        i, st, buf = c
        return jnp.logical_not(st.done) & (i < cfg.n_max)

    def body(c):
        i, st, buf = c
        new, (acc, xb, sb, hb, se, sg) = attempt(i, st)
        j = jnp.minimum(st.n_acc, cfg.n_max - 1)
        buf = buf.at[:, j].set(jnp.where(acc, jnp.concatenate([jnp.stack([xb, sb, hb, se]), sg]), buf[:, j]))
        return i + 1, new, buf

    _, st, buf = lax.while_loop(cond, body, (jnp.asarray(0, jnp.int32), _initial_state(x0, h_init, k0, active), buf))
    return st, buf


def _hoist_all(fun, *args):
    """Closure conversion that hoists EVERY closed-over traced value (bool and int flags too, unlike
    jax.closure_convert) into explicit trailing arguments: returns fun_c(*args, *consts) and consts."""
    closed, shape = jax.make_jaxpr(fun, return_shape=True)(*args)
    out_tree = jax.tree_util.tree_structure(shape)
    f = jaxpr_as_fun(ClosedJaxpr(_pe.convert_constvars_jaxpr(closed.jaxpr), ()))
    n_args = len(args)

    def fun_c(*a):
        return jax.tree_util.tree_unflatten(out_tree, f(*a[n_args:], *a[:n_args]))

    return fun_c, list(closed.consts)


def _float_slots(consts):
    return tuple(i for i, c in enumerate(consts) if jnp.issubdtype(jnp.result_type(c), jnp.inexact))


def _zero_ct(v):
    v = jnp.asarray(v)
    if jnp.issubdtype(v.dtype, jnp.inexact):
        return jnp.zeros_like(v)
    return np.zeros(v.shape, dtype=jax.dtypes.float0)


@partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2))
def _adjoint_core(fun_c, proj_c, cfg, x0, lam0, lam1, dt, h_init, k0, R, consts, pconsts):
    out, _ = _adjoint_fwd(fun_c, proj_c, cfg, x0, lam0, lam1, dt, h_init, k0, R, consts, pconsts)
    return out


def _adjoint_fwd(fun_c, proj_c, cfg, x0, lam0, lam1, dt, h_init, k0, R, consts, pconsts):
    st, buf = _integrate_recorded(lambda l, y: fun_c(l, y, *consts), lambda l, y: proj_c(l, y, *pconsts), cfg,
                                  x0, lam0, lam1, dt, h_init, k0, R)
    out = (st.x, st.h, st.k, (st.n_acc, st.n_rej, st.n_forced, st.n_eval, st.err_max))
    if cfg.adjoint_store == "recompute":         # residuals: the inputs only; the reverse sweep re-runs the forward
        return out, (None, None, x0, lam0, lam1, dt, h_init, k0, R, consts, pconsts)
    return out, (buf, st.n_acc, x0, lam0, lam1, dt, h_init, k0, R, consts, pconsts)


def _adjoint_bwd(fun_c, proj_c, cfg, res, cts):
    buf, n_acc, x0, lam0, lam1, dt, h_init, k0, R, consts, pconsts = res
    if buf is None:     # adjoint_store "recompute": regenerate the record of the accepted substeps of this data step
        st, buf = _integrate_recorded(lambda l, y: fun_c(l, y, *consts), lambda l, y: proj_c(l, y, *pconsts), cfg,
                                      x0, lam0, lam1, dt, h_init, k0, R)
        n_acc = st.n_acc
    x_ct = cts[0]
    active, dt_s, lam_at, tol = _step_context(x0, lam0, lam1, dt, cfg)
    step_fn = _STEPS[cfg.method]
    fi, pi = _float_slots(consts), _float_slots(pconsts)

    def substep(x, fc, pc, j):
        cs = list(consts)
        for n, i in enumerate(fi):
            cs[i] = fc[n]
        ps = list(pconsts)
        for n, i in enumerate(pi):
            ps[i] = pc[n]

        def fun(l, y):
            return fun_c(l, y, *cs)

        # stage roots of the forward sweep as Newton guesses: each stage converges at its first evaluation
        x_new = step_fn(fun, lam_at, x, buf[1, j], buf[2, j], jnp.zeros_like(x), R, cfg, tol,
                        guess=(buf[4, j], buf[5, j], buf[6, j]))[0]
        return proj_c(lam_at(buf[3, j]), x_new, *ps)

    fc0 = tuple(consts[i] for i in fi)
    pc0 = tuple(pconsts[i] for i in pi)

    def body(c):
        j, xct, fct, pct = c
        _, vjp = jax.vjp(lambda x, a, b: substep(x, a, b, j), buf[0, j], fc0, pc0)
        dx, da, db = vjp(xct)
        return (j - 1, dx, jax.tree_util.tree_map(jnp.add, fct, da), jax.tree_util.tree_map(jnp.add, pct, db))

    zf = jax.tree_util.tree_map(jnp.zeros_like, fc0)
    zp = jax.tree_util.tree_map(jnp.zeros_like, pc0)
    _, x0_ct, fct, pct = lax.while_loop(lambda c: c[0] >= 0, body, (n_acc - 1, x_ct, zf, zp))
    c_ct = [_zero_ct(c) for c in consts]
    for n, i in enumerate(fi):
        c_ct[i] = fct[n]
    p_ct = [_zero_ct(c) for c in pconsts]
    for n, i in enumerate(pi):
        p_ct[i] = pct[n]
    # no gradient with respect to the data path (lam, t) or the numerical controls (h, k, R): data and numerics
    return (x0_ct, _zero_ct(lam0), _zero_ct(lam1), _zero_ct(dt), _zero_ct(h_init), _zero_ct(k0), _zero_ct(R),
            tuple(c_ct), tuple(p_ct))


_adjoint_core.defvjp(_adjoint_fwd, _adjoint_bwd)


def advance(fun: Callable, x0, lam0, lam1, dt, h0, k0, cfg: BCSettings, rate_bound,
            proj: Optional[Callable] = None):
    """Integrate one branch over one data step (t_{i-1} -> t_i, lam linear in t from lam0 to lam1).

    fun(lam, x) -> (dx/dt, P): the branch rate and stress (closes over the parameters and the step context).
    x0: state at the step start; h0: step-size proposal (e.g. the h returned for the previous data step; <= 0 means
    "try the whole step"); k0: an estimate of dx/dt at the start (initial guess only; 0 is fine).
    rate_bound: R >= |dx/dt| on the step (bracket of the stages). proj(lam, x): state constraints (default: clip).
    Returns x1, h1 (next proposal), k1 (dx/dt at x1), stats {n_acc, n_rej, n_forced, n_eval, err_max}; h1, k1 and the
    stats carry no gradient.

    Reverse mode (cfg.ad): "adjoint" (default) = discrete adjoint of the accepted substeps: the forward sweep is a
    lax.while_loop that stops when the data step is done and records the accepted substeps; the reverse sweep runs over
    those substeps only, each one recomputed and differentiated (its implicit stages through the implicit function
    theorem). "unroll" = the attempt loop unrolled to n_max attempts for JAX's own reverse mode (jax.checkpoint per
    cfg.remat): identical values and gradients, slower backward. No gradient flows to lam, t or the step sizes."""
    x0 = jnp.asarray(x0)
    dtype = x0.dtype
    if proj is None:
        def proj(lam, x):
            return jnp.clip(x, cfg.x_lo, cfg.x_hi)

    lam0 = lax.stop_gradient(jnp.asarray(lam0, dtype))
    lam1 = lax.stop_gradient(jnp.asarray(lam1, dtype))
    dt = lax.stop_gradient(jnp.asarray(dt, dtype))
    R = lax.stop_gradient(jnp.asarray(rate_bound, dtype))
    active, dt_s, lam_at, tol = _step_context(x0, lam0, lam1, dt, cfg)
    x0 = jnp.where(active, proj(lam0, x0), x0)                   # state constraints of this step hold from its start
    h0 = lax.stop_gradient(jnp.asarray(h0, dtype))
    h_init = jnp.where(h0 > 0, jnp.minimum(h0, dt_s), dt_s)
    k0 = lax.stop_gradient(jnp.asarray(k0, dtype))

    if cfg.ad == "adjoint":
        fun_c, consts = _hoist_all(fun, lam0, x0)
        proj_c, pconsts = _hoist_all(proj, lam0, x0)
        x1, h1, k1, (n_acc, n_rej, n_forced, n_eval, err_max) = _adjoint_core(
            fun_c, proj_c, cfg, x0, lam0, lam1, dt, h_init, k0, R, tuple(consts), tuple(pconsts))
        stats = {"n_acc": n_acc, "n_rej": n_rej, "n_forced": n_forced, "n_eval": n_eval,
                 "err_max": lax.stop_gradient(err_max)}
        h_next = jnp.where(active, h1, h0)
        return x1, lax.stop_gradient(h_next), lax.stop_gradient(k1), stats

    # ---- "unroll": fixed loop of n_max attempts in blocks (a finished data step skips whole blocks) ----------------
    attempt = _make_attempt(fun, proj, lam_at, dt_s, R, cfg, tol)
    st0 = _initial_state(x0, h_init, k0, active)
    n_inner = max(1, int(round(math.sqrt(cfg.n_max))))
    n_outer = -(-cfg.n_max // n_inner)

    def body(i, st):
        return lax.cond(st.done | (i >= cfg.n_max), lambda st_: st_, lambda st_: attempt(i, st_)[0], st)

    body_ck = jax.checkpoint(body) if cfg.remat in ("attempt", "both") else body

    def block(j, st):
        return lax.cond(st.done, lambda st_: st_,
                        lambda st_: lax.fori_loop(0, n_inner, lambda i, s_: body_ck(j * n_inner + i, s_), st_), st)

    def run(st0_):
        return lax.fori_loop(0, n_outer, block, st0_)

    if cfg.remat in ("step", "both"):
        run = jax.checkpoint(run)
    st = run(st0)
    stats = {"n_acc": st.n_acc, "n_rej": st.n_rej, "n_forced": st.n_forced, "n_eval": st.n_eval,
             "err_max": lax.stop_gradient(st.err_max)}
    h_next = jnp.where(active, st.h, h0)
    return st.x, lax.stop_gradient(h_next), st.k, stats
