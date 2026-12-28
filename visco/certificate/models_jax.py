"""JAX port of the B/C branches of the certified models (from model_ref.py) and a curve simulator with the structure
of the notebooks' cell A7.1: scan over the data steps, per-step context (dlam/dt, loading flag, sign memory),
visco/bc_integrator.py advance() for B and C (the code under test; same initial memory, rate bound and semiclosed
projection as the notebooks), stress at the end state.

    build(model_key) -> Model (static structure), params pytree of jnp arrays
    simulate(model, params, lam, t, Zhat, cfg: BCI.BCSettings) -> dict of arrays (P_B, P_C, x_B, x_C, substep stats)
    zhat(material), p_eq(model_key, curve) -> B/C descriptor; branch A at the curve's points (NumPy, model_ref)
"""
import math
import os
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402

sys.path.insert(0, str(paths.VISCO))
import bc_integrator as BCI  # noqa: E402
import model_ref as M  # noqa: E402
import models as MR  # noqa: E402

if os.path.normcase(os.path.realpath(BCI.__file__)) != os.path.normcase(os.path.realpath(paths.INTEGRATOR)):
    raise ImportError(f"bc_integrator imported from {BCI.__file__}, not {paths.INTEGRATOR}")

SQRT3 = math.sqrt(3.0)
SQRT23 = math.sqrt(2.0 / 3.0)


def softplus(x):
    return jax.nn.softplus(x)


def mlp(head, x):
    h = x
    n = len(head["Ws"])
    for i, (W, b) in enumerate(zip(head["Ws"], head["bs"])):
        h = h @ W + b
        if i < n - 1:
            h = jnp.tanh(h)
    return h


def lam_chain(l):
    return jnp.sqrt((l * l + 2.0 / l) / 3.0)


def inv_langevin(x, eps=1e-6):
    x = jnp.clip(x, -1.0 + eps, 1.0 - eps)
    return x * (3.0 - x ** 2) / (1.0 - x ** 2)


def pzp(x, p):
    x = jnp.maximum(x, 0.0)
    a = jnp.clip(p * jnp.log(x + M.X_EPS), -M.EXP_CAP, M.EXP_CAP)
    b = jnp.clip(p * jnp.log(M.X_EPS), -M.EXP_CAP, M.EXP_CAP)
    return jnp.exp(a) - jnp.exp(b)


# ---- springs ---------------------------------------------------------------------------------------------------------
def alpha_spring(mode, family, branch, params, Z, lam_e):
    I1e = lam_e * lam_e + 2.0 / lam_e
    if mode == "AB":
        raw = mlp(params["mlp_eq" + branch], Z)
        mu = softplus(raw[0]) + 1e-6
        N = M.N_MIN_AB + softplus(raw[1])
        sqrtN = jnp.sqrt(jnp.maximum(N, 1.0))
        lc = lam_chain(lam_e)
        xc = jnp.clip(lc / sqrtN, 0.0, M.XCHAIN_MAX)
        return (mu / 3.0) * (sqrtN / lc) * inv_langevin(xc)
    if mode == "FD":
        raw = mlp(params["mlp_eq" + branch], Z)
        mu = softplus(raw[0]) + M.FD_EPS
        b = softplus(raw[1]) + M.FD_EPS
        J1 = jnp.maximum(I1e - 3.0, 0.0)
        return mu * jnp.exp(jnp.minimum(b * J1, M.FD_EXP_ARG_CAP))
    if mode == "NODE":
        head = params["mlp_alpha_flow_" + branch]
        c = softplus(mlp(params["mlp_alpha_" + branch], Z)[0])
        if family == "semi":
            n = M.NODE_STEPS["semi"]
            h = 1.0 / n
            y = jnp.maximum(I1e - 3.0, 0.0) + 1e-12

            def stp(y, _):
                g = 10.0 * jnp.tanh(mlp(head, jnp.concatenate([y[None], Z]))[0] / 10.0)
                return jnp.clip(y + h * (g * y), 1e-12, 1e6), None
        else:
            n = M.NODE_STEPS["nnflow"]
            h = 1.0 / n
            y = I1e - 3.0

            def stp(y, _):
                return y * jnp.exp(h * mlp(head, jnp.concatenate([y[None], Z]))[0]), None
        y, _ = lax.scan(stp, y, None, length=n)
        return 2.0 * (y + c) + 1e-6
    raise ValueError(mode)


# ---- flow laws -------------------------------------------------------------------------------------------------------
SEMI_LAW = {"current_powerlaw": ("full", "full"), "split_B_linear_C_nonlinear": ("lin_f1", "pow_f2"),
            "simple_powerlaw": ("simple", "simple"), "simple_powerlaw_f1": ("simple_f1", "simple_f1"),
            "B_taupow__C_statepow": ("taupow", "pow_f2"), "B_linpow__C_statepow": ("linpow", "pow_f2"),
            "B_full__C_nonlinear": ("full", "pow_f2")}


def C123(params, branch, Z):
    raw = jnp.clip(mlp(params["mlp_pow_" + branch], Z), -M.C_CLIP, M.C_CLIP)
    return softplus(raw[0]) + 1e-12, softplus(raw[1]), softplus(raw[2])


def semi_gamma_raw(law, params, branch, Z, tau_eff, lamc_v):
    C1, C2, C3 = C123(params, branch, Z)
    tau = jnp.maximum(tau_eff, 0.0)
    u = jnp.sqrt((lamc_v - 1.0) ** 2 + 1e-12)

    def fval(name):
        return 1.0 + (softplus(mlp(params[name + branch], u[None])[0]) + M.F_MIN)

    if law == "taupow":
        return C1 * pzp(tau / M.TAU_REF, C3)
    if law == "linpow":
        return C1 * tau + C2 * pzp(tau / M.TAU_REF, C3)
    if law == "pow_f2":
        return C2 * pzp((tau / M.TAU_REF) / fval("mlp_f2_"), C3)
    if law == "lin_f1":
        return C1 * (tau / fval("mlp_f1_"))
    if law == "full":
        return C1 * (tau / fval("mlp_f1_")) + C2 * pzp(tau / fval("mlp_f2_"), C3)
    if law == "simple":
        return C1 * pzp(u, C2) * pzp(tau / M.TAU_REF, C3)
    if law == "simple_f1":
        return C1 * pzp(u * fval("mlp_f1_"), C2) * pzp(tau / M.TAU_REF, C3)
    raise ValueError(law)


def _sign_dir(teff, tau_signed, sign_macro):
    sd = jnp.where(teff > M.TAU_TOL, jnp.sign(tau_signed), sign_macro)
    sd = jnp.where(sd == 0.0, sign_macro, sd)
    return jnp.where(sd == 0.0, 1.0, sd)


class Model(NamedTuple):
    key: str
    family: str
    mode_B: str
    mode_C: str
    kinetics: str
    use_C: bool


def semi_used_lv(lam, x, loading):
    lv = jnp.exp(x)
    lv = jnp.where(loading, jnp.maximum(lv, jnp.minimum(lam, 1.0)), lv)
    return jnp.clip(lv, M.LAMV_MIN, M.LAMV_MAX)


def branch_eval(model, branch, params, Z, lam, x, loading, sign_macro):
    """(dx/dt, P11, diag) of one branch at (lam, x): the notebooks' evaluation (semi: eval_branch_X_used; nn: evaluate)."""
    mode = model.mode_B if branch == "B" else model.mode_C
    if model.family == "semi":
        lv = semi_used_lv(lam, x, loading)
        lam_e = lam / lv
        s = lam_e * lam_e - 1.0 / lam_e
        alpha = alpha_spring(mode, "semi", branch, params, Z, lam_e)
        tau = alpha / SQRT3 * s
        teff = jnp.abs(tau)
        law = SEMI_LAW[model.kinetics][0 if branch == "B" else 1]
        g = jnp.clip(semi_gamma_raw(law, params, branch, Z, teff, lam_chain(lv)), 0.0, M.FLOW_CAP)
        F = SQRT23 * g * _sign_dir(teff, tau, sign_macro)
        P = M.P_SCALE * jnp.tanh((tau / lam) / M.P_SCALE)
        return F, P, {"tau": tau, "alpha": alpha, "gamma": g, "lam_e": lam_e}
    lv = jnp.exp(x)
    lam_e = lam / lv
    s = lam_e * lam_e - 1.0 / lam_e
    alpha = alpha_spring(mode, "nnflow", branch, params, Z, lam_e)
    tau = alpha / SQRT3 * s
    teff = alpha / SQRT3 * jnp.abs(s)
    tf = jnp.minimum(teff, lam * M.P_SCALE / SQRT3)
    I1v = lv * lv + 2.0 / lv
    zero = jnp.zeros_like(lam)
    g = jnp.clip(mlp(params["mlp_flow_" + branch], jnp.concatenate([jnp.stack([tf, I1v, zero, zero]), Z]))[0],
                 M.G_CLIP_MIN, M.G_CLIP_MAX)
    gdot = tf * softplus(g)
    F = SQRT23 * gdot * _sign_dir(teff, tau, sign_macro)
    P = M.P_SCALE * jnp.tanh((alpha * s / lam) / M.P_SCALE)
    return F, P, {"tau": tau, "alpha": alpha, "gamma": gdot, "lam_e": lam_e}


def rate_bound(model, lam_a, lam_b):
    if model.family == "semi":
        return SQRT23 * M.FLOW_CAP
    return SQRT23 * jnp.maximum(lam_a, lam_b) * M.P_SCALE / SQRT3 * float(np.log1p(np.exp(M.G_CLIP_MAX)))


# ---- curve simulator -------------------------------------------------------------------------------------------------
def simulate(model, params, lam_seq, t_seq, Z, cfg):
    """cfg: BCI.BCSettings (dt_tol is set here from the family). Returns a dict of arrays over the data points."""
    fam = model.family
    dt_seq = jnp.diff(t_seq, prepend=t_seq[0])
    x_init = jnp.zeros_like(lam_seq[0]) if fam == "semi" else jnp.log(lam_seq[0])
    sign0 = -1.0 if fam == "semi" else 1.0
    cfg = cfg._replace(dt_tol=M.DT_TOL if fam == "semi" else 0.0)
    branches = ("B", "C") if model.use_C else ("B",)
    zero = jnp.zeros_like(lam_seq[0])

    def step(carry, inp):
        lam_t, dt = inp
        st, sign_prev, lam_prev = carry
        dlam = lam_t - lam_prev
        if fam == "semi":
            dldt = jnp.where(dt > M.DT_TOL, dlam / jnp.where(dt > M.DT_TOL, dt, 1.0), 0.0)
        else:
            dldt = jnp.where(dt > 0.0, dlam / jnp.where(dt > 0.0, dt, 1.0), 0.0)
        loading = (dldt < -M.DT_TOL) if fam == "semi" else jnp.asarray(False)
        sign_macro = jnp.where(jnp.abs(dldt) > M.DT_TOL, jnp.sign(dldt), sign_prev)
        sign_macro = jnp.where(sign_macro == 0.0, sign_prev, sign_macro)
        new_st, outs = {}, {}
        for br in branches:
            x0, h0, k0 = st[br]

            def fun(lam, x, br=br):
                F, P, _ = branch_eval(model, br, params, Z, lam, x, loading, sign_macro)
                return F, P

            if fam == "semi":
                def proj(lam, x):
                    return jnp.log(semi_used_lv(lam, x, loading))
            else:
                proj = None
            x1, h1, k1, stats = BCI.advance(fun, x0, lam_prev, lam_t, dt, h0, k0, cfg,
                                            rate_bound(model, lam_prev, lam_t), proj=proj)
            F1, P1, d1 = branch_eval(model, br, params, Z, lam_t, x1, loading, sign_macro)
            new_st[br] = (x1, h1, k1)
            outs[br] = {"P": P1, "x": x1, "tau": d1["tau"], **stats}
        return (new_st, sign_macro, lam_t), outs

    st0 = {br: (x_init, -jnp.ones_like(x_init), zero) for br in branches}
    _, outs = lax.scan(step, (st0, jnp.asarray(sign0, lam_seq.dtype), lam_seq[0]), (lam_seq, dt_seq))
    res = {}
    for br in branches:
        for k, v in outs[br].items():
            res[f"{k}_{br}"] = v
    if not model.use_C:
        res["P_C"] = jnp.zeros_like(lam_seq)
    return res


# ---- models and parameters -------------------------------------------------------------------------------------------
def _heads_to_jnp(obj, dtype):
    if isinstance(obj, dict) and "Ws" in obj:
        return {"Ws": [jnp.asarray(np.asarray(W), dtype) for W in obj["Ws"]],
                "bs": [jnp.asarray(np.asarray(b), dtype) for b in obj["bs"]]}
    return None


def build(key, dtype=jnp.float64):
    spec = MR.MODELS[key]
    p, meta, mtime = MR.load_params(key)
    params = {}
    for name, v in p.__dict__.items():
        h = _heads_to_jnp(v, dtype)
        if h is not None:
            params[name] = h
    model = Model(key=key, family=spec["family"], mode_B=spec["mode_B"], mode_C=spec["mode_C"] or "AB",
                  kinetics=spec["kinetics"] or "", use_C=bool(spec["use_C"]))
    return model, params


def zhat(material, dtype=jnp.float64):
    """B/C descriptor of a training or held-out material (model_ref.p_of; A60 Black since 27 Dec 2026)."""
    return jnp.asarray(M.zhat_visco(M.p_of(material)), dtype)


def p_eq(key, curve):
    """Equilibrium branch A at the data points (NumPy, model_ref.EqBranch). 27 Dec 2026: the P_z head of
    visco/nn_flow/saved/eq_AB_Aseries.pkl for every family, at the P of the curve's material (the P of zhat)."""
    eq = M.EqBranch(MR.load_eq(MR.MODELS[key]["family"]), curve["material"])
    return eq.P11(curve["lam"])
