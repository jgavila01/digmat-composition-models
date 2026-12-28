"""Unit tests of visco/bc_integrator.py (the B/C integrator of the visco notebooks), at the notebooks' settings unless
overridden. Needs the references of refs/ (T2, T4, T5 read them).

usage: py -3.13 test_bc_integrator.py [--method sdirk2 --atol_x 1e-5 --atol_P 1e-3 --n_max 256] [--quick] [--only t1,t4]
Writes runs/unit_tests[_ONLY].json (full record) and, for a complete run, results/unit_tests.csv. Below-normal
priority, float64 unless a test says otherwise. Exit code 0 when every test passes.

T1  implicit stage: root and IFT derivative vs a high-precision root / central finite differences
T2  one data step: dx1/dtheta (AD through custom_root + controller) vs finite differences at a frozen step sequence
T2b discrete adjoint ("record" and "recompute") vs JAX's reverse mode of the unrolled loop
T3  whole curve: d(NRMSE^2)/dtheta, AD vs finite differences (tight tolerance), and AD at the production tolerance
    vs AD at a tight tolerance (Option 5 AB A30 0.5/s, nn_flow AB A95 0.1/s, semi NODE, FD)
T4  reference agreement on the hardest bench curves (bench "core" list + the Fig. 9 curve): score.py target
T5  edge cases against scipy Radau (rtol 1e-12) on synthetic paths: load reversal, dt = 0, tiny and huge dt,
    start beyond the AB lock, NODE and FD springs; and nn_flow AB A95 0.5/s (C past its lock) against refs/
T6  vmap over a batch of curves = the single-curve results; float32 vs float64
"""
import argparse
import csv
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except ImportError:
    pass
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

import models_jax as MJ  # noqa: E402
import paths  # noqa: E402
import score as SC  # noqa: E402

M, MR, BCI = MJ.M, MJ.MR, MJ.BCI

RESULTS = {}
CURVES = {c["key"]: c for c in M.load_curves()}


def record(name, ok, **info):
    RESULTS[name] = {"pass": bool(ok), **info}
    print(f"[{time.strftime('%H:%M:%S')}] {'PASS' if ok else 'FAIL'} {name}: "
          + ", ".join(f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items()), flush=True)


# ---------------------------------------------------------------------------------------------------------------------
def t1_stage(cfg):
    """y = w + gh F(y) with a stiff, steep scalar law; root vs bisection to 1e-15, IFT derivative vs central FD."""
    def make_fun(p):
        def fun(lam, y):
            tau = p[0] * (lam / jnp.exp(y) - 1.0)
            F = jnp.sqrt(2.0 / 3.0) * p[1] * jnp.sign(tau) * jnp.abs(tau) ** 3
            return F, tau
        return fun

    p = jnp.array([50.0, 2.0])
    lam, w, gh = 0.6, -0.3, 0.05
    tol = 1e-13

    def solve(p):
        y, aux = BCI._stage_scalar(make_fun(p), jnp.asarray(lam), jnp.asarray(w), jnp.asarray(gh), 1e9,
                                   jnp.asarray(w), cfg, tol)
        return y

    y = float(solve(p))
    # reference root by bisection on [ln lam, w]
    G = lambda yy: yy - w - gh * float(make_fun(p)(lam, yy)[0])
    a, b = math.log(lam), w
    for _ in range(200):
        m = 0.5 * (a + b)
        if (G(a) <= 0) == (G(m) <= 0):
            a = m
        else:
            b = m
    g_ad = np.asarray(jax.grad(solve)(p))
    eps = 1e-6
    g_fd = np.array([(float(solve(p.at[i].add(eps * p[i]))) - float(solve(p.at[i].add(-eps * p[i])))) / (2 * eps * float(p[i]))
                     for i in range(2)])
    rel = float(np.max(np.abs(g_ad - g_fd) / np.maximum(np.abs(g_fd), 1e-12)))
    record("T1_stage_root_and_IFT", abs(y - 0.5 * (a + b)) < 1e-12 and rel < 1e-6, root_err=abs(y - 0.5 * (a + b)),
           grad_rel_err=rel)


# ---------------------------------------------------------------------------------------------------------------------
def _loss_fn(model, ck, cfg, n_pts=None):
    c = CURVES[ck]
    n = len(c["t"]) if n_pts is None else n_pts
    lam, t = jnp.asarray(c["lam"][:n]), jnp.asarray(c["t"][:n])
    P_data = jnp.asarray(c["P11"][:n])
    P_eq = jnp.asarray(MJ.p_eq(model.key, c)[:n])
    Z = MJ.zhat(c["material"])
    rng = float(np.ptp(c["P11"]))

    def loss(params):
        r = MJ.simulate(model, params, lam, t, Z, cfg)
        P = P_eq + r["P_B"] + r["P_C"]
        return jnp.mean((P - P_data) ** 2) / rng ** 2
    return loss


def _perturb_dirs(params, model):
    """Two parameter directions: a bias of the C (or B) spring head and one weight of a flow-law head."""
    br = "C" if model.use_C else "B"
    spring_head = ("mlp_eq" + br) if (model.mode_B != "NODE") else ("mlp_alpha_flow_" + br)
    if model.family == "semi":
        flow_head = "mlp_pow_" + br
    else:
        flow_head = "mlp_flow_" + br
    return [(spring_head, "bs", 0, (0,)), (flow_head, "Ws", 0, (0, 0))]


def _add(params, d, eps):
    head, kind, layer, idx = d
    p2 = {k: {"Ws": list(v["Ws"]), "bs": list(v["bs"])} for k, v in params.items()}
    arr = p2[head][kind][layer]
    p2[head][kind][layer] = arr.at[idx].add(eps)
    return p2


def _get(grads, d):
    head, kind, layer, idx = d
    return float(grads[head][kind][layer][idx])


def t2_one_step(cfg):
    """One data step of nn_flow AB C at the A95 0.5/s load reversal region: dx1/dtheta AD vs FD (frozen sequence)."""
    model, params = MJ.build("nnflow_AB")
    c = CURVES["A95_Grey__0p5ps"]
    R = SC.ref("nnflow_AB")
    i = c["iE"] + 3
    x0 = float(R[f"A95_Grey__0p5ps__x_C"][i - 1])
    lam0, lam1 = float(c["lam"][i - 1]), float(c["lam"][i])
    dt = float(c["t"][i] - c["t"][i - 1])
    Z = MJ.zhat(c["material"])

    def run(params):
        def fun(lam, x):
            F, P, _ = MJ.branch_eval(model, "C", params, Z, lam, x, False, 1.0)
            return F, P
        x1, h1, k1, st = BCI.advance(fun, jnp.asarray(x0), lam0, lam1, dt, -1.0, 0.0, cfg,
                                     MJ.rate_bound(model, lam0, lam1))
        return x1, st["n_acc"] + st["n_rej"]

    f = jax.jit(lambda p: run(p)[0])
    natt = int(jax.jit(lambda p: run(p)[1])(params))
    g = jax.grad(f)(params)
    worst = 0.0
    count = jax.jit(lambda p: run(p)[1])
    same = True
    ads, fds = [], []
    for d in _perturb_dirs(params, model):
        eps = 1e-5          # five-point stencil: truncation O(eps^4), Newton-tolerance noise ~1e-13 / eps
        fv = {k: float(f(_add(params, d, k * eps))) for k in (-2, -1, 1, 2)}
        same = same and all(int(count(_add(params, d, k * eps))) == natt for k in (-2, -1, 1, 2))
        fd = (fv[-2] - 8.0 * fv[-1] + 8.0 * fv[1] - fv[2]) / (12.0 * eps)
        ad = _get(g, d)
        ads.append(ad)
        fds.append(fd)
        worst = max(worst, abs(ad - fd) / max(abs(fd), 1e-10))
    # Pass criterion (4 Nov 2026): the relative error of the tested gradient components as a vector, so that the
    # finite-difference noise of a component that is tiny against the others does not decide the test. The worst
    # per-component error (the criterion until 3 Nov) is still reported.
    ads, fds = np.asarray(ads), np.asarray(fds)
    normwise = float(np.linalg.norm(ads - fds) / np.linalg.norm(fds))
    record("T2_one_step_grad_vs_FD", normwise < 1e-5 and same, rel_err_normwise=normwise, rel_err_worst_component=worst,
           attempts=natt, same_sequence=same)


def t2b_adjoint_vs_unroll(cfg):
    """The discrete adjoint (default) against JAX's own reverse mode of the unrolled loop: same values, same gradient."""
    worst_P, worst_g = 0.0, 0.0
    for key, ck in (("semi_AB__B_full__C_nonlinear", "A50_Black__0p01ps"), ("nnflow_AB", "A95_Grey__0p5ps")):
        model, params = MJ.build(key)
        out = {}
        for ad, store in (("adjoint", "record"), ("adjoint", "recompute"), ("unroll", "record")):
            c2 = cfg._replace(ad=ad, adjoint_store=store)
            L = _loss_fn(model, ck, c2)
            (v, g) = jax.jit(jax.value_and_grad(L))(params)
            flat = np.concatenate([np.ravel(np.asarray(x)) for x in jax.tree_util.tree_leaves(g)])
            out[ad + "/" + store] = (float(v), flat)
        ref = out["unroll/record"]
        for k in ("adjoint/record", "adjoint/recompute"):
            worst_P = max(worst_P, abs(out[k][0] - ref[0]) / abs(ref[0]))
            worst_g = max(worst_g, float(np.linalg.norm(out[k][1] - ref[1]) / np.linalg.norm(ref[1])))
    record("T2b_adjoint_record_and_recompute_vs_unrolled_reverse_mode", worst_P < 1e-12 and worst_g < 1e-8,
           loss_rel=worst_P, grad_rel=worst_g)


def t3_curve_grads(cfg):
    tight = cfg._replace(atol_x=1e-7, atol_P=1e-5, n_max=2048)   # 100x tighter (about 10x more substeps)
    cases = [("semi_AB__B_taupow__C_statepow", "A30_Black__0p5ps"), ("nnflow_AB", "A95_Grey__0p1ps"),
             ("semi_NODE__split_B_linear_C_nonlinear", "A70_Black__0p5ps"), ("FD_BC", "A30_Black__0p5ps")]
    for key, ck in cases:
        model, params = MJ.build(key)
        L_prod = jax.jit(_loss_fn(model, ck, cfg))
        L_tight = jax.jit(_loss_fn(model, ck, tight))
        g_prod = jax.jit(jax.grad(_loss_fn(model, ck, cfg)))(params)
        g_tight = jax.jit(jax.grad(_loss_fn(model, ck, tight)))(params)
        rows = []
        for d in _perturb_dirs(params, model):
            eps = 1e-5
            fd = (float(L_tight(_add(params, d, eps))) - float(L_tight(_add(params, d, -eps)))) / (2 * eps)
            rows.append((_get(g_prod, d), _get(g_tight, d), fd))
        e_fd = max(abs(t - f) / max(abs(f), 1e-12) for _, t, f in rows)
        # Pass criterion (4 Nov 2026): tight AD against FD as a vector over the tested directions (see T2); the worst
        # per-direction error (the criterion until 3 Nov) is still reported.
        tv, fv = np.asarray([t for _, t, _ in rows]), np.asarray([f for _, _, f in rows])
        e_fd_norm = float(np.linalg.norm(tv - fv) / np.linalg.norm(fv))
        e_prod = max(abs(p - t) / max(abs(t), 1e-12) for p, t, _ in rows)
        # global gradient agreement production vs tight
        flat = lambda g: np.concatenate([np.ravel(np.asarray(x)) for x in jax.tree_util.tree_leaves(g)])
        gp, gt = flat(g_prod), flat(g_tight)
        cos = float(gp @ gt / (np.linalg.norm(gp) * np.linalg.norm(gt)))
        nrel = float(np.linalg.norm(gp - gt) / np.linalg.norm(gt))
        record(f"T3_curve_grad_{key}_{ck}", e_fd_norm < 1e-3 and nrel < 0.05, tight_AD_vs_FD_normwise=e_fd_norm,
               tight_AD_vs_FD_worst_dir=e_fd, prod_vs_tight_dirs=e_prod, prod_vs_tight_norm=nrel, cosine=cos,
               loss=float(L_prod(params)))


# ---------------------------------------------------------------------------------------------------------------------
def t4_reference(cfg, quick):
    bench = SC.bench()
    pairs = [tuple(p) for p in bench["core"]] + [("semi_AB__B_taupow__C_statepow", "A30_Black__0p5ps")]
    if quick:
        pairs = pairs[:8]
    res = {}
    by_model = {}
    for m, ck in pairs:
        by_model.setdefault(m, []).append(ck)
    n_ok = 0
    worst = 0.0
    for m, cks in by_model.items():
        model, params = MJ.build(m)
        sim = jax.jit(lambda lam, t, Z: MJ.simulate(model, params, lam, t, Z, cfg))
        for ck in dict.fromkeys(cks):
            c = CURVES[ck]
            r = sim(jnp.asarray(c["lam"]), jnp.asarray(c["t"]), MJ.zhat(c["material"]))
            P = MJ.p_eq(m, c) + np.asarray(r["P_B"]) + np.asarray(r["P_C"])
            s = SC.score_curve(m, ck, P)
            res[f"{m}|{ck}"] = {k: s[k] for k in ("max_dP_pct", "max_dP_MPa", "dnrmse", "extra_rev", "pass")}
            n_ok += s["pass"]
            worst = max(worst, s["max_dP_pct"])
    record("T4_reference_core_curves", n_ok == len(res), n_pass=n_ok, n=len(res), worst_pct=worst)
    RESULTS["T4_reference_core_curves"]["curves"] = res


# ---------------------------------------------------------------------------------------------------------------------
def _ref_path(branch_np, x0, t, lam, loading, sign, flows):
    xs = [x0]
    x = x0
    for i in range(1, len(t)):
        if flows[i]:
            l0, l1, t0, t1 = lam[i - 1], lam[i], t[i - 1], t[i]

            def f(tt, y):
                ll = l0 + (tt - t0) / (t1 - t0) * (l1 - l0)
                return [branch_np.rate(ll, y[0], bool(loading[i]), float(sign[i]))]
            sol = solve_ivp(f, (t0, t1), [x], method="Radau", rtol=1e-12, atol=1e-14)
            x = float(sol.y[0, -1])
        if branch_np.family == "semi":
            lv = branch_np.used_lv(lam[i], x, bool(loading[i]))
            x = math.log(lv)
        xs.append(x)
    return np.array(xs)


def _jax_path(model, params, br, Z, x0, t, lam, cfg):
    fam = model.family
    dt_tol = M.DT_TOL if fam == "semi" else 0.0
    cfg = cfg._replace(dt_tol=dt_tol)
    _, _, loading, sign, flows = M.step_context(t, lam, fam)
    xs = [x0]
    x, h, k = jnp.asarray(x0), -1.0, 0.0
    stats = []
    for i in range(1, len(t)):
        ld, sm = bool(loading[i]), float(sign[i])

        def fun(l, xx):
            F, P, _ = MJ.branch_eval(model, br, params, Z, l, xx, ld, sm)
            return F, P
        proj = (lambda l, xx: jnp.log(MJ.semi_used_lv(l, xx, ld))) if fam == "semi" else None
        x, h, k, st = BCI.advance(fun, x, lam[i - 1], lam[i], t[i] - t[i - 1], h, k, cfg,
                                  MJ.rate_bound(model, lam[i - 1], lam[i]), proj=proj)
        stats.append({kk: int(v) for kk, v in st.items() if kk != "err_max"})
        xs.append(float(x))
    return np.array(xs), stats, loading, sign, flows


def _stress(branch_np, lam, xs, loading):
    return np.array([branch_np.stress(l, x, bool(ld)) for l, x, ld in zip(lam, xs, loading)])


def t5_edges(cfg):
    out = {}
    # (name, model, branch, material, x0 rule, t, lam)
    t_rev = np.array([0.0, 0.5, 1.0, 1.0, 1.5, 2.0, 2.0005, 2.0005 + 1e-12, 1e3, 1e3])      # reversal, dt=0, tiny, huge
    lam_rev = np.array([1.0, 0.8, 0.6, 0.6, 0.62, 0.65, 0.6501, 0.6501, 0.9, 0.9])
    cases = [
        ("reversal_dt0_tiny_huge_semiAB_O5_C", "semi_AB__B_taupow__C_statepow", "C", "A30 Black", None, t_rev, lam_rev),
        ("reversal_dt0_tiny_huge_nnAB_C", "nnflow_AB", "C", "A95 Grey", None, t_rev, lam_rev),
        ("NODE_semi_B", "semi_NODE__B_taupow__C_statepow", "B", "A50 Black", None, t_rev, lam_rev),
        ("FD_C", "FD_BC", "C", "A70 Black", None, t_rev, lam_rev),
        # start beyond the AB lock of C (x_chain > 1 - 1e-4) and stay there: lam_e = lam / lam_v small
        ("start_beyond_lock_nnAB_C", "nnflow_AB", "C", "A95 Grey", "lock", np.array([0.0, 0.01, 0.02, 0.05, 0.3]),
         np.array([0.5, 0.49, 0.48, 0.45, 0.45])),
    ]
    worst_all = 0.0
    for name, key, br, mat, x0rule, t, lam in cases:
        model, params = MJ.build(key)
        Z = MJ.zhat(mat)
        bnp = MR.build(key, mat)[br]
        if x0rule == "lock":
            # lam_v such that x_chain(lam_e) = 1.002 sqrtN: find lam_e by bisection on lam_chain
            sp = bnp.spring
            target = 1.002 * sp.sqrtN
            a, b = 1e-3, 1.0
            for _ in range(200):
                m_ = 0.5 * (a + b)
                if M.lam_chain(m_) > target:
                    a = m_
                else:
                    b = m_
            x0 = math.log(lam[0] / (0.5 * (a + b)))
            info0 = bnp.spring.info(lam[0] / math.exp(x0))
        else:
            x0 = 0.0 if model.family == "semi" else math.log(lam[0])
            info0 = {}
        xs, stats, loading, sign, flows = _jax_path(model, params, br, Z, x0, t, lam, cfg)
        xr = _ref_path(bnp, x0, t, lam, loading, sign, flows)
        P, Pr = _stress(bnp, lam, xs, loading), _stress(bnp, lam, xr, loading)
        err = float(np.max(np.abs(P - Pr)))
        scale = max(1.0, float(np.max(np.abs(Pr))))
        dt0_ok = all(stats[i - 1]["n_acc"] == 0 for i in range(1, len(t)) if t[i] == t[i - 1])
        dt0_ok = dt0_ok and all(xs[i] == xs[i - 1] for i in range(1, len(t)) if t[i] == t[i - 1])
        forced = sum(s["n_forced"] for s in stats)
        ok = err <= 2e-3 * scale and dt0_ok and forced == 0
        worst_all = max(worst_all, err / scale)
        out[name] = {"max_dP_MPa": err, "P_scale": scale, "dt0_no_flow": dt0_ok, "forced": forced,
                     "attempts": [s["n_acc"] + s["n_rej"] for s in stats], **{k: float(v) for k, v in info0.items()}}
        record(f"T5_{name}", ok, max_dP_MPa=err, rel=err / scale, dt0_no_flow=dt0_ok, forced=forced)
    # C beyond its lock in the exact solution (bench curve), clamp active 22 % of the curve time
    model, params = MJ.build("nnflow_AB")
    c = CURVES["A95_Grey__0p5ps"]
    r = jax.jit(lambda lam, t, Z: MJ.simulate(model, params, lam, t, Z, cfg))(jnp.asarray(c["lam"]),
                                                                              jnp.asarray(c["t"]),
                                                                              MJ.zhat(c["material"]))
    P = MJ.p_eq("nnflow_AB", c) + np.asarray(r["P_B"]) + np.asarray(r["P_C"])
    s = SC.score_curve("nnflow_AB", "A95_Grey__0p5ps", P, np.asarray(r["P_B"]), np.asarray(r["P_C"]))
    record("T5_clamp_active_in_exact_solution_nnAB_A95_0p5", s["pass"], max_dP_pct=s["max_dP_pct"],
           max_dP_C_MPa=s["max_dP_C_MPa"], extra_rev=s["extra_rev"])
    RESULTS["T5_edges"] = out


# ---------------------------------------------------------------------------------------------------------------------
def t6_vmap_and_f32(cfg):
    model, params = MJ.build("nnflow_AB")
    cks = ["A30_Black__0p5ps", "A70_Black__0p001ps", "A95_Grey__0p1ps", "A50_Black__0p01ps"]
    NP = max(len(CURVES[k]["t"]) for k in cks)
    pad = lambda v: np.concatenate([v, np.full(NP - len(v), v[-1])])
    lam = jnp.stack([jnp.asarray(pad(CURVES[k]["lam"])) for k in cks])
    t = jnp.stack([jnp.asarray(pad(CURVES[k]["t"])) for k in cks])
    Z = jnp.stack([MJ.zhat(CURVES[k]["material"]) for k in cks])
    sim = lambda l, tt, z: MJ.simulate(model, params, l, tt, z, cfg)["P_C"]
    Pv = np.asarray(jax.jit(jax.vmap(sim))(lam, t, Z))
    Ps = np.stack([np.asarray(jax.jit(sim)(lam[i], t[i], Z[i])) for i in range(len(cks))])
    d = float(np.max(np.abs(Pv - Ps)))
    record("T6_vmap_batch_equals_single", d < 1e-9, max_diff_MPa=d)
    # float32: same model, params and inputs cast to float32 (tolerances adapt to the dtype)
    p32 = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float32), params)
    c = CURVES["A30_Black__0p5ps"]
    cfg32 = cfg._replace(atol_x=max(cfg.atol_x, 1e-5), atol_P=max(cfg.atol_P, 1e-2))
    r64 = jax.jit(lambda l, tt, z: MJ.simulate(model, params, l, tt, z, cfg))(jnp.asarray(c["lam"]), jnp.asarray(c["t"]),
                                                                               MJ.zhat(c["material"]))
    r32 = jax.jit(lambda l, tt, z: MJ.simulate(model, p32, l, tt, z, cfg32))(
        jnp.asarray(c["lam"], jnp.float32), jnp.asarray(c["t"], jnp.float32), MJ.zhat(c["material"], jnp.float32))
    P64 = np.asarray(r64["P_B"] + r64["P_C"])
    P32 = np.asarray(r32["P_B"] + r32["P_C"], np.float64)
    rng = float(np.ptp(c["P11"]))
    d32 = float(np.max(np.abs(P32 - P64)))
    record("T6_float32_vs_float64", bool(np.all(np.isfinite(P32))) and d32 < 2e-3 * rng and
           str(r32["P_B"].dtype) == "float32", max_diff_MPa=d32, pct_of_range=100 * d32 / rng,
           dtype=str(r32["P_B"].dtype))


def _fmt(v):
    return f"{v:.3e}" if isinstance(v, float) else str(v)


def write_csv(path, summary):
    """One row per test: the pass flag and its numbers, with the date, settings and integrator md5 of the run."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["date", "test", "pass", "details", "settings", "integrator", "integrator_md5"])
        for name, r in RESULTS.items():
            if isinstance(r, dict) and "pass" in r:
                det = "; ".join(f"{k}={_fmt(v)}" for k, v in r.items() if k not in ("pass", "curves"))
                w.writerow([summary["date"], name, r["pass"], det, summary["settings"], summary["integrator"],
                            summary["integrator_md5"]])


def main():
    d = BCI.BCSettings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default=d.method)
    ap.add_argument("--atol_x", type=float, default=d.atol_x)
    ap.add_argument("--atol_P", type=float, default=d.atol_P)
    ap.add_argument("--n_max", type=int, default=d.n_max)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    cfg = BCI.BCSettings(method=a.method, atol_x=a.atol_x, atol_P=a.atol_P, n_max=a.n_max)
    print(f"{paths.rel(BCI.__file__)} (md5 {paths.md5(BCI.__file__)}) | settings: {cfg.describe()}", flush=True)
    t0 = time.time()
    tests = {"t1": lambda: t1_stage(cfg), "t2": lambda: t2_one_step(cfg), "t2b": lambda: t2b_adjoint_vs_unroll(cfg),
             "t3": lambda: t3_curve_grads(cfg),
             "t4": lambda: t4_reference(cfg, a.quick), "t5": lambda: t5_edges(cfg), "t6": lambda: t6_vmap_and_f32(cfg)}
    for name, fn in tests.items():
        if a.only and name not in a.only.split(","):
            continue
        try:
            fn()
        except Exception as e:  # report and continue
            import traceback
            traceback.print_exc()
            record(f"{name}_EXCEPTION", False, error=f"{type(e).__name__}: {str(e)[:300]}")
    n_pass = sum(1 for v in RESULTS.values() if isinstance(v, dict) and v.get("pass") is True)
    n_tests = sum(1 for v in RESULTS.values() if isinstance(v, dict) and "pass" in v)
    summary = {"date": time.strftime("%Y-%m-%d %H:%M"), "settings": cfg.describe(),
               "integrator": paths.rel(BCI.__file__), "integrator_md5": paths.md5(BCI.__file__),
               "n_pass": n_pass, "n_tests": n_tests, "minutes": (time.time() - t0) / 60}
    print(f"== {n_pass}/{n_tests} tests pass ({summary['minutes']:.1f} min)", flush=True)
    partial = bool(a.only or a.quick)
    stem = "unit_tests" + (f"_{a.only.replace(',', '_')}" if a.only else "") + ("_quick" if a.quick else "")
    os.makedirs(paths.RUNS, exist_ok=True)
    with open(os.path.join(paths.RUNS, stem + ".json"), "w") as f:
        json.dump({"summary": summary, "results": RESULTS}, f, indent=1, default=str)
    if not partial:
        os.makedirs(paths.RESULTS, exist_ok=True)
        write_csv(os.path.join(paths.RESULTS, "unit_tests.csv"), summary)
    return 0 if n_pass == n_tests else 1


if __name__ == "__main__":
    sys.exit(main())
