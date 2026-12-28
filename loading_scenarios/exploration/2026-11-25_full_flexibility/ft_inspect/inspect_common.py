"""Inspection of the full-flexibility refit (FT), 25 Nov 2026: shared pieces. Test only.

Models     R0 = the paper's AB model (ls_models.Model); FT-std / FT-win = the trained parameters of ../ft/ft_<mat>_<obj>.json
           (params_best) written into an ls_models.Model by ft_model.inject (the original ls_models code runs on them).
Records    refit_definitive.uc_record (training compression, no toe shift) and held_record (plane strain, tension);
           lam_v bound on in compression and plane strain, off in tension (record["bound"]), as in the FT evaluation.
Extension  the rule-3 fix (../rule3/rule3_fix.extend_record): after the last data row the unloading continues in the
           record's last nonzero true-strain step, engineering clock continued at |d lam / dt| = rate, down to stretch 1.
           When the data already end within one step of stretch 1 (compression at 0.5 /s), at most one row at stretch 1
           is added.
Simulation simulate_rec = ls_models.simulate line by line (Radau per sample interval, the same rhs, projection and bound
           clipping, rtol 1e-9, atol 1e-11), which also returns the full viscous state of B and C and, per row, the flow
           network's inputs and output (tau, tau_f, I1v, raw g, gdot) and the springs' chain-stretch ratios.
Project files, checkpoints, ../ft and ../rule3 are only read; this module writes nothing.
"""
from __future__ import annotations

import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))           # definitive/ft_inspect
DEF = os.path.dirname(HERE)                                 # definitive
FTDIR = os.path.join(DEF, "ft")
R3DIR = os.path.join(DEF, "rule3")
LS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
for _p in (LS, DEF, R3DIR, FTDIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

import ls_models as LM  # noqa: E402
import ls_newdata as ND  # noqa: E402
import predict_newdata as PN  # noqa: E402
import refit_definitive as RD  # noqa: E402
import rule3_fix as R3  # noqa: E402

MATS = ("A30 Black", "A70 Black", "A95 Grey")
SHORT = {"A30 Black": "A30", "A70 Black": "A70", "A95 Grey": "A95"}
VARIANTS = ("R0", "FT-std", "FT-win")
UC_RATES = (0.5, 0.1, 0.01, 0.001)
CURVES = tuple(("UC", r, None) for r in UC_RATES) + (("plane_strain", 0.01, None), ("plane_strain", 0.001, None),
                                                      ("tension", 0.01, 0), ("tension", 0.01, 45), ("tension", 0.01, 90))
THR = 0.01


def label(curve):
    mode, rate, ori = curve
    if mode == "UC":
        return f"UC {rate:g}"
    if mode == "plane_strain":
        return f"PS {rate:g}"
    return f"T {ori}"


# ---- models ------------------------------------------------------------------------------------------------------------
_PAR = {}


def ft_json(mat, variant):
    obj = {"FT-std": "std", "FT-win": "win"}[variant]
    key = (mat, obj)
    if key not in _PAR:
        with open(os.path.join(FTDIR, f"ft_{SHORT[mat]}_{obj}.json"), encoding="utf-8") as fh:
            d = json.load(fh)
        _PAR[key] = dict(params_best=d["params_best"], evals=d["evals"], physical=d["params_best"]["physical"])
    return _PAR[key]


def get_model(mat, variant):
    """A fresh ls_models.Model with the variant's parameters."""
    m = LM.Model(mat)
    if variant == "R0":
        return m
    import ft_model as FM          # imports jax (x64); only needed for the FT variants
    return FM.inject(m, FM.params_from_json(ft_json(mat, variant)["params_best"]))


# ---- records -----------------------------------------------------------------------------------------------------------
def record(mat, curve):
    mode, rate, ori = curve
    if mode == "UC":
        return RD.uc_record(mat, rate, False)
    return RD.held_record(mat, mode, rate, ori)


def data_of(mat, curve, r):
    return ND.training_uc(mat, curve[1]) if curve[0] == "UC" else r["block"]


def extend(r):
    """rule3_fix.extend_record; when the data end within one step of stretch 1, one row at stretch 1 (or none)."""
    try:
        return R3.extend_record(r, 1)
    except ValueError:
        lam, t, eps = (np.asarray(r[k], float) for k in ("lam1", "t", "eps"))
        n0 = lam.size
        if eps[-1] > 1e-9:
            lam_x = np.array([1.0])
            t_x = t[-1] + np.abs(lam_x - lam[-1]) / float(r["rate"])
            r2 = dict(r, lam1=np.r_[lam, lam_x], t=np.r_[t, t_x], eps=np.r_[eps, 0.0])
        else:
            r2 = dict(r)
        return r2, dict(n0=n0, n_ext=int(r2["lam1"].size - n0), step=float("nan"), eps_end=float(eps[-1]),
                        t_end_data=float(t[-1]), t_end_ext=float(r2["t"][-1]), conv_err=0.0)


# ---- flow network quantities ---------------------------------------------------------------------------------------------
def softplus_v(x):
    return np.logaddexp(np.asarray(x, float), 0.0)


def gdot_grid(branch, tau, I1v):
    """gdot of a branch's network on arrays tau_f, I1v (same shape): tau_f softplus(clip(g([tau_f, I1v, 0, 0])));
    returns (gdot, raw g)."""
    tau, I1v = np.broadcast_arrays(np.asarray(tau, float), np.asarray(I1v, float))
    v = np.stack([tau.ravel(), I1v.ravel(), np.zeros(tau.size), np.zeros(tau.size)], axis=1)
    gr = branch.g(v)[:, 0].reshape(tau.shape)
    return tau * softplus_v(np.clip(gr, LM.G_MIN, LM.G_MAX)), gr


def flow_info(branch, lam, x):
    """The quantities BranchBC.evaluate computes, at total stretches lam and state x = (ln lam_v1, ln lam_v2)."""
    lv = np.exp(np.array([x[0], x[1], -x[0] - x[1]]))
    le = lam / lv
    I1e = float(le @ le)
    lc = math.sqrt(I1e / 3.0)
    xc_raw = lc / branch.spring.sqrtN
    a = branch.spring.alpha(I1e)
    s = a * (le * le - I1e / 3.0)
    tau = math.sqrt(0.5 * float(s @ s))
    cap = lam[0] * LM.P_SCALE / LM.SQRT3
    tf = min(tau, cap)
    I1v = float(lv @ lv)
    gr = float(branch.g([tf, I1v, 0.0, 0.0])[0])
    gdot = tf * LM.softplus(min(max(gr, LM.G_MIN), LM.G_MAX)) if tau > LM.TAU_TOL else 0.0
    rate1 = gdot * s[0] / (LM.SQRT2 * tau) if tau > LM.TAU_TOL else 0.0
    return dict(tau=tau, tf=tf, I1v=I1v, gr=gr, gdot=gdot, rate1=rate1, xchain=xc_raw, clamped=xc_raw >= LM.XCHAIN_MAX,
                cap=tau > cap, ds13=float(s[0] - s[2]), le1=float(le[0]), alpha=a)


FLOW_KEYS = ("tau", "tf", "I1v", "gr", "gdot", "rate1", "xchain", "clamped", "cap", "ds13", "le1", "alpha")


# ---- recording copy of ls_models.simulate --------------------------------------------------------------------------------
def simulate_rec(model, lam1, t, mode, bound, rtol=1e-9, atol=1e-11):
    """ls_models.simulate (no biaxial) with the lam_v bound passed explicitly; also returns the full state per row and
    the flow quantities of B and C per row."""
    lo, hi = bound
    lam1, t = np.asarray(lam1, float), np.asarray(t, float)
    lam2 = np.full_like(lam1, np.nan)
    n = len(lam1)
    x0 = np.log(LM.stretches(lam1[0], mode, lam2[0])[:2])
    xb, xc = x0.copy(), x0.copy()
    XB, XC = np.zeros((n, 2)), np.zeros((n, 2))
    out = {k: np.zeros(n) for k in ("P_A", "P_B", "P_C", "P22_A", "P22_B", "P22_C")}
    bound_hits = 0

    def proj(x, r):
        if (x[0] >= hi and r[0] > 0.0) or (x[0] <= lo and r[0] < 0.0):
            r = r.copy()
            r[0] = 0.0
        return r

    for i in range(n):
        if i > 0 and t[i] > t[i - 1]:
            ta, tb, la, lb, ma, mb = t[i - 1], t[i], lam1[i - 1], lam1[i], lam2[i - 1], lam2[i]

            def rhs(tt, X):
                f = (tt - ta) / (tb - ta)
                L = LM.stretches(la + f * (lb - la), mode, ma + f * (mb - ma))
                return np.concatenate([proj(X[:2], model.B.evaluate(L, X[:2])[1]),
                                       proj(X[2:], model.C.evaluate(L, X[2:])[1])])

            sol = solve_ivp(rhs, (ta, tb), np.concatenate([xb, xc]), method="Radau", rtol=rtol, atol=atol)
            if not sol.success:
                raise RuntimeError(f"Radau failed at sample {i}: {sol.message}")
            xb, xc = sol.y[:2, -1].copy(), sol.y[2:, -1].copy()
            for x in (xb, xc):
                if x[0] >= hi - 1e-9 or x[0] <= lo + 1e-9:
                    bound_hits += 1
                    x[0] = min(max(x[0], lo), hi)
        XB[i], XC[i] = xb, xc
        L = LM.stretches(lam1[i], mode, lam2[i])
        out["P_A"][i] = model.A.P11(L)
        out["P_B"][i] = model.B.evaluate(L, xb)[0]
        out["P_C"][i] = model.C.evaluate(L, xc)[0]
        out["P22_A"][i], out["P22_B"][i], out["P22_C"][i] = model.A.P22(L), model.B.P22(L, xb), model.C.P22(L, xc)
    out["P_total"] = out["P_A"] + out["P_B"] + out["P_C"]
    out["P22_total"] = out["P22_A"] + out["P22_B"] + out["P22_C"]
    out["bound_hits"] = bound_hits
    out["xB"], out["xC"] = XB, XC
    out["lamv1_B"], out["lamv1_C"] = np.exp(XB[:, 0]), np.exp(XC[:, 0])
    for br, X in (("B", XB), ("C", XC)):
        branch = getattr(model, br)
        rows = [flow_info(branch, LM.stretches(lam1[i], mode, lam2[i]), X[i]) for i in range(n)]
        for k in FLOW_KEYS:
            out[f"{k}_{br}"] = np.array([rw[k] for rw in rows], dtype=float)
    return out


# ---- one run: extended path, metrics, zero-force strain ---------------------------------------------------------------
def run_curve(mat, variant, curve, keep_paths=True):
    r = record(mat, curve)
    r2, info = extend(r)
    model = get_model(mat, variant)
    out = simulate_rec(model, r2["lam1"], r2["t"], r["sim_mode"], r["bound"])
    lam = r2["lam1"]
    sg = r["sgn"]
    s_mod = sg * out["P_total"] * lam
    n0, ip = info["n0"], int(r["ip"])
    d = data_of(mat, curve, r)
    met = PN.metrics(d, {"sigma": s_mod[:n0], "P11": out["P_total"][:n0]})
    peak, eps_pk = float(r["s"][ip]), float(r["eps"][ip])
    e0d = RD.lift_off(r["eps"], r["s"], ip, peak)
    e0m_raw = RD.lift_off(r2["eps"], s_mod, ip, peak)
    below = np.flatnonzero(s_mod[ip:] < THR * peak)
    j_cross = ip + int(below[0]) if below.size else -1
    censored = not np.isfinite(e0m_raw)
    e0m = float(r2["eps"][-1]) if censored else e0m_raw
    where = "censored" if censored else ("extension" if j_cross >= n0 else "data")
    d_eps0 = (e0m - e0d) / eps_pk if np.isfinite(e0d) else float("nan")
    s_left = R3.value_at_strain(r2["eps"], s_mod, ip, e0d) if np.isfinite(e0d) else float("nan")
    e0m_def = RD.lift_off(r["eps"], s_mod[:n0], ip, peak)
    # unloading errors: the metric (rows with model stress >= 0, predict_newdata.metrics) and like-for-like versions
    keep, br = np.asarray(d["keep"], bool), np.asarray(d["branch"])
    s_dat = np.asarray(r["s"], float)
    L = keep & (br == "loading")
    U = keep & (br == "unloading")
    rngL = float(np.max(s_dat[L]) - np.min(s_dat[L]))
    Ud = U & (s_dat >= 0.0)
    sm = s_mod[:n0]
    unl_all = float(np.sqrt(np.mean((sm[Ud] - s_dat[Ud]) ** 2)) / rngL) if Ud.any() else float("nan")
    Uu = U & (sm >= 0.0)
    unl_metric_rows = int(Uu.sum())
    res = dict(material=mat, variant=variant, curve=label(curve), mode=curve[0], rate=curve[1], orientation=curve[2],
               n0=n0, ip=ip, n_ext=info["n_ext"], step=info["step"], eps_end=info["eps_end"], peak=peak, eps_pk=eps_pk,
               eps0_data=e0d, eps0_model=e0m, eps0_model_raw=e0m_raw, where=where, j_cross=j_cross, d_eps0=d_eps0,
               d_eps0_pct=100.0 * d_eps0, s_left=s_left, s_left_pct=100.0 * s_left / peak if np.isfinite(s_left) else
               float("nan"), eps0_model_definitive=e0m_def,
               s_last_data_row_pct=100.0 * float(s_mod[n0 - 1]) / peak, s_stretch1_pct=100.0 * float(s_mod[-1]) / peak,
               nrmse_load=met["nrmse_load"], nrmse_unload=met["nrmse_unload"], n_unload_used=met["n_unload_used"],
               n_unload_rows=int(U.sum()), n_unload_data_pos=int(Ud.sum()), nrmse_unload_all=unl_all,
               unl_metric_rows=unl_metric_rows, sigma_end_model=met["sigma_end_model"], eps_zero_model=met["eps_zero_model"],
               bound_hits=int(out["bound_hits"]), bound=list(r["bound"]), sgn=sg, rngL=rngL)
    if keep_paths:
        res["path"] = dict(eps=np.asarray(r2["eps"], float), lam1=lam, t=np.asarray(r2["t"], float),
                           s_data=np.r_[s_dat, np.full(lam.size - n0, np.nan)], keep=np.r_[keep, np.zeros(lam.size - n0, bool)],
                           branch=np.r_[br, np.array(["extension"] * (lam.size - n0))], s_model=s_mod,
                           sA=sg * out["P_A"] * lam, sB=sg * out["P_B"] * lam, sC=sg * out["P_C"] * lam,
                           xB=out["xB"], xC=out["xC"],
                           **{f"{k}_{b}": out[f"{k}_{b}"] for k in FLOW_KEYS for b in "BC"})
        if curve[0] != "UC":
            res["path"]["s_min"] = np.r_[np.asarray(r["block"]["sigma_min"], float), np.full(lam.size - n0, np.nan)]
            res["path"]["s_max"] = np.r_[np.asarray(r["block"]["sigma_max"], float), np.full(lam.size - n0, np.nan)]
    return res


def identity_check(mat, variant, curve):
    """simulate_rec against ls_models.simulate on the data rows (bound as in the record): max |d P_total| [MPa]."""
    r = record(mat, curve)
    m1, m2 = get_model(mat, variant), get_model(mat, variant)
    a = simulate_rec(m1, r["lam1"], r["t"], r["sim_mode"], r["bound"])
    saved = (LM.X_LO, LM.X_HI)
    try:
        LM.X_LO, LM.X_HI = r["bound"]
        b = LM.simulate(m2, r["lam1"], r["t"], r["sim_mode"])
    finally:
        LM.X_LO, LM.X_HI = saved
    return float(np.max(np.abs(a["P_total"] - b["P_total"]))), float(np.max(np.abs(a["lamv1_B"] - b["lamv1_B"]))), \
        float(np.max(np.abs(a["lamv1_C"] - b["lamv1_C"])))
