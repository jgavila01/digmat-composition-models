"""Definitive test (25 Nov 2026): is the held-out error a matter of the training objective, and does B need slow memory?
Design and decision rules recorded BEFORE running in loading_scenarios/README.md, section "Definitive test: objective
and slow memory". Reduced refits of the paper's AB model (ls_models.Model), per material, compression only (four
rates); plane strain and tension held out. Checkpoints, data and project modules are only read.

Variants (parameters per material):
  S3   k_A, k_B, k_C                         standard objective (loading NRMSE^2 per curve)     control of W3
  W3   k_A, k_B, k_C                         windowed objective
  S5   + s_B, s_C (network sees tau / s)     standard objective                                  control of W5
  W5   + s_B, s_C                            windowed objective
  W5t  as W5 on toe-compensated compression curves
  W5U  W5 + unloading window (loading-unloading 1/2-1/2)                                          control of W5M
  W5M  W5U + B memory: gdot_B x ((lch_v - 1 + xi) / xi)^c
R0 (the paper's model, every factor 1) is evaluated too, and must reproduce results/newdata_metrics.csv.

Run (from anywhere):  py -3.13 -B refit_definitive.py [--workers 20] [--smoke]
Writes next to this script: fits.json, eval.json, summary.txt, run.log (progress).
"""
from __future__ import annotations

import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.dont_write_bytecode = True
LS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if LS not in sys.path:
    sys.path.insert(0, LS)

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

import ls_models as LM  # noqa: E402
import ls_newdata as ND  # noqa: E402
import predict_newdata as PN  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
MATS = ("A30 Black", "A70 Black", "A95 Grey")
UC_RATES = (0.5, 0.1, 0.01, 0.001)
HELD = (("plane_strain", 0.01, None), ("plane_strain", 0.001, None),
        ("tension", 0.01, 0), ("tension", 0.01, 45), ("tension", 0.01, 90))
WIN_EDGES = (0.02, 0.1, 0.4)              # windowed objective: [0.02, 0.1), [0.1, 0.4), [0.4, peak]
BOUND_ON = (math.log(0.2), math.log(1.5))
BOUND_OFF = (math.log(1e-3), math.log(1e3))
K_B = (math.log(0.1), math.log(10.0))
S_B = (math.log(0.25), math.log(4.0))
C_B = (-3.0, 0.0)
XI_B = (math.log(1e-3), 0.0)
LS_TOL = 1e-6
DIFF_STEP = 1e-3

# variant -> (parameter names, objective, toe)
VARIANTS = {
    "S3": (("kA", "kB", "kC"), "std", False),
    "W3": (("kA", "kB", "kC"), "win", False),
    "S5": (("kA", "kB", "kC", "sB", "sC"), "std", False),
    "W5": (("kA", "kB", "kC", "sB", "sC"), "win", False),
    "W5t": (("kA", "kB", "kC", "sB", "sC"), "win", True),
    "W5U": (("kA", "kB", "kC", "sB", "sC"), "winU", False),
    "W5M": (("kA", "kB", "kC", "sB", "sC", "c", "xi"), "winU", False),
}
CONTROL = {"W3": "S3", "W5": "S5", "W5t": "W5", "W5M": "W5U"}


def bounds_of(names):
    lo, hi = [], []
    for n in names:
        b = {"c": C_B, "xi": XI_B}.get(n, S_B if n.startswith("s") else K_B)
        lo.append(b[0])
        hi.append(b[1])
    return np.array(lo), np.array(hi)


def x_to_p(names, x):
    p = {}
    for n, v in zip(names, x):
        p[n] = float(v) if n == "c" else float(math.exp(v))
    return p


def starts_of(names):
    """The paper's model and one softer start (B and C springs at half, flow stress at 0.8)."""
    x0 = []
    for n in names:
        x0.append({"c": -0.5, "xi": math.log(0.05)}.get(n, 0.0))
    alt = []
    for n in names:
        alt.append({"kA": 0.0, "kB": math.log(0.5), "kC": math.log(0.5), "sB": math.log(0.8), "sC": math.log(0.8),
                    "c": -1.5, "xi": math.log(0.01)}[n])
    return [("paper", x0), ("soft", alt)]


# ---- data records -----------------------------------------------------------------------------------------------------
def toe_delta(eps, s, L):
    """Zero-stress intercept of the tangent at the steepest slope below eps 0.1 (0.01-wide linear fits), in [0, 0.02]."""
    e, y = eps[L], s[L]
    o = np.argsort(e)
    e, y = e[o], y[o]
    m = e < 0.1
    e, y = e[m], y[m]
    best_slope, best = -np.inf, None
    for i in range(e.size):
        j = int(np.searchsorted(e, e[i] + 0.01))
        if j - i < 5 or j > e.size:
            continue
        pf = np.polyfit(e[i:j], y[i:j], 1)
        if pf[0] > best_slope:
            best_slope, best = pf[0], pf
    if best is None or best_slope <= 0:
        return 0.0
    return float(min(max(-best[1] / best[0], 0.0), 0.02))


def _windows(eps, iL, s):
    out = []
    edges = list(WIN_EDGES) + [np.inf]
    for a, b in zip(edges[:-1], edges[1:]):
        idx = iL[(eps[iL] >= a) & (eps[iL] < b)]
        if idx.size >= 5:
            rng = float(s[idx].max() - s[idx].min())
            if rng > 0:
                out.append((idx, rng))
    return out


def uc_record(mat, rate, toe=False):
    d = ND.training_uc(mat, rate)
    lam = np.asarray(d["lam"], float)
    t = np.asarray(d["t"], float)
    s = np.asarray(d["sigma_true"], float)
    keep, br, ip = np.asarray(d["keep"], bool), np.asarray(d["branch"]), int(d["i_peak"])
    eps = -np.log(lam)
    delta = 0.0
    if toe:
        delta = toe_delta(eps, s, keep & (br == "loading"))
        if delta > 0:
            j0 = int(np.flatnonzero((np.arange(eps.size) <= ip) & (eps >= delta))[0])
            eps2 = np.maximum(eps[j0:] - delta, 0.0)
            lam, t, s = np.exp(-eps2), t[j0:] - t[j0], s[j0:]
            keep, br, ip, eps = keep[j0:], br[j0:], ip - j0, eps2
    return _finish(dict(kind="UC", mat=mat, rate=rate, lam1=lam, t=t, s=s, keep=keep, br=br, ip=ip, eps=eps,
                        sim_mode="uniaxial", sgn=-1.0, bound=BOUND_ON, delta=delta))


def held_record(mat, mode, rate, ori):
    b = ND.block(mat, mode, rate, ori)
    lam = np.asarray(b["lam1"], float)
    return _finish(dict(kind="PS" if mode == "plane_strain" else "T", mat=mat, rate=rate, ori=ori, lam1=lam,
                        t=np.asarray(b["t"], float), s=np.asarray(b["sigma_mean"], float),
                        keep=np.asarray(b["keep"], bool), br=np.asarray(b["branch"]), ip=int(b["i_peak"]),
                        eps=np.abs(np.log(lam)), sim_mode="plane_strain" if mode == "plane_strain" else "uniaxial",
                        sgn=1.0 if mode == "tension" else -1.0, bound=BOUND_OFF if mode == "tension" else BOUND_ON,
                        delta=0.0, block=b))


def _finish(r):
    iL = np.flatnonzero(r["keep"] & (r["br"] == "loading"))
    iU = np.flatnonzero(r["keep"] & (r["br"] == "unloading") & (r["s"] >= 0.0))
    r.update(iL=iL, iU=iU, rngL=float(r["s"][iL].max() - r["s"][iL].min()),
             rngU=float(r["s"][iU].max() - r["s"][iU].min()) if iU.size > 4 else float("nan"),
             wins=_windows(r["eps"], iL, r["s"]))
    return r


# ---- model with factors -----------------------------------------------------------------------------------------------
_MODEL = {}


def get_model(mat):
    if mat not in _MODEL:
        m = LM.Model(mat)
        _MODEL[mat] = (m, (float(m.A.mu), float(m.B.spring.mu), float(m.C.spring.mu)))
    return _MODEL[mat]


def make_evaluate(branch, s_scale, bb):
    """BranchBC.evaluate of ls_models with the network input tau_f / s_scale and an optional memory factor on gdot.
    With s_scale = 1 and bb = None it is the original code line by line."""
    spring, g = branch.spring, branch.g
    P_SCALE, SQ2, SQ3, TOL = LM.P_SCALE, LM.SQRT2, LM.SQRT3, LM.TAU_TOL
    G_MIN, G_MAX, softplus = LM.G_MIN, LM.G_MAX, LM.softplus

    def evaluate(lam, x):
        lv = np.exp(np.array([x[0], x[1], -x[0] - x[1]]))
        le = lam / lv
        I1e = float(le @ le)
        a = spring.alpha(I1e)
        sd = a * (le * le - I1e / 3.0)
        P11 = P_SCALE * math.tanh(((sd[0] - sd[2]) / lam[0]) / P_SCALE)
        tau = math.sqrt(0.5 * float(sd @ sd))
        if tau <= TOL:
            return P11, np.zeros(2), 0.0
        tf = min(tau, lam[0] * P_SCALE / SQ3)
        I1v = float(lv @ lv)
        gr = float(g([tf / s_scale, I1v, 0.0, 0.0])[0])
        gdot = tf * softplus(min(max(gr, G_MIN), G_MAX))
        if bb is not None:
            c, xi = bb
            lch = math.sqrt(max(I1v, 3.0) / 3.0)
            gdot *= ((lch - 1.0 + xi) / xi) ** c
        return P11, gdot * sd[:2] / (SQ2 * tau), gdot

    return evaluate


def configure(mat, p):
    m, base = get_model(mat)
    m.A.mu = base[0] * p.get("kA", 1.0)
    m.B.spring.mu = base[1] * p.get("kB", 1.0)
    m.C.spring.mu = base[2] * p.get("kC", 1.0)
    m.B.evaluate = make_evaluate(m.B, p.get("sB", 1.0), (p["c"], p["xi"]) if "c" in p else None)
    m.C.evaluate = make_evaluate(m.C, p.get("sC", 1.0), None)
    return m


def simulate(mat, p, r, full):
    m = configure(mat, p)
    n = r["lam1"].size if full else r["ip"] + 1
    saved = (LM.X_LO, LM.X_HI)
    try:
        LM.X_LO, LM.X_HI = r["bound"]
        out = LM.simulate(m, r["lam1"][:n], r["t"][:n], r["sim_mode"])
    finally:
        LM.X_LO, LM.X_HI = saved
    return r["sgn"] * out["P_total"] * r["lam1"][:n], out


# ---- objective ---------------------------------------------------------------------------------------------------------
def residuals(mat, p, recs, objective):
    parts = []
    full = objective == "winU"
    for r in recs:
        sizes = ([r["iL"].size] if objective == "std" else [w[0].size for w in r["wins"]]) + \
                ([r["iU"].size] if full and r["iU"].size > 4 else [])
        try:
            s_mod, _ = simulate(mat, p, r, full)
        except RuntimeError:
            parts += [np.full(n, 10.0 / math.sqrt(n)) for n in sizes]
            continue
        if objective == "std":
            iL = r["iL"]
            parts.append((s_mod[iL] - r["s"][iL]) / (r["rngL"] * math.sqrt(iL.size)))
        else:
            nw = len(r["wins"])
            for idx, rng in r["wins"]:
                parts.append((s_mod[idx] - r["s"][idx]) / (rng * math.sqrt(idx.size * nw)))
            if full and r["iU"].size > 4:
                iU = r["iU"]
                parts.append((s_mod[iU] - r["s"][iU]) / (r["rngU"] * math.sqrt(iU.size)))
    return np.concatenate(parts)


_RECS = {}


def fit_recs(mat, toe):
    key = (mat, toe)
    if key not in _RECS:
        _RECS[key] = [uc_record(mat, rate, toe) for rate in UC_RATES]
    return _RECS[key]


def fit_task(arg):
    mat, variant, start, x0, max_nfev = arg
    names, objective, toe = VARIANTS[variant]
    recs = fit_recs(mat, toe)
    lb, ub = bounds_of(names)
    x0 = np.clip(np.asarray(x0, float), lb + 1e-9, ub - 1e-9)
    t0 = time.perf_counter()
    try:
        res = least_squares(lambda x: residuals(mat, x_to_p(names, x), recs, objective), x0, bounds=(lb, ub),
                            method="trf", jac="2-point", diff_step=DIFF_STEP, ftol=LS_TOL, xtol=LS_TOL, gtol=LS_TOL,
                            max_nfev=max_nfev)
        out = dict(ok=True, x=res.x.tolist(), p=x_to_p(names, res.x), objective=float(2.0 * res.cost),
                   nfev=int(res.nfev), status=int(res.status), message=str(res.message),
                   active=[int(a) for a in res.active_mask])
    except Exception as e:  # noqa: BLE001
        out = dict(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc())
    out.update(material=mat, variant=variant, start=start, x0=x0.tolist(), run_s=time.perf_counter() - t0,
               delta=[r["delta"] for r in recs])
    return out


# ---- evaluation --------------------------------------------------------------------------------------------------------
def lift_off(eps, s, ip, peak):
    """Strain where the stress first falls below 1 % of the data peak on unloading (interpolated); NaN if never."""
    thr = 0.01 * peak
    seg = np.flatnonzero(s[ip:] < thr)
    if seg.size == 0:
        return float("nan")
    j = ip + int(seg[0])
    if j == ip:
        return float(eps[ip])
    return float(np.interp(thr, [s[j], s[j - 1]], [eps[j], eps[j - 1]]))


def ratio_at(eps, s_mod, s_dat, iL, e):
    ee, o = eps[iL], np.argsort(eps[iL])
    if e < ee.min() or e > ee.max():
        return float("nan")
    dm = float(np.interp(e, ee[o], s_mod[iL][o]))
    dd = float(np.interp(e, ee[o], s_dat[iL][o]))
    return dm / dd if dd > 0 else float("nan")


def eval_task(arg):
    mat, variant, p, tag = arg
    kind = tag[0]
    if kind == "UC":
        r = uc_record(mat, tag[1], False)
        d = ND.training_uc(mat, tag[1])
    else:
        r = held_record(mat, tag[0], tag[1], tag[2])
        d = r["block"]
    t0 = time.perf_counter()
    try:
        s_mod, out = simulate(mat, p, r, True)
    except RuntimeError as e:
        return dict(material=mat, variant=variant, tag=list(map(str, tag)), ok=False, error=str(e))
    met = PN.metrics(d, {"sigma": s_mod, "P11": out["P_total"]})
    peak = float(r["s"][r["ip"]])
    e0m, e0d = lift_off(r["eps"], s_mod, r["ip"], peak), lift_off(r["eps"], r["s"], r["ip"], peak)
    epk = float(r["eps"][r["ip"]])
    met.update(material=mat, variant=variant, tag=list(map(str, tag)), ok=True, run_s=time.perf_counter() - t0,
               eps0_model=e0m, eps0_data=e0d, d_eps0=(e0m - e0d) / epk if np.isfinite(e0m + e0d) else float("nan"),
               r005=ratio_at(r["eps"], s_mod, r["s"], r["iL"], 0.05), r010=ratio_at(r["eps"], s_mod, r["s"], r["iL"], 0.1),
               bound_hits=int(out["bound_hits"]))
    return met


def eval_tags():
    return [("UC", rate) for rate in UC_RATES] + [h for h in HELD]


# ---- checks -------------------------------------------------------------------------------------------------------------
def identity_check():
    """With every factor 1 the patched model must equal the original one (A95, compression 0.01 /s, full path)."""
    mat = "A95 Grey"
    r = uc_record(mat, 0.01)
    m0 = LM.Model(mat)
    saved = (LM.X_LO, LM.X_HI)
    LM.X_LO, LM.X_HI = BOUND_ON
    o0 = LM.simulate(m0, r["lam1"], r["t"], "uniaxial")
    LM.X_LO, LM.X_HI = saved
    s1, _ = simulate(mat, {}, r, True)
    s0 = -o0["P_total"] * r["lam1"]
    return float(np.max(np.abs(s1 - s0)))


def r0_check(evals):
    """R0 rows against results/newdata_metrics.csv (AB rows; plane strain and tension): max |difference| of nrmse_load."""
    path = os.path.join(LS, "results", "newdata_metrics.csv")
    rows = [row for row in csv.DictReader(line for line in open(path, encoding="utf-8") if not line.startswith("#"))]
    ref = {}
    for row in rows:
        if row["model"] != "AB" or row["set"] not in ("new", "newdata", "block", row["set"]):
            continue
        ori = row["orientation_deg"]
        key = (row["material"], row["mode"], float(row["rate_per_s"]), int(float(ori)) if ori not in ("", "nan") else None,
               row["lam_v_bound"])
        ref.setdefault(key, []).append(float(row["nrmse_load"]))
    worst, n = 0.0, 0
    for e in evals:
        if e["variant"] != "R0" or not e.get("ok") or e["tag"][0] == "UC":
            continue
        mode, rate = e["tag"][0], float(e["tag"][1])
        ori = None if e["tag"][2] == "None" else int(e["tag"][2])
        bound = "off" if mode == "tension" else "on"
        cands = [v for k, vs in ref.items() for v in vs if k[0] == e["material"] and k[1] == mode and k[2] == rate
                 and k[3] == ori and (k[4] in (bound, "") or True)]
        if cands:
            worst = max(worst, min(abs(e["nrmse_load"] - c) for c in cands))
            n += 1
    return worst, n


# ---- summary -------------------------------------------------------------------------------------------------------------
def group_means(evals, mat, variant):
    E = [e for e in evals if e["material"] == mat and e["variant"] == variant and e.get("ok")]

    def m(sel, key):
        v = [e[key] for e in E if sel(e) and np.isfinite(e[key])]
        return float(np.mean(v)) if v else float("nan")

    is_uc = lambda e: e["tag"][0] == "UC"  # noqa: E731
    is_ps = lambda e: e["tag"][0] == "plane_strain"  # noqa: E731
    is_t = lambda e: e["tag"][0] == "tension"  # noqa: E731
    g = dict(UC=m(is_uc, "nrmse_load"), UCslow=m(lambda e: is_uc(e) and float(e["tag"][1]) <= 0.01, "nrmse_load"),
             PS=m(is_ps, "nrmse_load"), T=m(is_t, "nrmse_load"),
             T90=m(lambda e: is_t(e) and e["tag"][2] == "90", "nrmse_load"),
             UCu=m(is_uc, "nrmse_unload"), PSu=m(is_ps, "nrmse_unload"), Tu=m(is_t, "nrmse_unload"),
             d0PS001=m(lambda e: is_ps(e) and float(e["tag"][1]) == 0.001, "d_eps0"),
             d0UC001=m(lambda e: is_uc(e) and float(e["tag"][1]) == 0.001, "d_eps0"),
             d0T=m(is_t, "d_eps0"), d0PS01=m(lambda e: is_ps(e) and float(e["tag"][1]) == 0.01, "d_eps0"),
             r005UC=m(lambda e: is_uc(e) and float(e["tag"][1]) in (0.01, 0.001), "r005"),
             r010UC=m(lambda e: is_uc(e) and float(e["tag"][1]) in (0.01, 0.001), "r010"),
             r005T=m(is_t, "r005"), r010T=m(is_t, "r010"), r010PS=m(is_ps, "r010"))
    return g


def write_summary(fits, evals, best, info):
    L = []
    w = L.append
    w("Definitive test (25 Nov 2026), refit_definitive.py; design and rules: loading_scenarios/README.md, "
      "\"Definitive test: objective and slow memory\"")
    w(f"Run {time.strftime('%Y-%m-%d %H:%M')}; {info}")
    w("")
    w("1. Fits (best start per material and variant)")
    for mat in MATS:
        for v in VARIANTS:
            f = best.get((mat, v))
            if f is None:
                w(f"   {mat:10s} {v:4s} NO FIT")
                continue
            ps = ", ".join(f"{k} {val:.3g}" for k, val in f["p"].items())
            w(f"   {mat:10s} {v:4s} J {f['objective']:.5f}  [{ps}]  nfev {f['nfev']} status {f['status']} "
              f"start {f['start']}  {f['run_s'] / 60:.1f} min" + (f"  toe shift {[round(x, 4) for x in f['delta']]}"
                                                                   if VARIANTS[v][2] else ""))
    w("")
    w("2. Group means (loading NRMSE in %, compression = 4 rates; held out: PS, T); zero-force strain error in % of the "
      "peak strain; model/data at eps 0.05 / 0.1")
    hdr = f"   {'':10s} {'var':4s} {'UC':>6s} {'UCslow':>6s} {'PS':>6s} {'T':>6s} {'T90':>6s} | {'UCu':>6s} {'PSu':>6s} " \
          f"{'Tu':>6s} | {'d0UC.001':>8s} {'d0PS.001':>8s} {'d0PS.01':>8s} {'d0T':>6s} | {'UC r.05':>7s} {'UC r.1':>7s} " \
          f"{'T r.05':>7s} {'T r.1':>7s} {'PS r.1':>7s}"
    w(hdr)
    G = {}
    for mat in MATS:
        for v in ("R0",) + tuple(VARIANTS):
            g = group_means(evals, mat, v)
            G[(mat, v)] = g
            w(f"   {mat:10s} {v:4s} {100 * g['UC']:6.2f} {100 * g['UCslow']:6.2f} {100 * g['PS']:6.2f} "
              f"{100 * g['T']:6.2f} {100 * g['T90']:6.2f} | {100 * g['UCu']:6.2f} {100 * g['PSu']:6.2f} "
              f"{100 * g['Tu']:6.2f} | {100 * g['d0UC001']:8.1f} {100 * g['d0PS001']:8.1f} {100 * g['d0PS01']:8.1f} "
              f"{100 * g['d0T']:6.1f} | {g['r005UC']:7.2f} {g['r010UC']:7.2f} {g['r005T']:7.2f} {g['r010T']:7.2f} "
              f"{g['r010PS']:7.2f}")
        w("")
    w("3. Decision rules (README, fixed before running)")
    ok1 = True
    for mat in ("A30 Black", "A95 Grey"):
        cand = []
        for v in ("W3", "W5"):
            gv, gc = G[(mat, v)], G[(mat, CONTROL[v])]
            cand.append((0.5 * (gv["T"] + gv["PS"]), v, gv, gc))
        _, v, gv, gc = min(cand, key=lambda c: c[0])
        dT, dP = 1 - gv["T"] / gc["T"], 1 - gv["PS"] / gc["PS"]
        dU = 100 * (gv["UC"] - gc["UC"])
        passed = dT >= 0.25 and dP >= 0.25 and dU <= 1.5
        ok1 &= passed
        w(f"   rule 1, {mat}: better = {v} vs {CONTROL[v]}: tension {100 * gc['T']:.2f} -> {100 * gv['T']:.2f} % "
          f"({100 * dT:+.0f} % fall), plane strain {100 * gc['PS']:.2f} -> {100 * gv['PS']:.2f} % ({100 * dP:+.0f} % "
          f"fall), compression {100 * gc['UC']:.2f} -> {100 * gv['UC']:.2f} % ({dU:+.2f} points): "
          f"{'PASS' if passed else 'FAIL'}")
    for mat in ("A70 Black",):
        for v in ("W3", "W5"):
            gv, gc = G[(mat, v)], G[(mat, CONTROL[v])]
            w(f"   (A70, reported) {v} vs {CONTROL[v]}: T {100 * gc['T']:.2f} -> {100 * gv['T']:.2f}, PS "
              f"{100 * gc['PS']:.2f} -> {100 * gv['PS']:.2f}, UC {100 * gc['UC']:.2f} -> {100 * gv['UC']:.2f}")
    w(f"   RULE 1 (the objective is the fix): {'HOLDS' if ok1 else 'DOES NOT HOLD'}")
    moved = []
    for mat in MATS:
        a, b = G[(mat, "W5t")], G[(mat, "W5")]
        for k in ("T", "PS"):
            if abs(a[k] - b[k]) > 0.02:
                moved.append(f"{mat} {k} {100 * b[k]:.2f} -> {100 * a[k]:.2f}")
    w(f"   RULE 2 (the toe matters): {'YES: ' + '; '.join(moved) if moved else 'NO (every held-out group within 2 points)'}")
    n3 = 0
    for mat in MATS:
        a, b = G[(mat, "W5M")], G[(mat, "W5U")]
        fall = 1 - abs(a["d0PS001"]) / abs(b["d0PS001"]) if abs(b["d0PS001"]) > 0 else float("nan")
        cost = 100 * (a["UC"] - b["UC"])
        ok = fall >= 0.30 and cost <= 1.0
        n3 += ok
        w(f"   rule 3, {mat}: |d_eps0| PS 0.001 {100 * abs(b['d0PS001']):.1f} -> {100 * abs(a['d0PS001']):.1f} % "
          f"({100 * fall:+.0f} % fall), compression {cost:+.2f} points: {'yes' if ok else 'no'}")
    w(f"   RULE 3 (B memory helps): {'HOLDS' if n3 >= 2 else 'DOES NOT HOLD'} ({n3} of 3)")
    with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    return L


def log(msg):
    with open(os.path.join(OUT, "run.log"), "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-nfev", type=int, default=40)
    args = ap.parse_args()
    t_start = time.perf_counter()
    mats = ("A95 Grey",) if args.smoke else MATS
    variants = ("S3", "W5M") if args.smoke else tuple(VARIANTS)
    max_nfev = 2 if args.smoke else args.max_nfev
    dev = identity_check()
    log(f"start; identity check (every factor 1 vs original model, A95 UC 0.01 full path): max |d sigma| = {dev:.3e} MPa")
    if dev > 1e-12:
        log("IDENTITY CHECK FAILED: stop")
        return
    for mat in mats:
        for rate in UC_RATES:
            r = uc_record(mat, rate, True)
            log(f"toe shift {mat} {rate}: {r['delta']:.4f}")
    cost = {"W5M": 0, "W5U": 1, "W5": 2, "W5t": 2, "S5": 3, "W3": 4, "S3": 4}      # longest fits first
    tasks = [(mat, v, sname, x0, max_nfev) for v in sorted(variants, key=lambda v: cost[v]) for mat in mats
             for sname, x0 in starts_of(VARIANTS[v][0])]
    fits = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fit_task, t) for t in tasks]
        for fu in as_completed(futs):
            f = fu.result()
            fits.append(f)
            log(f"fit {f['material']} {f['variant']} {f['start']}: " +
                (f"J {f['objective']:.5f} nfev {f['nfev']} {f['run_s'] / 60:.1f} min" if f["ok"] else f"ERROR {f['error']}") +
                f"  [{len(fits)}/{len(tasks)}]")
            with open(os.path.join(OUT, "fits.json"), "w", encoding="utf-8") as fh:
                json.dump(fits, fh, indent=1)
    best = {}
    for f in fits:
        if f["ok"] and ((f["material"], f["variant"]) not in best or f["objective"] < best[(f["material"], f["variant"])]["objective"]):
            best[(f["material"], f["variant"])] = f
    etasks = [(mat, "R0", {}, tag) for mat in mats for tag in eval_tags()]
    for (mat, v), f in best.items():
        etasks += [(mat, v, f["p"], tag) for tag in eval_tags()]
    evals = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for e in ex.map(eval_task, etasks):
            evals.append(e)
    with open(os.path.join(OUT, "eval.json"), "w", encoding="utf-8") as fh:
        json.dump(evals, fh, indent=1)
    worst, n = r0_check(evals)
    info = (f"identity check {dev:.1e} MPa; R0 vs results/newdata_metrics.csv: {n} held-out curves, max |d nrmse_load| "
            f"{worst:.2e}; {len(fits)} fits, {len(evals)} evaluations; wall {(time.perf_counter() - t_start) / 60:.1f} min"
            + ("; SMOKE" if args.smoke else ""))
    log("R0 check: " + info)
    if not args.smoke:
        write_summary(fits, evals, best, info)
    log("done")


if __name__ == "__main__":
    main()
