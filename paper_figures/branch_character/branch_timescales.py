"""Characteristic times of the nonequilibrium branches B and C of the published visco model, per composition.

Question: is one of B, C a fast branch and the other a slow one, or rather one LINEAR branch and one SWITCH-LIKE
branch (almost no flow below a stress level, fast flow above it)? Read-only: checkpoints and stored references are
only read; nothing is trained or refitted. NumPy/SciPy, no JAX.

Run (from any folder; about 100 s with 6 worker processes, most of it the A60 0.001 /s cycle):
    py -3.13 paper_figures/branch_character/branch_timescales.py [--workers N] [--no-ab] [--no-semi] [--no-a60]
                                                                 [--comps "A70 Black" ...] [--out DIR]

Models
  NODE       the published model: B, C from visco/nn_flow/saved/BB3_3branch_NODE_legacyseq_Aseries__PonlyMasked6D.pkl
             (NODE springs, positive-MLP flow), branch A from eq_AB_Aseries.pkl (Arruda-Boyce spring, mu_A and N_A
             from an MLP of the standardized P); loading_scenarios/ls_node.ModelNODE.
             A60 Black (held out of training) is evaluated like any composition: every branch at its P = 86.8
             (ls_models.p_of), ls_node.ModelNODE("A60 Black"); its tests follow the paper (ls_node check 3,
             nn_flow.ipynb cells 54 and 58). 27 Dec 2026: the former A60 branch A (energy mixture 0.5 A50 + 0.5 A70)
             is removed.
  AB         the same flow law with Arruda-Boyce springs (ls_models.Model): comparison, training compositions only.
  semi_NODE, semi_AB
             semi-closed Option 2 (split_B_linear_C_nonlinear; B linear, C power law), NODE or AB springs. Parameters
             from visco/semiclosed_flow/saved through the certificate replica visco/certificate/model_ref.py (models.py);
             branch states on the training curves from the certified references visco/certificate/refs/semi_*.npz
             (Radau, rtol 1e-12). Nothing is integrated for them here. P_A and P_total (and so the stress shares) come
             from the same references (27 Dec 2026: flagged when they are older than the branch-A checkpoint).

Tests
  Training compositions: the training curves themselves (data time and stretch of
  data_visco/training/UC_visco_ALL_AgVe_MULTI_physical_time.npz): loading at |d lam/dt| = rate to lam_min = 0.30-0.35,
  then unloading until the measured force is zero (the unloading stops at lam = 0.49-1.0).
  A60: 1 -> lam_min -> 1 at |d lam/dt| = rate, lam_min = the deepest specimen of A60black.xlsx at that rate, on the
  paper's grid (ls_node._a60_cycle). Check: the A60 NRMSE per rate against visco/nn_flow/saved/A60_metrics_NODE.csv,
  the table that nn_flow.ipynb writes with the current model (flagged when the CSV is older than the branch-A
  checkpoint).
  Integration: ls_models.simulate, Radau on every sample interval, rtol 1e-9 (checked against the certified references
  of visco/certificate/refs; flagged when they are older than the branch-A checkpoint, since P_total contains A).

Definitions (uniaxial; X = B or C; compression negative)
  tau_X      driving stress of the flow law = sqrt(s:s/2) = |sigma_X|/sqrt3, sigma_X = alpha_X(I1e)(lam_e^2 - 1/lam_e)
             (the same quantity as tau_eff of the semi-closed laws); signed like sigma_X in the histories.
  gdot_X     flow rate [1/s] (NN flow: tau_f softplus(clip(g([tau_f, I1v, 0, 0, Z]), -13.8, 6))); d ln lam_v/dt =
             sqrt(2/3) gdot sign(sigma_X).
  I1v_X      internal state of the NN flow: I1 of the viscous stretch, lam_v^2 + 2/lam_v (3 at rest). The semi-closed
             laws use u = |sqrt(I1v/3) - 1| instead.
  m_X        local stress exponent d ln gdot / d ln tau at fixed internal state (central difference, step 1e-3 in
             ln tau). 1 = linear (Newtonian); >> 1 = switch-like.
  mu_X       small-strain shear modulus of the spring, alpha_X(I1e = 3) [MPa] (NODE: 2 c + 1e-6).
  mu_tan,X   tangent shear modulus at the current elastic stretch, (d tau_signed / d ln lam_e)/sqrt3 (= mu_X at
             lam_e = 1).
  t_X        effective Maxwell time (tau/gdot)/mu_X [s] (small-strain modulus).
  t_tan,X    (tau/gdot)/mu_tan,X: the same with the tangent modulus. At fixed total stretch d tau/dt = -sqrt2 mu_tan
             gdot, so the local relaxation time of the branch stress is t_loc = t_tan/sqrt2.
  De_X       t_X x rate (nominal |d lam/dt|); De_tan,X = t_tan,X x rate.
  flowfrac_X (d ln lam_v/dt)/(d ln lam/dt): the share of the imposed deformation rate taken by viscous flow
             (1 = the branch flows with the deformation, a dashpot; 0 = it deforms elastically).
  t_flip_X   time from the turning point until the branch stress changes sign.
  loading window: samples from the start to the turning point (lam_min) with |tau_X| > 10 % of its loading maximum
             and gdot > 0. Medians and ranges of m, t, De, flowfrac are taken over this window.
  t_loc_X    local relaxation time of the branch stress at fixed total stretch, tangent modulus:
             tau / (sqrt2 mu_tan,X gdot) = t_tan,X / sqrt2 [s]. The same definition for B and C. De_loc,X = t_loc,X x rate.

Plot data: branch_timescales_plotdata.npz, NumPy arrays only (np.load(path, allow_pickle=False)); all NODE
compositions are stored ('requested_compositions' in 'info_json': A30, A70, A95, the ones selected for plots).
Key patterns (also in 'info_json'):
  grid__<A30|A50|A60|A70|A85|A95>__<B|C>__<field>
             published NODE model, flow law on a log grid: tau (N_TAU nodes, columns) x I1v - 3 (N_I1V nodes, rows),
             spanning what the four tests reach (tau from half the smallest loading-window threshold to 1.25 x the
             largest |tau|; I1v - 3 from 1e-4 to 1.1 x the largest value). Fields: log10_gdot, m, t_loc (tangent
             modulus at the compression-side lam_e of that tau, i.e. loading), t_loc_tens (tension side), t_X
             (small-strain modulus), clip (network output at a clip bound: gdot = tau softplus(bound), m = 1 there),
             visits / visits_load (test samples nearest to each node, all four rates / loading windows only),
             per-tau lam_e_comp, lam_e_tens, mu_tan_comp, mu_tan_tens, and rest__* (the same at I1v = 3).
  traj__<comp>__<rate key>__<field>
             every sample of each test: t, lam, phase (0 loading, 1 unloading), it (turning index), P_data, P_A, P_B,
             P_C, P_total (nominal MPa, compression negative) and per branch <B|C>__tau_s, tau, I1v_minus_3, lam_e,
             lam_v, gdot, m, mu_tan, t_loc, t_X, clip, flowfrac.
  char__<column>
             one 'character' point per variant x composition x branch x rate: De_loc_median and m_median over the
             loading window (with p10/p90, De_X_median, t_loc_median, flowfrac_median, ...).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True                  # write no __pycache__ into loading_scenarios/ or visco/certificate/

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                          # project root (this file is in paper_figures/branch_character)
CERT = ROOT / "visco" / "certificate"
sys.path.insert(0, str(ROOT / "loading_scenarios"))

import numpy as np                              # noqa: E402

import ls_models as LM                          # noqa: E402
import ls_node as LN                            # noqa: E402

sys.path.insert(0, str(CERT))
try:
    import model_ref as MR                      # noqa: E402  certificate replica of the visco notebooks (read-only)
    import models as MD                         # noqa: E402
finally:
    sys.path.remove(str(CERT))

SQRT2, SQRT3, SQRT2_3 = math.sqrt(2.0), math.sqrt(3.0), math.sqrt(2.0 / 3.0)
RATE_KEYS = ("0p001ps", "0p01ps", "0p1ps", "0p5ps")
RATE = {"0p001ps": 1e-3, "0p01ps": 1e-2, "0p1ps": 0.1, "0p5ps": 0.5}
TRAIN = ("A30 Black", "A50 Black", "A70 Black", "A85 Grey", "A95 Grey")
A60 = "A60 Black"
P_COMP = {c: LM.p_of(c) for c in TRAIN + (A60,)}         # soft-phase percentage P (A60: held out, 86.8)
NN_VARIANTS = ("NODE", "AB")
SEMI = {"semi_NODE": "semi_NODE__split_B_linear_C_nonlinear", "semi_AB": "semi_AB__split_B_linear_C_nonlinear"}
REF_NN = {"NODE": "nnflow_NODE", "AB": "nnflow_AB"}
A60_CSV = LM.SAVED / "A60_metrics_NODE.csv"                # A60 metrics of the current model, written by nn_flow.ipynb
ACTIVE = 0.10           # loading window: |tau_X| > ACTIVE x its loading maximum
H_TAU = 1e-3            # central-difference step in ln tau (m)
H_LE = 1e-6             # central-difference step in ln lam_e (tangent modulus)
LAM_STARS = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4)
LAM_SHARE = 0.8         # second point (loading) for the stress shares, away from the locking of branch A
HIST_MAX = 600          # at most about this many rows per test in the history CSV
U_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
PLOT_COMPS = ("A30 Black", "A70 Black", "A95 Grey")     # selected for the plots (all NODE compositions are stored)
N_TAU, N_I1V, I1V_FLOOR = 121, 101, 1e-4                # plot grid: nodes in tau and in I1v - 3; lowest I1v - 3
LE_TABLE = (math.log(0.15), math.log(3.0), 6001)        # ln lam_e table for the inversion tau -> lam_e
GL48 = np.polynomial.legendre.leggauss(48)
GL96 = np.polynomial.legendre.leggauss(96)
NAN = float("nan")
LOG = []


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def older_than_eq(path):
    """True when a stored result is older than the branch-A checkpoint, i.e. it was made with a former branch A."""
    return Path(path).stat().st_mtime < LM.NEW_EQ.stat().st_mtime


def set_low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


# ---- vectorized pieces of the published branches (the same arithmetic as ls_models / ls_node) ------------------------
def softplus_vec(x):
    x = np.asarray(x, float)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def alpha_vec(spring, I1e):
    """alpha(I1e) of a B/C spring of ls_node (NODE: the 16 exponential steps, vectorized) or ls_models (AB)."""
    I1e = np.atleast_1d(np.asarray(I1e, float))
    if isinstance(spring, LN.SpringNODE):
        y = I1e - 3.0
        for _ in range(spring.n_steps):
            y = y * np.exp(spring.h * spring.f(y[:, None])[:, 0])
        return 2.0 * (y + spring.c) + LN.NODE_EPS
    return np.array([spring.alpha(float(v)) for v in I1e])


def alpha_A_vec(A, I1):
    """alpha of branch A (ls_models.BranchA, one Arruda-Boyce spring per composition, A60 included; 27 Dec 2026)."""
    return np.array([A.alpha(float(v)) for v in np.atleast_1d(I1)])


def tau_signed(spring, le):
    le = np.asarray(le, float)
    return alpha_vec(spring, le * le + 2.0 / le) * (le * le - 1.0 / le) / SQRT3


def gdot_vec(br, tau, I1v, lam1):
    """gdot [1/s] and the raw network output of a published B/C flow law (LM.BranchBC.evaluate, vectorized)."""
    tau = np.atleast_1d(np.asarray(tau, float))
    I1v = np.broadcast_to(np.asarray(I1v, float), tau.shape)
    lam1 = np.broadcast_to(np.asarray(lam1, float), tau.shape)
    tf = np.minimum(tau, lam1 * LM.P_SCALE / SQRT3)
    z = np.zeros_like(tf)
    g = br.g(np.stack([tf, I1v, z, z], axis=1))[:, 0]
    return tf * softplus_vec(np.clip(g, LM.G_MIN, LM.G_MAX)), g


def m_vec(fun, tau):
    """Local stress exponent d ln gdot / d ln tau; fun(tau array) -> gdot array."""
    tau = np.asarray(tau, float)
    gp, gm = np.asarray(fun(tau * math.exp(H_TAU)), float), np.asarray(fun(tau * math.exp(-H_TAU)), float)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.log(gp / gm) / (2.0 * H_TAU)
    return np.where((gp > 0) & (gm > 0), m, np.nan)


def energy(alpha_fun, I1, nodes):
    """psi(I1) = integral of alpha/2 dI from 3 to I1 (Gauss-Legendre); alpha = 2 dpsi/dI1."""
    if I1 <= 3.0:
        return 0.0
    xg, wg = nodes
    x = 3.0 + 0.5 * (I1 - 3.0) * (xg + 1.0)
    return float(0.5 * (I1 - 3.0) * np.sum(wg * 0.5 * alpha_fun(x)))


# ---- models -----------------------------------------------------------------------------------------------------------
def build_model(variant, comp):
    """The published model at a composition; A60 Black like the others, every branch at its P (ls_models.p_of)."""
    if variant == "NODE":
        return LN.ModelNODE(comp)
    if variant == "AB":
        return LM.Model(comp)
    raise ValueError(variant)


def semi_model(variant, comp):
    """Branches of a semi-closed checkpoint at a composition (A60: Z at P = 86.8, never evaluated on data here)."""
    key = SEMI[variant]
    if comp != A60:
        return MD.build(key, comp)
    params, _, _ = MD.load_params(key)
    spec = MD.MODELS[key]
    Z = MR.zhat_visco(P_COMP[A60])
    out = {}
    for br in ("B", "C"):
        sp = MD._spring(spec["mode_" + br], br, params, Z, "semi")
        out[br] = MR.SemiBranch(br, sp, MR.SemiFlow(spec["kinetics"], br, params, Z))
    return out


@lru_cache(maxsize=1)
def training_curves():
    return LN._training_curves()


@lru_cache(maxsize=None)
def ref_npz(key):
    with np.load(CERT / "refs" / f"{key}.npz") as d:
        return {k: d[k] for k in d.files}


# ---- per-sample branch quantities ---------------------------------------------------------------------------------
def branch_arrays_nn(br, lam, lv):
    le = lam / lv
    I1e = le * le + 2.0 / le
    a = alpha_vec(br.spring, I1e)
    sig = a * (le * le - 1.0 / le)
    tau_s = sig / SQRT3
    tau = np.abs(tau_s)
    I1v = lv * lv + 2.0 / lv
    on = tau > LM.TAU_TOL
    gd, graw = gdot_vec(br, tau, I1v, lam)
    gd = np.where(on, gd, 0.0)
    m = np.where(on, m_vec(lambda x: gdot_vec(br, x, I1v, lam)[0], tau), np.nan)
    mu_tan = (tau_signed(br.spring, le * math.exp(H_LE)) - tau_signed(br.spring, le * math.exp(-H_LE))) \
        / (2.0 * H_LE) / SQRT3
    return {"lam_v": lv, "lam_e": le, "I1e": I1e, "I1v": I1v, "alpha": a, "tau_s": tau_s, "gdot": gd, "g_raw": graw,
            "m": m, "mu_tan": mu_tan, "P11": LM.P_SCALE * np.tanh((sig / lam) / LM.P_SCALE),
            "clip": on & ((graw < LM.G_MIN) | (graw > LM.G_MAX)), "taucap": on & (tau > lam * LM.P_SCALE / SQRT3)}


def check_against_evaluate(br, lam, lv, arr, k=40):
    """Max relative difference of gdot and max |dP11| between the vectorized arrays and LM.BranchBC.evaluate."""
    idx = np.unique(np.linspace(0, len(lam) - 1, k).astype(int))
    wg = wp = 0.0
    for i in idx:
        L = LM.stretches(float(lam[i]), "uniaxial")
        x = np.array([math.log(lv[i]), -0.5 * math.log(lv[i])])
        P11, _, g = br.evaluate(L, x)
        if g > 0.0:
            wg = max(wg, abs(g - arr["gdot"][i]) / g)
        wp = max(wp, abs(P11 - arr["P11"][i]))
    return wg, wp


def job_nn(variant, comp, rate_key, lmin):
    t0 = time.time()
    model = build_model(variant, comp)
    rate = RATE[rate_key]
    if comp == A60:
        lam, t, _ = LN._a60_cycle(rate, lmin)
        P_data = np.full(len(lam), np.nan)
    else:
        t, lam, P_data = training_curves()[(comp, rate_key)]
    sim = LM.simulate(model, lam, t, "uniaxial")
    it = int(np.argmin(lam))
    rec = {"variant": variant, "composition": comp, "rate_key": rate_key, "rate": rate, "t": t, "lam": lam,
           "P_data": P_data, "P_A": sim["P_A"], "P_B": sim["P_B"], "P_C": sim["P_C"], "P_total": sim["P_total"],
           "it": it, "bound_hits": int(sim["bound_hits"])}
    chk = {}
    for b in "BC":
        br = getattr(model, b)
        lv = sim[f"lamv1_{b}"]
        arr = branch_arrays_nn(br, lam, lv)
        rec[b] = arr
        chk[f"max_dP11_vs_simulate_{b}"] = float(np.max(np.abs(arr["P11"] - sim[f"P_{b}"])))
        chk[f"max_rel_dgdot_vs_evaluate_{b}"], chk[f"max_dP11_vs_evaluate_{b}"] = check_against_evaluate(br, lam, lv, arr)
    if comp != A60:
        ref = ref_npz(REF_NN[variant])
        k = f"{comp.replace(' ', '_')}__{rate_key}"
        rng = float(np.ptp(P_data))
        chk["ref_max_dP_total"] = float(np.max(np.abs(sim["P_total"] - ref[f"{k}__P_total"])))
        chk["ref_max_dP_total_rel_range"] = chk["ref_max_dP_total"] / rng
        for b in "BC":
            chk[f"ref_max_dP_{b}"] = float(np.max(np.abs(sim[f"P_{b}"] - ref[f"{k}__P_{b}"])))
            chk[f"ref_max_dx_{b}"] = float(np.max(np.abs(np.log(sim[f"lamv1_{b}"]) - ref[f"{k}__x_{b}"])))
        chk["nrmse_vs_data"] = LM.nrmse(sim["P_total"], P_data)
    # energies at the turning point: psi_A(I1 of the total stretch), psi_B, psi_C(I1e)
    I1 = float(lam[it] ** 2 + 2.0 / lam[it])
    E = {}
    for name, nodes in (("48", GL48), ("96", GL96)):
        E[name] = {"A": energy(lambda x: alpha_A_vec(model.A, x), I1, nodes),
                   "B": energy(lambda x: alpha_vec(model.B.spring, x), float(rec["B"]["I1e"][it]), nodes),
                   "C": energy(lambda x: alpha_vec(model.C.spring, x), float(rec["C"]["I1e"][it]), nodes)}
    rec["energy_turn"] = E["96"]
    chk["energy_quadrature_rel_48_vs_96"] = max(abs(E["48"][x] - E["96"][x]) / max(abs(E["96"][x]), 1e-300)
                                              for x in "ABC")
    rec["checks"] = chk
    rec["seconds"] = time.time() - t0
    return rec


def job_semi(variant, comp, rate_key):
    t0 = time.time()
    key = SEMI[variant]
    t, lam, P_data = training_curves()[(comp, rate_key)]
    ref = ref_npz(key)
    k = f"{comp.replace(' ', '_')}__{rate_key}"
    if len(ref[f"{k}__P_total"]) != len(t):
        raise RuntimeError(f"{key} {k}: reference length differs from the data")
    mdl = semi_model(variant, comp)
    it = int(np.argmin(lam))
    rec = {"variant": variant, "composition": comp, "rate_key": rate_key, "rate": RATE[rate_key], "t": t, "lam": lam,
           "P_data": P_data, "P_A": ref[f"{k}__P_eq"], "P_B": ref[f"{k}__P_B"], "P_C": ref[f"{k}__P_C"],
           "P_total": ref[f"{k}__P_total"], "it": it}
    chk = {}
    for b in "BC":
        br = mdl[b]
        le = ref[f"{k}__diag_{b}__lam_e"]
        tau_s = ref[f"{k}__diag_{b}__tau"]
        graw = ref[f"{k}__diag_{b}__gamma_raw"]
        tau = np.abs(tau_s)
        gd = np.clip(graw, 0.0, MR.FLOW_CAP)
        lv_used = lam / le                       # lam_v after the notebook's loading floor (what the stress uses)
        I1v = lv_used * lv_used + 2.0 / lv_used
        lamc = np.sqrt(I1v / 3.0)

        def gam(tt, lamc=lamc, br=br):
            return np.clip([br.flow.gamma_raw(float(x), float(c)) for x, c in zip(tt, lamc)], 0.0, MR.FLOW_CAP)

        on = tau > MR.TAU_TOL
        g_re = np.array([br.flow.gamma_raw(float(x), float(c)) for x, c in zip(tau, lamc)])
        m = np.where(on, m_vec(gam, tau), np.nan)

        def ts(l, br=br):
            return np.array([br.spring.alpha(float(v)) * (v * v - 1.0 / v) / SQRT3 for v in l])

        mu_tan = (ts(le * math.exp(H_LE)) - ts(le * math.exp(-H_LE))) / (2.0 * H_LE) / SQRT3
        rec[b] = {"lam_v": np.exp(ref[f"{k}__x_{b}"]), "lam_e": le, "I1v": I1v, "alpha": ref[f"{k}__diag_{b}__alpha"],
                  "tau_s": tau_s, "gdot": np.where(on, gd, 0.0), "g_raw": graw, "m": m, "mu_tan": mu_tan,
                  "P11": ref[f"{k}__diag_{b}__P11"], "clip": on & (graw > MR.FLOW_CAP), "taucap": np.zeros(len(t), bool)}
        sel = on & (np.abs(graw) > 1e-300)
        chk[f"max_rel_dgamma_recomputed_{b}"] = float(np.max(np.abs(g_re[sel] - graw[sel]) / np.abs(graw[sel]))) \
            if sel.any() else 0.0
        chk[f"max_dP11_diag_vs_P_{b}"] = float(np.max(np.abs(rec[b]["P11"] - rec[f"P_{b}"])))
    rec["checks"] = chk
    rec["seconds"] = time.time() - t0
    return rec


def run_job(job):
    set_low_priority()
    kind, variant, comp, rate_key, lmin = job
    if kind == "nn":
        return job_nn(variant, comp, rate_key, lmin)
    return job_semi(variant, comp, rate_key)


# ---- summaries ------------------------------------------------------------------------------------------------------
def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"p10": NAN, "median": NAN, "p90": NAN, "min": NAN, "max": NAN, "n": 0}
    return {"p10": float(np.percentile(x, 10)), "median": float(np.median(x)), "p90": float(np.percentile(x, 90)),
            "min": float(x.min()), "max": float(x.max()), "n": int(x.size)}


def active_mask(rec, b):
    n, it = len(rec["t"]), rec["it"]
    load = np.arange(n) <= it
    tau = np.abs(rec[b]["tau_s"])
    tmax = float(np.max(tau[load]))
    return load & (tau > ACTIVE * tmax) & (rec[b]["gdot"] > 0), tmax


def flow_fraction(rec, b):
    t, lam = rec["t"], rec["lam"]
    dt = np.diff(t, prepend=np.nan)
    dl = np.diff(lam, prepend=np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        dlnlam = np.where(dt > 0, dl / dt, np.nan) / lam
        return SQRT2_3 * rec[b]["gdot"] * np.sign(rec[b]["tau_s"]) / dlnlam


def t_flip(P, t, it):
    s0 = np.sign(P[it])
    if s0 == 0:
        return NAN
    for j in range(it + 1, len(P)):
        if np.sign(P[j]) == -s0:
            f = P[j - 1] / (P[j - 1] - P[j])
            return float(t[j - 1] + f * (t[j] - t[j - 1]) - t[it])
    return NAN


def summarize_branch(rec, b, mu):
    t, lam, it, rate = rec["t"], rec["lam"], rec["it"], rec["rate"]
    d = rec[b]
    act, tmax = active_mask(rec, b)
    load = np.arange(len(t)) <= it
    tau, gd = np.abs(d["tau_s"]), d["gdot"]
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = tau / gd                           # effective viscosity [MPa s]
        tX = eta / mu
        ttan = np.where(d["mu_tan"] > 0, eta / d["mu_tan"], np.nan)
    S = flow_fraction(rec, b)
    sm, stX, stt, sS, smt = stats(d["m"][act]), stats(tX[act]), stats(ttan[act]), stats(S[act]), stats(d["mu_tan"][act])
    out = {"mu_small": mu, "mu_tan_turn": float(d["mu_tan"][it]), "mu_tan_median": smt["median"],
           "mu_tan_max": smt["max"], "eta_median": stats(eta[act])["median"], "eta_turn": float(eta[it]),
           "tau_turn": float(tau[it]), "tau_load_max": tmax, "tau_active_median": stats(tau[act])["median"],
           "gdot_turn": float(gd[it]), "gdot_active_median": stats(gd[act])["median"], "gdot_max": float(np.max(gd)),
           "I1v_turn": float(d["I1v"][it]), "I1v_max": float(np.max(d["I1v"])),
           "lam_v_turn": float(d["lam_v"][it]), "lam_e_turn": float(d["lam_e"][it]),
           "lam_e_min": float(np.min(d["lam_e"])), "lam_e_max": float(np.max(d["lam_e"])),
           "eps_e_absmax_load": float(np.max(np.abs(np.log(d["lam_e"][load])))),
           "m_p10": sm["p10"], "m_median": sm["median"], "m_p90": sm["p90"], "m_min": sm["min"], "m_max": sm["max"],
           "m_turn": float(d["m"][it]),
           "frac_m_neg": float(np.mean(d["m"][act] < 0)) if act.any() else NAN,
           "frac_m_gt3": float(np.mean(d["m"][act] > 3)) if act.any() else NAN,
           "frac_clip": float(np.mean(d["clip"][act])) if act.any() else NAN,
           "frac_taucap": float(np.mean(d["taucap"][act])) if act.any() else NAN,
           "tX_median": stX["median"], "tX_p10": stX["p10"], "tX_p90": stX["p90"], "tX_min": stX["min"],
           "tX_max": stX["max"], "tX_turn": float(tX[it]),
           "ttan_median": stt["median"], "ttan_p10": stt["p10"], "ttan_p90": stt["p90"], "ttan_min": stt["min"],
           "ttan_max": stt["max"], "ttan_turn": float(ttan[it]), "tloc_median": stt["median"] / SQRT2,
           "flowfrac_median": sS["median"], "flowfrac_p10": sS["p10"], "flowfrac_turn": float(S[it]),
           "t_flip": t_flip(rec[f"P_{b}"], t, it), "P_end": float(rec[f"P_{b}"][-1]), "n_active": int(act.sum())}
    for k in ("median", "min", "max", "turn"):
        out[f"De_{k}"] = out[f"tX_{k}"] * rate
        out[f"Detan_{k}"] = out[f"ttan_{k}"] * rate
    return out


def summarize_test(rec, mu):
    t, lam, it = rec["t"], rec["lam"], rec["it"]
    P = {x: rec[f"P_{x}"] for x in ("A", "B", "C", "total")}
    ipk = int(np.argmax(np.abs(P["total"])))
    lamL = lam[:it + 1]
    keep = np.r_[True, np.diff(lamL) < 0]
    xs = lamL[keep][::-1]
    out = {"rate": rec["rate"], "lam_min": float(lam[it]), "t_turn": float(t[it]), "t_end": float(t[-1]),
           "lam_end": float(lam[-1]), "n_samples": int(len(t)), "true_rate_turn": rec["rate"] / float(lam[it]),
           "lam_peak": float(lam[ipk]), "i_peak_minus_turn": ipk - it,
           "P_turn": {x: float(v[it]) for x, v in P.items()},
           "share_peak": {x: float(P[x][ipk] / P["total"][ipk]) for x in "ABC"}}
    if xs[0] <= LAM_SHARE <= xs[-1]:
        Pi = {x: float(np.interp(LAM_SHARE, xs, P[x][:it + 1][keep][::-1])) for x in ("A", "B", "C", "total")}
        out["share_lam08"] = {x: Pi[x] / Pi["total"] for x in "ABC"}
        out["P_lam08"] = Pi
    if "energy_turn" in rec:
        E = rec["energy_turn"]
        out["psi_turn"] = dict(E)
        out["psi_share_neq"] = {x: E[x] / (E["B"] + E["C"]) for x in "BC"}
    for b in "BC":
        out[b] = summarize_branch(rec, b, mu[b])
    # which branch is the slow one, by each criterion
    roles = {"t_tan": "B" if out["B"]["ttan_median"] > out["C"]["ttan_median"] else "C",
             "t_X": "B" if out["B"]["tX_median"] > out["C"]["tX_median"] else "C",
             "elastic_strain": "B" if out["B"]["eps_e_absmax_load"] > out["C"]["eps_e_absmax_load"] else "C",
             "flow_fraction": "B" if out["B"]["flowfrac_median"] < out["C"]["flowfrac_median"] else "C"}
    if "psi_share_neq" in out:
        roles["stored_energy"] = "B" if out["psi_share_neq"]["B"] > 0.5 else "C"
    out["slow_branch_by"] = roles
    return out


def flow_grid(model, recs, mu):
    """gdot(tau) and m on a tau grid spanning the stresses reached, at rest and at the low / median / high internal
    state reached (5th, 50th, 95th percentile of I1v over the loading windows of the four tests, pooled)."""
    out = {}
    for b in "BC":
        br = getattr(model, b)
        tau_act, I1v_act, m_act, tau_hi, tau_lo = [], [], [], 0.0, math.inf
        for rec in recs:
            act, tmax = active_mask(rec, b)
            tau_act.append(np.abs(rec[b]["tau_s"][act]))
            I1v_act.append(rec[b]["I1v"][act])
            m_act.append(rec[b]["m"][act])
            tau_hi = max(tau_hi, float(np.max(np.abs(rec[b]["tau_s"]))))
            tau_lo = min(tau_lo, ACTIVE * tmax)
        I1v_all, m_all = np.concatenate(I1v_act), np.concatenate(m_act)
        levels = {"rest": 3.0, "low": float(np.percentile(I1v_all, 5)), "median": float(np.median(I1v_all)),
                  "high": float(np.percentile(I1v_all, 95))}
        grid = np.geomspace(0.1 * tau_lo, tau_hi, 61)
        reached = (grid >= tau_lo * (1 - 1e-12)) & (grid <= tau_hi * (1 + 1e-12))
        res = {"tau": grid, "reached": reached, "tau_lo_active": tau_lo, "tau_hi": tau_hi, "levels": levels,
               "gdot": {}, "m": {}, "phi": {}, "tX": {}, "summary": {}}
        for name, I1v in levels.items():
            g, _ = gdot_vec(br, grid, I1v, 1.0)
            m = m_vec(lambda x: gdot_vec(br, x, I1v, 1.0)[0], grid)
            with np.errstate(divide="ignore", invalid="ignore"):
                phi, tX = g / grid, grid / (g * mu[b])
            gh = gdot_vec(br, np.array([tau_hi / 10.0, tau_hi]), I1v, 1.0)[0]
            res["gdot"][name], res["m"][name], res["phi"][name], res["tX"][name] = g, m, phi, tX
            res["summary"][name] = {"I1v": I1v, "m_min_reached": float(np.nanmin(m[reached])),
                                    "m_max_reached": float(np.nanmax(m[reached])),
                                    "fluidity_contrast_top_decade": float((gh[1] / tau_hi) / (gh[0] / (tau_hi / 10.0))),
                                    "gdot_at_tau_lo": float(gdot_vec(br, tau_lo, I1v, 1.0)[0][0]),
                                    "gdot_at_tau_hi": float(gh[1]), "gdot_at_tau_hi_over_10": float(gh[0])}
        sm = stats(m_all)
        res["path_m"] = {**sm, "frac_neg": float(np.mean(m_all[np.isfinite(m_all)] < 0)),
                         "frac_gt3": float(np.mean(m_all[np.isfinite(m_all)] > 3))}
        out[b] = res
    return out


def classify(path_m, contrast_high):
    m50, m90, fneg = path_m["median"], path_m["p90"], path_m["frac_neg"]
    if m90 >= 3.0 or contrast_high >= 100.0:
        lab = "switch-like"
    elif m90 <= 2.0 and 0.7 <= m50 <= 1.5:
        lab = "near-linear"
    else:
        lab = "mildly nonlinear"
    if fneg > 0.01:
        lab += f"; non-monotonic (m < 0) on {100 * fneg:.0f} % of the loading samples"
    return lab


def across_rate(recs_by_rate, b):
    """d ln|tau_X| / d ln(rate) at fixed stretch on the loading branch, over the four rates (least squares)."""
    out = {}
    rates = np.array([RATE[rk] for rk in RATE_KEYS])
    for ls in LAM_STARS:
        taus, I1vs = [], []
        for rk in RATE_KEYS:
            rec = recs_by_rate[rk]
            it = rec["it"]
            lamL = rec["lam"][:it + 1]
            if not (lamL.min() <= ls <= lamL.max()):
                break
            keep = np.r_[True, np.diff(lamL) < 0]
            xs = lamL[keep][::-1]
            taus.append(float(np.interp(ls, xs, np.abs(rec[b]["tau_s"][:it + 1][keep][::-1]))))
            I1vs.append(float(np.interp(ls, xs, rec[b]["I1v"][:it + 1][keep][::-1])))
        if len(taus) < len(RATE_KEYS) or min(taus) <= 0:
            continue
        s, c = np.polyfit(np.log(rates), np.log(taus), 1)
        resid = np.log(taus) - (s * np.log(rates) + c)
        out[ls] = {"tau": taus, "I1v": I1vs, "dlntau_dlnrate": float(s), "n_rate": float(1.0 / s) if s > 0 else NAN,
                   "fit_rms_ln": float(np.sqrt(np.mean(resid ** 2)))}
    return out


# ---- data for the plots -------------------------------------------------------------------------------------------
def comp_tag(comp):
    return comp.split()[0]                       # "A30 Black" -> "A30"


def spring_table(spring):
    """tau_signed(lam_e) on a fine ln lam_e grid that contains lam_e = 1 exactly; and whether it is increasing."""
    x = np.union1d(np.linspace(*LE_TABLE), [0.0])
    ts = tau_signed(spring, np.exp(x))
    return x, ts, bool(np.all(np.diff(ts) > 0))


def lam_e_of_tau(spring, table, tau, side):
    """Uniaxial elastic stretch at driving stress tau [MPa]: side -1 compression (lam_e < 1), +1 tension; table
    interpolation and three Newton steps in ln lam_e. Returns lam_e (NaN outside the table) and the relative residual."""
    x, ts, _ = table
    tau = np.asarray(tau, float)
    if side < 0:
        sel = x <= 0.0
        xs, ys = x[sel][::-1], -ts[sel][::-1]
    else:
        sel = x >= 0.0
        xs, ys = x[sel], ts[sel]
    xe = np.interp(tau, ys, xs, left=np.nan, right=np.nan)
    target = side * tau
    with np.errstate(invalid="ignore"):
        for _ in range(3):
            f = tau_signed(spring, np.exp(xe)) - target
            df = (tau_signed(spring, np.exp(xe + H_LE)) - tau_signed(spring, np.exp(xe - H_LE))) / (2.0 * H_LE)
            xe = xe - f / df
        res = np.abs(tau_signed(spring, np.exp(xe)) - target) / np.maximum(tau, 1e-300)
    return np.exp(xe), res


def log_edges(g):
    lg = np.log10(g)
    d = lg[1] - lg[0]
    return np.r_[lg[0] - 0.5 * d, 0.5 * (lg[:-1] + lg[1:]), lg[-1] + 0.5 * d]


def plot_grid(model, recs_c, b):
    """Flow law of branch b on a log grid (I1v - 3 rows, tau columns) spanning what the four tests reach."""
    br = getattr(model, b)
    sp = br.spring
    mu = float(sp.alpha(3.0))
    taus, i1s, taul, i1l, tau_lo = [], [], [], [], math.inf
    for rk in RATE_KEYS:
        rec = recs_c[rk]
        d = rec[b]
        act, tmax = active_mask(rec, b)
        tau_lo = min(tau_lo, ACTIVE * tmax)
        taus.append(np.abs(d["tau_s"]))
        i1s.append(d["I1v"] - 3.0)
        taul.append(np.abs(d["tau_s"][act]))
        i1l.append(d["I1v"][act] - 3.0)
    tau_all, i1_all, tau_act, i1_act = map(np.concatenate, (taus, i1s, taul, i1l))
    tau_g = np.geomspace(0.5 * tau_lo, 1.25 * float(tau_all.max()), N_TAU)
    i1_g = np.geomspace(I1V_FLOOR, 1.1 * float(i1_all.max()), N_I1V)
    T, I = np.meshgrid(tau_g, i1_g)              # (N_I1V, N_TAU)
    tf, i1f = T.ravel(), 3.0 + I.ravel()
    g, graw = gdot_vec(br, tf, i1f, 1.0)
    m = m_vec(lambda x: gdot_vec(br, x, i1f, 1.0)[0], tf)
    G = g.reshape(T.shape)
    out = {"tau": tau_g, "I1v_minus_3": i1_g, "mu": np.array(mu), "m": m.reshape(T.shape),
           "clip": ((graw < LM.G_MIN) | (graw > LM.G_MAX)).reshape(T.shape)}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["log10_gdot"] = np.log10(G)
        out["t_X"] = T / (mu * G)
    table = spring_table(sp)
    res_max, nan_le = 0.0, {}
    for side, name in ((-1, "comp"), (1, "tens")):
        le, res = lam_e_of_tau(sp, table, tau_g, side)
        mt = (tau_signed(sp, le * math.exp(H_LE)) - tau_signed(sp, le * math.exp(-H_LE))) / (2.0 * H_LE) / SQRT3
        out[f"lam_e_{name}"], out[f"mu_tan_{name}"] = le, mt
        with np.errstate(divide="ignore", invalid="ignore"):
            out["t_loc" if name == "comp" else "t_loc_tens"] = T / (SQRT2 * mt[None, :] * G)
        res_max = max(res_max, float(np.nanmax(res)) if np.isfinite(res).any() else NAN)
        nan_le[name] = float(np.mean(~np.isfinite(le)))
    g0, graw0 = gdot_vec(br, tau_g, 3.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["rest__log10_gdot"] = np.log10(g0)
        out["rest__t_loc"] = tau_g / (SQRT2 * out["mu_tan_comp"] * g0)
        out["rest__t_X"] = tau_g / (mu * g0)
    out["rest__m"] = m_vec(lambda x: gdot_vec(br, x, 3.0, 1.0)[0], tau_g)
    out["rest__clip"] = (graw0 < LM.G_MIN) | (graw0 > LM.G_MAX)
    eI, eT = log_edges(i1_g), log_edges(tau_g)

    def visits(tau, i1):
        ok = (tau > 0) & (i1 > 0)
        return np.histogram2d(np.log10(i1[ok]), np.log10(tau[ok]), bins=[eI, eT])[0].astype(np.int32)

    out["visits"], out["visits_load"] = visits(tau_all, i1_all), visits(tau_act, i1_act)
    vis = out["visits_load"] > 0
    mv = out["m"][vis]
    out["summary"] = {
        "mu": mu, "tau_grid": [float(tau_g[0]), float(tau_g[-1])], "I1v_minus_3_grid": [float(i1_g[0]), float(i1_g[-1])],
        "tau_loading_windows": [float(tau_act.min()), float(tau_act.max())],
        "I1v_minus_3_loading_windows": [float(i1_act.min()), float(i1_act.max())],
        "samples_below_I1v_floor": int(np.sum(i1_all < I1V_FLOOR)), "samples_total": int(i1_all.size),
        "log10_gdot_visited_load": [float(np.nanmin(out["log10_gdot"][vis])), float(np.nanmax(out["log10_gdot"][vis]))],
        "m_visited_load": [float(np.nanmin(mv)), float(np.nanmedian(mv)), float(np.nanmax(mv))],
        "frac_m_neg_visited_load": float(np.mean(mv < 0)), "frac_m_gt3_visited_load": float(np.mean(mv > 3)),
        "frac_clip_grid": float(np.mean(out["clip"])), "frac_clip_visited_load": float(np.mean(out["clip"][vis])),
        "t_loc_visited_load": [float(np.nanmin(out["t_loc"][vis])), float(np.nanmedian(out["t_loc"][vis])),
                               float(np.nanmax(out["t_loc"][vis]))],
        "spring_table_increasing": table[2], "lam_e_newton_residual_max": res_max, "lam_e_nan_fraction": nan_le,
        "lam_e_comp_range": [float(np.nanmin(out["lam_e_comp"])), float(np.nanmax(out["lam_e_comp"]))],
        "mu_tan_comp_range": [float(np.nanmin(out["mu_tan_comp"])), float(np.nanmax(out["mu_tan_comp"]))]}
    return out


def traj_arrays(rec, mu):
    """Every sample of one test (published model): stretch, stresses and the state of B and C."""
    n, it = len(rec["t"]), rec["it"]
    a = {"t": rec["t"], "lam": rec["lam"], "phase": (np.arange(n) > it).astype(np.int8), "it": np.array(it),
         "P_data": rec["P_data"], "P_A": rec["P_A"], "P_B": rec["P_B"], "P_C": rec["P_C"], "P_total": rec["P_total"]}
    for b in "BC":
        d = rec[b]
        tau, g = np.abs(d["tau_s"]), d["gdot"]
        with np.errstate(divide="ignore", invalid="ignore"):
            tloc = np.where((g > 0) & (d["mu_tan"] > 0), tau / (SQRT2 * d["mu_tan"] * g), np.nan)
            tX = np.where(g > 0, tau / (mu[b] * g), np.nan)
        a.update({f"{b}__tau_s": d["tau_s"], f"{b}__tau": tau, f"{b}__I1v_minus_3": d["I1v"] - 3.0,
                  f"{b}__lam_e": d["lam_e"], f"{b}__lam_v": d["lam_v"], f"{b}__gdot": g, f"{b}__m": d["m"],
                  f"{b}__mu_tan": d["mu_tan"], f"{b}__t_loc": tloc, f"{b}__t_X": tX, f"{b}__clip": d["clip"],
                  f"{b}__flowfrac": flow_fraction(rec, b)})
    return a


CHAR_COLS = ["variant", "composition", "branch", "rate_key", "rate", "De_loc_median", "De_loc_p10", "De_loc_p90",
             "De_X_median", "m_median", "m_p10", "m_p90", "t_loc_median", "t_X_median", "tau_turn", "flowfrac_median",
             "eps_e_absmax_load", "frac_clip", "frac_m_neg", "share_peak", "n_active"]


def character_rows(R, variants):
    """One 'character' point per variant x composition x branch x rate: (median De_loc, median m) over the loading
    window, with spreads and the quantities that explain them."""
    rows = []
    for v in variants:
        for c, Rc in R[v].items():
            if "tests" not in Rc:
                continue
            for rk in RATE_KEYS:
                T = Rc["tests"][rk]
                rate = T["rate"]
                for b in "BC":
                    q = T[b]
                    rows.append({"variant": v, "composition": c, "branch": b, "rate_key": rk, "rate": rate,
                                 "De_loc_median": q["ttan_median"] / SQRT2 * rate,
                                 "De_loc_p10": q["ttan_p10"] / SQRT2 * rate, "De_loc_p90": q["ttan_p90"] / SQRT2 * rate,
                                 "De_X_median": q["De_median"], "m_median": q["m_median"], "m_p10": q["m_p10"],
                                 "m_p90": q["m_p90"], "t_loc_median": q["ttan_median"] / SQRT2,
                                 "t_X_median": q["tX_median"], "tau_turn": q["tau_turn"],
                                 "flowfrac_median": q["flowfrac_median"], "eps_e_absmax_load": q["eps_e_absmax_load"],
                                 "frac_clip": q["frac_clip"], "frac_m_neg": q["frac_m_neg"],
                                 "share_peak": T["share_peak"][b], "n_active": q["n_active"]})
    return rows


def write_plotdata(path, grids, trajs, chars, info):
    arrs = {}
    for (c, b), G in grids.items():
        for k, x in G.items():
            if k != "summary":
                arrs[f"grid__{comp_tag(c)}__{b}__{k}"] = np.asarray(x)
    for (c, rk), A in trajs.items():
        for k, x in A.items():
            arrs[f"traj__{comp_tag(c)}__{rk}__{k}"] = np.asarray(x)
    for col in CHAR_COLS:
        vals = [r[col] for r in chars]
        arrs[f"char__{col}"] = np.array(vals, dtype=str if isinstance(vals[0], str) else float)
    arrs["info_json"] = np.array(json.dumps(clean(info)))
    np.savez_compressed(path, **arrs)
    with np.load(path, allow_pickle=False) as d:   # reload check: plain arrays only
        bad = [k for k in d.files if d[k].dtype == object]
    if bad:
        raise RuntimeError(f"object arrays in {path}: {bad[:5]}")
    return len(arrs)


# ---- semi-closed parameters -------------------------------------------------------------------------------------
def semi_params(variant, comp):
    mdl = semi_model(variant, comp)
    fB, fC = mdl["B"].flow, mdl["C"].flow
    out = {"P": P_COMP[comp], "K_B": fB.C1, "K_C": fC.C2, "m_C": fC.C3,
           "unused_C2_B": fB.C2, "unused_C3_B": fB.C3, "unused_C1_C": fC.C1,
           "mu_B": mdl["B"].spring.alpha(1.0), "mu_C": mdl["C"].spring.alpha(1.0),
           "spring_B": mdl["B"].spring.params(), "spring_C": mdl["C"].spring.params(),
           "f1_B": {u: fB.fval(fB.f1, math.sqrt(u * u + 1e-12)) for u in U_GRID},
           "f2_C": {u: fC.fval(fC.f2, math.sqrt(u * u + 1e-12)) for u in U_GRID}}
    out["tX_B_u0"] = out["f1_B"][0.0] / (out["K_B"] * out["mu_B"])     # linear: stress-independent
    return out


# ---- output helpers ---------------------------------------------------------------------------------------------
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        o = float(o)
        return o if math.isfinite(o) else None
    return o


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "" if not math.isfinite(float(v)) else f"{float(v):.6g}"
    return str(v)


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in cols])


def g3(x):
    return "nan" if x is None or not math.isfinite(x) else f"{x:.3g}"


# ---- main -------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--comps", nargs="*", default=None, help="subset of compositions, e.g. 'A70 Black' 'A60 Black'")
    ap.add_argument("--no-ab", action="store_true", help="skip the AB-spring comparison")
    ap.add_argument("--no-semi", action="store_true", help="skip the semi-closed comparison")
    ap.add_argument("--no-a60", action="store_true", help="skip A60 Black")
    ap.add_argument("--out", default=str(HERE), help="output folder (default: this folder)")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_low_priority()
    T0 = time.time()
    if LM.ROOT.resolve() != ROOT.resolve():
        raise SystemExit(f"ls_models ROOT {LM.ROOT} differs from {ROOT}")
    log(f"branch_timescales.py, run {time.strftime('%Y-%m-%d %H:%M')}; root {ROOT}")
    comps = [c for c in TRAIN if a.comps is None or c in a.comps]
    with_a60 = (not a.no_a60) and (a.comps is None or A60 in a.comps)
    nn_vars = ("NODE",) if a.no_ab else NN_VARIANTS
    semi_vars = () if a.no_semi else tuple(SEMI)

    # ---- A60: the deepest specimen per rate (the paper's protocol) ---------------------------------------------
    lmin, exp = {}, None
    if with_a60:
        exp = LN._a60_experiment()
        lmin = {rk: float(min(e["lambda"][e["idx_turn"]] for e in exp.values() if np.isclose(e["rate"], RATE[rk])))
                for rk in RATE_KEYS}
        log("A60 Black: lam_min per rate (deepest specimen of A60black.xlsx): "
            + ", ".join(f"{RATE[rk]:g} /s {lmin[rk]:.4f}" for rk in RATE_KEYS))

    # ---- run the tests in parallel ------------------------------------------------------------------------------
    jobs = []
    if with_a60:
        jobs += [("nn", "NODE", A60, rk, lmin[rk]) for rk in RATE_KEYS]
    order = sorted(comps, key=lambda c: -max(len(training_curves()[(c, rk)][0]) for rk in RATE_KEYS))
    for v in nn_vars:
        jobs += [("nn", v, c, rk, None) for c in order for rk in RATE_KEYS]
    for v in semi_vars:
        jobs += [("semi", v, c, rk, None) for c in order for rk in RATE_KEYS]
    log(f"{len(jobs)} jobs on {a.workers} worker processes (below-normal priority)")
    recs = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            r = f.result()
            recs[(j[1], j[2], j[3])] = r
            log(f"   done {j[1]:9s} {j[2]:10s} {j[3]:8s} {len(r['t']):6d} samples, {r['seconds']:6.1f} s")
    log(f"all jobs done after {time.time() - T0:.0f} s")

    R = {"meta": {}, "checks": {}, "definitions": {}, "columns": {}, "NODE": {}, "AB": {}, "semi_NODE": {},
         "semi_AB": {}}
    rows_mod, rows_grid, rows_test, rows_across, rows_semi, rows_hist = [], [], [], [], [], []
    pg, trajs = {}, {}                           # plot grids and trajectories (published NODE model)

    # ---- published variants: moduli, tests, flow grid, across-rate, classification ---------------------------------
    for v in nn_vars:
        vcomps = comps + ([A60] if (with_a60 and v == "NODE") else [])
        for c in vcomps:
            model = build_model(v, c)
            mu = {b: float(getattr(model, b).spring.alpha(3.0)) for b in "BC"}
            mod = {"P": P_COMP[c], "z_P": (P_COMP[c] - LM.P_CENTER) / LM.P_SPREAD,
                   "mu_A0": float(alpha_A_vec(model.A, 3.0)[0]),
                   "A_params": {"mu": model.A.mu, "N": model.A.N},
                   "mu_B": mu["B"], "mu_C": mu["C"], "mu_C_over_mu_B": mu["C"] / mu["B"]}
            for b in "BC":
                sp = getattr(model, b).spring
                mod[f"spring_{b}"] = {"c": sp.c} if isinstance(sp, LN.SpringNODE) else {"mu": sp.mu, "N": sp.N}
                le = np.array([0.99, 0.98, 0.95, 0.9, 0.8, 1.02, 1.05])
                mod[f"alpha_{b}_along_lam_e"] = dict(zip(le.tolist(), alpha_vec(sp, le * le + 2.0 / le).tolist()))
            recs_c = {rk: recs[(v, c, rk)] for rk in RATE_KEYS}
            tests = {rk: summarize_test(recs_c[rk], mu) for rk in RATE_KEYS}
            for b in "BC":
                mod[f"mu_tan_{b}_max_reached"] = max(tests[rk][b]["mu_tan_max"] for rk in RATE_KEYS)
            grid = flow_grid(model, [recs_c[rk] for rk in RATE_KEYS], mu)
            acr = {b: across_rate(recs_c, b) for b in "BC"}
            cls = {b: classify(grid[b]["path_m"], grid[b]["summary"]["high"]["fluidity_contrast_top_decade"])
                   for b in "BC"}
            R[v][c] = {"moduli": mod, "tests": tests, "flow_grid": grid, "across_rate": acr, "classification": cls}
            if v == "NODE":                      # plot data of the published model
                R[v][c]["plot_grid_summary"] = {}
                for b in "BC":
                    pg[(c, b)] = plot_grid(model, recs_c, b)
                    R[v][c]["plot_grid_summary"][b] = pg[(c, b)]["summary"]
                for rk in RATE_KEYS:
                    trajs[(c, rk)] = traj_arrays(recs_c[rk], mu)
            rows_mod.append({"variant": v, "composition": c, "P": P_COMP[c], "mu_A0": mod["mu_A0"],
                             "mu_A_param": model.A.mu, "N_A": model.A.N, "mu_B": mu["B"], "mu_C": mu["C"],
                             "mu_C_over_mu_B": mu["C"] / mu["B"], "mu_tan_B_max_reached": mod["mu_tan_B_max_reached"],
                             "mu_tan_C_max_reached": mod["mu_tan_C_max_reached"],
                             "spring_B": json.dumps(clean(mod["spring_B"])),
                             "spring_C": json.dumps(clean(mod["spring_C"])),
                             "class_B": cls["B"], "class_C": cls["C"]})
            for b in "BC":
                gr = grid[b]
                for lev, I1v in gr["levels"].items():
                    for i, tau in enumerate(gr["tau"]):
                        rows_grid.append({"variant": v, "composition": c, "branch": b, "level": lev, "I1v": I1v,
                                          "tau": tau, "reached": bool(gr["reached"][i]), "gdot": gr["gdot"][lev][i],
                                          "phi": gr["phi"][lev][i], "m": gr["m"][lev][i], "tX": gr["tX"][lev][i]})
                for ls, q in acr[b].items():
                    rows_across.append({"variant": v, "composition": c, "branch": b, "lam": ls,
                                        **{f"tau_{rk}": q["tau"][i] for i, rk in enumerate(RATE_KEYS)},
                                        **{f"I1v_{rk}": q["I1v"][i] for i, rk in enumerate(RATE_KEYS)},
                                        "dlntau_dlnrate": q["dlntau_dlnrate"], "n_rate": q["n_rate"],
                                        "fit_rms_ln": q["fit_rms_ln"]})
            for rk in RATE_KEYS:
                rows_test += test_rows(v, c, rk, tests[rk])
            if v == "NODE":
                for rk in RATE_KEYS:
                    rows_hist += history_rows(v, c, rk, recs_c[rk], mu)

    # ---- semi-closed Option 2 ------------------------------------------------------------------------------------
    for v in semi_vars:
        for c in list(TRAIN) + [A60]:
            sp = semi_params(v, c)
            R[v][c] = {"params": sp}
            rows_semi.append({"variant": v, "composition": c, "P": sp["P"], "K_B": sp["K_B"], "K_C": sp["K_C"],
                              "m_C": sp["m_C"], "mu_B": sp["mu_B"], "mu_C": sp["mu_C"], "tX_B_u0": sp["tX_B_u0"],
                              "unused_C2_B": sp["unused_C2_B"], "unused_C3_B": sp["unused_C3_B"],
                              "unused_C1_C": sp["unused_C1_C"], "spring_B": json.dumps(clean(sp["spring_B"])),
                              "spring_C": json.dumps(clean(sp["spring_C"])),
                              **{f"f1_B_u{u:g}": sp["f1_B"][u] for u in U_GRID},
                              **{f"f2_C_u{u:g}": sp["f2_C"][u] for u in U_GRID},
                              "evaluated_on_data": c != A60})
        for c in comps:
            sp = R[v][c]["params"]
            mu = {"B": sp["mu_B"], "C": sp["mu_C"]}
            tests = {rk: summarize_test(recs[(v, c, rk)], mu) for rk in RATE_KEYS}
            R[v][c]["tests"] = tests
            for rk in RATE_KEYS:
                rows_test += test_rows(v, c, rk, tests[rk])
    R["key_numbers"] = key_numbers(R, nn_vars, semi_vars)
    chars = character_rows(R, tuple(nn_vars) + tuple(semi_vars))
    R["character_points"] = chars

    # ---- checks ---------------------------------------------------------------------------------------------------
    chk = {}
    for key, r in recs.items():
        for k, x in r["checks"].items():
            chk.setdefault(f"{key[0]}:{k}", []).append(x)
    R["checks"]["per_quantity_worst"] = {k: float(np.nanmax(np.abs(v))) for k, v in chk.items()}
    R["checks"]["lam_v_bound_hits"] = int(sum(r.get("bound_hits", 0) for r in recs.values()))
    # vectorized NODE spring against the scalar one of ls_node
    w = 0.0
    for c in comps[:1] or TRAIN[:1]:
        m = LN.ModelNODE(c)
        for b in "BC":
            sp = getattr(m, b).spring
            I1 = 3.0 + np.r_[0.0, np.geomspace(1e-6, 3.0, 40)]
            av = alpha_vec(sp, I1)
            asc = np.array([sp.alpha(float(x)) for x in I1])
            w = max(w, float(np.max(np.abs(av - asc) / asc)))
    R["checks"]["alpha_vectorized_vs_scalar_rel"] = w
    # the certified references contain branch A in P_total: made before the branch-A checkpoint, they differ there.
    # 27 Dec 2026: the semi-closed variants read P_A and P_total (so their stress shares) from their references.
    R["checks"]["cert_refs_older_than_eq_ckpt"] = {
        **{v: older_than_eq(CERT / "refs" / f"{REF_NN[v]}.npz") for v in nn_vars},
        **{v: older_than_eq(CERT / "refs" / f"{SEMI[v]}.npz") for v in semi_vars}}
    if with_a60:
        # A60 NRMSE per rate against the CSV that nn_flow.ipynb writes with the current model (rows matched by rate;
        # no stored numbers here, 27 Dec 2026)
        import pandas as pd
        res = {}
        for rk in RATE_KEYS:
            r = recs[("NODE", A60, rk)]
            s = LN._sign(r["P_total"], r["it"])
            res[RATE[rk]] = (r["lam"], s * r["P_total"], r["it"])
        mine = LN._a60_metrics(exp, res)
        stored = pd.read_csv(A60_CSV)
        rate_col = next(col for col in stored.columns if col.startswith("Rate"))
        d = {}
        for rt, nr in zip(mine["Rate [1/s]"], mine["NRMSE"]):
            row = stored[np.isclose(stored[rate_col].to_numpy(float), float(rt))]
            if len(row) != 1:
                raise RuntimeError(f"{A60_CSV.name}: {len(row)} rows at {rt:g} /s (expected one)")
            d[f"{rt:g}"] = {"NRMSE_here": float(nr), "NRMSE_stored": float(row["NRMSE"].iloc[0])}
        R["checks"]["A60_NRMSE_vs_stored_csv"] = d
        R["checks"]["A60_NRMSE_max_abs_diff"] = max(abs(x["NRMSE_here"] - x["NRMSE_stored"]) for x in d.values())
        R["checks"]["A60_csv_older_than_eq_ckpt"] = older_than_eq(A60_CSV)

    # ---- meta, definitions, columns ---------------------------------------------------------------------------------
    files = {"NODE_ckpt": LN.NEW_BC_NODE, "AB_ckpt": LM.NEW_BC, "eq_ckpt": LM.NEW_EQ,
             "semi_NODE_ckpt": MD.ckpt_path(SEMI["semi_NODE"]), "semi_AB_ckpt": MD.ckpt_path(SEMI["semi_AB"]),
             "semi_eq_ckpt": ROOT / MD.EQ_CKPT["semi"], "training_data": LN._NPZ,
             "ref_nnflow_NODE": CERT / "refs" / "nnflow_NODE.npz", "ref_nnflow_AB": CERT / "refs" / "nnflow_AB.npz",
             "ref_semi_NODE": CERT / "refs" / f"{SEMI['semi_NODE']}.npz",
             "ref_semi_AB": CERT / "refs" / f"{SEMI['semi_AB']}.npz"}
    if with_a60:
        files["A60_metrics_NODE_csv"] = A60_CSV
    R["meta"] = {"created": time.strftime("%Y-%m-%d %H:%M"), "script": "paper_figures/branch_character/branch_timescales.py",
                 "script_md5": md5(__file__), "runtime_s": None,
                 "files": {k: {"path": Path(p).resolve().relative_to(ROOT).as_posix(), "md5": md5(p)}
                           for k, p in files.items()},
                 "settings": {"ACTIVE": ACTIVE, "H_TAU": H_TAU, "H_LE": H_LE, "LAM_STARS": LAM_STARS,
                              "LAM_SHARE": LAM_SHARE, "simulate_rtol": 1e-9, "simulate_atol": 1e-11,
                              "energy_quadrature": "Gauss-Legendre 96 nodes (checked against 48)",
                              "history_decimation": f"at most about {HIST_MAX} rows per test (every k-th sample, the "
                                                    "turning point and the last sample always kept); NODE only"},
                 "compositions": comps + ([A60] if with_a60 else []), "A60_lam_min": lmin,
                 "A60_protocol": "held out of training, evaluated like any composition: every branch (A, B, C) at "
                                 "P = 86.8 (ls_models.p_of); 1 -> lam_min -> 1 at |d lam/dt| = rate on the paper's "
                                 "grid (ls_node._a60_cycle)",
                 "variants": {"NODE": "published (NODE springs, positive-MLP flow)",
                              "AB": "same flow law, Arruda-Boyce springs (comparison)",
                              "semi_NODE": "semi-closed Option 2 (B linear, C power law), NODE springs",
                              "semi_AB": "semi-closed Option 2, AB springs"}}
    R["definitions"] = {
        "tau": "driving stress sqrt(s:s/2) = |sigma_X|/sqrt3 [MPa], sigma_X = alpha_X(I1e)(lam_e^2 - 1/lam_e)",
        "gdot": "flow rate [1/s]; d ln lam_v/dt = sqrt(2/3) gdot sign(sigma_X)",
        "I1v": "I1 of the viscous stretch lam_v^2 + 2/lam_v (3 at rest); input of the NN flow",
        "m": "d ln gdot / d ln tau at fixed internal state (central difference, step 1e-3 in ln tau)",
        "mu_small": "alpha_X(I1e = 3) [MPa], small-strain shear modulus of the spring",
        "mu_tan": "(d tau_signed / d ln lam_e)/sqrt3 [MPa], tangent shear modulus at the current elastic stretch",
        "eta": "tau/gdot [MPa s], effective viscosity of the dashpot (tX = eta/mu_small, ttan = eta/mu_tan)",
        "tX": "(tau/gdot)/mu_small [s], the effective Maxwell time asked for",
        "ttan": "(tau/gdot)/mu_tan [s]; local relaxation time at fixed stretch t_loc = ttan/sqrt2",
        "De": "tX x nominal rate |d lam/dt|", "Detan": "ttan x nominal rate",
        "flowfrac": "(d ln lam_v/dt)/(d ln lam/dt), backward difference of the path",
        "t_flip": "time [s] from the turning point until the branch stress changes sign (empty: never in the test)",
        "loading_window": "samples up to the turning point with |tau| > 10 % of the loading maximum and gdot > 0",
        "share": "P11_X / P11_total (nominal stresses add up)",
        "psi": "stored energy at the turning point, integral of alpha/2 dI1 from 3 [MPa = MJ/m^3]",
        "n_rate": "1 / (d ln|tau_X| / d ln rate) at fixed stretch on the loading branch, four rates, least squares; "
                  "equals the flow-law exponent only for a branch in steady flow at the same internal state",
        "classification": "switch-like: p90 of m over the loading windows >= 3 or fluidity contrast >= 100 over the "
                          "top decade of tau at the high internal state; near-linear: p90 <= 2 and 0.7 <= median "
                          "<= 1.5; mildly nonlinear otherwise",
        "t_loc": "tau/(sqrt2 mu_tan gdot) = ttan/sqrt2 [s]: local relaxation time of the branch stress at fixed total "
                 "stretch (tangent modulus; one definition for B and C)",
        "De_loc": "t_loc x nominal rate", "De_X": "tX x nominal rate (= 'De' above)",
        "character_point": "(De_loc_median, m_median) over the loading window of one test, per variant x composition "
                           "x branch x rate",
        "plot_grid": "published NODE flow law on a log grid tau x (I1v - 3) spanning the four tests; t_loc uses the "
                     "tangent modulus at the lam_e that gives that tau in compression (loading); lam1 = 1 (the tau "
                     "cap lam1 P_SCALE/sqrt3 = 130 MPa does not bind)"}
    R["columns"] = {
        "branch_timescales_moduli.csv": "variant, composition, P, mu_A0 = alpha_A(3) (branch A small-strain shear "
                                        "modulus), mu_A_param and N_A (Arruda-Boyce parameters of A, from the MLP of "
                                        "the standardized P; A60 at its own P), mu_B, mu_C "
                                        "(small strain), mu_tan_X_max_reached (largest tangent modulus in the loading "
                                        "windows), spring parameters, class_B/C (flow-law classification)",
        "branch_timescales_flowgrid.csv": "variant, composition, branch, level (rest/low/median/high internal state), "
                                          "I1v, tau [MPa], reached (inside the range of the loading windows), gdot "
                                          "[1/s], phi = gdot/tau [1/(MPa s)], m, tX = tau/(gdot mu_small) [s]; lam1 = 1",
        "branch_timescales_tests.csv": "one row per variant x composition x rate x branch (A, B, C); A rows carry only "
                                       "stresses, shares and energy; see 'definitions'",
        "branch_timescales_across_rate.csv": "|tau_X| at fixed stretch lam on the loading branch for the four rates, "
                                             "the internal state there, d ln tau / d ln rate and n_rate",
        "branch_timescales_semiclosed.csv": "semi-closed Option 2 per composition: K_B [1/(MPa s)], K_C [1/s], m_C, "
                                            "small-strain mu_B, mu_C, tX_B_u0 = f1_B(0)/(K_B mu_B), unused heads, "
                                            "f1_B(u), f2_C(u); A60 = Z at P = 86.8 (not evaluated on data)",
        "branch_timescales_history.csv": "time histories, published NODE model: t, lam, phase, measured P (training), "
                                         "P_A, P_B, P_C, P_total (nominal, MPa), and per branch lam_v, lam_e, I1v, tau "
                                         "(signed), gdot, m, mu_tan, tX, ttan, flowfrac",
        "branch_timescales_character.csv": "one character point per variant x composition x branch x rate: median "
                                           "and p10/p90 of De_loc and m over the loading window, De_X, t_loc, t_X, "
                                           "tau at the turning point, flow fraction, largest |ln lam_e| in loading, "
                                           "share of clipped samples and of m < 0, stress share at the peak",
        "branch_timescales_plotdata.npz": "plot data; key patterns in the script docstring and in the "
                                          "array 'info_json'"}

    # ---- write ------------------------------------------------------------------------------------------------------
    R["meta"]["runtime_s"] = time.time() - T0
    first = ("meta", "key_numbers", "checks", "definitions", "columns")
    R = {**{k: R[k] for k in first}, **{k: x for k, x in R.items() if k not in first}}
    write_csv(out_dir / "branch_timescales_moduli.csv", rows_mod,
              ["variant", "composition", "P", "mu_A0", "mu_A_param", "N_A", "mu_B", "mu_C", "mu_C_over_mu_B",
               "mu_tan_B_max_reached", "mu_tan_C_max_reached", "spring_B", "spring_C", "class_B", "class_C"])
    write_csv(out_dir / "branch_timescales_flowgrid.csv", rows_grid,
              ["variant", "composition", "branch", "level", "I1v", "tau", "reached", "gdot", "phi", "m", "tX"])
    write_csv(out_dir / "branch_timescales_tests.csv", rows_test, TEST_COLS)
    write_csv(out_dir / "branch_timescales_across_rate.csv", rows_across,
              ["variant", "composition", "branch", "lam"] + [f"tau_{rk}" for rk in RATE_KEYS]
              + [f"I1v_{rk}" for rk in RATE_KEYS] + ["dlntau_dlnrate", "n_rate", "fit_rms_ln"])
    write_csv(out_dir / "branch_timescales_semiclosed.csv", rows_semi,
              ["variant", "composition", "P", "K_B", "K_C", "m_C", "mu_B", "mu_C", "tX_B_u0", "unused_C2_B",
               "unused_C3_B", "unused_C1_C", "spring_B", "spring_C"] + [f"f1_B_u{u:g}" for u in U_GRID]
              + [f"f2_C_u{u:g}" for u in U_GRID] + ["evaluated_on_data"])
    write_csv(out_dir / "branch_timescales_history.csv", rows_hist, HIST_COLS)
    write_csv(out_dir / "branch_timescales_character.csv", chars, CHAR_COLS)
    info = {"model": "published NODE (" + R["meta"]["files"]["NODE_ckpt"]["path"] + ", md5 "
                     + R["meta"]["files"]["NODE_ckpt"]["md5"] + "); A from " + R["meta"]["files"]["eq_ckpt"]["path"],
            "requested_compositions": [comp_tag(c) for c in PLOT_COMPS],
            "stored_compositions": sorted({comp_tag(c) for c, _ in pg}), "rate_keys": RATE_KEYS, "rates": RATE,
            "grid_keys": "grid__<comp>__<B|C>__<field>; fields 2D (rows I1v_minus_3, columns tau): log10_gdot, m, "
                         "t_loc, t_loc_tens, t_X, clip, visits, visits_load; 1D: tau, I1v_minus_3, lam_e_comp, "
                         "lam_e_tens, mu_tan_comp, mu_tan_tens, rest__log10_gdot, rest__m, rest__t_loc, rest__t_X, "
                         "rest__clip; 0D: mu",
            "traj_keys": "traj__<comp>__<rate key>__<field>; t [s], lam, phase (0 loading, 1 unloading), it, P_data, "
                         "P_A, P_B, P_C, P_total [MPa, nominal, compression negative]; <B|C>__tau_s (signed), tau, "
                         "I1v_minus_3, lam_e, lam_v, gdot [1/s], m, mu_tan [MPa], t_loc [s], t_X [s], clip, flowfrac; "
                         "P_data is NaN for A60 (a model cycle, not the data path)",
            "char_keys": "char__<column>, columns " + ", ".join(CHAR_COLS),
            "units": "tau, mu, P in MPa; gdot in 1/s; t in s; De, m, I1v dimensionless",
            "definitions": R["definitions"], "settings": {"N_TAU": N_TAU, "N_I1V": N_I1V, "I1V_FLOOR": I1V_FLOOR,
                                                          "ACTIVE": ACTIVE, "H_TAU": H_TAU, "H_LE": H_LE}}
    n_arr = write_plotdata(out_dir / "branch_timescales_plotdata.npz", pg, trajs, chars, info)
    R["plotdata"] = {"file": "branch_timescales_plotdata.npz", "n_arrays": n_arr,
                     **{k: x for k, x in info.items() if k != "definitions"}}
    (out_dir / "branch_timescales.json").write_text(json.dumps(clean(R), indent=1), encoding="utf-8")
    report(R, nn_vars, semi_vars, comps, with_a60)
    report_plot(R, pg, chars)
    log(f"Total {time.time() - T0:.0f} s; outputs in {out_dir}")
    (out_dir / "branch_timescales_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


BR_COLS = ["mu_small", "mu_tan_turn", "mu_tan_median", "mu_tan_max", "eta_median", "eta_turn", "tau_turn",
           "tau_load_max", "tau_active_median",
           "gdot_turn", "gdot_active_median", "gdot_max", "I1v_turn", "I1v_max", "lam_v_turn", "lam_e_turn",
           "lam_e_min", "lam_e_max", "eps_e_absmax_load", "m_p10", "m_median", "m_p90", "m_min", "m_max", "m_turn",
           "frac_m_neg", "frac_m_gt3", "frac_clip", "frac_taucap", "tX_median", "tX_p10", "tX_p90", "tX_min",
           "tX_max", "tX_turn", "De_median", "De_min", "De_max", "De_turn", "ttan_median", "ttan_p10", "ttan_p90",
           "ttan_min", "ttan_max", "ttan_turn", "tloc_median", "Detan_median", "Detan_min", "Detan_max", "Detan_turn",
           "flowfrac_median", "flowfrac_p10", "flowfrac_turn", "t_flip", "P_end", "n_active"]
TEST_COLS = (["variant", "composition", "rate_key", "rate", "lam_min", "t_turn", "t_end", "lam_end", "n_samples",
              "true_rate_turn", "lam_peak", "branch", "P_turn", "share_peak", "share_lam08", "psi_turn",
              "psi_share_neq"] + BR_COLS + ["slow_by_t_tan", "slow_by_t_X", "slow_by_elastic_strain",
                                            "slow_by_flow_fraction", "slow_by_stored_energy"])
HIST_COLS = (["variant", "composition", "rate_key", "rate", "i", "t", "lam", "phase", "P_data", "P_A", "P_B", "P_C",
              "P_total"] + [f"{q}_{b}" for b in "BC" for q in ("lam_v", "lam_e", "I1v", "tau", "gdot", "m", "mu_tan",
                                                                  "tX", "ttan", "flowfrac")])


def test_rows(v, c, rk, T):
    base = {"variant": v, "composition": c, "rate_key": rk, **{k: T[k] for k in ("rate", "lam_min", "t_turn", "t_end",
                                                                                 "lam_end", "n_samples",
                                                                                 "true_rate_turn", "lam_peak")}}
    rl = {f"slow_by_{k}": x for k, x in T["slow_branch_by"].items()}
    rows = []
    for x in "ABC":
        r = {**base, "branch": x, "P_turn": T["P_turn"][x], "share_peak": T["share_peak"][x],
             "share_lam08": T.get("share_lam08", {}).get(x, NAN), "psi_turn": T.get("psi_turn", {}).get(x, NAN),
             "psi_share_neq": T.get("psi_share_neq", {}).get(x, NAN), **rl}
        if x in "BC":
            r.update(T[x])
        rows.append(r)
    return rows


def history_rows(v, c, rk, rec, mu):
    n, it = len(rec["t"]), rec["it"]
    k = max(1, math.ceil(n / HIST_MAX))
    idx = sorted(set(range(0, n, k)) | {it, n - 1})
    S = {b: flow_fraction(rec, b) for b in "BC"}
    rows = []
    for i in idx:
        r = {"variant": v, "composition": c, "rate_key": rk, "rate": rec["rate"], "i": i, "t": rec["t"][i],
             "lam": rec["lam"][i], "phase": "load" if i <= it else "unload", "P_data": rec["P_data"][i],
             "P_A": rec["P_A"][i], "P_B": rec["P_B"][i], "P_C": rec["P_C"][i], "P_total": rec["P_total"][i]}
        for b in "BC":
            d = rec[b]
            tau, g = abs(d["tau_s"][i]), d["gdot"][i]
            r.update({f"lam_v_{b}": d["lam_v"][i], f"lam_e_{b}": d["lam_e"][i], f"I1v_{b}": d["I1v"][i],
                      f"tau_{b}": d["tau_s"][i], f"gdot_{b}": g, f"m_{b}": d["m"][i], f"mu_tan_{b}": d["mu_tan"][i],
                      f"tX_{b}": tau / (g * mu[b]) if g > 0 else NAN,
                      f"ttan_{b}": tau / (g * d["mu_tan"][i]) if (g > 0 and d["mu_tan"][i] > 0) else NAN,
                      f"flowfrac_{b}": S[b][i]})
        rows.append(r)
    return rows


def key_numbers(R, nn_vars, semi_vars):
    """Compact per-composition numbers for a diagram: moduli, flow-law character, times and shares per rate."""
    out = {}
    per_b = ("tX_median", "tX_min", "tX_max", "ttan_median", "ttan_min", "ttan_max", "De_median", "Detan_median",
             "eta_median", "tau_turn", "tau_active_median", "m_median", "flowfrac_median", "eps_e_absmax_load",
             "t_flip")
    for v in tuple(nn_vars) + tuple(semi_vars):
        out[v] = {}
        for c, Rc in R[v].items():
            if "tests" not in Rc:
                continue
            k = {}
            if v in nn_vars:
                md, gr = Rc["moduli"], Rc["flow_grid"]
                k.update({"mu_A0": md["mu_A0"], "mu_B": md["mu_B"], "mu_C": md["mu_C"],
                          "mu_tan_B_max": md["mu_tan_B_max_reached"], "mu_tan_C_max": md["mu_tan_C_max_reached"],
                          "class_B": Rc["classification"]["B"], "class_C": Rc["classification"]["C"]})
                for b in "BC":
                    pm = gr[b]["path_m"]
                    k[f"m_{b}_path"] = {q: pm[q] for q in ("p10", "median", "p90", "min", "max", "frac_neg")}
                    k[f"m_{b}_grid_high_I1v"] = [gr[b]["summary"]["high"]["m_min_reached"],
                                                 gr[b]["summary"]["high"]["m_max_reached"]]
                    ac = Rc["across_rate"][b]
                    k[f"n_rate_{b}"] = {ls: q["n_rate"] for ls, q in ac.items()}
            else:
                sp = Rc["params"]
                k.update({"K_B": sp["K_B"], "K_C": sp["K_C"], "m_C": sp["m_C"], "mu_B": sp["mu_B"], "mu_C": sp["mu_C"]})
            k["per_rate"] = {}
            for rk, T in Rc["tests"].items():
                e = {f"share_{x}": T["share_peak"][x] for x in "ABC"}
                e.update({f"share_lam08_{x}": T.get("share_lam08", {}).get(x, NAN) for x in "ABC"})
                if "psi_share_neq" in T:
                    e["psi_share_B"] = T["psi_share_neq"]["B"]
                for b in "BC":
                    e.update({f"{q}_{b}": T[b][q] for q in per_b})
                e["slow_by"] = T["slow_branch_by"]
                k["per_rate"][rk] = e
            out[v][c] = k
    return out


def report(R, nn_vars, semi_vars, comps, with_a60):
    log("")
    log("== Checks")
    for k, x in R["checks"]["per_quantity_worst"].items():
        log(f"   {k}: {x:.2e}")
    log(f"   lam_v bound hits: {R['checks']['lam_v_bound_hits']}; vectorized vs scalar NODE alpha: "
        f"{R['checks']['alpha_vectorized_vs_scalar_rel']:.1e}")
    old = [v for v, x in R["checks"].get("cert_refs_older_than_eq_ckpt", {}).items() if x]
    old_nn, old_semi = [v for v in old if v in REF_NN], [v for v in old if v in SEMI]
    if old_nn:
        log(f"   NOTE: the certified references of {', '.join(old_nn)} are older than {LM.NEW_EQ.name}: "
            "ref_max_dP_total then contains the change of branch A; ref_max_dP_B/C and ref_max_dx_B/C remain "
            "integration checks")
    if old_semi:
        log(f"   NOTE: the certified references of {', '.join(old_semi)} are older than {LM.NEW_EQ.name}: P_A, P_total "
            "and the stress shares of these variants, read from them, are those of the former branch A (rerun "
            "visco/certificate/cert.py first)")
    if "A60_NRMSE_vs_stored_csv" in R["checks"]:
        log("   A60 NRMSE here / stored A60_metrics_NODE.csv: " + ", ".join(
            f"{r} /s {x['NRMSE_here']:.5f}/{x['NRMSE_stored']:.5f}" for r, x in R["checks"]["A60_NRMSE_vs_stored_csv"].items()))
        if R["checks"].get("A60_csv_older_than_eq_ckpt"):
            log(f"   NOTE: A60_metrics_NODE.csv is older than {LM.NEW_EQ.name} (made with a former branch A): rerun "
                "nn_flow.ipynb before reading this comparison")
    for v in nn_vars:
        log("")
        log(f"== {v}: {R['meta']['variants'][v]}")
        for c, Rc in R[v].items():
            md = Rc["moduli"]
            log(f"-- {c} (P {md['P']}): mu_A0 {md['mu_A0']:.4g}, mu_B {md['mu_B']:.4g}, mu_C {md['mu_C']:.4g} MPa "
                f"(C/B {md['mu_C_over_mu_B']:.3g}); largest tangent modulus in the loading windows: B "
                f"{md['mu_tan_B_max_reached']:.4g}, C {md['mu_tan_C_max_reached']:.4g} MPa")
            for b in "BC":
                gr = Rc["flow_grid"][b]
                pm = gr["path_m"]
                lv = gr["summary"]
                log(f"   {b}: tau reached {gr['tau_lo_active']:.3g}-{gr['tau_hi']:.3g} MPa; I1v levels rest 3, low "
                    f"{lv['low']['I1v']:.3f}, median {lv['median']['I1v']:.3f}, high {lv['high']['I1v']:.3f}; m along the "
                    f"loading windows p10/50/90 {pm['p10']:.2f}/{pm['median']:.2f}/{pm['p90']:.2f} (min {pm['min']:.2f}, "
                    f"max {pm['max']:.2f}, m<0 {100 * pm['frac_neg']:.1f} %); m range on the grid (reached part): "
                    + ", ".join(f"{n} {lv[n]['m_min_reached']:.2f}..{lv[n]['m_max_reached']:.2f}" for n in lv)
                    + "; fluidity contrast over the top decade: "
                    + ", ".join(f"{n} {lv[n]['fluidity_contrast_top_decade']:.3g}" for n in lv))
                log(f"      gdot [1/s] at tau_lo / tau_hi/10 / tau_hi: " + "; ".join(
                    f"{n} {lv[n]['gdot_at_tau_lo']:.2e} / {lv[n]['gdot_at_tau_hi_over_10']:.2e} / {lv[n]['gdot_at_tau_hi']:.2e}"
                    for n in lv))
                log(f"      classification: {Rc['classification'][b]}")
                ac = Rc["across_rate"][b]
                if ac:
                    log("      across rates at fixed lam: " + "; ".join(
                        f"lam {ls}: n_rate {g3(q['n_rate'])} (I1v {min(q['I1v']):.2f}-{max(q['I1v']):.2f})"
                        for ls, q in ac.items()))
            log("     rate     br  tau_turn  m_med  tX_med [range]          De_med  ttan_med [range]        Detan_med "
                "flowfr  eps_e  t_flip   P_turn  share_pk  psi_share")
            for rk in RATE_KEYS:
                T = Rc["tests"][rk]
                for b in "BC":
                    q = T[b]
                    log(f"     {rk:8s} {b}  {q['tau_turn']:8.3g} {q['m_median']:5.2f}  {q['tX_median']:8.3g} "
                        f"[{q['tX_min']:.2g}, {q['tX_max']:.2g}]  {q['De_median']:8.2g}  {q['ttan_median']:8.3g} "
                        f"[{q['ttan_min']:.2g}, {q['ttan_max']:.2g}]  {q['Detan_median']:8.2g}  {q['flowfrac_median']:5.2f} "
                        f"{q['eps_e_absmax_load']:6.3f} {g3(q['t_flip']):>7s}  {T['P_turn'][b]:7.3g}  "
                        f"{T['share_peak'][b]:7.3f}  {g3(T.get('psi_share_neq', {}).get(b, NAN)):>6s}")
                log(f"     {rk:8s} A share at the peak {T['share_peak']['A']:.3f} (P_A {T['P_turn']['A']:.3g} of "
                    f"{T['P_turn']['total']:.3g} MPa); at lam 0.8: "
                    + ", ".join(f"{x} {T['share_lam08'][x]:.3f}" for x in "ABC") + "; slow branch by "
                    + ", ".join(f"{k} {x}" for k, x in T["slow_branch_by"].items()))
    for v in semi_vars:
        log("")
        log(f"== {v}: {R['meta']['variants'][v]}")
        log("   comp        P      K_B[1/MPa s]  K_C[1/s]   m_C    mu_B      mu_C      tX_B(u=0)  f1_B(0)  f2_C(0)")
        for c, Rc in R[v].items():
            sp = Rc["params"]
            log(f"   {c:10s} {sp['P']:6.1f}  {sp['K_B']:10.4g}  {sp['K_C']:9.4g}  {sp['m_C']:5.2f}  {sp['mu_B']:8.4g}  "
                f"{sp['mu_C']:8.4g}  {sp['tX_B_u0']:9.3g}  {sp['f1_B'][0.0]:7.3f}  {sp['f2_C'][0.0]:7.3f}")
        for c, Rc in R[v].items():
            if "tests" not in Rc:
                continue
            tests = Rc["tests"]
            log(f"-- {c}")
            for rk in RATE_KEYS:
                T = tests[rk]
                log(f"     {rk:8s} " + " | ".join(
                    f"{b}: tau_turn {T[b]['tau_turn']:.3g}, m_med {T[b]['m_median']:.2f}, tX_med {T[b]['tX_median']:.3g} s"
                    f" (De {T[b]['De_median']:.2g}), ttan_med {T[b]['ttan_median']:.3g} s (De {T[b]['Detan_median']:.2g}),"
                    f" flowfr {T[b]['flowfrac_median']:.2f}, eps_e {T[b]['eps_e_absmax_load']:.3f}, share_pk "
                    f"{T['share_peak'][b]:.3f}" for b in "BC") + f" | A share_pk {T['share_peak']['A']:.3f}; slow by "
                    + ", ".join(f"{k} {x}" for k, x in T["slow_branch_by"].items()))


def report_plot(R, pg, chars):
    log("")
    log("== Plot grids, published NODE model (branch_timescales_plotdata.npz); visited = nodes nearest to a "
        "loading-window sample")
    log("   comp br  tau grid [MPa]      I1v-3 grid       log10 gdot visited   m visited min/med/max   m<0   m>3  "
        "clip  t_loc visited min/med/max [s]   lam_e(comp) range  mu_tan(comp) range   table ok  Newton res")
    for (c, b), G in pg.items():
        s = G["summary"]
        log(f"   {comp_tag(c)}  {b}  {s['tau_grid'][0]:.2e}-{s['tau_grid'][1]:.2e}  {s['I1v_minus_3_grid'][0]:.0e}-"
            f"{s['I1v_minus_3_grid'][1]:.2f}   {s['log10_gdot_visited_load'][0]:6.2f} .. "
            f"{s['log10_gdot_visited_load'][1]:5.2f}   {s['m_visited_load'][0]:6.2f}/{s['m_visited_load'][1]:5.2f}/"
            f"{s['m_visited_load'][2]:5.2f}   {s['frac_m_neg_visited_load']:.2f}  {s['frac_m_gt3_visited_load']:.2f}  "
            f"{s['frac_clip_visited_load']:.2f}  {s['t_loc_visited_load'][0]:.2e}/{s['t_loc_visited_load'][1]:.2e}/"
            f"{s['t_loc_visited_load'][2]:.2e}   {s['lam_e_comp_range'][0]:.3f}-{s['lam_e_comp_range'][1]:.4f}  "
            f"{s['mu_tan_comp_range'][0]:.3g}-{s['mu_tan_comp_range'][1]:.3g}   {s['spring_table_increasing']}  "
            f"{s['lam_e_newton_residual_max']:.1e}")
    log("")
    log("== Character points (median over the loading window): De_loc = t_loc x rate (tangent modulus), "
        "De_X = t_X x rate (small-strain modulus), m = local stress exponent, ff = flow fraction")
    for v in ("NODE", "AB", "semi_NODE", "semi_AB"):
        rows = [r for r in chars if r["variant"] == v]
        if not rows:
            continue
        log(f"-- {v}")
        log("   comp   rate      B: De_loc   De_X     m     ff    |  C: De_loc   De_X     m     ff")
        for c in dict.fromkeys(r["composition"] for r in rows):
            for rk in RATE_KEYS:
                q = {r["branch"]: r for r in rows if r["composition"] == c and r["rate_key"] == rk}
                log(f"   {comp_tag(c)}  {RATE[rk]:6g}   " + "  |  ".join(
                    f"{q[b]['De_loc_median']:9.2e} {q[b]['De_X_median']:8.2e} {q[b]['m_median']:5.2f} "
                    f"{q[b]['flowfrac_median']:5.2f}" for b in "BC"))


if __name__ == "__main__":
    main()
