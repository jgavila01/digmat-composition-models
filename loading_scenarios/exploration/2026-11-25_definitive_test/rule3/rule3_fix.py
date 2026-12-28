"""Rule 3 of the definitive test with the zero-force-strain metric fixed (25 Nov 2026; no refit, test only).

In the definitive run (../refit_definitive.py) the model's zero-force strain came out NaN wherever the model reaches
zero force after the last data row, exactly the cases rule 3 targets. Fix decided before re-evaluating (notes not
included): extend each unloading path beyond the data at the same rate until the model reaches zero force.
Implemented as:
  * Extension: after the record's last row the unloading continues in the record's last nonzero true-strain step
    (blocks: the constant step of their unloading linspace; training compression: the file's last unloading step),
    with the record's engineering clock continued (|d lam / dt| = rate from the last row's t), down to stretch 1; the
    last extension row lies exactly at stretch 1 (shorter final step). The path between rows is lam linear in t at the
    nominal rate whatever the step, so the step only sets where the stress is sampled (checked by halving it).
    Integration is causal: the data rows are unchanged, and simulating to stretch 1 and taking the first crossing is
    the same as stopping at the crossing.
  * Model zero-force strain: the first unloading strain after the peak row where the model stress falls below 1 % of
    the data peak (refit_definitive.lift_off on the extended path, linear between rows). If it never does, the
    extension ends at stretch 1 and the zero-force strain is taken there (eps 0, flagged "censored").
  * Data zero-force strain, data peak and peak strain exactly as refit_definitive.eval_task (lift_off on the data rows;
    peak = data stress at the peak row; eps_pk = strain at the peak row). d_eps0 = (eps0_model - eps0_data) / eps_pk.
  * Stress left: the model stress (true stress, loading sense, signed) at the data's zero-force strain on the
    unloading path, linear between rows, in % of the data peak.
Fits: best start per material x variant in ../fits.json, selected as refit_definitive.main does (fits.json order,
strict <); R0 = every factor 1. Curves: plane strain 0.01, 0.001 /s; training compression 0.01, 0.001 /s; tension
0.01 /s at 0/45/90 deg; records, lam_v bounds (off in tension, on otherwise), configure() and simulate() of
refit_definitive.
Rule 3 (decision rule fixed before running; notes not included): B memory helps if W5M lowers |d_eps0| of plane
strain at 0.001 /s by >= 30 % against W5U for at least two of the three materials, with the mean compression loading
NRMSE (four rates; eval.json through refit_definitive.group_means, the numbers of summary.txt) not worse by more than
1 point.
Checks: (1) the data rows of every extended run reproduce eval.json (nrmse_load, nrmse_unload, sigma_end_model; and
eps0_model, d_eps0 wherever eval.json had them finite); (2) halving the extension step; (3) R0 against the residual map
(../../missing_physics/resmap/resmap.npz, an exploratory result not included; model AB, segment Z0, whose extension
used 0.002 true-strain steps, whose data peak is the largest kept stress and whose data zero-force strain uses the
kept unloading rows only).
Run: py -3.13 -B rule3_fix.py [--workers 8]
Writes next to this script: rule3_table.csv, rule3_out.txt, rule3_paths.npz.
"""
from __future__ import annotations

import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
DEF = os.path.dirname(HERE)                                   # exploration/2026-11-25_definitive_test
SCR = os.path.dirname(DEF)                                    # exploration
if DEF not in sys.path:
    sys.path.insert(0, DEF)

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

import refit_definitive as RD  # noqa: E402  (puts loading_scenarios on sys.path)
import ls_newdata as ND  # noqa: E402
import predict_newdata as PN  # noqa: E402

THR = 0.01
VARIANTS = ("R0", "S5", "W5", "W5U", "W5M")
CURVES = (("plane_strain", 0.01, None), ("plane_strain", 0.001, None), ("UC", 0.01, None), ("UC", 0.001, None),
          ("tension", 0.01, 0), ("tension", 0.01, 45), ("tension", 0.01, 90))
LABEL = {CURVES[0]: "PS .01", CURVES[1]: "PS .001", CURVES[2]: "UC .01", CURVES[3]: "UC .001",
         CURVES[4]: "T 0", CURVES[5]: "T 45", CURVES[6]: "T 90"}
RESMAP = os.path.join(SCR, "missing_physics", "resmap", "resmap.npz")
FLAG = {"data": " ", "extension": "*", "censored": "c"}


# ---- fits ---------------------------------------------------------------------------------------------------------------
def best_fits():
    """Best start per material x variant, exactly as refit_definitive.main (fits.json order, strict <)."""
    with open(os.path.join(DEF, "fits.json"), encoding="utf-8") as fh:
        fits = json.load(fh)
    best = {}
    for f in fits:
        if f["ok"] and ((f["material"], f["variant"]) not in best or
                        f["objective"] < best[(f["material"], f["variant"])]["objective"]):
            best[(f["material"], f["variant"])] = f
    return best


# ---- records ------------------------------------------------------------------------------------------------------------
def base_record(mat, curve):
    mode, rate, ori = curve
    if mode == "UC":
        return RD.uc_record(mat, rate, False)
    return RD.held_record(mat, mode, rate, ori)


def extend_record(r, refine=1):
    """Copy of record r whose path continues past the last row down to stretch 1, in the record's last nonzero
    true-strain step (divided by `refine`), the record's clock continued at |d lam / dt| = rate.
    Returns (extended record, info). Uses the record's own convention lam = exp(sgn eps) (sgn -1 in compression and
    plane strain, +1 in tension); its error on the data rows is returned as conv_err."""
    lam, t, eps = (np.asarray(r[k], float) for k in ("lam1", "t", "eps"))
    ip = int(r["ip"])
    n0 = lam.size
    de = np.abs(np.diff(eps[ip:]))
    de = de[de > 0]
    step = float(de[-1]) / refine
    e_end = float(eps[-1])
    if not e_end > step:
        raise ValueError("the data end within one step of stretch 1")
    k = int(math.floor(e_end / step))
    e_x = e_end - step * np.arange(1, k + 1)
    e_x = np.r_[e_x[e_x > 1e-9], 0.0]
    lam_x = np.exp(r["sgn"] * e_x)
    conv = float(np.max(np.abs(np.exp(r["sgn"] * eps) - lam)))
    t_x = t[-1] + np.cumsum(np.abs(np.diff(np.r_[lam[-1], lam_x]))) / float(r["rate"])
    r2 = dict(r, lam1=np.r_[lam, lam_x], t=np.r_[t, t_x], eps=np.r_[eps, e_x])
    return r2, dict(n0=n0, n_ext=int(lam_x.size), step=step, eps_end=e_end, t_end_data=float(t[-1]),
                    t_end_ext=float(r2["t"][-1]), conv_err=conv)


def lift(eps, s, i0, peak, frac):
    """refit_definitive.lift_off with the threshold fraction as an argument (the same code at frac = 0.01)."""
    thr = frac * peak
    seg = np.flatnonzero(s[i0:] < thr)
    if seg.size == 0:
        return float("nan")
    j = i0 + int(seg[0])
    if j == i0:
        return float(eps[i0])
    return float(np.interp(thr, [s[j], s[j - 1]], [eps[j], eps[j - 1]]))


def value_at_strain(eps, s, i0, e):
    """s where the unloading path (after row i0, eps decreasing) first reaches strain e, linear between rows."""
    seg = np.flatnonzero(eps[i0:] <= e)
    if seg.size == 0:
        return float("nan")
    j = i0 + int(seg[0])
    if j == i0:
        return float(s[i0])
    e1, e2 = float(eps[j - 1]), float(eps[j])
    if e1 == e2:
        return float(s[j])
    return float(s[j - 1] + (e - e1) * (s[j] - s[j - 1]) / (e2 - e1))


def same(a, b):
    return (a == b) or (not np.isfinite(a) and not np.isfinite(b))


# ---- one run ------------------------------------------------------------------------------------------------------------
def run_task(arg):
    mat, variant, p, curve, refine = arg
    r = base_record(mat, curve)
    r2, info = extend_record(r, refine)
    base = dict(material=mat, variant=variant, curve=LABEL[curve], mode=curve[0], rate=curve[1],
                orientation=curve[2], refine=refine, p=p, **info)
    t0 = time.perf_counter()
    try:
        s_mod, out = RD.simulate(mat, p, r2, True)
    except RuntimeError as e:
        return dict(base, ok=False, error=str(e), run_s=time.perf_counter() - t0)
    n0, ip = info["n0"], int(r["ip"])
    peak, eps_pk = float(r["s"][ip]), float(r["eps"][ip])
    thr = THR * peak
    e0d = RD.lift_off(r["eps"], r["s"], ip, peak)                       # as refit_definitive.eval_task
    kk = ip + np.flatnonzero(r["keep"][ip:])                            # kept rows only (check)
    e0d_kept = lift(r["eps"][kk], r["s"][kk], 0, peak, THR)
    e0m_raw = RD.lift_off(r2["eps"], s_mod, ip, peak)
    lift_ok = same(lift(r2["eps"], s_mod, ip, peak, THR), e0m_raw) and same(lift(r["eps"], r["s"], ip, peak, THR), e0d)
    below = np.flatnonzero(s_mod[ip:] < thr)
    j_cross = ip + int(below[0]) if below.size else -1
    censored = not np.isfinite(e0m_raw)
    e0m = 0.0 if censored else e0m_raw
    where = "censored" if censored else ("extension" if j_cross >= n0 else "data")
    d_eps0 = (e0m - e0d) / eps_pk if np.isfinite(e0d) else float("nan")
    s_left = value_at_strain(r2["eps"], s_mod, ip, e0d) if np.isfinite(e0d) else float("nan")
    sens = {}
    for frac in (0.005, 0.02):                                          # threshold sensitivity, not part of the rule
        a = lift(r2["eps"], s_mod, ip, peak, frac)
        b = lift(r["eps"], r["s"], ip, peak, frac)
        sens[f"d_eps0_thr{frac:g}"] = ((0.0 if not np.isfinite(a) else a) - b) / eps_pk
    # reproduction of eval.json on the data rows
    d = ND.training_uc(mat, curve[1]) if curve[0] == "UC" else r["block"]
    met = PN.metrics(d, {"sigma": s_mod[:n0], "P11": out["P_total"][:n0]})
    e0m_def = RD.lift_off(r["eps"], s_mod[:n0], ip, peak)
    return dict(base, ok=True, run_s=time.perf_counter() - t0, peak=peak, eps_pk=eps_pk, thr=thr,
                eps0_data=e0d, eps0_data_kept=e0d_kept, eps0_model=e0m, eps0_model_raw=e0m_raw, where=where,
                j_cross=j_cross, d_eps0=d_eps0, d_eps0_pct=100.0 * d_eps0, s_left=s_left,
                s_left_pct=100.0 * s_left / peak,
                s_last_data_row_pct=100.0 * float(s_mod[n0 - 1]) / peak,
                s_stretch1_pct=100.0 * float(s_mod[-1]) / peak, lift_ok=lift_ok,
                nrmse_load=met["nrmse_load"], nrmse_unload=met["nrmse_unload"],
                sigma_end_model=met["sigma_end_model"], eps0_model_definitive=e0m_def,
                d_eps0_definitive=(e0m_def - e0d) / eps_pk if np.isfinite(e0m_def + e0d) else float("nan"),
                bound_hits=int(out["bound_hits"]), eps_path=r2["eps"], s_path=s_mod, t_path=r2["t"], **sens)


# ---- reporting ----------------------------------------------------------------------------------------------------------
def eval_tag(curve):
    mode, rate, ori = curve
    return ("UC", str(rate)) if mode == "UC" else (mode, str(rate), str(ori))


def table(R, mats, key, fmt, flag):
    L = ["   " + f"{'':10s} {'var':4s} " + " ".join(f"{LABEL[c]:>9s}" for c in CURVES)]
    for mat in mats:
        for v in VARIANTS:
            cells = []
            for c in CURVES:
                x = R.get((mat, v, LABEL[c]))
                if x is None or not x["ok"]:
                    cells.append(f"{'FAILED':>9s}")
                elif not np.isfinite(x[key]):
                    cells.append(f"{'nan':>9s}")
                else:
                    cells.append(f"{fmt.format(x[key]):>8s}" + (FLAG[x["where"]] if flag else " "))
            L.append(f"   {mat:10s} {v:4s} " + " ".join(cells))
        L.append("")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t_start = time.perf_counter()
    best = best_fits()
    tasks = []
    for refine in (1, 2):
        for mat in RD.MATS:
            for v in VARIANTS:
                p = {} if v == "R0" else dict(best[(mat, v)]["p"])
                for c in CURVES:
                    tasks.append((mat, v, p, c, refine))
    tasks.sort(key=lambda a: (a[4], a[3][0] != "UC", a[0] != "A95 Grey"))     # main runs first, longest first
    res = []
    with ProcessPoolExecutor(max_workers=min(args.workers, 8)) as ex:
        futs = [ex.submit(run_task, a) for a in tasks]
        for fu in as_completed(futs):
            res.append(fu.result())
    R = {(x["material"], x["variant"], x["curve"]): x for x in res if x["refine"] == 1}
    R2 = {(x["material"], x["variant"], x["curve"]): x for x in res if x["refine"] == 2}
    main_res = [x for x in res if x["refine"] == 1]
    bad = [x for x in res if not x["ok"]]
    L = []
    w = L.append
    w("Rule 3 of the definitive test with the zero-force-strain metric fixed (rule3_fix.py, 25 Nov 2026; no refit)")
    w(f"Run {time.strftime('%Y-%m-%d %H:%M')}; {len(main_res)} main runs + {len(res) - len(main_res)} step-halving "
      f"runs ({len(bad)} failed); wall {(time.perf_counter() - t_start) / 60:.1f} min")
    for x in bad:
        w(f"   FAILED {x['material']} {x['variant']} {x['curve']} refine {x['refine']}: {x['error']}")
    w("")
    w("1. Fits used (best start per material x variant, selected as refit_definitive.main; R0 = every factor 1)")
    for mat in RD.MATS:
        for v in VARIANTS[1:]:
            f = best[(mat, v)]
            w(f"   {mat:10s} {v:4s} start {f['start']:5s} J {f['objective']:.5f}  " +
              ", ".join(f"{k} {val:.3g}" for k, val in f["p"].items()))
    w("")
    w("2. Zero-force strain error d_eps0 = (eps0_model - eps0_data) / eps_pk, % of the peak strain")
    w("   (blank = model reaches 1 % of the data peak within the data rows; * = only on the extension, beyond the last "
      "data row; c = never, taken at stretch 1)")
    for line in table(R, RD.MATS, "d_eps0_pct", "{:+.1f}", True):
        w(line)
    w("3. Model stress left at the data's zero-force strain (true stress, loading sense, signed), % of the data peak")
    for line in table(R, RD.MATS, "s_left_pct", "{:+.1f}", False):
        w(line)
    w("4. Data per curve: peak strain, data peak stress (at the peak row), data zero-force strain (eval_task rule; kept "
      "rows only), last data strain, extension step and rows, clock")
    for mat in RD.MATS:
        for c in CURVES:
            x = R.get((mat, "R0", LABEL[c]))
            if x is None or not x["ok"]:
                continue
            w(f"   {mat:10s} {LABEL[c]:8s} eps_pk {x['eps_pk']:.4f}  peak {x['peak']:8.4f} MPa  eps0_data "
              f"{x['eps0_data']:.4f} (kept {x['eps0_data_kept']:.4f})  eps_end {x['eps_end']:.4f}  step "
              f"{x['step']:.5f}  rows {x['n_ext']}  t {x['t_end_data']:.1f} -> {x['t_end_ext']:.1f} s")
    w("")
    w("5. Model zero-force strain eps0_model (where found) | model stress at the last data row / at stretch 1, % of "
      "the data peak")
    for mat in RD.MATS:
        for c in CURVES:
            parts = []
            for v in VARIANTS:
                x = R.get((mat, v, LABEL[c]))
                if x is None or not x["ok"]:
                    parts.append(f"{v} FAILED")
                    continue
                parts.append(f"{v} {x['eps0_model']:.4f}{FLAG[x['where']].strip() or ' '} "
                             f"({x['s_last_data_row_pct']:+.1f}/{x['s_stretch1_pct']:+.1f})")
            w(f"   {mat:10s} {LABEL[c]:8s} " + " | ".join(parts))
    w("")

    # ---- rule 3
    with open(os.path.join(DEF, "eval.json"), encoding="utf-8") as fh:
        evals = json.load(fh)
    w("6. Rule 3 (decision rule fixed before running; notes not included): W5M lowers |d_eps0| of plane strain at "
      "0.001 /s by >= 30 % against W5U for >= 2 of 3 materials, with the mean compression loading NRMSE (4 rates, "
      "summary.txt) not worse by more than 1 point")
    n3 = 0
    verdict = {}
    for mat in RD.MATS:
        a, b = R[(mat, "W5U", "PS .001")], R[(mat, "W5M", "PS .001")]
        ga, gb = RD.group_means(evals, mat, "W5U"), RD.group_means(evals, mat, "W5M")
        fall = 1.0 - abs(b["d_eps0"]) / abs(a["d_eps0"]) if abs(a["d_eps0"]) > 0 else float("nan")
        cost = 100.0 * (gb["UC"] - ga["UC"])
        ok = bool(fall >= 0.30 and cost <= 1.0)
        n3 += ok
        verdict[mat] = dict(W5U=100 * a["d_eps0"], W5M=100 * b["d_eps0"], fall=100 * fall, UC_W5U=100 * ga["UC"],
                            UC_W5M=100 * gb["UC"], cost=cost, ok=ok)
        w(f"   {mat:10s}: |d_eps0| PS 0.001 W5U {100 * abs(a['d_eps0']):.1f} % ({a['where']}) -> W5M "
          f"{100 * abs(b['d_eps0']):.1f} % ({b['where']}); fall {100 * fall:+.0f} % (needs >= +30 %); signed "
          f"{100 * a['d_eps0']:+.1f} -> {100 * b['d_eps0']:+.1f}; stress left {a['s_left_pct']:+.1f} -> "
          f"{b['s_left_pct']:+.1f} %; compression NRMSE {100 * ga['UC']:.2f} -> {100 * gb['UC']:.2f} % "
          f"({cost:+.2f} points, limit +1): {'yes' if ok else 'no'}")
    w(f"   RULE 3 (B memory helps): {'HOLDS' if n3 >= 2 else 'DOES NOT HOLD'} ({n3} of 3)")
    w("   Threshold sensitivity (not part of the rule; same extended paths): |d_eps0| PS 0.001 W5U -> W5M at 0.5 % / "
      "2 % of the peak: " + "; ".join(
          f"{m.split()[0]} " + " / ".join(f"{100 * abs(R[(m, 'W5U', 'PS .001')][k]):.1f} -> "
                                          f"{100 * abs(R[(m, 'W5M', 'PS .001')][k]):.1f}"
                                          for k in ("d_eps0_thr0.005", "d_eps0_thr0.02")) for m in RD.MATS))
    w("")

    # ---- checks
    w("7. Checks")
    E = {(e["material"], e["variant"], tuple(e["tag"])): e for e in evals}
    dmax = {"nrmse_load": 0.0, "nrmse_unload": 0.0, "sigma_end_model": 0.0, "eps0_model": 0.0, "d_eps0": 0.0}
    n_e0, n_chk, issues = 0, 0, []
    for x in main_res:
        if not x["ok"]:
            continue
        c = next(cc for cc in CURVES if LABEL[cc] == x["curve"])
        e = E.get((x["material"], x["variant"], eval_tag(c)))
        if e is None:
            issues.append(f"{x['material']} {x['variant']} {x['curve']}: no eval.json row")
            continue
        n_chk += 1
        for k in ("nrmse_load", "nrmse_unload", "sigma_end_model"):
            if np.isfinite(e[k]) != np.isfinite(x[k]):
                issues.append(f"{x['material']} {x['variant']} {x['curve']}: {k} finiteness differs")
            elif np.isfinite(e[k]):
                dmax[k] = max(dmax[k], abs(e[k] - x[k]))
        if np.isfinite(e["eps0_model"]) != (x["where"] == "data"):
            issues.append(f"{x['material']} {x['variant']} {x['curve']}: eval.json eps0_model finite = "
                          f"{np.isfinite(e['eps0_model'])} but crossing found on {x['where']}")
        if np.isfinite(e["eps0_model"]):
            n_e0 += 1
            dmax["eps0_model"] = max(dmax["eps0_model"], abs(e["eps0_model"] - x["eps0_model"]))
            dmax["d_eps0"] = max(dmax["d_eps0"], abs(e["d_eps0"] - x["d_eps0"]))
        if not same(e["eps0_data"], x["eps0_data"]):
            issues.append(f"{x['material']} {x['variant']} {x['curve']}: eps0_data {e['eps0_data']} vs {x['eps0_data']}")
        if not x["lift_ok"]:
            issues.append(f"{x['material']} {x['variant']} {x['curve']}: lift() differs from refit_definitive.lift_off")
    w(f"   (1) data rows vs eval.json, {n_chk} runs: max |d| nrmse_load {dmax['nrmse_load']:.1e}, nrmse_unload "
      f"{dmax['nrmse_unload']:.1e}, sigma_end_model {dmax['sigma_end_model']:.1e} MPa; where eval.json had the model "
      f"zero-force strain ({n_e0} runs): max |d| eps0_model {dmax['eps0_model']:.1e}, d_eps0 {dmax['d_eps0']:.1e}; "
      f"issues: {issues if issues else 'none'}")
    dd = [(abs(R[k]["d_eps0"] - R2[k]["d_eps0"]), abs(R[k]["s_left_pct"] - R2[k]["s_left_pct"]), k) for k in R
          if k in R2 and R[k]["ok"] and R2[k]["ok"]]
    dx = [z for z in dd if R[z[2]]["where"] != "data"]
    wd = max(dx, key=lambda z: z[0]) if dx else (0.0, 0.0, ())
    ws = max(dd, key=lambda z: z[1])
    nx = [R2[k]["n_ext"] / R[k]["n_ext"] for k in R if k in R2 and R[k]["ok"] and R2[k]["ok"]]
    w(f"   (2) extension step halved, {len(dd)} runs (extension rows x{min(nx):.2f}-{max(nx):.2f}): on the {len(dx)} "
      f"crossings found on the extension, max |d d_eps0| {100 * wd[0]:.1e} points ({' '.join(map(str, wd[2]))}); "
      f"max |d stress left| (all runs) {ws[1]:.1e} points of the peak ({' '.join(map(str, ws[2]))}); where-found "
      f"changes: {[k for k in R if k in R2 and R[k]['ok'] and R2[k]['ok'] and R[k]['where'] != R2[k]['where']] or 'none'}")
    w("   (3) R0 against the residual map: here (plane strain 0.001 /s) " +
      ", ".join(f"{m.split()[0]} {100 * R[(m, 'R0', 'PS .001')]['d_eps0']:+.1f}" for m in RD.MATS) + " %")
    try:
        M = np.load(RESMAP, allow_pickle=False)
        cids = [str(s) for s in M["cids"]]
        im, iz = list(M["models"]).index("AB"), list(M["segs"]).index("Z0")
        rows, worst = [], (0.0, "")
        for mat in RD.MATS:
            for c in CURVES:
                x = R.get((mat, "R0", LABEL[c]))
                test = {"UC": "UC", "plane_strain": "PS", "tension": "T"}[c[0]]
                cid = f"{test}|{mat}|{c[1]:g}|" + ("" if c[2] is None else str(c[2]))
                if x is None or not x["ok"] or cid not in cids:
                    continue
                k = cids.index(cid)
                z = float(M["mean"][im, k, iz])
                if abs(100 * (x["d_eps0"] - z)) > worst[0]:
                    worst = (abs(100 * (x["d_eps0"] - z)), f"{mat.split()[0]} {LABEL[c]}")
                rows.append(f"{mat.split()[0]} {LABEL[c]:7s}: here {100 * x['d_eps0']:+6.1f} / resmap {100 * z:+6.1f} "
                            f"(eps0 model {x['eps0_model']:.4f} / {float(M['eps0'][im, k]):.4f}, data "
                            f"{x['eps0_data']:.4f} / {float(M['eps0_data'][k]):.4f}, eps_pk {x['eps_pk']:.4f} / "
                            f"{float(M['eps_pk'][k]):.4f})")
        w(f"       resmap.npz (AB, Z0), {len(rows)} R0 curves, max |difference| {worst[0]:.2f} points ({worst[1]}):")
        for s in rows:
            w("       " + s)
    except Exception as e:  # noqa: BLE001
        w(f"       residual map file not read: {type(e).__name__}: {e}")
    w(f"   (4) data zero-force strain, all rows (used) vs kept rows only: max |d| "
      f"{max(abs(x['eps0_data'] - x['eps0_data_kept']) for x in main_res if x['ok']):.1e}")
    w(f"   (5) lam = exp(sgn eps) on the data rows: max error {max(x['conv_err'] for x in main_res if x['ok']):.1e}; "
      f"lam_v bound hits (any main run): {sum(x['bound_hits'] for x in main_res if x['ok'])}")
    w("   (6) censored (no model zero force by stretch 1): " +
      (", ".join(f"{x['material']} {x['variant']} {x['curve']}" for x in main_res if x["ok"] and x["where"] == "censored")
       or "none"))
    w("   runtime per run: " + f"median {np.median([x['run_s'] for x in res]):.1f} s, max "
      f"{max(x['run_s'] for x in res):.1f} s")

    with open(os.path.join(HERE, "rule3_out.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    cols = ["material", "variant", "curve", "mode", "rate", "orientation", "eps_pk", "peak", "eps0_data", "eps0_model",
            "where", "d_eps0_pct", "s_left_pct", "s_last_data_row_pct", "s_stretch1_pct", "eps0_model_definitive",
            "eps_end", "step", "n_ext", "t_end_data", "t_end_ext", "nrmse_load", "nrmse_unload", "bound_hits",
            "d_eps0_thr0.005_pct", "d_eps0_thr0.02_pct", "p"]
    with open(os.path.join(HERE, "rule3_table.csv"), "w", encoding="utf-8", newline="") as fh:
        fh.write("# rule3_fix.py (25 Nov 2026): zero-force strain with the unloading extended to stretch 1 at the same "
                 "rate; d_eps0 in % of the peak strain, s_left in % of the data peak (model stress at the data's "
                 "zero-force strain); where = data | extension | censored; eps0_model_definitive = the definitive run's "
                 "value (data rows only)\n")
        wr = csv.writer(fh)
        wr.writerow(cols)
        for mat in RD.MATS:
            for v in VARIANTS:
                for c in CURVES:
                    x = R.get((mat, v, LABEL[c]))
                    if x is None or not x["ok"]:
                        wr.writerow([mat, v, LABEL[c]] + ["FAILED"] * (len(cols) - 3))
                        continue
                    row = dict(x, p=json.dumps(x["p"]),
                               orientation="" if x["orientation"] is None else x["orientation"])
                    row["d_eps0_thr0.005_pct"] = 100 * x["d_eps0_thr0.005"]
                    row["d_eps0_thr0.02_pct"] = 100 * x["d_eps0_thr0.02"]
                    wr.writerow([(f"{row[k]:.6g}" if isinstance(row[k], float) else row[k]) for k in cols])
    np.savez(os.path.join(HERE, "rule3_paths.npz"),
             **{f"{x['material']}|{x['variant']}|{x['curve']}|{k}": x[k] for x in main_res if x["ok"]
                for k in ("eps_path", "s_path", "t_path")},
             index_json=np.array(json.dumps([dict(material=x["material"], variant=x["variant"], curve=x["curve"],
                                                  n_data=x["n0"], n_ext=x["n_ext"]) for x in main_res if x["ok"]])))
    with open(os.path.join(HERE, "rule3_verdict.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(rule3_holds=n3 >= 2, n_materials=n3, per_material=verdict), fh, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
