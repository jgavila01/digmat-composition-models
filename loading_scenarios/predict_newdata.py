"""Predictions of the plane-strain and tension data of Shen and Boyce (2026; workbooks of 23 Nov 2026) by our visco
models, WITHOUT retraining, with their metrics against the data.

What runs, for A30 Black, A70 Black and A95 Grey (the settings are in SETTINGS below):
  models  AB      our visco (nn_flow BB3, A + B + C), B/C springs Arruda-Boyce                 ls_models.Model
          NODE    the same with B/C springs NODE (A the same in both)                          ls_node.ModelNODE
                  B, C: checkpoints of 4 Nov 2026; A (27 Dec 2026): mu_A, N_A from an MLP of the standardized P
  (a) every plane-strain block (0.01 and 0.001 /s) along its measured path;
  (b) every tension block (0, 45, 90 deg) at the nominal 0.01 /s, with the lam_v bound off;
  (c) our uniaxial compression training curves at 0.01 and 0.001 /s (the curves the model was fitted to);
  (d) a tension rate bracket 0.005, 0.01, 0.022, 0.044 /s on the 0 deg paths (the gauge rate is unknown).
  Checks: (a) and (c) again with the bound off (the results must be identical), (b) at 0 deg with the bound on (why
  it is off), the NODE springs' I1e range. For information only (27 Dec 2026): the peak stresses against a separate
  23 Nov smoke run made with the former branch A (SMOKE_REF), i.e. the change of branch A at the peaks.

Run (90 runs, about 30 s on 8 workers):  py -3.13 -B predict_newdata.py [--workers 12]
Writes (read the CSVs with pandas.read_csv(path, comment="#")):
  results/newdata_predictions.npz       the 60 main runs, keyed "model|material|mode|rate|orientation|field" with mode
                                        plane_strain, tension or uniaxial_compression and orientation "" except in
                                        tension (e.g. "AB|A30 Black|tension|0.01|0|sigma_true_model"); fields eps_true,
                                        t, lam1, branch, sigma_true_model, P11_model, sigma_A, sigma_B, sigma_C,
                                        sigma22_true_model (plane strain: die-wall stress), lamv1_B, lamv1_C; plus
                                        settings_json and index_json (one entry per curve with its set and the key of
                                        its data record in ls_newdata). Load with np.load(path) (no pickles); the data
                                        rows are those of ls_newdata
  results/newdata_metrics.csv           one row per model x block (sets plane_strain, tension, uc_training)
  results/newdata_tension_rate_bracket.csv
  results/newdata_summary.txt
Nothing is trained; checkpoints, data and the project modules are only read (no bytecode is written).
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
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

import ls_newdata as ND  # noqa: E402

RESULTS = os.path.join(HERE, "results")
OUT_NPZ = os.path.join(RESULTS, "newdata_predictions.npz")
OUT_METRICS = os.path.join(RESULTS, "newdata_metrics.csv")
OUT_BRACKET = os.path.join(RESULTS, "newdata_tension_rate_bracket.csv")
OUT_SUMMARY = os.path.join(RESULTS, "newdata_summary.txt")

MATS = ("A30 Black", "A70 Black", "A95 Grey")
MODELS = ("AB", "NODE")
BRACKET_RATES = (0.005, 0.01, 0.022, 0.044)
BOUND_ON = (math.log(0.2), math.log(1.5))                    # ls_models.X_LO, X_HI as trained
BOUND_OFF = (math.log(1e-3), math.log(1e3))                  # set at run time, tension only
# I1e - 3 reached by the NODE springs on the 20 training curves (results/node_checks.txt, check 2): (B, C)
NODE_I1E_TRAIN = {"A30 Black": (2.12, 9.79e-4), "A70 Black": (2.69, 2.19e-3), "A95 Grey": (3.06, 5.07e-3),
                  "all materials": (3.06, 5.07e-3)}
CERT_REFS = {"AB": os.path.join(ND.PROJ, "visco", "certificate", "refs", "nnflow_AB.json"),
             "NODE": os.path.join(ND.PROJ, "visco", "certificate", "refs", "nnflow_NODE.json")}

# Reference values from a separate smoke run of the same models on 23 Nov 2026 (its own driver script, engineering
# clock): model true stress at the data's peak strain (plane strain, tension) or at the training curve's peak
# (uniaxial compression), on synthetic triangle paths with 400 intervals per leg. Key (model, material, mode, rate,
# orientation, lam_v bound). They were made with the former branch A (replaced for every material on 27 Dec 2026):
# the comparison is reported for information (the change of branch A at the peaks), not checked.
SMOKE_REF = {
    ('AB', 'A30 Black', 'plane_strain', 0.001, '', 'on'): 1.093620,
    ('NODE', 'A30 Black', 'plane_strain', 0.001, '', 'on'): 1.084944,
    ('AB', 'A30 Black', 'plane_strain', 0.01, '', 'on'): 1.206925,
    ('NODE', 'A30 Black', 'plane_strain', 0.01, '', 'on'): 1.186750,
    ('AB', 'A30 Black', 'uniaxial_compression', 0.01, '', 'on'): 1.053534,
    ('NODE', 'A30 Black', 'uniaxial_compression', 0.01, '', 'on'): 1.042049,
    ('AB', 'A30 Black', 'tension', 0.005, '0', 'off'): 0.701824,
    ('NODE', 'A30 Black', 'tension', 0.005, '0', 'off'): 0.700813,
    ('AB', 'A30 Black', 'tension', 0.01, '0', 'on'): 8.823343,
    ('NODE', 'A30 Black', 'tension', 0.01, '0', 'on'): 412.851149,
    ('AB', 'A30 Black', 'tension', 0.01, '0', 'off'): 0.714895,
    ('AB', 'A30 Black', 'tension', 0.01, '45', 'off'): 0.731978,
    ('AB', 'A30 Black', 'tension', 0.01, '90', 'off'): 0.724361,
    ('NODE', 'A30 Black', 'tension', 0.01, '0', 'off'): 0.713249,
    ('NODE', 'A30 Black', 'tension', 0.01, '45', 'off'): 0.729903,
    ('NODE', 'A30 Black', 'tension', 0.01, '90', 'off'): 0.722482,
    ('AB', 'A30 Black', 'tension', 0.044, '0', 'off'): 0.783952,
    ('NODE', 'A30 Black', 'tension', 0.044, '0', 'off'): 0.779934,
    ('AB', 'A70 Black', 'plane_strain', 0.001, '', 'on'): 1.734933,
    ('NODE', 'A70 Black', 'plane_strain', 0.001, '', 'on'): 1.744340,
    ('AB', 'A70 Black', 'plane_strain', 0.01, '', 'on'): 2.143755,
    ('NODE', 'A70 Black', 'plane_strain', 0.01, '', 'on'): 2.163237,
    ('AB', 'A70 Black', 'uniaxial_compression', 0.01, '', 'on'): 6.554582,
    ('NODE', 'A70 Black', 'uniaxial_compression', 0.01, '', 'on'): 6.676487,
    ('AB', 'A70 Black', 'tension', 0.005, '0', 'off'): 1.020999,
    ('NODE', 'A70 Black', 'tension', 0.005, '0', 'off'): 1.025272,
    ('AB', 'A70 Black', 'tension', 0.01, '0', 'on'): 1.098073,
    ('NODE', 'A70 Black', 'tension', 0.01, '0', 'on'): 1.108242,
    ('AB', 'A70 Black', 'tension', 0.01, '0', 'off'): 1.098073,
    ('AB', 'A70 Black', 'tension', 0.01, '45', 'off'): 1.093513,
    ('AB', 'A70 Black', 'tension', 0.01, '90', 'off'): 1.075009,
    ('NODE', 'A70 Black', 'tension', 0.01, '0', 'off'): 1.108242,
    ('NODE', 'A70 Black', 'tension', 0.01, '45', 'off'): 1.103678,
    ('NODE', 'A70 Black', 'tension', 0.01, '90', 'off'): 1.085159,
    ('AB', 'A70 Black', 'tension', 0.044, '0', 'off'): 1.371493,
    ('NODE', 'A70 Black', 'tension', 0.044, '0', 'off'): 1.373421,
    ('AB', 'A95 Grey', 'plane_strain', 0.001, '', 'on'): 5.972402,
    ('NODE', 'A95 Grey', 'plane_strain', 0.001, '', 'on'): 6.103633,
    ('AB', 'A95 Grey', 'plane_strain', 0.01, '', 'on'): 10.033333,
    ('NODE', 'A95 Grey', 'plane_strain', 0.01, '', 'on'): 10.371802,
    ('AB', 'A95 Grey', 'uniaxial_compression', 0.01, '', 'on'): 35.189339,
    ('NODE', 'A95 Grey', 'uniaxial_compression', 0.01, '', 'on'): 35.399895,
    ('AB', 'A95 Grey', 'tension', 0.005, '0', 'off'): 3.511396,
    ('NODE', 'A95 Grey', 'tension', 0.005, '0', 'off'): 3.660468,
    ('AB', 'A95 Grey', 'tension', 0.01, '0', 'on'): 4.483754,
    ('NODE', 'A95 Grey', 'tension', 0.01, '0', 'on'): 4.484598,
    ('AB', 'A95 Grey', 'tension', 0.01, '0', 'off'): 4.483754,
    ('AB', 'A95 Grey', 'tension', 0.01, '45', 'off'): 4.381053,
    ('AB', 'A95 Grey', 'tension', 0.01, '90', 'off'): 4.161067,
    ('NODE', 'A95 Grey', 'tension', 0.01, '0', 'off'): 4.484598,
    ('NODE', 'A95 Grey', 'tension', 0.01, '45', 'off'): 4.392240,
    ('NODE', 'A95 Grey', 'tension', 0.01, '90', 'off'): 4.194233,
    ('AB', 'A95 Grey', 'tension', 0.044, '0', 'off'): 7.223129,
    ('NODE', 'A95 Grey', 'tension', 0.044, '0', 'off'): 7.786922,
}

SETTINGS = {
    "script": "loading_scenarios/predict_newdata.py (23 Nov 2026; branch A of 27 Dec 2026)",
    "question": "How well do the visco models trained on uniaxial compression only predict plane strain and "
                "tension?",
    "retraining": "none; checkpoints, data and code are only read",
    "materials": "A30 Black (A30 in their workbooks = Agilus 30 Black), A70 Black, A95 Grey",
    "models": {
        "AB": "ls_models.Model: visco (nn_flow BB3, A + B + C), B/C springs Arruda-Boyce, positive-MLP flow; "
              "A = Arruda-Boyce spring, mu_A and N_A from an MLP 1-8-2 of the standardized P (P - 81.822) / 12.6248 "
              "(27 Dec 2026), visco/nn_flow/saved/eq_AB_Aseries.pkl; B/C (4 Nov 2026) = "
              "BB3_3branch_AB_legacyseq_Aseries__PonlyMasked6D.pkl",
        "NODE": "ls_node.ModelNODE: the same with B/C springs NODE (BB3_3branch_NODE_legacyseq_Aseries__"
                "PonlyMasked6D.pkl); A the same in both",
    },
    "data": "ls_newdata.blocks(): data_raw/ShenBoyce_2026-11-23/PlaneStrainCompression_Nov23.xlsx, "
            "UniaxialTension_Nov23.xlsx, TRUE strain and TRUE stress; ls_newdata.training_uc(): data_visco/training/"
            "UC_visco_ALL_AgVe_MULTI_physical_time.npz",
    "conversion": "plane strain lam1 = exp(-eps), P11 = -sigma/lam1; tension lam1 = exp(+eps), P11 = sigma/lam1",
    "paths": "the measured strain of every data row (mean curve), loading then unloading, all 402 rows (the "
             "duplicated turning point has dt = 0); uniaxial compression: our training curve with its own time",
    "kinematics": "plane strain lam = (lam1, 1, 1/lam1) with sigma3 = 0 (mode 'plane_strain'); tension and "
                  "compression lam = (lam1, lam1^-1/2, lam1^-1/2) (mode 'uniaxial')",
    "clock": "engineering, |d lam1/dt| = nominal rate, t = cumsum |d lam1| / rate (ls_models.clock), as our training "
             "data (their time equals it exactly)",
    "rates": "plane strain: the block's 0.01 or 0.001 /s; tension: nominal 0.01 /s (0.22 mm/s over the 22-mm grip "
             "separation); bracket 0.005, 0.01, 0.022, 0.044 /s on the 0 deg paths (0.044 /s if the 5-mm gauge "
             "took all the motion)",
    "lam_v bound": "ls_models.X_LO, X_HI = ln 0.2, ln 1.5 (as trained) for plane strain and compression; "
                   "ln 1e-3, ln 1e3 (off) for tension, set at run time and restored after each run. Checks: "
                   "compression rerun with the bound off; tension at 0 deg rerun with the bound on",
    "integration": "ls_models.simulate: Radau on every sample interval, rtol 1e-9, atol 1e-11; linear in t between "
                   "samples",
    "stress": "true stress sigma11 = |P11| lam1, positive in the loading sense (compression positive in plane "
              "strain and uniaxial compression), as in the figures of Shen and Boyce (2026); branch stresses likewise",
    "keep mask": "ls_newdata: row 201 (duplicate of the turning point) in every block, row 401 (forced zero) in every "
                 "tension block, rows 317-318 of A70 plane strain 0.01 /s (kink of the single test); training "
                 "curves: a row repeating the previous (t, lam)",
    "metrics": {
        "peak": "model / data at the data's peak strain (row 200 of a block; the minimum of lam of a training "
                "curve), data = mean curve",
        "nrmse_load": "RMSE(model - mean) / (max - min of the mean) over the kept loading rows, true stress; "
                      "nrmse_load_P11 the same on P11",
        "frac_in_envelope": "fraction of the kept loading rows with min <= model <= max (NaN for the single test "
                            "and the training curves)",
        "nrmse_unload": "RMSE over the kept unloading rows where the model stress >= 0 (the data stop at zero "
                        "force), divided by the loading range",
        "eps_zero_model": "strain where the model stress first reaches 0 on unloading (linear between rows; NaN if "
                          "it stays > 0 down to the data's end), against eps_end_data, the data's last strain",
        "nrmse_whole_P11": "training curves only: RMSE / range of P11 over every row, the notebooks' NRMSE; "
                           "nrmse_whole_P11_paper = visco/certificate/refs/nnflow_<AB|NODE>.json nrmse_ref",
    },
}


# ---- one run (worker) ------------------------------------------------------------------------------------------------
_CACHE = {}


class _TrackI1:
    """Wraps a B/C spring and records the largest I1e it is evaluated at (every RHS evaluation)."""

    def __init__(self, spring):
        self.spring, self.hi = spring, -math.inf

    def alpha(self, I1e):
        if I1e > self.hi:
            self.hi = I1e
        return self.spring.alpha(I1e)


def run_job(job):
    import ls_models as LM
    lam1, t, mode = np.asarray(job["lam1"], float), np.asarray(job["t"], float), job["sim_mode"]
    sgn = 1.0 if job["mode"] == "tension" else -1.0            # sigma positive in the loading sense
    res = {"id": job["id"]}
    t0 = time.perf_counter()
    key = (job["model"], job["material"])
    if key not in _CACHE:
        if job["model"] == "AB":
            _CACHE[key] = LM.Model(job["material"])
        elif job["model"] == "NODE":
            import ls_node as LN
            _CACHE[key] = LN.ModelNODE(job["material"])
        else:
            raise ValueError(job["model"])
    m = _CACHE[key]
    springs = (m.B.spring, m.C.spring)
    m.B.spring, m.C.spring = _TrackI1(springs[0]), _TrackI1(springs[1])
    keep = (LM.X_LO, LM.X_HI)
    try:
        LM.X_LO, LM.X_HI = BOUND_OFF if job["bound"] == "off" else BOUND_ON
        res["bound_used"] = (LM.X_LO, LM.X_HI)
        out = LM.simulate(m, lam1, t, mode)
        res["I1e_B_max_m3"], res["I1e_C_max_m3"] = m.B.spring.hi - 3.0, m.C.spring.hi - 3.0
    finally:
        LM.X_LO, LM.X_HI = keep
        m.B.spring, m.C.spring = springs
    res["bound_hits"] = int(out["bound_hits"])
    res["lamv1_B"], res["lamv1_C"] = out["lamv1_B"], out["lamv1_C"]
    res["run_s"] = time.perf_counter() - t0
    res["P11"] = out["P_total"]
    res["sigma"] = sgn * out["P_total"] * lam1
    for b in "ABC":
        res[f"sigma_{b}"] = sgn * out[f"P_{b}"] * lam1
    if mode == "plane_strain":
        res["sigma22"] = sgn * out["P22_total"]                  # lam2 = 1: true = nominal
    return res


# ---- jobs --------------------------------------------------------------------------------------------------------------
def build_jobs():
    jobs, data = [], {}

    def add(set_, role, model, mat, mode, sim_mode, rate, orient, bound, lam1, t, dkey):
        jobs.append(dict(id=len(jobs), set=set_, role=role, model=model, material=mat, mode=mode,
                         sim_mode=sim_mode, rate=rate, orientation=orient, bound=bound, lam1=lam1, t=t, dkey=dkey))

    for b in ND.blocks():
        mat, o = b["material"], b["orientation"]
        data[b["key"]] = b
        for model in MODELS:
            if b["mode"] == "plane_strain":
                add("plane_strain", "main", model, mat, "plane_strain", "plane_strain", b["rate"], None, "on",
                    b["lam1"], b["t"], b["key"])
                add("plane_strain", "check_bound_off", model, mat, "plane_strain", "plane_strain", b["rate"],
                    None, "off", b["lam1"], b["t"], b["key"])
            else:
                add("tension", "main", model, mat, "tension", "uniaxial", 0.01, o, "off", b["lam1"], b["t"], b["key"])
                if o == 0:
                    for r in BRACKET_RATES:
                        if r != 0.01:
                            add("tension_bracket", "main", model, mat, "tension", "uniaxial", r, o, "off",
                                b["lam1"], ND.clock(b["lam1"], r), b["key"])
                    add("tension", "check_bound_on", model, mat, "tension", "uniaxial", 0.01, o, "on",
                        b["lam1"], b["t"], b["key"])
    for mat in MATS:
        for r in (0.01, 0.001):
            c = ND.training_uc(mat, r)
            data[c["key"]] = c
            for model in MODELS:
                add("uc_training", "main", model, mat, "uniaxial_compression", "uniaxial", r, None, "on",
                    c["lam"], c["t"], c["key"])
                add("uc_training", "check_bound_off", model, mat, "uniaxial_compression", "uniaxial", r, None,
                    "off", c["lam"], c["t"], c["key"])
    return jobs, data


def curve_name(job):
    return f"{job['model']}|" + ND.curve_key(job["material"], job["mode"], job["rate"], job["orientation"])


# ---- metrics -----------------------------------------------------------------------------------------------------------
def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def metrics(d, res):
    """Metrics of one model run against its data record d (a block of ls_newdata.blocks() or a training curve)."""
    is_block = "sigma_mean" in d
    eps = d["eps_true"]
    s_dat = d["sigma_mean"] if is_block else d["sigma_true"]
    P_dat = d["P11_mean"] if is_block else d["P11"]
    s_mod, P_mod = res["sigma"], res["P11"]
    keep, br, ip = d["keep"], d["branch"], d["i_peak"]
    L = keep & (br == "loading")
    U = keep & (br == "unloading")
    rng = float(np.max(s_dat[L]) - np.min(s_dat[L]))
    rngP = float(np.max(P_dat[L]) - np.min(P_dat[L]))
    out = dict(n_load=int(L.sum()), eps_peak_data=float(eps[ip]), sigma_peak_data=float(s_dat[ip]),
               sigma_peak_model=float(s_mod[ip]), model_over_data_peak=float(s_mod[ip] / s_dat[ip]),
               nrmse_load=_rmse(s_mod[L], s_dat[L]) / rng, nrmse_load_P11=_rmse(P_mod[L], P_dat[L]) / rngP)
    if is_block and np.isfinite(d["sigma_min"][L]).all():
        inside = (s_mod[L] >= d["sigma_min"][L]) & (s_mod[L] <= d["sigma_max"][L])
        out["frac_in_envelope"] = float(np.mean(inside))
    else:
        out["frac_in_envelope"] = float("nan")
    Uu = U & (s_mod >= 0.0)
    out["n_unload_used"] = int(Uu.sum())
    out["nrmse_unload"] = _rmse(s_mod[Uu], s_dat[Uu]) / rng if Uu.any() else float("nan")
    # first zero of the model stress on unloading
    ez = float("nan")
    if s_mod[ip] <= 0.0:
        ez = float(eps[ip])
    else:
        neg = np.where(s_mod[ip:] < 0.0)[0]
        if neg.size:
            j = ip + int(neg[0])
            ez = float(np.interp(0.0, [s_mod[j], s_mod[j - 1]], [eps[j], eps[j - 1]]))
    out.update(eps_zero_model=ez, eps_end_data=float(eps[-1]), sigma_end_model=float(s_mod[-1]),
               sigma_end_data=float(s_dat[-1]))
    if not is_block:
        P_all = d["P11"]
        out["nrmse_whole_P11"] = _rmse(P_mod, P_all) / max(float(np.ptp(P_all)), 1e-8)
    else:
        out["nrmse_whole_P11"] = float("nan")
    return out


def cert_nrmse():
    out = {}
    for model, path in CERT_REFS.items():
        with open(path, encoding="utf-8") as fh:
            c = json.load(fh)["curves"]
        for k, v in c.items():
            mat, lab = k.split("__")
            out[(model, mat.replace("_", " "), lab)] = float(v["nrmse_ref"])
    return out


# ---- outputs -----------------------------------------------------------------------------------------------------------
def settings_lines():
    lines = []

    def emit(k, v, ind=""):
        if isinstance(v, dict):
            lines.append(f"{ind}{k}:")
            for kk, vv in v.items():
                emit(kk, vv, ind + "  ")
        else:
            lines.append(f"{ind}{k}: {v}")

    for k, v in SETTINGS.items():
        emit(k, v)
    return lines


def write_csv(path, rows, cols, title):
    import pandas as pd
    df = pd.DataFrame(rows)[cols]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write(f"# {title}\n")
        for ln in settings_lines():
            fh.write(f"# {ln}\n")
        df.to_csv(fh, index=False, float_format="%.8g", lineterminator="\n")
    return df


def fmt(x, f="{:.3f}"):
    return "nan" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f.format(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    T0 = time.time()
    import ls_models as LM
    assert (LM.X_LO, LM.X_HI) == BOUND_ON, "ls_models bound differs from the trained [0.2, 1.5]"
    jobs, data = build_jobs()
    jobs_by_id = {j["id"]: j for j in jobs}
    order = sorted(jobs, key=lambda j: (j["model"] != "NODE", -len(j["t"])))
    results, errors = {}, []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_job, j): j["id"] for j in order}
        for f in as_completed(futs):
            j = jobs_by_id[futs[f]]
            try:
                results[j["id"]] = f.result()
            except Exception as e:                             # report, do not hide
                errors.append(f"{curve_name(j)} [{j['role']}, bound {j['bound']}]: {type(e).__name__}: {e}")
    t_runs = time.time() - T0
    if errors:
        print("ERRORS:\n" + "\n".join(errors), flush=True)

    # ---- metrics of every run --------------------------------------------------------------------------------------
    cert = cert_nrmse()
    rows = {}
    for jid, r in results.items():
        j = jobs_by_id[jid]
        d = data[j["dkey"]]
        m = metrics(d, r)
        row = dict(set=j["set"], role=j["role"], model=j["model"], material=j["material"], mode=j["mode"],
                   rate_per_s=j["rate"], orientation_deg="" if j["orientation"] is None else j["orientation"],
                   lam_v_bound=j["bound"], n_tests=d.get("n_tests_min", 1), **m)
        if j["mode"] == "uniaxial_compression":
            row["nrmse_whole_P11_paper"] = cert[(j["model"], j["material"], ND.RATE_LABEL[j["rate"]])]
        else:
            row["nrmse_whole_P11_paper"] = float("nan")
        row["bound_hits"] = r["bound_hits"]
        for b in ("B", "C"):
            lv = r[f"lamv1_{b}"]
            row[f"lamv1_{b}_min"] = float(np.min(lv))
            row[f"lamv1_{b}_max"] = float(np.max(lv))
            row[f"I1e_{b}_max_m3"] = r[f"I1e_{b}_max_m3"]
        row["run_s"] = r["run_s"]
        rows[jid] = row

    # ---- npz: main runs ----------------------------------------------------------------------------------------------
    arrays, index = {}, []
    for jid, r in sorted(results.items()):
        j = jobs_by_id[jid]
        if j["role"] != "main":
            continue
        d = data[j["dkey"]]
        name = curve_name(j)
        arrays[f"{name}|eps_true"] = d["eps_true"]
        arrays[f"{name}|t"] = np.asarray(j["t"], float)
        arrays[f"{name}|lam1"] = np.asarray(j["lam1"], float)
        arrays[f"{name}|branch"] = np.asarray(d["branch"], dtype="U9")
        arrays[f"{name}|sigma_true_model"] = r["sigma"]
        arrays[f"{name}|P11_model"] = r["P11"]
        for b in "ABC":
            arrays[f"{name}|sigma_{b}"] = r[f"sigma_{b}"]
        if "sigma22" in r:
            arrays[f"{name}|sigma22_true_model"] = r["sigma22"]
        for b in ("B", "C"):
            arrays[f"{name}|lamv1_{b}"] = r[f"lamv1_{b}"]
        index.append(dict(name=name, set=j["set"], model=j["model"], material=j["material"], mode=j["mode"],
                          rate=j["rate"], orientation=j["orientation"], lam_v_bound=j["bound"],
                          data=j["dkey"]))
    arrays["settings_json"] = np.array(json.dumps(SETTINGS, indent=1))
    arrays["index_json"] = np.array(json.dumps(index))
    np.savez_compressed(OUT_NPZ, **arrays)

    # ---- metrics CSV (main runs of a, b, c) and the bracket (d) ------------------------------------------------------
    cols = ["set", "model", "material", "mode", "rate_per_s", "orientation_deg", "lam_v_bound", "n_tests", "n_load",
            "eps_peak_data", "sigma_peak_data", "sigma_peak_model", "model_over_data_peak", "nrmse_load",
            "nrmse_load_P11", "frac_in_envelope", "n_unload_used", "nrmse_unload", "eps_zero_model", "eps_end_data",
            "sigma_end_model", "sigma_end_data", "nrmse_whole_P11", "nrmse_whole_P11_paper", "bound_hits",
            "lamv1_B_min", "lamv1_B_max", "lamv1_C_min", "lamv1_C_max", "I1e_B_max_m3", "I1e_C_max_m3", "run_s"]
    setorder = {"plane_strain": 0, "tension": 1, "uc_training": 2}
    mrank = {m: i for i, m in enumerate(MODELS)}
    main_rows = [rows[i] for i in rows if rows[i]["role"] == "main" and rows[i]["set"] in setorder]
    main_rows.sort(key=lambda r: (setorder[r["set"]], r["material"], -r["rate_per_s"], str(r["orientation_deg"]),
                                  mrank[r["model"]]))
    dfm = write_csv(OUT_METRICS, main_rows, cols,
                    "Metrics of the predictions of the new data (one row per model x block), predict_newdata.py")
    br_rows = [rows[i] for i in rows if rows[i]["role"] == "main" and rows[i]["mode"] == "tension"
               and rows[i]["orientation_deg"] == 0]
    ref01 = {(r["model"], r["material"]): r["sigma_peak_model"] for r in br_rows if r["rate_per_s"] == 0.01}
    for r in br_rows:
        r["model_peak_over_model_peak_at_0.01"] = r["sigma_peak_model"] / ref01[(r["model"], r["material"])]
    br_rows.sort(key=lambda r: (r["material"], mrank[r["model"]], r["rate_per_s"]))
    bcols = ["model", "material", "orientation_deg", "rate_per_s", "lam_v_bound", "eps_peak_data", "sigma_peak_data",
             "sigma_peak_model", "model_over_data_peak", "model_peak_over_model_peak_at_0.01", "nrmse_load",
             "frac_in_envelope", "nrmse_unload", "eps_zero_model", "eps_end_data", "sigma_end_model", "bound_hits",
             "lamv1_C_max", "I1e_B_max_m3", "I1e_C_max_m3", "run_s"]
    write_csv(OUT_BRACKET, br_rows, bcols,
              "Tension rate bracket on the 0 deg paths (gauge rate unknown), predict_newdata.py")

    # ---- checks ------------------------------------------------------------------------------------------------------
    by = {}
    for jid, r in results.items():
        j = jobs_by_id[jid]
        by[(j["role"], j["model"], j["material"], j["mode"], j["rate"], j["orientation"])] = (j, r)
    checks = []
    # 1. for information, not a check (27 Dec 2026): the peak stresses against the 23 Nov smoke run (SMOKE_REF), which
    #    was made with the former branch A, so the differences show the change of branch A at the peaks
    smoke = []
    for (model, mat, mode, rate, o, bound), ref in SMOKE_REF.items():
        role = "check_bound_on" if bound == "on" and mode == "tension" else "main"
        orient = int(o) if o else None
        jr = by.get((role, model, mat, mode, rate, orient))
        if jr is None:                                         # a failed run, reported under RUN ERRORS
            continue
        j, r = jr
        mine = r["sigma"][data[j["dkey"]]["i_peak"]]
        smoke.append((model, mat, mode, rate, o, bound, ref, mine, mine / ref - 1.0))
    if smoke:
        worst = max(smoke, key=lambda s: abs(s[-1]))
        med = float(np.median([abs(s[-1]) for s in smoke]))
        where = f"{worst[0]} {worst[1]} {worst[2]} {worst[3]:g} /s" + (f" {worst[4]} deg" if worst[4] else "")
        checks.append(f"For information, not a check: peak stresses against a 23 Nov 2026 smoke run made with the "
                      f"former branch A (SMOKE_REF, {len(smoke)} values; it ran synthetic triangles with 400 intervals "
                      f"per leg, here the measured rows and the training curves): median |difference| {100 * med:.2f} "
                      f"%, largest {100 * abs(worst[-1]):.2f} % ({where}, smoke {worst[6]:.4f} vs here {worst[7]:.4f} "
                      "MPa)")
        for s in smoke:
            if abs(s[-1]) > 0.002:
                checks.append(f"   {s[0]:6s} {s[1]:9s} {s[2]:20s} {s[3]:6g} /s {s[4]:>2s} bound {s[5]:3s}: smoke "
                              f"{s[6]:.4f}, here {s[7]:.4f} MPa ({100 * s[8]:+.2f} %)")
    stale = [m for m, p in CERT_REFS.items() if os.path.getmtime(p) < os.path.getmtime(LM.NEW_EQ)]
    if stale:
        checks.append("Note: " + ", ".join(f"visco/certificate/refs/nnflow_{m}.json" for m in stale) + " older than "
                      "the branch-A checkpoint (visco/nn_flow/saved/eq_AB_Aseries.pkl): their nrmse_ref, the 'paper' "
                      "NRMSE of section 2, was computed with the former branch A")
    # 2. the lam_v bound
    comp = [(j, r) for (role, *_), (j, r) in by.items() if role == "main" and j["mode"] != "tension"]
    hits = sum(r["bound_hits"] for _, r in comp)
    lv_lo = min(min(np.min(r["lamv1_B"]), np.min(r["lamv1_C"])) for _, r in comp)
    lv_hi = max(max(np.max(r["lamv1_B"]), np.max(r["lamv1_C"])) for _, r in comp)
    dmax = 0.0
    for j, r in comp:
        j2, r2 = by[("check_bound_off", j["model"], j["material"], j["mode"], j["rate"], j["orientation"])]
        for k in ("sigma", "sigma_A", "sigma_B", "sigma_C"):
            dmax = max(dmax, float(np.max(np.abs(r[k] - r2[k]))))
    checks.append(f"lam_v bound, plane strain and uniaxial compression ({len(comp)} AB/NODE runs, bound on as "
                  f"trained): bound hits {hits}; lam_v,1 of B and C stays in [{lv_lo:.3f}, {lv_hi:.3f}], inside "
                  f"[0.2, 1.5]; rerun with the bound off: max |difference| of sigma and of every branch "
                  f"{dmax:.1e} MPa (identical)" + ("" if hits == 0 and dmax == 0.0 else "  <-- CHECK"))
    ten = [(j, r) for (role, *_), (j, r) in by.items() if role == "main" and j["mode"] == "tension"]
    checks.append(f"lam_v bound, tension ({len(ten)} AB/NODE runs, bound off): bound hits "
                  f"{sum(r['bound_hits'] for _, r in ten)}; largest lam_v,1 per material (B / C): " + "; ".join(
                      f"{mat} {max(np.max(r['lamv1_B']) for j, r in ten if j['material'] == mat):.3f} / "
                      f"{max(np.max(r['lamv1_C']) for j, r in ten if j['material'] == mat):.3f}" for mat in MATS) +
                  " (the trained bound is 1.5)")
    for mat in MATS:
        parts = []
        for model in ("AB", "NODE"):
            j, r = by[("check_bound_on", model, mat, "tension", 0.01, 0)]
            j0, r0 = by[("main", model, mat, "tension", 0.01, 0)]
            ip = data[j["dkey"]]["i_peak"]
            parts.append(f"{model} {r['sigma'][ip]:.3f} MPa with the bound ({r['bound_hits']} hits) vs "
                         f"{r0['sigma'][ip]:.3f} without")
        checks.append(f"   tension 0 deg 0.01 /s, {mat}, sigma at the peak strain: " + "; ".join(parts))
    node_t = [(j, r) for j, r in ten if j["model"] == "NODE"]
    for mat in MATS:
        bi = max(r["I1e_B_max_m3"] for j, r in node_t if j["material"] == mat)
        ci = max(r["I1e_C_max_m3"] for j, r in node_t if j["material"] == mat)
        trb, trc = NODE_I1E_TRAIN[mat]
        checks.append(f"   NODE springs in tension (bound off), {mat}: I1e - 3 up to B {bi:.3g}, C {ci:.3g} "
                      f"(training: {mat} B {trb:.3g}, C {trc:.3g}; all materials B 3.06, C 5.07e-3)")
    if errors:
        checks.append(f"RUN ERRORS: {len(errors)}")

    # ---- summary ----------------------------------------------------------------------------------------------------
    get = {(r["role"], r["model"], r["material"], r["mode"], r["rate_per_s"], r["orientation_deg"]): r
           for r in rows.values()}
    L = []
    L.append("Predictions of the plane-strain and tension data of Shen and Boyce (2026; workbooks of 23 Nov 2026), "
             "no retraining")
    L.append(f"predict_newdata.py, {time.strftime('%d %b %Y %H:%M')}; {len(results)} runs on {a.workers} workers")
    L.append("")
    L.append("== Settings")
    L += ["   " + s for s in settings_lines()]
    L.append("")
    L.append("== 1. Model / data at the data's peak strain | loading NRMSE (true stress, vs the mean curve) | fraction "
             "of the loading rows inside the min-max envelope")
    L.append("   AB = our visco, B/C springs Arruda-Boyce; NODE = B/C springs NODE (A the same in both). Tension: lam_v "
             "bound off, 0.01 /s.")
    hdr = (f"   {'material':9s} {'test':22s} {'eps':>6s} {'data':>7s} | {'AB':>5s} {'NODE':>5s} | "
           f"{'AB':>6s} {'NODE':>6s} | {'AB':>4s} {'NODE':>4s}")
    L.append(hdr)
    L.append(f"   {'':9s} {'':22s} {'peak':>6s} {'[MPa]':>7s} | {'model/data':^11s} | {'NRMSE load':^13s} | "
             f"{'in envelope':^9s}")
    tests = []
    for mat in MATS:
        for r in (0.01, 0.001):
            tests.append((mat, "plane_strain", r, "", f"plane strain {r:g} /s"))
        for o in (0, 45, 90):
            tests.append((mat, "tension", 0.01, o, f"tension {o} deg"))
        for r in (0.01, 0.001):
            tests.append((mat, "uniaxial_compression", r, "", f"UC training {r:g} /s"))
    for mat, mode, rate, o, lab in tests:
        rr = [get.get(("main", m, mat, mode, rate, o)) for m in MODELS]
        d0 = rr[0]
        L.append(f"   {mat:9s} {lab:22s} {d0['eps_peak_data']:6.3f} {d0['sigma_peak_data']:7.3f} | " +
                 " ".join(f"{x['model_over_data_peak']:5.3f}" for x in rr) + " | " +
                 " ".join(f"{x['nrmse_load']:6.4f}" for x in rr) + " | " +
                 " ".join(fmt(x["frac_in_envelope"], "{:4.2f}").rjust(4) for x in rr))
    L.append("")
    L.append("== 2. Training curves (our uniaxial compression data): whole-curve NRMSE on P11 (the notebooks' and the "
             "paper's metric) here vs the paper (visco/certificate/refs, nrmse_ref)")
    for mat in MATS:
        for r in (0.01, 0.001):
            parts = []
            for m in MODELS:
                x = get[("main", m, mat, "uniaxial_compression", r, "")]
                parts.append(f"{m} {x['nrmse_whole_P11']:.5f} (paper {x['nrmse_whole_P11_paper']:.5f}, "
                             f"diff {x['nrmse_whole_P11'] - x['nrmse_whole_P11_paper']:+.1e})")
            L.append(f"   {mat:9s} {r:5g} /s: " + "; ".join(parts))
    L.append("")
    L.append("== 3. Tension rate bracket, 0 deg paths: model / data at the peak strain (lam_v bound off)")
    L.append(f"   {'material':9s} {'model':6s} " + " ".join(f"{r:>7g}" for r in BRACKET_RATES) + "   /s")
    for mat in MATS:
        for m in MODELS:
            vals = [get[("main", m, mat, "tension", r, 0)]["model_over_data_peak"] for r in BRACKET_RATES]
            L.append(f"   {mat:9s} {m:6s} " + " ".join(f"{v:7.3f}" for v in vals))
    L.append("")
    L.append("== 4. Unloading: model zero-stress strain vs the data's end strain | unloading NRMSE (model stress >= 0, "
             "/ loading range) | model stress at the data's end [MPa]")
    L.append(f"   {'material':9s} {'test':22s} {'data':>6s} | {'AB':>6s} {'NODE':>6s} | {'AB':>6s} {'NODE':>6s} | "
             f"{'AB':>7s} {'NODE':>7s}")
    for mat, mode, rate, o, lab in tests:
        rr = [get[("main", m, mat, mode, rate, o)] for m in MODELS]
        L.append(f"   {mat:9s} {lab:22s} {rr[0]['eps_end_data']:6.3f} | " +
                 " ".join(fmt(x["eps_zero_model"]).rjust(6) for x in rr) + " | " +
                 " ".join(fmt(x["nrmse_unload"], "{:.4f}").rjust(6) for x in rr) + " | " +
                 " ".join(f"{x['sigma_end_model']:7.3f}" for x in rr))
    L.append("")
    L.append("== 5. Checks")
    L += ["   " + c for c in checks]
    L.append("")
    L.append(f"Run time: {t_runs:.0f} s for the {len(results)} runs, {time.time() - T0:.0f} s in all. Runs per set: " +
             ", ".join(f"{s} {sum(1 for j in jobs if j['set'] == s)}" for s in
                       ("plane_strain", "tension", "tension_bracket", "uc_training")) + " (incl. the check runs)")
    rel = lambda p: os.path.relpath(p, HERE).replace(os.sep, "/")       # paths relative to loading_scenarios/
    L.append(f"Outputs: {rel(OUT_NPZ)}, {rel(OUT_METRICS)} ({len(dfm)} rows), {rel(OUT_BRACKET)}, {rel(OUT_SUMMARY)}")
    txt = "\n".join(L) + "\n"
    with open(OUT_SUMMARY, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt)
    print(txt, flush=True)


if __name__ == "__main__":
    main()
