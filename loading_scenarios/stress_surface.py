"""Stress surface of our visco model over the states of deformation between uniaxial and plane-strain loading, in
compression and in tension, at 0.01 /s, with the measured loading paths drawn on it and coloured by their error
(24 Nov 2026). Nothing is trained; checkpoints, data and the project
modules are only read.

The surface
  * Model: our visco model (nn_flow BB3, A + B + C; B and C of 4 Nov 2026, branch A of 27 Dec 2026) with NODE springs
    (ls_node.ModelNODE; drawn) and with AB springs (ls_models.Model; in the npz and in check 7). Branch A is the same
    in both.
  * Paths: monotonic PROPORTIONAL (radial) loading from the undeformed state in the principal log-strain plane,
    eps(s) = s (eps1, eps2), eps3 = -eps1 - eps2, lam = exp(eps), free face sigma3 = 0 (ls_models.simulate, mode
    "biaxial", lam2 given), on the engineering clock |d lam1/dt| = 0.01 /s (ls_models.clock; the clock of our training
    data). sigma11 = P11 lam1 (true stress, compression negative); sigma22 = P22 lam2.
  * Coordinates: eps1 (the loading direction; < 0 compression, > 0 tension) and the lateral strain ratio
    nu = -eps2/eps1 in [0, 1/2]. nu = 1/2 is uniaxial loading (lam2 = lam3, both lateral faces free): our compression
    training test and the tension test. nu = 0 is plane strain (lam2 = 1): the channel die in compression, planar
    tension of a wide strip in tension. In the (eps1, eps2) plane every nu is a ray through the origin, so the grid is the
    fan between the uniaxial and the plane-strain directions, on both sides. nu is a Lode-type coordinate: the strain
    Lode parameter of a ray is |mu| = 3 nu / (2 - nu) (1 uniaxial, 0 plane strain). On every ray direction 1 carries the
    largest |strain|, which is why the clock runs on lam1, as in the tests (all driven along 1).
  * Grid: 21 rays, nu = 0, 0.025, ..., 0.5. Along a ray: compression at 441 + 20 base samples, u = |eps1| / |eps1_end|
    (equal steps, plus steps of 0.001 up to u = 0.02 for the knee near the origin); tension at 249 + 16 base samples of
    eps1 (equal steps to 0.62, plus steps of 0.001 up to 0.02). The three rays that carry data also hold every strain of
    their data rows (inserted samples), so the surface is evaluated there without interpolation (check 1). A ray is ONE
    simulation from the undeformed state: on a monotonic proportional ray the state at an intermediate sample is the end
    point of the shorter ray (same path, same clock), so every sample is the end point of its own radial path (check 3).
  * Extent. Tension: eps1 = 0.62 on every ray (beyond the largest tension strain of the tests). Compression: up to the
    largest I1 of our training curves of the material at the four rates, 0.001-0.5 /s (the range in which the springs
    were trained): A30 6.048, A70 6.458, A95 6.330, i.e. eps1 = -1.088 / -1.157 / -1.136 on the uniaxial ray and
    -0.789 / -0.831 / -0.818 on the plane-strain ray. The plane-strain ray cannot go to -1.1: there I1 = 10.1, beyond
    the locking I1 = 3 N_A of branch A (8.9 for A30, 7.2 for A70 and 7.1 for A95, at eps1 = -1.03, -0.90 and -0.89 on
    that ray). The surface covers every measured path (compression to 1.054 / 1.103 / 1.134).
  * lam_v bound (ls_models.X_LO, X_HI): as trained (ln 0.2, ln 1.5) on the compression rays, off (ln 1e-3, ln 1e3) on the
    tension rays, the decision of 23 Nov (predict_newdata.BOUND_ON / BOUND_OFF); it never acts in compression (check 5).

The measured paths (figure panels a-c)
  * The loading branches at 0.01 /s, kept rows (ls_newdata): our uniaxial compression training curve (nu = 1/2,
    eps1 < 0), plane strain (nu = 0, mean curve), tension 0, 45 and 90 deg (nu = 1/2, eps1 > 0, mean curves). Drawn as
    thick lines (tubes) at the MEASURED true stress, coloured by |model - data| in MPa, model = the NODE model driven
    along that data path (results/newdata_predictions.npz, predict_newdata.py), on one logarithmic colour bar shared by
    the three materials (values below 0.01 MPa take the lowest colour). The NODE model along the same path is the
    dashed line; it lies on the edge of the surface (check 1). Panel number: RMSE [MPa] of the NODE model over the five
    curves of the material, each curve weighted equally (the compression curve resampled, below).

Panel (d): box plots of the loading error of AB and NODE (the runs of predict_newdata.py), grouped by test type
  (compression = training, plane strain, tension), one colour per model (NODE near-black and AB purple as in the
  paper's Fig. 5), the three materials pooled, the same 15 curves as panels a-c:
  |model - data| at every kept loading row / (max - min of that data curve), in %, the pointwise error whose RMS is
  the loading NRMSE of results/newdata_metrics.csv. The compression training curves hold 241-1131 loading rows; they
  are resampled to 201 points equally spaced in strain (data and model linearly), as the plane-strain and tension blocks
  hold 201, so every curve weighs the same. Boxes: quartiles and median; whiskers: 5th and 95th percentiles; no
  outliers drawn. Normalized, not MPa: pooled over materials whose stresses differ 30-fold, boxes in MPa would show the
  material's stress level, not the model.

Checks (printed and stored in the npz as checks_json; summary_lines holds the text)
  1. The surface on the data rays (nu = 1/2 compression and tension, nu = 0 compression), read at the inserted data
     strains, against the model driven along the data paths (newdata_predictions.npz), NODE and AB.
  2. Mode "biaxial" along each data path itself (lam2 = lam1^-1/2 or 1, all rows, loading and unloading) against the
     same npz runs (modes "uniaxial" and "plane_strain").
  3. End points: short rays (nu = 0.25, their own 151 / 101 samples) to an intermediate sample of the long rays.
  4. sigma22 = 0 on the uniaxial rays (both lateral faces free); sigma22 on the plane-strain ray against the npz
     die-wall stress.
  5. lam_v bound: hits on the compression rays (bound on); largest lam_v,1 of B and C on the tension rays (bound off).
  6. NODE springs: largest I1e - 3 of B and C on the grid against their training range (predict_newdata).
  7. AB against NODE on the grid.
  8. Small strain: short rays (41 samples) to |eps1| = 1e-5, 1e-4, 1e-3, 1e-2, nu = 0 and 1/2, both signs. A linear
     viscoelastic, isotropic, incompressible solid under the same eps1(t) gives plane strain / uniaxial = 4/3 and
     uniaxial tension / compression = -1, so both ratios must reach these values as eps1 -> 0; how far from 0 they
     hold measures the model's own nonlinearity.
  9. Shape: sigma11 monotonic along every ray; |sigma11| at fixed eps1 decreasing from plane strain to uniaxial.

Writes (only these): results/stress_surface.npz, figures/analysis/stress_surface.png
  npz keys: "nu" (21,); "grid|<NODE|AB>|<material>|<eps1|eps2|sigma11|sigma22>" (n_rows, 21): rows from the compression
  end (base samples, u = 1 -> 0) through the origin to the tension end (eps1 = 0.62), columns nu (eps2 = -nu eps1);
  "grid|<model>|<material>|<I1_cap|n_compression_rows>"; "ray|<model>|<material>|<C|T>|<nu0|nu0.5>|<eps1|sigma11|
  sigma22>" the three data rays with every sample (base and inserted); "data|<material>|<test>|<eps1|sigma>" the kept
  loading rows (signed true stress); "err|<AB|NODE>|<material>|<test>|<model|mpa|pct>"; "box|<model>|<group>";
  "panel_rmse_json", "settings_json", "checks_json", "caption" (the figure caption, FIG_CAPTION; added 24 Nov 2026:
  the plotted coordinates are (eps1, -eps2/eps1) and the whiskers the 5th-95th percentiles). Tests:
  compression, plane strain, tension 0, tension 45, tension 90; groups: compression, plane strain, tension.
Run: py -3.13 -B stress_surface.py [--workers 8] [--plot-only] [--no-figure]   (about 1-2 min on 8 workers; --plot-only
     redraws the figure from the npz, --no-figure writes the npz only)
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
from scipy.interpolate import PchipInterpolator  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

import ls_newdata as ND  # noqa: E402
import predict_newdata as PN  # noqa: E402  (bounds, the I1e tracker; its main() is not run)

RESULTS = os.path.join(HERE, "results")
OUT_NPZ = os.path.join(RESULTS, "stress_surface.npz")
OUT_PNG = os.path.join(HERE, "figures", "analysis", "stress_surface.png")
PRED_NPZ = os.path.join(RESULTS, "newdata_predictions.npz")

MATS = ("A30 Black", "A70 Black", "A95 Grey")
GRID_MODELS = ("NODE", "AB")                  # NODE drawn; AB in the npz and check 7
ERR_MODELS = ("AB", "NODE")                   # panel (d)
RATE = 0.01
TRAIN_RATES = (0.001, 0.01, 0.1, 0.5)         # every rate of our training curves: the trained range of I1
NU = np.round(np.linspace(0.0, 0.5, 21), 10)  # lateral strain ratio -eps2/eps1
EPS_T = 0.62                                  # tension end of every ray
N_BOX = 201                                   # points per compression curve in panel (d), as the data blocks
NU_CHECK, U_CHECK, E_CHECK = 0.25, 0.5, 0.31  # check 3: ray and intermediate point (compression u, tension eps1)
SMALL = (1e-5, 1e-4, 1e-3, 1e-2)              # check 8: |eps1| at the end of the short rays
# the five measured curves of every material: (label, mode, orientation, nu)
TESTS = (("compression", "uniaxial_compression", None, 0.5),
         ("plane strain", "plane_strain", None, 0.0),
         ("tension 0", "tension", 0, 0.5),
         ("tension 45", "tension", 45, 0.5),
         ("tension 90", "tension", 90, 0.5))
GROUP = {"compression": "compression", "plane strain": "plane strain", "tension 0": "tension",
         "tension 45": "tension", "tension 90": "tension"}
GROUPS = ("compression", "plane strain", "tension")


def _merge(*arrays, tol=1e-12):
    """Sorted union of non-negative sample arrays; values closer than tol to the previous one are dropped."""
    a = np.sort(np.concatenate([np.asarray(x, float) for x in arrays]))
    return a[np.r_[True, np.diff(a) > tol]]


U_C = _merge(np.linspace(0.0, 1.0, 441), np.linspace(0.0, 0.02, 21))     # compression: |eps1| / |eps1_end|
E_T = _merge(np.linspace(0.0, EPS_T, 249), np.linspace(0.0, 0.02, 21))   # tension: eps1

SETTINGS = {
    "script": "loading_scenarios/stress_surface.py (24 Nov 2026)",
    "question": "the stress of our model over the states of deformation between uniaxial and plane "
                "strain at 0.01 /s, compression and tension, with the measured loading paths coloured by their error",
    "retraining": "none",
    "models": "NODE = ls_node.ModelNODE (drawn); AB = ls_models.Model (npz, check 7); panel d: the runs of both in "
              "results/newdata_predictions.npz",
    "paths": "proportional from the undeformed state: eps(s) = s (eps1, -nu eps1), eps3 = -eps1 (1 - nu), "
             "lam = exp(eps), sigma3 = 0 (ls_models.simulate mode 'biaxial')",
    "coordinates": "eps1 (loading direction, compression < 0) and nu = -eps2/eps1 in [0, 0.5]; nu 0.5 uniaxial, 0 plane "
                   "strain; strain Lode parameter |mu| = 3 nu / (2 - nu)",
    "clock": "engineering, |d lam1/dt| = 0.01 /s (ls_models.clock)",
    "grid": f"nu = 0, 0.025, ..., 0.5 (21 rays); base samples {len(U_C)} per compression ray (u = |eps1|/|eps1_end|) "
            f"and {len(E_T)} per tension ray (eps1); the data rays also hold the strains of their data rows; each "
            "sample is the end point of its radial path (monotonic ray)",
    "extent": f"tension to eps1 = {EPS_T}; compression to I1 = the largest I1 of our training curves of the material "
              "at 0.001-0.5 /s",
    "lam_v bound": "on (ln 0.2, ln 1.5) on compression rays, off (ln 1e-3, ln 1e3) on tension rays",
    "integration": "ls_models.simulate: Radau on every sample interval, rtol 1e-9, atol 1e-11, lam1 and lam2 linear "
                   "in t between samples",
    "stress": "true stress sigma11 = P11 lam1, signed (compression negative); sigma22 = P22 lam2",
    "data": "loading branches, kept rows (ls_newdata): training uniaxial compression 0.01 /s; plane strain 0.01 /s "
            "(mean); tension 0/45/90 deg 0.01 /s (mean)",
    "error colour": "|model - data| [MPa], model = NODE along the data path (newdata_predictions.npz), log scale "
                    "0.01-10 MPa shared by the three materials",
    "panel d": "|model - data| / (max - min of the data loading curve) [%], pooled over A30, A70, A95; compression "
               f"curves resampled to {N_BOX} points equally spaced in strain; boxes quartiles, whiskers 5th-95th "
               "percentiles",
}

# the caption of figures/analysis/stress_surface.png (added 24 Nov 2026: the plotted
# coordinates are (eps1, -eps2/eps1), not (eps1, eps2); the whiskers are the 5th and 95th percentiles)
FIG_CAPTION = (
    "Stress surface of our visco model with NODE springs at 0.01 s-1 (engineering clock): the true stress sigma11 "
    "along proportional paths from the undeformed state, plotted over the coordinates (eps1, -eps2/eps1), where eps1 "
    "is the true strain along the loading direction (negative in compression) and -eps2/eps1 the lateral strain "
    "ratio, 1/2 in uniaxial loading and 0 in plane strain (lam2 = 1); sigma3 = 0. (a)-(c) A30, A70 and A95: the "
    "measured loading paths at 0.01 s-1 (our uniaxial compression training curve, plane strain, and tension at 0, 45 "
    "and 90 deg), drawn at the measured stress and coloured by |NODE model - data| (MPa, one logarithmic scale); "
    "dashed: the NODE model along the same paths. Panel number: RMSE of the NODE model over the five curves of the "
    "material, in MPa, so it cannot be compared across materials, whose stresses differ about 30-fold. (d) Pointwise "
    "loading error |model - data| over the range of each data curve, pooled over the three materials, for the AB "
    "and NODE models; boxes: quartiles and median; whiskers: 5th-95th percentiles; no outliers drawn.")


# ---- grid geometry ----------------------------------------------------------------------------------------------------
def I1_of(e1, nu):
    """I1 at the point (eps1, eps2 = -nu eps1, eps3 = -eps1 - eps2) of a proportional path."""
    e2 = -nu * e1
    return math.exp(2.0 * e1) + math.exp(2.0 * e2) + math.exp(-2.0 * (e1 + e2))


def training_I1_max(material):
    """Largest I1 of our uniaxial compression training curves of the material, all four rates."""
    out = 0.0
    for r in TRAIN_RATES:
        lam = float(np.min(ND.training_uc(material, r)["lam"]))
        out = max(out, lam * lam + 2.0 / lam)
    return out


def compression_end(nu, cap):
    """eps1 < 0 where the compression ray of ratio nu reaches I1 = cap."""
    return brentq(lambda e: I1_of(e, nu) - cap, -3.0, -1e-9, xtol=1e-14)


def ray_samples(side, nu, cap, extra=None):
    """eps1 along one ray from 0 to its end (signed) and the indices of the base samples in it. extra: strains to
    insert (the data rows of a data ray), any sign."""
    a_base = U_C * abs(compression_end(nu, cap)) if side == "C" else E_T
    a = a_base if extra is None else _merge(a_base, np.abs(np.asarray(extra, float)))
    ib = np.searchsorted(a, a_base - 1e-12)
    if np.any(np.abs(a[ib] - a_base) > 1e-11):
        raise ValueError("base sample lost in the merge")
    if a[-1] > a_base[-1] + 1e-12:
        raise ValueError(f"inserted strain {a[-1]:.4f} beyond the ray's end {a_base[-1]:.4f}")
    return (-a if side == "C" else a), ib


# ---- one simulation (worker) ------------------------------------------------------------------------------------------
_CACHE = {}


def _model(kind, material):
    key = (kind, material)
    if key not in _CACHE:
        import ls_models as LM
        if kind == "AB":
            _CACHE[key] = LM.Model(material)
        elif kind == "NODE":
            import ls_node as LN
            _CACHE[key] = LN.ModelNODE(material)
        else:
            raise ValueError(kind)
    return _CACHE[key]


def run_job(job):
    """ls_models.simulate (mode 'biaxial') with the lam_v bound of the job and the largest I1e of the B and C springs
    recorded."""
    t0 = time.perf_counter()
    lam1, t = np.asarray(job["lam1"], float), np.asarray(job["t"], float)
    import ls_models as LM
    m = _model(job["model"], job["material"])
    lam2 = np.asarray(job["lam2"], float)
    springs = (m.B.spring, m.C.spring)
    m.B.spring, m.C.spring = PN._TrackI1(springs[0]), PN._TrackI1(springs[1])
    keep = (LM.X_LO, LM.X_HI)
    try:
        LM.X_LO, LM.X_HI = PN.BOUND_OFF if job["bound"] == "off" else PN.BOUND_ON
        out = LM.simulate(m, lam1, t, "biaxial", lam2=lam2)
        i1b, i1c = m.B.spring.hi - 3.0, m.C.spring.hi - 3.0
    finally:
        LM.X_LO, LM.X_HI = keep
        m.B.spring, m.C.spring = springs
    return dict(id=job["id"], sigma11=out["P_total"] * lam1, sigma22=out["P22_total"] * lam2,
                lamv1_B=out["lamv1_B"], lamv1_C=out["lamv1_C"], bound_hits=int(out["bound_hits"]),
                I1e_B_max_m3=float(i1b), I1e_C_max_m3=float(i1c), run_s=time.perf_counter() - t0)


# ---- data and the model runs of predict_newdata -----------------------------------------------------------------------
class Pred:
    """Model curves of results/newdata_predictions.npz, signed (compression negative)."""

    def __init__(self, path=PRED_NPZ):
        self.d = np.load(path)
        self.index = {e["name"]: e for e in json.loads(str(self.d["index_json"]))}

    def get(self, model, material, mode, rate, orientation=None):
        name = f"{model}|{ND.curve_key(material, mode, rate, orientation)}"
        e = self.index[name]
        if e["lam_v_bound"] != ("off" if mode == "tension" else "on"):
            raise ValueError(f"{name}: lam_v bound {e['lam_v_bound']}")
        if mode == "tension" and e["set"] != "tension":
            raise ValueError(f"{name}: set {e['set']}")
        sgn = 1.0 if mode == "tension" else -1.0
        out = dict(lam1=self.d[f"{name}|lam1"], t=self.d[f"{name}|t"], sigma=sgn * self.d[f"{name}|sigma_true_model"],
                   branch=self.d[f"{name}|branch"].astype(str))
        if f"{name}|sigma22_true_model" in self.d:
            out["sigma22"] = sgn * self.d[f"{name}|sigma22_true_model"]
        return out


def data_curve(material, mode, orientation):
    """The measured curve at 0.01 /s: every row (lam1, lam2, t as the npz runs used them), the signed true stress and
    the mask of the kept loading rows."""
    if mode == "uniaxial_compression":
        c = ND.training_uc(material, RATE)
        lam1, t, sig = c["lam"], c["t"], c["P11"] * c["lam"]                # signed (negative)
        L = (c["branch"] == "loading") & c["keep"]
    else:
        b = ND.block(material, mode, RATE, orientation)
        lam1, t = b["lam1"], b["t"]
        sig = (1.0 if mode == "tension" else -1.0) * b["sigma_mean"]
        L = (b["branch"] == "loading") & b["keep"]
    lam2 = np.ones_like(lam1) if mode == "plane_strain" else lam1 ** -0.5
    return dict(lam1=lam1, lam2=lam2, t=t, sigma=sig, L=L, eps1=np.log(lam1))


def resample_loading(eps1, s_data, s_model, n=N_BOX):
    """Data and model on n points equally spaced in |eps1| from the first to the last loading row (linear)."""
    a = np.abs(eps1)
    order = np.argsort(a, kind="mergesort")
    a, sd, sm = a[order], s_data[order], s_model[order]
    k = np.r_[True, np.diff(a) > 0]
    g = np.linspace(a[k][0], a[k][-1], n)
    return g, np.interp(g, a[k], sd[k]), np.interp(g, a[k], sm[k])


def data_strains(material):
    """Strains inserted in the data rays: {(side, nu): eps1 of the kept loading rows}."""
    out = {}
    for lab, mode, o, nu in TESTS:
        d = data_curve(material, mode, o)
        side = "T" if mode == "tension" else "C"
        out.setdefault((side, nu), []).append(d["eps1"][d["L"]])
    return {k: np.concatenate(v) for k, v in out.items()}


# ---- the computation --------------------------------------------------------------------------------------------------
def build_jobs(caps, pred, extras):
    import ls_models as LM
    jobs = []

    def add(kind, **kw):
        jobs.append(dict(id=len(jobs), kind=kind, **kw))

    for model in GRID_MODELS:
        for mat in MATS:
            for j, nu in enumerate(NU):
                for side in ("C", "T"):
                    e1, ib = ray_samples(side, nu, caps[mat], extras[mat].get((side, float(nu))))
                    lam1 = np.exp(e1)
                    add("grid", model=model, material=mat, side=side, j=j, nu=float(nu), eps1=e1, ib=ib, lam1=lam1,
                        lam2=np.exp(-nu * e1), t=LM.clock(lam1, RATE), bound="on" if side == "C" else "off")
            # check 2: mode "biaxial" along the data paths themselves (all rows, the npz runs' lam1 and t)
            for lab, mode, o, nu in TESTS:
                p = pred.get(model, mat, mode, RATE, o)
                lam1 = np.asarray(p["lam1"], float)
                lam2 = np.ones_like(lam1) if mode == "plane_strain" else lam1 ** -0.5
                add("datapath", model=model, material=mat, test=lab, lam1=lam1, lam2=lam2, t=np.asarray(p["t"]),
                    bound="off" if mode == "tension" else "on")
            # check 3: short rays at nu = NU_CHECK to an intermediate base sample of the long rays, their own sampling
            for side, n in (("C", 151), ("T", 101)):
                e_all, ib = ray_samples(side, NU_CHECK, caps[mat])
                base = e_all[ib]
                k = int(np.argmin(np.abs(np.abs(base) - (U_CHECK * abs(base[-1]) if side == "C" else E_CHECK))))
                e1 = np.linspace(0.0, float(base[k]), n)
                lam1 = np.exp(e1)
                add("endpoint", model=model, material=mat, side=side, k=k, lam1=lam1, lam2=np.exp(-NU_CHECK * e1),
                    t=LM.clock(lam1, RATE), bound="on" if side == "C" else "off")
            # check 8: short rays to |eps1| = SMALL, 41 samples each, plane strain and uniaxial, both signs
            for e_max in SMALL:
                for sgn in (-1.0, 1.0):
                    for nu in (0.0, 0.5):
                        e1 = sgn * np.linspace(0.0, e_max, 41)
                        lam1 = np.exp(e1)
                        add("small", model=model, material=mat, eps=e_max, sgn=sgn, nu=nu, lam1=lam1,
                            lam2=np.exp(-nu * e1), t=LM.clock(lam1, RATE), bound="on" if sgn < 0 else "off")
    return jobs


def _ray(res, jobs, model, mat, side, j):
    js = [x for x in jobs if x["kind"] == "grid" and x["model"] == model and x["material"] == mat
          and x["side"] == side and x["j"] == j]
    if len(js) != 1:
        raise KeyError((model, mat, side, j))
    return js[0], res[js[0]["id"]]


def compute(workers):
    T0 = time.time()
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    import ls_models as LM
    assert (LM.X_LO, LM.X_HI) == PN.BOUND_ON, "ls_models bound differs from the trained [0.2, 1.5]"
    pred = Pred()
    caps = {m: training_I1_max(m) for m in MATS}
    extras = {m: data_strains(m) for m in MATS}
    jobs = build_jobs(caps, pred, extras)
    by_id = {j["id"]: j for j in jobs}
    order = sorted(jobs, key=lambda j: (j["model"] != "NODE", -len(j["lam1"])))
    res, errors = {}, []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_job, j): j["id"] for j in order}
        for f in as_completed(futs):
            j = by_id[futs[f]]
            try:
                res[j["id"]] = f.result()
            except Exception as e:                                   # report, do not hide
                errors.append(f"{j['kind']} {j['model']} {j['material']} {j.get('side', '')} {j.get('nu', '')} "
                              f"{j.get('test', '')}: {type(e).__name__}: {e}")
    if errors:
        raise RuntimeError("runs failed:\n" + "\n".join(errors))
    t_runs = time.time() - T0

    # ---- the grid: base samples of every ray, compression end -> origin -> tension end -------------------------------
    arrays = {"nu": NU}
    for model in GRID_MODELS:
        for mat in MATS:
            cols = {k: [] for k in ("eps1", "sigma11", "sigma22")}
            for j, nu in enumerate(NU):
                jc, rc = _ray(res, jobs, model, mat, "C", j)
                jt, rt = _ray(res, jobs, model, mat, "T", j)
                for k, (vc, vt) in {"eps1": (jc["eps1"], jt["eps1"]), "sigma11": (rc["sigma11"], rt["sigma11"]),
                                    "sigma22": (rc["sigma22"], rt["sigma22"])}.items():
                    c, t_ = vc[jc["ib"]], vt[jt["ib"]]
                    cols[k].append(np.r_[c[::-1], t_[1:]])
            pre = f"grid|{model}|{mat}"
            for k, v in cols.items():
                arrays[f"{pre}|{k}"] = np.column_stack(v)
            arrays[f"{pre}|eps2"] = -NU[None, :] * arrays[f"{pre}|eps1"]
            arrays[f"{pre}|I1_cap"] = np.array(caps[mat])
            arrays[f"{pre}|n_compression_rows"] = np.array(len(U_C))
            for side, nu, tag in (("C", 0.5, "nu0.5"), ("C", 0.0, "nu0"), ("T", 0.5, "nu0.5")):
                j = int(np.argmin(np.abs(NU - nu)))
                jj, rr = _ray(res, jobs, model, mat, side, j)
                for k in ("sigma11", "sigma22"):
                    arrays[f"ray|{model}|{mat}|{side}|{tag}|{k}"] = rr[k]
                arrays[f"ray|{model}|{mat}|{side}|{tag}|eps1"] = jj["eps1"]

    # ---- errors along the measured paths (tubes, panel numbers, panel d) ---------------------------------------------
    box = {(m, g): [] for m in ERR_MODELS for g in GROUPS}
    panel_rmse, per_curve = {}, []
    for mat in MATS:
        sq = []
        for lab, mode, o, nu in TESTS:
            d = data_curve(mat, mode, o)
            L = d["L"]
            pre = f"data|{mat}|{lab}"
            arrays[f"{pre}|eps1"], arrays[f"{pre}|sigma"] = d["eps1"][L], d["sigma"][L]
            rng = float(np.max(d["sigma"][L]) - np.min(d["sigma"][L]))
            for model in ERR_MODELS:
                p = pred.get(model, mat, mode, RATE, o)
                if not np.array_equal(np.asarray(p["lam1"], float), np.asarray(d["lam1"], float)):
                    raise ValueError(f"{model} {mat} {lab}: the npz path differs from the data rows")
                err = np.abs(p["sigma"][L] - d["sigma"][L])
                arrays[f"err|{model}|{mat}|{lab}|model"] = p["sigma"][L]
                arrays[f"err|{model}|{mat}|{lab}|mpa"] = err
                arrays[f"err|{model}|{mat}|{lab}|pct"] = 100.0 * err / rng
                if mode == "uniaxial_compression":
                    _, sd, sm = resample_loading(d["eps1"][L], d["sigma"][L], p["sigma"][L])
                    e_box = np.abs(sm - sd)
                else:
                    e_box = err
                box[(model, GROUP[lab])].append(100.0 * e_box / rng)
                per_curve.append(dict(model=model, material=mat, test=lab, n=int(L.sum()), range_MPa=rng,
                                      max_MPa=float(err.max()), median_MPa=float(np.median(err)),
                                      rmse_MPa=float(np.sqrt(np.mean(e_box ** 2))),
                                      nrmse_pct=float(100.0 * np.sqrt(np.mean(e_box ** 2)) / rng)))
                if model == "NODE":
                    sq.append(e_box ** 2)
        panel_rmse[mat] = float(np.sqrt(np.mean(np.concatenate(sq))))
    for (model, g), parts in box.items():
        arrays[f"box|{model}|{g}"] = np.concatenate(parts)
    arrays["panel_rmse_json"] = np.array(json.dumps(panel_rmse))

    # ---- checks -----------------------------------------------------------------------------------------------------
    checks, lines = {}, []
    # 1. the surface on the data rays, read at the inserted data strains, vs the model on the data paths
    c1 = []
    for model in GRID_MODELS:
        for mat in MATS:
            for lab, mode, o, nu in TESTS:
                side = "T" if mode == "tension" else "C"
                tag = "nu0.5" if nu == 0.5 else "nu0"
                e_ray = arrays[f"ray|{model}|{mat}|{side}|{tag}|eps1"]
                s_ray = arrays[f"ray|{model}|{mat}|{side}|{tag}|sigma11"]
                d = data_curve(mat, mode, o)
                L = d["L"]
                ed = d["eps1"][L]
                a_ray = np.abs(e_ray)
                k = np.searchsorted(a_ray, np.abs(ed) - 1e-12)
                if np.any(np.abs(a_ray[k] - np.abs(ed)) > 1e-11):
                    raise ValueError(f"{model} {mat} {lab}: a data strain is not a sample of its ray")
                p = pred.get(model, mat, mode, RATE, o)
                diff = s_ray[k] - p["sigma"][L]
                peak = float(np.max(np.abs(d["sigma"][L])))
                far = np.abs(ed) >= 0.02
                i = int(np.argmax(np.abs(diff)))
                c1.append(dict(model=model, material=mat, test=lab, n=int(L.sum()),
                               max_abs_MPa=float(np.max(np.abs(diff))), rel_peak=float(np.max(np.abs(diff)) / peak),
                               at_eps1=float(ed[i]), rel_peak_beyond_0p02=float(np.max(np.abs(diff[far])) / peak),
                               first_eps1=float(ed[0])))
    checks["1_surface_vs_model_on_data_path"] = c1
    w = max(c1, key=lambda r: r["rel_peak"])
    w2 = max(c1, key=lambda r: r["rel_peak_beyond_0p02"])
    lines.append(f"1. Surface on the data rays at the data strains vs the model driven along the data paths (npz), "
                 f"{len(c1)} curves (NODE and AB), {sum(r['n'] for r in c1)} rows: max |difference| / data peak "
                 f"{w['rel_peak']:.1e} ({w['model']} {w['material']} {w['test']}, {w['max_abs_MPa']:.2e} MPa at eps1 "
                 f"{w['at_eps1']:+.4f}); for |eps1| >= 0.02 {w2['rel_peak_beyond_0p02']:.1e} ({w2['model']} "
                 f"{w2['material']} {w2['test']})")
    for r in c1:
        lines.append(f"   {r['model']:4s} {r['material']:9s} {r['test']:12s} n {r['n']:4d} max |diff| "
                     f"{r['max_abs_MPa']:.2e} MPa = {r['rel_peak']:.1e} of the peak (at eps1 {r['at_eps1']:+.4f}); "
                     f"|eps1| >= 0.02: {r['rel_peak_beyond_0p02']:.1e}; path starts at eps1 {r['first_eps1']:+.5f}")
    # 2. mode biaxial along the data paths vs modes uniaxial / plane_strain
    c2 = []
    for j in jobs:
        if j["kind"] != "datapath":
            continue
        lab = j["test"]
        mode, o = next((m, oo) for ll, m, oo, _ in TESTS if ll == lab)
        p = pred.get(j["model"], j["material"], mode, RATE, o)
        diff = res[j["id"]]["sigma11"] - p["sigma"]
        c2.append(dict(model=j["model"], material=j["material"], test=lab, n=len(diff),
                       max_abs_MPa=float(np.max(np.abs(diff))),
                       rel_peak=float(np.max(np.abs(diff)) / np.max(np.abs(p["sigma"])))))
    checks["2_biaxial_mode_on_data_paths"] = c2
    w = max(c2, key=lambda r: r["rel_peak"])
    lines.append(f"2. Mode 'biaxial' along the data paths (all rows, loading and unloading) vs the npz runs in modes "
                 f"'uniaxial' / 'plane_strain', {len(c2)} curves: max |difference| / model peak {w['rel_peak']:.1e} "
                 f"({w['model']} {w['material']} {w['test']}, {w['max_abs_MPa']:.2e} MPa)")
    # 3. end points
    c3 = []
    for j in jobs:
        if j["kind"] != "endpoint":
            continue
        jn = int(np.argmin(np.abs(NU - NU_CHECK)))
        jr, rr = _ray(res, jobs, j["model"], j["material"], j["side"], jn)
        long_val = float(rr["sigma11"][jr["ib"][j["k"]]])
        short_val = float(res[j["id"]]["sigma11"][-1])
        c3.append(dict(model=j["model"], material=j["material"], side=j["side"],
                       eps1=float(jr["eps1"][jr["ib"][j["k"]]]), long=long_val, short=short_val,
                       rel=abs(short_val - long_val) / max(abs(long_val), 1e-12)))
    checks["3_endpoint"] = c3
    w = max(c3, key=lambda r: r["rel"])
    lines.append(f"3. Short rays (nu {NU_CHECK}, 151 / 101 samples of their own) to an intermediate sample of the long "
                 f"rays, {len(c3)} cases: max relative difference of sigma11 {w['rel']:.1e} ({w['model']} "
                 f"{w['material']} {w['side']} at eps1 {w['eps1']:+.3f}: {w['short']:.6f} vs {w['long']:.6f} MPa)")
    # 4. sigma22
    s22u, s22rel, c4ps = 0.0, 0.0, []
    ju, j0 = int(np.argmin(np.abs(NU - 0.5))), int(np.argmin(np.abs(NU - 0.0)))
    for model in GRID_MODELS:
        for mat in MATS:
            S11, S22 = arrays[f"grid|{model}|{mat}|sigma11"], arrays[f"grid|{model}|{mat}|sigma22"]
            s22u = max(s22u, float(np.max(np.abs(S22[:, ju]))))
            s22rel = max(s22rel, float(np.max(np.abs(S22[:, ju])) / np.max(np.abs(S11[:, ju]))))
            e_ray = arrays[f"ray|{model}|{mat}|C|nu0|eps1"]
            s_ray = arrays[f"ray|{model}|{mat}|C|nu0|sigma22"]
            d = data_curve(mat, "plane_strain", None)
            L = d["L"]
            k = np.searchsorted(np.abs(e_ray), np.abs(d["eps1"][L]) - 1e-12)
            p = pred.get(model, mat, "plane_strain", RATE)
            diff = s_ray[k] - p["sigma22"][L]
            c4ps.append(dict(model=model, material=mat, max_abs_MPa=float(np.max(np.abs(diff))),
                             rel=float(np.max(np.abs(diff)) / np.max(np.abs(p["sigma22"][L])))))
    checks["4_sigma22"] = dict(uniaxial_max_abs_MPa=s22u, uniaxial_rel_to_sigma11=s22rel, plane_strain_vs_npz=c4ps)
    w = max(c4ps, key=lambda r: r["rel"])
    lines.append(f"4. sigma22 on the uniaxial rays (lateral faces free): max |sigma22| {s22u:.1e} MPa ({s22rel:.1e} of "
                 f"|sigma11|); plane-strain ray sigma22 at the data strains vs the npz die-wall stress: max relative "
                 f"difference {w['rel']:.1e} ({w['model']} {w['material']}, {w['max_abs_MPa']:.2e} MPa)")
    # 5. the lam_v bound
    grid_runs = [(j, res[j["id"]]) for j in jobs if j["kind"] == "grid"]
    hitsC = sum(r["bound_hits"] for j, r in grid_runs if j["side"] == "C")
    lvc_min = min(min(float(np.min(r["lamv1_B"])), float(np.min(r["lamv1_C"]))) for j, r in grid_runs
                  if j["side"] == "C")
    lvt = {f"{m}|{mat}": (max(float(np.max(r["lamv1_B"])) for j, r in grid_runs if j["side"] == "T"
                              and j["model"] == m and j["material"] == mat),
                          max(float(np.max(r["lamv1_C"])) for j, r in grid_runs if j["side"] == "T"
                              and j["model"] == m and j["material"] == mat)) for m in GRID_MODELS for mat in MATS}
    checks["5_bound"] = dict(compression_hits=hitsC, compression_lamv1_min=lvc_min, tension_lamv1_max_B_C=lvt)
    lines.append(f"5. lam_v bound: {hitsC} hits on the {len(GRID_MODELS) * len(MATS) * len(NU)} compression rays "
                 f"(bound on; lam_v,1 >= {lvc_min:.3f} > 0.2); tension rays (bound off), largest lam_v,1 B / C: " +
                 "; ".join(f"{k} {v[0]:.3f} / {v[1]:.3f}" for k, v in lvt.items()) + " (trained bound 1.5)")
    # 6. NODE I1e range
    c6 = {}
    for mat in MATS:
        rr = [r for j, r in grid_runs if j["model"] == "NODE" and j["material"] == mat]
        c6[mat] = dict(B=max(r["I1e_B_max_m3"] for r in rr), C=max(r["I1e_C_max_m3"] for r in rr),
                       train_B=PN.NODE_I1E_TRAIN[mat][0], train_C=PN.NODE_I1E_TRAIN[mat][1])
    checks["6_node_I1e"] = c6
    lines.append("6. NODE springs, largest I1e - 3 on the grid (training of the material in brackets): " +
                 "; ".join(f"{mat} B {v['B']:.3g} ({v['train_B']:.3g}), C {v['C']:.3g} ({v['train_C']:.3g})"
                           for mat, v in c6.items()))
    # 7. AB vs NODE
    c7 = {}
    for mat in MATS:
        a, n = arrays[f"grid|AB|{mat}|sigma11"], arrays[f"grid|NODE|{mat}|sigma11"]
        dm = float(np.max(np.abs(a - n)))
        c7[mat] = dict(max_abs_MPa=dm, rel=dm / float(np.max(np.abs(n))))
    checks["7_AB_vs_NODE"] = c7
    lines.append("7. AB vs NODE surface: max |difference| / max |sigma11| " +
                 "; ".join(f"{mat} {v['rel']:.3f} ({v['max_abs_MPa']:.3f} MPa)" for mat, v in c7.items()))
    # 8. small strain: plane strain / uniaxial -> 4/3, tension / compression -> -1 (end points of the short rays)
    end = {(j["model"], j["material"], j["eps"], j["sgn"], j["nu"]): float(res[j["id"]]["sigma11"][-1])
           for j in jobs if j["kind"] == "small"}
    c8 = []
    for model in GRID_MODELS:
        for mat in MATS:
            for e in SMALL:
                g = {(s, v): end[(model, mat, e, s, v)] for s in (-1.0, 1.0) for v in (0.0, 0.5)}
                c8.append(dict(model=model, material=mat, eps=e, ps_over_ua_C=g[(-1.0, 0.0)] / g[(-1.0, 0.5)],
                               ps_over_ua_T=g[(1.0, 0.0)] / g[(1.0, 0.5)], t_over_c_ua=g[(1.0, 0.5)] / g[(-1.0, 0.5)]))
    checks["8_small_strain"] = c8
    for e in SMALL:
        rr = [r for r in c8 if r["eps"] == e]
        lo = min(min(r["ps_over_ua_C"], r["ps_over_ua_T"]) for r in rr)
        hi = max(max(r["ps_over_ua_C"], r["ps_over_ua_T"]) for r in rr)
        w = min(rr, key=lambda r: min(r["ps_over_ua_C"], r["ps_over_ua_T"]))
        lines.append(f"8. |eps1| = {e:<6g}: plane strain / uniaxial {lo:.4f} to {hi:.4f} (4/3 = 1.3333; lowest "
                     f"{w['model']} {w['material']}), uniaxial tension / compression "
                     f"{min(r['t_over_c_ua'] for r in rr):.4f} to {max(r['t_over_c_ua'] for r in rr):.4f} (-1); "
                     f"{len(rr)} model x material, compression and tension")
    # 9. shape
    c9 = {}
    for model in GRID_MODELS:
        for mat in MATS:
            E, S = arrays[f"grid|{model}|{mat}|eps1"], arrays[f"grid|{model}|{mat}|sigma11"]
            mono = int(np.sum(np.diff(S, axis=0) <= 0.0))            # rows run from the compression end to tension
            viol, n_cmp = 0, 0
            for e in (-1.0, -0.75, -0.5, -0.25, -0.1, 0.1, 0.25, 0.4, 0.6):
                vals = []
                for j in range(len(NU)):
                    if E[0, j] <= e <= E[-1, j]:
                        vals.append(abs(float(PchipInterpolator(E[:, j], S[:, j])(e))))
                    else:
                        vals.append(np.nan)
                v = np.array(vals)
                v = v[np.isfinite(v)]
                n_cmp += max(len(v) - 1, 0)
                viol += int(np.sum(np.diff(v) >= 0.0))
            c9[f"{model}|{mat}"] = dict(non_increasing_steps_along_rays=mono, nu_order_violations=viol,
                                        nu_order_comparisons=n_cmp)
    checks["9_shape"] = c9
    lines.append("9. sigma11 increasing along every ray (steps that are not, of all grid steps): " +
                 ", ".join(f"{k} {v['non_increasing_steps_along_rays']}" for k, v in c9.items()) +
                 "; |sigma11| decreasing from plane strain to uniaxial at eps1 = -1 ... 0.6 (violations / comparisons): "
                 + ", ".join(f"{k} {v['nu_order_violations']}/{v['nu_order_comparisons']}" for k, v in c9.items()))
    # extent and the numbers of the figure
    ext = {}
    for mat in MATS:
        E = arrays[f"grid|NODE|{mat}|eps1"]
        S = arrays[f"grid|NODE|{mat}|sigma11"]
        ext[mat] = dict(I1_cap=caps[mat], eps1_end_uniaxial=float(E[0, ju]), eps1_end_plane_strain=float(E[0, j0]),
                        sigma11_min_NODE=float(S.min()), sigma11_max_NODE=float(S.max()))
    checks["grid_extent"] = ext
    lines.insert(0, "Grid: " + "; ".join(
        f"{mat} I1 cap {v['I1_cap']:.3f}, compression to eps1 {v['eps1_end_uniaxial']:.4f} (uniaxial) / "
        f"{v['eps1_end_plane_strain']:.4f} (plane strain), NODE sigma11 {v['sigma11_min_NODE']:.2f} to "
        f"{v['sigma11_max_NODE']:.2f} MPa" for mat, v in ext.items()))
    checks["per_curve"] = per_curve
    lines.append("Panel (a)-(c) number, NODE RMSE over the five curves (each weighted equally): " +
                 "; ".join(f"{mat} {v:.4f} MPa" for mat, v in panel_rmse.items()))
    lines.append("Per curve, |model - data| [MPa]: median / max | RMSE | NRMSE [%] (compression resampled to 201 points):")
    for r in per_curve:
        lines.append(f"   {r['model']:6s} {r['material']:9s} {r['test']:12s} {r['median_MPa']:.3f} / {r['max_MPa']:.3f} "
                     f"| {r['rmse_MPa']:.3f} | {r['nrmse_pct']:.1f}")
    lines.append("Panel (d), pooled |model - data| / range [%], median (5th / 25th / 75th / 95th percentile):")
    for model in ERR_MODELS:
        for g in GROUPS:
            v = arrays[f"box|{model}|{g}"]
            q = np.percentile(v, [5, 25, 50, 75, 95])
            lines.append(f"   {model:6s} {g:12s} n {len(v):4d}: median {q[2]:.2f} ({q[0]:.2f} / {q[1]:.2f} / "
                         f"{q[3]:.2f} / {q[4]:.2f})")
    cpu = {k: sum(r["run_s"] for jid, r in res.items() if by_id[jid]["model"] == k) for k in GRID_MODELS}
    lines.append(f"Runs: {len(jobs)} on {workers} workers in {t_runs:.0f} s (CPU time NODE {cpu['NODE']:.0f} s, "
                 f"AB {cpu['AB']:.0f} s)")
    checks["summary_lines"] = lines
    arrays["caption"] = np.array(FIG_CAPTION)
    arrays["settings_json"] = np.array(json.dumps(SETTINGS, indent=1))
    arrays["checks_json"] = np.array(json.dumps(checks, indent=1))
    os.makedirs(RESULTS, exist_ok=True)
    np.savez_compressed(OUT_NPZ, **arrays)
    print("\n".join(lines), flush=True)
    return OUT_NPZ


# ======================================================================================================================
# Figure. Style copied from fig_newdata.py (rcParams, sizes, DARK, darker()); not imported, not edited. Error colour:
# one red hue, light -> dark (the paper's NRMSE heat map, Fig. 5B), logarithmic. Panel (d) model colours: NODE
# near-black and Arruda-Boyce purple as in the paper's Fig. 5.
# ======================================================================================================================
DARK = "#2B2B2B"
ERR_NORM = (0.01, 10.0)                       # MPa, logarithmic
ERR_CMAP_RANGE = (0.20, 0.98)                 # the part of matplotlib's "Reds" used (light salmon -> dark red)
SURF_RGB = np.array([0.80, 0.83, 0.87])       # the model surface: light slate grey, shaded
MESH = "#6E7783"                              # thin lines on the surface
EDGE = "#4A525C"                              # outline of the surface
MODEL_COLOR = {"AB": "#8B72B3", "NODE": "#3F3F3F"}
# contrast against white 4.1:1 (AB) and 10.5:1 (NODE); OKLab distance between them 25.4 (x100); NODE near-black is
# grey by design (the paper's NODE)
MODEL_NAME = {"AB": "AB springs", "NODE": "NODE springs"}
GROUP_LABEL = {"compression": "Compression\n(training)", "plane strain": "Plane\nstrain", "tension": "Tension"}
FS_LABEL, FS_TICK, FS_TITLE, FS_TEXT, FS_LEGEND, FS_LETTER = 12, 11, 12.5, 11, 11, 12.5
LW_TUBE, LW_CASE, LW_MODEL, LS_MODEL = 3.4, 5.0, 1.1, (0, (3.0, 1.8))
ELEV, AZIM = 24.0, -122.0
BOX_ASPECT, ZOOM = (1.75, 0.95, 1.05), 0.90
X_LIM, X_TICKS = (-1.2, 0.65), [-1.0, -0.5, 0.0, 0.5]
Z_LIM = {"A30 Black": (-2.0, 1.0), "A70 Black": (-16.0, 4.0), "A95 Grey": (-55.0, 15.0)}
Z_TICKS = {"A30 Black": [-1, 0, 1], "A70 Black": [-15, -10, -5, 0], "A95 Grey": [-50, -25, 0]}
MESH_NU = (0.1, 0.2, 0.3, 0.4)
MESH_E = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5)
# layout [in]: 3-D axes (x0, y0, w, h); panel (d) axes box; colour bar; text rows
FIG_W, FIG_H = 7.6, 7.45
AX3 = {"A30 Black": (0.30, 3.45, 3.55, 3.30), "A70 Black": (4.00, 3.45, 3.55, 3.30),
       "A95 Grey": (0.30, 0.02, 3.55, 3.30)}
AXD = (4.95, 0.62, 2.40, 2.40)
CBAR = (2.45, 7.11, 3.10, 0.11)
TITLE_Y = {"top": 6.67, "bottom": 3.24}       # panel titles; the number one line below
LETTER_X = {"left": 0.10, "right": 3.80}
# panel (a): direct labels along the measured paths: (curve, eps1 of the anchor on it, side: +1 above, -1 below)
PATH_TEXT = {"compression": ("compression", -0.55, 1), "plane strain": ("plane strain", -0.36, -1),
             "tension": ("tension 0", 0.30, 1)}
PATH_TEXT_GAP = 5.5                           # points between the path and its label


_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def darker_rgb(rgb, dL=0.16):
    """fig_newdata.darker on an sRGB triple: OKLab lightness - dL, hue kept (chroma reduced only to stay in sRGB)."""
    rgb = np.asarray(rgb, float)[:3]
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    L, a, b = _M2 @ np.cbrt(_M1 @ lin)
    for s in np.linspace(1.0, 0.0, 101):
        lin2 = np.linalg.solve(_M1, np.linalg.solve(_M2, np.array([L - dL, a * s, b * s])) ** 3)
        if np.all(lin2 >= -1e-9) and np.all(lin2 <= 1 + 1e-9):
            break
    lin2 = np.clip(lin2, 0.0, 1.0)
    return np.clip(np.where(lin2 <= 0.0031308, 12.92 * lin2, 1.055 * lin2 ** (1 / 2.4) - 0.055), 0, 1)


def _style():
    import matplotlib.pyplot as plt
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


def _err_cmaps():
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    steps = colormaps["Reds"](np.linspace(*ERR_CMAP_RANGE, 64))
    core = LinearSegmentedColormap.from_list("err_red", steps)
    case = LinearSegmentedColormap.from_list("err_red_dark", [darker_rgb(c) for c in steps])
    return core, case, LogNorm(*ERR_NORM)


def _minus(v):
    return f"{v:g}".replace("-", "−")


def _display_grid(Z, model, mat):
    """The surface for drawing: every ray resampled (PCHIP) at 81 + 6 points of u in compression and 37 + 6 points of
    eps1 in tension (extra points near the origin for the knee). Rows run from the compression end to the tension end."""
    E, S = Z[f"grid|{model}|{mat}|eps1"], Z[f"grid|{model}|{mat}|sigma11"]
    nC = int(Z[f"grid|{model}|{mat}|n_compression_rows"])
    u_d = _merge(np.linspace(0.0, 1.0, 81), np.linspace(0.0, 0.03, 7))
    e_d = _merge(np.linspace(0.0, EPS_T, 37), np.linspace(0.0, 0.03, 7))
    X, S2 = [], []
    for j in range(E.shape[1]):
        ec, sc = E[:nC, j][::-1], S[:nC, j][::-1]                   # origin -> compression end
        et, st = E[nC - 1:, j], S[nC - 1:, j]                       # origin -> tension end
        xc = u_d * ec[-1]
        yc = PchipInterpolator(-ec, sc)(-xc)
        yt = PchipInterpolator(et, st)(e_d)
        X.append(np.r_[xc[::-1], e_d[1:]])
        S2.append(np.r_[yc[::-1], yt[1:]])
    X, S2 = np.column_stack(X), np.column_stack(S2)
    Y = np.tile(Z["nu"][None, :], (X.shape[0], 1))
    return X, Y, S2


def _shade(X, Y, S, zlim):
    """Face colours: light slate grey under a soft two-sided light from the viewer's upper left, computed on the
    coordinates as drawn (box aspect)."""
    sx = (X - X_LIM[0]) / (X_LIM[1] - X_LIM[0]) * BOX_ASPECT[0]
    sy = Y / 0.5 * BOX_ASPECT[1]
    sz = (S - zlim[0]) / (zlim[1] - zlim[0]) * BOX_ASPECT[2]
    P = np.stack([sx, sy, sz], axis=-1)
    n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-15
    el, az = math.radians(ELEV + 30.0), math.radians(AZIM - 35.0)
    Ld = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    shade = 0.64 + 0.42 * np.abs(n @ Ld)
    rgb = np.clip(SURF_RGB[None, None, :] * shade[..., None], 0.0, 1.0)
    return np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,))], axis=-1)


def _ray_value(E, S, j, e):
    """sigma11 of ray j at eps1 = e (PCHIP), NaN outside the ray."""
    x, y = E[:, j], S[:, j]
    if not (x[0] <= e <= x[-1]):
        return np.nan
    return float(PchipInterpolator(x, y)(e))


def _surface_panel(ax, Z, mat, cmaps):
    """The NODE surface with thin lines, its outline, and the measured paths. Returns the end point of each path."""
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    core, case, norm = cmaps
    ax.computed_zorder = False                    # draw by zorder: surface, lines on it, paths, model
    X, Y, S = _display_grid(Z, "NODE", mat)
    ax.plot_surface(X, Y, S, facecolors=_shade(X, Y, S, Z_LIM[mat]), shade=False, rstride=1, cstride=1,
                    linewidth=0, antialiased=False, zorder=1)
    E, Sg = Z[f"grid|NODE|{mat}|eps1"], Z[f"grid|NODE|{mat}|sigma11"]
    nu = Z["nu"]
    for v in MESH_NU:
        j = int(np.argmin(np.abs(nu - v)))
        ax.plot(X[:, j], Y[:, j], S[:, j], color=MESH, lw=0.45, alpha=0.75, zorder=2)
    for e0 in MESH_E:
        ys, zs = [], []
        for j in range(len(nu)):
            z = _ray_value(E, Sg, j, e0)
            if np.isfinite(z):
                ys.append(nu[j])
                zs.append(z)
        if len(ys) > 1:
            ax.plot(np.full(len(ys), e0), ys, zs, color=MESH, lw=0.45, alpha=0.75, zorder=2)
    for j in (0, -1):
        ax.plot(X[:, j], Y[:, j], S[:, j], color=EDGE, lw=0.8, zorder=2.2)
    for i in (0, -1):
        ax.plot(X[i, :], Y[i, :], S[i, :], color=EDGE, lw=0.8, zorder=2.2)
    ends = {}
    for k, (lab, mode, o, v) in enumerate(TESTS):
        x, z = Z[f"data|{mat}|{lab}|eps1"], Z[f"data|{mat}|{lab}|sigma"]
        zm, err = Z[f"err|NODE|{mat}|{lab}|model"], Z[f"err|NODE|{mat}|{lab}|mpa"]
        y = np.full_like(x, v)
        pts = np.column_stack([x, y, z])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        e_seg = np.clip(0.5 * (err[:-1] + err[1:]), norm.vmin, norm.vmax)
        zo = 3.0 + 0.1 * k
        ax.add_collection3d(Line3DCollection(segs, colors=case(norm(e_seg)), linewidths=LW_CASE, capstyle="round",
                                             joinstyle="round", zorder=zo))
        ax.add_collection3d(Line3DCollection(segs, colors=core(norm(e_seg)), linewidths=LW_TUBE, capstyle="round",
                                             joinstyle="round", zorder=zo + 0.05))
        ax.plot(x, y, zm, color=DARK, lw=LW_MODEL, ls=LS_MODEL, dash_capstyle="butt", zorder=4.0)
        ends[GROUP[lab]] = (float(x[-1]), float(v), float(z[-1]))
    return ends


def _axes3d_style(ax, mat):
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_box_aspect(BOX_ASPECT, zoom=ZOOM)
    ax.grid(False)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((1.0, 1.0, 1.0, 0.0))
        a.pane.set_edgecolor((1.0, 1.0, 1.0, 0.0))
        a.line.set_linewidth(0.9)
        a.line.set_color("black")
        a._axinfo["tick"]["inward_factor"] = 0.0
        a._axinfo["tick"]["outward_factor"] = 0.25
    zl, zt = Z_LIM[mat], Z_TICKS[mat]
    ax.set_xlim(*X_LIM)
    ax.set_ylim(0.0, 0.5)
    ax.set_zlim(*zl)
    ax.set_xticks(X_TICKS)
    ax.set_xticklabels([_minus(v) for v in X_TICKS])
    ax.set_yticks([0.0, 0.25, 0.5])
    ax.set_yticklabels(["0", "0.25", "0.5"])
    ax.set_zticks(zt)
    ax.set_zticklabels([_minus(v) for v in zt])
    ax.tick_params(axis="both", labelsize=FS_TICK - 0.5, pad=0)
    ax.set_xlabel(r"$\varepsilon_1$", labelpad=1)
    ax.set_ylabel(r"$-\varepsilon_2/\varepsilon_1$", labelpad=3)
    ax.set_zlabel(r"$\sigma_{11}$ [MPa]", labelpad=3)


def _label_along(ax, pts, e_anchor, text, side):
    """Text along a drawn 3-D path (pts (n, 3), eps1 first), parallel to its projection at eps1 = e_anchor and
    PATH_TEXT_GAP points off it, above (side +1) or below (-1). Call after a draw (the projection is then final)."""
    from mpl_toolkits.mplot3d import proj3d
    x2, y2, _ = proj3d.proj_transform(pts[:, 0], pts[:, 1], pts[:, 2], ax.get_proj())
    P = ax.transData.transform(np.column_stack([x2, y2]))
    i = int(np.argmin(np.abs(pts[:, 0] - e_anchor)))
    a, b = max(i - 6, 0), min(i + 6, len(pts) - 1)
    ang = math.degrees(math.atan2(P[b, 1] - P[a, 1], P[b, 0] - P[a, 0]))
    if ang > 90.0:
        ang -= 180.0
    elif ang < -90.0:
        ang += 180.0
    n = np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))]) * side * PATH_TEXT_GAP
    ax.annotate(text, xy=(x2[i], y2[i]), xycoords="data", xytext=(float(n[0]), float(n[1])),
                textcoords="offset points", rotation=ang, rotation_mode="anchor", ha="center",
                va="bottom" if side > 0 else "top", fontsize=FS_TEXT, zorder=6, annotation_clip=False)


def _box_panel(ax, Z):
    from matplotlib.patches import Patch
    pos, data, cols = [], [], []
    for i, g in enumerate(GROUPS):
        for k, model in enumerate(ERR_MODELS):
            pos.append(i + (k - (len(ERR_MODELS) - 1) / 2) * 0.27)
            data.append(Z[f"box|{model}|{g}"])
            cols.append(MODEL_COLOR[model])
    bp = ax.boxplot(data, positions=pos, widths=0.21, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops=dict(lw=2.4, solid_capstyle="butt"), whiskerprops=dict(lw=1.0),
                    capprops=dict(lw=1.0), boxprops=dict(lw=1.1))
    for k, c in enumerate(cols):
        bp["boxes"][k].set(facecolor=c + "38", edgecolor=c)
        bp["medians"][k].set(color=c)
        for part in ("whiskers", "caps"):
            for ln in bp[part][2 * k:2 * k + 2]:
                ln.set(color=c)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([GROUP_LABEL[g] for g in GROUPS])
    ax.tick_params(axis="x", length=0, pad=5)
    ax.set_xlim(-0.55, len(GROUPS) - 0.45)
    top = max(float(np.percentile(v, 95)) for v in data)
    ytop = 10.0 * math.ceil(top / 10.0)
    ax.set_ylim(0, ytop)
    ax.set_yticks(np.arange(0, ytop + 1e-9, 10))
    ax.set_ylabel("Loading error [% of range]")
    handles = [Patch(facecolor=MODEL_COLOR[m] + "38", edgecolor=MODEL_COLOR[m], lw=1.1) for m in ERR_MODELS]
    ax.legend(handles, [MODEL_NAME[m] for m in ERR_MODELS], loc="upper left", handlelength=1.4, borderpad=0.45,
              handletextpad=0.6, borderaxespad=0.5)
    # what the whiskers are (not matplotlib's default 1.5 IQR); added 24 Nov 2026
    ax.text(0.045, 0.615, "whiskers:\n5th–95th percentile", transform=ax.transAxes, ha="left", va="top",
            fontsize=FS_TEXT - 1, color="#4A4A4A", linespacing=1.15)
    return [f"(d) {m} {g}: median {np.median(Z[f'box|{m}|{g}']):.2f} %, 95th {np.percentile(Z[f'box|{m}|{g}'], 95):.2f} %"
            for g in GROUPS for m in ERR_MODELS]


def make_figure(npz_path=OUT_NPZ, out=OUT_PNG):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import FixedFormatter, LogLocator
    _style()
    Z = dict(np.load(npz_path))
    cmaps = _err_cmaps()
    panel_rmse = json.loads(str(Z["panel_rmse_json"]))
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    printed = []
    for k, mat in enumerate(MATS):
        x0, y0, w, h = AX3[mat]
        ax = fig.add_axes([x0 / FIG_W, y0 / FIG_H, w / FIG_W, h / FIG_H], projection="3d")
        _axes3d_style(ax, mat)
        _surface_panel(ax, Z, mat, cmaps)
        if k == 0:
            label_ax = ax
        row = "top" if mat != "A95 Grey" else "bottom"
        xc = (x0 + w / 2) / FIG_W
        fig.text(xc, TITLE_Y[row] / FIG_H, ND.SHORT[mat], ha="center", va="baseline", fontsize=FS_TITLE)
        fig.text(xc, (TITLE_Y[row] - 0.24) / FIG_H, f"RMSE {panel_rmse[mat]:.2f} MPa", ha="center", va="baseline",
                 fontsize=FS_TEXT)
        fig.text(LETTER_X["left" if mat != "A70 Black" else "right"] / FIG_W, TITLE_Y[row] / FIG_H,
                 f"({chr(ord('a') + k)})", ha="left", va="baseline", fontsize=FS_LETTER, fontweight="bold")
        lo, hi = float(np.min(Z[f"grid|NODE|{mat}|sigma11"])), float(np.max(Z[f"grid|NODE|{mat}|sigma11"]))
        zl = Z_LIM[mat]
        if lo < zl[0] or hi > zl[1]:
            raise ValueError(f"{mat}: surface {lo:.2f}..{hi:.2f} outside the z axis {zl[0]}..{zl[1]}")
        errs = np.concatenate([Z[f"err|NODE|{mat}|{lab}|mpa"] for lab, *_ in TESTS])
        printed.append(f"({chr(ord('a') + k)}) {ND.SHORT[mat]}: NODE surface sigma11 {lo:.2f} to {hi:.2f} MPa; "
                       f"RMSE {panel_rmse[mat]:.4f} MPa; |NODE - data| on the paths {errs.min():.4f}-{errs.max():.3f} "
                       f"MPa ({100 * np.mean(errs < ERR_NORM[0]):.0f} % of the rows below {ERR_NORM[0]} MPa)")
    fig.canvas.draw()                             # the 3-D projections are final: place the path labels of (a)
    for g, (lab, e_a, side) in PATH_TEXT.items():
        x, z = Z[f"data|{MATS[0]}|{lab}|eps1"], Z[f"data|{MATS[0]}|{lab}|sigma"]
        v = next(t[3] for t in TESTS if t[0] == lab)
        _label_along(label_ax, np.column_stack([x, np.full_like(x, v), z]), e_a, g, side)
    axd = fig.add_axes([AXD[0] / FIG_W, AXD[1] / FIG_H, AXD[2] / FIG_W, AXD[3] / FIG_H])
    printed += _box_panel(axd, Z)
    xc = (AXD[0] + AXD[2] / 2) / FIG_W
    fig.text(xc, TITLE_Y["bottom"] / FIG_H, "All materials", ha="center", va="baseline", fontsize=FS_TITLE)
    fig.text(LETTER_X["right"] / FIG_W, TITLE_Y["bottom"] / FIG_H, "(d)", ha="left", va="baseline",
             fontsize=FS_LETTER, fontweight="bold")
    # one error colour bar for (a)-(c)
    core, case, norm = cmaps
    cax = fig.add_axes([CBAR[0] / FIG_W, CBAR[1] / FIG_H, CBAR[2] / FIG_W, CBAR[3] / FIG_H])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=core), cax=cax, orientation="horizontal", extend="min",
                      extendfrac=0.04)
    cb.set_ticks([0.01, 0.1, 1.0, 10.0])
    cb.set_ticklabels(["0.01", "0.1", "1", "10"])
    cb.ax.xaxis.set_minor_locator(LogLocator(subs=np.arange(2, 10)))
    cb.ax.xaxis.set_minor_formatter(FixedFormatter([]))
    cb.ax.tick_params(labelsize=FS_TICK, length=3.0, width=0.8, which="major")
    cb.ax.tick_params(length=1.8, width=0.6, which="minor")
    cb.outline.set_linewidth(0.8)
    cax.set_title("Measured loading paths: |NODE model − data| [MPa]", fontsize=FS_LABEL, pad=4)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print("\n".join(printed), flush=True)
    print(f"figure: {out}", flush=True)
    print(f"caption: {FIG_CAPTION}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--no-figure", action="store_true", help="write the npz only (no figure)")
    a = ap.parse_args()
    if a.workers > 8:
        raise SystemExit("at most 8 workers (other jobs share the machine)")
    if not a.plot_only:
        compute(a.workers)
    if not a.no_figure:
        make_figure()


if __name__ == "__main__":
    main()
