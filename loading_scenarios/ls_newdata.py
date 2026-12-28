"""Data API of the loading-scenario analysis: the plane-strain and tension tests (Shen & Boyce's workbooks in
data_raw/) and our uniaxial compression training curves.

Read only:
  data_raw/ShenBoyce_2026-11-23/PlaneStrainCompression_Nov23.xlsx, .../UniaxialTension_Nov23.xlsx   15 blocks (6 plane strain, 9 tension)
  ../data_visco/training/UC_visco_ALL_AgVe_MULTI_physical_time.npz                our training curves

Conventions
  * The workbook columns are TRUE strain and TRUE stress, as labelled: magnitudes, positive in the loading sense
    (compressive positive in plane strain, tensile positive in tension). Kept as given: eps_true, sigma_mean/min/max.
  * Plane strain (channel die): lam1 = exp(-eps_true), P11 = -sigma/lam1 (compression negative);
    lam = (lam1, 1, 1/lam1): die walls lam2 = 1, free face lam3 = 1/lam1 with sigma3 = 0, so A = A0/lam1.
  * Tension: lam1 = exp(+eps_true), P11 = +sigma/lam1; lam = (lam1, lam1^-1/2, lam1^-1/2).
    In both modes P11 = F/A0: the workbooks' true stress is the engineering stress times lam (incompressible).
  * P11_min / P11_max are the numeric min / max of the two converted envelope values, so
    P11_min <= P11_mean <= P11_max; in plane strain P11_min comes from sigma_max. NaN for the single test
    (A70 plane strain 0.01 /s).
  * Clock: engineering, |d lam1 / dt| = nominal rate, t = cumsum |d lam1| / rate (= ls_models.clock), as in our
    training data. Tension: the nominal 0.01 /s (0.22 mm/s over the 22-mm grip separation; the gauge rate is
    unknown). The workbooks hold no time; t is approximate if their mean strain is a normalized-position average.
  * Rows: 201 loading (rows 0-200) + 201 unloading (rows 201-401), each an exact linspace in strain. Rows 200 and
    201 are the same turning point. Excel row = row + 3. The first plane-strain step carries a seating stress (kept).
  * keep (rows used in the metrics), the same rule for every block:
      row 201 dropped in every block (duplicate of the turning point, row 200, which is kept as the peak);
      row 401 dropped in every tension block (forced zero: a test reached zero force, slack; min = 0 in all 9);
      rows 317-318 dropped in A70 plane strain 0.01 /s (the single test's stress jumps in one step).
    A model is driven along ALL rows (the duplicate has dt = 0 and changes nothing); the mask applies to metrics.
  * Materials in the model naming: "A30 Black" (Agilus 30 Black, A30 in the workbooks), "A70 Black", "A95 Grey".

API
  blocks(mode=None, material=None)        -> list of dicts, one per data block (fields below)
  block(material, mode, rate, orientation=None)
  training_uc(material, rate)             -> our training uniaxial compression curve
  clock(lam1, rate), curve_key(material, mode, rate, orientation=None)

blocks() fields
  key "A30 Black|plane_strain|0.01|" (orientation "" in plane strain, "0"/"45"/"90" in tension), material, short
  ("A30"), mode ("plane_strain" | "tension"), rate [1/s], orientation (0/45/90 or None), title, file, sheet,
  first_column, headers, single_test, n_tests_min (smallest number of tests consistent with mean/min/max on every
  row), i_peak (200), eps_peak, sigma_peak (mean at row 200), i_end (401), eps_end, and per row (402,):
  row, excel_row, branch ("loading" | "unloading"), eps_true, sigma_mean, sigma_min, sigma_max, lam1, lam2, lam3,
  P11_mean, P11_min, P11_max, keep (bool), drop_reason ("" if kept), t [s].

training_uc() fields
  key "A30 Black|uniaxial_compression|0.01|", material, mode "uniaxial_compression", rate, rate_label ("0p01ps"),
  t (the file's own time, which equals the engineering clock exactly), lam (= lam1 = F11), P11 (compression
  negative), eps_true = -ln lam, sigma_true = -P11 lam (positive), branch (loading up to the first minimum of lam),
  phase (the file's), keep (False only on a row repeating the previous t and lam), i_peak, eps_peak, sigma_peak,
  eps_end.

Self-test: py -3.13 -B ls_newdata.py
"""
from __future__ import annotations

import csv
import functools
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent                       # loading_scenarios
PROJ = HERE.parent                                           # the repository root
NEWDATA = HERE / "data_raw" / "ShenBoyce_2026-11-23"
PS_FILE = NEWDATA / "PlaneStrainCompression_Nov23.xlsx"
UT_FILE = NEWDATA / "UniaxialTension_Nov23.xlsx"
TRAIN_NPZ = PROJ / "data_visco" / "training" / "UC_visco_ALL_AgVe_MULTI_physical_time.npz"

MATERIALS = {"A30": "A30 Black", "A70": "A70 Black", "A95": "A95 Grey"}     # workbook name -> model name
SHORT = {v: k for k, v in MATERIALS.items()}
I_PEAK, I_DUP, I_END = 200, 201, 401                         # turning point, its duplicate, end of unloading
N_ROWS = 402
KINK_ROWS = {("A70 Black", "plane_strain", 0.01): (317, 318)}
RATE_LABEL = {0.001: "0p001ps", 0.01: "0p01ps", 0.1: "0p1ps", 0.5: "0p5ps"}


# ---- small helpers ----------------------------------------------------------------------------------------------------
def clock(lam1, rate):
    """Engineering clock: |d lam1 / dt| = rate, t = cumsum |d lam1| / rate (the same formula as ls_models.clock)."""
    lam1 = np.asarray(lam1, float)
    return np.concatenate([[0.0], np.cumsum(np.abs(np.diff(lam1))) / float(rate)])


def curve_key(material, mode, rate, orientation=None):
    """'material|mode|rate|orientation' with rate as '%g' and orientation '' when there is none."""
    o = "" if orientation is None or (isinstance(orientation, float) and math.isnan(orientation)) else \
        str(int(orientation))
    return f"{material}|{mode}|{float(rate):g}|{o}"


def to_lam_P(mode, eps_true, sigma):
    """lam1 and P11 [MPa] from the workbook's true strain and true stress (magnitudes).
    plane strain / uniaxial compression: lam1 = exp(-eps), P11 = -sigma/lam1; tension: lam1 = exp(eps), P11 = sigma/lam1."""
    eps_true, sigma = np.asarray(eps_true, float), np.asarray(sigma, float)
    if mode == "tension":
        lam1 = np.exp(eps_true)
        return lam1, sigma / lam1
    if mode in ("plane_strain", "uniaxial_compression"):
        lam1 = np.exp(-eps_true)
        return lam1, -sigma / lam1
    raise ValueError(mode)


def lateral_stretches(mode, lam1):
    """(lam2, lam3) of the test: plane strain (1, 1/lam1); tension and uniaxial compression (lam1^-1/2, lam1^-1/2)."""
    lam1 = np.asarray(lam1, float)
    if mode == "plane_strain":
        return np.ones_like(lam1), 1.0 / lam1
    r = lam1 ** -0.5
    return r, r.copy()


def _parse_title(title):
    t = str(title)
    short = re.match(r"\s*(A\d+)", t).group(1)
    if "plane-strain" in t:
        mode = "plane_strain"
    elif "tension" in t:
        mode = "tension"
    else:
        raise ValueError(f"unknown test in title {t!r}")
    rate = float(re.search(r"([0-9.]+)\s*/s", t).group(1))
    m = re.search(r"/s,\s*(\d+)\D*print orientation", t)
    orient = int(m.group(1)) if m else None
    return short, mode, rate, orient, ("single test" in t)


def _n_tests_min(single, s_mean, s_min, s_max):
    """Smallest number of tests consistent with the mean, min and max on every row:
    1 for the single test; 2 if mean = (min + max)/2 on every row; otherwise max over the rows (with
    max - min > 1e-3 x peak) of max(1/pos, 1/(1 - pos)), pos = (mean - min)/(max - min), rounded up."""
    if single or not np.isfinite(s_min).any():
        return 1
    if np.all(np.abs(s_mean - 0.5 * (s_min + s_max)) <= 1e-12 * np.maximum(1.0, np.abs(s_mean))):
        return 2
    k = (s_max - s_min) > 1e-3 * np.nanmax(s_mean)
    pos = (s_mean[k] - s_min[k]) / (s_max[k] - s_min[k])
    need = np.max(np.maximum(1.0 / np.clip(pos, 1e-9, None), 1.0 / np.clip(1.0 - pos, 1e-9, None)))
    return int(math.ceil(need - 1e-9))


# ---- the workbooks ----------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _read_workbook(path):
    """Raw blocks of one workbook: a block starts at every column whose row-2 header is 'Branch'."""
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    out = []
    try:
        for ws in wb.worksheets:
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
            width = max(len(r) for r in rows)
            rows = [r + [None] * (width - len(r)) for r in rows]
            hdr = rows[1]
            starts = [c for c, h in enumerate(hdr) if isinstance(h, str) and h.strip().lower() == "branch"]
            for c0 in starts:
                c1 = c0
                while c1 < width and hdr[c1] not in (None, ""):
                    c1 += 1
                body = [(r_i + 1, r[c0:c1]) for r_i, r in enumerate(rows) if r_i >= 2 and any(v is not None for v in r[c0:c1])]
                ncol = c1 - c0
                num = np.array([[np.nan if v is None else float(v) for v in vals[1:]] for _, vals in body], float)
                out.append(dict(
                    file=Path(path).name, sheet=ws.title, title=str(rows[0][c0]),
                    first_column=openpyxl.utils.get_column_letter(c0 + 1),
                    headers=tuple(str(h).strip() for h in hdr[c0:c1]),
                    excel_row=np.array([r for r, _ in body], int),
                    branch=np.array([str(vals[0]).strip().lower() for _, vals in body]),
                    eps=num[:, 0], s_mean=num[:, 1],
                    s_min=num[:, 2] if ncol > 3 else np.full(len(body), np.nan),
                    s_max=num[:, 3] if ncol > 4 else np.full(len(body), np.nan)))
    finally:
        wb.close()
    return tuple(out)


def _build_block(raw):
    short, mode, rate, orient, single = _parse_title(raw["title"])
    mat = MATERIALS[short]
    eps, s_mean, s_min, s_max = (raw[k].copy() for k in ("eps", "s_mean", "s_min", "s_max"))
    br = raw["branch"].copy()
    n = len(eps)
    # structure the conventions rely on
    if n != N_ROWS or not (np.all(br[:I_DUP] == "loading") and np.all(br[I_DUP:] == "unloading")):
        raise ValueError(f"{raw['title']}: expected 201 loading + 201 unloading rows")
    if eps[I_PEAK] != eps[I_DUP] or int(np.argmax(eps)) != I_PEAK:
        raise ValueError(f"{raw['title']}: rows 200/201 are not the duplicated turning point")
    lam1, P_mean = to_lam_P(mode, eps, s_mean)
    _, P_a = to_lam_P(mode, eps, s_min)
    _, P_b = to_lam_P(mode, eps, s_max)
    P_min, P_max = np.fmin(P_a, P_b), np.fmax(P_a, P_b)
    P_min[~np.isfinite(s_min)] = np.nan
    P_max[~np.isfinite(s_max)] = np.nan
    lam2, lam3 = lateral_stretches(mode, lam1)
    keep = np.ones(n, bool)
    why = np.array([""] * n, dtype=object)
    keep[I_DUP], why[I_DUP] = False, "duplicate of the turning point (row 200)"
    if mode == "tension":
        keep[I_END], why[I_END] = False, "forced zero at the end of unloading (slack)"
    for r in KINK_ROWS.get((mat, mode, rate), ()):
        keep[r], why[r] = False, "kink of the single test (stress jumps in one step)"
    return dict(
        key=curve_key(mat, mode, rate, orient), material=mat, short=short, mode=mode, rate=rate, orientation=orient,
        title=raw["title"], file=raw["file"], sheet=raw["sheet"], first_column=raw["first_column"],
        headers=raw["headers"], single_test=single, n_tests_min=_n_tests_min(single, s_mean, s_min, s_max),
        row=np.arange(n), excel_row=raw["excel_row"].copy(), branch=br, eps_true=eps, sigma_mean=s_mean,
        sigma_min=s_min, sigma_max=s_max, lam1=lam1, lam2=lam2, lam3=lam3, P11_mean=P_mean, P11_min=P_min,
        P11_max=P_max, keep=keep, drop_reason=why, t=clock(lam1, rate),
        i_peak=I_PEAK, eps_peak=float(eps[I_PEAK]), sigma_peak=float(s_mean[I_PEAK]), i_end=I_END,
        eps_end=float(eps[I_END]))


def blocks(mode=None, material=None):
    """One record per block of the two workbooks, ordered by material, mode, rate (fast first), orientation."""
    out = [_build_block(r) for f in (PS_FILE, UT_FILE) for r in _read_workbook(str(f))]
    if mode is not None:
        out = [b for b in out if b["mode"] == mode]
    if material is not None:
        out = [b for b in out if b["material"] == material]
    keys = [b["key"] for b in out]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate blocks: {keys}")
    order = {"plane_strain": 0, "tension": 1}
    return sorted(out, key=lambda b: (b["material"], order[b["mode"]], -b["rate"], b["orientation"] or 0))


def block(material, mode, rate, orientation=None):
    k = curve_key(material, mode, rate, orientation)
    for b in blocks(mode=mode, material=material):
        if b["key"] == k:
            return b
    raise KeyError(k)


# ---- our training curves --------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _train():
    d = np.load(TRAIN_NPZ, allow_pickle=True)
    return {k: d[k] for k in ("Material", "rate", "time", "F11", "P11", "phase")}


def training_uc(material, rate):
    """Our uniaxial compression training curve (the curve the visco model was fitted to), in physical time."""
    d = _train()
    label = RATE_LABEL[float(rate)]
    idx = np.where((d["Material"].astype(str) == material) & (d["rate"].astype(str) == label))[0]
    if idx.size == 0:
        raise KeyError((material, rate))
    idx = idx[np.argsort(d["time"][idx].astype(float), kind="mergesort")]
    t, lam, P = (d[k][idx].astype(float) for k in ("time", "F11", "P11"))
    k = int(np.argmin(lam))
    branch = np.where(np.arange(len(lam)) <= k, "loading", "unloading")
    keep = np.ones(len(lam), bool)
    keep[1:] = ~((np.diff(t) == 0.0) & (np.diff(lam) == 0.0))          # a repeated (t, lam) row
    eps = -np.log(lam)
    sig = -P * lam
    return dict(key=curve_key(material, "uniaxial_compression", rate), material=material,
                mode="uniaxial_compression", rate=float(rate), rate_label=label, t=t, lam=lam, lam1=lam, P11=P,
                eps_true=eps, sigma_true=sig, branch=branch, phase=d["phase"][idx].astype(str), keep=keep,
                i_peak=k, eps_peak=float(eps[k]), sigma_peak=float(sig[k]), eps_end=float(eps[-1]))


# ---- self-test --------------------------------------------------------------------------------------------------------
def _selftest():
    bl = blocks()
    print(f"{len(bl)} blocks (expected 15)")
    print(f"{'key':34s} {'n':>3s} {'keep':>4s} {'tests':>5s} {'eps_peak':>8s} {'sig_peak':>8s} {'eps_end':>7s} "
          f"{'sig_end':>8s} {'t_turn[s]':>9s} {'t_end[s]':>8s}  dropped rows")
    for b in bl:
        dropped = ",".join(str(r) for r in np.where(~b["keep"])[0])
        print(f"{b['key']:34s} {len(b['eps_true']):3d} {int(b['keep'].sum()):4d} {b['n_tests_min']:5d} "
              f"{b['eps_peak']:8.4f} {b['sigma_peak']:8.4f} {b['eps_end']:7.4f} {b['sigma_mean'][-1]:8.4f} "
              f"{b['t'][I_PEAK]:9.2f} {b['t'][-1]:8.2f}  {dropped}")
    # checks
    rt = max(float(np.max(np.abs(np.abs(b["P11_mean"] * b["lam1"]) - np.abs(b["sigma_mean"])))) for b in bl)
    order = sum(int(np.sum((b["P11_min"] > b["P11_mean"] + 1e-12) | (b["P11_mean"] > b["P11_max"] + 1e-12)))
                for b in bl if np.isfinite(b["P11_min"]).any())
    sign = all(np.all(b["lam1"][1:I_DUP] < 1) if b["mode"] == "plane_strain" else np.all(b["lam1"][1:I_DUP] > 1)
               for b in bl)
    t401 = [b["key"] for b in bl if b["mode"] == "tension" and b["sigma_min"][I_END] != 0.0]
    print(f"round trip |P11 lam1| = sigma: max error {rt:.1e} MPa; envelope order violations {order}; "
          f"lam1 < 1 in plane strain and > 1 in tension: {sign}; tension blocks with min != 0 at row 401: {t401}")
    try:
        import ls_models
        dt = max(float(np.max(np.abs(b["t"] - ls_models.clock(b["lam1"], b["rate"])))) for b in bl)
        print(f"clock equals ls_models.clock: max |dt| = {dt:.1e} s")
    except ImportError:
        pass
    for mat in MATERIALS.values():
        for r in (0.01, 0.001):
            c = training_uc(mat, r)
            dt = float(np.max(np.abs(c["t"] - clock(c["lam"], r))))
            print(f"training {c['key']:38s} n {len(c['t']):4d} (keep {int(c['keep'].sum())}), peak eps {c['eps_peak']:.4f} "
                  f"sigma {c['sigma_peak']:.3f} MPa, end eps {c['eps_end']:.4f}; max |t - engineering clock| {dt:.1e} s")


if __name__ == "__main__":
    _selftest()
