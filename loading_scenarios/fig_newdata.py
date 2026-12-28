"""Figures of the plane-strain and tension data (Shen and Boyce, workbooks of 23 Nov 2026) with our visco model, and the
state-of-deformation ratio (model/data = compression-fit factor / residual).

Reads only (nothing else is touched):
  results/newdata_predictions.npz   model curves written by predict_newdata.py (AB and NODE springs)
  results/newdata_metrics.csv       the loading NRMSE printed on F1 / F2
  ls_newdata                        the data blocks of the two workbooks and our uniaxial compression training curves

Writes:
  figures/plane_strain/plane_strain_vs_uniaxial.png   F1, the analogue of Shen and Boyce's plane-strain/uniaxial
                                                     figure for our model (2 x 3)
  figures/uniaxial/tension_vs_compression.png        F2, the analogue of their tension/compression figure (2 x 3,
                                                     0.01 /s; tension insets in A70 and A95)
  figures/uniaxial/invariant_paths.png               F3, the paths of the three tests in the I1-I2 plane (1 x 3)
  results/check_figures/small_strain_isotropy.png          F5, small strain: stress gained since eps 0.03, test over
                                                     compression, data and the AB model (1 x 3)
  figures/uniaxial/mode_ratio.png                    F6, test over compression at equal true strain (2 x 3)
  results/newdata_mode_ratio.csv, .txt               the F6 numbers: residual and compression-fit factor f_UC per test
                                                     and model (AB, NODE)
  figures/newdata_captions.txt                       short captions; defines the number printed on every panel

Conventions (fixed before the runs of 23 Nov 2026; changes of 24 Nov below)
  * True strain (x) and true stress in MPa (y), both positive in the loading sense, as in the figures of Shen and
    Boyce (2026).
  * Our paper's convention (paper_figures/Fig07_A_AB_curves.png): experiment = solid, thick, translucent line in the
    test's colour (the min-max envelope of the tests shaded for plane strain and tension; none for the single test,
    A70 plane strain 0.01 /s; the uniaxial compression curve is our training curve); model = dashed, thinner, in a
    darker shade of the same colour (OKLab lightness - 0.18); the tension model, one isotropic prediction for the
    three orientations, in dark grey. Colours: the paper's rate colours (RATE_COLORS of visco/nn_flow/nn_flow.ipynb:
    0.01 /s teal, 0.001 /s blue; F2 compression is 0.01 /s, teal); a warm ramp for the tension print orientations.
    Experiment alpha 0.7 as the paper's EXP_ALPHA. Data drawn on the rows of the keep mask (ls_newdata).
  * Model unloading is drawn until the model stress reaches zero or the strain reaches the data's final strain,
    whichever comes first, the end point interpolated. The data's final strain is where the data reach zero force:
    the first unloading row with a stress <= 1 % of the data's peak stress (ZERO_FORCE). One rule for every curve.
    It matters for our training curves, which end in a long tail below 1 % of the peak (A95 0.001 /s: 0.24 MPa and
    less from eps 0.60 down to 0.32); there it ends the uniaxial model tail that met the plane-strain one at A95
    0.001 /s. On the plane-strain and tension blocks it moves the end by a few rows at most.
  * Tension model: the lam_v bound off, nominal 0.01 /s, one run along each orientation's measured path (the three
    loading curves agree within 0.11 %); F2 draws the run along the 0 deg path (three overlapping dashed tails read as
    a solid line), the NRMSE uses each orientation's own run. Plane strain and compression: the bound on, as trained
    (it never acts there). Both asserted from the npz index.
  * Panel number of F1 / F2: loading NRMSE on true stress (newdata_metrics.csv nrmse_load: RMSE against the mean
    curve over the kept loading rows / range of the mean curve), printed in percent; F1 the mean over the two
    plane-strain rates, F2 the range over the three orientations (min-max). Not the paper's whole-curve P11 NRMSE.
  * F2 insets (A70, A95): the tension curves alone (data of the three orientations with envelopes, and the model) on
    their own scale, in the empty upper-left area; same line styles as the panel.
  * F3: lam = (lam1, lam1^-1/2, lam1^-1/2) in uniaxial tension and compression, (lam1, 1, 1/lam1) in plane strain
    (there I1 = I2). Each test is drawn up to its largest stretch (over rates or orientations). The training I1 range
    is [3, max I1 of our training curves at all four training rates, 0.001-0.5 /s]. The grey region between the
    uniaxial tension and uniaxial compression curves is the attainable region of an incompressible solid (labelled).
  * F5 (changed 24 Nov; was sigma_test / sigma_UC over eps 0.01-0.10 against constant lines at 1 and 4/3): the ratio
    of the stress gained since eps0 = 0.03, [sigma_test(eps) - sigma_test(eps0)] / [sigma_UC(eps) - sigma_UC(eps0)],
    for eps 0.04-0.10 (at 0.10 it is the chord-modulus ratio over 0.03-0.10). The offset removes the seating stress of
    the first plane-strain step and the soft toe of the A70/A95 compression curves, which a plain stress ratio keeps
    at every strain. Reference: the same ratio of our AB model run in the same modes and rates (I1-only springs),
    instead of constant lines.
  * F6 and the mode-ratio CSV/TXT (new 24 Nov): the logic of a separate check script, mode_residual.py (24 Nov 2026), on
    the same branches, masks and linear interpolation: data ratio = test data / our training compression curve at
    the same rate and true strain (loading branches); model ratio = the same model's test run / its run along that
    training curve; residual = data ratio / model ratio; f_UC = model / data on the compression curve; then
    model/data in the test = f_UC / residual at every strain. Curves from eps 0.05 to the test's peak strain (the
    kept loading rows); ranges over eps >= 0.10 (eps = 0.10 itself and every kept row above it, to the peak).
    Panel number: the AB residual range over all curves of the panel.

Palette checks: the comment under the colour definitions (section "style").

Run: py -3.13 -B fig_newdata.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ls_newdata as nd  # noqa: E402

PRED_NPZ = HERE / "results" / "newdata_predictions.npz"
METRICS_CSV = HERE / "results" / "newdata_metrics.csv"
RATIO_CSV = HERE / "results" / "newdata_mode_ratio.csv"
RATIO_TXT = HERE / "results" / "newdata_mode_ratio.txt"
CAPTIONS = HERE / "figures" / "newdata_captions.txt"
OUT = {
    "F1": HERE / "figures" / "plane_strain" / "plane_strain_vs_uniaxial.png",
    "F2": HERE / "figures" / "uniaxial" / "tension_vs_compression.png",
    "F3": HERE / "figures" / "uniaxial" / "invariant_paths.png",
    "F5": HERE / "results" / "check_figures" / "small_strain_isotropy.png",   # only with --check-figures
    "F6": HERE / "figures" / "uniaxial" / "mode_ratio.png",
}

MATERIALS = ["A30 Black", "A70 Black", "A95 Grey"]
MODELS = [("AB", "AB springs"), ("NODE", "NODE springs")]                       # F1, F2 rows
RATIO_MODELS = MODELS                                                           # F6, CSV: the same two
RATES = [0.01, 0.001]                     # plane strain and our training curves
ORIENTS = [0, 45, 90]                     # tension print orientations [deg]
TRAIN_RATES = [0.001, 0.01, 0.1, 0.5]     # every rate of our training curves (training I1 range of F3)
ZERO_FORCE = 0.01                         # the data reach zero force: unloading stress <= 1 % of the data's peak
EPS_F6, EPS_RANGE = 0.05, 0.10            # F6 curves start at 0.05; ranges (CSV, panel numbers) over eps >= 0.10
EPS0_F5, EPS_F5 = 0.03, (0.04, 0.10)      # F5: stress gained since eps0, drawn over EPS_F5
REVIEW_GRID = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60])   # the strains of mode_residual.py, section 1 (>= 0.1)
TESTS = [("plane_strain", 0.01, None), ("plane_strain", 0.001, None),
         ("tension", 0.01, 0), ("tension", 0.01, 45), ("tension", 0.01, 90)]

# ---- style -------------------------------------------------------------------------------------------------------------
RATE_COLOR = {0.01: "#6FAF9D", 0.001: "#4F79A7"}          # the paper's rate colours
ORIENT_COLOR = {0: "#F0C93C", 45: "#DA5F2A", 90: "#7E2420"}   # re-stepped 24 Nov so they stay apart when translucent;
#   3 Dec 2026: 0 deg yellow, 90 deg dark red (the two hex values exchanged; before, 0 deg #7E2420 and 90 deg
#   #F0C93C), 45 deg orange unchanged
DARK, GREY, FILL, EXP_GREY = "#2B2B2B", "#9A9A9A", "#EDEDED", "#8C8C8C"
PATH_COLOR = {"uniaxial_compression": DARK, "plane_strain": "#7E5AA6", "tension": "#D06A2C"}
REF_TEXT = "#5F5F5F"
# palette checks (OKLab dE x100 between all pairs on a light surface, normal vision and worst CVD; the experiment
# colours as rendered, i.e. at ALPHA_EXP over white): orientations + 0.01 /s teal 15.6 normal / 10.2 worst CVD;
# orientations + 0.001 /s blue 16.0 / 12.4; the paper's teal and blue themselves 11.6 / 9.8 (below the 15 floor at any
# translucency; the two rates are also apart by position, 0.01 /s above 0.001 /s, and by their model lines, dark teal
# vs dark blue 17.3 / 13.6); F3 paths 23.3 / 19.3.
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def darker(hex_color, dL=0.18):
    """The model's colour: the data colour with its OKLab lightness lowered by dL, hue and chroma kept (chroma reduced
    only as far as needed to stay inside sRGB)."""
    rgb = np.array([int(hex_color.lstrip("#")[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    L, a, b = _M2 @ np.cbrt(_M1 @ lin)
    for s in np.linspace(1.0, 0.0, 101):
        lin2 = np.linalg.solve(_M1, np.linalg.solve(_M2, np.array([L - dL, a * s, b * s])) ** 3)
        if np.all(lin2 >= -1e-9) and np.all(lin2 <= 1 + 1e-9):
            break
    lin2 = np.clip(lin2, 0.0, 1.0)
    srgb = np.where(lin2 <= 0.0031308, 12.92 * lin2, 1.055 * lin2 ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{int(round(255 * v)):02X}" for v in np.clip(srgb, 0, 1))


MODEL_RATE_COLOR = {r: darker(c) for r, c in RATE_COLOR.items()}     # 0.01 /s #387868, 0.001 /s #1C4570
MODEL_T_COLOR = DARK                      # tension model: one isotropic prediction for the three orientations

PANEL = 2.45                              # side of every axes box [in]; with its labels a panel is about 3 x 3 in
FS_LABEL, FS_TICK, FS_TITLE, FS_TEXT, FS_LEGEND, FS_ROW, FS_LETTER = 12, 11, 12.5, 11, 11, 12.5, 12.5
LW_EXP, ALPHA_EXP = 3.0, 0.70             # experiment: thick, translucent (the paper's EXP_ALPHA), solid
LW_MODEL, LS_MODEL = 1.3, (0, (4.0, 2.0))  # model: thin, dashed, darker
ALPHA_RANGE = 0.20                        # min-max envelope of the tests
HGAP2 = 0.62                              # vertical gap of the 2-row figures (room for the row-2 panel letters)
LW_PATH = 2.6
F6_LS = {"AB": (0, (4.0, 2.0)), "NODE": (0, (6.5, 1.8, 1.3, 1.8))}

plt.rcParams.update({
    "font.family": "Arial", "font.size": FS_TEXT,
    # math symbols in Cambria (Word equation style, as Figures 1 and 2; 3 Dec 2026); words and numbers in Arial
    "mathtext.fontset": "custom", "mathtext.rm": "Cambria", "mathtext.it": "Cambria:italic",
    "mathtext.bf": "Cambria:bold", "mathtext.sf": "Arial", "mathtext.cal": "Arial", "mathtext.fallback": "stix",
    "axes.labelsize": FS_LABEL, "axes.titlesize": FS_TITLE, "axes.titlepad": 6.0,
    "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "axes.grid": False, "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "text.color": "black",
    "legend.fontsize": FS_LEGEND, "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": DARK,
    "legend.framealpha": 1.0,
    "savefig.dpi": 300,
})

# axis limits as in the figures of Shen and Boyce: (x max, {material: (y max, y tick step)}); F1 x tighter than their
# 1.5 (every curve ends by 1.14)
F1_X, F1_Y = 1.2, {"A30 Black": (2.0, 0.5), "A70 Black": (10.0, 2.0), "A95 Grey": (40.0, 10.0)}
F2_X, F2_Y = 1.2, {"A30 Black": (1.5, 0.5), "A70 Black": (8.0, 2.0), "A95 Grey": (40.0, 10.0)}
X_TICKS = [0, 0.4, 0.8, 1.2]
XLABEL, YLABEL = "True strain", "True stress [MPa]"

# direct labels, axes coordinates (x, y, ha, va); placed in empty corners, checked on the rendered PNGs
F1_LABELS = {
    "plane strain": {m: (0.025, 0.975, "left", "top") for m in MATERIALS},
    "number": {m: (0.025, 0.87, "left", "top") for m in MATERIALS},
    "uniaxial": {"A30 Black": (0.985, 0.975, "right", "top"), "A70 Black": (0.985, 0.975, "right", "top"),
                 "A95 Grey": (0.89, 0.975, "right", "top")},         # left of the A95 curve tip (x 0.945, y 0.88)
}
F2_LABELS = {
    "tension": {m: (0.025, 0.975, "left", "top") for m in MATERIALS},
    "number": {m: (0.025, 0.87, "left", "top") for m in MATERIALS},
    "compression": {"A30 Black": (0.985, 0.975, "right", "top"), "A70 Black": (0.985, 0.975, "right", "top"),
                    "A95 Grey": (0.88, 0.975, "right", "top")},      # left of the A95 curve tip (x 0.945)
}
# F2 insets: [x0, y0, width, height] in axes fraction (empty upper-left area, below the two text lines), x / y limits
# and ticks of the tension curves
F2_INSET = {
    "A70 Black": dict(rect=[0.14, 0.43, 0.42, 0.34], x=(0.4, [0, 0.2, 0.4]), y=(2.0, [0, 1, 2])),
    "A95 Grey": dict(rect=[0.14, 0.43, 0.42, 0.34], x=(0.3, [0, 0.1, 0.2, 0.3]), y=(5.0, [0, 2, 4])),
}
FS_INSET = 11


def rate_label(r):
    return rf"{r:g} s$^{{\mathregular{{-1}}}}$"


def pct(v):
    return f"{100.0 * v:.1f}"


# ---- inputs ------------------------------------------------------------------------------------------------------------
class Predictions:
    """Model curves of results/newdata_predictions.npz, by (model, material, mode, rate, orientation)."""

    def __init__(self, path=PRED_NPZ):
        self.d = np.load(path)
        self.index = {e["name"]: e for e in json.loads(str(self.d["index_json"]))}

    def get(self, model, material, mode, rate, orientation=None):
        name = f"{model}|{nd.curve_key(material, mode, rate, orientation)}"
        if name not in self.index:
            raise KeyError(name)
        e = self.index[name]
        want = "off" if mode == "tension" else "on"     # the lam_v bound: off in tension, on otherwise
        if e["lam_v_bound"] != want:
            raise ValueError(f"{name}: lam_v bound {e['lam_v_bound']!r}, expected {want!r}")
        if mode == "tension" and e["set"] != "tension":
            raise ValueError(f"{name}: set {e['set']!r}, expected the main tension runs")
        return dict(eps=self.d[f"{name}|eps_true"], sig=self.d[f"{name}|sigma_true_model"],
                    branch=self.d[f"{name}|branch"].astype(str), entry=e)


def read_metrics(path=METRICS_CSV):
    return pd.read_csv(path, comment="#")


def nrmse_rows(met, model, material, mode):
    """Loading NRMSE of the two plane-strain rates ({rate: value}) or the three tension orientations at 0.01 /s with
    the bound off ({orientation: value})."""
    q = met[(met["model"] == model) & (met["material"] == material) & (met["mode"] == mode) & (met["set"] == mode)]
    if mode == "plane_strain":
        out = {r: q[np.isclose(q["rate_per_s"], r)]["nrmse_load"].to_numpy(float) for r in RATES}
    elif mode == "tension":
        q = q[np.isclose(q["rate_per_s"], 0.01) & (q["lam_v_bound"] == "off")]
        out = {o: q[np.isclose(q["orientation_deg"], o)]["nrmse_load"].to_numpy(float) for o in ORIENTS}
    else:
        raise ValueError(mode)
    if any(len(v) != 1 for v in out.values()):
        raise ValueError(f"{model} {material} {mode}: expected one metric row per rate / orientation")
    return {k: float(v[0]) for k, v in out.items()}


def data_end_strain(eps, sig, i_peak):
    """Strain where the data reach zero force on unloading: the first row after the turning point with a stress
    <= ZERO_FORCE x the peak stress (the last row if none)."""
    tail = np.arange(i_peak + 1, len(sig))
    hit = tail[sig[tail] <= ZERO_FORCE * sig[i_peak]]
    return float(eps[hit[0]] if hit.size else eps[-1])


def block_end(b):
    return data_end_strain(b["eps_true"], b["sigma_mean"], nd.I_PEAK)


def uc_end(uc):
    return data_end_strain(uc["eps_true"], uc["sigma_true"], uc["i_peak"])


def model_xy(c, eps_end):
    """Model curve: loading as computed; unloading until the model stress reaches zero or the strain reaches eps_end
    (the data's final strain), whichever comes first; the end point is interpolated. Returns x, y, reason."""
    eps, sig, br = c["eps"], c["sig"], c["branch"]
    unl = np.flatnonzero(br == "unloading")
    if unl.size == 0:
        return eps, sig, "no unloading"
    i0 = unl[0]
    cand = []
    zero = np.flatnonzero(sig[i0:] <= 0.0)
    if zero.size:
        j = i0 + zero[0]
        s0, s1 = sig[j - 1], sig[j]
        cand.append((j, s0 / (s0 - s1) if s0 != s1 else 1.0, "model stress zero"))
    past = np.flatnonzero(eps[i0:] <= eps_end)
    if past.size:
        j = i0 + past[0]
        e0, e1 = eps[j - 1], eps[j]
        cand.append((j, (e0 - eps_end) / (e0 - e1) if e0 != e1 else 1.0, "data's final strain"))
    if not cand:
        return eps, sig, "whole unloading"
    j, w, why = min(cand, key=lambda t: (t[0], t[1]))
    xe = eps[j - 1] + w * (eps[j] - eps[j - 1])
    ye = sig[j - 1] + w * (sig[j] - sig[j - 1])
    return np.r_[eps[:j], xe], np.r_[sig[:j], ye], f"{why} at eps {xe:.3f}"


# ---- loading branches, exactly as the separate check mode_residual.py (24 Nov 2026) --------------------------------
def load_model(pred, model, material, mode, rate, orientation=None):
    """mode_residual.curve: the model's loading rows, strictly increasing strain."""
    c = pred.get(model, material, mode, rate, orientation)
    L = c["branch"] == "loading"
    e, s = c["eps"][L], c["sig"][L]
    k = np.r_[True, np.diff(e) > 0]
    return e[k], s[k]


def load_data(b, offset=0.0):
    """mode_residual.data_load: the kept loading rows of a data block (mean curve), strictly increasing strain."""
    L = (b["branch"] == "loading") & b["keep"]
    e, s = b["eps_true"][L], b["sigma_mean"][L] - offset
    k = np.r_[True, np.diff(e) > 0]
    return e[k], s[k]


def load_uc(material, rate):
    """mode_residual.uc_data: the kept loading rows of our training compression curve, strictly increasing strain."""
    u = nd.training_uc(material, rate)
    L = (u["branch"] == "loading") & u["keep"]
    e, s = u["eps_true"][L], u["sigma_true"][L]
    k = np.r_[True, np.diff(e) > 0]
    return e[k], s[k]


# ---- drawing helpers ---------------------------------------------------------------------------------------------------
def axes_grid(nrows, ncols, left=1.12, right=0.14, bottom=0.62, top=0.40, wgap=0.52, hgap=0.45, legend_h=0.0):
    """Figure with nrows x ncols square axes of side PANEL [in]; margins in inches. Returns fig, axes, geometry."""
    W = left + ncols * PANEL + (ncols - 1) * wgap + right
    H = bottom + legend_h + nrows * PANEL + (nrows - 1) * hgap + top
    fig = plt.figure(figsize=(W, H))
    axes = np.empty((nrows, ncols), dtype=object)
    for i in range(nrows):
        for j in range(ncols):
            x0 = left + j * (PANEL + wgap)
            y0 = bottom + legend_h + (nrows - 1 - i) * (PANEL + hgap)
            axes[i, j] = fig.add_axes([x0 / W, y0 / H, PANEL / W, PANEL / H])
    geo = dict(W=W, H=H, left=left, bottom=bottom, legend_h=legend_h, wgap=wgap, hgap=hgap, ncols=ncols, nrows=nrows)
    return fig, axes, geo


def bottom_legend(fig, geo, handles, labels, ncol=None, y_in=0.30, **kw):
    """ONE boxed legend centred under the axes (y_in: its centre above the figure's bottom edge, inches)."""
    xc = (geo["left"] + (geo["ncols"] * PANEL + (geo["ncols"] - 1) * geo["wgap"]) / 2) / geo["W"]
    opts = dict(handlelength=2.6, handletextpad=0.6, columnspacing=1.5, borderpad=0.45, borderaxespad=0.0)
    opts.update(kw)
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(xc, y_in / geo["H"]), ncol=ncol or len(handles),
               handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)}, **opts)


def row_labels(fig, geo, axes, texts):
    for i, t in enumerate(texts):
        bb = axes[i, 0].get_position()
        fig.text(0.16 / geo["W"], bb.y0 + bb.height / 2, t, rotation=90, ha="center", va="center",
                 fontsize=FS_ROW, fontweight="bold")


def panel_letters(axes, dx=-0.17, dy=1.03):
    """(a), (b), ... row by row, at the top-left corner of each axes box, just above it."""
    for k, ax in enumerate(np.ravel(axes)):
        ax.text(dx, dy, f"({chr(ord('a') + k)})", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FS_LETTER, fontweight="bold")


def h_exp(color):
    """Legend handle in the experiment style."""
    return Line2D([], [], color=color, lw=LW_EXP, alpha=ALPHA_EXP, solid_capstyle="round")


def h_exp_range():
    """Legend handle: experiment line over its shaded min-max range."""
    return (Patch(facecolor=EXP_GREY, alpha=ALPHA_RANGE, lw=0), h_exp(EXP_GREY))


def h_model(color=DARK, ls=LS_MODEL):
    return Line2D([], [], color=color, lw=LW_MODEL + 0.2, ls=ls)


def draw_exp(ax, x, y, color, zorder=2):
    ax.plot(x, y, color=color, lw=LW_EXP, alpha=ALPHA_EXP, solid_capstyle="round", solid_joinstyle="round",
            zorder=zorder)


def draw_model(ax, x, y, color, ls=LS_MODEL, lw=LW_MODEL, zorder=4):
    ax.plot(x, y, color=color, lw=lw, ls=ls, dash_capstyle="butt", zorder=zorder)


def shade_range(ax, b, color):
    """Min-max envelope of a data block, loading and unloading branches separately."""
    if not np.isfinite(b["sigma_min"]).any():
        return
    lo, hi = np.fmin(b["sigma_min"], b["sigma_max"]), np.fmax(b["sigma_min"], b["sigma_max"])
    for sl in (slice(0, nd.I_PEAK + 1), slice(nd.I_DUP, nd.N_ROWS)):
        ax.fill_between(b["eps_true"][sl], lo[sl], hi[sl], color=color, alpha=ALPHA_RANGE, lw=0, zorder=1)


def draw_block(ax, b, color):
    shade_range(ax, b, color)
    k = b["keep"]
    draw_exp(ax, b["eps_true"][k], b["sigma_mean"][k], color)


def draw_uc_data(ax, uc, color):
    k = uc["keep"]
    draw_exp(ax, uc["eps_true"][k], uc["sigma_true"][k], color)


def ylim_for(default, step, needed):
    """The y limit of Shen and Boyce's figure, extended to the next tick only if the model exceeds it."""
    top = default if needed <= default else float(np.ceil(needed / step) * step)
    return top, np.arange(0.0, top + 0.5 * step, step)


def put(ax, text, pos, **kw):
    x, y, ha, va = pos
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=kw.pop("fontsize", FS_TEXT), **kw)


def fmt_tick(v):
    return f"{v:g}"


def finish_axes(ax, xmax, xticks, ytop, yticks, xmin=0.0, ymin=0.0):
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ytop)
    ax.set_xticks(xticks)
    ax.set_xticklabels([fmt_tick(v) for v in xticks])
    ax.set_yticks(yticks)
    ax.set_yticklabels([fmt_tick(v) for v in yticks])


def model_max_in_view(curves, xmax):
    m = 0.0
    for x, y in curves:
        k = (x >= 0) & (x <= xmax)
        if k.any():
            m = max(m, float(np.max(y[k])))
    return m


# ---- F1: plane strain and uniaxial compression (as in Shen and Boyce) ---------------------------------------------------
def fig_plane_strain(pred, met):
    fig, axes, geo = axes_grid(2, 3, legend_h=0.42, hgap=HGAP2)
    printed = []
    for i, (model, row) in enumerate(MODELS):
        for j, mat in enumerate(MATERIALS):
            ax = axes[i, j]
            curves, cuts = [], []
            for r in sorted(RATES):                          # 0.001 first, 0.01 on top
                b = nd.block(mat, "plane_strain", r)
                uc = nd.training_uc(mat, r)
                draw_block(ax, b, RATE_COLOR[r])
                draw_uc_data(ax, uc, RATE_COLOR[r])
                for mode, end in (("plane_strain", block_end(b)), ("uniaxial_compression", uc_end(uc))):
                    x, y, why = model_xy(pred.get(model, mat, mode, r), end)
                    draw_model(ax, x, y, MODEL_RATE_COLOR[r])
                    curves.append((x, y))
                    cuts.append(f"{mode[:5]} {r:g}: {why}")
            y0, step = F1_Y[mat]
            ytop, yticks = ylim_for(y0, step, model_max_in_view(curves, F1_X))
            finish_axes(ax, F1_X, X_TICKS, ytop, yticks)
            nr = nrmse_rows(met, model, mat, "plane_strain")
            val = float(np.mean(list(nr.values())))
            text = f"loading NRMSE {pct(val)} %"
            put(ax, "plane strain", F1_LABELS["plane strain"][mat])
            put(ax, text, F1_LABELS["number"][mat])
            put(ax, "uniaxial", F1_LABELS["uniaxial"][mat])
            if i == 0:
                ax.set_title(nd.SHORT[mat])
            if j == 0:
                ax.set_ylabel(YLABEL)
            if i == len(MODELS) - 1:
                ax.set_xlabel(XLABEL)
            printed.append(f"F1 {row:12s} {nd.SHORT[mat]}: '{text}' = mean of 0.01 /s {nr[0.01]:.4f} and 0.001 /s "
                           f"{nr[0.001]:.4f}; y 0-{ytop:g} MPa{'' if ytop == y0 else ' (extended)'}")
            printed.append(f"   model unloading ends: " + "; ".join(cuts))
    row_labels(fig, geo, axes, [r for _, r in MODELS])
    panel_letters(axes)
    handles = [h_exp(RATE_COLOR[0.01]), h_exp(RATE_COLOR[0.001]), h_exp_range(), h_model()]
    bottom_legend(fig, geo, handles, [rate_label(0.01), rate_label(0.001), "experiment", "model"])
    return fig, printed


# ---- F2: tension and uniaxial compression (as in Shen and Boyce) --------------------------------------------------------
def draw_tension(ax, pred, model, mat):
    """The three orientations: envelope and mean (experiment); the model run along the 0 deg path. The runs along the
    45 and 90 deg paths coincide with it on loading (within 0.11 %); drawn together, their slightly different
    unloading tails filled each other's dash gaps and read as a solid line. All three enter the axis limits."""
    curves, cuts = [], []
    for o in ORIENTS:
        b = nd.block(mat, "tension", 0.01, o)
        draw_block(ax, b, ORIENT_COLOR[o])
    for o in ORIENTS:
        b = nd.block(mat, "tension", 0.01, o)
        x, y, why = model_xy(pred.get(model, mat, "tension", 0.01, o), block_end(b))
        if o == 0:
            draw_model(ax, x, y, MODEL_T_COLOR)
        curves.append((x, y))
        cuts.append(f"T {o}: {why}{'' if o == 0 else ' (not drawn)'}")
    return curves, cuts


def fig_tension(pred, met):
    fig, axes, geo = axes_grid(2, 3, legend_h=0.42, hgap=HGAP2)
    printed = []
    for i, (model, row) in enumerate(MODELS):
        for j, mat in enumerate(MATERIALS):
            ax = axes[i, j]
            uc = nd.training_uc(mat, 0.01)
            draw_uc_data(ax, uc, RATE_COLOR[0.01])
            xu, yu, why_u = model_xy(pred.get(model, mat, "uniaxial_compression", 0.01), uc_end(uc))
            draw_model(ax, xu, yu, MODEL_RATE_COLOR[0.01])
            curves, cuts = draw_tension(ax, pred, model, mat)
            curves.append((xu, yu))
            cuts.append(f"UC: {why_u}")
            y0, step = F2_Y[mat]
            ytop, yticks = ylim_for(y0, step, model_max_in_view(curves, F2_X))
            finish_axes(ax, F2_X, X_TICKS, ytop, yticks)
            nr = nrmse_rows(met, model, mat, "tension")
            lo, hi = min(nr.values()), max(nr.values())
            text = f"loading NRMSE {pct(lo)}–{pct(hi)} %"
            put(ax, "tension", F2_LABELS["tension"][mat])
            put(ax, text, F2_LABELS["number"][mat])
            put(ax, "compression", F2_LABELS["compression"][mat])
            if mat in F2_INSET:
                spec = F2_INSET[mat]
                axin = ax.inset_axes(spec["rect"])
                tcurves, _ = draw_tension(axin, pred, model, mat)
                (xm, xt), (ym, yt) = spec["x"], spec["y"]
                need = model_max_in_view(tcurves, xm)
                hi_env = max(float(np.nanmax(nd.block(mat, "tension", 0.01, o)["sigma_max"])) for o in ORIENTS)
                if need > ym or hi_env > ym:
                    raise ValueError(f"F2 inset {mat}: curves reach {max(need, hi_env):.2f} > {ym}")
                finish_axes(axin, xm, xt, ym, yt)
                axin.tick_params(labelsize=FS_INSET, length=2.5, pad=2)
                for sp in axin.spines.values():
                    sp.set_linewidth(0.8)
                axin.set_facecolor("white")
                axin.set_zorder(5)
            if i == 0:
                ax.set_title(nd.SHORT[mat])
            if j == 0:
                ax.set_ylabel(YLABEL)
            if i == len(MODELS) - 1:
                ax.set_xlabel(XLABEL)
            printed.append(f"F2 {row:12s} {nd.SHORT[mat]}: '{text}' (0/45/90 deg {nr[0]:.4f} / {nr[45]:.4f} / "
                           f"{nr[90]:.4f}); y 0-{ytop:g} MPa{'' if ytop == y0 else ' (extended)'}"
                           f"{'; inset' if mat in F2_INSET else ''}")
            printed.append(f"   model unloading ends: " + "; ".join(cuts))
    row_labels(fig, geo, axes, [r for _, r in MODELS])
    panel_letters(axes)
    handles = [h_exp(ORIENT_COLOR[o]) for o in ORIENTS] + [h_exp(RATE_COLOR[0.01]), h_exp_range(), h_model()]
    bottom_legend(fig, geo, handles, ["tension 0°", "45°", "90°", f"compression", "experiment", "model"],
                  handlelength=2.4, columnspacing=1.3)
    return fig, printed


# ---- F3: the tests in the I1-I2 plane -----------------------------------------------------------------------------------
def inv_uniaxial(lam):
    lam = np.asarray(lam, float)
    return lam ** 2 + 2.0 / lam, 2.0 * lam + lam ** -2


def inv_plane_strain(lam):
    lam = np.asarray(lam, float)
    i1 = lam ** 2 + 1.0 + lam ** -2
    return i1, i1.copy()


def test_stretches(material):
    """Largest stretch of each test: compression (training, all rates), plane strain (both rates), tension (all
    orientations). Returns lam_min_uc, lam_min_ps, lam_max_t."""
    lam_uc = min(float(np.min(nd.training_uc(material, r)["lam"])) for r in TRAIN_RATES)
    lam_ps = min(float(np.exp(-nd.block(material, "plane_strain", r)["eps_peak"])) for r in RATES)
    lam_t = max(float(np.exp(nd.block(material, "tension", 0.01, o)["eps_peak"])) for o in ORIENTS)
    return lam_uc, lam_ps, lam_t


def fig_invariants():
    fig, axes, geo = axes_grid(1, 3, left=0.80, legend_h=0.42)
    st = {m: test_stretches(m) for m in MATERIALS}
    i1_train = {m: float(inv_uniaxial(st[m][0])[0]) for m in MATERIALS}
    i2_train = {m: float(inv_uniaxial(st[m][0])[1]) for m in MATERIALS}
    xmax = 7.0
    ytop = 12.5
    # boundaries of the attainable region (uniaxial tension below, uniaxial compression above), on a common I1 grid
    lam_t = np.linspace(1.0, 3.2, 4000)
    lam_c = np.geomspace(0.15, 1.0, 4000)[::-1]
    i1t, i2t = inv_uniaxial(lam_t)
    i1c, i2c = inv_uniaxial(lam_c)
    grid = np.linspace(3.0, xmax, 800)
    lo, hi = np.interp(grid, i1t, i2t), np.interp(grid, i1c, i2c)
    printed = []
    for j, mat in enumerate(MATERIALS):
        ax = axes[0, j]
        ax.fill_between(grid, lo, hi, color=FILL, lw=0, zorder=0)
        ax.plot(i1t, i2t, color=GREY, lw=0.9, zorder=1)
        ax.plot(i1c, i2c, color=GREY, lw=0.9, zorder=1)
        # the region's label: vertical, in the grey band right of the training range (clear of every path and of the
        # end marker of the training path)
        x_lab, y_lab = 0.5 * (i1_train[mat] + xmax), 7.6      # text half-length about 2.2 in I2 units
        if not float(np.interp(x_lab, grid, lo)) + 0.3 < y_lab - 2.2 or not y_lab + 2.2 < float(np.interp(x_lab, grid, hi)):
            raise ValueError(f"F3 {mat}: the region label leaves the region")
        ax.text(x_lab, y_lab, "attainable region", rotation=90, ha="center", va="center", fontsize=FS_TICK,
                color=REF_TEXT, zorder=2)
        # training I1 range: dotted line at its end and a double arrow along the top
        ax.axvline(i1_train[mat], color=GREY, lw=1.0, ls=(0, (1.2, 1.8)), zorder=1)
        y_arr = ytop - 0.55
        ax.annotate("", xy=(3.0, y_arr), xytext=(i1_train[mat], y_arr),
                    arrowprops=dict(arrowstyle="<|-|>", color=DARK, lw=0.9, mutation_scale=9, shrinkA=0, shrinkB=0))
        ax.text(0.5 * (3.0 + i1_train[mat]), y_arr - 0.30, "training range of $I_1$", ha="center", va="top",
                fontsize=FS_TICK, color=DARK)
        lam_uc, lam_ps, lam_tt = st[mat]
        paths = {
            "uniaxial_compression": inv_uniaxial(np.linspace(1.0, lam_uc, 400)),
            "plane_strain": inv_plane_strain(np.linspace(1.0, lam_ps, 400)),
            "tension": inv_uniaxial(np.linspace(1.0, lam_tt, 400)),
        }
        for mode, (a, b_) in paths.items():
            ax.plot(a, b_, color=PATH_COLOR[mode], lw=LW_PATH, zorder=3, solid_capstyle="round")
            ax.plot(a[-1], b_[-1], "o", ms=5.5, color=PATH_COLOR[mode], mec="white", mew=0.8, zorder=4)
        ax.set_xlim(3.0, xmax)
        ax.set_ylim(3.0, ytop)
        ax.set_xticks([3, 4, 5, 6, 7])
        ax.set_yticks([3, 6, 9, 12])
        ax.set_title(nd.SHORT[mat])
        ax.set_xlabel("$I_1$")
        if j == 0:
            ax.set_ylabel("$I_2$")
        printed.append(
            f"F3 {nd.SHORT[mat]}: max I1 / I2: training compression {i1_train[mat]:.3f} / {i2_train[mat]:.3f} "
            f"(lam {lam_uc:.4f}, eps {-np.log(lam_uc):.3f}); plane strain {paths['plane_strain'][0][-1]:.3f} / "
            f"{paths['plane_strain'][1][-1]:.3f} (lam {lam_ps:.4f}); tension {paths['tension'][0][-1]:.3f} / "
            f"{paths['tension'][1][-1]:.3f} (lam {lam_tt:.4f}); fraction of the training I1 span (I1 - 3): "
            f"plane strain {(paths['plane_strain'][0][-1] - 3) / (i1_train[mat] - 3):.2f}, "
            f"tension {(paths['tension'][0][-1] - 3) / (i1_train[mat] - 3):.2f}; region label at I1 {x_lab:.2f}")
    panel_letters(axes, dx=-0.12)
    handles = [Line2D([], [], color=PATH_COLOR[m], lw=LW_PATH) for m in ("uniaxial_compression", "plane_strain",
                                                                         "tension")]
    bottom_legend(fig, geo, handles, ["uniaxial compression (training)", "plane strain", "uniaxial tension"])
    return fig, printed


# ---- F5: small strain, stress gained since eps0, test over compression --------------------------------------------------
def gained_ratio(g, e1, s1, e2, s2, e0=EPS0_F5):
    """[s1(g) - s1(e0)] / [s2(g) - s2(e0)], linear interpolation."""
    return (np.interp(g, e1, s1) - np.interp(e0, e1, s1)) / (np.interp(g, e2, s2) - np.interp(e0, e2, s2))


def fig_small_strain(pred):
    fig, axes, geo = axes_grid(1, 3, left=0.80, legend_h=0.42)
    g = np.linspace(EPS_F5[0], EPS_F5[1], 131)
    ylo, yhi = 0.0, 3.25
    printed = []
    for j, mat in enumerate(MATERIALS):
        ax = axes[0, j]
        series = []          # (label, data colour, model colour, data ratio, model ratio, draw the model)
        for r in sorted(RATES):
            ed, sd = load_data(nd.block(mat, "plane_strain", r))
            eu, su = load_uc(mat, r)
            em, sm = load_model(pred, "AB", mat, "plane_strain", r)
            eum, sum_ = load_model(pred, "AB", mat, "uniaxial_compression", r)
            series.append((f"plane strain {r:g} /s", RATE_COLOR[r], MODEL_RATE_COLOR[r],
                           gained_ratio(g, ed, sd, eu, su), gained_ratio(g, em, sm, eum, sum_), True))
        eu, su = load_uc(mat, 0.01)
        eum, sum_ = load_model(pred, "AB", mat, "uniaxial_compression", 0.01)
        for o in ORIENTS:
            ed, sd = load_data(nd.block(mat, "tension", 0.01, o))
            em, sm = load_model(pred, "AB", mat, "tension", 0.01, o)
            series.append((f"tension {o} deg", ORIENT_COLOR[o], MODEL_T_COLOR,
                           gained_ratio(g, ed, sd, eu, su), gained_ratio(g, em, sm, eum, sum_), o == 0))
        for lab, col, mcol, rd, rm, show_m in series:
            if not (np.all(np.isfinite(rd)) and np.all(np.isfinite(rm))):
                raise ValueError(f"F5 {mat} {lab}: non-finite ratio")
            if min(rd.min(), rm.min()) < ylo or max(rd.max(), rm.max()) > yhi:
                raise ValueError(f"F5 {mat} {lab}: ratio {min(rd.min(), rm.min()):.2f}-{max(rd.max(), rm.max()):.2f} "
                                 f"outside the axis {ylo}-{yhi}")
            draw_exp(ax, g, rd, col)
        for lab, col, mcol, rd, rm, show_m in series:   # one AB tension curve: the three runs agree within 0.11 %
            if show_m:
                draw_model(ax, g, rm, mcol)
        finish_axes(ax, EPS_F5[1], [0.04, 0.06, 0.08, 0.10], yhi, [0, 1, 2, 3], xmin=EPS0_F5, ymin=ylo)
        ax.set_xticklabels(["0.04", "0.06", "0.08", "0.1"])
        ax.set_title(nd.SHORT[mat])
        ax.set_xlabel(XLABEL)
        if j == 0:
            ax.set_ylabel("Δσ / Δσ$_\\mathrm{UC}$ since ε = 0.03")
        for lab, _, _, rd, rm, _ in series:
            vals = " / ".join(f"{float(np.interp(a, g, rd)):.2f}" for a in (0.05, 0.07, 0.10))
            mv = " / ".join(f"{float(np.interp(a, g, rm)):.2f}" for a in (0.05, 0.07, 0.10))
            printed.append(f"F5 {nd.SHORT[mat]} {lab:22s} at eps 0.05/0.07/0.10: data {vals}; AB model {mv}")
    panel_letters(axes, dx=-0.12)
    handles = [h_exp(RATE_COLOR[0.01]), h_exp(RATE_COLOR[0.001])] + [h_exp(ORIENT_COLOR[o]) for o in ORIENTS] + \
              [h_model()]
    labels = [f"plane strain {rate_label(0.01)}", rate_label(0.001), "tension 0°", "45°", "90°", "AB model"]
    bottom_legend(fig, geo, handles, labels, handlelength=2.3, columnspacing=1.2)
    return fig, printed


# ---- F6: state-of-deformation ratio, residual and compression-fit factor ------------------------------------------------
def mode_ratio(pred, mat, mode, rate, ori, eps_from=EPS_F6, offset=0.0):
    """Data ratio, model ratios, residuals, f_UC and model/data of one test on its kept loading rows with
    eps >= eps_from (eps_from itself included), to the data's peak strain."""
    b = nd.block(mat, mode, rate, ori)
    ed, sd = load_data(b, offset=offset)
    eu, su = load_uc(mat, rate)
    g = np.r_[eps_from, ed[ed > eps_from + 1e-12]]
    if abs(ed.max() - b["eps_peak"]) > 1e-12:
        raise ValueError(f"{b['key']}: last loading row {ed.max()} is not the peak {b['eps_peak']}")
    dm, du = np.interp(g, ed, sd), np.interp(g, eu, su)
    out = dict(eps=g, data_ratio=dm / du, eps_peak=b["eps_peak"], models={})
    for model, _ in RATIO_MODELS:
        em, sm = load_model(pred, model, mat, mode, rate, ori)
        eum, sum_ = load_model(pred, model, mat, "uniaxial_compression", rate)
        if em.max() < g.max() - 1e-9:
            raise ValueError(f"{model} {b['key']}: the model's loading ends at {em.max()} < {g.max()}")
        mm, mu = np.interp(g, em, sm), np.interp(g, eum, sum_)
        rm = mm / mu
        res = out["data_ratio"] / rm
        f_uc = mu / du
        f_mode = mm / dm
        if np.max(np.abs(f_mode - f_uc / res)) > 1e-12 * np.max(np.abs(f_mode)):
            raise ValueError(f"{model} {b['key']}: model/data != f_UC / residual")
        gg = REVIEW_GRID[(REVIEW_GRID <= ed.max()) & (REVIEW_GRID >= ed.min())]
        rv = dict(eps=gg, f_mode=np.interp(gg, em, sm) / np.interp(gg, ed, sd),
                  f_uc=np.interp(gg, eum, sum_) / np.interp(gg, eu, su))
        rv["resid"] = rv["f_uc"] / rv["f_mode"]
        out["models"][model] = dict(model_ratio=rm, residual=res, f_uc=f_uc, f_mode=f_mode, review=rv)
    return out


def rng(a):
    return float(np.min(a)), float(np.max(a))


def ratio_tables(pred):
    """All mode-ratio numbers: per test (eps >= 0.05, for the curves) and the rows of the CSV (eps >= 0.10)."""
    curves, windows, rows, extra = {}, {}, [], {}
    for mat in MATERIALS:
        for mode, rate, ori in TESTS:
            key = (mat, mode, rate, ori)
            curves[key] = mode_ratio(pred, mat, mode, rate, ori, EPS_F6)
            windows[key] = win = mode_ratio(pred, mat, mode, rate, ori, EPS_RANGE)
            if mode == "plane_strain":                     # sensitivity: the first-step (seating) stress removed
                off = float(nd.block(mat, mode, rate, ori)["sigma_mean"][1])
                extra[key] = (off, mode_ratio(pred, mat, mode, rate, ori, EPS_RANGE, offset=off))
            mr = np.vstack([win["models"][m]["model_ratio"] for m, _ in RATIO_MODELS])
            spread = float(np.max((mr.max(0) - mr.min(0)) / mr.mean(0)))
            for model, _ in RATIO_MODELS:
                d = win["models"][model]
                rows.append(dict(
                    material=mat, short=nd.SHORT[mat], mode=mode, rate_per_s=rate,
                    orientation_deg="" if ori is None else ori, model=model,
                    eps_from=EPS_RANGE, eps_to=round(float(win["eps_peak"]), 6), n_points=int(win["eps"].size),
                    data_ratio_min=rng(win["data_ratio"])[0], data_ratio_max=rng(win["data_ratio"])[1],
                    model_ratio_min=rng(d["model_ratio"])[0], model_ratio_max=rng(d["model_ratio"])[1],
                    residual_min=rng(d["residual"])[0], residual_max=rng(d["residual"])[1],
                    f_UC_min=rng(d["f_uc"])[0], f_UC_max=rng(d["f_uc"])[1],
                    model_over_data_min=rng(d["f_mode"])[0], model_over_data_max=rng(d["f_mode"])[1],
                    residual_at_peak=float(d["residual"][-1]), f_UC_at_peak=float(d["f_uc"][-1]),
                    model_over_data_at_peak=float(d["f_mode"][-1]),
                    model_ratio_spread=spread))
    return curves, windows, rows, extra


ISO_BAND_EPS = 0.25          # F6 isotropic band drawn up to this true strain (beyond it, network stiffening makes the
ISO_BAND_COLOR = "#E6E6E6"   # ratio material-specific: the models' own Arruda-Boyce curves leave the band near 0.2-0.3)


def iso_band(mode, eps):
    """Ratio to uniaxial compression at equal true strain for any isotropic, incompressible, pressure-insensitive
    material (added 25 Nov 2026): between pure-I2 and pure-I1 (neo-Hookean) hyperelasticity, W1, W2 >= 0, and
    rigid-plastic J2 flow. Tension: exp(-eps) .. exp(eps) (J2: 1). Plane strain: R1 exp(-eps) .. R1 with
    R1 = 2 sinh(2 eps) / (exp(eps) - exp(-2 eps)) (J2: 2/sqrt 3); both -> 1 and 4/3 as eps -> 0."""
    eps = np.asarray(eps, float)
    if mode == "tension":
        return np.minimum(np.exp(-eps), 1.0), np.maximum(np.exp(eps), 1.0)
    j2 = 2.0 / np.sqrt(3.0)
    r1 = 2.0 * np.sinh(2.0 * eps) / (np.exp(eps) - np.exp(-2.0 * eps))
    return np.minimum(r1 * np.exp(-eps), j2), np.maximum(r1, j2)


def fig_mode_ratio(pred, curves, windows):
    fig, axes, geo = axes_grid(2, 3, left=0.86, legend_h=0.72, hgap=HGAP2)
    xlims = {"A30 Black": (0.7, [0, 0.2, 0.4, 0.6]), "A70 Black": (0.5, [0, 0.1, 0.2, 0.3, 0.4, 0.5]),
             "A95 Grey": (0.4, [0, 0.1, 0.2, 0.3, 0.4])}
    ylims = {"plane_strain": (1.0, 3.0, [1, 1.5, 2, 2.5, 3]), "tension": (0.5, 2.5, [0.5, 1, 1.5, 2, 2.5])}
    printed, panel_numbers = [], {}
    for i, mode in enumerate(("plane_strain", "tension")):
        for j, mat in enumerate(MATERIALS):
            ax = axes[i, j]
            eb = np.linspace(0.005, ISO_BAND_EPS, 120)                # isotropic band, under everything
            blo, bhi = iso_band(mode, eb)
            ax.fill_between(eb, blo, bhi, color=ISO_BAND_COLOR, lw=0, zorder=0)
            keys = [k for k in curves if k[0] == mat and k[1] == mode]
            lo_all, hi_all, res_ab = np.inf, -np.inf, []
            for key in keys:                                        # experiment
                c = curves[key]
                col = RATE_COLOR[key[2]] if mode == "plane_strain" else ORIENT_COLOR[key[3]]
                draw_exp(ax, c["eps"], c["data_ratio"], col)
                lo_all, hi_all = min(lo_all, c["data_ratio"].min()), max(hi_all, c["data_ratio"].max())
                res_ab.append(windows[key]["models"]["AB"]["residual"])      # eps 0.10 (included) to the peak
            if mode == "plane_strain":                              # model ratio per rate
                draw_keys = keys
            else:                                                   # the three runs agree: the longest path
                draw_keys = [max(keys, key=lambda k: curves[k]["eps_peak"])]
            for key in draw_keys:
                c = curves[key]
                mcol = MODEL_RATE_COLOR[key[2]] if mode == "plane_strain" else MODEL_T_COLOR
                for model, _ in RATIO_MODELS:
                    rm = c["models"][model]["model_ratio"]
                    draw_model(ax, c["eps"], rm, mcol, ls=F6_LS[model])
                    lo_all, hi_all = min(lo_all, rm.min()), max(hi_all, rm.max())
            y0, y1, yt = ylims[mode]
            if lo_all < y0 or hi_all > y1:
                raise ValueError(f"F6 {mat} {mode}: ratios {lo_all:.2f}-{hi_all:.2f} outside {y0}-{y1}")
            xm, xt = xlims[mat]
            finish_axes(ax, xm, xt, y1, yt, ymin=y0)
            r = np.concatenate(res_ab)
            panel_numbers[(mat, mode)] = (float(r.min()), float(r.max()))
            text = f"residual {r.min():.2f}–{r.max():.2f}"
            put(ax, text, (0.975, 0.965, "right", "top"))
            if i == 0:
                ax.set_title(nd.SHORT[mat])
            if j == 0:
                ax.set_ylabel("σ$_\\mathrm{PS}$ / σ$_\\mathrm{UC}$" if mode == "plane_strain"
                              else "σ$_\\mathrm{T}$ / σ$_\\mathrm{UC}$")
            if i == 1:
                ax.set_xlabel(XLABEL)
            printed.append(f"F6 {nd.SHORT[mat]} {mode:12s}: '{text}' (AB residual over eps >= {EPS_RANGE} on "
                           f"{len(keys)} curves; drawn ratios {lo_all:.2f}-{hi_all:.2f})")
    panel_letters(axes, dx=-0.13)
    # one legend, two rows (matplotlib fills columns first): colours on top, line styles below
    h = {"ps1": h_exp(RATE_COLOR[0.01]), "ps2": h_exp(RATE_COLOR[0.001]), "t0": h_exp(ORIENT_COLOR[0]),
         "t45": h_exp(ORIENT_COLOR[45]), "t90": h_exp(ORIENT_COLOR[90]), "exp": h_exp(EXP_GREY),
         "AB": h_model(ls=F6_LS["AB"]), "NODE": h_model(ls=F6_LS["NODE"])}
    from matplotlib.patches import Patch
    h["band"] = Patch(facecolor=ISO_BAND_COLOR, edgecolor="none")
    lab = {"ps1": f"plane strain {rate_label(0.01)}", "ps2": rate_label(0.001), "t0": "tension 0°", "t45": "45°",
           "t90": "90°", "exp": "experiment", "AB": "AB springs", "NODE": "NODE springs", "band": "isotropic reference"}
    order = ["ps1", "exp", "ps2", "AB", "t0", "NODE", "t45", "band", "t90"]
    bottom_legend(fig, geo, [h[k] for k in order], [lab[k] for k in order], ncol=5, y_in=0.44,
                  handlelength=2.4, columnspacing=0.9)
    return fig, printed, panel_numbers


def peak_check(rows, met):
    """Largest |model/data at the peak (here) - model_over_data_peak (newdata_metrics.csv)| over every row."""
    worst = 0.0
    for r in rows:
        q = met[(met["set"] == r["mode"]) & (met["model"] == r["model"]) & (met["material"] == r["material"]) &
                (met["mode"] == r["mode"]) & np.isclose(met["rate_per_s"], r["rate_per_s"])]
        if r["mode"] == "tension":
            q = q[np.isclose(q["orientation_deg"], r["orientation_deg"]) & (q["lam_v_bound"] != "on")]
        if len(q) != 1:
            raise ValueError(f"metrics row for {r['model']} {r['material']} {r['mode']} {r['rate_per_s']} "
                             f"{r['orientation_deg']}: {len(q)} rows")
        worst = max(worst, abs(float(q["model_over_data_peak"].iloc[0]) - r["model_over_data_at_peak"]))
    if worst > 1e-6:
        raise ValueError(f"model/data at the peak differs from newdata_metrics.csv by {worst:.2e}")
    return worst


def write_ratio_outputs(curves, rows, extra, panel_numbers, met):
    """results/newdata_mode_ratio.csv (one row per test and model) and .txt (the summary and the checks)."""
    worst_peak = peak_check(rows, met)
    df = pd.DataFrame(rows)
    head = [
        "# State-of-deformation ratio at equal true strain: residual and compression-fit factor (fig_newdata.py, F6)",
        "# Inputs: results/newdata_predictions.npz (no retraining), ls_newdata blocks (mean curves) and training curves",
        "# Logic of the separate check mode_residual.py (24 Nov 2026): loading branches (kept rows, strictly "
        "increasing strain), linear interpolation at equal true strain",
        "# data_ratio = test data / our training compression curve (same rate); model_ratio = the same model's test run "
        "/ its run along that training curve",
        "# residual = data_ratio / model_ratio; f_UC = model / data on the compression curve; model_over_data = test "
        "model / test data = f_UC / residual at every strain",
        "# Window: eps_from = 0.10 (included) to eps_to = the data's peak strain, every kept loading row in between "
        "(n_points); *_at_peak at eps_to",
        "# model_ratio_spread: max over the window of (max - min) / mean of the AB and NODE model ratios (the same "
        "in both model rows of a test)",
        "# Models: AB and NODE = our visco (B and C of 4 Nov 2026, branch A of 27 Dec 2026), B/C springs Arruda-Boyce "
        "or NODE. Tension: 0.01 /s nominal, lam_v bound off",
    ]
    with open(RATIO_CSV, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(head) + "\n")
        df.to_csv(fh, index=False, float_format="%.6g")

    L = []
    p = L.append
    p("State-of-deformation ratio at equal true strain: residual and compression-fit factor")
    p("fig_newdata.py (F6), 24 Nov 2026; results/newdata_mode_ratio.csv holds every number below")
    p("")
    p("== Definitions (the logic of the separate check mode_residual.py, 24 Nov 2026)")
    p("   data ratio   R_data  = sigma_test,data(eps) / sigma_UC,data(eps)    UC data = our training compression curve at "
      "the test's rate")
    p("   model ratio  R_model = sigma_test,model(eps) / sigma_UC,model(eps)  the same model run along both paths")
    p("   residual     r       = R_data / R_model   (> 1: relative to compression, the data are stiffer in this state "
      "than the model gives)")
    p("   f_UC                 = sigma_UC,model / sigma_UC,data   (the model's own error on its compression curve at "
      "that strain and rate)")
    p("   then, at every strain:  model/data in the test = f_UC / r   (equivalently data/model = r / f_UC)")
    p("   Loading branches only (kept rows, strictly increasing strain); true stress; linear interpolation at equal true "
      "strain.")
    p(f"   Window: eps = {EPS_RANGE:.2f} (included) and every kept loading row above it, up to the data's peak strain "
      "(row 200). Tension: nominal 0.01 /s.")
    p("")
    p("== 1. Panel numbers of figures/uniaxial/mode_ratio.png: AB residual, range over eps >= 0.10 and every curve of "
      "the panel")
    for (mat, mode), (lo, hi) in panel_numbers.items():
        what = "plane strain / compression, 0.01 and 0.001 /s" if mode == "plane_strain" else \
            "tension / compression, 0.01 /s, 0/45/90 deg"
        p(f"   {nd.SHORT[mat]} {what:46s}: {lo:.2f}-{hi:.2f}")
    p("")
    p("== 2. Per test and model, eps 0.10 to the peak: ranges | values at the data's peak strain")
    p("   material test                      model   | residual    f_UC        model/data | at peak: f_UC / resid "
      "= model/data")
    for r in rows:
        o = "" if r["orientation_deg"] == "" else f"{r['orientation_deg']} deg"
        t = f"{'plane strain' if r['mode'] == 'plane_strain' else 'tension'} {r['rate_per_s']:g} /s {o}"
        p(f"   {r['short']:8s} {t:26s} {r['model']:7s} | {r['residual_min']:4.2f}-{r['residual_max']:4.2f}   "
          f"{r['f_UC_min']:4.2f}-{r['f_UC_max']:4.2f}   {r['model_over_data_min']:4.2f}-{r['model_over_data_max']:4.2f}"
          f"  | {r['f_UC_at_peak']:5.3f} / {r['residual_at_peak']:5.3f} = {r['model_over_data_at_peak']:5.3f}")
    p(f"   check: model/data at the peak = model_over_data_peak of newdata_metrics.csv, largest difference over the "
      f"{len(rows)} rows {worst_peak:.1e}")
    p("")
    p("== 3. Spread of R_model between the AB and NODE springs, max over the window of (max - min) / mean")
    seen = set()
    for r in rows:
        k = (r["short"], r["mode"], r["rate_per_s"], r["orientation_deg"])
        if k in seen:
            continue
        seen.add(k)
        o = "" if r["orientation_deg"] == "" else f" {r['orientation_deg']} deg"
        p(f"   {r['short']} {r['mode']:12s} {r['rate_per_s']:g} /s{o}: {100 * r['model_ratio_spread']:.1f} %")
    p("")
    p("== 4. Check against the separate check mode_residual.py (section 1): f_mode = f_UC / resid at its strains")
    p("   (eps 0.10, 0.20, ... up to the data's peak; this script's numbers, the same interpolation)")
    for (mat, mode, rate, ori), c in curves.items():
        o = "" if ori is None else f"{ori} deg"
        for model, _ in RATIO_MODELS:
            rv = c["models"][model]["review"]
            cells = " ".join(f"{e:.2f}:{fm:4.2f}={fu:4.2f}/{rs:4.2f}" for e, fm, fu, rs in
                             zip(rv["eps"], rv["f_mode"], rv["f_uc"], rv["resid"]))
            p(f"   {nd.SHORT[mat]} {mode:12s} {rate:<5g} {o:6s} {model:6s} {cells}")
    p("   That check's ranges were read on these strains only; the ranges above also cover the strains between them and "
      "up to the peak, so they can be wider.")
    p("")
    p("== 5. Sensitivity (not in the figure): plane-strain AB residual with the first-step (seating) stress removed "
      "from the data")
    for (mat, mode, rate, ori), (off, w) in extra.items():
        res = w["models"]["AB"]["residual"]
        base = [r for r in rows if r["material"] == mat and r["mode"] == mode and r["rate_per_s"] == rate
                and r["model"] == "AB"][0]
        at = " ".join(f"{e:.1f}:{float(np.interp(e, w['eps'], res)):.2f}" for e in (0.1, 0.2, 0.3, 0.4)
                      if e <= w["eps"].max())
        p(f"   {nd.SHORT[mat]} plane strain {rate:g} /s: offset {off:.3f} MPa; residual {res.min():.2f}-{res.max():.2f} "
          f"(as given {base['residual_min']:.2f}-{base['residual_max']:.2f}); at eps {at}")
    with open(RATIO_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    return df


# ---- captions ----------------------------------------------------------------------------------------------------------
def write_captions():
    txt = f"""Captions of the loading-scenario figures (fig_newdata.py, 24 Nov 2026)
Data: plane strain and uniaxial tension of Shen and Boyce (2026; workbooks of 23 Nov 2026). Models trained on
uniaxial compression only (no retraining). True strain and true stress, positive in the loading sense.

Line styles (all figures, as in our paper's Fig. 7A): experiment = thick translucent solid line (shaded band: min-max of
the tests, plane strain and tension; the uniaxial compression curve is our training curve); model = thin dashed line in
a darker shade of the same colour (tension: dark grey, one isotropic prediction for the three print orientations). The
model's unloading is drawn until its stress reaches zero or until the data reach zero force (first unloading point at
or below 1 % of the data's peak stress), whichever comes first.

Loading NRMSE (number on F1 and F2): root-mean-square difference between the model and the mean experimental curve over
the loading branch, divided by the range (max - min) of the mean curve, on true stress. It is not the paper's NRMSE
(whole curve, P11). On the training curves the same loading NRMSE is 1.9-3.3 %.

F1, figures/plane_strain/plane_strain_vs_uniaxial.png. Plane-strain compression and uniaxial compression at 0.01 and
0.001 s-1; rows: our model with AB springs and with NODE springs. Number: plane-strain loading NRMSE, mean over the two
rates.

F2, figures/uniaxial/tension_vs_compression.png. Uniaxial tension at a nominal 0.01 s-1 (over the grip separation;
the gauge rate is at least this) for the three print orientations (0, 45, 90 deg) and uniaxial compression at
0.01 s-1. The model is run along each orientation's measured
path; the three runs coincide on loading (within 0.11 %) and the run along the 0 deg path is drawn (dark grey: the
model has no orientation). Number: range of the tension loading NRMSE over the three orientations, each against its
own run. Insets (A70, A95): the tension curves alone on their own scale.

F3, figures/uniaxial/invariant_paths.png. Paths of the three tests in the (I1, I2) plane up to their largest stretch.
Grey: the region attainable by an incompressible solid, bounded by uniaxial tension (below) and uniaxial compression
(above). Arrow: the I1 range of our training curves (all four rates).

F5, results/check_figures/small_strain_isotropy.png (--check-figures). Stress gained since a true strain of 0.03, test over uniaxial compression
at the same rate: [sigma(eps) - sigma(0.03)] / [sigma_UC(eps) - sigma_UC(0.03)] (tension over the 0.01 s-1 compression
curve). Starting at 0.03 removes the seating stress of the first plane-strain step and the soft toe of the
A70 and A95 compression curves; at 0.1 the value is the chord-modulus ratio over 0.03-0.1. Dashed: the same ratio for
our AB model (springs depending on I1 only) run in the same modes and rates; its three tension runs coincide.

F6, figures/uniaxial/mode_ratio.png. Test over uniaxial compression at equal true strain, from 0.05 to the test's peak
strain: row 1 plane strain (0.01 and 0.001 s-1), row 2 tension (0.01 s-1, three orientations). Thick: data (test data
over our compression training curve at the same rate; the plane-strain data keep the seating stress of their first
step, which raises their ratio most at small strain). Thin: each model's test run over its own run along that
compression curve, dashed for AB springs, dash-dotted for NODE springs; one curve per model in tension (the three
orientation runs coincide). Number: residual = data ratio / AB model ratio, range
over true strain >= 0.1 and over the curves of the panel. With f_UC = model / data on the compression curve at the same
strain, model / data in the test = f_UC / residual at every strain (results/newdata_mode_ratio.csv and .txt). Grey band
(added 25 Nov 2026), isotropic reference up to a true strain of 0.25: incompressible, pressure-insensitive response
between pure-I1 (neo-Hookean) and pure-I2 hyperelasticity and rigid-plastic J2 flow; as the strain vanishes every
isotropic incompressible material gives tension / compression = 1 and plane strain / compression = 4/3. In tension the
band holds for any such material (at equal true strain, tension and compression reach nearly the same invariants); in
plane strain the invariants are larger than in compression, so network stiffening (as in the Arruda-Boyce and NODE
springs of the models) can raise the ratio above the band.
"""
    CAPTIONS.write_text(txt, encoding="utf-8")


# ---- main --------------------------------------------------------------------------------------------------------------
def main():
    pred = Predictions()
    met = read_metrics()
    curves, windows, rows, extra = ratio_tables(pred)
    out_f6 = {}

    def f6():
        fig, printed, numbers = fig_mode_ratio(pred, curves, windows)
        out_f6["numbers"] = numbers
        return fig, printed

    jobs = [("F1", lambda: fig_plane_strain(pred, met)), ("F2", lambda: fig_tension(pred, met)),
            ("F3", fig_invariants), ("F6", f6)]
    if "--check-figures" in sys.argv:                 # 24 Nov: check figures only on request
        jobs.append(("F5", lambda: fig_small_strain(pred)))
    for key, make in jobs:
        fig, printed = make()
        OUT[key].parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT[key], dpi=300, facecolor="white")
        plt.close(fig)
        for line in printed:
            print(line)
        print(f"{key} written: {OUT[key]}")
    write_ratio_outputs(curves, rows, extra, out_f6["numbers"], met)
    print(f"written: {RATIO_CSV}\nwritten: {RATIO_TXT}")
    write_captions()
    print(f"written: {CAPTIONS}")


if __name__ == "__main__":
    main()
