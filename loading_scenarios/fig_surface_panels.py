"""Row C of the figure of the new loading modes (fig_main_newmodes.py: Fig. 10 and Fig. S14), 25 Nov 2026: the stress
surface of our visco model (NODE or AB springs, SURF_MODEL) for A30, A70 and A95, with the measured loading paths drawn
on it. Panels a-c of figures/analysis/stress_surface.png redrawn in the paper's conventions (paper_style.py); its panel
d (box plots) is dropped. The notes below describe the version of 25 Nov 2026; the dated comments at the settings
(MESH_LINES, PATH_STYLE, MODE_TICKS, MODE_LABEL, ERR_MAX, ERR_RAMP, ERR_LOG, SURF_MODEL) record the changes of 26 and
28 Nov 2026 (no surface outline, the measured curves as coloured lines or circles, the mode axis with ticks and the
definition of kappa as its label, the slate-blue ramp on a linear 0-100 % scale).

Nothing is computed anew and nothing is trained: the surface, the measured paths and the model along them are read
from results/stress_surface.npz (written by stress_surface.py on 24 Nov 2026: the NODE model's TRUE stress sigma11 on
21 proportional rays at 0.01 /s, loading only, and the kept loading rows of the measured curves with the NODE model
driven along them). stress_surface.py, its npz and paper_style.py are only read.

What a panel shows
  * Surface: the NODE model (A + B + C, B/C springs NODE) along monotonic PROPORTIONAL paths from the undeformed state,
    free face sigma33 = 0, engineering clock |d lam1/dt| = 0.01 /s. z = nominal P11 = sigma11 / lam1 (default) or the
    true sigma11 (the copy for figures/true/). Every surface point is the end point of its own radial path.
  * x: the stretch lam1 along the load (< 1 compression, > 1 tension), the paper's P11-lam convention.
  * y: the mode kappa = -ln lam2 / ln lam1, from plane strain (kappa = 0, lam2 = 1) to uniaxial loading (kappa = 1/2,
    lam2 = lam3 = lam1^-1/2); the ends are labelled in words. kappa is the nu = -eps2/eps1 of stress_surface.py
    written in stretches (eps = ln lam), so each kappa is one proportional path and the domain is a rectangle.
    Rejected (rendered and compared on 25 Nov 2026): lam2 itself (the domain pinches to a point at
    lam1 = 1, and the uniaxial edge lies above plane strain in compression but below it in tension, so the mode cannot
    be read along one axis; in A95's tension window the two edges are 0.12 apart), and -lam2/lam1 (= -lam1^-(1+kappa):
    dominated by lam1, -1 for every mode at lam1 = 1; the domain is a thin curved sliver seen almost edge-on).
  * lam1 window per material (LAM_WIN): the range of the new tests with a small margin. The compression training path
    runs on to lam1 0.35 / 0.33 / 0.32, where P11 reaches -2.9 / -18.9 / -94 MPa and the surface (plane-strain edge)
    far more; in that range the tension side would be a flat strip. Inside the window the path is drawn to the left
    edge.
  * Paths: compression (training), our training curve at 0.01 /s: a plain dark line, no error colour. Plane strain
    and tension 0, 45, 90 deg at 0.01 /s (mean curves of the tests; A70 plane strain is a single test), the
    PREDICTIONS: drawn at the measured stress as thick lines coloured by the relative error
    e = |model - data| / (max - min of that test's loading data) x 100 %, in the plotted measure, model = the NODE
    model driven along that data path. Every plane-strain and tension loading curve starts at zero stress, so the
    range is the test's peak stress (equal within 4e-5). The model along a measured path is the surface's edge there
    (kappa 0 or 1/2): thin dark outline (the paper's model = thin solid line); one isotropic edge for the three print
    orientations.
  * Labels "compression (training)" (two lines), "plane strain", "tension" along the projected paths: each at the first
    anchor (PATH_LABELS) whose box clears the z axis, the tick labels and the labels already placed; "tension" above
    the highest of the three prints (A95's prints do not overlap).
  * Colour: one teal, light (0 %) to dark (ERR_MAX, set at the largest error),
    linear in OKLab lightness (calm; no red, which reads as alarm). Teal is the hue of 0.01 /s in rows 1-2, the rate
    of every path here; the first draft's blue is 0.001 /s in row 1 (ERR_RAMPS keeps it; ERR_RAMP switches). A darker
    casing keeps the light end visible on the grey surface. One colour bar for the row (draw_colorbar), with the note
    "NODE springs, 0.01 s^-1".
  * Axes as the 2-D rows: z label read bottom to top, x ticks with one decimal (1.0). No tick marks on the mode axis
    (words at its ends) and no z tick in the lowest 7 % (the corner); A30 x ticks 0.6 / 1.0 / 1.4 (a 1.8 sat on the
    line of A70's "uniaxial"). These choices, the teal ramp, the colour-bar label "% of measured peak stress" and the
    caption were checked on 25 Nov 2026.

API (the script that assembles the 3 x 3 figure imports this module)
  info = draw_surfaces(fig, axes3d, measure="nominal", titles=True, labels=True)
      axes3d: three Axes created by the caller with projection="3d", already at their final position and size (the
      path labels are placed after one fig.canvas.draw(), rotated along the projected paths; do not resize the axes
      or the figure afterwards). Draws A30, A70, A95 (titles "A30", "A70", "A95"; titles=False if the columns are
      titled elsewhere). Returns dict: mappable (ScalarMappable), label (horizontal bar), label_vertical (two lines,
      shorter, for a vertical bar), ticks, extend, note, handles + labels (two
      optional legend items that do not repeat the direct labels; the tube handle is a tuple, use HandlerTuple),
      numbers (per material: z limits, surface range, per path error min / median / max [%]), lam_window, measure.
  draw_colorbar(fig, cax, info, orientation="horizontal", note=True)
      the shared colour bar: horizontal (label above, note to the right) or vertical (label and note on two lines,
      the note above the bar; a bar of about 2 in or more)
  panel_letters_3d(axes3d, start=6)   bold upper-case letters for 3-D axes (PS.panel_letters needs 2-D axes): G, H, I
  caption(measure)                     the caption text of the row
  PANEL_W, PANEL_H                     the 3-D axes size used in the preview [in], centred on the columns of
                                       fig_newdata.axes_grid (left 1.12, panel 2.45, gap 0.52 in)
Checks (CLI): 1. P11 of the npz data = ls_newdata P11 (blocks P11_mean, training-curve P11): 7e-15 MPa; 2. the NODE
  model in the npz = results/newdata_predictions.npz along the same rows (15 curves): identical; 3. the drawn surface
  edge at the data stretches = the model along the data paths: 1.7e-3 of the peak (A70 compression at lam1 0.99, where
  our training curve starts at lam1 0.998 instead of 1); every other path <= 2.4e-4 (PCHIP between the grid samples,
  largest at A95's tension knee near lam1 1.02), invisible at print size.
CLI: py -3.13 -B fig_surface_panels.py [--measure nominal|true|both] [--out DIR] [--no-check]
     writes surface_row_<measure>.png (+ _caption.txt) to DIR (default: the folder paper_figs/surface in the
     system's temporary directory), prints the numbers and the checks; a few seconds.
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb as _to_rgb  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

import paper_style as PS  # noqa: E402  (conventions; also sets fig_newdata's rcParams)
import stress_surface as SS  # noqa: E402  (npz path, materials, rate, tension end, darker_rgb; read only)

FN, plt = PS.FN, PS.plt

NPZ = Path(SS.OUT_NPZ)
MATS = tuple(SS.MATS)                                  # "A30 Black", "A70 Black", "A95 Grey"
SHORT = {m: m.split()[0] for m in MATS}
RATE = SS.RATE                                         # 0.01 /s
LAM_T_END = math.exp(SS.EPS_T)                         # 1.859: the tension end of every ray of the npz
PREVIEW_DIR = Path(tempfile.gettempdir()) / "paper_figs" / "surface"     # standalone previews only

# the measured loading paths in the npz: (test, kappa, group); kappa 1/2 uniaxial, 0 plane strain
PATHS = (("compression", 0.5, "compression"), ("plane strain", 0.0, "plane strain"),
         ("tension 0", 0.5, "tension"), ("tension 45", 0.5, "tension"), ("tension 90", 0.5, "tension"))
PREDICTED = ("plane strain", "tension 0", "tension 45", "tension 90")

# ---- per material: lam1 window, x ticks, path-label anchors ---------------------------------------------------------
LAM_WIN = {"A30 Black": (0.48, LAM_T_END), "A70 Black": (0.60, 1.50), "A95 Grey": (0.65, 1.35)}
# x ticks (and the lam1 mesh lines): none at the window's left corner, where the axis meets the mode axis, and none
# at A30's right end (25 Nov 2026: a "1.8" there sat 0.11 in from A70's "uniaxial", on the same line)
X_TICKS = {"A30 Black": (0.6, 1.0, 1.4), "A70 Black": (0.8, 1.0, 1.2, 1.4), "A95 Grey": (0.8, 1.0, 1.2)}
# path labels, along the projected path: (group, text, path drawn, side: +1 above the path, -1 below, anchors as
# fractions of the path's lam1 span inside the window, tried in order: the first whose box clears the z axis, the
# tick labels and the labels already placed is kept)
# "tension top" = the highest of the three tension prints at each lam1 (25 Nov 2026, assembled figure: placed along
# the 0 deg print, the label sat on the 90 deg tube of A95, whose prints do not overlap; 0.0 pt apart in the true copy)
PATH_LABELS = (
    ("compression", "compression\n(training)", "compression", 1, np.linspace(0.45, 0.95, 11)),
    ("tension", "tension", "tension top", 1, np.linspace(0.45, 0.85, 9)),
    ("plane strain", "plane strain", "plane strain", -1, np.linspace(0.45, 0.80, 8)),
)
KAPPA_MESH = (0.125, 0.25, 0.375)                     # thin lines of constant kappa on the surface
MESH_LINES = False                                     # 26 Nov 2026: no grid lines on the surface (outline kept)
# 26 Nov 2026, later: no black outline either (only the grey surface); the measured plane-strain and tension
# curves as spaced open circles coloured by the prediction error (instead of tubes), their UNLOADING too, lighter; the
# compression training curve dashed (its unloading lighter). The unloading points are not on the surface (loading
# only): their colour is the error of the model's unloading prediction along the same rows (newdata_predictions.npz).
SURF_OUTLINE = False
PATH_STYLE = "circles"                                 # "circles" or "tubes" (the 25 Nov style)
SHOW_UNLOADING = True
N_MARK_LOAD, N_MARK_UNLOAD = 22, 16                    # circles per branch, evenly spaced along the projected path
MARK_S, MARK_LW = 15.0, 1.05                           # circle area [pt^2] and edge width [pt]
ALPHA_UNLOAD = 0.38                                    # unloading: circles and dashed line
COMP_LS = (0, (4.0, 2.4))                              # compression training curve: dashed
# 26 Nov 2026: the mode axis gets tick marks and numbers (kappa = -ln lam2 / ln lam1: 0 plane strain, 1/2
# uniaxial) instead of the words "plane strain" / "uniaxial" at its ends; its label: the definition -ln lam2 / ln lam1
# as an upright fraction (the definition, not the symbol kappa)
MODE_TICKS = {0.0: "0", 0.25: "1/4", 0.5: "1/2"}
MODE_LABEL = r"$-\dfrac{\ln\lambda_2}{\ln\lambda_1}$"   # 26 Nov 2026: the definition of kappa, not the symbol
MODE_LABEL_ALONG = False     # True: the label along the mode axis (mplot3d's rotation); False: upright
MODE_LABEL_PAD = 10.0        # upright fraction clear of the "1/4" tick (4: touched it; 14: far from the axis)

# ---- style ----------------------------------------------------------------------------------------------------------
# [%] top of the colour bar. 28 Nov 2026: linear 0-100 % of the data range (was log 1-40 %, which made 5-10 %
# errors look dark and put the largest error at the darkest colour)
ERR_MAX = 100.0
# Error ramp: one hue, light (0 %) -> dark (ERR_MAX), linear in OKLab lightness. Teal (25 Nov 2026): the hue of
# 0.01 /s in rows 1-2 (FN.RATE_COLOR[0.01] #6FAF9D, OKLab L 0.705), the rate of every path here, so no colour of the
# figure gets a second meaning; blue is 0.001 /s in row 1. Steps: SS.darker_rgb(#6FAF9D, dL) for dL -0.12 ... +0.36
# (L 0.825 -> 0.345). The first draft's blue (a sequential blue, steps 200-700, about the same lightness span) is kept
# as ERR_RAMPS["blue"]; switch with ERR_RAMP.
ERR_RAMPS = {
    "teal": tuple(SS.darker_rgb(_to_rgb(FN.RATE_COLOR[0.01]), dL=d) for d in (-0.12, -0.04, 0.04, 0.12, 0.20, 0.28, 0.36)),
    # = #94d6c3 #7bbca9 #63a291 #4a8a79 #327262 #175b4c #014437
    "blue": ("#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"),
    # 26 Nov 2026: the slate-blue ramp of a recalibration figure later removed from the paper, on its log scale
    "slate": ("#EEF3F8", "#D3DFEC", "#A9C0DA", "#7698BE", "#4C719C", "#2C4E76"),
}
ERR_RAMP = "slate"       # 26 Nov 2026: that ramp (blue before, teal on 25 Nov); linear since 28 Nov
ERR_LOG = None           # log colour scale (lo, hi) [% of the data range]; None: linear 0-ERR_MAX (28 Nov 2026)
ERR_TICKS_LOG = (1, 2, 5, 10, 20, 40)
# 28 Nov 2026 (the log bar made the errors look large; options explored): ticks of the linear scale (ERR_LOG None),
# discrete classes (bin edges, None = continuous) and the part of the ramp used (1.0 = up to the darkest colour)
ERR_TICKS_LIN = (0, 25, 50, 75, 100)
ERR_BINS = None
ERR_RAMP_SPAN = (0.0, 1.0)
SURF_MODEL = "AB"        # default; fig_main_newmodes.py sets AB or NODE for each figure; the npz holds both grids
ERR_STEPS = ERR_RAMPS[ERR_RAMP]
ERR_FROM = 0                                           # first step of ERR_STEPS used (0: all)
SURF_RGB = np.array([0.885, 0.885, 0.875])             # the model surface: light neutral grey, shaded
MESH, EDGE, DARK = "#8F8F8F", "#3C3C3C", PS.DARK
LW_TUBE, LW_CASE, LW_TRAIN, LW_EDGE, LW_MESH = 2.5, 3.7, 1.9, 0.85, 0.45
ELEV, AZIM = 24.0, -122.0
BOX_ASPECT, ZOOM = (1.65, 1.0, 1.08), 0.87
PANEL_W, PANEL_H = 3.05, 2.85                          # 3-D axes size in the preview [in]
FS_TICK3, FS_LABEL3, FS_PATH = FN.FS_TICK - 1.0, FN.FS_LABEL - 1.0, FN.FS_TEXT - 0.5
LABEL_GAP = 4.0                                        # points between a path and its label


# ---- data -------------------------------------------------------------------------------------------------------------
def load(npz=NPZ):
    return dict(np.load(npz))


def ray_sigma(Z, mat, j, eps1):
    """sigma11 of ray j (kappa = nu[j]) at the signed strains eps1: PCHIP on the npz samples, compression and tension
    sides separately (both start at the origin)."""
    E, S = Z[f"grid|{SURF_MODEL}|{mat}|eps1"], Z[f"grid|{SURF_MODEL}|{mat}|sigma11"]
    nC = int(Z[f"grid|{SURF_MODEL}|{mat}|n_compression_rows"])
    eps1 = np.asarray(eps1, float)
    if eps1.min() < E[0, j] - 1e-12 or eps1.max() > E[-1, j] + 1e-12:
        raise ValueError(f"{mat}: strain beyond the computed ray {j}")
    ec, sc = E[:nC, j][::-1], S[:nC, j][::-1]                # origin -> compression end
    et, st = E[nC - 1:, j], S[nC - 1:, j]                    # origin -> tension end
    out = np.empty_like(eps1)
    c = eps1 <= 0.0
    out[c] = PchipInterpolator(-ec, sc)(-eps1[c])
    out[~c] = PchipInterpolator(et, st)(eps1[~c])
    return out


def surface_grid(Z, mat, measure):
    """The surface for drawing, on the lam1 window: every ray of the npz (21 values of kappa) resampled at 61 + 51 equal
    steps of eps1 plus 26 steps up to |eps1| = 0.05 on each side (the knee near lam1 = 1) and the x-tick stretches
    (mesh lines). Returns lam1, kappa, z (rows: lam1 increasing; columns: kappa)."""
    lo, hi = LAM_WIN[mat]
    # the x-tick stretches are sampled only for the mesh lines (without them, the extra rows left light bands in the
    # shading: 26 Nov 2026)
    xt = [v for v in X_TICKS[mat] if lo < v < hi and v != 1.0] if MESH_LINES else []
    ac = SS._merge(np.linspace(0.0, -math.log(lo), 61), np.linspace(0.0, 0.05, 26),
                   [-math.log(v) for v in xt if v < 1.0])
    at = SS._merge(np.linspace(0.0, math.log(hi), 51), np.linspace(0.0, 0.05, 26),
                   [math.log(v) for v in xt if v > 1.0])
    eps = np.r_[-ac[::-1], at[1:]]
    sig = np.column_stack([ray_sigma(Z, mat, j, eps) for j in range(len(Z["nu"]))])
    E = Z[f"grid|{SURF_MODEL}|{mat}|eps1"]
    lam1 = np.repeat(np.exp(eps)[:, None], E.shape[1], axis=1)
    kap = np.repeat(Z["nu"][None, :], len(eps), axis=0)
    return lam1, kap, PS.stress(sig, lam1, measure)


def path_arrays(Z, mat, test, measure):
    """A measured path (kept loading rows): lam1, data z, NODE model z along it, relative error [%] in the measure."""
    e, s = Z[f"data|{mat}|{test}|eps1"], Z[f"data|{mat}|{test}|sigma"]
    m = Z[f"err|{SURF_MODEL}|{mat}|{test}|model"]
    lam1 = np.exp(e)
    zd, zm = PS.stress(s, lam1, measure), PS.stress(m, lam1, measure)
    rng = float(np.max(zd) - np.min(zd))
    return lam1, zd, zm, 100.0 * np.abs(zm - zd) / rng


def err_cmaps():
    """Core colour map (ERR_RAMP, light -> dark), its casing (each colour darker), and the linear norm 0-ERR_MAX %."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
    steps = [to_rgb(c) for c in ERR_STEPS]
    core = LinearSegmentedColormap.from_list(f"err_{ERR_RAMP}", steps[ERR_FROM:] if ERR_FROM else steps)
    if tuple(ERR_RAMP_SPAN) != (0.0, 1.0):          # 28 Nov 2026: use only part of the ramp (cap the darkest colour)
        core = LinearSegmentedColormap.from_list(f"err_{ERR_RAMP}_span", core(np.linspace(*ERR_RAMP_SPAN, 64)))
    if ERR_BINS:                                     # 28 Nov 2026: discrete classes (BoundaryNorm), one colour each
        from matplotlib.colors import BoundaryNorm, ListedColormap
        cols = core(np.linspace(0.0, 1.0, len(ERR_BINS) - 1))
        return (ListedColormap(cols), ListedColormap([SS.darker_rgb(c[:3], dL=0.20) for c in cols]),
                BoundaryNorm(ERR_BINS, len(ERR_BINS) - 1))
    lin = core(np.linspace(0.0, 1.0, 64))
    case = LinearSegmentedColormap.from_list(f"err_{ERR_RAMP}_case", [SS.darker_rgb(c, dL=0.20) for c in lin])
    if ERR_LOG:
        from matplotlib.colors import LogNorm
        return core, case, LogNorm(*ERR_LOG)
    return core, case, Normalize(0.0, ERR_MAX)


# ---- drawing ----------------------------------------------------------------------------------------------------------
def _minus(v):
    return f"{v:g}".replace("-", "\u2212")


def _shade(X, Y, Zs, xlim, zlim):
    """Face colours: light neutral grey under a soft light from the viewer's upper left, on the coordinates as drawn."""
    sx = (X - xlim[0]) / (xlim[1] - xlim[0]) * BOX_ASPECT[0]
    sy = Y / 0.5 * BOX_ASPECT[1]
    sz = (Zs - zlim[0]) / (zlim[1] - zlim[0]) * BOX_ASPECT[2]
    P = np.stack([sx, sy, sz], axis=-1)
    n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-15
    el, az = math.radians(ELEV + 30.0), math.radians(AZIM - 35.0)
    Ld = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    shade = 0.80 + 0.22 * np.abs(n @ Ld)
    rgb = np.clip(SURF_RGB[None, None, :] * shade[..., None], 0.0, 1.0)
    return np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,))], axis=-1)


def _zlim_ticks(z_all):
    """z limits with a 4 % margin and 3-5 round ticks inside them (steps 1, 2, 2.5, 5 x 10^k)."""
    from matplotlib.ticker import MaxNLocator
    lo, hi = float(np.min(z_all)), float(np.max(z_all))
    pad = 0.04 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    for nb in (4, 5, 6, 7):
        t = [float(v) for v in MaxNLocator(nbins=nb, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi) if lo <= v <= hi]
        if len(t) >= 3:
            break
    # no tick in the lowest 7 % (the corner where the z axis meets the mode axis; A30's -3), if 3 ticks remain
    t_up = [v for v in t if v - lo >= 0.07 * (hi - lo)]
    return (lo, hi), (t_up if len(t_up) >= 3 else t)


def _axes_style(ax, mat, zlim, zt, measure):
    lo, hi = LAM_WIN[mat]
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
    # the mode axis: tick marks and numbers (26 Nov 2026), as the other two axes
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.0, 0.5)
    ax.set_zlim(*zlim)
    xt = X_TICKS[mat]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{v:.1f}" for v in xt])                   # one decimal, as rows 1-2 (1.0, not 1)
    ax.set_yticks(list(MODE_TICKS))
    ax.set_yticklabels(list(MODE_TICKS.values()), ha="right")      # the numbers end at the axis, clear of the x ticks
    ax.set_zticks(zt)
    ax.set_zticklabels([_minus(v) for v in zt])
    ax.tick_params(axis="both", labelsize=FS_TICK3, pad=0)
    ax.set_xlabel(PS.LAM_LABEL, fontsize=FS_LABEL3, labelpad=5)
    if MODE_LABEL_ALONG:
        ax.yaxis.set_rotate_label(True)
        ax.set_ylabel(MODE_LABEL, fontsize=FS_LABEL3, labelpad=MODE_LABEL_PAD)
    else:
        ax.yaxis.set_rotate_label(False)                           # upright, not along the axis
        ax.set_ylabel(MODE_LABEL, fontsize=FS_LABEL3, labelpad=MODE_LABEL_PAD, rotation=0)
    ax.zaxis.set_rotate_label(False)                               # read bottom to top, as the 2-D y labels
    ax.set_zlabel(PS.stress_label(measure), fontsize=FS_LABEL3, labelpad=2, rotation=90)


def _tube(ax, x, y, z, err, cmaps, zorder):
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    core, case, norm = cmaps
    pts = np.column_stack([x, y, z])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    e = np.clip(0.5 * (err[:-1] + err[1:]), norm.vmin, norm.vmax)
    for cmap, lw, dz in ((case, LW_CASE, 0.0), (core, LW_TUBE, 0.05)):
        ax.add_collection3d(Line3DCollection(segs, colors=cmap(norm(e)), linewidths=lw, capstyle="round",
                                             joinstyle="round", zorder=zorder + dz))


MARK_STEP = 0.042                                      # circle spacing: arc length in (lam1 / window, z / z range)


def _even(x, z, n, xr, zr):
    """Indices evenly spaced by arc length along (x, z) scaled by the ranges xr, zr, one every MARK_STEP (at most n;
    at least 4; always the two ends): a short path gets fewer circles, all paths the same spacing."""
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x) / xr, np.diff(z) / zr))]
    if s[-1] <= 0:
        return np.array([0, x.size - 1])
    n = int(np.clip(round(s[-1] / MARK_STEP) + 1, 4, n))
    if x.size <= n:
        return np.arange(x.size)
    return np.unique(np.searchsorted(s, np.linspace(0.0, s[-1], n)).clip(0, x.size - 1))


def _circles(ax, x, y, z, err, cmaps, n, alpha, zorder, xr, zr):
    """Open circles at about n evenly spaced points of a measured path, edge coloured by the prediction error."""
    core, _, norm = cmaps
    k = _even(np.asarray(x), np.asarray(z), n, xr, zr)
    cols = core(norm(np.clip(np.asarray(err)[k], norm.vmin, norm.vmax)))
    cols[:, 3] = alpha
    ax.scatter(np.asarray(x)[k], np.asarray(y)[k], np.asarray(z)[k], s=MARK_S, facecolors="none", edgecolors=cols,
               linewidths=MARK_LW, depthshade=False, zorder=zorder)


_PRED = {}


def _unloading(mat, test, measure, rng):
    """The measured unloading rows of a test inside nothing (all rows; the caller windows them): lam1, data z, error [%]
    of the model's unloading prediction along the same rows (newdata_predictions.npz), with the loading range rng of
    the data in the measure as in path_arrays. test: "plane strain", "tension 0/45/90" or "compression"."""
    import ls_newdata as nd
    if "p" not in _PRED:
        _PRED["p"] = FN.Predictions()
    if test == "compression":
        u = nd.training_uc(mat, RATE)
        sel = u["keep"] & (u["branch"] == "unloading")
        lam1 = np.exp(-u["eps_true"][sel])
        return lam1, PS.stress(-u["sigma_true"][sel], lam1, measure), None
    mode, sgn = ("plane_strain", -1.0) if test == "plane strain" else ("tension", 1.0)
    ori = None if mode == "plane_strain" else int(test.split()[1])
    b = nd.block(mat, mode, RATE, ori)
    p = _PRED["p"].get(SURF_MODEL, mat, mode, RATE, ori)
    if p["eps"].shape != b["eps_true"].shape or np.max(np.abs(p["eps"] - b["eps_true"])) > 1e-12:
        raise ValueError(f"{mat} {test}: model rows differ from the data rows")
    sel = b["keep"] & (b["branch"] == "unloading")
    e = sgn * b["eps_true"][sel]
    lam1 = np.exp(e)
    zd = PS.stress(sgn * b["sigma_mean"][sel], lam1, measure)
    zm = PS.stress(sgn * p["sig"][sel], lam1, measure)
    return lam1, zd, 100.0 * np.abs(zm - zd) / rng


def _label_along(ax, pts, x_anchor, text, side):
    """Text along a drawn 3-D path (pts (n, 3), lam1 first), parallel to its projection at lam1 = x_anchor and LABEL_GAP
    points off it, above (side +1) or below (-1). The projection must be final (axes at their final position)."""
    from mpl_toolkits.mplot3d import proj3d
    x2, y2, _ = proj3d.proj_transform(pts[:, 0], pts[:, 1], pts[:, 2], ax.get_proj())
    P = ax.transData.transform(np.column_stack([x2, y2]))
    i = int(np.argmin(np.abs(pts[:, 0] - x_anchor)))
    k = max(3, len(pts) // 30)
    a, b = max(i - k, 0), min(i + k, len(pts) - 1)
    ang = math.degrees(math.atan2(P[b, 1] - P[a, 1], P[b, 0] - P[a, 0]))
    if ang > 90.0:
        ang -= 180.0
    elif ang < -90.0:
        ang += 180.0
    n = np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))]) * side * LABEL_GAP
    return ax.annotate(text, xy=(x2[i], y2[i]), xycoords="data", xytext=(float(n[0]), float(n[1])),
                       textcoords="offset points", rotation=ang, rotation_mode="anchor", ha="center",
                       va="bottom" if side > 0 else "top", fontsize=FS_PATH, linespacing=1.05, zorder=6,
                       annotation_clip=False)


def _place_path_labels(ax, paths):
    """The three path labels of a panel (PATH_LABELS), each at the first anchor whose box clears the z axis (line, tick
    labels, label), the x and mode tick labels, the x label and the labels already placed. paths: {test: (lam1, kappa,
    z)} inside the window. Call after a draw of the finished figure (final projection and tick-label positions)."""
    r = ax.figure.canvas.get_renderer()
    pad = 2.0                                  # [px] clearance

    # tick labels as drawn: the first len(locs) of majorTicks, read directly (get_ticklabels() would reset a 3-D
    # axis' labels to 2-D positions; Tick objects beyond the current locations are stale, e.g. from an earlier draw)
    def drawn(axis):
        n = len(axis.get_majorticklocs())
        return [t.label1.get_window_extent(r) for t in axis.majorTicks[:n]
                if t.label1.get_visible() and t.label1.get_text()]

    blockers = [ax.zaxis.line.get_window_extent(r), ax.zaxis.label.get_window_extent(r),
                ax.xaxis.label.get_window_extent(r)]
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        blockers += drawn(a)
    z_right = max(b.x1 for b in [ax.zaxis.line.get_window_extent(r)] + drawn(ax.zaxis))
    placed = []
    for grp, text, test, side, fracs in PATH_LABELS:
        lam1, kap, z = paths[test]
        pts = np.column_stack([lam1, np.full_like(lam1, kap), z])
        x0, x1 = float(lam1.min()), float(lam1.max())
        chosen = None
        for f in fracs:
            an = _label_along(ax, pts, x0 + f * (x1 - x0), text, side)
            bb = an.get_window_extent(r)
            clear = bb.x0 > z_right + pad and not any(bb.expanded(1.0, 1.0).padded(pad).overlaps(b)
                                                      for b in blockers + placed)
            if clear:
                chosen = bb
                break
            an.remove()
        if chosen is None:                     # nothing clears: keep the first anchor (reported)
            an = _label_along(ax, pts, x0 + fracs[0] * (x1 - x0), text, side)
            chosen = an.get_window_extent(r)
            print(f"  note: label '{text}' could not clear the other text; placed at its first anchor")
        placed.append(chosen)


def draw_panel(ax, Z, mat, measure, cmaps, title=True):
    """One material: surface, mesh, outline, the measured paths, the title. Returns the numbers of the panel and the
    paths inside the window for the labels ({test: (lam1, kappa, z)}; placed by draw_surfaces after a draw)."""
    lo, hi = LAM_WIN[mat]
    ax.computed_zorder = False                 # draw by zorder: surface, lines on it, paths, labels
    X, Y, S = surface_grid(Z, mat, measure)
    paths = {t: path_arrays(Z, mat, t, measure) for t, _, _ in PATHS}
    in_win = {t: (p[0] >= lo - 1e-12) & (p[0] <= hi + 1e-12) for t, p in paths.items()}
    z_all = np.r_[S.ravel(), np.concatenate([paths[t][1][in_win[t]] for t in paths])]
    zlim, zt = _zlim_ticks(z_all)
    _axes_style(ax, mat, zlim, zt, measure)
    ax.plot_surface(X, Y, S, facecolors=_shade(X, Y, S, (lo, hi), zlim), shade=False, rstride=1, cstride=1,
                    linewidth=0, antialiased=False, zorder=1)
    # thin lines: constant kappa, constant lam1 at the inner x ticks, and the outline (the model along the paths)
    nu = Z["nu"]
    for v in (KAPPA_MESH if MESH_LINES else ()):
        j = int(np.argmin(np.abs(nu - v)))
        ax.plot(X[:, j], Y[:, j], S[:, j], color=MESH, lw=LW_MESH, zorder=2)
    for v in (X_TICKS[mat] if MESH_LINES else ()):
        if lo < v < hi:
            i = int(np.argmin(np.abs(X[:, 0] - v)))
            ax.plot(X[i, :], Y[i, :], S[i, :], color=MESH, lw=LW_MESH, zorder=2)
    if SURF_OUTLINE:
        for j in (0, -1):
            ax.plot(X[:, j], Y[:, j], S[:, j], color=EDGE, lw=LW_EDGE, zorder=2.2)
        for i in (0, -1):
            ax.plot(X[i, :], Y[i, :], S[i, :], color=EDGE, lw=LW_EDGE, zorder=2.2)
    # measured paths
    numbers = dict(zlim=zlim, surface=(float(S.min()), float(S.max())), paths={})
    xr, zr = hi - lo, zlim[1] - zlim[0]
    for k, (t, kap, grp) in enumerate(PATHS):
        lam1, zd, zm, err = paths[t]
        w = in_win[t]
        x, z = lam1[w], zd[w]
        y = np.full_like(x, kap)
        rng = float(np.max(zd) - np.min(zd))
        if SHOW_UNLOADING:                     # first, lighter, under the loading branch
            xu, zu, eu = _unloading(mat, t, measure, rng)
            wu = (xu >= lo - 1e-12) & (xu <= hi + 1e-12)
            if wu.any():
                if t == "compression":
                    ax.plot(xu[wu], np.full(int(wu.sum()), kap), zu[wu], color=DARK, lw=LW_TRAIN - 0.3, ls=COMP_LS,
                            alpha=ALPHA_UNLOAD, zorder=2.9)
                elif PATH_STYLE == "circles":
                    _circles(ax, xu[wu], np.full(int(wu.sum()), kap), zu[wu], eu[wu], cmaps, N_MARK_UNLOAD,
                             ALPHA_UNLOAD, 3.05 + 0.1 * k, xr, zr)
        if t == "compression":
            ax.plot(x, y, z, color=DARK, lw=LW_TRAIN - 0.3 if PATH_STYLE == "circles" else LW_TRAIN,
                    ls=COMP_LS if PATH_STYLE == "circles" else "-", solid_capstyle="round", zorder=3.0)
        elif PATH_STYLE == "circles":
            _circles(ax, x, y, z, err[w], cmaps, N_MARK_LOAD, 1.0, 3.2 + 0.1 * k, xr, zr)
        else:
            _tube(ax, x, y, z, err[w], cmaps, zorder=3.2 + 0.1 * k)
        numbers["paths"][t] = dict(err_min=float(err.min()), err_med=float(np.median(err)),
                                   err_max=float(err.max()), lam1=(float(lam1.min()), float(lam1.max())),
                                   n=int(len(lam1)), n_in_window=int(w.sum()))
    if title:
        ax.text2D(0.5, 0.93, SHORT[mat], transform=ax.transAxes, ha="center", va="bottom", fontsize=FN.FS_TITLE)
    kap_of = {t: k for t, k, _ in PATHS}
    label_paths = {t: (p[0][in_win[t]], kap_of[t], p[1][in_win[t]]) for t, p in paths.items()}
    label_paths["tension top"] = _top_path([label_paths[t] for t, _, g in PATHS if g == "tension"])
    return numbers, label_paths


def _top_path(prints):
    """The highest of several measured paths at the same kappa (lam1, kappa, z), at each lam1 of their common range:
    the path a label above them must clear."""
    lo = max(float(l.min()) for l, _, _ in prints)
    hi = min(float(l.max()) for l, _, _ in prints)
    lam = np.unique(np.concatenate([l[(l >= lo) & (l <= hi)] for l, _, _ in prints]))
    z = np.full_like(lam, -np.inf)
    for l, _, zz in prints:
        o = np.argsort(l)
        z = np.maximum(z, np.interp(lam, l[o], zz[o]))
    return lam, prints[0][1], z


def draw_surfaces(fig, axes3d, measure="nominal", titles=True, labels=True, npz=NPZ):
    """Draw A30, A70, A95 into the three given 3-D axes (final position). Returns what the caller needs for one shared
    colour bar and the optional legend items (see the module docstring)."""
    if measure not in PS.MEASURES:
        raise ValueError(measure)
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    Z = load(npz)
    cmaps = err_cmaps()
    numbers, label_paths = {}, {}
    axes3d = list(np.ravel(axes3d))
    for ax, mat in zip(axes3d, MATS):
        numbers[mat], label_paths[mat] = draw_panel(ax, Z, mat, measure, cmaps, title=titles)
    if labels:
        fig.canvas.draw()                      # every panel finished: final projections and tick-label positions
        for ax, mat in zip(axes3d, MATS):
            _place_path_labels(ax, label_paths[mat])
    core, case, norm = cmaps
    # optional legend items (the paths are labelled in the panels; these two do not repeat a direct label). A tuple
    # handle needs handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)}, as in fig_newdata.bottom_legend
    handles = [Patch(facecolor=tuple(SURF_RGB * 0.95), edgecolor=EDGE, lw=0.8),
               (Line2D([], [], color=case(norm(0.5 * ERR_MAX)), lw=LW_CASE, solid_capstyle="round"),
                Line2D([], [], color=core(norm(0.5 * ERR_MAX)), lw=LW_TUBE, solid_capstyle="round"))]
    leg_labels = [r"model surface (NODE springs, 0.01 s$^{\mathregular{-1}}$)", "measured path, coloured by prediction error"]
    return dict(mappable=ScalarMappable(norm=norm, cmap=core), label="Prediction error [% of measured peak stress]",
                label_vertical="Prediction error\n[% of measured peak]",       # fits a vertical bar of about 2 in
                ticks=list(ERR_BINS) if ERR_BINS else (list(ERR_TICKS_LOG) if ERR_LOG else list(ERR_TICKS_LIN)),
                extend="neither", note=r"0.01 s$^{\mathregular{-1}}$", handles=handles,
                labels=leg_labels, numbers=numbers, lam_window=dict(LAM_WIN), measure=measure)


def draw_colorbar(fig, cax, info, orientation="horizontal", note=True):
    """The shared colour bar of the row in cax, its label, and the note "NODE springs, 0.01 s^-1" (to the right of a
    horizontal bar, under a vertical one)."""
    cb = fig.colorbar(info["mappable"], cax=cax, orientation=orientation, extend=info["extend"])
    cb.minorticks_off()
    cb.set_ticks(info["ticks"])
    cb.set_ticklabels([f"{v:g}" for v in info["ticks"]])
    cb.ax.tick_params(labelsize=FN.FS_TICK, length=3.0, width=0.8)
    cb.outline.set_linewidth(0.8)
    if orientation == "horizontal":
        cax.set_title(info["label"], fontsize=FN.FS_LABEL - 0.5, pad=4)
        if note:
            cax.text(1.0 + 0.15 / (cax.get_position().width * fig.get_figwidth()), 0.5, info["note"],
                     transform=cax.transAxes, ha="left", va="center", fontsize=FN.FS_TEXT)
    else:                                      # label and note on two lines each (a bar of about 2 in)
        cb.set_label(info["label_vertical"], fontsize=FN.FS_LABEL - 0.5, linespacing=1.1)
        if note:
            cax.text(0.5, 1.0 + 0.12 / (cax.get_position().height * fig.get_figheight()),
                     info["note"].replace(", ", ",\n"), transform=cax.transAxes, ha="center", va="bottom",
                     fontsize=FN.FS_TEXT, linespacing=1.1)
    return cb


def panel_letters_3d(axes3d, start=6, dx=0.02, dy=0.93):
    """Bold upper-case letters (PS.panel_letters' style) for 3-D axes, at the top-left of each axes box."""
    for k, ax in enumerate(np.ravel(axes3d)):
        ax.text2D(dx, dy, chr(ord("A") + start + k), transform=ax.transAxes, ha="left", va="bottom",
                  fontsize=FN.FS_LETTER + 0.5, fontweight="bold")


def caption(measure="nominal"):
    """Caption of the row (Unicode symbols; no panel letters, the assembling script adds them)."""
    z, word = ("P₁₁", "nominal stress") if measure == "nominal" else ("σ₁₁", "true stress")
    win = ", ".join(f"{SHORT[m]} {LAM_WIN[m][0]:.2f}–{LAM_WIN[m][1]:.2f}" for m in MATS)
    return (
        f"Stress surface of the viscoelastic model with NODE springs (calibrated on uniaxial compression only) for "
        f"A30, A70 and A95 at 0.01 s⁻¹, in {word} {z}. Light grey surface: the model's {z} at the end of monotonic "
        "proportional loading from the undeformed state (free face, σ₃₃ = 0), against the stretch λ₁ along the load "
        "(λ₁ < 1 compression, λ₁ > 1 tension) and the deformation mode κ = −ln λ₂ / ln λ₁, from plane strain (κ = 0, "
        "λ₂ = 1) to uniaxial loading (κ = 1/2, λ₂ = λ₃ = λ₁^(−1/2)). Thin dark outline: the edges of the surface, i.e. "
        "the model along the plane-strain and uniaxial paths; thin grey lines: constant λ₁ (at the tick values) and "
        "constant κ (1/8, 1/4, 3/8). Dark line, compression (training): the measured uniaxial compression loading "
        "curve the model was calibrated on. Thick coloured lines: the measured plane-strain and uniaxial-tension "
        "loading curves (mean of the tests; A70 plane strain is a single test; tension: the 0°, 45° and 90° print "
        "orientations, which overlap), predicted without retraining, drawn at the measured stress and coloured by "
        f"the prediction error |{z} (model) − {z} (data)| in percent of the measured peak stress of that test. λ₁ "
        f"range of each panel: that of the plane-strain and tension tests ({win}); the compression curve continues "
        "beyond the left edge.")


# ---- checks (printed by the CLI) --------------------------------------------------------------------------------------
def checks(Z):
    """1. data in the npz = ls_newdata (P11 of the blocks and of our training curves); 2. the NODE model in the npz =
    results/newdata_predictions.npz (fig_newdata.Predictions); 3. the drawn surface's edges at the data stretches = the
    model along the data paths (the edge is the model on the path)."""
    import ls_newdata as nd
    out = []
    pred = FN.Predictions()
    d1, d2, d3, n2, w3 = 0.0, 0.0, 0.0, 0, ""
    for mat in MATS:
        for t, kap, grp in PATHS:
            e, s, m = Z[f"data|{mat}|{t}|eps1"], Z[f"data|{mat}|{t}|sigma"], Z[f"err|NODE|{mat}|{t}|model"]
            lam1 = np.exp(e)
            if t == "compression":
                c = nd.training_uc(mat, RATE)
                L = (c["branch"] == "loading") & c["keep"]
                P_ref = c["P11"][L]
                p = pred.get("NODE", mat, "uniaxial_compression", RATE)
                sgn = -1.0
            else:
                mode = "plane_strain" if t == "plane strain" else "tension"
                o = None if mode == "plane_strain" else int(t.split()[1])
                b = nd.block(mat, mode, RATE, o)
                L = (b["branch"] == "loading") & b["keep"]
                P_ref = b["P11_mean"][L]
                p = pred.get("NODE", mat, mode, RATE, o)
                sgn = 1.0 if mode == "tension" else -1.0
            d1 = max(d1, float(np.max(np.abs(s / lam1 - P_ref))))
            if len(p["sig"]) != len(L):
                raise ValueError(f"{mat} {t}: model rows {len(p['sig'])} vs data rows {len(L)}")
            d2 = max(d2, float(np.max(np.abs(m - sgn * p["sig"][L])) / np.max(np.abs(s))))
            n2 += 1
            # 3. the surface edge (kappa = 0 or 1/2) at the data stretches inside the window vs the model on the path
            lo, hi = LAM_WIN[mat]
            w = (lam1 >= lo) & (lam1 <= hi)
            j = int(np.argmin(np.abs(Z["nu"] - kap)))
            diff = np.abs(ray_sigma(Z, mat, j, e[w]) - m[w]) / np.max(np.abs(s))
            if diff.max() > d3:
                d3 = float(diff.max())
                w3 = f"{SHORT[mat]} {t} at lam1 {lam1[w][int(np.argmax(diff))]:.4f}"
    out.append(f"check 1: P11 of the npz data (sigma / lam1) vs ls_newdata P11 (blocks P11_mean, training P11), "
               f"kept loading rows: max |difference| {d1:.1e} MPa")
    out.append(f"check 2: NODE model in stress_surface.npz vs results/newdata_predictions.npz along the same rows "
               f"({n2} curves): max |difference| / data peak {d2:.1e}")
    out.append(f"check 3: drawn surface edge (ray_sigma, as drawn) at the data stretches inside the window vs the model "
               f"along the data paths: max |difference| / data peak {d3:.1e} ({w3})")
    return out


# ---- preview ----------------------------------------------------------------------------------------------------------
def preview(measure, out_dir=PREVIEW_DIR):
    """1 x 3 preview at the size of the final figure's row: the 3 x 3 figure's column pitch (fig_newdata.axes_grid:
    left 1.12, panel 2.45, gap 0.52, right 0.14 [in]), 3-D axes PANEL_W x PANEL_H centred on each column."""
    left, wgap, right, panel = 1.12, 0.52, 0.14, FN.PANEL
    W = left + 3 * panel + 2 * wgap + right
    cb_h = 0.80                                            # colour bar strip at the bottom [in]
    H = PANEL_H + cb_h + 0.05
    fig = plt.figure(figsize=(W, H))
    axes = []
    for j in range(3):
        xc = left + j * (panel + wgap) + panel / 2
        axes.append(fig.add_axes([(xc - PANEL_W / 2) / W, cb_h / H, PANEL_W / W, PANEL_H / H], projection="3d"))
    info = draw_surfaces(fig, axes, measure)
    panel_letters_3d(axes, start=6)
    xc = left + 1 * (panel + wgap) + panel / 2
    cw = 2.6
    cax = fig.add_axes([(xc - cw / 2) / W, 0.27 / H, cw / W, 0.12 / H])
    draw_colorbar(fig, cax, info)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"surface_row_{measure}.png"
    PS.save(fig, path, caption(measure))
    plt.close(fig)
    return path, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", choices=("nominal", "true", "both"), default="both")
    ap.add_argument("--out", default=str(PREVIEW_DIR))
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    measures = PS.MEASURES if a.measure == "both" else (a.measure,)
    if not a.no_check:
        print("\n".join(checks(load())), flush=True)
    for meas in measures:
        path, info = preview(meas, a.out)
        print(f"\n[{meas}] {path}")
        for mat, v in info["numbers"].items():
            lo, hi = LAM_WIN[mat]
            print(f"  {SHORT[mat]}: lam1 window {lo:.3f}-{hi:.3f}; surface {v['surface'][0]:.3f} to "
                  f"{v['surface'][1]:.3f} MPa; z axis {v['zlim'][0]:.2f} to {v['zlim'][1]:.2f}")
            for t, r in v["paths"].items():
                tag = "(training, not coloured)" if t == "compression" else ""
                print(f"     {t:12s} error min {r['err_min']:5.1f}  median {r['err_med']:5.1f}  max {r['err_max']:5.1f} % "
                      f"| lam1 {r['lam1'][0]:.3f}-{r['lam1'][1]:.3f}, rows {r['n_in_window']}/{r['n']} in window {tag}")


if __name__ == "__main__":
    main()
