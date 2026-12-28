"""Shared conventions of the paper figures of the loading scenarios (25 Nov 2026). Import it; do not copy it.

Every new figure script of 25 Nov (main text, supplementary material) imports this module, so that every plot uses
the same stress measure, axes, markers, lines, colours, letters and output folders. It builds on fig_newdata.py
(imported as FN: rcParams, colours, darker(), axes_grid(), bottom_legend(), put(), finish_axes()); FN is only read.

Conventions (25 Nov 2026):
  * Stress: NOMINAL stress P11 (first Piola-Kirchhoff, force / reference area) for this paper, not true stress. Every
    figure with a stress is also written in TRUE stress (sigma11) to figures/true/<group>/ with the same file name, in
    case we want it. Symbols: P11 (nominal), sigma11 (true); subscripts UC, PS, T for uniaxial compression, plane
    strain and uniaxial tension when needed (P_T, P_UC, sigma_PS, ...).
  * Kinematics: lam1 = exp(-eps) in compression and plane strain, exp(+eps) in tension (eps = true strain magnitude of
    the data files). Nominal from true: P11 = sigma11 / lam1 (incompressible: P = sigma F^-T, so P11 = sigma11 / lam1 in
    every mode, plane strain included).
  * Axes: stretch lam1 on x (the paper's P11 - lam convention). Compression-only panels follow the paper's Fig. 7: lam
    decreasing to the right (1 at the left), compressive stress positive, labelled -P11. Panels that hold tension and
    compression use the signed P11 against lam increasing to the right (compression negative).
  * Experiment: small OPEN circles (white face), evenly spread along the curve in display space (set the axis limits
    before calling draw_data). Model: thin SOLID line, a darker shade of the data colour (the paper's hyperelastic
    figure: open circles = experiment, solid lines = model). The tension model, one isotropic prediction for the three
    print orientations, is dark grey.
  * Labels: "tension 0°", "tension 45°", "tension 90°", "plane strain", "compression (training)". No NRMSE or other
    metric printed inside data panels. Strain rates in the legend (s^-1).
  * Panel letters: bold upper case, A, B, C, ... (the paper's style), no parentheses.
  * Recalibration names (25 Nov 2026; the recalibration figure was later removed from the paper): R1 = no refit (the
    paper's model, calibrated on compression only), R2 = refit on compression + plane strain, R3 = refit on
    compression + tension, R4 = refit on all three. The old R1 (refit on compression only) and the "fit: UC" panel are
    not shown. Old -> new: R0 -> R1, R2 -> R2, R2b -> R3, R3 -> R4.
  * Output: figures/main/ (main text), figures/sm/ (supplementary material); true-stress copies in
    figures/true/main/ and figures/true/sm/; a caption text file next to every PNG (<name>_caption.txt). PNG only,
    300 dpi, white background. The older preliminary figures (figures/analysis and others) are not part of the
    paper; the scripts that wrote them are kept.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import fig_newdata as FN  # noqa: E402  (rcParams, colours and helpers; read only)

plt = FN.plt
MEASURES = ("nominal", "true")

# ---- colours (one colour, one meaning; FN's palette where it exists) ------------------------------------------------
DARK, GREY, REF_TEXT = FN.DARK, FN.GREY, FN.REF_TEXT
RATE_COLOR = dict(FN.RATE_COLOR)                          # 0.01 /s teal, 0.001 /s blue (the paper's rate colours)
ORIENT_COLOR = {0: "#D4A72C", 45: "#DA5F2A", 90: "#7E2420"}   # FN's ramp; 0 deg a deeper yellow, legible as an open
#                                                               circle on white. 3 Dec 2026: 0 and 90 deg
#                                                               exchanged as in FN (0 deg yellow, 90 deg dark red)
PS_COLOR, T_COLOR = FN.PATH_COLOR["plane_strain"], FN.PATH_COLOR["tension"]   # violet, orange (test identity)
MAT_COLOR = {"A30": "#8C8C8C", "A70": "#111111", "A95": "#7B3294"}            # material-coded plots (ratio figures)
CAL_NAME = {"R1": "R1  no refit (paper model, compression only)", "R2": "R2  refit: compression + plane strain",
            "R3": "R3  refit: compression + tension", "R4": "R4  refit: all three"}
CAL_SHORT = {"R1": "UC", "R2": "UC + PS", "R3": "UC + T", "R4": "UC + PS + T"}
CAL_COLOR = {"R1": "#BDBDBD", "R2": PS_COLOR, "R3": T_COLOR, "R4": DARK}
OLD_TO_NEW = {"R0": "R1", "R2": "R2", "R2b": "R3", "R3": "R4"}

# ---- markers and lines ------------------------------------------------------------------------------------------------
DATA_MS, DATA_MEW = 3.3, 0.85            # open circle: size [pt], edge width
DATA_N = 26                              # markers per curve (loading + unloading), evenly spread
LW_MODEL_LINE = 1.45


def model_color(color):
    """The model's colour: the data colour, darker (FN.darker, OKLab lightness - 0.18)."""
    return FN.darker(color)


def even_indices(x, y, n, xspan, yspan):
    """Indices of n points evenly spaced along the polyline (x, y) by arc length, measured with x and y scaled by the
    axis spans (so the spacing looks even on the page); the first and last points included."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    idx = np.flatnonzero(ok)
    if idx.size <= n:
        return idx
    xs, ys = x[idx] / float(xspan), y[idx] / float(yspan)
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]
    targets = np.linspace(0.0, s[-1], n)
    pick = np.unique(np.clip(np.searchsorted(s, targets), 0, idx.size - 1))
    return idx[pick]


def draw_data(ax, x, y, color, n=DATA_N, marker="o", ms=DATA_MS, zorder=3, **kw):
    """Experiment: n small open markers evenly spread along the curve. Set the axis limits first (the spacing uses the
    current x and y spans); points outside the limits are dropped before spacing."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())
    inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    x, y = x[inside], y[inside]
    k = even_indices(x, y, n, x1 - x0, y1 - y0)
    return ax.plot(x[k], y[k], ls="none", marker=marker, ms=ms, mfc="white", mec=color, mew=DATA_MEW, zorder=zorder,
                   clip_on=True, **kw)


def draw_model_line(ax, x, y, color, lw=LW_MODEL_LINE, zorder=4, **kw):
    """Model: thin solid line."""
    return ax.plot(x, y, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=zorder, **kw)


def h_data(color, marker="o"):
    return Line2D([], [], ls="none", marker=marker, ms=DATA_MS + 1.2, mfc="white", mec=color, mew=DATA_MEW + 0.15)


def h_line(color, lw=LW_MODEL_LINE + 0.2, ls="-"):
    return Line2D([], [], color=color, lw=lw, ls=ls)


def panel_letters(axes, dx=-0.17, dy=1.03, start=0):
    """A, B, C, ... (bold, upper case, no parentheses) at the top-left corner of each axes box, just above it."""
    for k, ax in enumerate(np.ravel(axes)):
        ax.text(dx, dy, chr(ord("A") + start + k), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FN.FS_LETTER + 0.5, fontweight="bold")


# ---- stress measure ----------------------------------------------------------------------------------------------------
def lam1_of(eps, mode):
    """Stretch along the load from the true strain magnitude: compression / plane strain exp(-eps), tension exp(eps)."""
    eps = np.asarray(eps, float)
    return np.exp(eps) if mode == "tension" else np.exp(-eps)


def stress(sig_true, lam1, measure):
    """Stress in the chosen measure, same sign as sig_true: nominal P11 = sigma11 / lam1, or true sigma11."""
    if measure not in MEASURES:
        raise ValueError(measure)
    s = np.asarray(sig_true, float)
    return s / np.asarray(lam1, float) if measure == "nominal" else s


def stress_label(measure, compressive=False, sub=""):
    """Axis label: nominal 'P11 [MPa]' or true 'sigma11 [MPa]'; compressive=True gives '-P11' (compression positive);
    sub, e.g. 'T', 'UC', 'PS', replaces the 11 subscript."""
    sym = "P" if measure == "nominal" else r"\sigma"
    s = sub if sub else "11"
    return (r"$-$" if compressive else "") + rf"${sym}_{{\mathrm{{{s}}}}}$ [MPa]"


def stress_word(measure):
    return "nominal stress" if measure == "nominal" else "true stress"


LAM_LABEL = r"$\lambda_1$"                 # only lambda_1 on the axis, no "Stretch"


# ---- output ------------------------------------------------------------------------------------------------------------
def out_png(group, name, measure="nominal"):
    """figures/<group>/<name>.png (nominal or no stress) or figures/true/<group>/<name>.png (true stress)."""
    if group not in ("main", "sm"):
        raise ValueError(group)
    d = HERE / "figures" / ("true" if measure == "true" else "") / group
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.png"


def save(fig, path, caption=None):
    """PNG at 300 dpi on white, and the caption next to it."""
    fig.savefig(path, dpi=300, facecolor="white")
    if caption:
        Path(str(path).replace(".png", "_caption.txt")).write_text(caption.strip() + "\n", encoding="utf-8")
    return path
