"""Rows A and B of the figure of the new loading modes, drawn into Axes given by fig_main_newmodes.py (Fig. 10 of the
paper with NODE springs, Fig. S14 of the Supplementary Material with AB springs). 25 Nov 2026; changes of 26 Nov and
3 Dec 2026 included.

The look of the preliminary figures F1 and F2 of fig_newdata.py (plane_strain_vs_uniaxial.png,
tension_vs_compression.png):
  * experiment: the min-max band of the repeated tests, without a mean line (a mean in the print colours stressed the
    differences between prints) and without an edge line, fill alpha 0.40 so that narrow bands stay visible; a single
    test (A70 plane strain 0.01 /s) as a translucent line; model: dashed line in a darker shade
    (fig_newdata.draw_model);
  * colours: rates 0.01 /s teal and 0.001 /s muted violet (RATE_COLOR here; the paper's blue #4F79A7 was too close to
    the teal of 0.01 /s); prints 0 deg yellow, 45 deg orange, 90 deg dark red (fig_newdata.ORIENT_COLOR; 0 and 90 deg
    exchanged on 3 Dec 2026); compression 0.01 /s teal; the tension model dark grey (one isotropic prediction for the
    three prints, run along the 0 deg path as fig_newdata.draw_tension);
  * springs: MODEL, AB or NODE (fig_main_newmodes.py sets it for each figure); stress MAGNITUDE, positive in
    compression too: nominal |P11| (true copy: |sigma11|);
  * x axis: lambda_1 only (no "stretch", no strain). FULL curves, so that plane strain and uniaxial compression are well
    separated: row A lambda_1 decreasing to the right from 1 to the end of the compression training curve (the paper's
    Fig. 7 convention); row B lambda_1 increasing, compression on the left (lambda_1 < 1) and tension on the right
    (lambda_1 > 1), both positive;
  * the curves are NOT cut: each y axis reaches at least the largest stress drawn in its panel (nominal stress grows
    like 1/lambda_1 in compression, so in A70 and A95 the compression curve sets the scale);
  * row B: in every panel an inset with the tension curves enlarged; for A95 with NODE springs a second inset under the
    first, of the same size and scale, with the model recalibrated on uniaxial compression alone with the
    small-strain-weighted loss (RECAL_JSON: exploration/2026-12-03_a95_win_node/ft_multi_A95_C.json); a label next to
    each A95 inset names its loss. Without that file the second inset is not drawn.
Keys: ONE key per row, outside the panels to the right (KEYS_OUTSIDE; fig_main_newmodes.py places it): the rows return
the key's handles and labels and draw no key inside; row B's key title is "0.01 s^-1"; the experiment entries are a
translucent swatch with the band's alpha (no separate 'range' entry). No metric numbers. Material names (column titles)
in bold. The older mode with a boxed key inside every panel (KEYS_OUTSIDE = False: fit_keys raises the y top of a panel
whose key would cover a curve, YTOP_MIN) is kept but not used.
API: draw_row_ps(axes, measure, titles) and draw_row_tc(axes, measure, signed, inset) draw into three given Axes (A30,
A70, A95).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import fig_newdata as FN  # noqa: E402  (style, data and model helpers; read only)
import ls_newdata as nd  # noqa: E402
import paper_style as PS  # noqa: E402  (conventions: LAM_LABEL, letters)

SAVE_DPI = 300
MODEL = "AB"                              # default; fig_main_newmodes.py sets AB or NODE for each figure
MODEL_LABEL = f"model\n({MODEL} springs)"
VLINE_AT_1 = False                        # no vertical line at lambda_1 = 1 in row 2
# inset ticks (26 Nov 2026): two values per axis, 1.0 / 0 at the origin and one value at the far end
INSET_TICKS = {"A30 Black": ((1.0, 1.8), (0.0, 0.4)), "A70 Black": ((1.0, 1.4), (0.0, 1.0)),
               "A95 Grey": ((1.0, 1.3), (0.0, 3.0))}
ORIENTS = (0, 45, 90)
RATES = (0.001, 0.01)                     # 0.001 first, 0.01 drawn on top
HEAD = 1.05                               # y top >= HEAD x the largest stress drawn in the panel (full curves)
YTOP_MIN = {("ps", "nominal", "A30 Black"): 5.0}   # keys inside only: row 1 A30 to 5 MPa, the key clears the curves
KEY_GAP = 0.04                            # curves stay at least this fraction of the axis height below the key box
FS_KEY = 9.5
LW_UC, ALPHA_UC = 1.6, 0.60              # row 1: the compression training curve, thinner than the plane-strain one
BAND_ALPHA = 0.40                         # 3 Dec 2026: the band alone (no mean line on top, no edge line)
SINGLE_LW, SINGLE_ALPHA = 2.6, 0.55       # a single test (no range): a translucent line
KEY_BAND_LW, KEY_BAND_ALPHA = 7.0, BAND_ALPHA   # key: the experiment as a translucent swatch, as the band
# 26 Nov 2026: 0.001 /s in a muted violet, clearly apart from the teal of 0.01 /s; the model in a darker shade
RATE_COLOR = {**FN.RATE_COLOR, 0.001: "#7E66AC"}
MODEL_RATE_COLOR = {r: FN.darker(c) for r, c in RATE_COLOR.items()}
KEYS_OUTSIDE = True                       # 26 Nov 2026: one key per row, outside to the right (no key inside)
RATE_TITLE = r"0.01 s$^{\mathregular{-1}}$"             # row 2's key title (not "all tests 0.01 s^-1")
_PRED = {}
_KEYS = []                                # (ax, key, curves) registered by the rows; fit_keys raises the y tops


def pred():
    if "p" not in _PRED:
        _PRED["p"] = FN.Predictions()
    return _PRED["p"]


def ylabel(measure):
    return r"$|P_{11}|$ [MPa]" if measure == "nominal" else r"$|\sigma_{11}|$ [MPa]"


def lam_of(eps, mode):
    eps = np.asarray(eps, float)
    return np.exp(eps) if mode == "tension" else np.exp(-eps)


def mag(eps, sig, mode, measure):
    """Stress magnitude in the chosen measure from the true stress (positive in the loading sense)."""
    sig = np.asarray(sig, float)
    return sig if measure == "true" else sig / lam_of(eps, mode)


def h_uc():
    return Line2D([], [], color=FN.EXP_GREY, lw=LW_UC, alpha=ALPHA_UC, solid_capstyle="round")


def h_band(color):
    """Key entry of an experiment drawn as its band (3 Dec 2026): a translucent swatch."""
    return Line2D([], [], color=color, lw=KEY_BAND_LW, alpha=KEY_BAND_ALPHA, solid_capstyle="butt")


def _ymax(curves):
    return max(float(np.nanmax(y)) for _, y in curves if np.isfinite(y).any())


def draw_block(ax, b, color, mode, measure):
    """Min-max band of the repeated tests against lambda_1, without a mean line or an edge line (3 Dec 2026); a single
    test (no range) as a translucent line. Returns the drawn curves [(x, y), ...]."""
    e = b["eps_true"]
    x = lam_of(e, mode)
    lo = mag(e, np.fmin(b["sigma_min"], b["sigma_max"]), mode, measure)
    hi = mag(e, np.fmax(b["sigma_min"], b["sigma_max"]), mode, measure)
    ok = np.isfinite(lo) & np.isfinite(hi)
    if ok.any() and float(np.max(hi[ok] - lo[ok])) > 0.0:
        for sl in (slice(0, nd.I_PEAK + 1), slice(nd.I_DUP, nd.N_ROWS)):
            ax.fill_between(x[sl], lo[sl], hi[sl], facecolor=color, edgecolor="none", alpha=BAND_ALPHA, lw=0,
                            zorder=1)
        return [(x[ok], hi[ok])]
    k = b["keep"]                                  # one test: no range
    m = mag(e, b["sigma_mean"], mode, measure)
    ax.plot(x[k], m[k], color=color, lw=SINGLE_LW, alpha=SINGLE_ALPHA, solid_capstyle="round", zorder=2)
    return [(x[k], m[k])]


def uc_curves(mat, rate, measure):
    """Our compression training curve (kept rows, loading and unloading) and the model on it (unloading until zero
    stress or the data's final strain), against lambda_1."""
    u = nd.training_uc(mat, rate)
    k = u["keep"]
    xd, yd = lam_of(u["eps_true"][k], "uc"), mag(u["eps_true"][k], u["sigma_true"][k], "uc", measure)
    xm, ym, _ = FN.model_xy(pred().get(MODEL, mat, "uniaxial_compression", rate), FN.uc_end(u))
    return (xd, yd), (lam_of(xm, "uc"), mag(xm, ym, "uc", measure))


def test_model(mat, mode, rate, ori, b, measure):
    x, y, _ = FN.model_xy(pred().get(MODEL, mat, mode, rate, ori), FN.block_end(b))
    return lam_of(x, mode), mag(x, y, mode, measure)


def _key(ax, handles, labels, loc="upper left", title=None):
    leg = ax.legend(handles, labels, loc=loc, fontsize=FS_KEY, handlelength=1.9, handletextpad=0.5, borderpad=0.4,
                    labelspacing=0.3, title=title, title_fontsize=FS_KEY,
                    handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)})
    leg.set_zorder(10)
    return leg


def items_ps():
    """Row 1's key entries: (handles, labels, title)."""
    return ([h_band(RATE_COLOR[0.01]), h_band(RATE_COLOR[0.001]), h_band(FN.EXP_GREY), h_uc(), FN.h_model()],
            [FN.rate_label(0.01), FN.rate_label(0.001), "plane strain", "compression\n(training)",
             MODEL_LABEL], None)


def items_tc():
    """Row 2's key entries: (handles, labels, title); all at 0.01 /s."""
    return ([h_band(FN.ORIENT_COLOR[o]) for o in ORIENTS] + [FN.h_exp(RATE_COLOR[0.01]), FN.h_model()],
            ["tension 0°", "tension 45°", "tension 90°", "compression\n(training)", MODEL_LABEL],
            RATE_TITLE)


def key_ps(ax):
    """Row 1's key inside a panel (upper left: lambda_1 near 1, low stress); unused when KEYS_OUTSIDE."""
    h, lab, _ = items_ps()
    return _key(ax, h, [s.replace("\n", " ") for s in lab])


def key_tc(ax):
    """Row 2's key inside a panel (upper right: above the tension curves); unused when KEYS_OUTSIDE."""
    h, lab, title = items_tc()
    return _key(ax, h, [s.replace("\n", " ") for s in lab], loc="upper right", title=title)


def fit_keys(fig, step=1.05, n_max=80):
    """Call once after rows 1-2 are drawn: raise each registered panel's y top until no curve comes within KEY_GAP
    (of the axis height) of its key box. The key's place in the axes does not depend on the y limits."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax, leg, curves in _KEYS:
        bb = leg.get_window_extent(r)
        top = ax.get_ylim()[1]
        for _ in range(n_max):
            ax.set_ylim(0.0, top)
            d = bb.transformed(ax.transData.inverted())
            x0, x1 = sorted((d.x0, d.x1))
            y0 = min(d.y0, d.y1) - KEY_GAP * top
            if not any(np.any((x >= x0) & (x <= x1) & (y >= y0)) for x, y in curves):
                break
            top *= step
    _KEYS.clear()


def draw_row_ps(axes, measure="nominal", titles=False):
    """Row 1: plane strain vs uniaxial compression (training), NODE springs, 0.01 and 0.001 /s, full curves."""
    for j, (ax, mat) in enumerate(zip(axes, FN.MATERIALS)):
        curves, lam_min = [], 1.0
        for r in RATES:
            col, mcol = RATE_COLOR[r], MODEL_RATE_COLOR[r]
            b = nd.block(mat, "plane_strain", r)
            curves += draw_block(ax, b, col, "plane_strain", measure)
            xm, ym = test_model(mat, "plane_strain", r, None, b, measure)
            FN.draw_model(ax, xm, ym, mcol)
            (xd, yd), (xu, yu) = uc_curves(mat, r, measure)
            ax.plot(xd, yd, color=col, lw=LW_UC, alpha=ALPHA_UC, solid_capstyle="round", zorder=2)
            FN.draw_model(ax, xu, yu, mcol)
            curves += [(xm, ym), (xd, yd), (xu, yu)]
            lam_min = min(lam_min, float(np.min(xd)))
        ax.set_xlim(1.0, lam_min - 0.02)                    # lambda_1 decreasing to the right (the paper's Fig. 7)
        ytop_min = 0.0 if KEYS_OUTSIDE else YTOP_MIN.get(("ps", measure, mat), 0.0)
        ax.set_ylim(0.0, max(HEAD * _ymax(curves), ytop_min))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel(PS.LAM_LABEL)
        if j == 0:
            ax.set_ylabel(ylabel(measure))
        if not KEYS_OUTSIDE:
            _KEYS.append((ax, key_ps(ax), curves))
        if titles:
            ax.set_title(nd.SHORT[mat], fontweight="bold")
    return items_ps()[:2] if KEYS_OUTSIDE else ([], [])


# tension zoom, axes fraction (upper right is empty). 28 Nov 2026: half the height of v1 (0.42, 0.50 -> 0.67,
# 0.25: same top edge and width, a wider rectangle) and tick numbers and axis labels as large as in the main panels
INSET_RECT = (0.50, 0.67, 0.46, 0.25)
SIGNED_TOP = 1.30                         # v2: y top = this x the largest tension stress drawn
# 3 Dec 2026: A95 only, a second inset under the first and of the same size and scale, with the model
# recalibrated on uniaxial compression alone with the windowed loss (exploration/2026-12-03_a95_win_node,
# ft_a95_win_node.py); next to each A95 inset, its loss. NODE springs only (the recalibration is NODE).
# The run of 3 Dec 2026 started from the published model of that date, whose branch A (mu_A, N_A from the material
# vector z) was replaced on 27 Dec 2026 (exploration/README.md).
RECAL_MAT = "A95 Grey"
RECAL_JSON = HERE / "exploration" / "2026-12-03_a95_win_node" / "ft_multi_A95_C.json"
INSET_RECT2 = (0.50, 0.26, 0.46, 0.25)
LOSS_TEXT = {"all": "small strains\nnot weighted",       # 3 Dec 2026: labels only, no formulas
             "win": "small strains\nweighted"}
LOSS_X = 0.43                             # right edge of the loss text, axes fraction (A95 insets: no y label)
FS_LOSS = 8.5


def recal_tension(b, measure, path=None):
    """The A95 model recalibrated with the windowed loss on compression alone (RECAL_JSON), along the 90 deg print's
    path like the paper's model, cut as fig_newdata.model_xy cuts it (3 Dec 2026)."""
    d = json.loads(Path(path or RECAL_JSON).read_text(encoding="utf-8"))
    ep = d["extended_paths"]["tension|0.01|90"]
    eps, sig = np.asarray(ep["eps"], float), np.asarray(ep["s_model"], float)
    ip = int(ep["ip"])
    assert eps[ip] == eps.max(), "extended path: ip is not the peak"
    br = np.where(np.arange(eps.size) <= ip, "loading", "unloading")
    x, y, _ = FN.model_xy(dict(eps=eps, sig=sig, branch=br), FN.block_end(b))
    return lam_of(x, "tension"), mag(x, y, "tension", measure)


def _tension_inset(ax, mat, blocks, measure, rect=INSET_RECT, model=None, lims=None):
    """v1 (26 Nov 2026): a small inset with the tension curves only (data band, the model). 3 Dec 2026: rect,
    model (x, y) instead of the paper's model, lims ((x0, x1), (y0, y1)) to reuse another inset's scale."""
    ins = ax.inset_axes(list(rect))
    curves, lam_max = [], 1.0
    for o in ORIENTS:
        curves += draw_block(ins, blocks[o], FN.ORIENT_COLOR[o], "tension", measure)
        lam_max = max(lam_max, float(np.exp(blocks[o]["eps_true"][nd.I_PEAK])))
    if model is None:
        model = test_model(mat, "tension", 0.01, 90, blocks[90], measure)   # the model along the 90 deg print's path
    xm, ym = model
    FN.draw_model(ins, xm, ym, FN.MODEL_T_COLOR)
    curves.append((xm, ym))
    xt, yt = INSET_TICKS[mat]
    # 28 Nov 2026: a little more range on both axes, same inset size (margins in fractions of the span)
    x1 = max(lam_max + 0.01, xt[1] + 0.005)
    ytop = max(_ymax(curves), yt[1])
    if lims is None:
        lims = ((1.0 - 0.04 * (x1 - 1.0), x1 + 0.10 * (x1 - 1.0)), (-0.06 * ytop, 1.22 * ytop))
    ins.set_xlim(*lims[0])
    ins.set_ylim(*lims[1])
    ins.set_xticks(list(xt))
    ins.set_xticklabels([f"{v:.1f}" for v in xt])
    ins.set_yticks(list(yt))
    ins.set_yticklabels([f"{v:g}" if v == 0 else (f"{v:.1f}" if v < 1 else f"{v:g}") for v in yt])
    ins.tick_params(labelsize=FN.FS_TICK, length=2.5, width=0.6, pad=1.5)
    ins.set_xlabel(PS.LAM_LABEL, fontsize=FN.FS_LABEL, labelpad=0)
    ins.set_ylabel(r"$P_{11}$" if measure == "nominal" else r"$\sigma_{11}$", fontsize=FN.FS_LABEL, labelpad=1)
    for sp in ins.spines.values():
        sp.set_linewidth(0.7)
    ins.set_facecolor("white")
    ins.set_zorder(12)
    return ins


def draw_row_tc(axes, measure="nominal", signed=False, inset=False):
    """Row 2: tension (prints 0, 45, 90 deg) vs uniaxial compression (training), NODE springs, all at 0.01 /s, full
    curves: compression at lambda_1 < 1, tension at lambda_1 > 1, both positive (signed=True, v2 of 26 Nov 2026:
    compression negative, downwards, and the y top tight on the tension curves; inset=True, v1: a tension zoom)."""
    sg = -1.0 if signed else 1.0
    for j, (ax, mat) in enumerate(zip(axes, FN.MATERIALS)):
        (xd, yd), (xu, yu) = uc_curves(mat, 0.01, measure)
        yd, yu = sg * yd, sg * yu
        FN.draw_exp(ax, xd, yd, RATE_COLOR[0.01])
        FN.draw_model(ax, xu, yu, MODEL_RATE_COLOR[0.01])
        curves, lam_max = [(xd, yd), (xu, yu)], 1.0
        blocks = {o: nd.block(mat, "tension", 0.01, o) for o in ORIENTS}
        t_curves = []
        for o in ORIENTS:
            t_curves += draw_block(ax, blocks[o], FN.ORIENT_COLOR[o], "tension", measure)
            lam_max = max(lam_max, float(np.exp(blocks[o]["eps_true"][nd.I_PEAK])))
        xm, ym = test_model(mat, "tension", 0.01, 90, blocks[90], measure)   # the model along the 90 deg print's path
        FN.draw_model(ax, xm, ym, FN.MODEL_T_COLOR)
        t_curves.append((xm, ym))
        curves += t_curves
        if VLINE_AT_1:
            ax.axvline(1.0, color=FN.GREY, lw=0.7, zorder=0)
        ax.set_xlim(float(np.min(xd)) - 0.03, lam_max + 0.03)
        if signed:
            ax.axhline(0.0, color=FN.GREY, lw=0.7, zorder=0)
            low = min(float(np.nanmin(y)) for _, y in curves if np.isfinite(y).any())
            ax.set_ylim(HEAD * low, SIGNED_TOP * _ymax(t_curves))
        else:
            ax.set_ylim(0.0, HEAD * _ymax(curves))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel(PS.LAM_LABEL)
        if j == 0:
            ax.set_ylabel(ylabel(measure).replace("|", "") if signed else ylabel(measure))
        if inset:
            ins = _tension_inset(ax, mat, blocks, measure)
            if MODEL == "NODE" and mat == RECAL_MAT and RECAL_JSON.exists():
                ins2 = _tension_inset(ax, mat, blocks, measure, rect=INSET_RECT2,
                                      model=recal_tension(blocks[90], measure), lims=(ins.get_xlim(), ins.get_ylim()))
                for i_ in (ins, ins2):              # the loss text takes the place of the y label (|P11| on row B)
                    i_.set_ylabel("")
                for rect, key in ((INSET_RECT, "all"), (INSET_RECT2, "win")):
                    ax.text(LOSS_X, rect[1] + rect[3] / 2, LOSS_TEXT[key], transform=ax.transAxes, ha="right",
                            va="center", fontsize=FS_LOSS, linespacing=1.15, zorder=13)
        if not KEYS_OUTSIDE:
            _KEYS.append((ax, key_tc(ax), curves))
    return items_tc()[:2] if KEYS_OUTSIDE else ([], [])
