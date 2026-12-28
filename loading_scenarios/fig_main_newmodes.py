"""Figure of the new loading modes, 3 x 3: figures/main/new_modes_prediction_NODE.png (Fig. 10 of the paper) and
figures/main/new_modes_prediction_AB.png (Fig. S14 of the Supplementary Material). 25 Nov 2026; changes of 26 Nov and
3 Dec 2026 included.

The viscoelastic model P = A + B + C, calibrated on uniaxial compression only, PREDICTS the plane-strain and
uniaxial-tension tests of Shen and Boyce (2026) for A30, A70 and A95 (columns) without retraining. One file per spring
model of branches B and C, named by it (AB or NODE; branch A is the same in both); the legends name the springs.

  Row A  plane strain vs uniaxial compression                         fig_main_rows2.draw_row_ps
  Row B  tension (0°, 45°, 90° prints) vs compression, with insets     fig_main_rows2.draw_row_tc
  Row C  the stress surface, P11 over (lam1, mode), with the measured loading paths coloured by the prediction
         error                                                        fig_surface_panels.draw_surfaces (3-D axes)

This script only ASSEMBLES: the two modules draw the panels (their docstrings hold the design choices and the
checks); here: the figure geometry, the column titles (once, at the top; material names in bold), one panel letter per
row (A, B, C), one key per row for rows A and B (outside the panels, to the right), row C's legend and colour bar, and
the caption. Nothing is computed anew and nothing is trained.

Conventions: paper_style.py (nominal stress P11 by default; a true-stress sigma11 copy with the same file name in
figures/true/main/).

Geometry [in] (chosen on rendered previews, 25-26 Nov 2026): the column pitch of fig_newdata.axes_grid (left 1.12,
panel 2.45, gap 0.52), plus a key column on the right whose width is measured (labels on two lines keep it narrow).
  * Row C: square 3-D axes of PANEL3 = 3.15 in centred on the same columns (mplot3d draws in the largest centred
    square of its box): each surface is then about 2.4 in tall, as a 2-D panel. The box's top band is empty (no titles
    in row C) and its background is transparent, so it hides nothing.
  * Row-C x ticks: at 3.15 in, A70's last tick "1.4" touched A95's "uniaxial" (0.2 pt apart), so A70 gets A95's ticks
    0.8 / 1.0 / 1.2 (SURF_X_TICKS: fig_surface_panels.X_TICKS overridden while drawing and restored after; the
    module's file is unchanged). After that, no two texts of different panels are closer than 6 pt.
  * Under row C: a boxed legend in the style of rows A-B, "model (<springs> springs)" (grey surface patch) and
    "experiment" (the coloured tube), then the colour bar (label above) and the rate note "0.01 s^-1" to its right;
    legend, bar and note centred under the columns as one group, so that the figure says that the grey surface is the
    model and the coloured tubes are the measurements.
  Every axes is placed before any drawing: the row-B labels and the surface path labels are placed from the final
  geometry (do not move the axes afterwards). The figure is built at 300 dpi, so text is measured as saved.
Row C shows the loading only, as continuous coloured lines, with the slate-blue error ramp
(fig_surface_panels.ERR_RAMP), no grid lines on the surface, and the mode axis with tick marks 0, 1/4, 1/2, labelled by
the definition of kappa (-ln lam2 / ln lam1).

CLI: py -3.13 -B fig_main_newmodes.py [--measure nominal|true|both] [--model AB|NODE|both] [--out DIR]
     default: both measures, AB. The paper's two figures: --model both --measure nominal, which writes
     figures/main/new_modes_prediction_<MODEL>.png (+ _caption.txt); --out DIR writes them to DIR instead (previews:
     <DIR>/new_modes_prediction_<MODEL>_<measure>.png). The figure reads results/newdata_predictions.npz
     (predict_newdata.py), results/stress_surface.npz (stress_surface.py) and, for the lower A95 inset of row B with
     NODE springs, exploration/2026-12-03_a95_win_node/ft_multi_A95_C.json. About 3 s per figure.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import contextlib  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import paper_style as PS  # noqa: E402  (conventions; imports fig_newdata, which sets the rcParams)
import fig_newdata as FN  # noqa: E402  (geometry constants, bottom_legend; read only)
import fig_main_rows2 as MR  # noqa: E402  (rows A and B)
import fig_surface_panels as SP  # noqa: E402  (row 3)

plt = PS.plt
GROUP, NAME = "main", "new_modes_prediction"
COLS = ("A30", "A70", "A95")

# ---- geometry [in] -------------------------------------------------------------------------------------------------
LEFT, RIGHT, WGAP, PANEL = 1.12, 0.14, 0.52, FN.PANEL     # fig_newdata.axes_grid columns
TOP = 0.34                         # column titles and letters A-C
HGAP12 = 0.80                      # row 1 -> row 2: x labels and letters D-F (legends now inside the panels)
LEG_BELOW = 0.74                   # legend centre below the bottom of its row (as fig_main_rows' preview)
PANEL3 = 3.15                      # 3-D axes: a square (mplot3d draws in the largest centred square of the box),
#                                    larger than fig_surface_panels' preview (2.85): the surfaces then match the 2-D
#                                    panels in size, and the text of neighbouring panels stays apart (checked)
GAP_23 = 0.38                      # bottom of row 2 -> top of the 3-D axes box (the box's top band is empty; no
#                                    row-2 legend strip since the legends moved inside the panels)
BOTTOM3 = 0.61                     # bottom of the 3-D axes box (the box's bottom band holds the lam1 label)
CB_BOTTOM, CB_H, CB_W = 0.36, 0.12, 2.60     # colour bar (horizontal), to the right of row 3's legend
CB_NOTE_GAP = 0.15                 # bar -> note [in] (fig_surface_panels.draw_colorbar)
KEY3_Y = CB_BOTTOM + CB_H / 2      # row 3's legend: centre at the height of the bar's centre
KEY_BAR_GAP = 0.30                 # row 3's legend -> the colour bar's label [in]
LETTER3_DROP = 0.48                # letters G-I: baseline this far below the top of the 3-D axes box
LEGEND_KW = dict(handlelength=1.8, handletextpad=0.5, columnspacing=1.6)
RATE_TEXT = r"0.01 s$^{\mathregular{-1}}$"         # 26 Nov 2026: not "all tests 0.01 s^-1"
# rows 1-2: one key per row, outside to the right (26 Nov 2026); its width is measured (row_key_width)
KEY_GAP, KEY_PAD_R = 0.22, 0.08    # right edge of column 3 -> key; key -> figure edge [in]
ROW_KEY_KW = dict(fontsize=MR.FS_KEY, title_fontsize=MR.FS_KEY, handlelength=1.9, handletextpad=0.5, borderpad=0.45,
                  labelspacing=0.45, borderaxespad=0.0, handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)})
_KEY_W = {}
# row 3's legend (25 Nov 2026: before, only a note "model (NODE springs), all tests 0.01 s^-1" next to the colour bar,
# which did not say that the grey surface is the model and the coloured tubes are the measurements)
KEY3_LABELS = ("model (NODE springs)", "experiment")
CB_LABEL = "Prediction error [% of measured peak stress]"
CB_NOTE = RATE_TEXT                # to the right of the bar (in the legend, an entry without a handle took 0.5 in)
# Row 3 x ticks: A70's 1.4 sits at the right end of its panel and, at PANEL3, touched A95's "uniaxial" (0.2 pt,
# read "1.4uniaxial"); A70 gets A95's ticks. fig_surface_panels reads X_TICKS at draw time (tick labels and the
# constant-lam1 mesh lines); the override is applied while drawing and then undone (_surface_ticks).
SURF_X_TICKS = {"A70 Black": (0.8, 1.0, 1.2)}


def row_key_width():
    """Width [in] of the widest row key over both spring models, drawn as in the figure (same font, handles, dpi):
    the AB and NODE versions share one geometry (26 Nov 2026: "(NODE springs)" is wider than "(AB springs)" and was cut
    at the figure's edge when the width was measured with AB only)."""
    if "w" not in _KEY_W:
        f = plt.figure(figsize=(4.0, 4.0), dpi=MR.SAVE_DPI)
        w = 0.0
        for model in MODELS:
            with _model(model):
                for h, lab, title in (MR.items_ps(), MR.items_tc()):
                    leg = f.legend(h, lab, title=title, **ROW_KEY_KW)
                    f.canvas.draw()
                    w = max(w, leg.get_window_extent(f.canvas.get_renderer()).width / f.dpi)
                    leg.remove()
        plt.close(f)
        _KEY_W["w"] = w
    return _KEY_W["w"]


def geometry():
    """Figure size and the axes rectangles [in]: rows 1-2 (2-D, 3 each) and row 3 (3-D); the key column of rows 1-2
    to the right of column 3."""
    W = LEFT + 3 * PANEL + 2 * WGAP + max(RIGHT, KEY_GAP + row_key_width() + KEY_PAD_R)
    y3 = BOTTOM3
    y2 = y3 + PANEL3 + GAP_23
    y1 = y2 + PANEL + HGAP12
    H = y1 + PANEL + TOP
    x0 = [LEFT + j * (PANEL + WGAP) for j in range(3)]
    rect1 = [(x, y1, PANEL, PANEL) for x in x0]
    rect2 = [(x, y2, PANEL, PANEL) for x in x0]
    rect3 = [(x + PANEL / 2 - PANEL3 / 2, y3, PANEL3, PANEL3) for x in x0]
    return dict(W=W, H=H, x0=x0, y1=y1, y2=y2, y3=y3, rect1=rect1, rect2=rect2, rect3=rect3)


def _frac(g, r):
    x, y, w, h = r
    return [x / g["W"], y / g["H"], w / g["W"], h / g["H"]]


def _row_legend(fig, g, handles, labels, y_in):
    geo = dict(W=g["W"], H=g["H"], left=LEFT, ncols=3, wgap=WGAP)          # what FN.bottom_legend reads
    FN.bottom_legend(fig, geo, handles, labels, y_in=y_in, **LEGEND_KW)


def _letters_3d(fig, g, start=6, ncols=3):
    """Row-3 letters in PS.panel_letters' style and x position (right edge 0.17 panel widths left of the column), the
    baseline LETTER3_DROP below the top of the 3-D axes box (the visible top of the surfaces); ncols=1: only the first
    column (one letter per row, 26 Nov 2026)."""
    y = (g["y3"] + PANEL3 - LETTER3_DROP) / g["H"]
    for j, x0 in enumerate(g["x0"][:ncols]):
        fig.text((x0 - 0.17 * PANEL) / g["W"], y, chr(ord("A") + start + j), ha="right", va="baseline",
                 fontsize=FN.FS_LETTER + 0.5, fontweight="bold")


def _row_key_right(fig, g, handles, labels, title, y_mid):
    """One key for a row, outside the panels: its left edge KEY_GAP right of column 3, centred on the row."""
    x = (g["x0"][2] + PANEL + KEY_GAP) / g["W"]
    return fig.legend(handles, labels, title=title, loc="center left", bbox_to_anchor=(x, y_mid / g["H"]),
                      **ROW_KEY_KW)


@contextlib.contextmanager
def _surface_ticks():
    """fig_surface_panels.X_TICKS with SURF_X_TICKS while drawing row 3, then as it was."""
    saved = dict(SP.X_TICKS)
    SP.X_TICKS.update(SURF_X_TICKS)
    try:
        yield
    finally:
        SP.X_TICKS.clear()
        SP.X_TICKS.update(saved)


def _text_width_in(fig, text, fontsize):
    t = fig.text(0, 0, text, fontsize=fontsize)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


# ---- style and model (26 Nov 2026) ------------------------------------------------------------------------------
# The paper's figure (the former "v1"): row 2 as magnitudes with a tension zoom (inset) in every panel; row 3 the
# loading only, as continuous coloured lines, on the colour scale and normalization of Fig. S14 (the former "v2" row 3).
# The other variant (signed P11, no insets) is not used.
STYLE = dict(signed=False, inset=True, path_style="tubes", unloading=False, cb_w=1.9, cb_h=0.10,
             cb_label="loading error [% of the data range]")
# One file per spring model, named by it (26 Nov 2026: AB and NODE versions, identifiable):
# figures/main/new_modes_prediction_<MODEL>.png; the legend also names the springs.
MODELS = ("AB", "NODE")


@contextlib.contextmanager
def _row3_style(v):
    """fig_surface_panels' path style and unloading switch, restored after."""
    saved = (SP.PATH_STYLE, SP.SHOW_UNLOADING)
    SP.PATH_STYLE, SP.SHOW_UNLOADING = v["path_style"], v["unloading"]
    try:
        yield
    finally:
        SP.PATH_STYLE, SP.SHOW_UNLOADING = saved


@contextlib.contextmanager
def _model(model):
    """The spring model of rows 1-3 (fig_main_rows2.MODEL / MODEL_LABEL, fig_surface_panels.SURF_MODEL), restored
    after."""
    if model not in MODELS:
        raise ValueError(model)
    saved = (MR.MODEL, MR.MODEL_LABEL, SP.SURF_MODEL)
    MR.MODEL, MR.MODEL_LABEL, SP.SURF_MODEL = model, f"model\n({model} springs)", model
    try:
        yield
    finally:
        MR.MODEL, MR.MODEL_LABEL, SP.SURF_MODEL = saved


# ---- the figure ------------------------------------------------------------------------------------------------------
def build(measure, model="AB"):
    with _model(model):
        return _build(measure, model)


def _build(measure, model):
    v = dict(STYLE, key_labels=(f"model ({model} springs)", "experiment (loading)"))
    g = geometry()
    fig = plt.figure(figsize=(g["W"], g["H"]), dpi=MR.SAVE_DPI)   # measured at the saved PNG's dpi
    ax1 = [fig.add_axes(_frac(g, r)) for r in g["rect1"]]
    ax2 = [fig.add_axes(_frac(g, r)) for r in g["rect2"]]
    ax3 = [fig.add_axes(_frac(g, r), projection="3d") for r in g["rect3"]]
    for ax in ax3:
        ax.set_facecolor((1.0, 1.0, 1.0, 0.0))     # the box reaches into the row-2 legend strip: never hide it
    with _row3_style(v):
        # row 3 key: a boxed legend (model surface, experiment; rows 1-2's style) and the colour bar to its right,
        # as one group centred under the three columns
        leg3 = _key3(fig, g, v["key_labels"])
        leg_w = leg3.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
        cb_w, cb_h, cb_label = v["cb_w"], v["cb_h"], v["cb_label"]
        over = max(0.0, (_text_width_in(fig, cb_label, FN.FS_LABEL - 0.5) - cb_w) / 2)   # label wider than the bar
        group = leg_w + KEY_BAR_GAP + over + cb_w + CB_NOTE_GAP + _text_width_in(fig, CB_NOTE, FN.FS_TEXT)
        x0 = LEFT + 1.5 * PANEL + WGAP - group / 2
        leg3.set_bbox_to_anchor((x0 / g["W"], KEY3_Y / g["H"]), transform=fig.transFigure)
        cax = fig.add_axes(_frac(g, (x0 + leg_w + KEY_BAR_GAP + over, CB_BOTTOM + (CB_H - cb_h) / 2, cb_w, cb_h)))
        # rows 1-2 (titles A30 / A70 / A95 on row 1 only), then row 3 (its path labels need the finished layout)
        h1, l1 = MR.draw_row_ps(ax1, measure, titles=True)
        h2, l2 = MR.draw_row_tc(ax2, measure, signed=v["signed"], inset=v["inset"])
        MR.fit_keys(fig)                           # (no key inside the panels now: nothing to fit)
        with _surface_ticks():
            info = SP.draw_surfaces(fig, ax3, measure, titles=False)
    # keys of rows 1-2: one per row, outside to the right (26 Nov 2026); colour bar; one letter per row
    if h1:
        _row_key_right(fig, g, h1, l1, None, g["y1"] + PANEL / 2)
    if h2:
        _row_key_right(fig, g, h2, l2, MR.RATE_TITLE, g["y2"] + PANEL / 2)
    info = dict(info, label=cb_label, note=CB_NOTE)
    SP.draw_colorbar(fig, cax, info, orientation="horizontal")
    PS.panel_letters([ax1[0]])                     # A: row 1
    PS.panel_letters([ax2[0]], start=1)            # B: row 2
    _letters_3d(fig, g, start=2, ncols=1)          # C: row 3
    return fig, info


def _key3(fig, g, labels_override=None):
    """Row 3's legend: the grey surface = the model, the coloured tube = an experiment (its colour: the colour bar).
    Placed by its left edge (build moves it next to the colour bar)."""
    core, case, norm = SP.err_cmaps()
    mid = norm(0.5 * SP.ERR_MAX)
    if SP.PATH_STYLE == "circles":                 # 26 Nov 2026: open circles; the unloading lighter
        c = core(mid)
        handles = [Patch(facecolor=tuple(SP.SURF_RGB * 0.95), edgecolor="#A8A8A8", lw=0.6),
                   Line2D([], [], ls="none", marker="o", ms=6.0, mfc="none", mec=c, mew=1.3)]
        labels = list(KEY3_LABELS)
        if SP.SHOW_UNLOADING:
            handles.append(Line2D([], [], ls="none", marker="o", ms=6.0, mfc="none", mec=(*c[:3], SP.ALPHA_UNLOAD),
                                  mew=1.3))
            labels = [KEY3_LABELS[0], "experiment, loading", "unloading"]
    else:
        handles = [Patch(facecolor=tuple(SP.SURF_RGB * 0.95), edgecolor="#A8A8A8" if not SP.SURF_OUTLINE else SP.EDGE,
                         lw=0.6 if not SP.SURF_OUTLINE else 0.8),
                   (Line2D([], [], color=case(mid), lw=SP.LW_CASE, solid_capstyle="round"),
                    Line2D([], [], color=core(mid), lw=SP.LW_TUBE, solid_capstyle="round"))]
        labels = list(KEY3_LABELS)
    if labels_override:
        labels = list(labels_override)
    leg = fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.0, KEY3_Y / g["H"]),
                     ncol=len(handles), handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)},
                     borderpad=0.45, borderaxespad=0.0, **LEGEND_KW)
    fig.canvas.draw()                  # the legend's width at the saved dpi
    return leg


# ---- caption ---------------------------------------------------------------------------------------------------------
def caption(measure="nominal", model="AB"):
    """The figure caption (Unicode symbols), nominal or true stress, for the spring model `model`."""
    text = _caption_v1(measure).replace("NODE springs", f"{model} springs")
    z = "P₁₁" if measure == "nominal" else "σ₁₁"
    row3 = ("Dark line: the measured compression training curve (loading; it continues beyond the left edge). Thick "
            "coloured lines (experiment): the measured plane-strain and tension loading curves at 0.01 s⁻¹ (tension: "
            "the three prints, which overlap except in A95), drawn at the measured stress and coloured by the loading "
            f"error |{z}(model) − {z}(data)| in percent of the data range of that test (the pointwise counterpart of "
            "the loading NRMSE; linear colour scale, light to dark slate blue, 0–100 %).")
    text = text.replace("model is isotropic). (C)", "model is isotropic). Insets: the tension curves enlarged. (C)")
    i = text.index("Dashed dark line: the measured compression training curve")
    return text[:i] + row3


def _caption_v1(measure="nominal"):
    """The figure caption of v1 (Unicode symbols), nominal or true stress."""
    if measure == "nominal":
        z, zword = "P₁₁", "Nominal stress P₁₁ (force per reference area)"
    else:
        z, zword = "σ₁₁", "True stress σ₁₁ (force per current area)"
    win = ", ".join(f"{SP.SHORT[m]} {SP.LAM_WIN[m][0]:.2f}–{SP.LAM_WIN[m][1]:.2f}" for m in SP.MATS)
    if measure == "nominal":
        scale = ("Full curves in every panel: each vertical axis extends to the largest stress drawn in it. Nominal "
                 "stress grows like 1/λ₁ in compression, so in A70 and A95 the compression curves set the scale and "
                 "the new tests occupy its lower part. ")
    else:
        scale = "Full curves in every panel: each vertical axis extends to the largest stress drawn in it. "
    return (
        "Predictions of the viscoelastic model with NODE springs, calibrated on uniaxial compression only, for plane "
        "strain and uniaxial tension (new tests, never used in training). Columns: A30, A70, A95. "
        f"(A, B) {zword}, as a magnitude |{z}| (compression positive), against λ₁ (current over initial length along the load), full curves as measured. "
        "Bands: experiments (plane strain and tension: the range of the repeated tests; A70 plane strain at 0.01 s⁻¹: "
        "a single test, drawn as a translucent line; compression: the training curves). Dashed lines: the "
        "model, in a darker shade of the data colour; its unloading is drawn until its stress reaches zero or the "
        f"data's final strain. {scale}"
        "(A) Plane strain (bands; loading and unloading) and uniaxial compression (training; thin lines) at "
        "0.01 s⁻¹ (teal) and 0.001 s⁻¹ (violet); λ₁ decreases to the right. "
        "(B) Uniaxial compression (training, teal; λ₁ < 1) and uniaxial tension of prints at 0° (yellow), 45° "
        "(orange) and 90° (dark red) (λ₁ > 1), loading and unloading, all at 0.01 s⁻¹ (tension: nominal rate over the "
        "grip separation). Dark grey dashed line: the model's tension prediction, one for the three prints (the "
        "model is isotropic). "
        f"(C) Grey surface: the model's {z} at 0.01 s⁻¹ at the end of monotonic proportional loading from the "
        "undeformed state (free face, σ₃₃ = 0), against λ₁ and the deformation mode κ = −ln λ₂ / ln λ₁, from plane "
        "strain (κ = 0, λ₂ = 1) to uniaxial loading (κ = 1/2, λ₂ = λ₃ = λ₁^(−1/2)); λ₁ range: that of the new tests "
        f"({win}). Dashed dark line: the measured compression training curve (it continues beyond the left edge; "
        "its unloading lighter). Open circles (experiment): the measured plane-strain and tension curves at 0.01 s⁻¹ "
        "(tension: the three prints, which overlap except in A95), evenly spaced, drawn at the measured stress and "
        f"coloured by the prediction error |{z}(model) − {z}(data)| in percent of that test's measured peak stress "
        "(light to dark blue, 0–60 %); loading on the surface's path, unloading lighter (the surface is the loading "
        "response only; the unloading points are coloured by the error of the model's unloading prediction).")


# ---- CLI -------------------------------------------------------------------------------------------------------------
def render(measure, out_dir=None, model="AB"):
    fig, info = build(measure, model)
    name = f"{NAME}_{model}"
    if out_dir is None:
        path = PS.out_png(GROUP, name, measure)
    else:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{name}_{measure}.png"
    PS.save(fig, path, caption(measure, model))
    plt.close(fig)
    return path, info


def main(argv=None):
    ap = argparse.ArgumentParser(description="Main-text figure: new loading modes predicted by the model (3 x 3).")
    ap.add_argument("--measure", choices=["nominal", "true", "both"], default="both")
    ap.add_argument("--out", default=None, help="preview folder instead of figures/main and figures/true/main")
    ap.add_argument("--model", choices=list(MODELS) + ["both"], default="AB",
                    help="spring model: new_modes_prediction_<MODEL>.png (default AB)")
    a = ap.parse_args(argv)
    measures = PS.MEASURES if a.measure == "both" else (a.measure,)
    models = MODELS if a.model == "both" else (a.model,)
    g = geometry()
    print(f"figure {g['W']:.2f} x {g['H']:.2f} in")
    for model in models:
      for m in measures:   # noqa: E111
        t0 = time.time()
        path, info = render(m, a.out, model)
        print(f"[{model} {m}] {path} ({time.time() - t0:.1f} s)")
        for mat, v in info["numbers"].items():
            errs = ", ".join(f"{t} {r['err_med']:.1f}/{r['err_max']:.1f}" for t, r in v["paths"].items()
                             if t != "compression")
            print(f"   {SP.SHORT[mat]} surface error median/max [%]: {errs}")


if __name__ == "__main__":
    main()
