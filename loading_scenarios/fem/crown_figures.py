"""Figures of the crown coin (fem_crown.py runs in fem/results/crown_*) -> ../figures/fem/crown_preview.png and
../figures/fem/crown_fields.png.

25 Nov 2026. Reads only the saved runs (NPZ fields, force CSV); nothing is recomputed. The style is that of the lion
figure (fem_figures.py) and of video 2 (videos/make_video2.py; neither is in the repository) on a white page: Arial,
panel letter + bold title + grey subtitle, big side labels with the material roles, the video's field palettes (largest
stress violet -> yellow, residual strain blue, dissipated energy red; dark = small), one length scale for every coin
(the squeeze shows), 300 dpi.
The runs model the half x >= 0 (mirror symmetry); every coin is drawn whole, as the half and its mirror image.
In the repository this file is a helper module (style, colours, the disk and its crown) of crown_channel_figure.py
and channel_sm_figure.py: its own two figures (below) use the first-design runs (A95crown, A30crown), which are not
included.

  crown_preview.png  the set-up (main case A95crown: A95 stiff crown in an A30 soft disk)
      a  the printed coin, its swap (A30 crown in an A95 disk) and the two rigid frictionless platens
      b  the half model: 2400 Q1 elements (O-grid), symmetry u1 = 0, contact candidates, pinned bottom apex
      c  mesh detail at the top contact
      d  the load program: platen at 0.01 /s to eps_d = 0.12, back to zero force, 60-s free recovery (the coin's own
         diametral strain); the swap (to 0.06) as a thin line
  crown_fields.png   the results (main case, NODE springs in B and C; e also AB)
      a  material map; the 40-mm diameter and the squeezed diameter at the peak
      b  peak: largest principal true (Cauchy) stress sigma_1 (square-root colour scale to 1 MPa, shared with f)
      c  zero force (the platen lifts off): residual equivalent log strain eps_eq = (2/3 eps:eps)^1/2 (sign-free: the
         coin is compressed, so its largest residual strains are compressive)
      d  after the 60-s free recovery: dissipated energy density D = D_B + D_C over the whole test
      e  platen force against the diametral displacement delta = D - H (H apex to apex), NODE thick and AB thin; the
         instants of b, c and d
      f  the swapped coin at its peak, sigma_1 on the scale of b (chosen over a NODE vs AB map: e already carries the
         global NODE vs AB difference, and the element-wise ratios are noise where sigma_1 changes sign and are taken at
         different lift-off instants)
  Printed checks (against the run logs): peak force, energy balance W_ext = psi + D at the end, dissipation by branch
  and by material.

Usage (from loading_scenarios/fem):  py -3.13 -B crown_figures.py [--only preview|fields]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

RESULTS = HERE / "results"
FIGS = HERE.parent / "figures" / "fem"
MESH = "m20"
MAIN, SWAP = "A95crown", "A30crown"

# ---- colours (those of fem_figures.py, the lion figure) ---------------------------------------------------------------
MAT_FILL = {"A95 Grey": "#183863", "A30 Black": "#99CAEA"}           # the logo's navy (A95) and light blue (A30)
SHORT = {"A30 Black": "A30", "A95 Grey": "A95"}
ROLE = {MAIN: {"crown": "stiff crown", "disk": "soft disk"}, SWAP: {"crown": "soft crown", "disk": "stiff disk"}}
SPRING_COL = {"NODE": "#1B7837", "AB": "#6A3D9A"}                     # NODE green, AB purple
DARK, MID, GHOST, GRIP_COL, ARROW = "#2B2B2B", "#5F5F5F", "#9AA3AF", "#4A4F57", "#7D8692"
CONTACT = "#C8471E"
# Field palettes of video 2 (make_video2.py STRESS_STOPS, MEM_STOPS, HEAT_STOPS) without their last near-white stop,
# so the largest values do not vanish into a white page (as fem_figures.py).
STRESS_CM = LinearSegmentedColormap.from_list("stress", ["#1C1258", "#4A2CC0", "#A23CD2", "#F0508A", "#FF9440",
                                                         "#FFDA60"])
MEM_CM = LinearSegmentedColormap.from_list("residual", ["#06131F", "#0A3552", "#0B6E99", "#22B6E6", "#7DEEFF"])
HEAT_CM = LinearSegmentedColormap.from_list("heat", ["#170604", "#4E1408", "#A82C10", "#FF5E1F", "#FFA344", "#FFE3A0"])
# Colour scales (square root: the fields are concentrated; the ticks give the values). sigma_1: the top 1 MPa keeps the
# main coin (max 0.60 MPa) readable; 3.8 % of the swap's elements lie above it (arrow), 34 % of the main coin's below 0
# (both principal stresses compressive: darkest, arrow).
SIG = dict(norm=PowerNorm(0.5, 0.0, 1.0), ticks=[0, 0.1, 0.25, 0.5, 1])            # MPa, b and f
EPS = dict(norm=PowerNorm(0.5, 0.0, 0.08), ticks=[0, 0.01, 0.02, 0.04, 0.08])      # c
DIS = dict(norm=PowerNorm(0.5, 0.0, 0.04), ticks=[0, 0.005, 0.01, 0.02, 0.04])     # mJ/mm^3, d

PW, PH = 17.0, 2.4          # mm: platen half-width and thickness as drawn
S_COIN = 0.058              # inches per mm: every coin of crown_fields.png and of preview a, b (one scale)
MIRROR = np.array([-1.0, 1.0])


def style():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12.5,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "axes.grid": False, "axes.linewidth": 0.9,
        "xtick.major.width": 0.9, "ytick.major.width": 0.9, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "savefig.dpi": 300, "mathtext.fontset": "custom", "mathtext.rm": "Cambria", "mathtext.it": "Cambria:italic",
        # math in Cambria, as Figs. 1 and 2 (3 Dec 2026); words and numbers in Arial
        "mathtext.bf": "Cambria:bold", "mathtext.fallback": "stix",
        "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black"})


# ======================================================================================================================
# data
# ======================================================================================================================
def load(mapping, spring):
    d = dict(np.load(RESULTS / f"crown_{mapping}_{spring}_{MESH}.npz", allow_pickle=False))
    d["case"] = f"{mapping}_{spring}_{MESH}"
    return d


def frame(d, kind):
    return list(map(str, d["frame_kind"])).index(kind)


def curve(d):
    """delta = D - H (apex to apex) [mm], the coin's platen force [N] and the time at every step (rest prepended), the
    phases, and the indices of the peak, of the zero-force frame (the step in which the platen lifts off) and of the
    end of the free recovery."""
    D = float(d["D"])
    delta = np.r_[0.0, D - d["step_H_apex"]]
    F = np.r_[0.0, 2.0 * d["step_F"]]                       # the half model carries half of the coin's force
    return dict(delta=delta, F=F, t=np.r_[0.0, d["step_t"]], ph=np.r_[["load"], d["step_phase"].astype(str)],
                i_pk=int(np.argmax(F)), i_z=int(d["frame_step"][frame(d, "lift_off")]),
                i_e=int(d["frame_step"][frame(d, "end")]))


def area_e(d):
    xy = d["X"][d["conn"]]
    return 0.5 * np.abs(np.sum(xy[..., 0] * np.roll(xy[..., 1], -1, 1) - np.roll(xy[..., 0], -1, 1) * xy[..., 1], 1))


def numbers(d):
    """Key numbers of one run (whole coin), for the figure and the printed checks."""
    c = curve(d)
    ip, iz, ie = frame(d, "peak"), frame(d, "lift_off"), frame(d, "end")
    t = float(d["thick"])
    a = area_e(d)
    Dsum = (d["DB_e"][ie] + d["DC_e"][ie]).astype(float)
    mats = [str(m) for m in d["materials"]]
    me = d["mat_elem"]
    by_mat = {SHORT[m]: 2.0 * t * float((Dsum * a)[me == j].sum()) for j, m in enumerate(mats)}
    E_D = 2.0 * d["frame_E_D_branch"][ie]
    W = 2.0 * float(d["frame_Wext"][ie])
    psi = 2.0 * float(d["frame_E_psi"][ie])
    csv = np.genfromtxt(RESULTS / f"crown_{d['case']}_force.csv", delimiter=",", names=True, dtype=None,
                        encoding="utf-8")
    con = csv["phase"].astype(str) != "recovery"
    s1 = d["s1_e"][ip].astype(float)
    return dict(F_peak=float(c["F"][c["i_pk"]]), F_peak_csv=float(csv["force_coin_N"].max()),
                W_trapz=float(np.trapezoid(csv["force_coin_N"][con], csv["platen_disp_mm"][con])), W=W, psi=psi,
                D_B=float(E_D[0]), D_C=float(E_D[1]), D=float(E_D.sum()), balance=(W - psi - E_D.sum()) / W,
                D_by_mat=by_mat, D_by_mat_sum=sum(by_mat.values()),
                s1_max={SHORT[m]: float(s1[me == j].max()) for j, m in enumerate(mats)},
                eeq_zero_max=float(d["eeq_e"][iz].max()), D_max=float(Dsum.max()),
                eps_peak=float(c["delta"][c["i_pk"]] / float(d["D"])), t_peak=float(d["frame_t"][ip]),
                eps_zero=float(c["delta"][c["i_z"]] / float(d["D"])), t_zero=float(d["frame_t"][iz]),
                eps_end=float(c["delta"][c["i_e"]] / float(d["D"])), t_end=float(d["frame_t"][ie]))


# ======================================================================================================================
# coin drawing
# ======================================================================================================================
def nodes_at(d, k):
    X = d["X"].astype(float)
    return X if k is None else X + d["U"][k].reshape(-1, 2).astype(float)


def full_quads(d, k):
    P = nodes_at(d, k)[d["conn"]]
    return np.concatenate([P, P * MIRROR])


def rim_outline(d, k):
    """The coin's outline at frame k (None: reference): the rim of the half (sorted from the bottom apex to the top
    apex) and its mirror image."""
    P = nodes_at(d, k)[d["rim"]]
    return np.concatenate([P, (P * MIRROR)[::-1][1:]])


def class_pairs(d):
    """Node pairs of the element edges between crown and disk (half model)."""
    owner = {}
    for e, q in enumerate(d["conn"]):
        for a, b in zip(q, np.roll(q, -1)):
            owner.setdefault((min(a, b), max(a, b)), []).append(e)
    cls = d["class_elem"]
    return np.array([k for k, els in owner.items() if len(els) == 2 and cls[els[0]] != cls[els[1]]], int)


def coin(ax, d, k, rgba, edge=0.88, lw=0.22, z=2):
    """The whole coin at frame k, one quad per element of the half and its mirror image; the element edges a shade
    darker than the fill (the mesh texture of video 2)."""
    fc = np.concatenate([rgba, rgba]).astype(float)
    ec = fc.copy()
    ec[:, :3] *= edge
    ax.add_collection(PolyCollection(full_quads(d, k), facecolors=fc, edgecolors=ec, linewidths=lw, zorder=z))


def outline(ax, d, k, lw=0.9, color=DARK, z=5):
    P = rim_outline(d, k)
    ax.plot(P[:, 0], P[:, 1], color=color, lw=lw, zorder=z, solid_joinstyle="round")


def crown_lines(ax, d, k, pairs, color=(1, 1, 1, 0.6), lw=0.6, z=4):
    S = nodes_at(d, k)[pairs]
    ax.add_collection(LineCollection(np.concatenate([S, S * MIRROR]), colors=[color], linewidths=lw,
                                     capstyle="round", zorder=z))


def platen(ax, y0, z=6):
    ax.add_patch(Rectangle((-PW, y0), 2 * PW, PH, facecolor=GRIP_COL, edgecolor="none", zorder=z))


def material_rgba(d):
    mats = [str(m) for m in d["materials"]]
    return np.array([to_rgba(MAT_FILL[mats[m]]) for m in d["mat_elem"]])


def scaled(cmap, v, sc):
    n = sc["norm"]
    return cmap(n(np.clip(np.asarray(v, float), n.vmin, n.vmax)))


def extend_of(v, sc):
    lo = float(np.min(v)) < sc["norm"].vmin - 1e-12
    hi = float(np.max(v)) > sc["norm"].vmax + 1e-12
    return "both" if lo and hi else "max" if hi else "min" if lo else "neither"


def materials_of(d):
    """{class name: material} of a run."""
    mats = [str(m) for m in d["materials"]]
    return {name: mats[int(d["mat_elem"][d["class_elem"] == c][0])]
            for c, name in enumerate(d["class_names"].astype(str))}


# ======================================================================================================================
# layout helpers (inches from the lower-left corner of the figure)
# ======================================================================================================================
class Inches:
    def __init__(self, fig):
        self.fig = fig
        self.W, self.H = fig.get_size_inches()

    def axes(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.W, y / self.H, w / self.W, h / self.H], **kw)

    def text(self, x, y, s, **kw):
        return self.fig.text(x / self.W, y / self.H, s, **kw)

    def mm_axes(self, x, yc, xlim, ylim, s=S_COIN):
        """Axes drawn at s inches per mm, its left edge at x and the data height y = 0 at yc [in]."""
        ax = self.axes(x, yc + ylim[0] * s, (xlim[1] - xlim[0]) * s, (ylim[1] - ylim[0]) * s)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.axis("off")
        return ax

    def to_in(self, ax, x, y):
        px = ax.transData.transform((x, y))
        return px[0] / self.fig.dpi, px[1] / self.fig.dpi


def header(P, x, y, letter, title, subtitle):
    """Panel letter, title and subtitle; (x, y) is the top-left corner of the panel cell [in]."""
    P.text(x, y, letter, fontsize=15, fontweight="bold", ha="left", va="top", color="black")
    P.text(x + 0.30, y - 0.005, title, fontsize=13, fontweight="bold", ha="left", va="top", color=DARK)
    P.text(x + 0.30, y - 0.30, subtitle, fontsize=11, ha="left", va="top", color=MID)


def v_colorbar(P, x, y, h, cmap, sc, extend, name, symbol):
    """A vertical colour bar (as in video 2): the name and the symbol above it, ticks on the right."""
    cax = P.axes(x, y, 0.13, h)
    cb = P.fig.colorbar(ScalarMappable(norm=sc["norm"], cmap=cmap), cax=cax, orientation="vertical", extend=extend,
                        ticks=sc["ticks"], extendfrac=0.06)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=10.5, width=0.7, length=3, pad=2)
    cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    top = y + h * (1.0 + (0.06 if extend in ("max", "both") else 0.0))
    P.text(x - 0.02, top + 0.38, name, fontsize=11.5, fontweight="bold", ha="left", va="bottom", color=DARK)
    P.text(x - 0.02, top + 0.11, symbol, fontsize=11.5, ha="left", va="bottom", color=MID)
    return cb


def side_labels(P, x, yc, mapping, d, gap=0.78, big=17, small=12, sw=0.30):
    """Big material labels with their roles, crown above disk, centred on yc (as the lion figure)."""
    mp = materials_of(d)
    for n, cls in enumerate(("crown", "disk")):
        yy = yc + 0.5 * gap - gap * n
        ax = P.axes(x, yy - 0.5 * sw, sw, sw)
        ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=MAT_FILL[mp[cls]], edgecolor="#8A94A3", lw=0.8))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        P.text(x + sw + 0.13, yy + 0.16 * big / 17, SHORT[mp[cls]], fontsize=big, fontweight="bold", ha="left",
               va="top", color="black")
        P.text(x + sw + 0.13, yy - 0.12 * big / 17, ROLE[mapping][cls], fontsize=small, ha="left", va="top",
               color=MID)


def inline_labels(P, x, yc, mapping, d, gap=0.27, big=12.5, small=11, sw=0.17):
    """Compact material labels, one line each (swatch, material in bold, role), crown above disk, centred on yc."""
    mp = materials_of(d)
    for n, cls in enumerate(("crown", "disk")):
        yy = yc + 0.5 * gap - gap * n
        ax = P.axes(x, yy - 0.5 * sw, sw, sw)
        ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=MAT_FILL[mp[cls]], edgecolor="#8A94A3", lw=0.7))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        P.text(x + sw + 0.09, yy, SHORT[mp[cls]], fontsize=big, fontweight="bold", ha="left", va="center",
               color="black")
        P.text(x + sw + 0.09 + 0.42, yy, ROLE[mapping][cls], fontsize=small, ha="left", va="center", color=MID)


def dim_arrow(ax, a, b, label, color=DARK, fontsize=10.5):
    """A dimension line from a to b (data points) with arrowheads at both ends and its length written across it."""
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="<|-|>", color=color, lw=0.9, shrinkA=0, shrinkB=0,
                                                       mutation_scale=9), zorder=7)
    vertical = abs(b[0] - a[0]) < abs(b[1] - a[1])
    ax.text(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), label, rotation=90 if vertical else 0, ha="center",
            va="center", fontsize=fontsize, color=color, zorder=8,
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor="none"))


def despine(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


# ======================================================================================================================
# crown_fields.png
# ======================================================================================================================
def force_panel(ax, cN, cA, marks):
    """Platen force against diametral displacement: NODE thick, AB thin; arrows show the way; marks b, c, d."""
    dl, F, ph = cN["delta"], cN["F"], cN["ph"]
    dA, FA, phA = cA["delta"], cA["F"], cA["ph"]
    ax.plot(dA, FA, color=SPRING_COL["AB"], lw=1.1, zorder=2, solid_joinstyle="round")
    ax.plot(dl, F, color=SPRING_COL["NODE"], lw=2.4, zorder=3, solid_joinstyle="round", solid_capstyle="round")
    ax.set_xlim(-0.25, 5.25)
    ax.set_ylim(-1.15, 8.3)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xlabel(r"$\delta$ [mm]", labelpad=2)
    ax.set_ylabel(r"$F$ [N]", labelpad=4)
    despine(ax)
    ax.spines["left"].set_bounds(0, 8.3)
    ax.spines["bottom"].set_bounds(0, 5.25)

    def nearest(mask, key, target):
        idx = np.where(mask)[0][1:-1]
        return int(idx[np.argmin(np.abs(key[idx] - target))])

    def head(i):
        ax.annotate("", xy=(dl[i + 1], F[i + 1]), xytext=(dl[i - 1], F[i - 1]),
                    arrowprops=dict(arrowstyle="-|>", color=SPRING_COL["NODE"], lw=0.0, mutation_scale=15, shrinkA=0,
                                    shrinkB=0), zorder=4)
    head(nearest(ph == "load", dl, 2.9))
    head(nearest(ph == "unload", F, 2.6))
    head(nearest(ph == "recovery", dl, 0.55))

    def along(x, y, mask, key, a, b, m, text, va):
        i0, i1, im = nearest(mask, key, a), nearest(mask, key, b), nearest(mask, key, m)
        p0, p1 = ax.transData.transform((x[i0], y[i0])), ax.transData.transform((x[i1], y[i1]))
        ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        ax.text(x[im], y[im], text, rotation=ang, rotation_mode="anchor", ha="center", va=va, fontsize=10.5,
                color=MID, bbox=dict(boxstyle="square,pad=0.45", facecolor="none", edgecolor="none"))
    along(dA, FA, phA == "load", dA, 1.5, 2.5, 2.0, "loading", "bottom")           # above the upper (AB) curve
    along(dl, F, ph == "unload", F, 0.9, 2.3, 1.6, "unloading", "top")            # below the lower (NODE) curve
    ax.text(0.5 * (dl[cN["i_z"]] + dl[cN["i_e"]]), -0.62, "60-s free recovery", ha="center", va="center",
            fontsize=10.5, color=MID)
    for i, letter, col, off, ha, va in marks:
        ax.plot(dl[i], F[i], "o", ms=11, mfc=col, mec="white", mew=1.5, zorder=6)
        ax.annotate(letter, (dl[i], F[i]), xytext=off, textcoords="offset points", fontsize=13.5, fontweight="bold",
                    ha=ha, va=va, color="black", zorder=7)
    # the two spring families, with their peak forces (a key without a box, in the empty corner)
    for n, (sp, c, lw) in enumerate((("NODE", cN, 2.4), ("AB", cA, 1.1))):
        y = 7.75 - 0.78 * n
        ax.add_line(Line2D([0.0, 0.45], [y, y], color=SPRING_COL[sp], lw=lw, solid_capstyle="butt"))
        ax.text(0.6, y, f"{sp} springs, peak {c['F'][c['i_pk']]:.1f} N", fontsize=10.5, color=SPRING_COL[sp],
                ha="left", va="center", fontweight="bold" if sp == "NODE" else "normal")


def fig_fields(out):
    dN, dA, dS = load(MAIN, "NODE"), load(MAIN, "AB"), load(SWAP, "NODE")
    nN, nA, nS = numbers(dN), numbers(dA), numbers(dS)
    cN, cA = curve(dN), curve(dA)
    R, Dm = float(dN["R"]), float(dN["D"])
    ip, iz, ie = frame(dN, "peak"), frame(dN, "lift_off"), frame(dN, "end")
    pairs = class_pairs(dN)
    fig = plt.figure(figsize=(12.0, 8.7))
    P = Inches(fig)
    CW, CH = 4.0, 4.35
    cell = {L: (c * CW, (1 - r) * CH) for L, (r, c) in zip("abcdef", [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)])}
    xlim, ylim = (-21.0, 21.0), (-23.0, 24.5)               # mm: the coin and its platens
    YC = 1.90                                               # inches: the coin centre above its cell's bottom
    XC = 0.18                                               # inches: left edge of the coin axes in its cell
    w_coin = (xlim[1] - xlim[0]) * S_COIN
    col_mark = {"b": STRESS_CM(0.62), "c": MEM_CM(0.62), "d": HEAT_CM(0.58)}

    def note(L, lines):
        x0, y0 = cell[L]
        P.text(x0 + XC + 0.5 * w_coin, y0 + YC - (R + PH) * S_COIN - 0.10, "\n".join(lines), fontsize=10.5,
               ha="center", va="top", color=DARK, linespacing=1.3)

    # ---- a: the printed coin ---------------------------------------------------------------------------------------
    x0, y0 = cell["a"]
    xlim_a, ylim_a = (-27.0, 21.0), (-30.5, 29.5)
    ax = P.mm_axes(x0 + 0.04, y0 + YC, xlim_a, ylim_a)
    coin(ax, dN, None, material_rgba(dN), edge=0.93, lw=0.2)
    outline(ax, dN, None)
    platen(ax, R)
    platen(ax, -R - PH)
    H_pk = float(dN["step_H_apex"][cN["i_pk"] - 1])
    y_pk = -R + H_pk
    x_rim = -np.sqrt(max(R ** 2 - y_pk ** 2, 0.0))
    ax.plot([-25.3, x_rim - 0.5], [y_pk, y_pk], color=GHOST, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.plot([-25.3, -PW - 0.4], [-R, -R], color=GHOST, lw=0.7, zorder=1)
    for xx in (-R, R):
        ax.plot([xx, xx], [-1.5, -28.6], color=GHOST, lw=0.7, zorder=1)
    dim_arrow(ax, (-23.6, -R), (-23.6, y_pk), f"{H_pk:.1f} mm at the peak")
    dim_arrow(ax, (-R, -27.4), (R, -27.4), f"{Dm:.0f} mm")
    ax.annotate("", xy=(0.0, R + PH + 0.3), xytext=(0.0, R + PH + 5.8),
                arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.2, mutation_scale=11, shrinkA=0, shrinkB=0),
                zorder=7)
    xr_in, yc_in = P.to_in(ax, xlim_a[1], 0.0)
    side_labels(P, xr_in + 0.06, yc_in, MAIN, dN)
    header(P, x0 + 0.08, y0 + CH - 0.06, "a", "The printed coin", "2 mm thick, between rigid frictionless platens")

    # ---- b, c, d: the fields of the main coin (NODE) ----------------------------------------------------------------
    s_pk = np.asarray(dN["s1_e"][ip], float)
    e_z = np.asarray(dN["eeq_e"][iz], float)
    D_e = np.asarray(dN["DB_e"][ie] + dN["DC_e"][ie], float)
    g = dN["frame_g"]
    pct_disk = 100 * nN["D_by_mat"]["A30"] / nN["D_by_mat_sum"]
    panels = [("b", ip, s_pk, STRESS_CM, SIG, "largest stress", r"$\sigma_1$ [MPa], true", "Peak squeeze",
               rf"$\varepsilon_d$ = {nN['eps_peak']:.2f}, $t$ = {nN['t_peak']:.0f} s, $F$ = {nN['F_peak']:.1f} N",
               R - g[ip], [f"crown up to {nN['s1_max']['A95']:.2f} MPa, disk up to {nN['s1_max']['A30']:.2f}"]),
              ("c", iz, e_z, MEM_CM, EPS, "residual strain", r"$\varepsilon_{eq}$", "Unloaded to zero force",
               rf"$\varepsilon_d$ = {nN['eps_zero']:.3f}, $t$ = {nN['t_zero']:.1f} s", R - g[iz],
               [f"largest {nN['eeq_zero_max']:.3f}, in the disk above the crown"]),
              ("d", ie, D_e, HEAT_CM, DIS, "dissipated energy", r"$D$ [mJ/mm$^3$]", "After 60 s of free recovery",
               rf"platen lifted, $\varepsilon_d$ = {nN['eps_end']:.3f}, $t$ = {nN['t_end']:.1f} s", None,
               [f"{nN['D']:.2f} mJ in all: {pct_disk:.0f} % in the disk",
                f"branch B {100 * nN['D_B'] / nN['D']:.0f} %, C {100 * nN['D_C'] / nN['D']:.0f} %"])]
    for L, k, v, cmap, sc, name, sym, title, sub, ytop, lines in panels:
        x0, y0 = cell[L]
        ax = P.mm_axes(x0 + XC, y0 + YC, xlim, ylim)
        coin(ax, dN, k, scaled(cmap, v, sc), edge=0.86)
        crown_lines(ax, dN, k, pairs)
        outline(ax, dN, k)
        platen(ax, -R - PH)
        if ytop is not None:
            platen(ax, ytop)
        else:                                               # the platen was withdrawn for the free recovery
            platen(ax, float(nodes_at(dN, k)[int(dN["apex_top"]), 1]) + 1.6)
        xr_in, yc_in = P.to_in(ax, xlim[1], 0.0)
        v_colorbar(P, xr_in + 0.10, yc_in - 0.80, 1.60, cmap, sc, extend_of(v, sc), name, sym)
        note(L, lines)
        header(P, x0 + 0.08, y0 + CH - 0.06, L, title, sub)

    # ---- e: platen force vs diametral displacement -----------------------------------------------------------------
    x0, y0 = cell["e"]
    ax = P.axes(x0 + 0.85, y0 + 0.62, 2.85, 2.90)
    marks = [(cN["i_pk"], "b", col_mark["b"], (10, 0), "left", "center"),
             (cN["i_z"], "c", col_mark["c"], (0, 10), "center", "bottom"),
             (cN["i_e"], "d", col_mark["d"], (0, 10), "center", "bottom")]
    force_panel(ax, cN, cA, marks)
    header(P, x0 + 0.08, y0 + CH - 0.06, "e", "Load, unload, recover",
           r"platen force $F$ vs diametral displacement $\delta$")

    # ---- f: the swapped coin at its peak ----------------------------------------------------------------------------
    x0, y0 = cell["f"]
    ipS = frame(dS, "peak")
    s_S = np.asarray(dS["s1_e"][ipS], float)
    ax = P.mm_axes(x0 + XC, y0 + YC, xlim, ylim)
    coin(ax, dS, ipS, scaled(STRESS_CM, s_S, SIG), edge=0.86)
    crown_lines(ax, dS, ipS, class_pairs(dS))
    outline(ax, dS, ipS)
    platen(ax, -R - PH)
    platen(ax, R - float(dS["frame_g"][ipS]))
    xr_in, yc_in = P.to_in(ax, xlim[1], 0.0)
    v_colorbar(P, xr_in + 0.10, yc_in - 0.80, 1.60, STRESS_CM, SIG, extend_of(s_S, SIG), "largest stress",
               r"$\sigma_1$ [MPa], true")
    # the swap's materials, small, at the top left
    s_mini = 0.0150
    mini = P.mm_axes(x0 + 0.16, y0 + 3.46, (-20.5, 20.5), (-20.5, 20.5), s=s_mini)
    coin(mini, dS, None, material_rgba(dS), edge=0.97, lw=0.1)
    outline(mini, dS, None, lw=0.6)
    inline_labels(P, x0 + 0.88, y0 + 3.46, SWAP, dS)
    F_same = float(np.interp(nS["eps_peak"], cN["delta"][:cN["i_pk"] + 1] / Dm, cN["F"][:cN["i_pk"] + 1]))
    note("f", [f"{nS['F_peak'] / F_same:.1f}× the force of coin a at $\\varepsilon_d$ = {nS['eps_peak']:.2f}"])
    header(P, x0 + 0.08, y0 + CH - 0.06, "f", "Swapped materials",
           rf"peak, $\varepsilon_d$ = {nS['eps_peak']:.2f}, $t$ = {nS['t_peak']:.0f} s, $F$ = {nS['F_peak']:.1f} N")

    P.text(11.95, 0.04, "a–d, f: NODE springs in B and C; whole coin = the half model and its mirror image",
           fontsize=9.5, ha="right", va="bottom", color=MID)
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"written {out}")
    return dict(NODE=nN, AB=nA, SWAP=nS, F_same=F_same)


# ======================================================================================================================
# crown_preview.png
# ======================================================================================================================
def fig_preview(out):
    dN, dS = load(MAIN, "NODE"), load(SWAP, "NODE")
    R, Dm = float(dN["R"]), float(dN["D"])
    X, conn = dN["X"], dN["conn"]
    fig = plt.figure(figsize=(8.0, 8.0))
    P = Inches(fig)
    CW, CH = 4.0, 4.0
    cell = {L: (c * CW, (1 - r) * CH) for L, (r, c) in zip("abcd", [(0, 0), (0, 1), (1, 0), (1, 1)])}
    YC = 1.72
    ylim = (-24.0, 29.5)
    rim = dN["rim"]
    cand = rim[np.abs(X[rim, 1]) > R * np.sin(np.radians(20.0))]
    cand = cand[cand != int(dN["apex_bot"])]
    rgba = material_rgba(dN)

    # ---- a: the printed coin and the platens ----------------------------------------------------------------------
    x0, y0 = cell["a"]
    xlim_a = (-26.5, 21.0)
    ax = P.mm_axes(x0 + 0.04, y0 + YC, xlim_a, ylim)
    coin(ax, dN, None, rgba, edge=0.93, lw=0.2)
    outline(ax, dN, None)
    platen(ax, R)
    platen(ax, -R - PH)
    for yy in (R, -R):
        ax.plot([-25.0, -PW - 0.4], [yy, yy], color=GHOST, lw=0.7, zorder=1)
    dim_arrow(ax, (-23.4, -R), (-23.4, R), f"{Dm:.0f} mm")
    ax.annotate("", xy=(0.0, R + PH + 0.3), xytext=(0.0, R + PH + 6.0),
                arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.3, mutation_scale=12, shrinkA=0, shrinkB=0),
                zorder=7)
    ax.text(1.2, R + PH + 3.6, r"$g(t)$", fontsize=12, ha="left", va="center", color=DARK)
    xr_in, yc_in = P.to_in(ax, xlim_a[1], 0.0)
    side_labels(P, xr_in + 0.06, yc_in + 0.62, MAIN, dN, gap=0.72, big=16, small=11.5, sw=0.28)
    s_mini = 0.0175
    mini = P.mm_axes(xr_in + 0.06, yc_in - 0.62, (-20.5, 20.5), (-20.5, 20.5), s=s_mini)
    coin(mini, dS, None, material_rgba(dS), edge=0.97, lw=0.1)
    outline(mini, dS, None, lw=0.6)
    P.text(xr_in + 0.06 + 0.5 * 41 * s_mini, yc_in - 0.62 - 0.5 * 41 * s_mini - 0.06, "the swap", fontsize=11,
           ha="center", va="top", color=MID)
    header(P, x0 + 0.08, y0 + CH - 0.06, "a", "The printed coin", "2 mm thick; rigid frictionless platens")

    # ---- b: the half model ---------------------------------------------------------------------------------------
    x0, y0 = cell["b"]
    xlim_b = (-24.0, 25.0)
    ax = P.mm_axes(x0 + 0.20, y0 + YC, xlim_b, ylim)
    ax.add_collection(PolyCollection(X[conn] * MIRROR, facecolors=rgba, edgecolors=rgba, linewidths=0.2, alpha=0.30,
                                     zorder=1))
    ax.add_collection(PolyCollection(X[conn], facecolors=rgba, edgecolors="white", linewidths=0.18, zorder=2))
    outline(ax, dN, None, lw=0.8)
    ax.plot([0, 0], [-R, R], color=DARK, lw=1.1, ls=(0, (4, 2.5)), zorder=4)
    ax.text(-0.8, -15.2, r"$u_1 = 0$", fontsize=11, ha="right", va="center", color=DARK, zorder=6)
    platen(ax, R)
    platen(ax, -R - PH)
    ax.plot(X[cand, 0], X[cand, 1], "o", ms=2.4, color=CONTACT, zorder=6)
    ax.add_patch(Polygon([[0, -R], [-1.3, -R - 2.2], [1.3, -R - 2.2]], closed=True, facecolor="white",
                         edgecolor=DARK, lw=0.9, zorder=7))
    ax.annotate(r"pinned, $u_2 = 0$", xy=(-0.5, -R - 1.4), xytext=(-12.0, -R - 4.6), fontsize=10.5, color=DARK,
                ha="center", va="center", zorder=7,
                arrowprops=dict(arrowstyle="-", color=DARK, lw=0.7, shrinkA=1, shrinkB=1))
    i_c = cand[np.argmin(np.abs(np.degrees(np.arctan2(X[cand, 1], X[cand, 0])) - 52.0))]
    ax.annotate("contact\ncandidates", xy=(X[i_c, 0], X[i_c, 1]), xytext=(21.0, 24.0), fontsize=10.5, color=CONTACT,
                ha="center", va="bottom", zorder=7, linespacing=1.1,
                arrowprops=dict(arrowstyle="-", color=CONTACT, lw=0.7, shrinkA=1, shrinkB=3))
    ax.text(-7.6, 12.6, "mirror\nimage", fontsize=11, ha="center", va="center", color=MID, zorder=6,
            linespacing=1.1)
    edges = np.linalg.norm(X[conn] - np.roll(X[conn], -1, 1), axis=2)
    header(P, x0 + 0.08, y0 + CH - 0.06, "b", "The half model",
           f"{len(conn)} Q1 elements, edges {edges.min():.1f}–{edges.max():.1f} mm")

    # ---- c: mesh detail at the top contact ---------------------------------------------------------------------------
    x0, y0 = cell["c"]
    ax = P.axes(x0 + 0.78, y0 + 0.62, 2.72, 2.72)
    # element edges: light inside the navy (A95) elements so their mesh shows, dark elsewhere; the dark edges are drawn
    # last, so the edges between the two materials stay dark
    navy = np.array([str(dN["materials"][m]) == "A95 Grey" for m in dN["mat_elem"]])
    ax.add_collection(PolyCollection(X[conn], facecolors=rgba, edgecolors="none", zorder=1))
    ax.add_collection(PolyCollection(X[conn][navy], facecolors="none", edgecolors=[(1, 1, 1, 0.5)], linewidths=0.35,
                                     zorder=1.1))
    ax.add_collection(PolyCollection(X[conn][~navy], facecolors="none", edgecolors=DARK, linewidths=0.35, zorder=1.2))
    ax.plot(X[cand, 0], X[cand, 1], "o", ms=4.0, color=CONTACT, zorder=4, clip_on=True)
    ax.plot([0, 0], [0, R], color=DARK, lw=1.1, ls=(0, (4, 2.5)), zorder=3)
    ax.add_patch(Rectangle((-0.6, R), PW, 1.2, facecolor=GRIP_COL, edgecolor="none", zorder=5))
    ax.set_xlim(-0.6, 15.6)
    ax.set_ylim(4.5, 20.7)
    ax.set_aspect("equal")
    ax.set_xticks([0, 5, 10, 15])
    ax.set_yticks([5, 10, 15, 20])
    ax.set_xlabel(r"$x$ [mm]", labelpad=2)
    ax.set_ylabel(r"$y$ [mm]", labelpad=3)
    despine(ax)
    header(P, x0 + 0.08, y0 + CH - 0.06, "c", "Mesh at the top contact", "body-fitted O-grid; crown and disk")

    # ---- d: the load program -----------------------------------------------------------------------------------------
    x0, y0 = cell["d"]
    ax = P.axes(x0 + 0.85, y0 + 0.62, 2.80, 2.72)
    cN, cS = curve(dN), curve(dS)
    ax.axvspan(cN["t"][cN["i_z"]], cN["t"][cN["i_e"]], color="#F0F1F3", lw=0, zorder=0)
    ax.plot(cS["t"], cS["delta"] / Dm, color="#A7AEB8", lw=1.4, zorder=2, solid_joinstyle="round")
    ax.plot(cN["t"], cN["delta"] / Dm, color=DARK, lw=2.2, zorder=3, solid_joinstyle="round")
    ax.text(0.5 * (cN["t"][cN["i_z"]] + cN["t"][cN["i_e"]]), 0.118, "free recovery\n60 s", fontsize=10.5,
            ha="center", va="center", color=MID, linespacing=1.15)
    for i, lab, off, ha in ((cN["i_pk"], "peak", (7, 3), "left"), (cN["i_z"], "zero force", (8, 4), "left"),
                            (cN["i_e"], "end", (0, 8), "center")):
        ax.plot(cN["t"][i], cN["delta"][i] / Dm, "o", ms=6.5, mfc="white", mec=DARK, mew=1.3, zorder=5,
                clip_on=False)
        ax.annotate(lab, (cN["t"][i], cN["delta"][i] / Dm), xytext=off, textcoords="offset points", fontsize=10.5,
                    ha=ha, va="bottom", color=DARK, zorder=6)
    j = int(np.argmin(np.abs(cS["t"] - 48.0)))
    ax.annotate("swap", (cS["t"][j], cS["delta"][j] / Dm), xytext=(0, 4), textcoords="offset points", fontsize=10.5,
                ha="center", va="bottom", color="#7D8692")
    ax.set_xlim(0, 85)
    ax.set_ylim(0, 0.135)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_yticks([0, 0.04, 0.08, 0.12])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(r"$t$ [s]", labelpad=2)
    ax.set_ylabel(r"$\varepsilon_d = \delta\,/\,40$ mm", labelpad=4)     # not delta / D: D = dissipation in the fields
    despine(ax)
    header(P, x0 + 0.08, y0 + CH - 0.06, "d", "The load program", r"platen at 0.01 s$^{\mathregular{-1}}$, then the free coin")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"written {out}")


def report(nums):
    for key in ("NODE", "AB", "SWAP"):
        n = nums[key]
        print(f"{key}: peak force {n['F_peak']:.4f} N (csv {n['F_peak_csv']:.4f}); W_ext {n['W']:.4f} mJ (trapezoid of "
              f"the force csv {n['W_trapz']:.4f}); stored {n['psi']:.5f}; dissipated {n['D']:.4f} (B {n['D_B']:.4f} = "
              f"{100 * n['D_B'] / n['D']:.1f} %, C {n['D_C']:.4f} = {100 * n['D_C'] / n['D']:.1f} %); balance "
              f"{n['balance']:+.2e} of the work; by material "
              + ", ".join(f"{m} {v:.4f} ({100 * v / n['D_by_mat_sum']:.1f} %)" for m, v in n["D_by_mat"].items())
              + f"; zero force at eps_d {n['eps_zero']:.4f} (t {n['t_zero']:.2f} s), end eps_d {n['eps_end']:.5f}; "
              f"sigma_1 max {n['s1_max']}; eps_eq max at zero force {n['eeq_zero_max']:.4f}; D max {n['D_max']:.4f}")
    N, A = nums["NODE"], nums["AB"]
    print(f"NODE vs AB: peak force {100 * (N['F_peak'] / A['F_peak'] - 1):+.1f} %, external work "
          f"{100 * (N['W'] / A['W'] - 1):+.1f} %, dissipated {100 * (N['D'] / A['D'] - 1):+.1f} %, zero-force strain "
          f"{100 * (N['eps_zero'] / A['eps_zero'] - 1):+.1f} %")
    print(f"swap: {nums['SWAP']['F_peak']:.2f} N at its peak; main coin at the same squeeze {nums['F_same']:.3f} N")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", choices=("preview", "fields"), default=None)
    a = ap.parse_args()
    style()
    FIGS.mkdir(parents=True, exist_ok=True)
    if a.only in (None, "preview"):
        fig_preview(FIGS / "crown_preview.png")
    if a.only in (None, "fields"):
        report(fig_fields(FIGS / "crown_fields.png"))


if __name__ == "__main__":
    main()
