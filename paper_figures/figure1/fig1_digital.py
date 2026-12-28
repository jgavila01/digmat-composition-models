"""Figure 1 of the paper (3 Dec 2026): an overview of the framework, drawn with the real curves.

A  compression test (the drawing cylinder.png) and the initial slope of the two base resins at the
   lowest rate, 0.001 /s: the initial part (lambda >= 0.94) of the loading of Agilus (A30) and Vero White, log scale.
B  kinematics: reference, intermediate (relaxed) and current configurations, F = F_e F_v.
C  rheological model: branch A (equilibrium spring psi_A(I1)) in parallel with branches B and C (spring + dashpot).
D  strain energy (Arruda-Boyce | NODE) and dissipative flow (power law | neural network): closed form with
   NN-learned parameters | fully data driven.
E  multi-material constitutive modeling: the measured loading-unloading curves of A30, A70 and A95 at the four rates
   -> one constitutive model shared across compositions -> (i) A60, not used in training, predicted at two rates
   that were not tested (0.002 and 0.2 /s); (ii) a multi-material part, the crown disk of the finite-element example (A60 crown in an A30 disk): one
   model for both materials (the drawing crown_disk.png).
Data: data_uniaxial/RawData/Vero_White_Compression.xlsx, data_visco/Data/averaged_curves, a60_predictions.npz
(a60_predictions.py, published NODE model).
Run:  py -3.13 -B fig1_digital.py  ->  Figure1_digital.png (300 dpi) and Figure1_digital.pdf next to this script.
4 Dec 2026: crown_disk.png is optional; when it is absent, the script prints a notice and draws the figure without
the crown-disk drawing of panel E.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
W, H = 13.0, 7.3                                    # design size [in]; printed at the text width (about x 0.5)

# words and numbers in Arial; math symbols in the Word equation style (Cambria: serif italic variables, bold upright
# tensors), as in Figure 2; numbers inside math are wrapped in \mathregular (Arial)
plt.rcParams.update({"font.family": "Arial", "font.size": 14, "mathtext.fontset": "custom", "mathtext.rm": "Cambria",
                     "mathtext.it": "Cambria:italic", "mathtext.bf": "Cambria:bold", "mathtext.fallback": "stix",
                     "axes.linewidth": 1.1,
                     "axes.labelsize": 15, "xtick.labelsize": 12, "ytick.labelsize": 12, "savefig.dpi": 300})
FS, FS_T, FS_L = 15, 17, 21                         # text, panel titles, panel letters
BLUE, BLUE_D, INK = "#2F5BA8", "#1E3F7A", "#222222"
FILL_B, FILL_G, EDGE_G = "#E4ECF7", "#E6E6E6", "#5A5A5A"
VERO_C, AGIL_C = "#1E3F7A", "#9FB0C6"
A60_C = "#547FBA"                                   # A60, 13.2 % Vero: between A30 (0 %) and A70 (18.1 %), 0.73 of the way
MAT = {"A30": ("A30Black", "#8FB0D6", 0.0), "A70": ("A70Black", "#3E6DB0", 18.1), "A95": ("A95Grey", "#16346A", 36.2)}
RATES = ("0p001ps", "0p01ps", "0p1ps", "0p5ps")
RATE_SHADE = (0.40, 0.60, 0.80, 1.00)               # light (slow) to full colour (fast)


# ---- small helpers ------------------------------------------------------------------------------------------------------
def shade(c, f):
    r = np.array(to_rgb(c))
    return tuple(1 - f * (1 - r))


def ax_at(fig, x, y, w, h, top=False):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    if top:                                   # above the overlay (the D boxes are drawn on it), transparent
        ax.set_zorder(6)
        ax.patch.set_visible(False)
    return ax


def bare(ax, xlab=r"$\lambda$", ylab=r"$P_{11}$", fs=FS, gap=8):
    """Schematic-style axes: left and bottom spines with arrow heads, no ticks; the labels `gap` points from the axes
    ends (the arrow heads are 5 points wide)."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.plot(1, 0, ">", transform=ax.transAxes, clip_on=False, color="k", ms=5)
    ax.plot(0, 1, "^", transform=ax.transAxes, clip_on=False, color="k", ms=5)
    ax.annotate(xlab, xy=(1, 0), xycoords="axes fraction", xytext=(gap, 0), textcoords="offset points", ha="left",
                va="center", fontsize=fs)
    ax.annotate(ylab, xy=(0, 1), xycoords="axes fraction", xytext=(gap, -2), textcoords="offset points", ha="left",
                va="top", fontsize=fs)


def grad(ov, patch, colors, horizontal=True, z=2):
    ov.add_patch(patch)
    patch.set_facecolor("none")
    patch.set_edgecolor("none")
    x0, y0, x1, y1 = patch.get_extents().transformed(ov.transData.inverted()).bounds
    x1, y1 = x0 + x1, y0 + y1
    g = np.linspace(0, 1, 256)[None, :] if horizontal else np.linspace(0, 1, 256)[:, None]
    im = ov.imshow(g, extent=[x0, x1, y0, y1], origin="lower", aspect="auto", zorder=z,
                   cmap=LinearSegmentedColormap.from_list("g", colors))
    im.set_clip_path(patch)


def spring(ov, x0, x1, y, n=5, amp=0.11, lead=0.12, **kw):
    xs, ys = [x0, x0 + lead], [y, y]
    L = x1 - x0 - 2 * lead
    for i in range(1, 2 * n):
        xs.append(x0 + lead + L * i / (2 * n))
        ys.append(y + (amp if i % 2 else -amp))
    xs += [x1 - lead, x1]
    ys += [y, y]
    ov.plot(xs, ys, solid_joinstyle="miter", **kw)


def dashpot(ov, x0, x1, y, h=0.26, **kw):
    xa, xb = x0 + 0.30 * (x1 - x0), x1 - 0.12 * (x1 - x0)
    xp = xa + 0.55 * (xb - xa)
    ov.plot([x0, xp], [y, y], **kw)
    ov.plot([xp, xp], [y - 0.36 * h, y + 0.36 * h], **kw)
    ov.plot([xb, xa, xa, xb], [y + h / 2, y + h / 2, y - h / 2, y - h / 2], **kw)
    ov.plot([xa + 0.001, xa + 0.001], [y - h / 2, y + h / 2], **kw)
    ov.plot([xb, x1], [y, y], **kw) if False else None
    ov.plot([xa - 0.0, xa], [y, y], **kw)


def nn_icon(ov, x, y, w, h, layers=(3, 4, 4, 1), r=0.045, color=EDGE_G, lw=0.8, z=6):
    xs = np.linspace(x, x + w, len(layers))
    pts = [[(xi, y + h / 2 + (j - (n - 1) / 2) * h / max(max(layers) - 1, 1)) for j in range(n)]
           for xi, n in zip(xs, layers)]
    for a, b in zip(pts[:-1], pts[1:]):
        for p in a:
            for q in b:
                ov.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw * 0.6, alpha=0.7, zorder=z)
    for layer in pts:
        for p in layer:
            ov.add_patch(Circle(p, r, facecolor="white", edgecolor=color, lw=lw, zorder=z + 1))
    return pts


def blob(ov, cx, cy, s, coeffs, aspect=1.0, rot=0.0, **kw):
    th = np.linspace(0, 2 * np.pi, 400)
    r = 1 + sum(a * np.cos(k * th + ph) for k, a, ph in coeffs)
    x, y = r * np.cos(th), aspect * r * np.sin(th)
    c, si = np.cos(rot), np.sin(rot)
    ov.add_patch(Polygon(np.c_[cx + s * (c * x - si * y), cy + s * (si * x + c * y)], closed=True, **kw))


def arrow(ov, p0, p1, rad=0.0, lw=2.2, color=INK, ls="-", head=14, z=7):
    ov.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=head,
                                 lw=lw, color=color, ls=ls, zorder=z, shrinkA=0, shrinkB=0))


def letter(ov, x, y, s):
    ov.text(x, y, s, fontsize=FS_L, fontweight="bold", ha="left", va="top")


# ---- data ---------------------------------------------------------------------------------------------------------------
LAM_INIT = 0.94                                     # the initial part of the slowest loading: lambda >= this


def a30_loading(rate="0p001ps"):
    d = pd.read_csv(ROOT / "data_visco" / "Data" / "averaged_curves" / f"A30Black__{rate}__c1__load.csv")
    lam = np.exp(-d.strain.to_numpy())
    return lam, d.stress_mean.to_numpy() / lam


def initial(lam, P):
    """lambda >= LAM_INIT. The first segment, from (1, 0) to the first measured point, is the straight segment a
    linear plot draws; it is sampled densely so that on the log axis the curve starts at lambda = 1."""
    k = lam >= LAM_INIT
    lam, P = lam[k], P[k]
    i = int(np.flatnonzero(P > 0)[0])
    f = np.geomspace(1e-7, 1.0, 80)[:-1]
    return np.r_[1.0 - f * (1.0 - lam[i]), lam[i:]], np.r_[f * P[i], P[i:]]


def vero_loading(rate="0p001ps"):
    L = pd.read_excel(ROOT / "data_uniaxial" / "RawData" / "Vero_White_Compression.xlsx",
                      sheet_name=f"image_tracked_{rate}_load").to_numpy(float)[:, :2]
    L = L[np.isfinite(L).all(1)]
    lam = np.exp(-L[:, 0])
    return lam, L[:, 1] / lam


def loop(stem, rate):
    out = []
    for ph in ("load", "unload"):
        d = pd.read_csv(ROOT / "data_visco" / "Data" / "averaged_curves" / f"{stem}__{rate}__c1__{ph}.csv")
        lam = np.exp(-d.strain.to_numpy())
        out.append((lam, d.stress_mean.to_numpy() / lam))
    return out


# ---- panels -------------------------------------------------------------------------------------------------------------
def panel_a(fig, ov):
    letter(ov, 0.05, 7.25, "A")
    # the drawing of the test (cylinder.png; transparent; the load arrow included)
    img = plt.imread(HERE / "cylinder.png")
    x0, h_img = 0.2, 2.25
    w_img = h_img * img.shape[1] / img.shape[0]
    axc = ax_at(fig, x0, 4.45, w_img, h_img)
    axc.imshow(img)
    axc.axis("off")
    ov.text(x0 + w_img / 2, 6.8, "Compression test", ha="center", va="bottom", fontsize=FS)
    # axes triad
    o = (0.12, 4.0)
    for d, lab in (((0, 0.32), "1"), ((0.32, 0), "2"), ((0.24, 0.17), "3")):     # axis 1 along the load
        arrow(ov, o, (o[0] + d[0], o[1] + d[1]), lw=1.2, head=9)
        ov.text(o[0] + 1.18 * d[0] + 0.04, o[1] + 1.18 * d[1] + 0.02, lab, fontsize=12.5, ha="center", va="center")
    # the initial slope of the two base resins at the lowest rate, 0.001 /s (log scale: about 1000 times apart)
    ax = ax_at(fig, 3.05, 4.45, 1.38, 2.1)
    lv, Pv = initial(*vero_loading())
    la, Pa = initial(*a30_loading())
    ax.plot(lv, Pv, color=VERO_C, lw=2.4)
    ax.plot(la, Pa, color=AGIL_C, lw=2.4)
    ax.set_yscale("log")
    ax.set_ylim(2e-4, 200)
    ax.set_xlim(1.0, LAM_INIT)
    ax.set_xticks([1.0, 0.95])
    ax.set_xticklabels(["1", "0.95"])
    # a tick at every decade, labels on 10^-3, 10^-1, 10^1 only (0.001, 0.1, 10 MPa); minor ticks 2-9 x 10^k
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2])
    ax.set_yticklabels([r"$\mathregular{10^{-3}}$", "", r"$\mathregular{10^{-1}}$", "", r"$\mathregular{10^{1}}$", ""])
    ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(length=4, labelsize=12)
    ax.tick_params(axis="y", which="minor", length=2.4, width=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(r"$\lambda$", fontsize=FS, labelpad=1)
    ax.set_ylabel(r"$|P_{11}|$ [MPa]", fontsize=FS - 1, labelpad=3)
    ax.set_title("Initial slope", fontsize=FS, pad=6)
    ax.text(0.997, 70, "Vero (stiff)", color=VERO_C, fontsize=14, ha="left", va="center")
    ax.text(0.943, 0.0022, "Agilus (soft)", color="#6f819a", fontsize=14, ha="right", va="center")


def panel_b(ov):
    letter(ov, 4.55, 7.25, "B")
    kw = dict(facecolor="#d9d9d9", edgecolor=BLUE, lw=3.2, zorder=4)
    blob(ov, 5.55, 6.15, 0.55, [(2, 0.10, 0.6), (3, 0.13, 2.2)], aspect=0.85, rot=0.2, **kw)        # reference
    blob(ov, 6.8, 4.9, 0.46, [(2, 0.20, 0.3), (3, 0.08, 1.0)], aspect=0.75, rot=-0.35, **kw)      # intermediate
    blob(ov, 7.9, 6.05, 0.47, [(2, 0.25, 1.9), (3, 0.10, 0.5)], aspect=0.70, rot=0.6, **kw)        # current
    for (x, y, s) in ((5.55, 6.15, r"$\mathbf{X}$"), (7.9, 6.0, r"$\mathbf{x}$")):
        ov.add_patch(Circle((x - 0.15, y + 0.1), 0.035, color=INK, zorder=6))   # the point beside its label
        ov.text(x, y - 0.02, s, ha="center", va="center", fontsize=FS + 1, zorder=6)
    arrow(ov, (6.15, 6.55), (7.35, 6.55), rad=-0.25, lw=2.6)
    arrow(ov, (5.45, 5.55), (6.28, 5.05), rad=0.35, lw=2.6)
    arrow(ov, (7.3, 5.05), (7.8, 5.6), rad=0.35, lw=2.6)
    ov.text(6.8, 6.92, r"$\mathbf{F}$", fontsize=FS + 4, ha="center")
    ov.text(5.55, 5.05, r"$\mathbf{F}_v$", fontsize=FS + 4, ha="center")
    ov.text(7.85, 5.05, r"$\mathbf{F}_e$", fontsize=FS + 4, ha="center")
    ov.text(8.0, 7.02, r"$\mathbf{F} = \mathbf{F}_e\,\mathbf{F}_v$", fontsize=FS + 2, ha="center")
    ov.text(5.0, 6.95, r"$(\mathcal{C}_0)$", fontsize=FS + 2, ha="center", math_fontfamily="stix")
    ov.text(5.25, 6.95, "Reference\nconfiguration", fontsize=13, ha="left", va="center")
    ov.text(8.45, 6.62, r"$(\mathcal{C}_t)$", fontsize=FS + 2, ha="left", math_fontfamily="stix")
    ov.text(8.45, 6.2, "Current\nconfiguration", fontsize=13, ha="left", va="center")
    ov.text(6.2, 4.3, r"$(\mathcal{C}_i)$", fontsize=FS + 2, ha="right", math_fontfamily="stix")
    ov.text(6.3, 4.3, "Intermediate (relaxed)\nconfiguration", fontsize=13, ha="left", va="center")


def panel_c(ov):
    letter(ov, 9.4, 7.25, "C")
    kw = dict(color=BLUE, lw=2.0)
    xl, xr, ys = 10.15, 12.3, (6.35, 5.45, 4.55)
    ov.plot([xl, xl], [ys[2], ys[0]], **kw)
    ov.plot([xr, xr], [ys[2], ys[0]], **kw)
    # wall (hatched) and the link to the branches
    ov.plot([9.75, 9.75], [5.1, 5.8], color=INK, lw=2.0)
    for yy in np.linspace(5.12, 5.78, 7):
        ov.plot([9.75, 9.62], [yy, yy - 0.10], color=INK, lw=1.0)
    ov.plot([9.75, xl], [5.45, 5.45], **kw)
    # A: spring; B, C: spring + dashpot
    ov.plot([xl, 10.6], [ys[0], ys[0]], **kw)
    spring(ov, 10.6, 11.85, ys[0], **kw)
    ov.plot([11.85, xr], [ys[0], ys[0]], **kw)
    ov.text(11.22, ys[0] + 0.25, r"$\psi^{(A)}(I_1)$", ha="center", va="bottom", fontsize=FS + 1)
    for y, br in ((ys[1], "B"), (ys[2], "C")):
        ov.plot([xl, 10.35], [y, y], **kw)
        spring(ov, 10.35, 11.25, y, **kw)
        ov.plot([11.25, 11.45], [y, y], **kw)
        dashpot(ov, 11.45, 12.0, y, **kw)
        ov.plot([12.0, xr], [y, y], **kw)
        ov.text(10.8, y + 0.22, rf"$\psi^{{({br})}}(I_{{1,e}}^{{({br})}})$", ha="center", va="bottom", fontsize=FS + 1)
        ov.text(11.78, y + 0.22, rf"$\dot{{\gamma}}^{{({br})}}$", ha="center", va="bottom", fontsize=FS + 1)
    arrow(ov, (xr, ys[1]), (12.7, ys[1]), lw=2.0, color=BLUE)
    ov.text(12.75, ys[1] + 0.05, r"$\mathbf{F}$", fontsize=FS + 4, ha="left", va="center")


def box(ov, x, y, w, h, title, edge, head_fill, title_color):
    ov.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", facecolor="white",
                                edgecolor=edge, lw=2.0, zorder=3))
    ov.add_patch(FancyBboxPatch((x, y + h - 0.27), w, 0.27, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=head_fill, edgecolor=edge, lw=2.0, zorder=3.1))
    ov.text(x + w / 2, y + h - 0.135, title, ha="center", va="center", fontsize=14, fontweight="bold",
            color=title_color, zorder=4)


def panel_d(fig, ov):
    letter(ov, 0.05, 3.85, "D")
    ov.text(2.2, 3.77, "Strain energy", ha="center", va="center", fontsize=FS_T, fontweight="bold")
    ov.text(2.2, 2.215, "Dissipative flow", ha="center", va="center", fontsize=FS_T, fontweight="bold")
    L, R, w, h = 0.25, 2.3, 1.98, 1.18
    box(ov, L, 2.42, w, h, "Arruda–Boyce", BLUE, FILL_B, BLUE_D)
    box(ov, R, 2.42, w, h, "NODE", EDGE_G, FILL_G, "#444444")
    box(ov, L, 0.82, w, h, "Power law", BLUE, FILL_B, BLUE_D)
    box(ov, R, 0.82, w, h, "Neural network", EDGE_G, FILL_G, "#444444")
    # Arruda-Boyce: psi(I1), three compositions; NN-learned parameters
    ax = ax_at(fig, L + 0.22, 2.53, 1.0, 0.72, top=True)
    I = np.linspace(3, 6, 50)
    for k, c in ((0.5, "#8FB0D6"), (1.0, "#3E6DB0"), (1.8, "#16346A")):
        ax.plot(I, k * (I - 3) + 0.08 * k * (I - 3) ** 2.2, color=c, lw=1.8)
    bare(ax, r"$I_1$", r"$\psi$", fs=13)
    nn_icon(ov, L + 1.4, 2.68, 0.42, 0.4, layers=(2, 3, 2), r=0.035, color=BLUE)
    # NODE: flow lines around a small network; I1 in, Z on top, d psi out
    wn, hn = w - 0.2, h - 0.33
    axn = ax_at(fig, R + 0.1, 2.46, wn, hn, top=True)
    xh = wn / hn                                    # half-width in data units (y: -1 to 1): equal scales
    a_f, b_f = 1.12, 0.98                           # the flow field: an ellipse around the network; I1, d psi outside
    yy, xx = np.mgrid[-1:1:70j, -xh:xh:130j]
    rr = np.sqrt(xx ** 2 + yy ** 2) + 1e-9
    # flow lines (a source at the network plus a uniform flow to the right), one colour per line: grey on the input
    # side; the lines that reach the output side (x >= 0.5 inside the field) in one of the three blues of the
    # Arruda-Boyce curves, by the angle at which they leave the network, from the network on (the output differs
    # between compositions). The stream function psi = 0.6 y + atan2(y, x) is constant along a line and equals that
    # angle; the bands +-0.43 keep the colour each line had with the former point-wise colouring (x >= 0.5 only).
    sp = axn.streamplot(xx, yy, xx / rr ** 2 + 0.6, yy / rr ** 2, color="#bdbdbd", linewidth=0.7, density=1.5,
                        arrowsize=0.45)
    field = Ellipse((0, 0), 2 * a_f, 2 * b_f, facecolor="none", edgecolor="none")
    axn.add_patch(field)
    sp.lines.set_clip_path(field)
    segs = sp.lines.get_segments()                  # one line per trajectory (single colour given)
    heads = [q for q in axn.patches if isinstance(q, FancyArrowPatch)]   # one arrow per trajectory, same order
    assert len(heads) == len(segs), (len(heads), len(segs))
    cols = []
    for seg in segs:
        x, y = seg[:, 0], seg[:, 1]
        seen = ((x / a_f) ** 2 + (y / b_f) ** 2 <= 1.0) & (np.hypot(x, y) > 0.45)
        if not np.any(seen & (x >= 0.5)):
            cols.append("#bdbdbd")
            continue
        psi0 = np.median(0.6 * y + np.arctan2(y, x))
        cols.append("#8FB0D6" if psi0 < -0.43 else ("#16346A" if psi0 > 0.43 else "#3E6DB0"))
    sp.lines.set_color(cols)
    for pa, c in zip(heads, cols):
        (x0, y0), (x1, y1) = pa._posA_posB if pa._posA_posB is not None else ((0, 0), (0, 0))
        xm, ym_ = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if (xm / a_f) ** 2 + (ym_ / b_f) ** 2 > 0.85:
            pa.remove()
        else:
            pa.set_color(c)
            pa.set_clip_path(field)
    axn.add_patch(Circle((0, 0), 0.45, facecolor="white", edgecolor=EDGE_G, lw=1.2, zorder=5))
    axn.set_xlim(-xh, xh)
    axn.set_ylim(-1, 1)
    axn.axis("off")
    # the small network inside the circle, and the inputs I1, Z and the output d psi, all in this axes (above the
    # stream lines)
    nn_icon(axn, -0.33, -0.27, 0.66, 0.54, layers=(1, 3, 3, 1), r=0.05, color=EDGE_G, lw=0.8, z=6)
    arr = dict(arrowstyle="-|>", color=INK, lw=1.2, mutation_scale=10)
    axn.annotate("", xy=(-0.47, 0.0), xytext=(-xh + 0.6, 0.0), arrowprops=arr, zorder=7)    # starts outside the field
    axn.annotate("", xy=(0.0, 0.47), xytext=(0.0, 0.95), arrowprops=arr, zorder=7)
    axn.annotate("", xy=(a_f + 0.27, 0.0), xytext=(0.47, 0.0), arrowprops=arr, zorder=7)   # ends outside the field
    lab = dict(fontsize=14, va="center", zorder=8, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    axn.text(-xh + 0.06, 0.0, r"$I_1$", ha="left", **lab)
    axn.text(0.14, 0.72, r"$Z$", ha="left", **lab)
    axn.text(xh - 0.02, 0.0, r"$\dfrac{\partial\psi}{\partial I_1}$", ha="right", va="center", fontsize=13, zorder=8)
    # power law: log gamma-dot against log tau_eff (a straight line), NN-learned parameters
    axp = ax_at(fig, L + 0.22, 0.93, 0.9, 0.72, top=True)
    t = np.linspace(0.1, 0.9, 5)
    axp.plot([0.05, 0.95], [0.08, 0.9], color=BLUE, lw=1.8)
    axp.plot(t, 0.08 + (t - 0.05) * 0.82 / 0.9, "o", mfc="white", mec=BLUE, ms=5)
    axp.set_xlim(0, 1)
    axp.set_ylim(0, 1)
    bare(axp, r"$\log\tau_{\mathrm{eff}}$", r"$\log\dot{\gamma}$", fs=12.5)
    nn_icon(ov, L + 1.4, 1.08, 0.42, 0.4, layers=(2, 3, 2), r=0.035, color=BLUE)
    # neural network flow law: tau_eff, Z -> gamma-dot
    pts = nn_icon(ov, R + 0.62, 0.97, 0.95, 0.66, layers=(3, 4, 4, 1), r=0.05, color=EDGE_G)
    for p_in, s_in in zip(pts[0], (r"$Z$", r"$I_{1,v}$", r"$\tau_{\mathrm{eff}}$")):     # bottom to top
        ov.text(p_in[0] - 0.09, p_in[1], s_in, ha="right", va="center", fontsize=13, zorder=8)
    ov.text(pts[-1][0][0] + 0.1, pts[-1][0][1], r"$\dot{\gamma}$", ha="left", va="center", fontsize=13, zorder=8)
    # the two families
    for x, txt, fc in ((L, "Closed form with\nNN-learned parameters", FILL_B), (R, "Fully data-driven", FILL_G)):
        ov.add_patch(FancyBboxPatch((x, 0.1), w, 0.55, boxstyle="round,pad=0,rounding_size=0.12", facecolor=fc,
                                    edgecolor="none", zorder=3))
        ov.text(x + w / 2, 0.375, txt, ha="center", va="center", fontsize=13.5, zorder=4)


def panel_e(fig, ov):
    letter(ov, 4.55, 3.85, "E")
    ov.text(8.75, 3.77, "Multi-material constitutive modeling", ha="center", va="center", fontsize=FS_T,
            fontweight="bold")
    # Vero fraction arrow (light to dark)
    grad(ov, Polygon([(4.88, 3.35), (5.08, 3.35), (5.08, 0.62), (5.18, 0.62), (4.98, 0.30), (4.78, 0.62),
                      (4.88, 0.62)]), ["#16346A", "#8FB0D6", "#e9eff8"][::1], horizontal=False, z=3)
    ov.text(4.72, 1.85, "Vero fraction", rotation=90, ha="center", va="center", fontsize=14)
    y0s = (2.42, 1.38, 0.34)
    for (key, (stem, col, vero)), y0 in zip(MAT.items(), y0s):
        ax = ax_at(fig, 5.45, y0, 1.5, 0.82)
        top = 0.0
        for r, f in zip(RATES, RATE_SHADE):
            (lL, PL), (lU, PU) = loop(stem, r)
            ax.plot(lL, PL, color=shade(col, f), lw=1.4)
            ax.plot(lU, PU, color=shade(col, f), lw=1.4)
            top = max(top, np.nanmax(PL))
        ax.set_xlim(1.0, 0.32)
        ax.set_ylim(0, 1.08 * top)
        bare(ax, r"$\lambda$", r"$|P_{11}|$", fs=13)
        # the peak of the fastest rate (0.5 /s): a dot, a short dotted line and its value (x in axes fraction)
        (lL, PL), _ = loop(stem, RATES[-1])
        k = int(np.nanargmax(PL))
        xp, pp = (1.0 - lL[k]) / (1.0 - 0.32), PL[k]
        tr = ax.get_yaxis_transform()
        ax.plot([0.83, xp - 0.03], [pp, pp], transform=tr, ls=(0, (1.2, 1.6)), color="#8a8a8a", lw=1.0, zorder=4)
        ax.plot([xp], [pp], "o", transform=tr, ms=5.5, mfc=shade(col, RATE_SHADE[-1]), mec="white", mew=0.9,
                zorder=5, clip_on=False)
        ax.text(0.81, pp, f"{pp:.1f} MPa" if pp < 10 else f"{pp:.0f} MPa", transform=tr, ha="right", va="center",
                fontsize=11.5, color="#444444")
        ov.text(7.1, y0 + 0.55, key, color=col, fontsize=14, fontweight="bold", ha="left", va="center")
        ov.text(7.1, y0 + 0.3, f"{vero:g} % Vero", color=col, fontsize=12.5, ha="left", va="center")
        # dashed link to the model
        ov.plot([8.1, 8.24], [y0 + 0.41, y0 + 0.41], ls=(0, (3, 2)), color=col, lw=2.0)
    ov.plot([8.24, 8.24], [y0s[2] + 0.41, y0s[0] + 0.41], ls=(0, (3, 2)), color=INK, lw=1.6)
    ym = 1.85
    arrow(ov, (8.24, ym), (8.46, ym), lw=2.0, ls="-", head=14)
    # the model box: a frame graded through the colours of the compositions, light (A30) at the top to dark (A95) at
    # the bottom as the Vero-fraction arrow, around a white field: one model that spans the compositions
    bx, by, bw, bh, t = 8.47, ym - 0.38, 2.15, 0.76, 0.055
    grad(ov, FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.09"),
         ["#16346A", "#3E6DB0", "#9BB3D1", "#CBD5E2"], horizontal=False, z=4)   # dark navy to pale blue-grey
    ov.add_patch(FancyBboxPatch((bx + t, by + t), bw - 2 * t, bh - 2 * t,
                                boxstyle=f"round,pad=0,rounding_size={0.09 - t}", facecolor="white",
                                edgecolor="none", zorder=4.2))
    ov.text(9.545, ym, "One constitutive\nmodel shared across\ncompositions", ha="center", va="center", fontsize=14,
            fontweight="bold", zorder=5)
    ov.text(9.545, ym + 0.73, "Many materials\n(A30, A50, A70, A85, A95)", ha="center", va="center",
            fontsize=13, style="italic")
    ov.text(9.545, ym - 0.73, "Many strain rates\n(0.001, 0.01, 0.1, 0.5 s$^{\\mathregular{-1}}$)", ha="center", va="center",
            fontsize=13, style="italic")
    # one model, two uses: a fork from the model box (dashed, as the links on the left)
    y_new, y_part, xf = 2.76, 0.66, 10.78
    ov.plot([10.62, xf], [ym, ym], color=INK, lw=1.8, ls=(0, (3, 2)))
    ov.plot([xf, xf], [y_part, y_new], color=INK, lw=1.8, ls=(0, (3, 2)))
    arrow(ov, (xf, y_new), (10.94, y_new), lw=1.8, ls=(0, (3, 2)), head=13)
    arrow(ov, (xf, y_part), (11.46, y_part), lw=1.8, ls=(0, (3, 2)), head=13)
    # (i) a new material and new rates: A60 (not used in training) predicted at two rates that were not tested
    ov.text(11.95, 3.62, "A new material\nand new rates", ha="center", va="center", fontsize=13, style="italic")
    ov.add_patch(FancyBboxPatch((10.95, 2.12), 2.02, 1.28, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor="none", edgecolor="#777777", lw=1.5, ls=(0, (4, 3)), zorder=3))
    ax = ax_at(fig, 11.12, 2.22, 1.5, 0.82)
    d = np.load(HERE / "a60_predictions.npz")
    rates = sorted(float(k[4:]) for k in d.files if k.startswith("lam_"))
    styles = (dict(ls=(0, (3, 1.6)), color=shade(A60_C, 0.65)),                 # slow: dashed, light
              dict(ls=(0, (3.2, 1.2, 1.0, 1.2)), color=A60_C))                     # fast: dash-dot, full colour
    for r, st in zip(rates, styles):
        ax.plot(d[f"lam_{r}"], d[f"P_{r}"], lw=1.7, label=rf"{r:g} s$^{{\mathregular{{-1}}}}$", **st)
    ax.set_xlim(1.0, 0.32)
    ax.set_ylim(0, None)
    bare(ax, r"$\lambda$", r"$|P_{11}|$", fs=13)
    ax.text(0.5, 0.76, "A60", transform=ax.transAxes, color=A60_C, fontsize=13, fontweight="bold", ha="center",
            va="center")
    ax.text(0.5, 0.5, "prediction", transform=ax.transAxes, color=A60_C, fontsize=12.5, ha="center", va="center")
    ax.legend(loc="lower center", bbox_to_anchor=(0.553, 1.03), ncol=2, frameon=False, fontsize=11,
              handlelength=1.8, handletextpad=0.3, columnspacing=0.6, borderaxespad=0.0)   # one row, above the plot
    # (ii) a multi-material part: the crown disk, A60 crown in an A30 disk, both described by the same model
    ov.text(11.95, 1.8, "One model for\nboth materials", ha="center", va="center", fontsize=13, style="italic")
    if not (HERE / "crown_disk.png").exists():                  # the drawing is optional (docstring)
        print("crown_disk.png not found: Figure 1 is drawn without the crown-disk drawing of panel E")
        return
    img = plt.imread(HERE / "crown_disk.png")
    h_img = 1.45
    w_img = h_img * img.shape[1] / img.shape[0]
    axd = ax_at(fig, 11.26, 0.06, w_img, h_img)                 # centred under its subtitle, labels to the right
    axd.imshow(img)
    axd.axis("off")
    for (yl, name, sub, col, tip) in ((0.93, "A60", "crown", A60_C, (12.05, 0.81)),
                                     (0.42, "A30", "disk", MAT["A30"][1], (12.155, 0.54))):
        ov.text(12.5, yl + 0.1, name, color=col, fontsize=13, fontweight="bold", ha="left", va="center")
        ov.text(12.5, yl - 0.1, sub, color=col, fontsize=12.5, ha="left", va="center")
        ov.plot([12.46, tip[0]], [yl, tip[1]], color="#777777", lw=0.9, zorder=6)
        ov.add_patch(Circle(tip, 0.025, color="#555555", zorder=6))


def main():
    fig = plt.figure(figsize=(W, H))
    ov = fig.add_axes([0, 0, 1, 1])
    ov.set_xlim(0, W)
    ov.set_ylim(0, H)
    ov.axis("off")
    ov.set_zorder(5)
    panel_a(fig, ov)
    panel_b(ov)
    panel_c(ov)
    panel_d(fig, ov)
    panel_e(fig, ov)
    ov.set_xlim(0, W)
    ov.set_ylim(0, H)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"Figure1_digital.{ext}", facecolor="white")
    print(HERE / "Figure1_digital.png")


if __name__ == "__main__":
    main()
