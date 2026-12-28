"""Panel A of Supplementary Fig. S-D1: schematic of one epoch of full-batch and of curve-sequential training.

A computed toy, not hand-placed: four curve losses on a plane,
    L_c(theta) = 1/2 a (theta - m_c)^T A (theta - m_c),   c = 1..4,
share one curvature A and differ in their minima m_c; the contours are their mean (the mean loss), '+' its minimum.
The grey arrows are the steps -eta grad L_c of the four curves at the start of the epoch; they point in partly
conflicting directions, so their average is shorter than a single one.
  Full-batch:       one update, the average of the four:              -eta mean_c grad L_c(start).
  Curve-sequential: four updates (grey); update k is curve k's gradient taken where update k-1 ended. The black
                    arrow is their net change over the epoch, from the start to the end point.
Both use the same four gradient evaluations and the same eta (in training: 20 curves per epoch, so 1 versus 20
updates). Plain gradient steps: the training uses Adam with the global gradient norm clipped at 1, which rescales
every update but not their number. The visiting order 1-2-3-4 gives a path that does not cross itself (in training
the order is random in every epoch). The start is not labelled theta(0): at the measured theta(0) the curve gradients
cancel little (||sum g_c|| / sum ||g_c|| = 0.94); cancellation of this size appears later in full-batch training.
No panel letter: it is added when the figure is assembled.

usage (from the project root): py -3.13 -B visco/nn_flow/fig_sd1_A_schematic.py
output: paper_figures/FigSD1_A_schematic.pdf and .png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

OUT = Path(__file__).resolve().parents[2] / "paper_figures" / "FigSD1_A_schematic"
plt.rcParams.update({"font.family": "Arial", "font.size": 16, "pdf.fonttype": 42})

INK = "black"          # the updates and the points they reach
PULL = "#A0A0A0"       # the four curve gradients at the start
PULL_TXT = "#555555"   # their numbers
CONT = "#CFCFCF"       # contours of the mean loss
NOTE = "#555555"       # its minimum
WHITE_BOX = dict(boxstyle="square,pad=0.06", fc="white", ec="none")   # keeps contour lines off the text
FS, FS_TITLE = 16, 17.5


def rot(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


# ---- toy geometry ---------------------------------------------------------------------------------------------
deg = np.pi / 180.0
rel = np.array([68.0, -32.0, 28.0, -92.0]) * deg     # curves 1-4 at the start, numbered in the order of the pass
length = np.array([0.95, 1.00, 1.05, 0.90])
P = length[:, None] * np.c_[np.cos(rel), np.sin(rel)]
P = P @ rot(-np.arctan2(P.mean(0)[1], P.mean(0)[0])).T   # their average points along +x, at the minimum
KAPPA, A_SCALE, ETA = 0.75, 0.30, 1.0
A = np.diag([KAPPA, 1.0])                               # slightly shallower along the way to the minimum
start = np.zeros(2)
m = start + (np.linalg.inv(A) @ P.T).T / A_SCALE         # per-curve minima, chosen so that -grad L_c(start) = P_c
mbar = m.mean(0)                                         # minimum of the mean loss


def pull(c, th):
    """-grad L_c at th."""
    return A_SCALE * A @ (m[c] - th)


fb_end = start + ETA * np.mean([pull(c, start) for c in range(4)], axis=0)
seq = [start.copy()]
for c in range(4):
    seq.append(seq[-1] + ETA * pull(c, seq[-1]))
seq = np.array(seq)
print("distance to the minimum: start %.2f, full-batch %.2f, curve-sequential %.2f" % (
    np.linalg.norm(mbar - start), np.linalg.norm(mbar - fb_end), np.linalg.norm(mbar - seq[-1])))

# ---- drawing (inches) -----------------------------------------------------------------------------------------
XL, YL = (-0.95, 3.12), (-1.40, 1.36)
W = 6.4                                      # shown at half size in Fig. S-D1 (16 pt prints at 8 pt)
AX_W = 3.02
AX_H = AX_W * (YL[1] - YL[0]) / (XL[1] - XL[0])
BOT, TOP = 1.38, 0.50                        # below: the two-line takeaways and the footer; above: the titles
H = BOT + AX_H + TOP
fig = plt.figure(figsize=(W, H))
lefts = (0.08, W - 0.08 - AX_W)
axes = [fig.add_axes([lf / W, BOT / H, AX_W / W, AX_H / H]) for lf in lefts]

gx, gy = np.meshgrid(np.linspace(*XL, 500), np.linspace(*YL, 500))
d = np.stack([gx - mbar[0], gy - mbar[1]], axis=-1)
q = np.einsum("...i,ij,...j->...", d, A, d)
levels = KAPPA * np.array([0.40, 0.84, 1.30, 1.78, 2.28, 2.80, 3.34]) ** 2   # half-widths along x


def arrow(ax, p0, p1, color, lw, ms, sa=0.0, sb=0.0, z=3):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=sa, shrinkB=sb, joinstyle="miter", capstyle="butt", zorder=z))


for ax in axes:
    ax.contour(gx, gy, q, levels=levels, colors=CONT, linewidths=1.1, zorder=0)
    ax.plot(*mbar, marker="+", ms=15, mew=2.2, color=NOTE, zorder=2)
    ax.text(mbar[0], mbar[1] - 0.33, "minimum", ha="center", va="top", fontsize=FS, color=NOTE, bbox=WHITE_BOX,
            zorder=2)
    ax.plot(*start, "o", ms=10, color=INK, zorder=5)
    ax.text(start[0] - 0.14, start[1] + 0.01, "start", ha="right", va="center", fontsize=FS, bbox=WHITE_BOX,
            zorder=4)
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    ax.axis("off")

# full-batch: the four curve gradients at the start, their average, one update
ax = axes[0]
for c in range(4):
    tip = start + ETA * P[c]
    arrow(ax, start, tip, PULL, 2.0, 15, sa=5)
    u = P[c] / np.linalg.norm(P[c])
    ax.text(*(tip + 0.20 * u), str(c + 1), ha="center", va="center", fontsize=FS, color=PULL_TXT, bbox=WHITE_BOX)
arrow(ax, start, fb_end, INK, 3.2, 20, sa=5, sb=6.5, z=4)
ax.plot(*fb_end, "o", ms=11, mfc="white", mec=INK, mew=2.2, zorder=5)
ax.text(fb_end[0] + 0.24, fb_end[1], "after\n1 epoch", ha="left", va="center", fontsize=FS, linespacing=1.0,
        bbox=WHITE_BOX, zorder=4)

# curve-sequential: four updates (grey, as the curve gradients of the full-batch sketch), each along one curve's
# gradient at the point the previous update reached; black: the net change over the epoch, from start to end
ax = axes[1]
NUM_OFF = [(-0.20, 0.02), (0.13, 0.17), (-0.19, 0.11), (0.19, 0.0)]   # update numbers, beside each update
for k in range(4):
    arrow(ax, seq[k], seq[k + 1], PULL, 2.0, 15, sa=5.0 if k == 0 else 1.5, sb=1.5, z=3)
    mid = 0.5 * (seq[k] + seq[k + 1])
    ax.text(mid[0] + NUM_OFF[k][0], mid[1] + NUM_OFF[k][1], str(k + 1), ha="center", va="center", fontsize=FS,
            color=PULL_TXT, bbox=WHITE_BOX)
arrow(ax, seq[0], seq[-1], INK, 3.2, 20, sa=5, sb=6.5, z=4)
ax.plot(*seq[-1], "s", ms=10, color=INK, zorder=5)
ax.text(seq[-1][0] + 0.12, seq[-1][1] - 0.22, "after 1 epoch", ha="right", va="top", fontsize=FS,
        bbox=WHITE_BOX, zorder=4)

# titles, takeaways, footer
for lf, title, take in ((lefts[0], "Full-batch", "4 curve gradients\naveraged → 1 update"),
                        (lefts[1], "Curve-sequential", "4 curve gradients\none by one → 4 updates")):
    xc = (lf + AX_W / 2) / W
    fig.text(xc, (BOT + AX_H + 0.14) / H, title, ha="center", va="bottom", fontsize=FS_TITLE, fontweight="bold")
    fig.text(xc, (BOT - 0.04) / H, take, ha="center", va="top", fontsize=FS, linespacing=1.15)
fig.text(0.5, 0.04 / H, "Note: Training uses 20 curves per epoch:\n1 update (full-batch) or 20 updates "
         "(curve-sequential)", ha="center", va="bottom", fontsize=15, color="#444444", linespacing=1.15)

OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
fig.savefig(OUT.with_suffix(".png"), dpi=200, facecolor="white")
print(OUT.with_suffix(".pdf"), "(%.2f x %.2f in)" % (W, H))
