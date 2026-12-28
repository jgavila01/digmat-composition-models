"""Supplementary figure: the tests in the invariant plane and the free energy of the NODE springs (25 Nov 2026).

One figure for the supplementary material (Fig. S13; 25 Nov 2026: the energy-convexity figure merged with the
invariant paths as its first row, with one legend box and the trained range of I1 made visible). It merges
    figures/uniaxial/invariant_paths.png    (fig_newdata.fig_invariants)   -> row 1
    figures/analysis/energy_convexity.png   (convexity_springs.figure)     -> rows 2 and 3
Both scripts and both PNGs are only read; nothing is retrained or refitted (the NODE checkpoints are evaluated).

Columns A30, A70, A95; square panels of equal width (fig_newdata.PANEL); conventions of paper_style.py.
  Row 1 (A-C), invariant paths: the three tests in the (I1, I2) plane of the TOTAL stretch, lam = (lam1, lam1^-1/2,
      lam1^-1/2) in uniaxial compression and tension, (lam1, 1, 1/lam1) in plane strain (there I1 = I2), each drawn
      from the undeformed state (3, 3) to its largest stretch over rates / orientations (fig_newdata.test_stretches);
      dot = that largest stretch. Grey: the attainable region of an incompressible solid (between uniaxial tension
      and uniaxial compression).
  Rows 2, 3 (D-I): the NODE spring of branch B (slow) and of branch C (fast): free energy psi(I1e) [MJ m^-3 = MPa],
      log colour scale, half-decade bands (convexity_springs.FIG_LEVELS, values capped to it), on the plane of the
      spring's principal ELASTIC stretches (lam1e, lam2e), lam3e = 1/(lam1e lam2e). Thick lines: the spring's elastic
      path in every run (compression at the four training rates 0.001-0.5 /s; plane strain 0.01 and 0.001 /s; tension
      0.01 /s at 0/45/90 deg), re-run with convexity_springs.run_path (the settings of predict_newdata: lam_v bound on
      in compression and plane strain, off in tension). Dashed: the test directions of the total stretch (uniaxial
      lam2 = lam1^-1/2; plane strain lam2 = 1).
  Training range: I1 (row 1) or I1e of that spring (rows 2, 3) up to its largest value on our four compression
      training curves (output samples, as convexity_springs.main; results/convexity.csv, I1e_train_max; row 1 equals
      that file's branch-A value). Its edge: a thin black line in every panel. Rows 2, 3: ONE
      colour map inside and outside (no veil); outside, the energy levels as fine dashed lines (dark, light halo).
      Row 1: the double arrow "training range of I1" marks the range.
  Polyconvexity: convexity_springs.scan_spring, W' = dpsi/dI1e > 0 and W'' >= 0 on I1e - 3 in [0, 1e4]; stated once,
      "(polyconvex)" after the energy units in the key (no tag in the panels, no footnote).
  Layout: row labels only (Invariant paths, NODE spring B, NODE spring C), one letter per row
      (A, B, C), bold material titles, compression (training) in the main figure's green.
  Key (one box, two groups on four aligned rows): "Tests" = the three test colours with their strain rates and the
      dashed test direction; "Energy psi [MJ m^-3] (polyconvex)" = its scale (one strip), the dashed levels drawn
      outside the training range, and an oval for the edge of the training range. The rows are measured on the
      rendered legend, so the figure is created at the PNG's 300 dpi.

26 Nov 2026: rows 2 and 3 by ROLE (slow / fast branch) instead of by branch name, so that the figure also serves a
NODE model whose slow branch is not B in every composition (in a retraining that the paper does not use, the slow
branch was B in A30 and C in A70 and A95, and the fixed windows of B and C left A70/A95's training edge outside its
window). Slow = the branch with the larger
I1e on the training curves; a tag "branch B" / "branch C" in each panel; row labels "NODE spring, slow branch" /
"NODE spring, fast branch". With the paper's model (B slow everywhere) the figure is the same as before but the tags.
The caption states the roles and the outcome of the inside-the-training-range and polyconvexity checks.

28 Nov 2026: the fast-branch row zoomed to 0.953-1.051 on both axes, so that its energy levels run to the frame
and no area lies beyond the outermost drawn level; thicker level lines and training edge, opaque branch tag, in that row
only (FAST_WINDOW).

No stress is plotted: one version only (no true-stress copy); --measure is accepted for a uniform interface and has no
effect.

Writes: figures/sm/invariants_energy.png and figures/sm/invariants_energy_caption.txt
Run (about 30 s with 8 workers):
    py -3.13 -B fig_sm_invariants_energy.py [--workers 8] [--cache FILE.npz] [--out DIR] [--measure ...]
    --cache: keep the re-run paths in an npz outside the project (read if it exists); --out: write the PNG and
    caption to DIR instead of figures/sm (previews).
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
import math  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse, Rectangle  # noqa: E402

import paper_style as PS  # noqa: E402  (conventions; imports fig_newdata as PS.FN)
import convexity_springs as CS  # noqa: E402  (springs, paths, scan; read only)
import ls_newdata as nd  # noqa: E402

FN, plt = PS.FN, PS.plt
NAME = "invariants_energy"
MATS = tuple(FN.MATERIALS)                # A30 Black, A70 Black, A95 Grey (= convexity_springs.MATS)
CONVEXITY_CSV = Path(HERE) / "results" / "convexity.csv"

# ---- geometry [in] ---------------------------------------------------------------------------------------------------
PANEL = FN.PANEL                          # side of every axes box, as in every figure of the series
LEFT, RIGHT, TOP, WGAP, HGAP = 1.05, 0.20, 0.42, 0.26, 0.70
XLAB_H = 0.62                             # below the last row: its tick labels and x label
KEY_H, FOOT_H = 1.36, 0.12                # legend box; margin under it (no footnote)
KEY_PAD, KEY_LABSP = 0.15, 0.42           # key: top padding [in]; legend label spacing [em]
KEY_GAP, KEY_CBW, KEY_WORD_GAP = 0.55, 1.75, 0.12   # key [in]: between the two groups; strip length; strip to word
KEY_WORDS = ("outside the training range", "edge of the training range")   # key rows 3 and 4 (row 2: the scale)
KEY_OVAL = (0.62, 0.20)                   # key, row 4: the oval that stands for the edge of the training range [in]
X_ROW_BOLD = 0.27                         # row labels (rotated, bold), centre x

# ---- style -----------------------------------------------------------------------------------------------------------
GREEN = FN.MODEL_RATE_COLOR[0.01]         # compression (training): the main figure's compression green
TEST_COLOR = {"uniaxial_compression": GREEN, "plane_strain": PS.PS_COLOR, "tension": PS.T_COLOR}
TEST_KEY = {"uniaxial_compression": r"compression (training), 0.001–0.5 s$^{\mathregular{-1}}$",      # legend: test, rates
            "plane_strain": r"plane strain, 0.01 and 0.001 s$^{\mathregular{-1}}$",
            "tension": r"tension 0°, 45°, 90°, 0.01 s$^{\mathregular{-1}}$"}
LW_PATH, LW_HALO = 2.3, 1.8               # thick test paths (energy rows: white halo under them)
LW_EDGE, EDGE_COLOR = 1.2, PS.DARK        # edge of the training range
# outside the training range: ONE colour map everywhere, no veil (25 Nov 2026); the energy levels are drawn
# there as fine dashed lines, dark with a light halo so that they read on light and dark bands alike
ISO_COLOR, LW_ISO, LS_ISO = "#1F3B5C", 0.6, (0, (1.6, 1.4))
ISO_HALO = pe.withStroke(linewidth=1.7, foreground="white", alpha=0.75)
# 26 Nov 2026, later: the colour bands only INSIDE the training range; outside it, no fill and the energy
# levels as continuous lines in the colours of the scale (no dashes); in the key, small vertical lines in the same
# colours under the colour bar (one scale for both), the row "outside the training range" removed, the word for the
# edge of the training range under its oval, the box only as wide as its content and centred in the figure; the y
# labels next to their axes (they read as a second line of the row titles)
FILL_INSIDE_ONLY = True
LW_LEVEL = 1.0                            # energy levels outside the training range [pt]
KEY_TICK_LEN, KEY_TICK_LW = 0.07, 1.5     # key: the small vertical lines under the colour bar [in, pt]
KEY_OVAL_V2 = (0.56, 0.16)                # key v2: the oval [in]
KEY_SIDE_PAD = 0.22                       # key: padding left and right of the content [in]
DIR_LW, DIR_LS = 0.9, (0, (3.0, 2.2))     # test directions
REGION_GREY = "#E2E2E2"                   # attainable region (row 1), a little darker than FN.FILL (legible in print)
FS_TEXT, FS_TICK, FS_LEGEND = FN.FS_TEXT, FN.FS_TICK, FN.FS_LEGEND
# the energy colour map of convexity_springs.figure (a local there): light = low energy
CMAP = LinearSegmentedColormap.from_list(
    "energy", ["#F3F7FB", "#D6E5F2", "#B3CFE7", "#88B3D9", "#5E95C8", "#3C77B2", "#275C97", "#18437A", "#0D2D59"])
LEVELS = np.arange(CS.FIG_LEVELS[0], CS.FIG_LEVELS[1] + 1e-9, 0.5)   # log10 psi [MJ m^-3], half-decade bands
N_GRID = 601                              # energy map: N_GRID x N_GRID points per panel (as convexity_springs)

# row 1 axes (fig_newdata.fig_invariants)
INV_X, INV_Y = (3.0, 7.0), (3.0, 12.5)
INV_XT, INV_YT = (3, 4, 5, 6, 7), (3, 6, 9, 12)
# row labels (no sub-labels); rows 2, 3 take window and ticks from convexity_springs.FIG_ROWS
# 26 Nov 2026: rows by ROLE, not by branch name. In the NODE model of a retraining that the paper does not use, the
# two nonequilibrium branches swapped roles with composition: the slow branch (large elastic stretches, most of the
# stored energy) was B in A30 and C in A70 and A95, so the fixed windows of FIG_ROWS (B 0.2-2.4, C 0.95-1.05; the paper
# model: B slow everywhere) left the training edge of A70/A95's C outside its window. Row 2:
# the slow spring of each material (FIG_ROWS[0]'s window), row 3: the fast one (FIG_ROWS[1]'s); slow = the branch with
# the larger I1e on the training curves; a tag in each panel names the branch.
ROW_TEXT = ["Invariant paths", "NODE spring, slow branch", "NODE spring, fast branch"]
ROLES = ("slow", "fast")                  # rows 2, 3
# window of the fast row: FIG_ROWS[1]'s 0.95-1.05 held the paper model's C, but that retraining's A30 fast spring (C)
# reaches I1e - 3 = 0.0225 in training (uniaxial lam_e 0.92-1.09), so its edge fell outside that window; 0.88-1.12
# shows the three edges whole (26 Nov 2026). None: FIG_ROWS[1]'s window.
# 28 Nov 2026: with the published model the energy levels of the fast
# springs closed well inside 0.88-1.12 and left white corners. Both axes zoomed to 0.953-1.051: the largest common
# square inside the outermost drawn level (psi = 10^1.5 MJ m^-3) of the three springs (alone: A30 0.9525-1.0516, A70
# 0.9519-1.0523, A95 0.9469-1.0582), so the level lines run to the frame and no area lies beyond them; it still holds
# every elastic path and the whole training edge (widest: A95, lam_e 0.9615-1.0395). Thicker lines in this row only
# (lw_*; row B keeps LW_LEVEL, LW_EDGE): the energy levels 1.0 -> 1.6 pt, the edge of the training range 1.2 -> 1.6 pt.
# The level lines now pass behind the branch tag: its box opaque in this row (tag_alpha; row B keeps TAG_KW's 0.85).
FAST_WINDOW = dict(lim=(0.953, 1.051), ticks=(0.96, 1.0, 1.04), tfmt="{:.2f}", lw_level=1.6, lw_edge=1.6,
                   tag_alpha=1.0)
TAG_KW = dict(ha="right", va="top", fontsize=FN.FS_TICK, color=PS.DARK, zorder=9,
              bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85))


def branch_roles(train_max):
    """{(material, 'slow'|'fast'): branch}: slow = the branch with the larger I1e on the training curves."""
    out = {}
    for m in MATS:
        slow = max("BC", key=lambda br: train_max[(m, br)])
        out[(m, "slow")], out[(m, "fast")] = slow, ("C" if slow == "B" else "B")
    return out


# ======================================================================================================================
# inputs
# ======================================================================================================================
def run_paths(workers, cache=None):
    """Elastic stretches of the NODE springs B and C along every test run, {(material, k): dict(B, C, P11)}, k the
    index in convexity_springs.path_list() (compression 0.001/0.01/0.1/0.5 /s, plane strain 0.01/0.001 /s, tension
    0/45/90 deg). convexity_springs.run_path re-runs each test exactly as predict_newdata; with `cache` the result is
    kept in / read from an npz (outside the project)."""
    plist = CS.path_list()
    key = lambda m, k, f: f"{nd.SHORT[m]}_{k}_{f}"   # noqa: E731
    if cache and Path(cache).exists():
        d = np.load(cache)
        return {(m, k): {f: d[key(m, k, f)] for f in ("B", "C", "P11")} for m in MATS for k in range(len(plist))}
    jobs = [("NODE", m, k) for m in MATS for k in range(len(plist))]
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(CS.run_path, jobs):
            out[(r["material"], r["k"])] = dict(B=r["stretch"]["B"], C=r["stretch"]["C"], P11=r["P11"])
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **{key(m, k, f): v[f] for (m, k), v in out.items() for f in ("B", "C", "P11")})
    return out


def training_max(paths):
    """Largest I1e of each NODE spring on the four compression training curves (output samples), as
    convexity_springs.main: {(material, branch): I1e}."""
    plist = CS.path_list()
    return {(m, br): max(float(np.max(np.sum(paths[(m, k)][br] ** 2, axis=1)))
                         for k, p in enumerate(plist) if p["set"] == "training")
            for m in MATS for br in "BC"}


def checks(paths, train_max, i1_train):
    """The numbers this figure rests on, against the stored results (printed and returned as text lines)."""
    lines = []
    plist = CS.path_list()
    cs_paths = {("NODE", m, k): dict(p, P11=paths[(m, k)]["P11"]) for m in MATS for k, p in enumerate(plist)}
    worst, n = CS.check_npz(cs_paths)
    lines.append(f"P11 of the re-run NODE paths against results/newdata_predictions.npz ({n} runs stored there): max "
                 f"|difference| {max(worst.values()):.1e} MPa")
    df = pd.read_csv(CONVEXITY_CSV, comment="#")
    sp = df[(df["model"] == "NODE") & (df["path"] == "spring")].set_index(["material", "branch"])
    dev = max(abs(train_max[(m, br)] / float(sp.loc[(m, br), "I1e_train_max"]) - 1.0) for m in MATS for br in "BC")
    dev_a = max(abs(i1_train[m] / float(sp.loc[(m, "A"), "I1e_train_max"]) - 1.0) for m in MATS)
    lines.append(f"training range of the NODE springs B, C (max I1e on the four compression training curves) against "
                 f"results/convexity.csv I1e_train_max: max relative difference {dev:.1e}; row 1 (I1 of the total "
                 f"stretch, fig_newdata.test_stretches) against that file's branch-A value: {dev_a:.1e}")
    for m in MATS:
        parts = []
        for br in "BC":
            tr = train_max[(m, br)] - 3.0
            ho = max(float(np.max(np.sum(paths[(m, k)][br] ** 2, axis=1))) for k, p in enumerate(plist)
                     if p["set"] == "held_out") - 3.0
            parts.append(f"{br}: training I1e - 3 = {tr:.4g}, held-out max {ho:.4g} ({ho / tr:.3f} of it)")
        lines.append(f"{nd.SHORT[m]}: row-1 training I1 = {i1_train[m]:.4f}; " + "; ".join(parts))
    return lines


# ======================================================================================================================
# panels
# ======================================================================================================================
def region_path(cs):
    """The single filled region of a one-band contourf, as a Path in data coordinates."""
    paths = cs.get_paths()
    if len(paths) != 1:
        raise ValueError(f"expected one filled region, got {len(paths)}")
    return paths[0]


def invariant_panel(ax, mat, stretches, first):
    """Row 1: the tests in the (I1, I2) plane, the attainable region, the training range of I1 (fig_newdata.F3)."""
    lam_uc, lam_ps, lam_t = stretches
    i1_train = float(FN.inv_uniaxial(lam_uc)[0])
    lam_tt = np.linspace(1.0, 3.2, 4000)
    lam_cc = np.geomspace(0.15, 1.0, 4000)[::-1]
    i1t, i2t = FN.inv_uniaxial(lam_tt)
    i1c, i2c = FN.inv_uniaxial(lam_cc)
    grid = np.linspace(INV_X[0], INV_X[1], 800)
    lo, hi = np.interp(grid, i1t, i2t), np.interp(grid, i1c, i2c)
    ax.fill_between(grid, lo, hi, color=REGION_GREY, lw=0, zorder=0)
    ax.plot(i1t, i2t, color=FN.GREY, lw=0.9, zorder=1)
    ax.plot(i1c, i2c, color=FN.GREY, lw=0.9, zorder=1)
    # edge of the training range of I1: the black line of the energy rows (no veil here: the region label below
    # must name the whole grey region, not a strip beyond the training range)
    ax.plot([i1_train, i1_train], INV_Y, color=EDGE_COLOR, lw=LW_EDGE, zorder=5, solid_capstyle="butt")
    # the region's label: vertical, in the band right of the training range (clear of every path)
    x_lab, y_lab = 0.5 * (i1_train + INV_X[1]), 7.6
    if not (np.interp(x_lab, grid, lo) + 0.3 < y_lab - 2.2 and y_lab + 2.2 < np.interp(x_lab, grid, hi)):
        raise ValueError(f"{mat}: the region label leaves the attainable region")
    ax.text(x_lab, y_lab, "attainable region", rotation=90, ha="center", va="center", fontsize=FS_TICK,
            color=FN.REF_TEXT, zorder=6)
    # training range: a double arrow along the top
    y_arr = INV_Y[1] - 0.55
    ax.annotate("", xy=(INV_X[0], y_arr), xytext=(i1_train, y_arr),
                arrowprops=dict(arrowstyle="<|-|>", color=PS.DARK, lw=0.9, mutation_scale=9, shrinkA=0, shrinkB=0),
                zorder=6)
    ax.text(0.5 * (INV_X[0] + i1_train), y_arr - 0.30, "training range of $I_1$", ha="center", va="top",
            fontsize=FS_TICK, color=PS.DARK, zorder=6)
    paths = {"uniaxial_compression": FN.inv_uniaxial(np.linspace(1.0, lam_uc, 400)),
             "plane_strain": FN.inv_plane_strain(np.linspace(1.0, lam_ps, 400)),
             "tension": FN.inv_uniaxial(np.linspace(1.0, lam_t, 400))}
    for z, (mode, (a, b)) in enumerate(paths.items()):
        ax.plot(a, b, color=TEST_COLOR[mode], lw=LW_PATH, zorder=7 + 0.1 * z, solid_capstyle="round")
        ax.plot(a[-1], b[-1], "o", ms=5.2, color=TEST_COLOR[mode], mec="white", mew=0.8, zorder=8 + 0.1 * z)
    ax.set_xlim(*INV_X)
    ax.set_ylim(*INV_Y)
    ax.set_xticks(INV_XT)
    ax.set_yticks(INV_YT)
    ax.set_yticklabels([f"{v:g}" for v in INV_YT] if first else [])
    ax.set_xlabel("$I_1$", labelpad=2)
    if first:
        ax.set_ylabel("$I_2$", labelpad=2)
    ax.set_title(nd.SHORT[mat], fontweight="bold")
    return (f"row 1 {nd.SHORT[mat]}: training I1 = {i1_train:.3f} (lam {lam_uc:.4f}); largest I1 / I2: plane strain "
            f"{paths['plane_strain'][0][-1]:.3f} / {paths['plane_strain'][1][-1]:.3f} (lam {lam_ps:.4f}), tension "
            f"{paths['tension'][0][-1]:.3f} / {paths['tension'][1][-1]:.3f} (lam {lam_t:.4f}); share of the training "
            f"I1 - 3: plane strain {(paths['plane_strain'][0][-1] - 3) / (i1_train - 3):.2f}, tension "
            f"{(paths['tension'][0][-1] - 3) / (i1_train - 3):.2f}"), i1_train


def energy_panel(ax, fn, rowd, mat, runs, i1e_train, first, norm, br=None):
    """Rows 2, 3: psi of a NODE spring on (lam1e, lam2e) in ONE colour map, the training range (outside it: the energy
    levels as fine dashed lines; its edge: black line), the test directions and the spring's elastic paths. Returns
    the contour set, a text line and whether the spring is polyconvex (convexity_springs.scan_spring). br: the branch
    drawn (default rowd's; 26 Nov 2026: the branch of the row's role), named by a tag in the panel."""
    br, (a, b) = (br or rowd["branch"]), rowd["lim"]
    g = np.linspace(a, b, N_GRID)
    L1, L2 = np.meshgrid(g, g)
    Q = L1 ** 2 + L2 ** 2 + (L1 * L2) ** -2 - 3.0                  # I1e - 3 of (lam1e, lam2e, 1/(lam1e lam2e))
    psi = fn.W(3.0 + Q.ravel()).reshape(Q.shape)                    # MJ m^-3 = MPa
    Z = np.clip(np.log10(np.maximum(psi, 1e-300)), LEVELS[0], LEVELS[-1])
    cf = ax.contourf(L1, L2, Z, levels=LEVELS, cmap=CMAP, norm=norm, zorder=0)
    q_edge = i1e_train - 3.0
    outside = ax.contourf(L1, L2, Q, levels=[q_edge, float(Q.max()) + 1.0], colors=["white"], alpha=0.0,
                          zorder=1)                                 # invisible: only its outline is used, as a clip
    if FILL_INSIDE_ONLY:
        inside = ax.contourf(L1, L2, Q, levels=[float(Q.min()) - 1.0, q_edge], colors=["white"], alpha=0.0, zorder=1)
        cf.set_clip_path(region_path(inside), ax.transData)        # the bands only inside the training range
        iso = ax.contour(L1, L2, Z, levels=LEVELS[1:-1], cmap=CMAP, norm=norm,
                         linewidths=rowd.get("lw_level", LW_LEVEL), zorder=1.5)
        iso.set_clip_path(region_path(outside), ax.transData)       # outside: the levels as lines, scale colours
    else:
        iso = ax.contour(L1, L2, Z, levels=LEVELS[1:-1], colors=[ISO_COLOR], linewidths=LW_ISO, linestyles=[LS_ISO],
                         zorder=1.5)
        iso.set_path_effects([ISO_HALO])
        iso.set_clip_path(region_path(outside), ax.transData)       # dashed levels only outside the training range
    ax.contour(L1, L2, Q, levels=[q_edge], colors=[EDGE_COLOR], linewidths=rowd.get("lw_edge", LW_EDGE), zorder=5)
    # test directions of the TOTAL stretch: uniaxial lam2 = lam1^-1/2 (compression lam1 < 1, tension lam1 > 1),
    # plane strain lam2 = 1 (lam1 < 1)
    lc, lt = np.linspace(a, 1.0, 300), np.linspace(1.0, b, 300)
    for mode, (x, y) in (("uniaxial_compression", (lc, lc ** -0.5)), ("tension", (lt, lt ** -0.5)),
                         ("plane_strain", (lc, np.ones_like(lc)))):
        ax.plot(x, y, color=TEST_COLOR[mode], lw=DIR_LW, ls=DIR_LS, zorder=4, dash_capstyle="butt",
                path_effects=[pe.Stroke(linewidth=1.8, foreground="white", alpha=0.45), pe.Normal()])
    # elastic paths: white halos first, then the lines (overlapping runs leave no notch)
    for mode in CS.FIG_TESTS:
        for le in runs[mode]:
            ax.plot(le[:, 0], le[:, 1], color="white", lw=LW_PATH + LW_HALO, solid_capstyle="round",
                    solid_joinstyle="round", zorder=6)
    for z, mode in enumerate(CS.FIG_TESTS):
        for le in runs[mode]:
            ax.plot(le[:, 0], le[:, 1], color=TEST_COLOR[mode], lw=LW_PATH, solid_capstyle="round",
                    solid_joinstyle="round", zorder=7 + 0.1 * z)
    ax.set_xlim(a, b)
    ax.set_ylim(a, b)
    ax.set_aspect("equal")
    ax.set_xticks(rowd["ticks"])
    ax.set_yticks(rowd["ticks"])
    tl = [rowd["tfmt"].format(v) for v in rowd["ticks"]]
    ax.set_xticklabels(tl)
    ax.set_yticklabels(tl if first else [])
    ax.set_xlabel(r"$\lambda_{1,e}$", labelpad=2)
    if first:
        ax.set_ylabel(r"$\lambda_{2,e}$", labelpad=2)
    tag_kw = dict(TAG_KW, bbox=dict(TAG_KW["bbox"], alpha=rowd.get("tag_alpha", TAG_KW["bbox"]["alpha"])))
    ax.text(0.97, 0.97, f"branch {br}", transform=ax.transAxes, **tag_kw)
    sc = CS.scan_spring(fn)
    poly = sc["W1_min"] > 0 and sc["W11_min"] >= 0                 # no tag in the panel: "(polyconvex)" in the key
    inside = [float(np.max(np.sum(le ** 2, axis=1))) <= i1e_train * (1 + 1e-12)
              for m in ("plane_strain", "tension") for le in runs[m]]
    n_out = sum(int(np.sum((le[:, :2] < a) | (le[:, :2] > b))) for m in CS.FIG_TESTS for le in runs[m])
    line = (f"row {br} {nd.SHORT[mat]}: window {a:g}-{b:g}; psi {psi.min():.2e} - {psi.max():.2e} MJ m^-3 (colours "
            f"1e{LEVELS[0]:g} - 1e{LEVELS[-1]:g}); training I1e - 3 = {q_edge:.4g}; held-out paths inside the training "
            f"range: {sum(inside)}/{len(inside)}; path samples outside the window {n_out}; whole window inside the "
            f"outermost drawn level (1e{LEVELS[-2]:g}) {bool(psi.max() < 10 ** LEVELS[-2])}; polyconvex {poly} (min W' "
            f"{sc['W1_min']:.3g}, min W'' {sc['W11_min']:.3g} MPa, I1e - 3 up to {sc['I1_top'] - 3:.0f})")
    return cf, line, poly


# ======================================================================================================================
# key and figure
# ======================================================================================================================
def key_box(fig, W, H, x0, x1, y0, y1, cf, poly=True):
    """ONE boxed key under the panels, two groups with a header each, on four aligned rows:
    Tests: the thick lines (paths of the three tests) and the dashed test direction;
    Energy psi [MJ m^-3] (polyconvex): its scale (tick labels on row 1, the one colour strip on row 2), the fine dashed
    energy levels drawn outside the training range (row 3) and an oval for the edge of the training range (row 4),
    their words in one column (KEY_WORDS)."""
    fig.add_artist(Rectangle((x0 / W, y0 / H), (x1 - x0) / W, (y1 - y0) / H, transform=fig.transFigure, fill=False,
                             ec=PS.DARK, lw=0.9, zorder=0))
    ytop = y1 - KEY_PAD
    common = dict(frameon=False, handlelength=2.2, handletextpad=0.55, borderpad=0.0, borderaxespad=0.0,
                  labelspacing=KEY_LABSP, alignment="left", title_fontproperties=dict(weight="bold", size=FS_LEGEND))
    # group 1 (left): the tests, one entry per row, with their strain rates
    hs = [Line2D([], [], color=TEST_COLOR[m], lw=LW_PATH) for m in CS.FIG_TESTS]
    hs.append(Line2D([], [], color="#6E6E6E", lw=DIR_LW + 0.1, ls=DIR_LS))
    labs = [TEST_KEY[m] for m in CS.FIG_TESTS] + ["test direction"]
    leg = fig.legend(hs, labs, loc="upper left", bbox_to_anchor=(x0 / W, ytop / H), title="Tests", **common)
    fig.add_artist(leg)
    words = [fig.text(x0 / W, ytop / H, w, ha="left", va="center", fontsize=FS_LEGEND) for w in KEY_WORDS]
    # measure, then centre the two groups in the box: [tests] KEY_GAP [strip, KEY_WORD_GAP, words]
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    wl = leg.get_window_extent(rend).width / fig.dpi
    wr = KEY_CBW + KEY_WORD_GAP + max(t.get_window_extent(rend).width for t in words) / fig.dpi
    xa = x0 + 0.5 * ((x1 - x0) - (wl + KEY_GAP + wr))
    if xa < x0 + 0.12:
        raise ValueError(f"the key does not fit in its box ({wl + KEY_GAP + wr:.2f} in for {x1 - x0:.2f} in)")
    leg.set_bbox_to_anchor((xa / W, ytop / H), transform=fig.transFigure)
    fig.canvas.draw()                         # the rows of the tests legend [in], to align the right group with them
    rows = [0.5 * (bb.y0 + bb.y1) / fig.dpi for bb in (t.get_window_extent(rend) for t in leg.get_texts())]
    tb = leg.get_title().get_window_extent(rend)
    # group 2 (right): the energy, "(polyconvex)" after its units (no tag in the panels). Row 1:
    # tick labels on top of the strip; row 2: the ONE colour strip (the same colours inside and outside the training
    # range); row 3: the fine dashed energy levels drawn outside the training range; row 4: an oval for the edge of
    # the training range (a closed line around the area it encloses)
    xb = xa + wl + KEY_GAP
    head = r"Energy $\psi$ [MJ m$^{\mathregular{-3}}$]" + (" (polyconvex)" if poly else "")
    fig.text(xb / W, 0.5 * (tb.y0 + tb.y1) / fig.dpi / H, head, ha="left", va="center", fontsize=FS_LEGEND,
             fontweight="bold")
    xw = xb + KEY_CBW + KEY_WORD_GAP
    for t, r in zip(words, rows[2:]):
        t.set_position((xw / W, r / H))
    cbw, cbh = KEY_CBW, 0.14
    cax = fig.add_axes([xb / W, (rows[1] - cbh / 2) / H, cbw / W, cbh / H])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.8)
    cb.set_ticks(LEVELS[::4])
    cax.xaxis.set_ticks_position("top")
    cb.set_ticklabels([(r"$\mathregular{\leq}$" if v == LEVELS[0] else r"$\mathregular{\geq}$" if v == LEVELS[-1]
                        else "") + rf"$\mathregular{{10^{{{int(v)}}}}}$" for v in LEVELS[::4]])
    cax.tick_params(labelsize=FS_TICK - 1, width=0.8, length=2.5, pad=1.5)
    # row 3: the dashed level line, as long as the strip, in the maps' style (dark dashes, light halo)
    fig.add_artist(Line2D([xb / W, (xb + cbw) / W], [rows[2] / H] * 2, transform=fig.transFigure, color=ISO_COLOR,
                          lw=LW_ISO + 0.25, ls=LS_ISO, path_effects=[ISO_HALO]))
    # row 4: an oval (the edge of the training range encloses an area), centred in the strip column
    ow, oh = KEY_OVAL
    fig.add_artist(Ellipse(((xb + cbw / 2) / W, rows[3] / H), ow / W, oh / H, transform=fig.transFigure, fill=False,
                           ec=EDGE_COLOR, lw=LW_EDGE + 0.1))


def key_box_v2(fig, W, H, y0, y1, cf, poly=True):
    """The key of 26 Nov 2026: ONE box, as wide as its content and centred in the figure, two groups:
    Tests (the thick lines and the dashed test direction), and Energy psi [MJ m^-3] (polyconvex): the colour bar (tick
    labels on top), under it short vertical lines in the colours of the scale (the levels drawn as lines outside the
    training range; one scale for bands and lines, nothing says which is where), and an oval for the edge of the
    training range with its words under it."""
    ytop = y1 - KEY_PAD
    common = dict(frameon=False, handlelength=2.2, handletextpad=0.55, borderpad=0.0, borderaxespad=0.0,
                  labelspacing=KEY_LABSP, alignment="left", title_fontproperties=dict(weight="bold", size=FS_LEGEND))
    hs = [Line2D([], [], color=TEST_COLOR[m], lw=LW_PATH) for m in CS.FIG_TESTS]
    hs.append(Line2D([], [], color="#6E6E6E", lw=DIR_LW + 0.1, ls=DIR_LS))
    labs = [TEST_KEY[m] for m in CS.FIG_TESTS] + ["test direction"]
    leg = fig.legend(hs, labs, loc="upper left", bbox_to_anchor=(0.0, ytop / H), title="Tests", **common)
    fig.add_artist(leg)
    head = r"Energy $\psi$ [MJ m$^{\mathregular{-3}}$]" + (" (polyconvex)" if poly else "")
    word = KEY_WORDS[1]
    t_head = fig.text(0, 0, head, ha="left", va="center", fontsize=FS_LEGEND, fontweight="bold")
    t_word = fig.text(0, 0, word, ha="center", va="top", fontsize=FS_LEGEND)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    wl = leg.get_window_extent(rend).width / fig.dpi
    wr = max(KEY_CBW, t_head.get_window_extent(rend).width / fig.dpi, t_word.get_window_extent(rend).width / fig.dpi)
    total = KEY_SIDE_PAD + wl + KEY_GAP + wr + KEY_SIDE_PAD
    bx0 = 0.5 * (W - total)                                   # centred in the whole figure
    fig.add_artist(Rectangle((bx0 / W, y0 / H), total / W, (y1 - y0) / H, transform=fig.transFigure, fill=False,
                             ec=PS.DARK, lw=0.9, zorder=0))
    xa = bx0 + KEY_SIDE_PAD
    leg.set_bbox_to_anchor((xa / W, ytop / H), transform=fig.transFigure)
    fig.canvas.draw()
    rows = [0.5 * (bb.y0 + bb.y1) / fig.dpi for bb in (t.get_window_extent(rend) for t in leg.get_texts())]
    tb = leg.get_title().get_window_extent(rend)
    xb = xa + wl + KEY_GAP
    xc = xb + 0.5 * wr                                        # the right group is centred on its column
    t_head.set_position((xb / W, 0.5 * (tb.y0 + tb.y1) / fig.dpi / H))
    cbw, cbh = KEY_CBW, 0.14
    xs = xc - 0.5 * cbw
    cax = fig.add_axes([xs / W, (rows[1] - cbh / 2) / H, cbw / W, cbh / H])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.8)
    cb.set_ticks(LEVELS[::4])
    cax.xaxis.set_ticks_position("top")
    cb.set_ticklabels([(r"$\mathregular{\leq}$" if v == LEVELS[0] else r"$\mathregular{\geq}$" if v == LEVELS[-1]
                        else "") + rf"$\mathregular{{10^{{{int(v)}}}}}$" for v in LEVELS[::4]])
    cax.tick_params(labelsize=FS_TICK - 1, width=0.8, length=2.5, pad=1.5)
    # the small vertical lines: one per drawn level, at its place on the bar, in its colour
    norm = cf.norm
    y_hi = rows[1] - cbh / 2 - 0.035
    for v in LEVELS[1:-1]:
        xv = xs + cbw * (v - LEVELS[0]) / (LEVELS[-1] - LEVELS[0])
        fig.add_artist(Line2D([xv / W] * 2, [y_hi / H, (y_hi - KEY_TICK_LEN) / H], transform=fig.transFigure,
                              color=CMAP(norm(v)), lw=KEY_TICK_LW, solid_capstyle="butt"))
    # the oval for the edge of the training range (clear of the small lines), its words under it
    ow, oh = KEY_OVAL_V2
    y_oval = (y_hi - KEY_TICK_LEN) - 0.07 - oh / 2
    fig.add_artist(Ellipse((xc / W, y_oval / H), ow / W, oh / H, transform=fig.transFigure, fill=False, ec=EDGE_COLOR,
                           lw=LW_EDGE + 0.1))
    t_word.set_position((xc / W, (y_oval - oh / 2 - 0.04) / H))


def make_figure(springs, paths, train_max, out_png):
    W = LEFT + 3 * PANEL + 2 * WGAP + RIGHT
    bottom = FOOT_H + KEY_H + XLAB_H
    H = bottom + 3 * PANEL + 2 * HGAP + TOP
    fig = plt.figure(figsize=(W, H), dpi=300)        # the dpi of the PNG: the key is measured as it is saved
    axes = np.empty((3, 3), dtype=object)
    for i in range(3):
        for j in range(3):
            x0 = LEFT + j * (PANEL + WGAP)
            y0 = bottom + (2 - i) * (PANEL + HGAP)
            axes[i, j] = fig.add_axes([x0 / W, y0 / H, PANEL / W, PANEL / H])
    printed, i1_train = [], {}
    for j, mat in enumerate(MATS):
        line, i1_train[mat] = invariant_panel(axes[0, j], mat, FN.test_stretches(mat), first=(j == 0))
        printed.append(line)
    norm = BoundaryNorm(LEVELS, CMAP.N)
    plist = CS.path_list()
    cf, polys, inside_all = None, [], []
    roles = branch_roles(train_max)
    for i, (rowd, role) in enumerate(zip(CS.FIG_ROWS, ROLES), start=1):
        if role == "fast" and FAST_WINDOW:
            rowd = dict(rowd, **FAST_WINDOW)
        for j, mat in enumerate(MATS):
            br = roles[(mat, role)]
            runs = {m: [paths[(mat, k)][br] for k, p in enumerate(plist) if p["test"] == m] for m in CS.FIG_TESTS}
            cf, line, poly = energy_panel(axes[i, j], springs[("NODE", mat, br)]["fn"], rowd, mat, runs,
                                          train_max[(mat, br)], first=(j == 0), norm=norm, br=br)
            printed.append(f"[{role}] " + line)
            polys.append(poly)
            inside_all += [float(np.max(np.sum(le ** 2, axis=1))) <= train_max[(mat, br)] * (1 + 1e-12)
                           for m in ("plane_strain", "tension") for le in runs[m]]
    if not all(polys):
        print("WARNING: not every spring passed the polyconvexity scan; the key does not say '(polyconvex)'")
    if not FILL_INSIDE_ONLY:                             # 26 Nov 2026: the y labels next to their axes instead
        for ax in axes[:, 0]:
            ax.yaxis.set_label_coords(-0.20, 0.5)        # the same place in every row (the tick labels differ)
    PS.panel_letters(axes[:, 0], dx=-0.035, dy=1.03)   # one letter per row: A, B, C
    for i, text in enumerate(ROW_TEXT):
        bb = axes[i, 0].get_position()
        fig.text(X_ROW_BOLD / W, bb.y0 + bb.height / 2, text, rotation=90, ha="center", va="center",
                 fontsize=FN.FS_ROW, fontweight="bold")
    x0, x1 = LEFT, LEFT + 3 * PANEL + 2 * WGAP
    if FILL_INSIDE_ONLY:
        key_box_v2(fig, W, H, FOOT_H, FOOT_H + KEY_H, cf, poly=all(polys))
    else:
        key_box(fig, W, H, x0, x1, FOOT_H, FOOT_H + KEY_H, cf, poly=all(polys))
    PS.save(fig, out_png, caption(roles, all(inside_all), all(polys)))
    plt.close(fig)
    printed.append("branch roles (slow = larger training I1e): " + ", ".join(
        f"{nd.SHORT[m]} slow {roles[(m, 'slow')]} / fast {roles[(m, 'fast')]}" for m in MATS)
        + f"; every plane-strain and tension path inside the training range: {all(inside_all)}")
    return printed, i1_train


def caption(roles=None, inside=True, poly=True):
    """The caption; roles = branch_roles(...) (26 Nov 2026: rows by role), inside / poly: the checks' outcome."""
    roles = roles or {(m, r): ("B" if r == "slow" else "C") for m in MATS for r in ROLES}
    slow = {m: roles[(m, "slow")] for m in MATS}
    groups = {}
    for m in MATS:
        groups.setdefault(slow[m], []).append(nd.SHORT[m])
    if len(groups) == 1:
        who = (f"the slow branch is B and the fast branch C in all three materials"
               if "B" in groups else "the slow branch is C and the fast branch B in all three materials")
    else:
        who = "; ".join(f"the slow branch is {br} in {' and '.join(ms)}" for br, ms in sorted(groups.items()))
    return (
        "Invariant paths of the tests and free energy of the NODE springs, A30, A70 and A95. The model is trained on "
        "uniaxial compression only (0.001, 0.01, 0.1 and 0.5 s⁻¹); plane strain (0.01 and 0.001 s⁻¹) and uniaxial "
        "tension (0.01 s⁻¹, prints at 0°, 45° and 90°) are predictions. (A) Path of each test in the plane of the "
        "invariants I₁, I₂ of the total stretch, from the undeformed state (3, 3) to the largest stretch reached "
        "(dot); grey: the region attainable by an incompressible solid. (B, C) Free energy ψ of the NODE spring of "
        "the slow branch (B; the branch with the larger elastic stretches on the training curves, which stores most "
        "of the nonequilibrium energy) and of the fast branch (C), in MJ m⁻³ on a log colour scale, over the "
        "spring's principal elastic stretches λ₁,ₑ, λ₂,ₑ (λ₃,ₑ = 1/(λ₁,ₑ λ₂,ₑ)). Which of the two nonequilibrium "
        f"branches takes which role is set by the training: {who} (the label in each panel). Thick lines: the "
        "spring's elastic path in every model run (compression green, plane strain violet, tension orange); dashed "
        "lines: the test directions of the total stretch. Training range: I₁ (A) or I₁,ₑ (B, C) up to its largest "
        "value on the compression training curves; thin black line: its edge; inside it (B, C), the energy as "
        "colour bands; outside it, the energy levels as lines in the colours of the same scale. "
        + ("Every plane-strain and tension path stays inside the training range. " if inside else
           "Some plane-strain or tension paths leave the training range. ")
        + ("All six springs are polyconvex: ∂ψ/∂I₁,ₑ > 0 and non-decreasing in I₁,ₑ, verified up to I₁,ₑ − 3 = "
           "10⁴. " if poly else "Not every spring passed the polyconvexity scan. ")
        + "Branch A, a closed-form Arruda–Boyce spring of the total stretch, is not shown.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default=None, help="npz to keep / read the re-run paths (outside the project)")
    ap.add_argument("--out", default=None, help="directory for a preview (default: figures/sm)")
    ap.add_argument("--measure", choices=("nominal", "true", "both"), default="both",
                    help="accepted for a uniform interface; no stress is plotted, one version only")
    a = ap.parse_args()
    T0 = time.time()
    if a.cache and Path(a.cache).resolve().is_relative_to(Path(HERE)):
        raise SystemExit("--cache must be outside the project folder")
    out_png = Path(a.out) / f"{NAME}.png" if a.out else PS.out_png("sm", NAME)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    springs = CS.build_springs()
    paths = run_paths(max(1, min(a.workers, 8)), a.cache)
    print(f"paths ready ({time.time() - T0:.1f} s)", flush=True)
    train_max = training_max(paths)
    printed, i1_train = make_figure(springs, paths, train_max, out_png)
    for line in checks(paths, train_max, i1_train) + printed:
        print("  " + line)
    print(f"no stress in this figure: one version (--measure {a.measure} has no effect)")
    print(f"written {out_png} and its caption ({time.time() - T0:.1f} s)")


if __name__ == "__main__":
    main()
