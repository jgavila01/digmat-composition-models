"""Panel C of the paper's Figure 7 with the channel-die tests of the printed crown disks: the A60 crown disk (an A60
crown through an A30 disk, 40 mm in diameter and 10.5 mm thick; A60 is the composition held out of training)
compressed in a channel die (plane strain), against the two tests. One row, one letter, four sub-panels:
  1  geometry and mesh: a shaded 3D render of the disk in the channel die (channel_friction_figure.render3d), the mesh magnified at the top contact, the two materials;
  2  the disk at the peak (platen displacement 4.8 mm): largest principal true (Cauchy) stress sigma_1 per element,
     NODE springs;
  3  NODE - AB: the difference of sigma_1 between the two spring types at the peak, element by element, on the NODE
     disk, in % of the peak stress level (the 99.5th percentile of sigma_1, NODE), diverging map centred at 0;
  4  platen force against the platen displacement. Default (--force overlay, the published Fig. 7C): the three crowns,
     the two tests of each (thin, translucent) and the FE with NODE springs and the friction of the channel die
     (dashed), one colour per crown. --force a60: the A60 crown alone, its two tests and the FE with NODE and AB
     springs, without friction (dotted) and with the friction of the channel die (dashed). Friction: the sliding stress
     tau_s of the faces on the walls in the run, the code's tau0, and the platen friction f_p added with the sign of
     the platen motion; both from channel_friction_calibration.py. The tests are solid lines and the models broken
     lines, as in panel A of Figure 7.
Saved runs and the tests (experimental/, not yet public). main() always loads the four A60 runs (crown_channel.py
--mapping A60crown --spring {NODE,AB} [--wall-tau 3.8]: NODE and AB, without and with friction; sub-panels 2-3 draw
the runs with friction); the overlay also needs the A70crown and A95crown NODE runs with friction (--wall-tau 3.8).
A NODE run that does not exist yet is replaced by the AB run with the same friction (stated on the figure, in the
caption file and on the console). Every disk is drawn whole: the half model x >= 0 and its mirror image.

Usage (from loading_scenarios/fem):  py -3.13 -B crown_channel_figure.py [--out PNG]
  -> ../figures/fem/crown_A60.png (the file of Fig. 7C) and its caption, crown_A60_caption.txt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import openpyxl  # noqa: E402

import crown_figures as CF  # noqa: E402  (style, colours, disk drawing helpers)
import channel_friction_figure as CFF  # noqa: E402  (the 3D render of the channel die)

plt, np, mticker = CF.plt, CF.np, CF.mticker
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm, to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Patch, Polygon, Rectangle  # noqa: E402

MAT, MAPPING = "A60", "A60crown"
RES = HERE / "results" / "channel"
XLSX = HERE / "experimental" / "CrownDisk_A60_A70_A95_0p01ps_4p8mm.xlsx"
SHEETS = ("Specimen 1", "Specimen 2")             # the two A60 tests
LETTER = "C"
FILL = {"A60 Black": "#183863", "A30 Black": "#99CAEA"}          # stiff crown navy, soft disk light blue
ROLE = {"crown": "stiff crown", "disk": "soft disk"}
SPRING_COL = CF.SPRING_COL                                         # NODE green, AB purple
EXP_COL = "#3A3A3A"                                                # the tests (solid, as the data of Fig. 7A)
LS_FRIC, LS_FREE = (0, (3.2, 1.6)), (0, (0.1, 2.2))                # FE with friction: dashed; without: dotted
S = 0.050                                                          # inches per mm, the 2D disks
FIG_W, FIG_H = 13.0, 3.35
ZOOM_C, ZOOM_R = (0.0, 17.2), 3.6                                  # mm: centre and radius of the magnified region
DIV = LinearSegmentedColormap.from_list("div", ["#542788", "#998EC3", "#F2F2F2", "#F1A340", "#B35806"])
XLIM = (-23.5, 23.5)                                               # mm: the 2D disks (the disk bulges in plane strain)
GRID = np.linspace(0.3, 4.75, 90)                                  # mm: platen displacements of the error measure
# --force overlay: the three crowns in one force panel (NODE springs), colour = crown (CVD-checked: min OKLab dE 18.7)
CROWNS = {"A60": ("A60crown", ("Specimen 1", "Specimen 2"), "#2166AC"),
          "A70": ("A70crown", ("Specimen 3", "Specimen 4"), "#E08214"),
          "A95": ("A95crown", ("Specimen 5", "Specimen 6"), "#B2182B")}


# ======================================================================================================================
# data
# ======================================================================================================================
def calibration():
    return json.loads((RES / "friction_calibration.json").read_text(encoding="utf-8"))[MAT]


def load(spring, tau=None):
    """A saved run; tau None: the run without friction."""
    f = RES / (f"channel_{MAPPING}_{spring}_m20.npz" if tau is None else f"channel_{MAPPING}_{spring}_m20_tau{tau:g}kPa.npz")
    if not f.exists():
        return None
    d = dict(np.load(f, allow_pickle=False))
    d["case"] = f.stem
    return d


def tests(sheets=SHEETS):
    wb = openpyxl.load_workbook(XLSX, data_only=True, read_only=True)
    out = []
    for sh in sheets:
        rows = [r for r in wb[sh].iter_rows(min_row=4, values_only=True) if r[0] is not None]
        a = np.array([[r[0], r[1]] for r in rows], float)
        out.append((a[:, 0], a[:, 1]))
    return out


def load_crown(mapping, spring, tau=None):
    f = RES / (f"channel_{mapping}_{spring}_m20.npz" if tau is None else f"channel_{mapping}_{spring}_m20_tau{tau:g}kPa.npz")
    return dict(np.load(f, allow_pickle=False)) if f.exists() else None


def overlay_panel(ax, spring="NODE"):
    """The three crowns in one panel: the tests (thin, translucent) and the FE with the friction of the channel die
    (dashed), one colour per crown, direct labels; the AB run stands in for a missing NODE run. Returns the stand-ins
    and the curves {crown: (tests, (g, F))}."""
    cal_all = json.loads((RES / "friction_calibration.json").read_text(encoding="utf-8"))
    missing, curves = [], {}
    for mat, (mapping, sheets, col) in CROWNS.items():
        cal = cal_all[mat]
        tst = tests(sheets)
        for d, F in tst:
            ax.plot(d, F, "-", color=col, lw=0.9, alpha=0.38, zorder=2, solid_joinstyle="round")
        dd = load_crown(mapping, spring, cal["tau0_used_kPa"])
        if dd is None:
            missing.append(mat)
            dd = load_crown(mapping, "AB", cal["tau0_used_kPa"])
        g, F = fe_curve(dd, cal["f_p_N"])
        ax.plot(g, F, color=col, lw=2.3, ls=LS_FRIC, alpha=0.95, zorder=4, dash_capstyle="butt")
        curves[mat] = (tst, (g, F), dd)
        tpk = max(float(Ft.max()) for _, Ft in tst)
        ax.text(5.06, max(float(F.max()), tpk), mat, color=col, fontsize=11, fontweight="bold", ha="left",
                va="center", clip_on=False)
    return missing, curves


def fe_curve(d, fp):
    """Platen displacement and platen force of a run (whole disk) with the platen friction: + f_p while the platen
    moves down, - f_p while it moves up (unloading, and after lift-off)."""
    g = np.r_[0.0, d["step_g"]]
    ph = np.r_[["rest"], d["step_phase"].astype(str)]
    sgn = np.where(ph == "load", 1.0, np.where(ph == "rest", 0.0, -1.0))
    return g, np.r_[0.0, 2.0 * d["step_F"]] + fp * sgn


def legs(x, y):
    i = int(np.argmax(x))
    out = []
    for a, b in ((x[:i + 1], y[:i + 1]), (x[i:][::-1], y[i:][::-1])):
        o = np.maximum.accumulate(a)
        keep = np.r_[True, np.diff(o) > 1e-6]
        out.append(np.interp(GRID, o[keep], b[keep]))
    return out


def peak_frame(d):
    return [i for i, k in enumerate(d["frame_kind"].astype(str)) if k == "peak"][0]


def material_rgba(d):
    mats = [str(m) for m in d["materials"]]
    return np.array([to_rgba(FILL[mats[m]]) for m in d["mat_elem"]])


def nice_max(v):
    e = 10.0 ** math.floor(math.log10(v))
    return e * next(m for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * e >= v * 0.999)


def ticks_for(vmax):
    nice = sorted(m * 10.0 ** e for e in range(-3, 4) for m in (1, 2.5, 5))
    out = [v for v in nice if vmax / 12.0 <= v <= vmax * 1.0001][-4:]
    if out and vmax / out[-1] < 1.3:
        out[-1] = vmax
    else:
        out = out[-3:] + [vmax]
    return [0.0] + out


# ======================================================================================================================
# drawing
# ======================================================================================================================
def title(P, x, s):
    P.bg.text(x, FIG_H - 0.06, s, fontsize=12.5, ha="center", va="top", color="black")


def colorbar(P, x, y, h, cmap, norm, ticks, label):
    cax = P.axes(x, y, 0.12, h, z=3)
    cb = P.fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="vertical", extend="neither",
                        ticks=ticks)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=10, width=0.7, length=3, pad=2)
    cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−")))
    P.bg.text(x - 0.05, y + h + 0.12, label, fontsize=11, ha="left", va="bottom", color="black")
    return cb


def stress_disk(P, x0, yc, d, k, rgba, pairs, line_col):
    xlim, ylim = XLIM, (-23.0, 24.0)
    ax = P.mm_axes(x0, yc, xlim, ylim, S, z=2)
    CF.coin(ax, d, k, rgba, edge=0.86)
    CF.crown_lines(ax, d, k, pairs, color=line_col)
    CF.outline(ax, d, k)
    R = float(d["R"])
    CF.platen(ax, -R - CF.PH)
    CF.platen(ax, R - float(d["frame_g"][k]))
    return ax


def geometry(P, d):
    """Sub-panel 1: the 3D render (no friction arrows), the magnifier on the mesh at the top contact, the materials."""
    X, conn, cls_e = d["X"].astype(float), d["conn"], d["class_elem"].astype(int)
    mats = CF.materials_of(d)
    cam = CFF.Cam(1.42, 1.47, 0.0345)
    CFF.render3d(P, X, conn, cls_e, cam=cam, fs=11.5, t_label="10.5 mm",
                 fills3=(FILL[mats["disk"]], FILL[mats["crown"]]))
    # the diameter, in the plane of the front face, below the bottom platen
    R, ZF = CFF.R, CFF.ZF
    yd = CFF.YB - 4.0
    for xx in (-R, R):
        e = cam([(xx, -R + 1.0, ZF), (xx, yd - 1.5, ZF)])
        P.bg.plot(e[:, 0], e[:, 1], color=CF.GHOST, lw=0.7, zorder=8)
    a, b = cam((-R, yd, ZF)), cam((R, yd, ZF))
    CFF.arrow(P.bg, a, b, color=CF.DARK, lw=0.9, ms=8, z=8, style="<|-|>")
    mid = 0.5 * (a + b)
    P.bg.text(mid[0], mid[1], "40 mm", fontsize=10.5, ha="center", va="center", color=CF.DARK, zorder=9,
              rotation=math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])), rotation_mode="anchor",
              bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))
    # the region magnified: a circle on the front face (an ellipse in the render)
    th = np.linspace(0.0, 2.0 * np.pi, 121)
    ring = cam(np.stack([ZOOM_C[0] + ZOOM_R * np.cos(th), ZOOM_C[1] + ZOOM_R * np.sin(th), np.full_like(th, ZF)], 1))
    P.bg.add_patch(Polygon(ring, closed=True, fc="none", ec="black", lw=0.8, zorder=9))
    mx, my, md = 3.18, 2.30, 0.92                    # inches: centre and diameter of the magnifier
    mag = P.axes(mx - 0.5 * md, my - 0.5 * md, md, md, z=4)
    mag.set_xlim(ZOOM_C[0] - ZOOM_R, ZOOM_C[0] + ZOOM_R)
    mag.set_ylim(ZOOM_C[1] - ZOOM_R, ZOOM_C[1] + ZOOM_R)
    mag.set_aspect("equal")
    mag.axis("off")
    fc = np.concatenate([material_rgba(d)] * 2)
    quads = PolyCollection(CF.full_quads(d, None), facecolors=fc, edgecolors=(0.15, 0.15, 0.15, 1.0), linewidths=0.45,
                           zorder=2)
    mag.add_collection(quads)
    plat = Rectangle((-CF.PW, R), 2 * CF.PW, CF.PH, facecolor=CF.GRIP_COL, edgecolor="none", zorder=3)
    mag.add_patch(plat)
    clip = Circle(ZOOM_C, ZOOM_R, transform=mag.transData)
    quads.set_clip_path(clip)
    plat.set_clip_path(clip)
    mag.add_patch(Circle(ZOOM_C, ZOOM_R, facecolor="none", edgecolor="black", lw=0.9, zorder=5))
    k_r = int(np.argmax(ring[:, 0]))                 # line from the right of the ellipse to the left of the magnifier
    P.bg.plot([ring[k_r, 0], mx - 0.5 * md * 0.97], [ring[k_r, 1], my - 0.06], color="black", lw=0.7, zorder=9)
    for n, cls in enumerate(("crown", "disk")):     # the two materials
        yy = 1.18 - 0.50 * n
        P.bg.add_patch(Rectangle((2.86, yy - 0.10), 0.20, 0.20, facecolor=FILL[mats[cls]], edgecolor="#8A94A3", lw=0.7,
                                 zorder=5))
        P.bg.text(3.14, yy + 0.085, mats[cls].split()[0], fontsize=12, fontweight="bold", ha="left", va="center",
                  color="black")
        P.bg.text(3.14, yy - 0.12, ROLE[cls], fontsize=10.5, ha="left", va="center", color=CF.MID)
    title(P, cam((0.0, 0.0, 0.0))[0] + 0.25, "Geometry and mesh")


def draw(runs, tst, cal, out, stand_in, force="a60"):
    dN, dA = runs[("NODE", True)], runs[("AB", True)]
    CF.style()
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    P = CFF.Inches(fig)
    P.bg.text(0.05, FIG_H - 0.05, LETTER, fontsize=19.3, fontweight="bold", ha="left", va="top", color="black")
    pairs = CF.class_pairs(dN)
    yc = 1.62

    geometry(P, dN)

    # ---- 2: the peak, sigma_1 (NODE) ---------------------------------------------------------------------------
    ip = peak_frame(dN)
    s1 = 1e3 * np.asarray(dN["s1_e"][ip], float)
    vmax = nice_max(float(np.percentile(s1, 99.5)))
    norm_s = PowerNorm(0.5, 0.0, vmax)
    ax = stress_disk(P, 3.95, yc, dN, ip, CF.STRESS_CM(norm_s(np.clip(s1, 0.0, vmax))), pairs, (1, 1, 1, 0.6))
    xr, ycn = P.to_in(ax, XLIM[1], 0.0)
    colorbar(P, xr + 0.08, ycn - 0.80, 1.60, CF.STRESS_CM, norm_s, ticks_for(vmax), r"$\sigma_1$ [kPa]")
    title(P, P.to_in(ax, 0.0, 0.0)[0], "Largest principal true stress")

    # ---- 3: NODE - AB at the peak ------------------------------------------------------------------------------
    ipA = peak_frame(dA)
    s_ref = float(np.percentile(s1, 99.5))
    ds = 100.0 * (s1 - 1e3 * np.asarray(dA["s1_e"][ipA], float)) / s_ref
    lim = 50.0
    norm_d = Normalize(-lim, lim)
    ax = stress_disk(P, 6.98, yc, dN, ip, DIV(norm_d(np.clip(ds, -lim, lim))), pairs, (0.2, 0.2, 0.2, 0.55))
    xr, ycn = P.to_in(ax, XLIM[1], 0.0)
    colorbar(P, xr + 0.08, ycn - 0.80, 1.60, DIV, norm_d, [-lim, -0.5 * lim, 0.0, 0.5 * lim, lim],
             r"$\Delta\sigma_1$ [%]")
    title(P, P.to_in(ax, 0.0, 0.0)[0], "NODE − AB")

    # ---- 4: platen force against platen displacement -------------------------------------------------------------
    x0 = 10.12
    if force == "overlay":
        ax = P.axes(x0 + 0.50, 0.62, 1.96, 2.23, z=2)
        missing, ocurves = overlay_panel(ax)
        ax.axhline(0.0, color="#BFBFBF", lw=0.8, zorder=0)
        ax.set_xlim(-0.12, 5.0)
        ax.set_ylim(-9.0, 100.0)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
        ax.yaxis.set_major_locator(mticker.MultipleLocator(25))
        ax.set_xlabel(r"Platen displacement $\delta$ [mm]", labelpad=2)
        ax.set_ylabel(r"$F$ [N]", labelpad=3)
        CF.despine(ax)
        handles = [Line2D([], [], color="#555555", lw=0.9, alpha=0.5),
                   Line2D([], [], color="#555555", lw=2.3, ls=LS_FRIC, dash_capstyle="butt")]
        ax.legend(handles, ["Experimental", "FE (with friction)"], loc="upper left", frameon=False, fontsize=10.5,
                  handlelength=1.9,
                  borderaxespad=0.1, labelspacing=0.3)
        title(P, x0 + 0.50 + 0.98, "Reaction force")
        if missing:
            P.bg.text(FIG_W - 0.05, 0.05, "NODE pending (" + ", ".join(missing) + "): AB shown", fontsize=7,
                      color="#B22222", ha="right", va="bottom")
        fig.savefig(out, dpi=300, facecolor="white")
        plt.close(fig)
        return dict(vmax_kPa=vmax, lim_pct=lim, ds_min=float(ds.min()), ds_max=float(ds.max()), s_ref_kPa=s_ref,
                    s1_min_kPa=float(s1.min()), curves={}, overlay=ocurves, missing=missing)
    ax = P.axes(x0 + 0.50, 0.62, 2.33, 2.23, z=2)
    for d, F in tst:
        ax.plot(d, F, "-", color=EXP_COL, lw=1.6, alpha=0.85, zorder=2, solid_joinstyle="round")
    fp = cal["f_p_N"]
    curves = {}
    for fric in (False, True):                       # without friction (dashed), with friction (solid)
        for sp in ("AB", "NODE"):
            g, F = fe_curve(runs[(sp, fric)], fp if fric else 0.0)
            curves[(sp, fric)] = (g, F)
            ax.plot(g, F, color=SPRING_COL[sp], lw=2.5 if fric else 2.3, ls=LS_FRIC if fric else LS_FREE,
                    alpha=0.95, zorder=(4 if fric else 3) + (0.5 if sp == "NODE" else 0.0),
                    dash_capstyle="butt" if fric else "round")
    ax.axhline(0.0, color="#BFBFBF", lw=0.8, zorder=0)
    fmax = max(max(F.max() for _, F in tst), max(F.max() for _, F in curves.values()))
    fmin = min(min(F.min() for _, F in tst), min(F.min() for _, F in curves.values()))
    ax.set_xlim(-0.12, 5.0)
    ax.set_ylim(fmin - 0.04 * (fmax - fmin), 1.06 * fmax)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5, steps=[1, 2, 2.5, 5]))
    ax.set_xlabel(r"Platen displacement $\delta$ [mm]", labelpad=2)
    ax.set_ylabel(r"$F$ [N]", labelpad=3)
    CF.despine(ax)
    handles = [Line2D([], [], color=EXP_COL, lw=1.6, alpha=0.85),
               Patch(facecolor=SPRING_COL["NODE"], edgecolor="none"),
               Patch(facecolor=SPRING_COL["AB"], edgecolor="none"),
               Line2D([], [], color="#555555", lw=2.3, ls=LS_FREE, dash_capstyle="round"),
               Line2D([], [], color="#555555", lw=2.5, ls=LS_FRIC, dash_capstyle="butt")]
    ax.legend(handles, ["Experimental", "NODE", "AB", "no friction", "with friction"], loc="upper left",
              frameon=False, fontsize=10, handlelength=1.9, handleheight=0.55, borderaxespad=0.1, labelspacing=0.22)
    title(P, x0 + 0.50 + 1.17, "Reaction force")
    if stand_in:
        P.bg.text(FIG_W - 0.05, 0.05, f"NODE pending ({', '.join(stand_in)}): AB shown in its place", fontsize=8,
                  color="#B22222", ha="right", va="bottom")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return dict(vmax_kPa=vmax, lim_pct=lim, ds_min=float(ds.min()), ds_max=float(ds.max()), s_ref_kPa=s_ref,
                s1_min_kPa=float(s1.min()), curves=curves)


def metrics(tst, curves):
    """Force error against the mean of the two tests on both legs (0.3-4.75 mm), in % of the mean test peak; peaks;
    lift-off (first platen displacement on the way up where the force reaches the after-lift-off plateau)."""
    tl, tu = zip(*[legs(d, F) for d, F in tst])
    tl, tu = np.mean(tl, 0), np.mean(tu, 0)
    peak_t = float(np.mean([F.max() for _, F in tst]))
    out = dict(test_peaks=[float(F.max()) for _, F in tst])
    for key, (g, F) in curves.items():
        fl, fu = legs(g, F)
        e = np.r_[fl - tl, fu - tu]
        out[key] = dict(peak=float(F.max()), rmse_pct=float(100.0 * np.sqrt(np.mean(e ** 2)) / peak_t))
    return out


def caption(runs, cal, sc, m, stand_in):
    dN, dA = runs[("NODE", True)], runs[("AB", True)]
    f1 = lambda v: f"{v:.1f}"  # noqa: E731
    lift = {sp: float(dd["cycle_table"][0][list(dd["cycle_keys"].astype(str)).index("g_liftoff")])
            for sp, dd in (("NODE", dN), ("AB", dA))}
    txt = (
        r"Finite-element simulation of a printed crown disk, an A60 crown through an A30 disk (40~mm in diameter, "
        r"10.5~mm thick), compressed between two platens in a channel die 10.5~mm wide, against two tests. "
        r"The A60 model is the interpolated composition of panel A. Plane strain, with the friction of the channel "
        rf"die: a shear stress \(\tau_\mathrm{{s}} = {cal['tau0_used_kPa']:g}\)~kPa on the faces of the disk where "
        rf"they slide on the walls, and the friction of the top platen on the walls, \(f_p = {cal['f_p_N']:.1f}\)~N, "
        r"both obtained from the tests (Appendix F of the Supplementary Material). One load--unload cycle at "
        r"0.4~mm~s\(^{-1}\) (0.01~s\(^{-1}\)) to a platen displacement of 4.8~mm (12\,\% of the diameter) and back. "
        r"Half model with mirror symmetry, 2400 four-node elements, drawn whole. "
        rf"\textbf{{({LETTER})}} Geometry and mesh: the disk in the channel die; the magnifier shows the mesh at the "
        r"top contact. Largest principal true (Cauchy) stress \(\sigma_1\) per element at the peak, NODE springs "
        rf"(square-root colour scale; elements where all principal stresses are compressive, down to "
        rf"{sc['s1_min_kPa']:.0f}~kPa, take the darkest colour). NODE \(-\) AB: the difference \(\Delta\sigma_1\) of the "
        r"same stress between NODE and AB springs at the peak, element by element, in \% of the peak stress level "
        rf"(the 99.5th percentile of \(\sigma_1\), {sc['s_ref_kPa']:.0f}~kPa; from {sc['ds_min']:.1f} to "
        rf"{sc['ds_max']:.1f}\,\%, colour scale \(\pm\){sc['lim_pct']:g}\,\%). Reaction force \(F\) of the top platen "
        r"against its displacement \(\delta\): the two tests (solid) and the simulation with NODE and AB springs, "
        r"without friction (dotted) and with the friction of the channel die (dashed). Peak forces with friction "
        rf"{f1(m[('NODE', True)]['peak'])}~N (NODE) and {f1(m[('AB', True)]['peak'])}~N (AB), without friction "
        rf"{f1(m[('NODE', False)]['peak'])} and {f1(m[('AB', False)]['peak'])}~N, against {f1(m['test_peaks'][0])} and "
        rf"{f1(m['test_peaks'][1])}~N in the tests; with friction the top platen leaves the disk at \(\delta\) = "
        rf"{lift['NODE']:.2f}~mm (NODE) and "
        rf"{lift['AB']:.2f}~mm (AB). The tests also show stick--slip (sticking, then sudden sliding of the disk on the "
        r"walls: the early force peaks and the oscillations), which the friction model does not include."
    )
    if stand_in:
        txt = f"[NODE RUN PENDING ({', '.join(stand_in)}): the AB run stands in.] " + txt
    return txt


def caption_overlay(runs, sc):
    """The caption of the row with the three crowns in the force panel, and console lines with the numbers."""
    cal_all = json.loads((RES / "friction_calibration.json").read_text(encoding="utf-8"))
    nums, lines = {}, []
    for mat, (tst, (g, F), dd) in sc["overlay"].items():
        tl, tu = zip(*[legs(d, Ft) for d, Ft in tst])
        tl, tu = np.mean(tl, 0), np.mean(tu, 0)
        peak_t = float(np.mean([Ft.max() for _, Ft in tst]))
        fl, fu = legs(g, F)
        rmse = float(100.0 * np.sqrt(np.mean(np.r_[fl - tl, fu - tu] ** 2)) / peak_t)
        nums[mat] = dict(peak=float(F.max()), tests=[float(Ft.max()) for _, Ft in tst], rmse=rmse)
        lines.append(f"{mat}: FE peak {F.max():.1f} N (tests {nums[mat]['tests'][0]:.1f}, {nums[mat]['tests'][1]:.1f}); "
                     f"force RMSE vs the mean test {rmse:.1f} % of its peak; tau_s {cal_all[mat]['tau0_used_kPa']:g} kPa, "
                     f"f_p {cal_all[mat]['f_p_N']:.2f} N")
    tau = ", ".join(f"{cal_all[m]['tau0_used_kPa']:g}" for m in CROWNS)
    fp = ", ".join(f"{cal_all[m]['f_p_N']:.1f}" for m in CROWNS)
    pk = "; ".join(f"{m} {n['peak']:.1f}~N (tests {n['tests'][0]:.1f} and {n['tests'][1]:.1f}~N)" for m, n in nums.items())
    err = ", ".join(f"{n['rmse']:.1f}" for n in nums.values())
    txt = (
        r"Finite-element simulation of printed crown disks, an A60, A70 or A95 crown through an A30 disk (40~mm in "
        r"diameter, 10.5~mm thick), compressed between two platens in a channel die 10.5~mm wide, against two tests of "
        r"each. The A60 model is the interpolated composition of panel A. Plane strain, with the friction of the channel "
        rf"die: a shear stress \(\tau_\mathrm{{s}}\) on the faces of the disk where they slide on the walls "
        rf"({tau}~kPa for A60, A70, A95) and the friction of the top platen on the walls, \(f_p\) ({fp}~N), both "
        r"obtained from the tests (Appendix F of the Supplementary Material). One load--unload cycle at "
        r"0.4~mm~s\(^{-1}\) (0.01~s\(^{-1}\)) to a platen displacement of 4.8~mm (12\,\% of the diameter) and back. "
        r"Half model with mirror symmetry, 2400 four-node elements, drawn whole. "
        rf"\textbf{{({LETTER})}} Geometry and mesh: the A60 crown disk in the channel die; the magnifier shows the mesh "
        r"at the top contact. Largest principal true (Cauchy) stress \(\sigma_1\) per element at the peak, A60 crown, "
        rf"NODE springs (square-root colour scale; elements where all principal stresses are compressive, down to "
        rf"{sc['s1_min_kPa']:.0f}~kPa, take the darkest colour). NODE \(-\) AB: the difference \(\Delta\sigma_1\) of the "
        r"same stress between NODE and AB springs at the peak, element by element, in \% of the peak stress level "
        rf"(the 99.5th percentile of \(\sigma_1\), {sc['s_ref_kPa']:.0f}~kPa; from {sc['ds_min']:.1f} to "
        rf"{sc['ds_max']:.1f}\,\%, colour scale \(\pm\){sc['lim_pct']:g}\,\%). Reaction force \(F\) of the top platen "
        r"against its displacement \(\delta\) for the three crowns: the tests (thin lines) and the simulation with NODE "
        rf"springs and friction (dashed). Peak forces {pk}; force error over the cycle {err}\,\% of the peak (A60, "
        r"A70, A95). The early force peaks and the oscillations of the tests are stick--slip (sticking, then sudden "
        r"sliding on the walls), which the friction model does not include."
    )
    if sc.get("missing"):
        txt = f"[NODE RUN PENDING ({', '.join(sc['missing'])}): the AB run stands in.] " + txt
    return txt, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(CF.FIGS / "crown_A60.png"))
    ap.add_argument("--force", default="overlay", choices=("a60", "overlay"),
                    help="force panel: the three crowns overlaid (NODE, with friction), or the A60 crown alone (NODE "
                         "and AB, without and with friction)")
    a = ap.parse_args()
    cal = calibration()
    tau = cal["tau0_used_kPa"]
    runs, stand_in = {}, []
    for fric in (True, False):
        dA = load("AB", tau if fric else None)
        if dA is None:
            sys.exit(f"no AB run {'with tau_s %g kPa' % tau if fric else 'without friction'} in {RES}")
        dN = load("NODE", tau if fric else None)
        if dN is None:
            stand_in.append("with friction" if fric else "without friction")
            print(f"NODE run {'with' if fric else 'without'} friction not found: the AB run stands in for it")
            dN = dA
        runs[("AB", fric)], runs[("NODE", fric)] = dA, dN
    tst = tests()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sc = draw(runs, tst, cal, out, stand_in, force=a.force)
    if a.force == "overlay":
        cap, lines = caption_overlay(runs, sc)
        out.with_name(out.stem + "_caption.txt").write_text(cap + "\n", encoding="utf-8", newline="\n")
        print(f"written {out} and its caption (force panel: the three crowns overlaid)")
        for ln in lines:
            print(ln)
        return
    m = metrics(tst, sc.pop("curves"))
    cap = caption(runs, cal, sc, m, stand_in)
    out.with_name(out.stem + "_caption.txt").write_text(cap + "\n", encoding="utf-8", newline="\n")
    print(f"written {out} and its caption")
    for (sp, fric), r in ((k, v) for k, v in m.items() if k != "test_peaks"):
        print(f"{sp} {'with' if fric else 'without'} friction: peak {r['peak']:.2f} N (tests {m['test_peaks'][0]:.2f}, "
              f"{m['test_peaks'][1]:.2f}); force RMSE vs the mean test {r['rmse_pct']:.1f} % of its peak")
    print(f"colour scales: sigma_1 0-{sc['vmax_kPa']:g} kPa (min {sc['s1_min_kPa']:.1f}); NODE - AB +-{sc['lim_pct']:g} % "
          f"of {sc['s_ref_kPa']:.1f} kPa (from {sc['ds_min']:.2f} to {sc['ds_max']:.2f} %)")


if __name__ == "__main__":
    main()
