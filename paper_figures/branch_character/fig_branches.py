"""SM Fig. S15 (30 Nov 2026, revised 2-3 Dec 2026): flow laws and character of the nonequilibrium branches B and C in two models.

Rows: (A) the published model (neural-network flow law, NODE springs); (B) semi-closed Option 2 with NODE springs
(branch B linear, branch C power law; main-text Table 4, SM Table S2). Columns: flow law of branch B and of branch C
(flow rate against driving stress, log-log, at the median internal state of the loading windows of the four compression
training tests, only over the stresses those tests reach), and the character map (median local stress exponent against
median local Deborah number over the loading window of each test; one point per branch, composition and rate).
Colours by branch, the same in both models: B oranges, C blues; light A30 to dark A95. Marker size: strain rate of the
test (0.001, 0.01, 0.1, 0.5 s^-1) in every panel; circles branch B, triangles branch C.
Flow-law panels: above each panel, the flow law as written in the main text (neural network: Eqs. 3.21-3.22, Option 2:
Table 4) and where its local stress exponent m = d ln(gdot)/d ln(tau_eff) comes from (measured from the learned law,
or imposed). Markers: the median driving stress of each test over its loading window, placed on the curve. Legend
(inside the panel): (A) the range of the per-test medians of m over the four tests (the values the character map
shows); (B) the same m in all four tests (imposed). Dashed: slope 1 (m = 1), with its slope triangle. Panel
titles name the flow law: positive neural network (A), linear and power law (B).
Character map: inset with the definition of m (dashed frame) and the branch key (left); the regions of the local
Deborah number are named fast (De << 1), slow (De ~ 1) and elastic (De >> 1) and defined above the panel; band
0.7 < m < 1.5: linear; below the panel, the marker-size key 'strain rate [s^-1]' (circle and triangle).
Every legend and inset is placed where it covers no curve, marker or label (checked in display coordinates; the
script prints any overlap).
2 Dec 2026: formulas, rate markers, region names, larger fonts (the figure prints 6.5 in wide in the SM, so it
is drawn 16 in wide with fonts of 15-28 pt); m ranges in the legends of (A), m alone in (B), legends inside the panels,
slope triangle, model names in the panel titles, size key titled 'strain rate'.
Loading window: |tau| > 10 % of its loading maximum and gdot > 0 (branch_timescales.active_mask). The Option 2 curves
stop below the flow-rate limit of the semi-closed implementation (FLOW_CAP).
Data: branch_timescales_flowgrid.csv and branch_timescales.json (branch_timescales.py), branch_timescales_tests.csv
(median driving stress of each test), the certified references of the Option 2 checkpoint (visco/certificate/refs,
read through branch_timescales.job_semi) and character_all.csv (character_all.py). Training compositions only;
checkpoints are only read.
usage (from this folder): py -3.13 -B fig_branches.py   -> FigureS15.png (SM Fig. S15) next to this script.
To recompute its data: py -3.13 branch_timescales.py (about 100 s), then py -3.13 -B character_all.py (README.md).
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea, VPacker
from matplotlib.path import Path as MPath
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import branch_timescales as BT  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "font.size": 18, "axes.linewidth": 1.3,
                     "xtick.major.width": 1.2, "ytick.major.width": 1.2, "xtick.minor.width": 0.9,
                     "ytick.minor.width": 0.9, "xtick.major.size": 6.5, "ytick.major.size": 6.5,
                     "xtick.minor.size": 3.5, "ytick.minor.size": 3.5, "xtick.labelsize": 17,
                     "ytick.labelsize": 17, "axes.labelsize": 19, "mathtext.fontset": "custom",
                     "mathtext.rm": "Cambria", "mathtext.it": "Cambria:italic", "mathtext.bf": "Cambria:bold",
                     "mathtext.fallback": "stix"})   # math in Cambria (as Figs. 1, 2; 3 Dec 2026)
COMPS = ["A30 Black", "A50 Black", "A70 Black", "A85 Grey", "A95 Grey"]
LABEL = {c: c.split()[0] for c in COMPS}
CMAPS = {"B": plt.cm.Oranges, "C": plt.cm.Blues}
COL = {b: dict(zip(COMPS, CMAPS[b](np.linspace(0.40, 1.0, len(COMPS))))) for b in "BC"}
MARK = {"B": "o", "C": "^"}
RATE_SIZE = {"0p001ps": 30, "0p01ps": 65, "0p1ps": 120, "0p5ps": 200}      # marker area [pt^2]
RATE_TEXT = {"0p001ps": "0.001", "0p01ps": "0.01", "0p1ps": "0.1", "0p5ps": "0.5"}
GREY = "0.30"
RATE = {"0p001ps": 0.001, "0p01ps": 0.01, "0p1ps": 0.1, "0p5ps": 0.5}            # nominal strain rate [s^-1]
VIS_TOL = 0.1          # a test passes through the curve where its flow rate is within 0.1 in log10 (x1.26) of it
VIS_DT = 0.03          # margin in log10 of stress at both ends of the range the tests pass through
TICK_LAM = 0.6         # right-edge ticks: gdot of a branch that follows the test, sqrt(3/2) rate / lam, at lam = 0.6
LEGEND_KW = dict(frameon=True, edgecolor="0.6", fancybox=False, framealpha=1.0, fontsize=15, title_fontsize=15,
                 handlelength=1.0, handletextpad=0.4, labelspacing=0.2, borderpad=0.35, borderaxespad=0.45)

# flow law of each model, as written in the main text (Eqs. 3.21-3.22; Table 4), and where m comes from
FORMULA = {
    ("nn", "B"): (r"$\dot{\gamma}^{(B)} = \tau_{\mathrm{eff}}^{(B)}\times\phi_{\theta}^{(B)}"
                  r"(\tau_{\mathrm{eff}}^{(B)},\,q^{(B)},\,Z),\;\;\phi_{\theta}^{(B)}\geq 0$",
                  r"$m = 1 + \dfrac{d\,\ln\phi_{\theta}^{(B)}}{d\,\ln\tau_{\mathrm{eff}}^{(B)}}$  (measured)"),
    ("nn", "C"): (r"$\dot{\gamma}^{(C)} = \tau_{\mathrm{eff}}^{(C)}\times\phi_{\theta}^{(C)}"
                  r"(\tau_{\mathrm{eff}}^{(C)},\,q^{(C)},\,Z),\;\;\phi_{\theta}^{(C)}\geq 0$",
                  r"$m = 1 + \dfrac{d\,\ln\phi_{\theta}^{(C)}}{d\,\ln\tau_{\mathrm{eff}}^{(C)}}$  (measured)"),
    ("opt2", "B"): (r"$\dot{\gamma}^{(B)} = K^{(B)}(Z)\times\dfrac{\tau_{\mathrm{eff}}^{(B)}}{f_{1}^{(B)}(u^{(B)})}$",
                    r"$m = 1$  (imposed)"),
    ("opt2", "C"): (r"$\dot{\gamma}^{(C)} = K^{(C)}(Z)\times\left(\dfrac{\tau_{\mathrm{eff}}^{(C)}}"
                    r"{f_{2}^{(C)}(u^{(C)})}\right)^{m^{(C)}(Z)}$",
                    r"$m = m^{(C)}(Z)$  (imposed)"),
}
SUBTITLE = {("nn", "B"): "(positive neural network)", ("nn", "C"): "(positive neural network)",
            ("opt2", "B"): "(linear)", ("opt2", "C"): "(power law)"}
REGIONS = [(r"$\mathbf{fast}$: relaxes much faster than the test (De $\ll$ 1)"),
           (r"$\mathbf{slow}$: relaxes during the test (De $\approx$ 1)"),
           (r"$\mathbf{elastic}$: does not relax (De $\gg$ 1)")]


# ---- flow-law curves and the median local exponent over the loading, per model -------------------------------------
def visited_mask(tau, gd, t_s, g_s):
    """Stress range of a flow-law curve (tau, gd) through which the tests pass: from the lowest to the highest stress
    of the loading samples (t_s, g_s) of the four tests whose flow rate lies within VIS_TOL (log10) of the curve's
    flow rate at that stress (plus VIS_DT in log10 at both ends). Outside it the curve is the network (or the form)
    away from the states the tests visit, and it is not drawn."""
    lt, lg = np.log10(tau), np.log10(gd)
    ls, lgs = np.log10(t_s), np.log10(g_s)
    inr = (ls >= lt[0]) & (ls <= lt[-1])
    on = inr & (np.abs(lgs - np.interp(ls, lt, lg)) <= VIS_TOL)
    if not on.any():
        return np.zeros(len(lt), bool)
    return (lt >= ls[on].min() - VIS_DT) & (lt <= ls[on].max() + VIS_DT)


def nn_curves():
    """Published model: the flow grid of branch_timescales.py at the median internal state, the median local
    exponent over the pooled loading windows of the four tests (flow_grid path_m), and the nodes the tests pass
    through (loading windows of the stored trajectories, branch_timescales_plotdata.npz)."""
    g = pd.read_csv(HERE / "branch_timescales_flowgrid.csv")
    g = g[(g.variant == "NODE") & (g.level == "median") & g.reached]
    pm = json.loads((HERE / "branch_timescales.json").read_text(encoding="utf-8"))["NODE"]
    tr = np.load(HERE / "branch_timescales_plotdata.npz", allow_pickle=False)
    out = {}
    for c in COMPS:
        for b in "BC":
            d = g[(g.composition == c) & (g.branch == b)].sort_values("tau")
            t_s, g_s = [], []
            for rk in RATE_SIZE:
                k = f"traj__{LABEL[c]}__{rk}__"
                tau, gdt, load = tr[k + b + "__tau"], tr[k + b + "__gdot"], tr[k + "phase"] == 0
                act = load & (tau > BT.ACTIVE * float(np.max(tau[load]))) & (gdt > 0)
                t_s.append(tau[act])
                g_s.append(gdt[act])
            tau, gd = d.tau.to_numpy(), d.gdot.to_numpy()
            vis = visited_mask(tau, gd, np.concatenate(t_s), np.concatenate(g_s))
            out[(c, b)] = (tau, gd, float(pm[c]["flow_grid"][b]["path_m"]["median"]), vis)
            print(f"NN {LABEL[c]} {b}: curve {tau[0]:.3g}-{tau[-1]:.3g} MPa, passed through by the tests "
                  f"{tau[vis].min():.3g}-{tau[vis].max():.3g} MPa ({vis.sum()}/{len(vis)} nodes)", flush=True)
    return out


def option2_curves():
    """Option 2 (NODE springs), as branch_timescales.flow_grid: the stress range reached, at the median internal state
    of the pooled loading windows of the four tests, and the median local exponent over those windows."""
    out = {}
    for c in COMPS:
        recs = [BT.job_semi("semi_NODE", c, rk) for rk in BT.RATE_KEYS]
        model = BT.semi_model("semi_NODE", c)
        for b in "BC":
            I1v, ms, capped, t_s, g_s, tau_lo, tau_hi = [], [], [], [], [], math.inf, 0.0
            for rec in recs:
                act, tmax = BT.active_mask(rec, b)
                I1v.append(rec[b]["I1v"][act])
                ms.append(rec[b]["m"][act])
                capped.append(rec[b]["clip"][act])
                t_s.append(np.abs(rec[b]["tau_s"])[act])
                g_s.append(rec[b]["gdot"][act])
                tau_lo = min(tau_lo, BT.ACTIVE * tmax)
                tau_hi = max(tau_hi, float(np.max(np.abs(rec[b]["tau_s"]))))
            lamc = math.sqrt(float(np.median(np.concatenate(I1v))) / 3.0)
            tau = np.geomspace(tau_lo, tau_hi, 61)
            graw = np.array([model[b].flow.gamma_raw(float(x), lamc) for x in tau])
            keep = (graw > 0.0) & (graw < BT.MR.FLOW_CAP)
            m_all, cap = np.concatenate(ms), np.concatenate(capped)
            m_med = BT.stats(m_all)["median"]
            vis = visited_mask(tau[keep], graw[keep], np.concatenate(t_s), np.concatenate(g_s))
            out[(c, b)] = (tau[keep], graw[keep], m_med, vis)
            print(f"Option 2 {LABEL[c]} {b}: curve {tau[keep][0]:.3g}-{tau[keep][-1]:.3g} MPa, passed through by the "
                  f"tests {tau[keep][vis].min():.3g}-{tau[keep][vis].max():.3g} MPa ({vis.sum()}/{len(vis)} nodes)",
                  flush=True)
            print(f"Option 2 {LABEL[c]} {b}: loading points at the flow-rate limit {100 * cap.mean():.1f} %, "
                  f"median m {m_med:.2f} (without them {BT.stats(m_all[~cap])['median']:.2f}); "
                  f"curve kept {keep.sum()}/{len(tau)} points", flush=True)
    return out


def test_points(variant, curves):
    """Median driving stress of each test over its loading window (branch_timescales_tests.csv), placed on the
    flow-law curve of its composition (log-log interpolation); only where the tests pass through the curve."""
    t = pd.read_csv(HERE / "branch_timescales_tests.csv")
    t = t[t.variant == variant]
    out = {}
    for c in COMPS:
        for b in "BC":
            tau, gd, _, vis = curves[(c, b)]
            keep = gd > 0
            lt, lg = np.log10(tau[keep]), np.log10(gd[keep])
            for rk in RATE_SIZE:
                row = t[(t.composition == c) & (t.branch == b) & (t.rate_key == rk)]
                x = math.log10(float(row.tau_active_median.iloc[0]))
                if not lt[0] - 1e-9 <= x <= lt[-1] + 1e-9:
                    print(f"  {variant} {LABEL[c]} {b} {rk}: median stress {10 ** x:.3g} MPa outside the curve "
                          f"[{10 ** lt[0]:.3g}, {10 ** lt[-1]:.3g}] MPa: no marker", flush=True)
                    continue
                if not vis[keep][int(np.argmin(np.abs(lt - x)))]:
                    print(f"  {variant} {LABEL[c]} {b} {rk}: median stress {10 ** x:.3g} MPa on a part of the curve "
                          f"the tests do not pass through: no marker", flush=True)
                    continue
                out[(c, b, rk)] = (10 ** x, 10 ** float(np.interp(x, lt, lg)))
    return out


def m_range(chars, c, b):
    """Range of the per-test medians of m (the four points of the character map)."""
    v = chars[(chars.composition == c) & (chars.branch == b)].m_median.to_numpy()
    return float(v.min()), float(v.max())


# ---- overlap checks (display coordinates) ---------------------------------------------------------------------------
def _renderer():
    return fig.canvas.get_renderer()


def _line_points(ln):
    """Display coordinates of a line, densified to about one point per pixel."""
    xy = ln.get_transform().transform(ln.get_xydata())
    xy = xy[np.all(np.isfinite(xy), axis=1)]
    if len(xy) == 0:
        return xy
    seg = [xy[:1]]
    for p, q in zip(xy[:-1], xy[1:]):
        n = max(int(np.hypot(*(q - p))), 1)
        seg.append(p + (q - p) * np.linspace(0, 1, n + 1)[1:, None])
    return np.vstack(seg)


def polygon_hits(ax, poly, skip=()):
    """Curves and markers of ax inside the polygon poly (display coordinates); the lines in skip are ignored."""
    path = MPath(np.vstack([poly, poly[:1]]), closed=True)
    out = []
    for ln in ax.get_lines():
        pts = _line_points(ln)
        if not any(ln is s for s in skip) and len(pts) and path.contains_points(pts).any():
            out.append(f"line {ln.get_color()}")
    for coll in ax.collections:
        if isinstance(coll, PathCollection):
            xy = coll.get_offset_transform().transform(coll.get_offsets())
            if path.contains_points(xy).any():
                out.append("marker")
    return out


def hits(ax, bbox, margin=3.0, texts=(), skip=()):
    """Curves (densified), markers and texts of ax that enter bbox (display units, enlarged by margin pixels);
    the lines in skip are ignored."""
    x0, y0, x1, y1 = bbox.x0 - margin, bbox.y0 - margin, bbox.x1 + margin, bbox.y1 + margin
    out = []
    for ln in ax.get_lines():
        if any(ln is s for s in skip):
            continue
        pts = _line_points(ln)
        if len(pts) == 0:
            continue
        w = ln.get_linewidth() * fig.dpi / 72.0 / 2.0
        if np.any((pts[:, 0] > x0 - w) & (pts[:, 0] < x1 + w) & (pts[:, 1] > y0 - w) & (pts[:, 1] < y1 + w)):
            out.append(f"line {ln.get_color()}")
    for coll in ax.collections:
        if not isinstance(coll, PathCollection):
            continue
        xy = coll.get_offset_transform().transform(coll.get_offsets())
        sizes = np.broadcast_to(coll.get_sizes(), (len(xy),))
        r = np.sqrt(sizes) / 2.0 * fig.dpi / 72.0
        if np.any((xy[:, 0] > x0 - r) & (xy[:, 0] < x1 + r) & (xy[:, 1] > y0 - r) & (xy[:, 1] < y1 + r)):
            out.append("marker")
    for t in texts:
        e = t.get_window_extent(_renderer())
        if e.x0 < x1 and e.x1 > x0 and e.y0 < y1 and e.y1 > y0:
            out.append(f"text '{t.get_text()[:20]}'")
    return out


def place_legend(ax, handles, labels, title, candidates, name, **kw):
    """The first candidate location where the legend covers no curve, marker or text of ax."""
    texts = [t for t in ax.texts]
    best = None
    for loc in candidates:
        leg = ax.legend(handles, labels, title=title, loc=loc, **{**LEGEND_KW, **kw})
        h = hits(ax, leg.get_window_extent(_renderer()), texts=texts)
        if not h:
            print(f"  legend {name}: {loc}", flush=True)
            return leg
        if best is None or len(h) < len(best[1]):
            best = (loc, h)
        leg.remove()
    print(f"  WARNING legend {name}: no free place; {best[0]} covers {best[1]}", flush=True)
    return ax.legend(handles, labels, title=title, loc=best[0], **{**LEGEND_KW, **kw})


def report(ax, artist, name, others=(), skip=()):
    bbox = artist if hasattr(artist, "x0") else artist.get_window_extent(_renderer())
    h = hits(ax, bbox, texts=others, skip=skip)
    print(f"  {name}: " + ("free" if not h else "WARNING covers " + ", ".join(h)), flush=True)


# ---- panels -----------------------------------------------------------------------------------------------------------
def flow_panel(p, curves, pts, chars, b, key):
    for c in COMPS:                                  # only the part of each curve the tests pass through
        tau, gd, _, vis = curves[(c, b)]
        keep = (gd > 0) & vis
        p.loglog(tau, np.where(keep, gd, np.nan), color=COL[b][c], lw=3.0, solid_capstyle="round", zorder=2)
    for rk in reversed(list(RATE_SIZE)):            # largest first, so that the smaller markers stay visible
        for c in COMPS:
            if (c, b, rk) in pts:
                x, y = pts[(c, b, rk)]
                p.scatter([x], [y], s=RATE_SIZE[rk], marker=MARK[b], color=COL[b][c], edgecolor="white",
                          linewidth=1.0, zorder=4)
    # slope 1 (m = 1) in the free upper-left corner, with its slope triangle (one decade of tau_eff, one of gdot)
    k, t1 = 25.0, 4e-3
    xg = np.array([1.5e-3, 7e-2])
    dash, = p.loglog(xg, k * xg, color="0.45", ls="--", lw=1.4, zorder=1)
    tri, = p.plot([t1, t1, 10 * t1], [k * t1, 10 * k * t1, 10 * k * t1], color="0.45", lw=1.2, zorder=1)
    rise = p.text(t1 / 1.15, math.sqrt(10) * k * t1, r"$m = 1$", ha="right", va="center", fontsize=15.5, color=GREY)
    p.set_xlim(5e-4, 200)                            # room on the right for the test-rate labels
    p.set_ylim(1e-11, 10)
    p.set_yticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e0])
    # test strain rates on the right edge: the flow rate of a branch that follows the test, sqrt(3/2) rate / lam
    trans = blended_transform_factory(p.transAxes, p.transData)
    ticks, rate_labels = [], []
    for rk in RATE_SIZE:
        gt = math.sqrt(1.5) * RATE[rk] / TICK_LAM
        ticks += p.plot([0.958, 1.0], [gt, gt], transform=trans, color="0.30", lw=2.0, solid_capstyle="butt", zorder=3)
        rate_labels.append(p.text(0.948, gt, RATE_TEXT[rk], transform=trans, ha="right", va="center", fontsize=14,
                                  color=GREY))
    rate_labels.append(p.text(0.995, math.sqrt(1.5) * RATE["0p001ps"] / TICK_LAM / 2.6, r"$|\dot{\lambda}|$ [s$^{\mathregular{-1}}$]",
                              transform=trans, ha="right", va="top", fontsize=14, color=GREY))   # below the ticks
    p.set_xlabel(r"driving stress $\tau_{\mathrm{eff}}^{(%s)}$ [MPa]" % b)
    p.set_ylabel(r"flow rate $\dot{\gamma}^{(%s)}$ [s$^{\mathregular{-1}}$]" % b)
    p.tick_params(which="both", direction="out")
    report(p, rise, f"{key} {b}: slope triangle, label m = 1", skip=(dash, tri))
    for tk, rk in zip(ticks, RATE_SIZE):
        report(p, tk.get_window_extent(_renderer()), f"{key} {b}: rate tick {RATE_TEXT[rk]}", skip=(tk,))
    for lab in rate_labels:
        report(p, lab, f"{key} {b}: rate label {lab.get_text()}", skip=tuple(ticks))
    h = polygon_hits(p, tri.get_transform().transform(tri.get_xydata()), skip=(dash, tri))
    print(f"  {key} {b}: slope triangle: " + ("free" if not h else "WARNING covers " + ", ".join(h)), flush=True)
    hs = [Line2D([], [], color=COL[b][c], lw=3.0) for c in COMPS]
    if key == "nn":                                  # learned law: m varies between the tests -> its range
        ls = [f"{LABEL[c]}  {m_range(chars, c, b)[0]:.1f}–{m_range(chars, c, b)[1]:.1f}" for c in COMPS]
        title = "range of $m$\nper test"
    else:                                            # Option 2: m imposed, the same in every test
        ls = [f"{LABEL[c]}  {curves[(c, b)][2]:.1f}" for c in COMPS]
        title = "same $m$ in\nall four tests"
    place_legend(p, hs, ls, title, ["lower left", "center left"], f"{key} {b}")      # left side


def character_panel(q, rows, key):
    q.axhspan(0.7, 1.5, color="#e6edf5", zorder=0)
    q.axvline(1.0, color="0.40", lw=1.2, ls=":", zorder=1)          # De_loc = 1: relaxation time = test time
    for (c, b), gg in rows.groupby(["composition", "branch"]):
        gg = gg.set_index("rate_key").loc[list(RATE_SIZE)]
        xs, ys = gg.De_loc_median.to_numpy(), gg.m_median.to_numpy()
        q.plot(xs, ys, color=COL[b][c], lw=1.2, zorder=2)
        q.scatter(xs, ys, s=list(RATE_SIZE.values()), marker=MARK[b], color=COL[b][c], edgecolor="white",
                  linewidth=0.9, zorder=3)
    q.set_xscale("log")
    q.set_xlim(1e-8, 1e4)
    q.set_xticks([1e-8, 1e-6, 1e-4, 1e-2, 1e0, 1e2, 1e4])
    q.set_ylim(-0.6, 13.1)
    q.set_yticks(range(0, 11, 2))
    # two arrows of the same length (in decades) that start at the dotted line De_loc = 1, with the meaning of each
    # side next to the line (faster / slower in bold)
    y_arr = 11.85
    q.plot([1.0], [y_arr], "o", ms=6, color="0.30", zorder=5)
    arrows = [q.annotate("", xy=(10.0 ** (sgn * 1.6), y_arr), xytext=(1.0, y_arr), xycoords="data",
                         arrowprops=dict(arrowstyle="-|>", color="0.30", lw=1.8, mutation_scale=20, shrinkA=0,
                                         shrinkB=0), zorder=4) for sgn in (-1, 1)]
    sty = dict(color=GREY, fontsize=15)

    def side(word, x, align):
        box = VPacker(children=[HPacker(children=[TextArea("relaxes ", textprops=sty),
                                                  TextArea(word, textprops={**sty, "fontweight": "bold"})],
                                        sep=0, align="baseline"),
                                TextArea("than the test", textprops=sty)], sep=3, align=align)
        return q.add_artist(AnnotationBbox(box, (x, 11.3), xycoords="data", frameon=False, pad=0.0, zorder=5,
                                           box_alignment=(1.0 if align == "right" else 0.0, 1.0)))

    sides = [side("faster", 10 ** -0.10, "right"), side("slower", 10 ** 0.10, "left")]
    # which branch relaxes faster in this model (no numbers); B and C in bold, in the colours of their branches
    word = {"nn": "slower", "opt2": "faster"}[key]
    plain = dict(color="0.15", fontsize=15.5)

    def bold(b):
        return TextArea(b, textprops=dict(color=COL[b]["A70 Black"], fontsize=16.5, fontweight="bold"))

    box = VPacker(children=[HPacker(children=[bold("B"), TextArea(" relaxes", textprops=plain)], sep=0, align="baseline"),
                            HPacker(children=[TextArea(word, textprops={**plain, "fontweight": "bold"}),
                                              TextArea(" than ", textprops=plain), bold("C")], sep=0,
                                    align="baseline")], sep=4, align="right")
    cmp = q.add_artist(AnnotationBbox(box, (10 ** 3.92, 5.6), xycoords="data", box_alignment=(1.0, 0.5),
                                      frameon=False, pad=0.0, zorder=5))
    tags = []
    lin = q.text(8e3, 1.1, "linear\n" + r"($m \approx 1$)", ha="right", va="center", fontsize=15, color=GREY,
                 linespacing=1.1)
    # left column: definition of m (dashed frame) and the branch key, clear of the vertical axis
    inset = q.text(0.075, 0.635, r"$m = \dfrac{d\,\ln\dot{\gamma}}{d\,\ln\tau_{\mathrm{eff}}}$", transform=q.transAxes,
                   ha="left", va="center", fontsize=21, zorder=5,
                   bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.35", lw=0.9, ls=(0, (4, 2.5))))
    hb = [Line2D([], [], ls="none", marker=MARK[b], ms=10, color=COL[b]["A70 Black"], mec="white") for b in "BC"]
    leg = q.legend(hb, ["branch B", "branch C"], loc="center left", bbox_to_anchor=(0.06, 0.345), ncol=1,
                   **{**LEGEND_KW, "fontsize": 15.5, "handletextpad": 0.3, "borderaxespad": 0.0})
    q.add_artist(leg)
    q.set_xlabel(r"median $\mathrm{De}_{\mathrm{loc}} = t_{\mathrm{loc}}\,|\dot{\lambda}|$")
    q.set_ylabel("$m$ per test\n(median over the loading)")
    q.tick_params(which="both", direction="out")
    for art, name in ((inset, "inset m"), (leg, "branch key"), (lin, "label linear"), (cmp, "branch comparison"),
                      (sides[0], "text faster"), (sides[1], "text slower"),
                      (arrows[0], "arrow left"), (arrows[1], "arrow right")):
        report(q, art, f"map {key}: {name}", others=[t for t in tags + [inset, lin] if t is not art])
    # marker-size key below the panel: circle (branch B) and triangle (branch C) at each size
    hr = [(Line2D([], [], ls="none", marker="o", ms=math.sqrt(s), color="0.5", mec="white"),
           Line2D([], [], ls="none", marker="^", ms=math.sqrt(s), color="0.5", mec="white"))
          for s in RATE_SIZE.values()]
    q.legend(hr, [RATE_TEXT[rk] for rk in RATE_SIZE], loc="upper center", bbox_to_anchor=(0.5, -XAX / PH), ncol=4,
             frameon=False, fontsize=15.5, title=r"strain rate [s$^{\mathregular{-1}}$]", title_fontsize=15.5,
             handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)}, handlelength=2.0, handletextpad=0.3,
             columnspacing=1.2, borderaxespad=0.0)


# ---- figure -------------------------------------------------------------------------------------------------------------
CHAR = pd.read_csv(HERE / "character_all.csv")
CHAR_NN = CHAR[(CHAR.model == "nn_NODE") & CHAR.composition.isin(COMPS)]
CHAR_O2 = CHAR[(CHAR.model == "opt2_NODE") & CHAR.composition.isin(COMPS)]
CURVES_NN, CURVES_O2 = nn_curves(), option2_curves()
ROWS = [("Fully data-driven (NODE springs)", "nn", CURVES_NN, test_points("NODE", CURVES_NN), CHAR_NN),
        ("Semi-closed form, Option 2 (NODE springs)", "opt2", CURVES_O2, test_points("semi_NODE", CURVES_O2), CHAR_O2)]
OUT = HERE / "FigureS15.png"                     # SM Fig. S15

# layout in inches: [y label | B flow | gap | C flow | gap | map | margin]; per row: row title, panel titles,
# header (formulas; region names), plot, x axis, marker-size key (below the map)
W = 16.0
LM, WB, G1, G2, RM = 1.35, 3.4, 1.35, 1.25, 0.3
WM = W - (LM + 2 * WB + G1 + G2 + RM)
X0 = [LM, LM + WB + G1, LM + 2 * WB + G1 + G2]
WIDTH = [WB, WB, WM]
TOP, ROWT, PT, PH, XAX, LEG, GAP, BOT = 0.10, 0.52, 0.42, 3.8, 0.9, 0.80, 0.28, 0.08
HDR = [1.72, 1.42]          # header band per row: (A) has the model on a second title line
ROW_H = [ROWT + PT + h + PH + XAX + LEG for h in HDR]
H = TOP + sum(ROW_H) + GAP + BOT
fig = plt.figure(figsize=(W, H))


def ftext(x, y, s, **kw):
    """Figure text at (x, y) in inches from the lower-left corner."""
    return fig.text(x / W, y / H, s, **kw)


for i, (title, key, curves, pts, chars) in enumerate(ROWS):
    ytop = H - TOP - sum(ROW_H[:i]) - i * GAP
    ftext(0.08, ytop - ROWT / 2, "AB"[i], ha="left", va="center", fontsize=28, fontweight="bold")
    ftext(W / 2, ytop - ROWT / 2, title, ha="center", va="center", fontsize=20, fontweight="bold")
    ypt = ytop - ROWT - PT / 2                       # panel titles
    yhd = ytop - ROWT - PT                           # top of the header band
    ybot = ytop - ROWT - PT - HDR[i] - PH            # bottom of the plots
    axs = [fig.add_axes([X0[j] / W, ybot / H, WIDTH[j] / W, PH / H]) for j in range(3)]
    for j, b in enumerate("BC"):
        flow_panel(axs[j], curves, pts, chars, b, key)
        tt = ftext(X0[j], ypt, f"branch {b}: flow law", ha="left", va="center", fontsize=19, fontweight="bold")
        # the model of the flow law, after the title if it fits before the next panel, else on a line below it
        ytop_f = yhd
        st = ftext(tt.get_window_extent(_renderer()).x1 / fig.dpi + 0.12, ypt, SUBTITLE[(key, b)], ha="left",
                   va="center", fontsize=18)
        if st.get_window_extent(_renderer()).x1 / fig.dpi > X0[j] + WB + G1 - 0.25:
            st.set_position((X0[j] / W, (ypt - 0.36) / H))
            ytop_f = yhd - 0.30
        l1, l2 = FORMULA[(key, b)]
        t1 = ftext(X0[j] - 0.05, ytop_f - 0.02, l1, ha="left", va="top", fontsize=17.5)
        y1 = t1.get_window_extent(renderer=_renderer()).y0 / fig.dpi     # bottom of line 1 [in]
        t2 = ftext(X0[j] - 0.05, y1 - 0.10, l2, ha="left", va="top", fontsize=17.5)
        y2 = t2.get_window_extent(renderer=_renderer()).y0 / fig.dpi
        if y2 < ybot + PH + 0.05:
            print(f"  WARNING header {key} {b}: formulas reach {ybot + PH - y2:.2f} in below the top of the plot")
    character_panel(axs[2], chars, key)
    ftext(X0[2], ypt, "character map", ha="left", va="center", fontsize=19, fontweight="bold")
fig.savefig(OUT, dpi=300)
print("saved", OUT, f"({W:.1f} x {H:.2f} in)")
