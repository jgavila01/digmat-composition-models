"""The numerical implementation of the FE model, the figure of the Supplementary Material -> ../figures/fem/fem_algorithm_sm.png

Reads saved results only (JAX is not imported). Few words on the figure; the explanations are in the SM text and the
caption (Appendix F of the Supplementary Material), which also holds the pseudocode of the global Newton.
  A  the model at each Gauss point and its update in one diagram: spring A in parallel with the Maxwell branches B and
     C (left), and the update of one Gauss point of the plane-strain element of the channel-die simulation of Fig. 7C
     (fem_planestrain.py) over a load step (right):
       kinematics and branch A: F = diag(F2, 1) (lam3 = 1 between the walls), J = det F2 = det F; the material point
         of the plane-stress code (fem_core.make_point, unchanged) receives the isochoric part
         Fb = J^(-1/3) F = diag(Fb2, 1 / det Fb2), Fb2 = J^(-1/3) F2, and builds sigma_A = alpha_A(I1b) Bb from it;
       the substeps of B and C at Fb (the internal variables Cv^-1 belong to the isochoric deformation), each with two
         implicit SDIRK2 stages made of an elastic trial, a local Newton and an exponential map;
       closure: the deviatoric part of the material point's stress (its own sigma_33 = 0 drops out with dev), plus
         the element pressure p_e = kappa (theta_e - 1) of the mean-dilatation (Q1-P0) penalty (theta_e = current over
         reference area of the element): Kirchhoff tau = dev(sigma_A + sigma_B + sigma_C) + p_e J I, P = tau F^-T,
         and the stress on the channel walls sigma_33 = tau_33 / J;
     with the JAX transformations that turn it into the element routines (jit + vmap over all Gauss points; jacfwd for
     the deviatoric tangent dP_dev/dF at each Gauss point, while the volumetric tangent kappa / V_e g g^T + p_e dg/du
     and the wall friction are added per element, fem_planestrain.PlaneStrainFE.volumetric_tangent and _friction;
     lax.scan over the substeps; custom_jvp for the local Newton) and the cost of one call of the material point
     (timing_*_m8.json: forces and tangents of 8000 Gauss points, measured with the plane-stress kernel, whose material
     point the plane-strain element calls unchanged; not re-measured). The substep count is the run's (its log).
  B  convergence and accuracy: the global Newton residual against the iteration in every solve of the channel-die run
     of Fig. 7C (A60 crown in an A30 disk, NODE springs, wall friction tau0), one representative solve highlighted:
     among the steps solved in one Newton solve with at least one order triple, those of the most common solve length,
     then the order closest to the run's median (not the longest solve: that one is the run's outlier, and not the
     order closest to 2: that is its best case). Order: the median of p = log(r_k+1 / r_k) / log(r_k / r_k-1) over the
     decreasing triples whose last residual is above 1e-9 of the peak force (1.6e-8 N), the rule of
     crown_channel.summary, so the label equals the run's log. Round-off depresses p only for the triples ending
     within about 10 times the smallest residual of the run; with the threshold anywhere between 10 and 100 times the
     smallest residual the median stays at 1.69-1.75 (NODE) and 1.68-1.74 (AB). Keeping only the triples that end
     above the tolerance gives 1.80 (1.81 with AB), but only because it drops mostly the two-iteration solves (their
     one triple ends below the tolerance by construction; their first Newton step removes the predictor's mostly
     volumetric residual by about four decades, hence p of about 1.4): a selection, not a round-off correction. The
     console prints these alternatives.
     Right: the error against the step size of backward Euler and SDIRK2 at one Gauss point in uniaxial compression
     (fem_checks.py --part integrator; A30, NODE springs; its rate from the part's program), circled at the grid h
     nearest to the substep of the run's regular load steps (their most common dt in step_t / n_sub = 0.249 s / 8; the
     regular steps are slightly shorter than d eps / rate = 0.25 s because fem_core.load_program divides the rest of
     each leg into equal steps after the graded start)
Sources: results/channel/channel_A60crown_NODE_m20_tau{T}kPa.npz and its _log.txt, T = tau0_used_kPa of A60 in
results/channel/friction_calibration.json, or TAU0_KPA below when that file is absent; checked against the run's own
wall_tau (the AB run with the same friction stands in until the NODE run exists: flagged on the figure in small red
text and on the console), results/parts/integrator_NODE.json/.npz (integrator_AB until the NODE part exists),
results/parts/timing_*_m8.json.
Colours: branches cyan A, magenta B, gold C (colour-difference check: CVD dE 10.3, normal-vision dE 29.0);
green marks the automatic-differentiation thread (jacfwd, custom_jvp, dP_dev/dF, the highlighted Newton solve).
Usage (from loading_scenarios/fem):  py -3.13 -B fem_algorithm_figure.py [--out other.png] [--allow-stand-in]
  -> the PNG and its proposed caption next to it, <name>_caption.txt (LaTeX; flagged while the AB run stands in).
  While the AB run stands in, the default output (the figure of the paper) is refused unless --allow-stand-in.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

RESULTS = HERE / "results"
PARTS = RESULTS / "parts"
CHANNEL = RESULTS / "channel"
OUT = HERE.parent / "figures" / "fem" / "fem_algorithm_sm.png"
CROWN = "A60crown"                      # the disk of Fig. 7C: an A60 crown through an A30 disk
N_SUB_DEFAULT = 8                       # fem_core.N_SUB (fem_core imports JAX: not imported here)
# tau0_used_kPa of A60 in results/channel/friction_calibration.json (17 Dec 2026), used only when that file is absent;
# either way the value must equal the wall_tau stored in the run
TAU0_KPA = {"A60": 3.8}

# ---- colours ---------------------------------------------------------------------------------------------------------
BR = {"A": "#1690CE", "B": "#C3268C", "C": "#E2A11C"}          # cyan, magenta, gold, for a white page
BR_TEXT = {"A": "white", "B": "white", "C": "#2B2B2B"}
AD = "#2E8B57"                                                 # automatic differentiation (tangent) thread
INK, MID, LIGHT = "#222222", "#5E646B", "#A3A9B0"
EDGE, PILL, LOOP = "#C6CCD3", "#EEF1F4", "#F6F7F9"
FLAG = "#B22222"                                               # a stand-in run (the NODE run is pending)
MONO = ["Consolas", "DejaVu Sans Mono"]

FIG_W, FIG_H = 10.6, 7.9


def style():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 11.5, "axes.labelsize": 12, "xtick.labelsize": 11,
        "ytick.labelsize": 11, "axes.grid": False, "axes.linewidth": 0.9, "xtick.major.width": 0.9,
        "ytick.major.width": 0.9, "xtick.major.size": 4.0, "ytick.major.size": 4.0, "savefig.dpi": 300,
        # math symbols in the Word equation style (Cambria), as Figures 1 and 2 of the paper (3 Dec 2026); words and
        # tick numbers stay Arial
        "mathtext.fontset": "custom", "mathtext.rm": "Cambria", "mathtext.it": "Cambria:italic",
        "mathtext.bf": "Cambria:bold", "mathtext.bfit": "Cambria:bold:italic", "mathtext.sf": "Arial",
        "mathtext.fallback": "stix",
        "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "text.color": INK,
        "axes.edgecolor": INK})


# ======================================================================================================================
# data
# ======================================================================================================================
def wall_tau0():
    """(tau0 [kPa] of the crown, its source): tau0_used_kPa of friction_calibration.json, else TAU0_KPA."""
    f = CHANNEL / "friction_calibration.json"
    if f.exists():
        return float(json.loads(f.read_text(encoding="utf-8"))[CROWN[:3]]["tau0_used_kPa"]), f.name
    return TAU0_KPA[CROWN[:3]], "TAU0_KPA (friction_calibration.json absent)"


def channel_data():
    """Newton histories of every step of the channel-die run of Fig. 7C (A60 crown, wall friction tau0), NODE springs;
    the AB run with the same friction stands in until the NODE run exists."""
    tau, tau_src = wall_tau0()
    for sp in ("NODE", "AB"):
        f = CHANNEL / f"channel_{CROWN}_{sp}_m20_tau{tau:g}kPa.npz"
        if not f.exists():
            continue
        d = np.load(f, allow_pickle=False)
        if abs(1e3 * float(d["wall_tau"]) - tau) > 1e-9:
            raise ValueError(f"{f.name}: wall_tau {1e3 * float(d['wall_tau']):g} kPa, expected {tau:g} kPa")
        log = f.with_name(f.stem + "_log.txt")
        m = re.search(r"SDIRK2 with (\d+) substeps", log.read_text(encoding="utf-8")) if log.exists() else None
        t, phase = d["step_t"].astype(float), d["step_phase"].astype(str)
        dt = np.diff(np.r_[0.0, t])
        vals, counts = np.unique(np.round(dt[phase == "load"], 9), return_counts=True)
        mats = list(d["materials"].astype(str))
        dt_reg = float(vals[np.argmax(counts)])                   # the regular load step (0.249 s)
        reg = np.isclose(dt, dt_reg, rtol=1e-6) & (phase != "free")
        return dict(spring=sp, file=f, tau=tau, tau_src=tau_src, hist=d["step_res_hist"].astype(float),
                    tol=d["step_tol"].astype(float), newton=d["step_newton"].astype(int),
                    as_it=d["step_as_it"].astype(int), F=d["step_F"].astype(float), t=t, phase=phase,
                    res_local=max(float(d["step_res_B"].max()), float(d["step_res_C"].max())),
                    n_el=len(d["conn"]), n_steps=len(t), deps=float(d["deps"]), rate=float(d["rate"]),
                    n_sub=int(m.group(1)) if m else None, dt_reg=dt_reg, n_reg=int(reg.sum()),
                    # largest equivalent log strain rate of each material in the regular steps (fem_crown.ENV_NAMES)
                    rate_reg={m_: float(d["step_env"][reg, j, 5].max()) for j, m_ in enumerate(mats)},
                    err_ind=max(float(d["step_err_B"].max()), float(d["step_err_C"].max())))
    raise FileNotFoundError(f"no channel_{CROWN}_{{NODE,AB}}_m20_tau{tau:g}kPa.npz in {CHANNEL}")


def integrator_data():
    """Error against the step size at one Gauss point (fem_checks.py --part integrator), NODE springs (AB until the
    NODE part exists): A30, backward Euler and SDIRK2."""
    for sp in ("NODE", "AB"):
        f = PARTS / f"integrator_{sp}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            rows = {(r["material"], r["scheme"]): r for r in d["rows"]}
            # the program: segments (lam start, lam end, duration [s]); the rate of its load and unload legs
            legs = [(a, b, T) for a, b, T in d["segments"] if abs(b - a) > 1e-12]
            rates = sorted({round(abs(b - a) / T, 12) for a, b, T in legs})
            if len(rates) != 1:
                raise ValueError(f"{f.name}: the program has several rates {rates}")
            return dict(spring=sp, h=np.array(d["h"]), fit=d["fit"],
                        be=np.array(rows[("A30 Black", "be")]["err"]), sd=np.array(rows[("A30 Black", "sdirk2")]["err"]),
                        order_be=rows[("A30 Black", "be")]["order"], order_sd=rows[("A30 Black", "sdirk2")]["order"],
                        rows=rows, newton=d["newton"], segments=d["segments"], rate=rates[0],
                        n_cycles=sum(1 for a, b, _ in legs if b < a))
    raise FileNotFoundError("no integrator part")


def timing_data():
    out = {}
    for sp in ("AB", "NODE"):
        f = PARTS / f"timing_{sp}_m8.json"
        if f.exists():
            out[sp] = json.loads(f.read_text(encoding="utf-8"))
    return out


def solves(hist, tol):
    """The Newton solves of every load step: a step re-solved by the active set holds several residual sequences in
    one history. fem_planestrain.PlaneStrainFE.solve_step returns at the first residual at or below the tolerance, so
    a solve ends exactly there (a failed solve is not stored: its step is halved and solved anew). The former rule, a
    new solve where the residual jumps up more than 100 times, also cut re-solves whose first iterate raised the
    residual that much (5 steps of the channel run)."""
    out = []
    for r, tl in zip(hist, tol):
        r = r[np.isfinite(r)]
        cut = [0] + [k + 1 for k in range(len(r) - 1) if r[k] <= tl] + [len(r)]
        out.append([r[a:b] for a, b in zip(cut[:-1], cut[1:]) if b > a])
    return out


def newton_orders(hist, thresholds):
    """p = log(r_k+1 / r_k) / log(r_k / r_k-1) over the decreasing triples whose last residual is above the threshold
    of its step; one list per load step. A triple never spans two solves: a solve ends at the first residual at or
    below the tolerance, and the next one starts higher."""
    per_step = []
    for r, thr in zip(hist, thresholds):
        r = r[np.isfinite(r)]
        per_step.append([math.log(r[k + 1] / r[k]) / math.log(r[k] / r[k - 1]) for k in range(1, len(r) - 1)
                         if r[k + 1] > thr and r[k] < r[k - 1] and r[k + 1] < r[k]])
    return per_step


def orders_log_rule(Cr):
    """The order of the figure, the rule of fem_crown.summary and crown_channel.summary (the run's log): last residual
    above 1e3 x 1e-12 of the peak force."""
    floor = 1e-12 * float(np.abs(Cr["F"]).max())
    return newton_orders(Cr["hist"], np.full(len(Cr["hist"]), 1e3 * floor))


def order_alternatives(Cr):
    """Median orders with other thresholds, for the console: 10 and 100 x the smallest residual of the run (round-off
    floor), and the tolerance of each step (drops the two-iteration solves)."""
    rmin = float(np.nanmin(np.where(np.isfinite(Cr["hist"]), Cr["hist"], np.inf)))
    out = {}
    for name, thr in ((f"10 x the smallest residual ({10 * rmin:.1e} N)", np.full(len(Cr["hist"]), 10 * rmin)),
                      (f"100 x the smallest residual ({100 * rmin:.1e} N)", np.full(len(Cr["hist"]), 100 * rmin)),
                      ("above the tolerance", Cr["tol"])):
        p = np.concatenate([np.asarray(q) for q in newton_orders(Cr["hist"], thr) if q])
        out[name] = (float(np.median(p)), len(p))
    return out


# ======================================================================================================================
# drawing helpers: one background axes in inches (x in [0, FIG_W], y in [0, FIG_H])
# ======================================================================================================================
def rbox(ax, x, y, w, h, fc="white", ec=EDGE, lw=1.0, r=0.08, ls="-", z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def arrow(ax, p0, p1, color=INK, lw=1.3, ms=12, rad=0.0, z=3, style="-|>"):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, zorder=z,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


def badge(ax, x, y, letter, r=0.13, fs=11, z=6):
    ax.add_patch(Circle((x, y), r, fc=BR[letter], ec="white", lw=1.5, zorder=z))
    ax.text(x, y - 0.006, letter, ha="center", va="center", fontsize=fs, fontweight="bold", color=BR_TEXT[letter],
            zorder=z + 1)


def num(ax, x, y, k, r=0.11, fc=INK, z=6):
    ax.add_patch(Circle((x, y), r, fc=fc, ec="none", zorder=z))
    ax.text(x, y - 0.006, str(k), ha="center", va="center", fontsize=10, fontweight="bold", color="white",
            zorder=z + 1)


def spring(ax, x0, x1, y, color, amp=0.08, n=6, lead=0.06, lw=2.2):
    xs = np.linspace(x0 + lead, x1 - lead, 2 * n + 1)
    ys = np.full_like(xs, y)
    ys[1:-1] = y + amp * np.where(np.arange(1, 2 * n) % 2 == 1, 1.0, -1.0)
    ax.plot(np.r_[x0, xs, x1], np.r_[y, ys, y], color=color, lw=lw, solid_joinstyle="miter", solid_capstyle="butt",
            zorder=4)


def dashpot(ax, x0, x1, y, color, hh=0.26, lw=2.2):
    """Cylinder fixed on the x0 side, open towards x1, with the piston rod leaving to x1."""
    L = x1 - x0
    c0, c1 = x0 + 0.20 * L, x0 + 0.74 * L
    xp = x0 + 0.52 * L
    ax.add_patch(Rectangle((c0, y - hh / 2), c1 - c0, hh, fc=color, ec="none", alpha=0.13, zorder=3))
    ax.plot([x0, c0], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=4)
    ax.plot([c1, c0, c0, c1], [y + hh / 2, y + hh / 2, y - hh / 2, y - hh / 2], color=color, lw=lw,
            solid_joinstyle="miter", solid_capstyle="butt", zorder=4)
    ax.plot([xp, xp], [y - 0.34 * hh, y + 0.34 * hh], color=color, lw=lw + 0.8, solid_capstyle="butt", zorder=4)
    ax.plot([xp, x1], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=4)


def bracket(ax, x, y0, y1, color, lw=1.6, tick=0.08, z=4):
    ax.plot([x + tick, x, x, x + tick], [y1, y1, y0, y0], color=color, lw=lw, solid_joinstyle="miter",
            solid_capstyle="butt", zorder=z)


def letter(ax, x, y, s):
    ax.text(x, y, s, fontsize=16, fontweight="bold", ha="left", va="top", color="black")


def runs(ax, x, y, pieces, ha="left", va="center", fs=11.5, gap=0.0, z=3):
    """Text pieces [(string, {kwargs})] placed one after the other from x (ha="left") or centred on x (ha="center")."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    widths, arts = [], []
    for txt, kw in pieces:
        t = ax.text(0, y, txt, ha="left", va=va, fontsize=kw.pop("fontsize", fs), zorder=z, **kw)
        widths.append(t.get_window_extent(renderer=r).width / fig.dpi)
        arts.append(t)
    total = sum(widths) + gap * (len(pieces) - 1)
    xx = x - total / 2 if ha == "center" else x
    for t, wd in zip(arts, widths):
        t.set_x(xx)
        xx += wd + gap
    return xx - gap


def sci(v, digits=1):
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return rf"{m:.{digits}f}\times10^{{{e}}}"


# ======================================================================================================================
# A: the model and the update of one Gauss point (plane-strain element)
# ======================================================================================================================
# a superscript after a barred symbol goes on an empty group ({}^): mathtext would raise it above the bar
FB = r"\bar{\mathbf{F}}"
SB = r"\bar{\boldsymbol{\sigma}}"
KIN = (rf"${FB}=\mathrm{{diag}}({FB}_2,1/\det{FB}_2)=J^{{-1/3}}\,\mathrm{{diag}}(\mathbf{{F}}_2,1)$,   "
       r"$J=\det\mathbf{F}_2$")
BRANCH_A = rf"${SB}{{}}^{{(A)}}=\alpha^{{(A)}}(\bar{{I}}_1)\,\bar{{\mathbf{{B}}}}$"
CLOSE_1 = (rf"$\boldsymbol{{\tau}}=\mathrm{{dev}}({SB}{{}}^{{(A)}}+{SB}{{}}^{{(B)}}+{SB}{{}}^{{(C)}})+p_e\,J\,\mathbf{{I}}$,   "
           r"$p_e=\kappa\,(\theta_e-1)$")
CLOSE_2 = r"$\mathbf{P}=\boldsymbol{\tau}\,\mathbf{F}^{-T}$,   $\lambda_3=1$,   $\sigma_{33}=\tau_{33}/J$ on the walls"
# jacfwd differentiates the Gauss-point routine, which returns the deviatoric part only (fem_planestrain.point_dev);
# the volumetric tangent and the wall friction are added per element (the caption says so)
DPDF = r"$\partial\mathbf{P}_{\mathrm{dev}}/\partial\mathbf{F}$"


def panel_update(ax, y_top, T, n_sub):
    letter(ax, 0.08, y_top + 0.10, "A")
    # ---- the model (left): A in parallel with the Maxwell branches B and C -------------------------------------------
    xw, xL, xR = 0.32, 0.58, 2.72
    yA, yB, yC = y_top - 0.55, y_top - 1.10, y_top - 1.65
    for xx in (xL, xR):
        ax.plot([xx, xx], [yC - 0.02, yA + 0.02], color=INK, lw=2.4, solid_capstyle="butt", zorder=5)
    ax.plot([xw, xL], [yB, yB], color=INK, lw=1.8, zorder=4)
    ax.plot([xw, xw], [yB - 0.27, yB + 0.27], color=INK, lw=1.6, zorder=4)
    for k in range(7):
        yy = yB - 0.24 + 0.08 * k
        ax.plot([xw, xw - 0.09], [yy, yy - 0.07], color=INK, lw=0.9, zorder=4)
    arrow(ax, (xR, yB), (xR + 0.45, yB), lw=2.0, ms=15)
    ax.text(xR + 0.50, yB, r"$\mathbf{F}$", ha="left", va="center", fontsize=14)
    ax.plot([xL, xL + 0.45], [yA, yA], color=BR["A"], lw=2.2, solid_capstyle="butt", zorder=4)
    spring(ax, xL + 0.45, xR - 0.25, yA, BR["A"], n=7)
    ax.plot([xR - 0.25, xR], [yA, yA], color=BR["A"], lw=2.2, solid_capstyle="butt", zorder=4)
    badge(ax, xL + 0.23, yA, "A")
    ax.text((xL + 0.45 + xR - 0.25) / 2, yA + 0.14, r"$\psi^{(A)}(I_1)$", ha="center", va="bottom", fontsize=12)
    xs1 = xL + 1.30
    for br, yy in (("B", yB), ("C", yC)):
        ax.plot([xL, xL + 0.45], [yy, yy], color=BR[br], lw=2.2, solid_capstyle="butt", zorder=4)
        spring(ax, xL + 0.45, xs1, yy, BR[br], n=4)
        dashpot(ax, xs1, xR, yy, BR[br])
        badge(ax, xL + 0.23, yy, br)
        ax.text((xL + 0.45 + xs1) / 2, yy + 0.14, rf"$\psi^{{({br})}}(I_{{1,e}})$", ha="center", va="bottom",
                fontsize=12)
        ax.text(xs1 + 0.52 * (xR - xs1), yy + 0.17, rf"$\dot{{\gamma}}^{{({br})}}$", ha="center", va="bottom",
                fontsize=12)
    rows = [r"$\mathbf{F}=\mathbf{F}_e^{(r)}\mathbf{F}_v^{(r)}$,  $r$ = B, C",
            r"$\boldsymbol{\tau}^{(r)}=\alpha^{(r)}\,\mathbf{B}_e^{(r)}$,  $\alpha^{(r)}=2\,\partial\psi^{(r)}/"
            r"\partial I_{1,e}^{(r)}$",
            r"$\tilde{\mathbf{D}}_v^{(r)}=\dot{\gamma}^{(r)}\,\boldsymbol{\tau}_{\mathrm{dev}}^{(r)}/"
            r"\|\boldsymbol{\tau}_{\mathrm{dev}}^{(r)}\|$",
            r"$\dot{\gamma}^{(r)}=\tau_{\mathrm{eff}}^{(r)}\,\phi_\theta^{(r)}(\tau_{\mathrm{eff}}^{(r)},"
            r"I_{1,v}^{(r)},Z)\geq0$"]
    for i, eq in enumerate(rows):                                  # spread down the taller update column
        ax.text(0.14, yC - 0.75 - 0.40 * i, eq, ha="left", va="center", fontsize=11.5)
    # ---- the update of one Gauss point of the plane-strain element over a load step (right) --------------------------
    xa0, xa1 = 3.62, 7.86
    xc = 0.5 * (xa0 + xa1)
    fs_eq = 11.5
    hb, dl = 0.62, 0.135                       # the two-line boxes: height, half the distance between their lines
    y_in = y_top - 0.12
    rbox(ax, xa0 + 0.45, y_in - 0.17, xa1 - xa0 - 0.90, 0.34, fc=PILL, ec="none", r=0.17)
    ax.text(xc, y_in, r"$\mathbf{F}_n,\ \mathbf{F}_{n+1},\ \ \mathbf{C}_v^{-1}(t_n)$ of B and C$,\ \ \Delta t,\ \ Z$",
            ha="center", va="center", fontsize=fs_eq)
    # kinematics (the isochoric part goes to the unchanged material point) and branch A
    y_k = y_in - 0.31 - hb / 2
    arrow(ax, (xc, y_in - 0.17), (xc, y_k + hb / 2), lw=1.1, ms=9)
    rbox(ax, xa0, y_k - hb / 2, xa1 - xa0, hb, lw=1.0)
    ax.text(xa0 + 0.20, y_k + dl, KIN, ha="left", va="center", fontsize=fs_eq)
    badge(ax, xa0 + 0.32, y_k - dl, "A", r=0.12, fs=10.5)
    ax.text(xa0 + 0.52, y_k - dl, BRANCH_A, ha="left", va="center", fontsize=fs_eq)
    lt = y_k - hb / 2 - 0.17
    yh = lt - 0.21
    ys = [yh - 0.42, yh - 0.80, yh - 1.18]
    lb = ys[2] - 0.40
    arrow(ax, (xc, y_k - hb / 2), (xc, lt), lw=1.1, ms=9)
    rbox(ax, xa0, lb, xa1 - xa0, lt - lb, fc=LOOP, ec=EDGE, lw=1.1, r=0.10)
    badge(ax, xa0 + 0.22, yh, "B", r=0.12, fs=10.5)
    badge(ax, xa0 + 0.50, yh, "C", r=0.12, fs=10.5)
    ax.text(xa0 + 0.70, yh, rf"{n_sub} substeps $\times$ 2 stages", ha="left", va="center", fontsize=11.5)
    g = 1.0 - 1.0 / math.sqrt(2.0)
    tx0, tx1 = xa1 - 1.70, xa1 - 0.42
    ax.text(tx0 - 0.05, yh, r"$t_n$", ha="right", va="center", fontsize=10.5, color=MID)
    ax.text(tx1 + 0.05, yh, r"$t_{n+1}$", ha="left", va="center", fontsize=10.5, color=MID)
    ax.plot([tx0, tx1], [yh, yh], color=MID, lw=1.1, solid_capstyle="butt", zorder=3)
    hstep = (tx1 - tx0) / n_sub
    for j in range(n_sub + 1):
        hh = 0.07 if j in (0, n_sub) else 0.045
        ax.plot([tx0 + j * hstep] * 2, [yh - hh, yh + hh], color=MID, lw=1.2 if j in (0, n_sub) else 0.9, zorder=3)
    for j in range(n_sub):                                         # stage 1 at t + gamma h (open), stage 2 at t + h
        ax.plot([tx0 + (j + g) * hstep], [yh], "o", ms=3.0, mfc="white", mec=INK, mew=0.8, zorder=4)
        ax.plot([tx0 + (j + 1) * hstep], [yh], "o", ms=3.0, mfc=INK, mec=INK, mew=0.8, zorder=4)
    steps = [rf"$\mathbf{{E}}^{{\mathrm{{tr}}}}=\frac{{1}}{{2}}\,\mathrm{{dev}}\,\ln({FB}\,\mathbf{{C}}_v^{{-1}}{FB}{{}}^{{T}})$",
             r"$\mathbf{E}=\mathbf{E}^{\mathrm{tr}}-\gamma h\,\tilde{\mathbf{D}}_v(\mathbf{E})$",
             rf"$\mathbf{{C}}_v^{{-1}}={FB}{{}}^{{-1}}\exp(2\mathbf{{E}})\,{FB}{{}}^{{-T}}$"]
    xb0 = xa0 + 0.40
    for k, (eq, yy) in enumerate(zip(steps, ys), start=1):
        rbox(ax, xb0, yy - 0.15, xa1 - xb0 - 0.14, 0.30, lw=0.9, r=0.06)
        num(ax, xb0 + 0.19, yy, k)
        ax.text(xb0 + 0.42, yy, eq, ha="left", va="center", fontsize=fs_eq)
        if k < 3:
            arrow(ax, (xb0 + 0.19, yy - 0.15), (xb0 + 0.19, ys[k] + 0.15), lw=0.9, ms=7)
    arrow(ax, (xb0, ys[2]), (xb0, ys[0]), lw=1.1, ms=9, rad=-0.62, color=MID)
    ax.text(xa0 + 0.05, 0.5 * (ys[0] + ys[2]), rf"$\times${2 * n_sub}", ha="left", va="center", fontsize=10,
            color=MID, rotation=90)
    # closure: deviatoric part of the material point's stress + the element pressure of the Q1-P0 penalty
    y_s = lb - 0.17 - hb / 2
    arrow(ax, (xc, lb), (xc, y_s + hb / 2), lw=1.1, ms=9)
    rbox(ax, xa0, y_s - hb / 2, xa1 - xa0, hb, lw=1.0)
    ax.text(xa0 + 0.20, y_s + dl, CLOSE_1, ha="left", va="center", fontsize=fs_eq)
    ax.text(xa0 + 0.20, y_s - dl, CLOSE_2, ha="left", va="center", fontsize=fs_eq)
    y_o = y_s - hb / 2 - 0.31
    arrow(ax, (xc, y_s - hb / 2), (xc, y_o + 0.17), lw=1.1, ms=9)
    rbox(ax, xa0 + 0.45, y_o - 0.17, xa1 - xa0 - 0.90, 0.34, fc=PILL, ec="none", r=0.17)
    runs(ax, xc, y_o, [(r"$\mathbf{P}$,   ", {}), (DPDF, {"color": AD}),
                       (r",   $\mathbf{C}_v^{-1}(t_{n+1})$ of B and C", {})], ha="center", fs=fs_eq)
    # ---- the JAX transformations (nested brackets) ------------------------------------------------------------------
    xj = xa1 + 0.20
    lane = [(xj, y_in + 0.17, y_o - 0.17, "#454B53", "jit + vmap", "all Gauss points", y_in),
            (xj + 0.22, y_k + hb / 2, y_s - hb / 2, AD, "jacfwd", DPDF, y_k),
            (xj + 0.44, lt, lb, MID, "lax.scan", "substeps", yh)]
    for xb, y1, y0, col, code, note, ylab in lane:
        bracket(ax, xb, y0, y1, col)
        ax.text(xb + 0.14, ylab + 0.10, code, ha="left", va="center", fontsize=11, family=MONO, color=col,
                fontweight="bold")
        ax.text(xb + 0.14, ylab - 0.11, note, ha="left", va="center", fontsize=10.5, color=MID)
    bracket(ax, xj + 0.66, ys[1] - 0.15, ys[1] + 0.15, AD)
    ax.text(xj + 0.80, ys[1] + 0.10, "custom_jvp", ha="left", va="center", fontsize=11, family=MONO, color=AD,
            fontweight="bold")
    # the derivative of the local Newton through its residual R (written without the bold J, which would clash with
    # the italic J = det F2 of the kinematics)
    ax.text(xj + 0.80, ys[1] - 0.11, r"$d\mathbf{E}=-(\partial\mathbf{R}/\partial\mathbf{E})^{-1}d\mathbf{R}$",
            ha="left", va="center", fontsize=10.5, color=MID)
    if T:
        ca, cn = T.get("AB"), T.get("NODE")
        if ca and cn:                                  # inside the jit + vmap bracket, above its lower end
            ax.text(xj + 0.14, y_o + 0.07, f"{ca['element_eval_s']:.2f} s (AB), {cn['element_eval_s']:.1f} s (NODE)",
                    ha="left", va="center", fontsize=10.5, color=MID)
            ax.text(xj + 0.14, y_o - 0.14, f"per {ca['gauss_points']} Gauss points", ha="left", va="center",
                    fontsize=10.5, color=MID)
    return y_o - 0.17


# ======================================================================================================================
# B: convergence and accuracy
# ======================================================================================================================
def plot_axes(fig, x, y, w, h):
    a = fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])
    a.patch.set_alpha(0.0)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    return a


def substep_used(Cr):
    """(h, n_sub, h_nominal): the substep of the run's regular load steps, their most common dt / n_sub (0.249 s / 8),
    and the nominal d eps / rate / n_sub (crown_channel.py --deps, --n-sub; 0.25 s / 8)."""
    n_sub = Cr["n_sub"] if Cr["n_sub"] else N_SUB_DEFAULT
    return Cr["dt_reg"] / n_sub, n_sub, Cr["deps"] / Cr["rate"] / n_sub


def typical_solve(sol, per, med):
    """The highlighted solve: among the steps solved in one Newton solve with at least one order triple, those of the
    most common solve length (ties: the shorter), then the order closest to the run's median (ties: the earlier step).
    Returns (step, solve length, candidates, single-solve steps)."""
    single = [i for i in range(len(sol)) if len(sol[i]) == 1 and per[i]]
    cnt = {}
    for i in single:
        cnt[len(sol[i][0])] = cnt.get(len(sol[i][0]), 0) + 1
    n_typ = max(cnt, key=lambda n: (cnt[n], -n))
    cand = [i for i in single if len(sol[i][0]) == n_typ]
    k = min(cand, key=lambda i: (abs(float(np.median(per[i])) - med), i))
    return k, n_typ, cand, single


def panel_evidence(fig, ax, y_top, Cr, I):
    letter(ax, 0.08, y_top + 0.10, "B")
    aw, ah, y0 = 3.40, 2.60, 0.62                 # near-square axes (1.3:1)
    # ---- global Newton: every solve of the channel-die run -----------------------------------------------------------
    hist = Cr["hist"]
    per = orders_log_rule(Cr)
    allp = np.concatenate([np.asarray(p) for p in per if p])
    med = float(np.median(allp))
    sol = solves(hist, Cr["tol"])
    segs = [q for s_ in sol for q in s_]
    lens = np.array([len(q) for q in segs])
    k, n_typ, cand, single = typical_solve(sol, per, med)
    axN = plot_axes(fig, 0.95, y0, aw, ah)
    for q in segs:
        axN.plot(np.arange(len(q)), q, color="#C9CED4", lw=0.7, alpha=0.55, zorder=1)
    r = sol[k][0]
    axN.plot(np.arange(len(r)), r, "-o", color=AD, lw=2.0, ms=6.0, mfc=AD, mec="white", mew=1.1, zorder=4)
    tol = float(np.median(Cr["tol"]))
    axN.axhline(tol, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=2)
    axN.text(lens.max() - 1 + 0.1, tol * 2.5, "tolerance", fontsize=10.5, color=INK, ha="right", va="bottom")
    axN.text(1.0, 1.0, f"order {med:.2f}", transform=axN.transAxes, fontsize=11, color=INK, ha="right", va="top")
    if Cr["spring"] != "NODE":
        axN.text(1.0, 1.04, "NODE pending: AB shown", transform=axN.transAxes, fontsize=9, color=FLAG, ha="right",
                 va="bottom")
    axN.set_yscale("log")
    axN.set_xlim(-0.2, lens.max() - 1 + 0.25)
    lo = 10.0 ** math.floor(math.log10(max(np.nanmin(np.where(np.isfinite(hist), hist, np.inf)) / 3.0, 1e-16)))
    axN.set_ylim(lo, 10.0 ** math.ceil(math.log10(np.nanmax(np.where(np.isfinite(hist), hist, 0)) * 3)))
    axN.set_xticks(range(int(lens.max())))
    axN.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10.0, numticks=5))
    axN.minorticks_off()
    axN.set_xlabel("Newton iteration")
    axN.set_ylabel(r"$\|\mathbf{r}\|_\infty$ [N]")
    # ---- local integration: backward Euler against SDIRK2 at one Gauss point ---------------------------------------
    h, be, sd = I["h"], I["be"], I["sd"]
    axT = plot_axes(fig, 6.20, y0, aw, ah)
    axT.plot(h, be, "-s", color=LIGHT, lw=1.9, ms=6.0, mfc=LIGHT, mec="white", mew=1.0, zorder=3)
    axT.plot(h, sd, "-o", color=INK, lw=2.0, ms=6.0, mfc=INK, mec="white", mew=1.0, zorder=4)
    h_used = substep_used(Cr)[0]                                   # the substep of the channel run (0.249 s / 8)
    iu = int(np.argmin(np.abs(np.log(h / h_used))))                # the nearest h of the grid (factor 2 apart)
    axT.plot([h[iu]], [sd[iu]], "o", ms=14, mfc="none", mec=INK, mew=1.2, zorder=5)
    axT.text(h[iu] * 1.35, sd[iu] * 0.45, "used", fontsize=11, color=INK, ha="left", va="top", fontweight="bold")
    # slope triangles (1 and 2) below the curves
    for slope_, x1, x2, yref, col in ((1, h[-3], h[-1], be[-1] * 0.30, MID), (2, h[-3], h[-1], sd[-1] * 0.15, INK)):
        y1 = yref * (x1 / x2) ** slope_
        axT.plot([x2, x1, x1, x2], [yref, yref, y1, yref], color=col, lw=0.8, zorder=2)
        axT.text(x1 * 0.90, math.sqrt(yref * y1), str(slope_), fontsize=10.5, color=col, ha="right", va="center")
    axT.text(h[-1], be[-1] * 9.0, "backward Euler", fontsize=11, color=MID, ha="left", va="bottom")
    axT.text(h[-2], sd[-2] * 5.0, "SDIRK2", fontsize=11, color=INK, ha="center", va="bottom")
    axT.set_xscale("log")
    axT.set_yscale("log")
    axT.set_xlim(h.min() * 0.6, h.max() * 1.6)
    axT.set_ylim(min(sd.min(), be.min()) * 0.05, max(be.max(), sd.max()) * 4)
    axT.set_xticks([0.01, 0.1])
    axT.set_xticklabels(["0.01", "0.1"])
    axT.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10.0, numticks=6))
    axT.minorticks_off()
    axT.set_xlabel(r"step $h$ [s]")
    axT.set_ylabel(r"max $|\Delta P_{11}|$ / max $|P_{11}|$")
    return dict(k=k, order=med, n_triples=len(allp), it_mean=float(Cr["newton"].mean()),
                n_solves=len(segs), it_solve=float(lens.mean() - 1), it_max=int(lens.max() - 1), iu=iu,
                h_used=h_used, per_k=per[k], n_single=len(single), n_typ=n_typ, n_cand=len(cand),
                len_counts=sorted((int(n), int((lens == n).sum())) for n in np.unique(lens)))


def caption(Cr, I, T, info):
    """The proposed caption (LaTeX), adapted from the coin version of Appendix F; flagged while the AB run stands in."""
    h_used, n_sub, _ = substep_used(Cr)
    iu = info["iu"]
    n_gp = T["AB"]["gauss_points"] if T.get("AB") else 8000
    words = {2: "two", 3: "three", 4: "four", 6: "six", 8: "eight", 10: "ten", 12: "twelve", 16: "sixteen"}
    rate_c = Cr["rate_reg"]["A30 Black"]                          # the largest local rate, at the contacts (A30)
    err_crown = I["rows"][("A60 Black", "sdirk2")]["err"][iu]
    txt = (r"Finite-element implementation of the trained model in the plane-strain element of the channel-die "
           r"simulation of Fig.~7C of the main text. \textbf{(A)} The model at each Gauss point (spring A in parallel "
           r"with the Maxwell branches B and C, AB or NODE springs, learned flow rate) and the update of one Gauss "
           r"point over a load step. The walls hold \(\lambda_3 = 1\); the material point, the incompressible model "
           r"unchanged, receives the isochoric part \(\bar{\mathbf{F}} = J^{-1/3}\mathbf{F}\) of the deformation "
           r"gradient (\(J = \det\mathbf{F}_2\), with \(\mathbf{F}_2\) the in-plane part of \(\mathbf{F}\); a bar "
           r"marks a quantity evaluated at \(\bar{\mathbf{F}}\), where \(\det\bar{\mathbf{F}} = 1\) and the Cauchy and "
           rf"Kirchhoff stresses coincide). Its internal variables advance over {words.get(n_sub, n_sub)} substeps of "
           r"length \(h\), each of two implicit SDIRK2 stages (\(\gamma = 1-1/\sqrt{2}\)) made of an elastic trial, a "
           r"local Newton iteration and an exponential map. The deviatoric part of its stress and the pressure \(p_e\) "
           r"of the mean-dilatation penalty, one per element (\(\kappa\), the penalty bulk modulus; \(\theta_e\), the "
           r"current over the reference area of the element), give the Kirchhoff stress \(\boldsymbol{\tau}\), the "
           r"first Piola--Kirchhoff stress \(\mathbf{P}\) and the stress \(\sigma_{33}\) on the channel walls. "
           rf"Brackets: the JAX transformations; below, the cost of one call of the material point for the forces and "
           rf"tangents of {n_gp} Gauss points. \texttt{{jacfwd}} gives the deviatoric tangent at each Gauss point; the "
           r"volumetric tangent, \(\kappa/V_e\,\mathbf{g}\mathbf{g}^{T} + p_e\,\partial\mathbf{g}/\partial\mathbf{u}\) "
           r"(\(\mathbf{g} = \partial v_e/\partial\mathbf{u}\), with \(v_e\) and \(V_e\) the current and reference "
           r"volumes of the element), and the wall friction are added per element. \texttt{custom\_jvp} differentiates "
           r"the local Newton iteration through its residual \(\mathbf{R}\). "
           r"\textbf{(B)} Left: residual of the global Newton iteration in every solve of the simulation (A60 crown "
           rf"disk, NODE springs, wall friction \(\tau_\mathrm{{s}} = {Cr['tau']:g}\)~kPa); green: one representative solve; "
           r"dashed: the tolerance; order: the median observed order of convergence (residuals above "
           rf"\({sci(1e-9 * float(np.abs(Cr['F']).max()))}\)~N). Each solve starts far from equilibrium near the "
           r"contacts, from the predictor (whose residual is mostly that of the penalty pressure) or after a change of "
           r"the contact set, hence the large first residuals. Right: largest error of the nominal stress "
           rf"against the step size at one Gauss point in uniaxial compression at {I['rate']:g}~s\(^{{-1}}\) (A30, "
           rf"{I['spring']} springs; {words.get(I['n_cycles'], I['n_cycles'])} load--unload cycles with rests at "
           r"\(\lambda = 1\)), backward Euler and SDIRK2, against a reference integration; circled: the substep of the "
           rf"regular load steps of the simulation (\(h = {Cr['dt_reg']:.3f}/{n_sub} = {h_used:.3f}\)~s). The test "
           rf"runs at the nominal strain rate of the simulation, whose local strain rates reach "
           rf"{rate_c:.2f}~s\(^{{-1}}\) at the contacts. At this \(h\), the SDIRK2 error of A60, the crown, is "
           rf"\({sci(err_crown)}\).")
    if Cr["spring"] != "NODE":
        txt = "[NODE RUN PENDING: in (B), left, the AB run with the same friction stands in.] " + txt
    return txt


# ======================================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--allow-stand-in", action="store_true",
                    help="write the default output (the figure of the paper) even while the AB run stands in")
    args = ap.parse_args()
    style()
    Cr, I, T = channel_data(), integrator_data(), timing_data()
    out = Path(args.out)
    if Cr["spring"] != "NODE" and out.resolve() == OUT.resolve() and not args.allow_stand_in:
        sys.exit(f"NODE PENDING: channel_{CROWN}_NODE_m20_tau{Cr['tau']:g}kPa.npz does not exist yet; the figure of "
                 "the paper is not written with the AB stand-in. Use --out <draft.png> (or --allow-stand-in).")
    n_sub = substep_used(Cr)[1]
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")
    panel_update(ax, FIG_H - 0.18, T, n_sub)
    info = panel_evidence(fig, ax, 3.30, Cr, I)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    cap = out.with_name(out.stem + "_caption.txt")
    cap.write_text(caption(Cr, I, T, info) + "\n", encoding="utf-8")
    k = info["k"]
    print(f"written {out} and {cap.name}")
    if Cr["spring"] != "NODE":
        print(f"NODE PENDING: channel_{CROWN}_NODE_m20_tau{Cr['tau']:g}kPa.npz does not exist yet; the AB run with the "
              "same friction stands in (flagged on the figure). Re-run this script when the NODE run is written.")
    print(f"B Newton: channel-die run {Cr['file'].name} ({Cr['spring']} springs, wall tau0 {Cr['tau']:g} kPa from "
          f"{Cr['tau_src']}, = the run's wall_tau; {Cr['n_steps']} steps: "
          + ", ".join(f"{ph} {int((Cr['phase'] == ph).sum())}" for ph in ("load", "unload", "free"))
          + f"; {Cr['n_el']} elements)")
    print(f"   step {k} highlighted ({Cr['phase'][k]}, t {Cr['t'][k]:.4f} s; among the {info['n_single']} single-solve "
          f"steps with an order, the {info['n_cand']} of the most common length ({info['n_typ'] - 1} iterations), then "
          f"the order closest to the run's median): residuals "
          + ", ".join(f"{v:.3g}" for v in Cr["hist"][k][np.isfinite(Cr["hist"][k])])
          + " N; its order(s) " + ", ".join(f"{p:.3f}" for p in info["per_k"]))
    hist_f = Cr["hist"][np.isfinite(Cr["hist"])]
    conv = [s_[-1] for s in solves(Cr["hist"], Cr["tol"]) for s_ in s]
    print(f"   order on the figure {info['order']:.3f} (median over {info['n_triples']} triples whose last residual is "
          f"above 1e-9 of the peak force, {1e-9 * np.abs(Cr['F']).max():.2e} N: the rule of the run's log); with other "
          "thresholds: " + "; ".join(f"{k_} {v[0]:.3f} ({v[1]} triples)" for k_, v in order_alternatives(Cr).items()))
    print(f"   tolerance {np.median(Cr['tol']):.2e} N (min {Cr['tol'].min():.2e}, max {Cr['tol'].max():.2e}); "
          f"round-off floor: smallest residual {hist_f.min():.2e} N, median converged residual {np.median(conv):.2e} N")
    print(f"   {info['n_solves']} Newton solves (sum of the active-set solves per step: {int(Cr['as_it'].sum())}; "
          "residuals per solve: " + ", ".join(f"{n}: {c}" for n, c in info["len_counts"])
          + f"), {info['it_solve']:.2f} iterations per solve (max {info['it_max']}); {info['it_mean']:.2f} element "
          f"evaluations per step; local residual <= {Cr['res_local']:.1e}")
    first = [s[0][0] for s in solves(Cr["hist"], Cr["tol"])]
    print(f"   first residual of the first solve of a step: median {np.median(first):.3g} N, max {max(first):.3g} N "
          f"(peak force of the half model {np.abs(Cr['F']).max():.3g} N)")
    h_used, n_sub, h_nom = substep_used(Cr)
    note = "" if Cr["n_sub"] else f" (n_sub not found in the run's log: {N_SUB_DEFAULT} assumed)"
    h_c = I["h"][info["iu"]]
    print(f"B integrator: circled h = {h_c:g} s, the grid h nearest to the run's substep: its regular load step "
          f"{Cr['dt_reg']:.6f} s (most common dt of the load phase, {Cr['n_reg']} regular load and unload steps) / "
          f"{n_sub} = {h_used:.6f} s{note} ({100 * (h_c / h_used - 1):+.1f} %); nominal d eps {Cr['deps']:g} / rate "
          f"{Cr['rate']:g} /s / {n_sub} = {h_nom:g} s")
    print("   largest equivalent log strain rate in the regular steps: "
          + ", ".join(f"{m} {v:.4f} /s" for m, v in Cr["rate_reg"].items())
          + f" (the integrator test: {I['rate']:g} /s); increment per substep "
          + ", ".join(f"{m} {v * h_used:.1e}" for m, v in Cr["rate_reg"].items())
          + f" (test {I['rate'] * h_c:.1e}); the run's SDIRK2 error indicator <= {Cr['err_ind']:.1e}")
    print(f"B integrator ({I['spring']} springs, A30; program {I['segments']}: {I['n_cycles']} cycles at "
          f"{I['rate']:g} /s): h " + ", ".join(f"{v:g}" for v in I["h"])
          + "; backward Euler " + ", ".join(f"{v:.2e}" for v in I["be"]) + f" (order {I['order_be']:.2f}); SDIRK2 "
          + ", ".join(f"{v:.2e}" for v in I["sd"]) + f" (order {I['order_sd']:.2f}, over the {I['fit']} smallest h)")
    for (mat, sc), r in sorted(I["rows"].items()):
        print(f"   {mat} {sc}: order {r['order']:.2f}; error at the circled h {h_c:g} s {r['err'][info['iu']]:.2e}")
    print("B global Newton on the patch (A30), backward Euler / SDIRK2: "
          + " / ".join(", ".join(f"{v:.1e}" for v in I["newton"][s]) for s in ("be", "sdirk2")))
    if T.get("AB") and T.get("NODE"):
        print(f"A cost (timing_*_m8.json, unchanged): {T['AB']['element_eval_s']:.2f} s (AB), "
              f"{T['NODE']['element_eval_s']:.1f} s (NODE) per {T['AB']['gauss_points']} Gauss points")


if __name__ == "__main__":
    main()
