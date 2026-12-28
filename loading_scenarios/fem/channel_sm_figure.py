"""Fig. S-F2 of the Supplementary Material: platen force against platen displacement in the channel-die tests of the
printed crown disks (crown_channel.py), one panel per crown (A60, A70, A95): the two tests (crown colour, thin) and the
FE with NODE springs (the AB run stands in for a missing NODE run, with a short red note), without friction (grey,
dashed) and with the friction of the channel die (black). The friction: the effective friction stress tau_s of the
faces of the disk on the walls, determined from the A60 tests and used unchanged for A70 and A95, and the platen
friction f_p of each crown, measured on its tests, added with the sign of the platen motion
(channel_friction_calibration.py). One force scale.
Until 21 Dec 2026 this figure also had two rows on the friction model and on how tau_s and f_p were obtained.

Saved results only: results/channel/friction_calibration.json, the tests (experimental/, not public) and the runs
channel_<crown>crown_<spring>_m20.npz (without friction) and _m20_tau<tau_s>kPa.npz (tau_s = tau0_used_kPa).

Usage (from loading_scenarios/fem):  py -3.13 -B channel_sm_figure.py [--out PNG]
  -> ../figures/fem/channel_friction_sm.png (300 dpi, 13 in wide: 6.5 in in print x 2) and its caption,
     channel_friction_sm_caption.txt; the console gives the force errors of the text and tables.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import openpyxl  # noqa: E402

import channel_friction_calibration as CAL  # noqa: E402  (test curves and legs)
import crown_channel_figure as F7  # noqa: E402  (the curve conventions of Fig. 7C)
import crown_figures as CF  # noqa: E402  (style, colours)

plt, np, mticker = CF.plt, CF.np, CF.mticker
from matplotlib.lines import Line2D  # noqa: E402

RES = HERE / "results" / "channel"
OUT = CF.FIGS / "channel_friction_sm.png"
CROWNS = ("A60", "A70", "A95")
SPRINGS = ("AB", "NODE")
FRICTION = {False: "without friction", True: "with friction"}
FLAG = "#B22222"
TITLE_FS = 12.5
FIG_W, FIG_H = 13.0, 3.37
C_SPRING = "NODE"                                 # one spring type (the AB run stands in for a missing NODE run)
C_FREE, C_FRIC = dict(color="#8C8C8C", lw=2.0, dashes=(4.0, 2.5)), dict(color="black", lw=2.6)


def calibration():
    return json.loads((RES / "friction_calibration.json").read_text(encoding="utf-8"))


def run(crown, spring, tau):
    """A saved run (lazy NPZ), tau None: without friction; None if the file does not exist or cannot be read yet."""
    f = RES / (f"channel_{crown}crown_{spring}_m20.npz" if tau is None else
               f"channel_{crown}crown_{spring}_m20_tau{tau:g}kPa.npz")
    if not f.exists():
        return None
    try:
        z = np.load(f, allow_pickle=False)
        z["step_F"], z["step_phase"]
        return z
    except Exception as e:                        # a file still being written
        print(f"{f.name}: not readable ({type(e).__name__}): treated as missing")
        return None


def crown_runs(crown, tau):
    """{(spring, with friction): run or None}, the NODE runs pending and the AB runs missing (each as 'without
    friction' or 'with friction'). A pending NODE run is left out: the AB curve with the same friction is drawn
    alone."""
    out, pending, missing = {}, [], []
    for fric in (False, True):
        for sp in SPRINGS:
            z = run(crown, sp, tau if fric else None)
            out[(sp, fric)] = z
            if z is None:
                (pending if sp == "NODE" else missing).append(FRICTION[fric])
                print(f"{crown}: {sp} run {FRICTION[fric]} not found: " +
                      ("pending, the AB curve is drawn alone" if sp == "NODE" else "its curves are left out"))
    return out, pending, missing


def tests(wb, crown):
    return [CAL.test_curve(wb, crown, k) for k in (1, 2)]


def fe_curves(runs, fp):
    """{(spring, with friction): (delta, F)} of the runs present, F of the whole disk with the platen friction f_p
    added with the sign of the platen motion (with friction only)."""
    return {key: F7.fe_curve(z, fp if key[1] else 0.0) for key, z in runs.items() if z is not None}


def errors(tst, curves):
    """Force error of each FE curve against the mean of the two tests on the grid of Fig. 7C (0.3-4.75 mm): RMSE over
    both legs (crown_channel_figure.metrics), over the loading and over the unloading leg, all in % of the mean test
    peak; the mean signed error of the loading leg [N]; the peak force [N]."""
    tl, tu = zip(*[F7.legs(d, F) for d, F in tst])
    tl, tu = np.mean(tl, 0), np.mean(tu, 0)
    peak_t = float(np.mean([F.max() for _, F in tst]))

    def rms(e):
        return float(100.0 * np.sqrt(np.mean(e ** 2)) / peak_t)

    out = dict(test_peaks=[float(F.max()) for _, F in tst])
    for key, (g, F) in curves.items():
        fl, fu = F7.legs(g, F)
        out[key] = dict(peak=float(F.max()), rmse_pct=rms(np.r_[fl - tl, fu - tu]), load_pct=rms(fl - tl),
                        unload_pct=rms(fu - tu), load_bias_N=float(np.mean(fl - tl)))
    return out


def draw_curves_c(ax, tst, curves, col):
    """Row C: the two tests in the colour of the crown (thin, translucent), the FE without friction (grey dashed) and
    with friction (black), NODE springs (AB where the NODE run is missing). Returns the spring drawn for each."""
    for d, F in tst:
        ax.plot(d, F, "-", color=col, lw=1.5, alpha=0.6, zorder=2, solid_joinstyle="round")
    used = {}
    for fric in (False, True):
        sp = C_SPRING if (C_SPRING, fric) in curves else "AB"
        if (sp, fric) not in curves:
            continue
        g, F = curves[(sp, fric)]
        st = C_FRIC if fric else C_FREE
        if fric:
            ax.plot(g, F, "-", color=st["color"], lw=st["lw"], zorder=4, solid_capstyle="round",
                    solid_joinstyle="round")
        else:
            ax.plot(g, F, "--", color=st["color"], lw=st["lw"], dashes=st["dashes"], zorder=3)
        used[fric] = sp
    return used


def run_flag(pending, missing):
    """The short red note of a force panel: the NODE runs pending (the AB curves are drawn alone) and the AB runs
    missing; None when every run is there."""
    lines = []
    for what, lst in (("NODE pending", pending), ("AB missing", missing)):
        if len(lst) == 2:
            lines.append(what)
        elif lst:
            lines += [what, "(" + ("no friction" if lst[0] == FRICTION[False] else "with friction") + ")"]
    return "\n".join(lines) if lines else None


def title(P, x, y_top, s, fs=TITLE_FS):
    return P.bg.text(x, y_top, s, fontsize=fs, ha="center", va="top", color="black")


def force_axes(ax, xlabel=True, ylabel=True):
    ax.axhline(0.0, color="#BFBFBF", lw=0.8, zorder=0)
    ax.set_xlim(-0.12, 5.0)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    if xlabel:
        ax.set_xlabel(r"Platen displacement $\delta$ [mm]", labelpad=2)
    if ylabel:
        ax.set_ylabel(r"$F$ [N]", labelpad=3)
    CF.despine(ax)


def subtitle(cal, crown):
    c = cal[crown]
    src = "from its tests" if c.get("tau_source", "").endswith("tests") else "of A60"
    return rf"$\tau_{{\mathrm{{s}}}}$ = {c['tau0_used_kPa']:g} kPa ({src}),  $f_p$ = {c['f_p_N']:.1f} N"


def caption(cal, metrics):
    a = cal["A60"]
    err = "; ".join(f"{m} {metrics[m][(C_SPRING, False)]['rmse_pct']:.1f} and {metrics[m][(C_SPRING, True)]['rmse_pct']:.1f}~\\%"
                    for m in CROWNS if (C_SPRING, False) in metrics[m] and (C_SPRING, True) in metrics[m])
    return " ".join(rf"""
Platen force \(F\) against the platen displacement \(\delta\) in the channel-die tests of the three crown disks: the two
tests (one colour per crown) and the finite-element simulation with NODE springs, without friction (grey, dashed) and
with the friction of the channel die (black). The effective friction stress of the faces on the walls,
\(\tau_\mathrm{{s}}\) = {a['tau0_used_kPa']:g}~kPa, is determined from the A60 tests and used unchanged for A70 and A95.
The platen friction \(f_p\), measured on each crown's tests, is added with the sign of the platen motion.
Root-mean-square force error against the mean of the two tests, both legs, in \% of the mean test peak, without and
with friction: {err}.
""".split())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    cal = calibration()
    wb = openpyxl.load_workbook(CAL.XLSX, data_only=True, read_only=True)
    all_tests, all_curves, metrics, flags = {}, {}, {}, {}
    for crown in CROWNS:
        runs, pending, missing = crown_runs(crown, cal[crown]["tau0_used_kPa"])
        all_tests[crown] = tests(wb, crown)
        all_curves[crown] = fe_curves(runs, cal[crown]["f_p_N"])
        metrics[crown] = errors(all_tests[crown], all_curves[crown])
        flags[crown] = run_flag(pending, missing)

    CF.style()
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg.set_xlim(0, FIG_W)
    bg.set_ylim(0, FIG_H)
    bg.axis("off")
    w, y0 = 2.80, 0.56
    h = FIG_H - 0.62 - y0
    xs = (0.85, 0.85 + w + 1.48, 0.85 + 2 * (w + 1.48))
    fmax = max(max(max(F.max() for _, F in all_tests[c]) for c in CROWNS),
               max(max((F.max() for _, F in all_curves[c].values()), default=0.0) for c in CROWNS))
    fmin = min(min(min(F.min() for _, F in all_tests[c]) for c in CROWNS),
               min(min((F.min() for _, F in all_curves[c].values()), default=0.0) for c in CROWNS))
    y_title = FIG_H - 0.06
    for n, (crown, x0) in enumerate(zip(CROWNS, xs)):
        ax = fig.add_axes([x0 / FIG_W, y0 / FIG_H, w / FIG_W, h / FIG_H], zorder=2)
        draw_curves_c(ax, all_tests[crown], all_curves[crown], F7.CROWNS[crown][2])
        force_axes(ax, ylabel=(n == 0))
        ax.set_ylim(fmin - 0.04 * (fmax - fmin), 1.04 * fmax)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(20))
        bg.text(x0 + 0.5 * w, y_title, f"{crown} crown", fontsize=TITLE_FS, ha="center", va="top", color="black")
        bg.text(x0 + 0.5 * w, y_title - 0.30, subtitle(cal, crown), fontsize=11, color="#5F5F5F", ha="center",
                va="top")
        if flags.get(crown):
            ax.text(0.98, 0.04, flags[crown], transform=ax.transAxes, fontsize=10, color=FLAG, ha="right",
                    va="bottom", linespacing=1.15, zorder=8)
        handles = [Line2D([], [], color=F7.CROWNS[crown][2], lw=1.5, alpha=0.6), Line2D([], [], ls="--", **C_FREE),
                   Line2D([], [], **C_FRIC)]
        leg = ax.legend(handles, ["Experimental data", "FE, no friction", "FE + friction"], loc="upper left",
                        fontsize=11, frameon=True, fancybox=False, edgecolor="0.8", framealpha=1.0, borderpad=0.5,
                        handlelength=2.2, handletextpad=0.6, labelspacing=0.40, bbox_to_anchor=(0.02, 0.99))
        leg.get_frame().set_linewidth(0.9)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    out.with_name(out.stem + "_caption.txt").write_text(caption(cal, metrics) + "\n", encoding="utf-8", newline="\n")
    print(f"written {out} ({FIG_W:g} x {FIG_H:.2f} in) and its caption")
    for crown in CROWNS:
        c, m = cal[crown], metrics[crown]
        print(f"{crown}: tau_s {c['tau0_used_kPa']:g} kPa ({c.get('tau_source', '')}), f_p {c['f_p_N']:.2f} N; test "
              f"peaks {m['test_peaks'][0]:.1f}, {m['test_peaks'][1]:.1f} N")
        for sp in SPRINGS:
            for fric in (False, True):
                if (sp, fric) not in m:
                    print(f"   {sp:4s} {FRICTION[fric]}: missing")
                    continue
                r = m[(sp, fric)]
                print(f"   {sp:4s} {FRICTION[fric]:16s}: peak {r['peak']:.1f} N; RMSE {r['rmse_pct']:.1f} % (loading "
                      f"{r['load_pct']:.1f} %, mean {r['load_bias_N']:+.1f} N; unloading {r['unload_pct']:.1f} %)")


if __name__ == "__main__":
    main()
