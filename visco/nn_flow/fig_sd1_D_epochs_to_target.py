"""Panel D of Supplementary Fig. S-D1: epochs (and training time) to reach the same accuracy, full-batch against
curve-sequential training, at the three learning rates of the sweep.

Reads the learning-rate sweep saved by nn_flow.ipynb, cell "[Cell GD.LR-SWEEP-LOSS-ABLATION]"
(saved/gradient_dynamics_lr_sweep/comparison_timing.csv and comparison_history.csv). For each learning rate, two lanes
start at epoch 0 (the same initial parameters) and end at the first evaluation (every 50 epochs) where the mean NRMSE of
the 20 training curves is at or below 0.06. Nothing is trained.

Why epochs: both strategies do the same work per epoch (20 curve integrations with gradients; checked below from
training_gradient_evals = 20 x epochs for every run). The measured time per epoch is also the same, about 13 s, except
during the first ~350 epochs of the three full-batch runs (19-20 s per epoch in all three at the same clock time, 4 Nov
2026 14:12-16:10: machine load, not the method; checked below). The top axis converts epochs to hours at 13 s per
epoch, valid for both strategies; measured wall-clock ratios would overstate the gain.
Rows in the order of the legend of panels B and C (2e-5 on top). Full-batch: dashed lane, open circle; curve-sequential:
solid lane, filled square; colour = learning rate (the palette of panels B and C). No panel letter: it is added
when the figure is assembled.

usage (from the project root): py -3.13 -B visco/nn_flow/fig_sd1_D_epochs_to_target.py
output: paper_figures/FigSD1_D_epochs_to_target.pdf and .png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).resolve().parent
SWEEP = HERE / "saved" / "gradient_dynamics_lr_sweep"
OUT = HERE.parents[1] / "paper_figures" / "FigSD1_D_epochs_to_target"
TH, TH_LABEL = "0p06", "0.06"
LRS = [2e-5, 2e-4, 2e-3]                                   # top to bottom, as the legend of panels B and C
COL = {2e-5: "#315B88", 2e-4: "#2C8C80", 2e-3: "#C86643"}
EXP = {2e-5: -5, 2e-4: -4, 2e-3: -3}
FB, SQ = "full_batch_nrmse2", "curve_sequential_nrmse2"
SECONDS_PER_EPOCH = 13.0
INK, INK2 = "black", "#4D4D4D"

# words and numbers in Arial; math in Cambria, as in Figures 1 and 2 and in panels B and C (3 Dec 2026; was Arial math
# with mathtext.default "regular", which kept the numbers of the eta labels in Arial)
plt.rcParams.update({
    "font.family": "Arial", "font.size": 16, "mathtext.fontset": "custom", "mathtext.rm": "Cambria",
    "mathtext.it": "Cambria:italic", "mathtext.bf": "Cambria:bold", "mathtext.fallback": "stix",
    "axes.linewidth": 1.2, "xtick.major.width": 1.2, "xtick.major.size": 5, "xtick.labelsize": 16, "pdf.fonttype": 42,
})

# ---- numbers ----------------------------------------------------------------------------------------------------
t = pd.read_csv(SWEEP / "comparison_timing.csv")
h = pd.read_csv(SWEEP / "comparison_history.csv")
h = h[h.active_mean_nrmse.notna()]


def run(ap, lr):
    return t[(t.approach == ap) & np.isclose(t.learning_rate, lr)].iloc[0]


def seconds_per_epoch(ap, lr, first, last):
    r = h[(h.approach == ap) & np.isclose(h.learning_rate, lr)].sort_values("epoch")
    r = r[(r.epoch >= first) & (r.epoch <= last)]
    return np.median(np.diff(r.elapsed_update_s.to_numpy(float)) / np.diff(r.epoch.to_numpy(float)))


data = {}
for lr in LRS:
    fb, sq = run(FB, lr), run(SQ, lr)
    assert fb.training_gradient_evals == sq.training_gradient_evals == 20 * fb.last_epoch     # same work per epoch
    e_fb, e_sq = fb[f"epoch_to_nrmse_{TH}"], sq[f"epoch_to_nrmse_{TH}"]
    final_fb = float(h[(h.approach == FB) & np.isclose(h.learning_rate, lr)].sort_values("epoch").active_mean_nrmse.iloc[-1])
    data[lr] = dict(fb=None if pd.isna(e_fb) else int(e_fb), sq=int(e_sq), budget=int(fb.last_epoch), final_fb=final_fb)
    s_fb_early, s_fb_late = seconds_per_epoch(FB, lr, 1, 350), seconds_per_epoch(FB, lr, 450, 1000)
    s_sq = seconds_per_epoch(SQ, lr, 1, 1000)
    assert 12.0 <= s_fb_late <= 14.0 and 11.0 <= s_sq <= 14.0, (s_fb_late, s_sq)   # the 13 s of the top axis
    print(f"lr {lr:.0e}: epochs to NRMSE <= {TH_LABEL}: full-batch {data[lr]['fb']}, curve-sequential {data[lr]['sq']}"
          f" | s/epoch full-batch {s_fb_early:.1f} (epochs 1-350), {s_fb_late:.1f} (450-1000), curve-sequential {s_sq:.1f}")
BUDGET = data[LRS[0]]["budget"]

# ---- figure (inches; shown at half size in Fig. S-D1, so 16 pt prints at 8 pt) ------------------------------------
W, H = 6.4, 4.45
L, R = 1.50, 1.02          # left: learning-rate labels; right: the 'not reached' note
B, T = 0.80, 1.55          # bottom: ticks and label; top: key, top-axis label and ticks
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([L / W, B / H, (W - L - R) / W, (H - B - T) / H])

GROUP, LANE_GAP = 2.75, 1.0
y_fb = {lr: i * GROUP for i, lr in enumerate(LRS)}
y_sq = {lr: y_fb[lr] + LANE_GAP for lr in LRS}
ax.set_ylim(y_sq[LRS[-1]] + 0.6, y_fb[LRS[0]] - 0.6)
ax.set_xlim(0, BUDGET)
xr = blended_transform_factory(ax.transAxes, ax.transData)   # x in axes fraction, y in data

STYLE = {"fb": dict(ls=(0, (2.4, 1.5)), lw=4.0, marker="o", ms=14, mfc="white", mew=2.6),
         "sq": dict(ls="-", lw=5.0, marker="s", ms=12.5, mfc=None, mew=0)}


def lane(lr, kind, end, reached=True):
    s, c, y = STYLE[kind], COL[lr], (y_fb if kind == "fb" else y_sq)[lr]
    ax.plot([0, end], [y, y], color=c, lw=s["lw"], ls=s["ls"], solid_capstyle="butt", dash_capstyle="butt",
            zorder=2, clip_on=False)
    if reached:
        ax.plot([end], [y], marker=s["marker"], ms=s["ms"], mfc=s["mfc"] or c, mec=c, mew=s["mew"], zorder=3,
                clip_on=False)
        if end > 0.8 * BUDGET:     # no room on the right: above the marker
            ax.annotate(f"{end}", (end, y), xytext=(0, 9), textcoords="offset points", ha="center", va="bottom",
                        fontsize=16, color=INK, annotation_clip=False)
        else:
            ax.annotate(f"{end}", (end, y), xytext=(11, 0), textcoords="offset points", ha="left", va="center",
                        fontsize=16, color=INK, annotation_clip=False)
    else:       # still above the target when the run stopped
        ax.plot([end], [y], marker=">", ms=13, color=c, zorder=3, clip_on=False)


for lr in LRS:
    d = data[lr]
    lane(lr, "fb", d["fb"] if d["fb"] else d["budget"], reached=d["fb"] is not None)
    lane(lr, "sq", d["sq"])
    ymid = 0.5 * (y_fb[lr] + y_sq[lr])
    ax.text(-0.05, ymid, rf"$\mathit{{\eta}} = 2\times10^{{{EXP[lr]}}}$", transform=xr, ha="right", va="center",
            fontsize=17, color=INK, clip_on=False)
    if d["fb"] is None:     # full-batch ends the run above the target (final value in the caption)
        ax.text(1.04, y_fb[lr], "not\nreached", transform=xr, ha="left", va="center", fontsize=16, color=INK,
                linespacing=1.0, clip_on=False)
    else:   # on the curve-sequential row, after its end label; integer ratio (50-epoch evaluation grid)
        ax.annotate(f"{d['fb'] / d['sq']:.0f}× fewer epochs", (d["sq"], y_sq[lr]), xytext=(62, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=16, fontweight="bold", color=INK,
                    annotation_clip=False)

for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.spines["left"].set_bounds(y_fb[LRS[0]] - 0.45, y_sq[LRS[-1]] + 0.45)
ax.set_yticks([])
ax.set_xticks([0, 250, 500, 750, 1000])
ax.set_xlabel(f"Epochs to reach mean NRMSE ≤ {TH_LABEL}", fontsize=16, labelpad=6)

# top axis: the same epochs in hours at 13 s per epoch (equal for both strategies)
top = ax.secondary_xaxis("top", functions=(lambda e: e * SECONDS_PER_EPOCH / 3600.0,
                                           lambda hr: hr * 3600.0 / SECONDS_PER_EPOCH))
top.set_xticks([0, 1, 2, 3])
top.tick_params(labelsize=16, width=1.2, length=5)
top.spines["top"].set_linewidth(1.2)
top.set_xlabel(f"Training time [h] at {SECONDS_PER_EPOCH:.0f} s per epoch", fontsize=16, labelpad=6)

# key: the line style carries the strategy (neutral grey)
kx, ky0, dy = 0.50 / W, (H - 0.24) / H, 0.36 / H     # starts right of the panel letter of the assembled figure
for k, (kind, name) in enumerate((("fb", "Full-batch: 1 update per epoch"),
                                  ("sq", "Curve-sequential: 20 updates per epoch"))):
    s, y = STYLE[kind], ky0 - k * dy
    fig.add_artist(Line2D([kx, kx + 0.55 / W], [y, y], color=INK2, lw=s["lw"] * 0.85, ls=s["ls"],
                          solid_capstyle="butt", dash_capstyle="butt"))
    fig.add_artist(Line2D([kx + 0.55 / W], [y], marker=s["marker"], ms=s["ms"] * 0.8, mfc=s["mfc"] or INK2,
                          mec=INK2, mew=s["mew"] * 0.8))
    fig.text(kx + 0.75 / W, y, name, ha="left", va="center", fontsize=16, color=INK)

OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
fig.savefig(OUT.with_suffix(".png"), dpi=200, facecolor="white")
print(OUT.with_suffix(".pdf"), "(%.2f x %.2f in)" % (W, H))
