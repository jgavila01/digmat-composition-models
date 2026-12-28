# Figures of the preprint and the supplement

Every figure of the preprint (arXiv:2609.04541, revised version) and the supplement that comes from code is written
to this folder by its notebook: `NAME.pdf` (vector), the file that the composite figures include, and `NAME.png`
(600 dpi, transparent background), a preview. Only the PDF files are part of the repository; the PNG previews are
written next to them when the notebooks run. The list below gives, for each file, the notebook, the cell, and the
variables that set its style.

The composite figures (`FigureN.tex`, typeset with xelatex) and the schematics belong to the manuscript sources, which
are not part of this repository.

## Changing a figure

1. Open the notebook and search for `paper_figure("NAME")`: that line opens the figure's cell.
2. Edit the style variables listed below. Line numbers count from the top of the cell (VS Code setting
   `notebook.lineNumbers`). They shift when a cell is edited; the variable names stay.
3. Run the notebook from the top. Trained models load from `saved/` and nothing retrains while the checkpoints are
   complete. Alternatively, run `python tools/run_nb.py runall:NOTEBOOK` from the project folder; it also replaces the
   notebook with the executed copy.

Resolution, transparency and formats of all files are set in `_save_paper_figures`, in the cell "FIG.0" of each
notebook. `DPI` variables inside figure cells only change the on-screen display. A cell that shows two figures writes
`NAME` and `NAME_2`.

No cell sets `mathtext.default`. Matplotlib 3.11 italicises digits when it is `"it"` (P₁₁, 10⁵), while the printed
figures have upright digits, which is what the default gives.

Typography (3 Dec 2026): words, tick numbers and legends in Arial; math symbols in Cambria (Word equation style, as
Figure 2): rcParams `mathtext.fontset` "custom", `mathtext.rm` "Cambria", `mathtext.it` "Cambria:italic",
`mathtext.bf` "Cambria:bold", `mathtext.fallback` "stix", set in the FIG.0 cell of each notebook (in
semiclosed_flow, FD_branches, AB_branch_barrier and barrier_function: in their existing rc cells; cells that set
`font.family` use "Arial"). Numbers that act as ticks and units inside math are wrapped in `\mathregular` so that
they stay in Arial (e.g. s$^{\mathregular{-1}}$). Rates are written in s⁻¹. Parity axes read
$P_{11}^{\mathrm{data}}$ and $P_{11}^{\mathrm{model}}$.

Titles, panel letters and a few annotations were added by hand when the paper figures were assembled; they are
listed at the end ("Added by hand").

## Main text

**Figure 1**: drawn by the script `paper_figures/figure1/fig1_digital.py` (see "Made by scripts").

**Figure 2** and the diagram of Figure 3A: schematics drawn in PowerPoint, not produced by code.

Figures 3–7 of the preprint are assembled from several of these files; the file names give the panel.

**Figure 3A**: the small y(s) icon inside the NODE box of the diagram is `Fig03_A_trajectories_icon`, cropped to
s ≈ 0.03–0.62 and y ≈ 0–1.04 with the axes removed. The rest of panel A is a schematic.
- Notebook: `hyper/multimatNODE_BoyceData_Josue/multimatNODE_training.ipynb`, cell "NODE trajectories y(s) — single
  subplot, A30 Black only".
- Style: rcParams (23), `y0_list` (286), `BLUE` (295), `ALPHA` and `LW` (297–298), figure size (305).

**Figure 3B**: `Fig03_B_trajectories`
- Notebook: same as 3A, cell "NODE trajectories y(s) — single subplot (A30 Black + A95 Grey), updated palette".
- Style: `SIZE_LEGEND`, `SIZE_LABEL`, `SIZE_TICK` (24–26; 16.5 and 14 since 3 Dec 2026, the print has 7-pt labels and
  6-pt ticks, as panels C-E; three y ticks), rcParams (30),
  `MATERIAL_COLORS` (252), `y0_list` (286), `ALPHA` and `LW` (288–289), figure size (293).

**Figure 3C–E**: `Fig03_C_to_E_response`
- Notebook: same as 3A, the second cell "1x3 compact figure" (∂ψ/∂I₁ in MPa, table column "H"). The first cell with that
  title is an unused variant.
- Style: `FIG_W_PER_SUBPLOT` and `FIG_H_PER_SUBPLOT` (43–44), font sizes `SIZE_LABEL` to `SIZE_TABLE` (46–50), insets
  `INSET1_*` and `INSET2_*` (55–68), rcParams (97), `MATERIAL_COLORS` (214), figure size (492), table (713).

**Figure 4A**: `Fig04_A_fits`
- Notebook: `hyper/multimatNODE_BoyceData_Josue/multimatNODE_training.ipynb`, cell "Cell 4: Plot with loaded models +
  NODE in first column" (the third cell with that title). Its second figure (parameters vs A) is not exported.
- Style: `FIGSIZE_FIG1` (44), `COLUMN_WSPACE` (45), `FIG1_RIGHT_MARGIN` (48), `LEGEND_AX_ANCHOR` (49), `FIG1_LABEL_SIZE`
  and `FIG1_TICK_SIZE` (54–55), insets `INSET_WIDTH`, `INSET_HEIGHT`, `INSET_VERTICAL_SHIFT`, `INSET_BORDERPAD` (59–62),
  inset fonts and ticks (64–69), `FIG1_LEGEND_FONT_SIZE` and `FIG1_LEGEND_TITLE_SIZE` (79–80).

**Figure 4B**: `Fig04_B_parameters`
- Notebook: same as 4A, cell "Figure 2: learned parameters vs P + NODE softplus(E)".
- Style: figure size (8), `LABEL_FONTSIZE`, `TITLE_FONTSIZE`, `TICK_FONTSIZE` (18–20).

**Figure 4C**: `Fig04_C_contours`
- Notebook: same as 4A, the second cell "Corrected contour maps on the (lambda1, lambda2) plane". The first cell with
  that title (panel titles, a second stress-difference figure) is an unused variant.
- Style: grid `N_GRID` (49), `AXIS_LABEL_FONTSIZE` and `CONTOUR_LABEL_FONTSIZE` (55–56), colormaps `CMAP_PSI1` (503),
  positions of the I1 labels `I1_LABEL_POSITIONS` (644), figure size (739).

**Figure 5, panels A and B (top row)**: `Fig05_AB_heldout_nrmse`
- Notebook: `hyper/multimatNODE_BoyceData_Josue/LMO_Aseries_Ponly_fair_5fold_ready.ipynb`, cell "CELL 4 — Figure 1".
  Panel A is the three left plots, panel B the heatmap.
- Style: `PAPER_PALETTE` (29), `MODEL_COLORS` (45), `PLOT_MODEL_LABELS` (54), `PANEL_SIZE_PT` and `FIGSIZE` (68–69),
  font sizes `BASE_FONT_SIZE` to `COLORBAR_TICK_SIZE` (73–83), legend spacing and handles (85–92), axes positions in
  inches `AXES_BOTTOM` to `MODEL_TICK_ROTATION` (97–103). Restyled 29 Nov 2026 (style only): larger fonts; one model
  legend for the parity plot and the profiles, above the three plots of A, off the data, with thicker lines and bigger
  markers; the long model name on two lines in the rotated labels. The saved panel keeps 1532.86 x 401.24 pt (the size
  Figure5.tex places): the axes are placed in inches and an invisible frame fixes the tight bounding box.
  `BASE_FONT_SIZE` (13) and the rcParams legend size (13.5) stay as before because the 5C cell inherits them.
- Several seeds (29 Nov 2026): when the multi-seed tables `PONLY_LOAO_*_multiseed.csv` exist (folds run by
  `lmo_multiseed.py`, 5 seeds per fold; tables written by `lmo_multiseed_aggregate.py`, both next to the notebook), the
  bars, material points, profiles and heatmap show the mean over the seeds, and the error bars and "±" values the
  standard deviation over the seeds; the parity plot keeps the published seed. `python lmo_multiseed_aggregate.py
  --figure` redraws this file and 5C without Jupyter. Size of the "±" text: `HEATMAP_SD_TEXT_SIZE` (heatmap section).

**Figure 5C**: `Fig05_C_heldout_curves`
- Notebook: same as 5AB, cell "CELL 5 — Figure 2".
- Style: `PLOT_MODEL_LABELS` (20), `FONT_SIZE_ALL` (32; all sizes follow it, 34–40), `INSET_VERTICAL_POSITION` (44),
  legend handles `LEGEND_MODEL_LINE_WIDTH` to `LEGEND_HANDLE_LENGTH_C` (48–51; thicker since 29 Nov 2026),
  `PLOT_MODEL_COLORS` (54), figure size (207). Uses `MODEL_COLORS` and `clean_ax` of the 5AB cell, so it runs after it;
  `python lmo_multiseed_aggregate.py --figure` redraws it that way without Jupyter.

**Figure 5D, loss surfaces**: `Fig05_D_surfaces`, `_2`, `_3`, `_4` (NODE, Neo-Hookean, Fung, Arruda–Boyce)
- Notebook: `hyper/multimatNODE_BoyceData_Josue/multimatNODE_training.ipynb`, cell "5) Individual figures (Option 1
  refined: manual MSE near z-axis + rounded max)". The loss landscapes are read from the cache in
  `Saved_Aseries/loss_landscape_minimal/`.
- Style: 3-D view `ELEV` and `AZIM` (101–102), `SPHERE_ALPHA` (114; the ball that marks the trained solution),
  figure size (255). The axes draw by zorder (`ax.computed_zorder = False`, 257) so that the ball stays over the
  surface at 600 dpi; with 3-D depth sorting the surface covered it.
- Surfaces: linear interpolation of the computed 61 × 61 grid (4 Dec 2026; was a bicubic spline with a Gaussian filter, which overshot next to the peaks).

**Figure 5D, insets**: `Fig05_D_insets`, `_2`, `_3`, `_4` (NODE, Neo-Hookean, Fung, Arruda–Boyce)
- Notebook: same as the surfaces, cell "Rich loss landscape dashboard — PLOT ONLY: Figure B (minimal + singles)". Only
  the four single maps are exported, not the 2×2 overview drawn first.
- Style: rcParams (23), colormaps `CMAP_NODE`, `CMAP_NH`, `CMAP_FU`, `CMAP_AB` (113–116), size of the single maps (272),
  size of the ζ_x and ζ_y labels (`fontsize` in `draw_local_panel`, 227–228; 64 pt, as the maps print about 12×
  smaller; the coordinates were α and β until 3 Dec 2026).
  The map frame takes `axes.linewidth` = 1.3 from an earlier cell (28), so run the notebook from the top.

**Figure 6A**: `Fig06_A_curves`
- Notebook: `visco/nn_flow/nn_flow.ipynb`, the second cell "Cell A10 — Final BB/NODE fit tables and five-material
  parity plots" (larger insets). The first cell with that title is an unused variant. Both come after the cell
  "Cell A8.3.new — verified AB/NODE checkpoint loader", which loads the two models; before it they draw NODE only.
- Style: `A10_SUBPLOT_WIDTH`, `A10_FIGURE_HEIGHT`, `A10_LEGEND_WIDTH` (30–32), `A10_DATA_LINEWIDTH` and
  `A10_DATA_ALPHA` (34–35), inset `A10_INSET_BOX` (37), inset fonts (44–45; the labels 13 pt since 3 Dec 2026, were
  11.5, as the Cambria symbols are smaller), main-axes fonts `A10_LABEL_FONTSIZE`, `A10_TICK_FONTSIZE`,
  `A10_TITLE_FONTSIZE` (49–51; 14, 10.5 and 12 pt since 4 Dec 2026, were 10, 8 and 10: about 5.8, 4.3 and 4.9 pt as
  printed in Figure 6), `A10_PARITY_MARKER_SIZE` (54), colors (56–58), legend names `A10_MODEL_LABELS` (61; the code
  calls the AB model "BB"), y-tick locator (504; nbins 9 keeps the ticks of the former 8-pt labels), figure size (1013).
- Saved frame (3 Dec 2026, `paper_figure_frame` before `plt.show()`, cells of `nn_flow.ipynb` and
  `nn_flow_A_plus_B.ipynb`): the panels of Figs. 6–8, S3, S7–S10 and S-D1 B are saved with the frame of their
  published files, not with the tight bounding box, so that their composites place them unchanged when the widths of
  the labels change (Fig. S5 uses `tight_layout` and keeps the tight box). A change of
  the figure size or layout needs a new frame.

**Figure 6B–E**: `Fig06_B_to_E_energy`
- Notebook: `visco/nn_flow/nn_flow.ipynb`, the second cell "LAYOUT C — updated common-lambda energy summary" (dotted
  ψ^EQ bars, dark hatched branch C, one inset y-limit for both models). The first cell with that title is an unused
  variant; panels B–D are identical in both.
- Style: `FONT_SCALE` (54), sizes `LABEL_SIZE` to `SURF_MODEL_TAG_SIZE` (57–67), `LINE_WIDTH` and `AXIS_LINEWIDTH`
  (69–70), `FIG_SIZE` (72), 3-D view `SURF_ELEV` and `SURF_AZIM` (74–75), `SURF_ALPHA` and `SURF_CMAP` (78–79), inset
  `INSET_*` (82–88), stacked bars `STACK_*` (91–100), `PAPER_PALETTE` (102), `MODEL_LINESTYLE` (121), names in
  the legend and the D and E tags `ENERGY_MODEL_LABELS` (127; the code calls the AB model "BB"), `MATERIAL_COLORS`
  (140), `RATE_COLORS` (354).
- Notation (3 Dec 2026): branch energies ψ^(B) and ψ^(C) in the E legend (were ψ^NEQ_B and ψ^NEQ_C), rate axis of D
  "Strain rate [s⁻¹]" (was log10 of an ε̇ that the paper does not define; the ticks are the rates), script 𝒟 from
  Cambria Math (`\mathcal{𝒟}`). The equations of B(i)–C are typed in `Figure6.tex` (xelatex, Cambria Math).

Figure 7 compares three models at A60, which is not trained. Each panel of 7A names its model in the legend. In all
three, A60 is evaluated at P = 86.8 in every branch (27 Dec 2026: branch A takes the standardized P, as B and C).

**Figure 7A, NODE**: `Fig07_A_NODE_curves`
- Notebook: `visco/nn_flow/nn_flow.ipynb`, cell "A60 — ONLY LAST SUBPLOT" (experimental + NODE).
- Style: `FIGSIZE` (21), inset `INSET_X` to `INSET_H` (24–27), `LABELSIZE`, `TICKSIZE`, `TITLESIZE` (30–32), `EXP_LW`
  and `EXP_ALPHA` (36–37), `MODEL_LW` and `MODEL_ALPHA` (40–41), `PARITY_POINT_SIZE` and `PARITY_POINT_ALPHA` (44–45).
  Compression is drawn positive, so the axes read |P₁₁| [MPa] and, in the inset, |P₁₁^data| and |P₁₁^model| (3 Dec
  2026; were P₁₁ [MPa], "Exp. P₁₁" and "Model P₁₁").

**Figure 7A, AB without the barrier**: `Fig07_A_AB_curves`
- Notebook: `visco/nn_flow/nn_flow.ipynb`, cell "A60 — ONLY LAST SUBPLOT, AB WITHOUT THE BARRIER" (the AB model of
  Figure 6).
- Style: the same variables and lines as the NODE panel.

**Figure 7A, AB with the barrier**: `Fig07_A_AB_barrier_curves` (not used in the revised Figure 7; written when
`AB_branch_barrier.ipynb` runs)
- Notebook: `visco/nn_flow/AB_branch_barrier.ipynb`, cell "A60 BLACK — EXPERIMENTAL + AB WITH THE BARRIER
  (REGULARIZED)" (case "Barrier-B only").
- Style: `FIGSIZE` (26), `LABELSIZE`, `TICKSIZE`, `TITLESIZE` (28–30), `EXP_LW` and `EXP_ALPHA` (32–33), `MODEL_LW`
  (36), inset `INSET_X` to `INSET_H` (39–42), `PARITY_POINT_SIZE` and `PARITY_POINT_ALPHA` (44–45).

**Figure 7B**: `Fig07_B_metrics`
- Notebook: `visco/nn_flow/nn_flow.ipynb`, cell "A60 BLACK — NODE vs AB WITHOUT AND WITH THE BARRIER" (three bars per
  rate). The cell before it, "A60 BLACK — NODE vs AB (REGULARIZED)" ("Normalized error"), is an unused variant.
- Style: `RATE_LABELS` (32), `RATE_COLORS` (40), models and bar styles `A60_BAR_MODELS` (53), `PLOT_LABELS` (83),
  `RATE_BAR_COLORS` (92), `MEAN_COLOR` (97), `BAR_COLORS` (99), `BAR_WIDTH` and `VALUE_LABEL_SIZE` (117–118), figure
  size (160). The rate ticks are plain text (3 Dec 2026; in math they were set in the math font). `Figure7.tex` cuts
  the three legend entries out of this file at measured offsets: after a change of the legend text, read them again.
- Reads `visco/nn_flow/saved/A60_metrics_NODE.csv` and `A60_metrics_AB.csv`, written by the metrics cell of the same
  notebook, and `visco/nn_flow/AB_branch_barrier/A60_metrics_AB_regularized.csv`, written by
  `AB_branch_barrier.ipynb`, so run that notebook first. The cell stops if a file lacks the loading and unloading
  columns (files written before 3 Nov 2026).

**Figure 8**: `Fig08_internal_state`
- Notebook: `visco/nn_flow/nn_flow_A_plus_B.ipynb`, cell "Cell A8.14.combined_internal_used_state_plus_tauBC_4rows"
  (four rows, branches B and C). It reads the A + B + C models of `visco/nn_flow/saved/`, so run `nn_flow.ipynb`
  first. The three-row cells of both notebooks are unused variants.
- Style: fonts `FIG8_RC` (23; the printed sizes and `PAPER_TYPE_RC`, restored at the end of the cell), `FIGSIZE` (58),
  `ALPHA_LINE` (69), text, axis and guide colors (71–73), `LEGEND_EDGE` (74), `PALETTE_NAME` (76; choices in
  `PALETTES`, 78), `TAU_B_CMAP` and `TAU_C_CMAP` (85, 89). Notation (3–4 Dec 2026): branch index as a superscript in
  parentheses, λ_e^(B), λ_v^(B), λ_e^(C), λ_v^(C), τ̃_eff^(B), τ̃_eff^(C) (were λ_e^B, ..., τ̃^B_eff), "eff" upright
  as in Figure 2; the suffix "(used)" of the phase-portrait axes removed. The formula of C is typed in
  `Figure8.tex` (8 pt, two lines, Cambria Math).

**Figure 9**: `Fig09_semiclosed_laws`
- Notebook: `visco/semiclosed_flow/semiclosed_flow.ipynb`, the second cell "Combined figure — four rows, five columns,
  one boxed legend" (no suptitle, larger fonts). The first cell with that title is an unused variant.
- Style: `FIG_W` (70), fonts `FONT_TITLE` to `FONT_ROW` (74–79), `ALPHA_DATA` (86), colors (97–100), `MODE_MARKER`
  (105), `MODE_FUNCTION_LINESTYLE` (110), `MODE_RESPONSE_LINESTYLE` (115), `MATERIAL_PALETTE` (120).

## Supplement

**Figure S-D1 A**: `FigSD1_A_schematic` (since 1 Dec 2026; before, the authors' PowerPoint schematic)
- Script: `visco/nn_flow/fig_sd1_A_schematic.py` (a computed toy: four quadratic curve losses, one epoch of
  full-batch and of curve-sequential plain gradient steps). Style: `INK`, `PULL`, `CONT` (colors), `FS`, `FS_TITLE`
  (fonts), `W`, `AX_W` (size; drawn at twice the printed size).

**Figure S-D1 B and C**: `FigSD1_B_learning_rate_atlas` (one file: row 1 = B, the maps; row 2 = C, mean NRMSE
against epoch)
- Notebook: `visco/nn_flow/nn_flow.ipynb`, cell "[Cell GD.EMPIRICAL-ATLAS-CHIC-WHITE]". It reads the learning-rate
  sweep in `visco/nn_flow/saved/gradient_dynamics_lr_sweep/`, written by the cell before it. It also draws the column
  titles and the boxed objectives (since 1 Dec 2026) and prints the frame positions used by `FigureSD1.tex`.
- Style: `GD_CHIC_CMAP_NAME` (37; choices in `GD_CHIC_CMAPS`, 122), density grid `GD_EMPIRICAL_GRID_SIZE` and
  `GD_EMPIRICAL_BANDWIDTH` (39–40), layout in inches `GD_EMPIRICAL_FIGSIZE` to `GD_LEGEND_CORNER_IN` (53–62), ticks
  and limits `GD_HISTORY_YLIM` to `GD_COLORBAR_TICKS` (65–70), column titles `GD_APPROACH_LABELS` (83), objectives
  `GD_APPROACH_OBJECTIVES` (89), line styles and markers (97–103), `GD_LR_BASE_COLORS` (109), colors (145–158), font
  sizes (160–178). Fonts (3 Dec 2026): `GD_LOCAL_RCPARAMS` (182) takes `PAPER_TYPE_RC` of cell FIG.0 (Arial words,
  Cambria math; the boxed objectives were Computer Modern, the ℒ and ℛ now come from Cambria Math). Saved frame
  `GD_SAVED_FRAME_IN` (1711; the 1 Dec 2026 file, 950.3 x 700.7 bp); the frame positions printed for `FigureSD1.tex`
  are computed from it.

**Figure S-D1 D**: `FigSD1_D_epochs_to_target`
- Script: `visco/nn_flow/fig_sd1_D_epochs_to_target.py`. It reads `comparison_timing.csv` and
  `comparison_history.csv` of the learning-rate sweep: epochs to the first evaluation with mean NRMSE <= 0.06, a top
  axis in hours at `SECONDS_PER_EPOCH` = 13 (checked against the measured times; the docstring explains why epochs,
  not wall-clock). Style: `COL` (learning-rate palette), `STYLE` (lanes), `W`, `H`, margins `L`, `R`, `B`, `T`.
  Math in Cambria since 3 Dec 2026 (`mathtext.default` "regular" removed, so η = 2 × 10⁻ⁿ is set as in panel C).

**Figure S1**: `FigS01_constitutive_response`
- Notebook: `hyper/multimatNODE_BoyceData_Josue/multimatNODE_training.ipynb`, cell "Compact 1×4 figure (ψ, ∂ψ/∂I1, d²ψ/dI1², P11 vs λ)".
- Style: `SIZE_TITLE`, `SIZE_LABEL`, `SIZE_TICK`, `SIZE_LEG` (58–61), rcParams (63), `COLOR` (210), figure size (424).

**Figure S2**: `FigS02_parity_residuals`
- Notebook: same as S1, cell "CELL — Residual diagnostics (ALL A-SERIES SAMPLES) …".
- Style: `COLOR_OF` (534), rcParams (543), figure size (550). The cell inherits `axes.linewidth` 1.3 from an earlier
  cell; its density colorbar has ticks every 250, the print every 500.

**Figure S3**: `FigS03_high_rate_audit`
- Notebook: `visco/nn_flow/nn_flow.ipynb`, cell "Cell A8.22 — BB/NODE high-rate audit with smoothed visualization".
- Style: `LW_ALPHA` (818), font sizes (822–826), `COLUMN_WSPACE` and `ROW_HSPACE` (829–830), `PANEL_WIDTH`,
  `PANEL_HEIGHT`, `LEGEND_WIDTH` (832–834), data markers `A822_DATA_MARKER*` (839–853), smoothing
  `A822_SMOOTH_DASHED_WINDOW` (878).
- Row 4 cut (28 Nov 2026): `A822_CUT_C_AT_BB_PLATEAU` and `A822_PLATEAU_RTOL` (904–916). For A95 Grey both α_C curves
  and the horizontal axis end where the AB α_C breaks onto its chain-locking plateau (I1e,C = 3.00336); the plateau,
  up to 3.00622, is not drawn.
- The values of the two tables next to the figure are written by the same cell to `FigS03_tables.csv` (this folder):
  μ, N, χ_chain and the maximum I1e of branches B and C, AB model, 0.5/s curve. The maximum is taken over the loading
  part (the states drawn in rows 3 and 4, except the A95 α_C plateau cut above), and χ_chain = √(I1e,max / 3) / √N.
- 3 Dec 2026, notation (branch index as a superscript in parentheses): the axes of B read α^(B) [MPa] against
  I_{1,e}^(B) and α^(C) [MPa] against I_{1,e}^(C) (were α_B, α_C, I_{1e,B}, I_{1e,C}); the legend P^(B), P^(C) (were
  P_B, P_C; P_total and P_eq unchanged); the table headers of `FigureS3.tex` μ^(B), N^(B), χ_chain^(B), max I_{1,e}^(B)
  and the same for C. The saved frame is that of the
  published file, 0.1 in lower at the bottom for these taller labels (`FigureS3.tex` places the panel by its width and
  top-left corner). The tables of `FigureS3.tex` are typed in Arial with Cambria Math headers (xelatex).

**Figure S4 (Fung–Demiray), panel A**: `FigS04_FD_stress`
- Notebook: `visco/nn_flow/FD_branches.ipynb`, cell "TRAIN / RESUME FD-B+C CASE". It draws with
  `plot_fd_case_decomposition` from the cell "FD PLOT UTILITIES — P11 decomposition by branch".
- Style, in "FD PLOT UTILITIES": `COL_FD` (32), `LW_DATA`, `LW_TOTAL`, `LW_BRANCH` (40–42), `AXIS_LABEL_SIZE`,
  `TITLE_FONT_SIZE`, `LEGEND_FONT_SIZE` (44–46), `DATA_MARKER_SIZE` (54). Rate and materials: `PLOT_FD_RATE` and
  `PLOT_FD_MATERIALS` in the controls cell (74–75).

**Figure S4, panel B**: `FigS04_FD_coefficients`
- Notebook: same as S4 A, the second cell "FD-B+C — alpha_B and alpha_C vs I1e_B / I1e_C" (no global title; x ticks
  at the initial and the maximum I1e). The first cell with that title is an unused variant.
- Style: `FD_ALPHA_RATE` (21), `FD_ALPHA_MATERIALS` (23), figure size (265). The learned Fung–Demiray parameters in the
  table next to the figure are in `visco/nn_flow/FD_branches/FD_BRANCH_PARAMETER_TABLE.csv`.

**Figure S5**: `FigS05_training_convergence`
- Notebook: `visco/nn_flow/nn_flow.ipynb`, cell "Cell A9.inspect_history_BB_NODE".
- Style: `HIST_FIGSIZE` (64), `HIST_AXIS_LABEL_SIZE` (71), `HIST_TICK_LABEL_SIZE` (78), colors (131–134), `MODE_COLORS`
  (138), `MODE_LINESTYLES` (144).

**Figure S6A**: `FigS06_A_barrier_function`
- Notebook: `visco/nn_flow/barrier_function.ipynb`, the second cell "VISUALIZE LOGARITHMIC FINITE-CHAIN BARRIER".
- Style: `PAPER_PALETTE` (23), `SIZE_LABEL`, `SIZE_TICK`, `SIZE_LEGEND` (34–36), rcParams (39), figure size (75).

**Figure S6B**: `FigS06_B_barrier_stress`
- Notebook: `visco/nn_flow/AB_branch_barrier.ipynb`, cell "TRAIN / RESUME SELECTED CASES". It draws with
  `plot_case_decomposition` from the cell "PLOT UTILITY — P11 vs lambda decomposition for one case".
- Style, in "PLOT UTILITY": `COL_BRANCH` (32), `LW_DATA`, `LW_TOTAL`, `LW_BRANCH` (40–42), `AXIS_LABEL_SIZE`,
  `TITLE_FONT_SIZE`, `LEGEND_FONT_SIZE` (44–46), `SHOW_CASE_SUPTITLE` (48; False, as printed: True writes the case
  name "Barrier-B only" above the panels), `DATA_MARKER_SIZE` (55). Rate and materials: `PLOT_BRANCH_BARRIER_RATE` and
  `PLOT_BRANCH_BARRIER_MATERIALS` in the controls cell (80–81).

**Figure S6C**: `FigS06_C_barrier_alpha`
- Notebook: same as S6B, cell "AB barrier case — alpha_B and alpha_C vs I1e_B / I1e_C".
- Style: `AB_ALPHA_RATE` (20), `AB_ALPHA_MATERIALS` (22), `AB_ALPHA_COLOR` (282), `LW_ALPHA` (288), `TITLE_FS` and
  `LEGEND_FS` (289–292), figure size (307).

**Figure S7**: `FigS07_interpolated_rates`
- Notebook: `visco/nn_flow/nn_flow.ipynb`, cell "Interpolated-rate P11-lambda curves — chic 2x5 grid".
- Style: `INTERP_FONT_SCALE` (54; the sizes at 56–59 follow it), `INTERP_PANEL_W` and `INTERP_PANEL_H` (61–62),
  `INTERP_AXIS_LINEWIDTH` and `INTERP_LINE_WIDTH` (65–66), `PAPER_PALETTE` (92), `INTERP_RATE_COLORS` (106),
  `REF_LOW_STYLE` and `REF_HIGH_STYLE` (130–142), rcParams (154; `PAPER_TYPE_RC` since 3 Dec 2026, was DejaVu Sans).
  Compression is drawn positive (`INTERP_COMPRESSION_POSITIVE`, 48), so the axes read |P₁₁| [MPa] (3 Dec 2026; were
  P₁₁ [MPa]).

**Figure S8**: `FigS08_P_sweep`
- Notebook: `visco/nn_flow/nn_flow.ipynb`, cell "Cell A8.xx.P_sweep_stacked3D_all_rates_BB_NODE".
- Style: `P_GRID` (83), `YLIM_C` and `YLIM_B` (136–140), `ALPHA_LINE` (144), 3-D view `VIEW_ELEV` and `VIEW_AZIM`
  (146–147), colors (149–151), `PALETTE_NAME` (153; choices in `PALETTES`, 167), `FIGSIZE` (914). The vertical axis
  reads "P [%]" (3 Dec 2026; was "P"); the other axes λ_v^(B), λ_e^(B), λ_v^(C), λ_e^(C) (were λ_v^B, λ_e^B, λ_v^C,
  λ_e^C).

**Figure S9**: `FigS09_A_plus_B`
- Notebook: `visco/nn_flow/nn_flow_A_plus_B.ipynb`, cell "Cell B5.compare — A+B+C versus A+B".
- Style: `COMPARE_SUBPLOT_WIDTH`, `COMPARE_FIGURE_HEIGHT`, `COMPARE_LEGEND_WIDTH` (38–40), line widths and alphas
  (42–48), `COMPARE_INSET_BOX` (50), inset fonts (57–58; the labels 13 pt since 3 Dec 2026, were 11.5),
  `COMPARE_PARITY_MARKER_SIZE` (61), colors (63–65). The cell sets `PAPER_TYPE_RC` itself (32), because the energy cells
  before it set DejaVu Sans for the whole notebook.

**Figure S10**: `FigS10_energy_trajectories`
- Notebook: `visco/nn_flow/nn_flow.ipynb`, cell "UPDATED PLOT — corrected Psi^NEQ trajectories".
- Style: `FS_LABEL`, `FS_TICK`, `FS_TITLE`, `FS_MODEL_TITLE`, `FS_LEGEND` (56–60), `FIGSIZE` (62), rcParams (86;
  `PAPER_TYPE_RC` since 3 Dec 2026, was DejaVu Sans).
- Notation (3 Dec 2026): ψ^(B) [MPa], ψ^(C) [MPa], ψ^(r) [MPa] (the row with both branches against t, was "ψ^NEQ"),
  ψ^NEQ_total [MPa], t [s]; legend title "Strain rate" (was "Rates"); rate labels in Arial (were set entirely in math).

**Figure S11**: `FigS11_semiclosed_training`
- Notebook: `visco/semiclosed_flow/semiclosed_flow.ipynb`, cell "Cell A11.composite_layout_v7 — BB-only + inset parity".
- Style: `FIG_W` and `FIG_H` (54–55), fonts `FONT_*` (58–65), `TICK_LEN` and `TICK_W` (67–68), `NRMSE_YLIM` (72),
  `MAIN_WSPACE` and `MAIN_HSPACE` (77–78), violins `VIOLIN_*` (84–87), insets `INSET_*` (121–158), `OPTION_LABELS`
  (211), `COLOR_THEME` (484; themes defined at 235–433).

**Figure S12**: `FigS12_semiclosed_portraits`
- Notebook: same as S11, cell "Combined phase portraits — four rows, five materials, one boxed legend".
- Style: `FIG_W` and `FIG_H` (104–111), `ALPHA_MODEL` (132), fonts `FONT_*` (139–167), colors (200–202),
  `RATE_PALETTE` (211).

## Made by scripts

These figures are drawn by scripts, not notebooks (run each from its folder; checkpoints are only read):
- Figure 1: `paper_figures/figure1/fig1_digital.py` -> `Figure1_digital.png` and `Figure1_digital.pdf` in that
  folder (A60 predictions of panel E: `a60_predictions.py`). The crown-and-disk drawing of panel E, `crown_disk.png`,
  is made by `crown_disk_image.py` from `crown_disk_source.png` (the drawing of the published Figure 1, recoloured).
- Figure 7C, Figure S-F1 and Figure S-F2: `loading_scenarios/fem` (README.md there).
- Figure 10 and Figure S14: `loading_scenarios/fig_main_newmodes.py --model NODE` and `--model AB`.
- Figure S13: `loading_scenarios/fig_sm_invariants_energy.py`.
- Figure S15: `paper_figures/branch_character/fig_branches.py` -> `FigureS15.png` in that folder; its data are
  recomputed by `branch_timescales.py` and `character_all.py` in the same folder (README.md there).

## Added by hand

These parts of the printed figures come from no notebook:
- Figure 2 and the diagram of Figure 3A: schematics (Figure 1 is drawn by a script: see "Made by scripts"). Figure
  S-D1: only the panel letters (`FigureSD1.tex`).
- Figure 3: the titles "NODE trajectories" and "Interpolation across P", the "A95 Grey" and "A30 Black" arrows in C.
- Figure 4: the title "Hyperelasticity comparison".
- Figure 5: the titles "Leave-material-out evaluation across digital materials" and "Local stability"; the D insets
  are placed by hand next to their surfaces.
- Figure 6: the title "Viscoelasticity comparison", the equations in B(i)–C, the redrawn B–C legend.
- Figure 8: the "Elastic overshoot" arrow and formula in C.
- Figure 9: the row labels "Option 5" and "Option 2" (the code writes "Option 5 parameters", "Option 5 responses", …).
- Figure S-D1 B: nothing since 1 Dec 2026 (the column titles and the boxed objectives are drawn by the cell).
- Figure S3: the two parameter tables, drawn from the values in `FigS03_tables.csv`.
- Figure S4: the equation in the title and the parameter table (values in `FD_BRANCH_PARAMETER_TABLE.csv`).
- Figure S6A: the equation block.
- All panel letters.

## Numbering note

The supplement PDF of 3 Sep 2026 has two captions labelled "Figure S5": the Fung–Demiray decomposition and the
training convergence. The preprint cites the Fung–Demiray figure as S4, so its files are named `FigS04_*`.
