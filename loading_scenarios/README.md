# Loading scenarios: plane strain, tension and finite elements

This folder tests the paper's published viscoelastic model (`../visco/nn_flow/saved`, calibrated on uniaxial
compression only) in states of deformation that were not used for training, plane-strain compression and uniaxial
tension, and holds the finite-element code of the paper's channel-die example (Fig. 7C). Nothing here retrains the
published model: the checkpoints and the data are only read. The tests in plane strain and tension are those of Shen
and Boyce (2026):
B. Shen and M. C. Boyce, Composition-dependent nonlinear viscoelastic-viscoplastic behavior and constitutive framework
for digitally mixed polymers spanning the glass transition, arXiv:2609.04399.

These tests are not yet public. Every input and result of Figs. 10, S13 and S14 contains them or depends on them, so
those files and the three figures are held back until the tests are public (see [Not included](#not-included)); the
code that makes them is included.

## Figures and tables of the paper

| Paper | Script | Command | Run time |
|---|---|---|---|
| Fig. 10 (NODE springs) and Fig. S14 (Arruda-Boyce springs) | `fig_main_newmodes.py` | `py -3.13 -B fig_main_newmodes.py --model both --measure nominal` | a few seconds |
| Fig. S13 | `fig_sm_invariants_energy.py` | `py -3.13 -B fig_sm_invariants_energy.py --workers 8` | about 30 s |
| Fig. 7C | `fem/crown_channel_figure.py` (from the channel-die runs of `fem/crown_channel.py`) | `py -3.13 -B crown_channel_figure.py` (in `fem/`) | about 10 s |
| Fig. S-F1 | `fem/fem_algorithm_figure.py` | `py -3.13 -B fem_algorithm_figure.py` (in `fem/`) | a few seconds |
| Fig. S-F2 | `fem/channel_sm_figure.py` (from the channel-die runs of `fem/crown_channel.py` and `fem/results/channel/friction_calibration.json`) | `py -3.13 -B channel_sm_figure.py` (in `fem/`) | seconds |
| The verification tests that Appendix F refers to (`fem/results/checks.txt`, `fem/results/channel/checks_*.txt`) | `fem/fem_checks.py`, `fem/fem_planestrain.py --check`, `fem/fem_friction_checks.py` | see `fem/README.md` | parts of up to about 10 min |

Run the commands from `loading_scenarios/` unless noted, with Python 3.13. The figures are written to `figures/main/`
(Fig. 10: `new_modes_prediction_NODE.png`; Fig. S14: `new_modes_prediction_AB.png`), `figures/sm/` (Fig. S13:
`invariants_energy.png`) and `figures/fem/` (Fig. S-F1: `fem_algorithm_sm.png`; Fig. 7C: `crown_A60.png`; Fig. S-F2:
`channel_friction_sm.png`); every figure script also writes a caption text file next to the PNG, and
`fig_main_newmodes.py --measure both` writes true-stress copies to `figures/true/`. With `--out`, a figure goes
elsewhere (a folder for the scripts of this folder, a PNG path for those in `fem/`). Of these figures, Figs. 7C, S-F1
and S-F2 are included; all three are drawn from the channel-die runs of `fem/crown_channel.py`, and Figs. 7C and S-F2
also need the channel-die tests of the crown disks, which are not yet public, so these two cannot be redrawn until
then. Figs. 10, S13 and S14 cannot be redrawn from this repository yet (see [Not included](#not-included)).

The figures read saved results, so they redraw in seconds. The results, which are not included because they contain
the tests or are derived from them, are made by:

| Results | Command | Run time |
|---|---|---|
| `results/newdata_predictions.npz`, `newdata_metrics.csv`, `newdata_tension_rate_bracket.csv` (and a run log, `newdata_summary.txt`) | `py -3.13 -B predict_newdata.py --workers 8` | about 30 s |
| `results/stress_surface.npz` | `py -3.13 -B stress_surface.py --workers 8 --no-figure` | about 70 s |
| `results/convexity.csv`, `convexity.txt` | `py -3.13 -B convexity_springs.py --workers 8 --no-figure` | about 65 s |

Without `--no-figure`, `stress_surface.py` and `convexity_springs.py` also draw an analysis figure into
`figures/analysis/` (not used by the paper), and `convexity_springs.py` then ends `convexity.txt` with a description of
the figure's panels.

## Files

| File | What |
|---|---|
| `ls_models.py` | The published viscoelastic model, A + B + C with Arruda-Boyce (AB) springs in branches B and C, in NumPy, along any diagonal deformation (uniaxial, plane strain, biaxial with a free face) on the engineering clock |
| `ls_node.py` | The same model with the NODE springs in branches B and C (branch A is the same); run as a script, it checks the model against the model certificate (see below) |
| `ls_newdata.py` | Reads the plane-strain and tension tests and the uniaxial compression training curves, with the conventions of the conversion to nominal stress and stretch |
| `predict_newdata.py` | Runs both models along every measured path, without retraining, and computes the metrics against the tests |
| `stress_surface.py` | The model's stress at the end of proportional loading over the states of deformation between uniaxial loading and plane strain, in compression and tension (row C of Fig. 10 and S14) |
| `convexity_springs.py` | Convexity, polyconvexity and strong ellipticity of the springs, the training range of I1e (Fig. S13), and the sign of a possible I2 term |
| `fig_main_newmodes.py` | Fig. 10 and Fig. S14: assembles the rows, the keys and the caption |
| `fig_main_rows2.py` | Rows A (plane strain) and B (tension, with insets) of Fig. 10 and S14 |
| `fig_surface_panels.py` | Row C of Fig. 10 and S14: the stress surface with the measured paths |
| `fig_sm_invariants_energy.py` | Fig. S13: the tests in the invariant plane and the free energy of the NODE springs |
| `paper_style.py`, `fig_newdata.py` | Shared figure conventions and helpers (`fig_newdata.py` can also draw preliminary figures that the paper does not use) |
| `results/` | `node_checks.txt`, the report of `ls_node.py` (checks 0-4, from public data only), is included; the six result files listed above and the other files there are not |
| `figures/` | Figs. 7C, S-F1 and S-F2 as used in the paper (`figures/fem/crown_A60.png`, `fem_algorithm_sm.png`, `channel_friction_sm.png`); Figs. 10, S13 and S14 are not included |
| `fem/` | The finite-element model with the trained material law, its checks, the channel-die runs of Fig. 7C and the coin example: see `fem/README.md` |
| `exploration/` | The code of the small-strain-weighted A95 variant drawn in the lower inset of Fig. 10B (NODE springs) and the code it imports; its run is not included: see `exploration/README.md` |

## Inputs from the rest of the repository

- `../visco/nn_flow/saved/eq_AB_Aseries.pkl` (branch A), `BB3_3branch_AB_legacyseq_Aseries__PonlyMasked6D.pkl` and
  `BB3_3branch_NODE_legacyseq_Aseries__PonlyMasked6D.pkl` (branches B and C): the published model, read through
  `ls_models.py` and `ls_node.py`.
- `../data_visco/training/UC_visco_ALL_AgVe_MULTI_physical_time.npz`: the uniaxial compression training curves.
- `../data_uniaxial/RawData/A60black.xlsx`: A60 Black, the composition held out of training (`ls_node.py`, check 3;
  the A60 compression range in `ENVELOPE` of `fem/fem_crown.py` was taken from it).
- `../visco/certificate/refs/nnflow_AB.json` and `nnflow_NODE.json`: the certified whole-curve metrics of the published
  model, which `predict_newdata.py` compares with its own.

Packages: numpy, scipy, matplotlib, pandas, openpyxl and Pillow; jax 0.11.2 and optax 0.2.8 (64-bit floats) for the
finite elements and the A95 variant. The figures use the fonts Arial (text) and Cambria (mathematics); with other fonts
matplotlib substitutes its own and the PNG files are not byte-identical to the published ones.

## Not included

- The plane-strain and tension tests of Shen and Boyce (2026), two workbooks in `data_raw/ShenBoyce_2026-11-23/`
  (received on 23 Nov 2026), are not yet public. The workbooks and every data or result file made from them are held
  back until the tests are public: the six result files of `predict_newdata.py`, `stress_surface.py` and
  `convexity_springs.py` (`results/`), Fig. 10, S13 and S14 (`figures/main/`, `figures/sm/`), the run of the A95
  variant of Fig. 10B and its comparison with the published model (`exploration/`), and the results of the part
  `activity` of the finite-element checks (`fem/results/parts/activity_*.json`). The code that makes them is included.
  `ls_newdata.py` reads the workbooks, so none of these files can be remade from this repository until then. A few
  summary values derived from these tests remain in public files, none of them a measured stress: the strain extents
  of the tests (the calibrated range in `fem/fem_crown.py`, repeated in the finite-element logs and the coin
  results), the largest model-internal ratios over the test paths in `fem/results/checks.txt`, and the model stresses
  at the tests' peak strains that `predict_newdata.py` keeps as a smoke-test reference.
- The channel-die tests of the printed crown disks (B. Shen, Dec 2026; `fem/experimental/`: the force records and
  videos), new tests of this paper, are not yet public. `fem/crown_channel_figure.py` (Fig. 7C),
  `fem/channel_sm_figure.py` (Fig. S-F2) and `fem/channel_friction_calibration.py` need them. Figs. 7C and S-F2 are
  included as used in the paper (`figures/fem/crown_A60.png`, `channel_friction_sm.png`), and so are the twelve
  channel-die finite-element runs (`fem/results/channel/`) and the output of the calibration
  (`fem/results/channel/friction_calibration.json`); the two figures and the calibration cannot be redone until the
  tests are public.
- The videos made from these results, and exploratory runs that the paper does not use.

## Known limitations

- `ls_node.py`, run as a script: its comparisons with the certificate need the reference solutions that
  `../visco/certificate` regenerates.
- The md5s of `ls_models.py`, `ls_node.py`, `fem/fem_core.py` and `fem/fem_checks.py` are recorded in the finite-element
  check parts (`fem/results/parts/`): editing any of these files marks every part as out of date in
  `fem_checks.py --report`.
