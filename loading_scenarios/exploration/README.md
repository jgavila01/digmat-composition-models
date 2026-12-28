# Exploration: the small-strain-weighted A95 variant of Fig. 10B

Of the exploratory runs of the revision, the repository keeps only what the lower A95 inset of Fig. 10B needs: the
script that makes the run the inset draws, the modules that script imports, the run itself (evaluated on the plane-strain and
tension tests in `../data_raw/`) and its comparison with the published model. The other modules here were written for
per-material refits and a recalibration study that the paper does not use; only their code is included, not their
results.

## The variant (`2026-12-03_a95_win_node/`)

`ft_a95_win_node.py` recalibrates the published NODE model of A95 on its four uniaxial compression curves (0.5, 0.1,
0.01 and 0.001 /s) with a loss that weighs the small strains: the loading NRMSE^2 in the true-strain windows
[0.02, 0.1), [0.1, 0.4) and [0.4, peak], 1/3 each (rows below 0.02 excluded), plus the unloading NRMSE^2. Plane strain
and tension stay out of the training. 600 steps; the run of 3 Dec 2026 took 80 min (78 min of training, 2 min of
evaluation on the nine curves: the four compression curves, plane strain at two rates and tension at three
orientations).

The run of 3 Dec 2026 started from the published model of that date, whose branch A (mu_A and N_A from the material
vector z, through an MLP 6-32-32-2) was replaced on 27 Dec 2026 by an MLP 1-8-2 of the standardized P
(`../ls_models.py`). The refit frees mu_A and N_A, so the variant has its own branch A, but a rerun now starts from the
model of 27 Dec 2026 and does not reproduce the run bit for bit. The lower A95 inset of Fig. 10B
(`../fig_main_rows2.py`, `RECAL_JSON`) draws the run of 3 Dec 2026, and `compare_r0_win.txt` compares it with the
published model of that date.

The run and its comparison with the published model:

| File | What |
|---|---|
| `ft_multi_A95_C.json` | The run: settings, history, parameters, and the evaluation on the nine curves. `../fig_main_rows2.py` draws the inset from `extended_paths["tension\|0.01\|90"]` (NODE springs only); without this file the inset is not drawn |
| `ft_multi_A95_C.progress.txt` | The progress log of the run |
| `compare_r0_win.py`, `compare_r0_win.txt` | The published A95 model against the variant on the nine curves: loading and unloading NRMSE, and model/data at true strains 0.02, 0.05 and 0.10. `compare_r0_win.py` also needs R0_JSON, the evaluation of the published model of 3 Dec 2026 at step 0, which is not included; `compare_r0_win.txt` is kept as the record of that comparison, and rerunning the script overwrites it |

Run (from this folder; jax 0.11.2 and optax 0.2.8):

```
py -3.13 -B ft_a95_win_node.py [--steps 600] --out-dir DIR       # DIR other than this folder: the run of 3 Dec 2026 is here and the script does not overwrite it
py -3.13 -B ft_a95_win_node.py --steps 2 --no-eval --out-dir DIR   # a smoke test of the import chain (about 1 min)
```

The training needs only the compression curves. The evaluation on the nine curves, which writes the inset's paths,
also reads the plane-strain and tension tests (`../data_raw/`); `--no-eval` skips it.

## The modules it imports (code only)

| File | What |
|---|---|
| `2026-11-28_node_recal/ft_multi_node_pub.py` | The full refit (FT-M) of the published model with NODE springs: it imports the AB modules below unchanged, switches the springs of branches B and C to those of `../ls_node.py` in the running process, and asserts the md5 of every archived module (`ARCHIVED`) and of the published NODE checkpoint |
| `2026-11-25_ft_multimode/ft_multi_train.py` | FT-M: the full refit of one material on several loading modes (AB springs) |
| `2026-11-25_full_flexibility/ft/ft_model.py`, `ft_train.py` | The model in JAX (SDIRK2 with implicit-function gradients) and the training loop (objectives, optimizer) |
| `2026-11-25_full_flexibility/ft_inspect/inspect_common.py` | Evaluation helpers |
| `2026-11-25_definitive_test/refit_definitive.py`, `rule3/rule3_fix.py` | Data records, the windowed objective, and helpers |

The docstrings and comments of these modules, and the summary that `refit_definitive.py` writes, refer to design notes
and decision rules in an earlier, unpublished version of `loading_scenarios/README.md` and to helper scripts and
results (`ft_run.py`, `ft_multi_run.py`, `ft_identity.py`, `ft_inspect/analyze.py`, `node_jax.py`, `missing_physics/`);
none of these is part of this repository.

Keep the folder names: the import paths and the md5 table of `ft_multi_node_pub.py` use them.

## Changes of 4 Dec 2026

- `ft_model.py`, `inspect_common.py` and `refit_definitive.py` located `loading_scenarios` through an absolute path;
  they now compute it from their own location. Two comments of `rule3_fix.py` were reworded, and the comments of
  `ft_multi_node_pub.py` and `ft_a95_win_node.py` were rewritten. No computation changed. The md5s in `ARCHIVED` were
  updated to the edited files (the 25 Nov 2026 values are listed in the comment above the table). A 2-step smoke run
  reproduced the objective of the published run at steps 0 and 1 bit for bit (J = 0.380661 and 0.326863, with the
  former branch A).
- `ft_multi_node_pub.py` no longer relies on two settings that `../ls_models.py` no longer defines: it reads them with
  their published values as defaults, so it also runs on its own, and `ft_a95_win_node.py` no longer sets them.
- In `ft_multi_A95_C.json`, the file paths of `settings.provenance`, which the run wrote as absolute paths, are
  relative to the repository; the md5s recorded there are those of the run. `DIGMAT_V04_ROOT`, named in its settings,
  was an environment variable of the code of that date and is no longer used.

## Changes of 27 Dec 2026

- `rule3_fix.py` no longer quotes residuals of the model on the plane-strain tests (docstring and printed report), and
  its references to notes that are not included were reworded; the functions that the variant uses are unchanged.
  `ARCHIVED` holds its new md5 (the 4 Dec 2026 value is listed in the comment above the table).
