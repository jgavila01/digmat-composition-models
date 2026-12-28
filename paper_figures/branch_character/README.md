# Branch character of the nonequilibrium branches (SM Fig. S15)

SM Fig. S15 (`FigureS15.png` in this folder): flow laws of branches B and C and their character map, for the published model (neural-network flow law, NODE springs) and for semi-closed Option 2 (NODE springs). Checkpoints are only read; nothing is trained.

Run from this folder:

0. Certified references (`visco/certificate/refs/`). Three of them are in the repository: `nnflow_AB.json`, `nnflow_NODE.json` and `semi_NODE__split_B_linear_C_nonlinear.npz`. The last one is the only reference `fig_branches.py` reads, so step 3 runs as it is. Steps 1 and 2 also read reference arrays (`KEY.npz`) that are not in the repository; `py -3.13 visco/certificate/cert.py` (from the project root) makes all of them (about 8 min with 14 parallel jobs; see `visco/certificate/README.md`), and `py -3.13 visco/certificate/run_refs.py KEY` makes one (1-7 min). Step 1 needs `nnflow_NODE.npz` and `nnflow_AB.npz` (the repository holds only their `.json` summaries) and `semi_AB__split_B_linear_C_nonlinear.npz`; step 2 needs the `.npz` files of the seven `semi_AB__*` options of SM Table S2 and of `semi_NODE__B_taupow__C_statepow`.
1. `py -3.13 branch_timescales.py` (about 100 s with 6 worker processes): branch states, flow grids, test medians and character points of the published model and of Option 2 -> `branch_timescales*.csv/json/npz`. Options: `--workers N`, `--no-ab`, `--no-semi`, `--no-a60`, `--comps`, `--out DIR`.
2. `py -3.13 -B character_all.py` (a few seconds): character points of the published flow law and of the seven semi-closed options of SM Table S2 -> `character_all.csv`, `character_all_summary.csv`.
3. `py -3.13 -B fig_branches.py` (about 6 s): the figure -> `FigureS15.png` in this folder.

The outputs of steps 1 and 2 are stored in this folder, so step 3 alone redraws the figure. Each run of step 1 also writes a log, `branch_timescales_log.txt`, which is not part of the repository. Step 1 notes the certified references and the stored A60 errors (`A60_metrics_NODE.csv`) that are older than the branch-A checkpoint, i.e. made with a former branch A (in its output, and as `*_older_than_eq_ckpt` in the checks of `branch_timescales.json`). These notes compare file times, which in a fresh clone are checkout times, so ignore them unless you retrained branch A or regenerated those files yourself.

Inputs (all only read):
- the published checkpoints `visco/nn_flow/saved/BB3_3branch_NODE_legacyseq_Aseries__PonlyMasked6D.pkl` (branches B and C), `eq_AB_Aseries.pkl` (branch A) and, for the comparison with Arruda-Boyce springs, `BB3_3branch_AB_legacyseq_Aseries__PonlyMasked6D.pkl`; the stored A60 errors `visco/nn_flow/saved/A60_metrics_NODE.csv` (a check of the A60 cycle);
- the semi-closed checkpoints `visco/semiclosed_flow/saved/BB3_3branch_AB__*.pkl` and `BB3_3branch_NODE__*.pkl` (branches B and C; since 27 Dec 2026 their branch A is the published `eq_AB_Aseries.pkl` above);
- the certified references of step 0;
- the training data `data_visco/training/UC_visco_ALL_AgVe_MULTI_physical_time.npz` and the A60 tests `data_uniaxial/RawData/A60black.xlsx` (the deepest specimen per rate);
- the model code in `loading_scenarios` (`ls_models.py`, `ls_node.py`) and the certificate replica of the semi-closed models in `visco/certificate` (`model_ref.py`, `models.py`, `ckpt_np.py`, `paths.py`).

The figure uses the fonts Arial and Cambria; without them Matplotlib substitutes other fonts and the image differs slightly. The key patterns of `branch_timescales_plotdata.npz` (NumPy arrays only) are listed in the docstring of `branch_timescales.py`; `branch_timescales.json` holds the definitions, the column descriptions and the checks.
