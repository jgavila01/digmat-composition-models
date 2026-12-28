# Composition-dependent constitutive models for digital materials

[![arXiv](https://img.shields.io/badge/arXiv-2609.04541-b31b1b.svg)](https://arxiv.org/abs/2609.04541)

Code, data and trained models for the paper
[*Data-Driven Discovery of Composition-Dependent Constitutive Models for Hyperelasticity and Viscoelasticity of
Digital Materials*](https://arxiv.org/abs/2609.04541) (García-Ávila, Shen, Rausch, Boyce and Buganza-Tepole, 2026;
arXiv:2609.04541v2). A revised version of the paper is under review; this repository holds the code, models and
results of the revised version.
The models describe PolyJet digital materials (Agilus/Vero blends). Their constitutive functions are neural ODEs
(NODEs) that also take a vector **z** describing the material, so a single model covers every material.
If you use this repository, please [cite the paper](#citation).

## The model at a glance

```mermaid
flowchart LR
    DEF["Stretch F"] --> INV["Invariants of C = FᵀF<br/>I₁, I₂, I₄"]
    ZV["Material vector z<br/>A, P, q1, q2"]
    INV --> NET["One NODE per invariant<br/>ψ′ᵢ = NODE(Iᵢ, z)"]
    ZV --> NET
    NET --> STR["Stress<br/>S = 2 Σ ψ′ᵢ ∂Iᵢ/∂C + p C⁻¹"]

    classDef box fill:#FFFFFF,stroke:#8C959F,color:#1F2328
    classDef mat fill:#E3EBF2,stroke:#355C7D,color:#1B2B3A
    classDef core fill:#355C7D,stroke:#355C7D,color:#FFFFFF
    class DEF,INV,STR box
    class ZV mat
    class NET core
```

## Repository

| Folder | Contents | Paper |
|---|---|---|
| `hyper/` | Equilibrium (hyperelastic) multi-material NODE: functions, training notebook, saved model, the closed-form models it is compared with, and the leave-one-material-out study | Figs. 3–5, S1, S2 |
| `visco/` | Viscoelastic models: equilibrium branch A plus rate-dependent branches B and C, with a neural-network flow (`nn_flow/`) or closed-form flow laws (`semiclosed_flow/`); the B/C time integrator (`bc_integrator.py`) and its certificate (`certificate/`) | Figs. 6, 7A–B, 8, 9, S3–S12, S-D1 |
| `data_uniaxial/` | Uniaxial compression tests (one workbook per material) and the equilibrium curves extracted from them | Data |
| `data_visco/` | The multi-rate load/unload curves of the A-series extracted from those workbooks, and the training files of the viscoelastic models | Data |
| `loading_scenarios/` | The code that runs the published viscoelastic model in plane-strain compression and uniaxial tension (its inputs and results are held back until the tests are public; see [Not included](#not-included)), and a finite-element code with the trained material law (`fem/`) | Figs. 7C, 10, S13, S14, S-F1, S-F2; the verification tests of Appendix F |
| `paper_figures/` | The code-made panels of the paper and the supplement (PDF) with their index `FIGURES.md`, the script of Figure 1 (`figure1/`), and Fig. S15 with its data (`branch_character/`) | Figs. 1, S15 and the notebook panels |
| `tools/` | Run the notebooks headless and follow long training jobs | |
| `docs/` | The figure of this README and the script that draws it | |

## Published model

These are the trained models of the paper, trained on 4–5 Nov 2026 with the corrected P values, except branch A of
the viscoelastic models, trained on 27 Dec 2026 (see
[Changes since the first release](#changes-since-the-first-release)); the five-seed leave-one-material-out study was
run on 29 Nov 2026. The notebooks and scripts load them, so no figure needs retraining.

| Model | Checkpoint | Trained by |
|---|---|---|
| Hyperelastic NODE | `hyper/multimatNODE_BoyceData_Josue/multimatNODE_model.pkl` | `multimatNODE_training.ipynb` (same folder) |
| Closed-form hyperelastic models (neo-Hookean, Fung, Arruda–Boyce) | `hyper/multimatNODE_BoyceData_Josue/Saved_Aseries/best_model_*.pkl` | same notebook |
| Leave-one-material-out study (one seed per fold, and five seeds per fold) | `hyper/multimatNODE_BoyceData_Josue/Saved_Aseries/LMO_5fold_Ponly_fair_Aseries/` | `LMO_Aseries_Ponly_fair_5fold_ready.ipynb`, `lmo_multiseed.py` |
| Branch A of the viscoelastic models (Arruda–Boyce, N<sub>A</sub> ≥ 1.6) | `visco/nn_flow/saved/eq_AB_Aseries.pkl` (also branch A of the closed-form flow laws) | `visco/nn_flow/nn_flow.ipynb`, cell A6 |
| A + B + C, neural-network flow, NODE springs | `visco/nn_flow/saved/BB3_3branch_NODE_legacyseq_Aseries__PonlyMasked6D.pkl` | `visco/nn_flow/nn_flow.ipynb` |
| A + B + C, neural-network flow, Arruda–Boyce springs | `visco/nn_flow/saved/BB3_3branch_AB_legacyseq_Aseries__PonlyMasked6D.pkl` | `visco/nn_flow/nn_flow.ipynb` |
| A + B (branch C off) | `visco/nn_flow/saved/BB2_EQplusB_AB_legacyseq_Aseries__PonlyMasked6D.pkl` | `visco/nn_flow/nn_flow_A_plus_B.ipynb` |
| Arruda–Boyce springs with the chain-stretch barrier | `visco/nn_flow/AB_branch_barrier/BRANCH_BARRIER_PARAMS.pkl` | `visco/nn_flow/AB_branch_barrier.ipynb` |
| Fung–Demiray springs | `visco/nn_flow/FD_branches/FD_BRANCH_PARAMS.pkl` | `visco/nn_flow/FD_branches.ipynb` |
| Closed-form flow laws: 7 families with Arruda–Boyce springs and 2 with NODE springs | `visco/semiclosed_flow/saved/BB3_3branch_*.pkl` | `visco/semiclosed_flow/semiclosed_flow.ipynb` |
| Learning-rate sweep (9 runs) | `visco/nn_flow/saved/gradient_dynamics_lr_sweep/` | `visco/nn_flow/nn_flow.ipynb` |

The same folders hold the training histories and, for the neural-network-flow models, the metrics on A60 Black, the
composition held out of training.

**Certificate.** The time integration of branches B and C (`visco/bc_integrator.py`, used by every viscoelastic
notebook) was certified on 5 Nov 2026 for the 14 viscoelastic checkpoints above: on all 280 training curves
its solution agreed with an independent high-accuracy solution (SciPy Radau, rtol 1e-12) within the accuracy target,
with a worst error of 0.025 % of the stress range, and the 16 unit tests passed. Rerun on 27 Dec 2026 with the new
branch A: 279 of 280 curves on target, every stress within 0.026 % of the range; the one case off target has two
extra slope reversals on its loading branch (stress error 0.002 %), and 15 of the 16 unit tests pass
(`visco/certificate/README.md`).
Later edits of `bc_integrator.py` changed only its docstring and comments. Details and the command to rerun it are in
`visco/certificate/README.md`.

## Changes since the first release

The first public version of this repository (4 Nov 2026) used earlier P values, so its data, models and numbers do not
match the paper. Since then:

- **P values.** P, the Agilus percentage of each composition and an input of **z**, is now 100 − φ<sub>V</sub>, with
  φ<sub>V</sub> the VeroWhite volume fraction of Shen and Boyce (2026, Table 1): A30 100, A50 91.7, A60 86.8, A70 81.9,
  A85 74.7 and A95 63.8. A50–A95 were 90.52, 80.81, 74.15 and 63.63; A60, held out of training, takes the midpoint of
  A50 and A70. The training files were rebuilt, and the converted files in `hyper/DataConverted/` carry the new values
  in their names.
- **Retraining.** Every model was retrained with these values on 4–5 Nov 2026, and the certificate was rerun on
  5 Nov 2026.
- **New.** `loading_scenarios/`, `paper_figures/`, the five-seed leave-one-material-out study of Fig. 5A–B
  (`lmo_multiseed.py`, `lmo_multiseed_aggregate.py`), the scripts of Fig. S-D1 A and D
  (`visco/nn_flow/fig_sd1_*.py`) and `requirements.txt`. The figures of the notebooks were restyled for the revised
  paper (Arial text, Cambria mathematics); the curves did not change.
- **Removed.** `visco/nn_flow/figs/`, working figures of the notebooks that the paper does not use.
- **Branch A (27 Dec 2026).** For every material, the two parameters of branch A of the viscoelastic models,
  μ<sub>A</sub> and N<sub>A</sub>, now come from an MLP 1-8-2 of the standardized P,
  P<sub>z</sub> = (P − 81.822)/12.6248, the input of branches B and C (before, from **z**). A60, held out of training,
  is evaluated at P = 86.8 in every branch (before, its branch A was the mean of the A50 and A70 energies). Branches
  B and C are unchanged (trained on 4–5 Nov 2026). The figures, the finite-element runs and Video S1 were
  regenerated.

## Installation

```text
py -3.13 -m pip install -r requirements.txt          (Windows)
python3.13 -m pip install -r requirements.txt        (Linux, macOS)
```

- Python 3.13; the code was run with Python 3.13.7 on Windows 11, with the package versions of `requirements.txt`.
  `visco/bc_integrator.py` uses JAX internals and is pinned to jax 0.11.
- Fonts: the figures use Arial (text) and Cambria (mathematics). Without them matplotlib substitutes other fonts: the
  figures still draw, but the PNG files are not byte-identical to the published ones.
- `tools/start_jobs.ps1` and `tools/queue_jobs.py` need Windows (PowerShell and WMI).
- The notebooks and scripts find the project folder by themselves; run them from inside the repository. Below,
  `python` stands for Python 3.13 (`py -3.13` on Windows).

## Reproducing the paper

Every processed data file and trained model is included, and so is every saved result except those behind Figs. 10,
S13 and S14 and the part `activity` of the finite-element checks; the tests that are not yet public (the plane-strain
and tension tests, and the channel-die tests of the crown disks) are not included either (see
[Not included](#not-included)). Every other figure redraws without retraining, except Figs. 7C and S-F2, which are
included as published but cannot be redrawn until the channel-die tests are public. To redo a step, keep this order.
Commands run from the project folder unless noted. The run times were measured on a 24-core workstation on 4–5 Nov
2026, with up to 16 training jobs running at once.

0. **Certificate references.** Three reference solutions are included in `visco/certificate/refs/`:
   `semi_NODE__split_B_linear_C_nonlinear.npz`, enough for `paper_figures/branch_character/fig_branches.py`, and
   `nnflow_AB.json` and `nnflow_NODE.json`, which `loading_scenarios/predict_newdata.py` reads (that script also needs
   the plane-strain and tension tests, which are not included).
   `python visco/certificate/cert.py` (about 8 min with 14 processes) regenerates all of them and reruns the
   certificate. `branch_timescales.py` and `character_all.py` (the data of Fig. S15) and the checks of
   `loading_scenarios/ls_node.py` need the full set.
1. **Data** (the processed files are included):
   - `data_uniaxial/extract_equilibrium_curves.ipynb`: the equilibrium curves of every material
     (`data_uniaxial/NewData/`);
   - `hyper/multimatNODE_BoyceData_Josue/convert_equilibrium_curves.ipynb`: those curves in the format of the
     hyperelastic training (`hyper/DataConverted/`);
   - `data_visco/Data/extract_mean_load_unload.ipynb`: the multi-rate curves of the A-series (`data_visco/Data/`) and
     `data_visco/training/UC_visco_ALL_AgVe_MULTI.npz`;
   - `data_visco/training/build_training_data.ipynb`: one file per curve (`data_visco/training/curves/`);
   - `python data_visco/training/make_physical_time_npz.py`: `UC_visco_ALL_AgVe_MULTI_physical_time.npz`, the
     training file of every viscoelastic notebook.
2. **Hyperelasticity** (`hyper/multimatNODE_BoyceData_Josue/`): `multimatNODE_training.ipynb` (about 15 min with
   training), then `LMO_Aseries_Ponly_fair_5fold_ready.ipynb` (about 20 min). The five seeds of Fig. 5A–B:
   `python lmo_multiseed.py --all --workers 8 --seeds 5` (125 folds, about 20 min with 8 workers), then
   `python lmo_multiseed_aggregate.py --figure`. With the published fold files present (in
   `Saved_Aseries/LMO_5fold_Ponly_fair_Aseries/multiseed/`), `lmo_multiseed.py` runs no fold but rewrites
   `POOL_FINISHED.json` and appends to `pool_log.txt` there; `--force` recomputes the folds in place, and `--out DIR`
   runs all 125 into a new folder DIR and leaves the published fold files untouched (`lmo_multiseed_aggregate.py`
   takes the same `--out DIR`). Headless alternative for the two notebooks:
   `python tools/run_nb.py runall:multimatNODE_training runall:LMO_Aseries_Ponly_fair_5fold_ready`.
3. **Viscoelasticity** with `tools/run_nb.py`, which runs the training cells of a notebook headless (jobs listed in
   its docstring):
   - `python tools/run_nb.py eq`: loads branch A (`visco/nn_flow/saved/eq_AB_Aseries.pkl`) in `nn_flow` and
     `semiclosed_flow` and stops if it is missing (under a minute); every other job reads it. Since 27 Dec 2026 the
     notebooks only read A (`EQ_READ_ONLY = True`). To retrain it, set `EQ_READ_ONLY = False` (cell A0.1) and
     `RETRAIN_EQ = True` (cell A6) in `nn_flow.ipynb`; the retraining keeps the published embeddings frozen, because
     the checkpoints of B and C check them.
   - The training jobs. `powershell -ExecutionPolicy Bypass -File tools\start_jobs.ps1` runs `eq` and then every
     training job, at most 16 at once; elsewhere, run them one by one with `python tools/run_nb.py JOB`. Neural-network
     flow with NODE springs about 12 h; with Arruda–Boyce springs 3.5 h, then A + B 0.4 h; the barrier 6 h;
     Fung–Demiray 2 h; closed-form flow laws 1.2–2.7 h each with Arruda–Boyce springs and 4–6 h with NODE springs; the
     learning-rate sweep, three jobs of about 12 h. Run together, the whole set took about 12.5 h. Training jobs resume
     from their last checkpoint, and a job whose schedule is complete only loads it.
   - The final runs, which execute each notebook from its saved models, write its panels into `paper_figures/` and
     replace the notebook with the executed copy: `python tools/run_nb.py runall:AB_branch_barrier runall:nn_flow
     runall:nn_flow_A_plus_B runall:FD_branches runall:barrier_function runall:semiclosed_flow` (a few minutes each,
     `semiclosed_flow` about 20 min; this order matters for the first three).
4. **Scripts** (each from its own folder; they only read the checkpoints and saved results):
   - Figure 1: `paper_figures/figure1/fig1_digital.py` (the A60 predictions of panel E: `a60_predictions.py`);
   - Fig. S15: `paper_figures/branch_character/` (`branch_timescales.py` about 100 s, `character_all.py`, then
     `fig_branches.py` about 6 s; README there);
   - Fig. S-D1 A and D: `visco/nn_flow/fig_sd1_A_schematic.py` and `fig_sd1_D_epochs_to_target.py`;
   - Figs. 7C, 10, S13, S14, S-F1, S-F2 and the verification tests that Appendix F of the Supplementary Material refers
     to (`loading_scenarios/fem/results/checks.txt`, `results/channel/checks_*.txt`): `loading_scenarios/` and
     `loading_scenarios/fem/` (READMEs there). Their code is included, but not all their inputs yet (see the table
     below): Figs. 10, S13 and S14 need the plane-strain and tension tests and the results made from them. The
     verification tests can be rerun except the part `activity` of `fem_checks.py`. Figs. 7C, S-F1 and S-F2 are drawn
     from the channel-die runs of the crown disks (`crown_channel.py`); Figs. 7C and S-F2 also need the channel-die
     tests, which are not yet public, and so does the friction calibration (`channel_friction_calibration.py`), whose
     result is included.

## Figures and tables

[`paper_figures/FIGURES.md`](paper_figures/FIGURES.md) gives, for every code-made panel, the notebook, the cell and
the variables that set its style. The notebooks write their panels into `paper_figures/` as PDF files (the PNG
previews written next to them are not part of the repository).

| Figure or table | Made by | Inputs not in this repository |
|---|---|---|
| Figure 1 | `paper_figures/figure1/fig1_digital.py` (crown-and-disk drawing of panel E: `crown_disk_image.py`) | |
| Figure 2, diagram of Figure 3A | schematics, not code | |
| Figs. 3, 4, 5D, S1, S2 | `hyper/multimatNODE_BoyceData_Josue/multimatNODE_training.ipynb` | |
| Fig. 5A–C | `hyper/multimatNODE_BoyceData_Josue/LMO_Aseries_Ponly_fair_5fold_ready.ipynb`; five seeds per fold in 5A–B: `lmo_multiseed.py`, `lmo_multiseed_aggregate.py` | |
| Figs. 6, 7A–B, S3, S5, S7, S8, S10, S-D1 B–C | `visco/nn_flow/nn_flow.ipynb` | |
| Fig. 7C | `loading_scenarios/fem/crown_channel_figure.py` (from the channel-die runs of `crown_channel.py`) | the channel-die tests of the crown disks |
| Figs. 8, S9 | `visco/nn_flow/nn_flow_A_plus_B.ipynb` | |
| Figs. 9, S11, S12 | `visco/semiclosed_flow/semiclosed_flow.ipynb` | |
| Fig. 10 and Fig. S14 | `loading_scenarios/fig_main_newmodes.py --model NODE` and `--model AB` (lower inset of Fig. 10B: `loading_scenarios/exploration/`) | the plane-strain and tension tests, and the results made from them (`loading_scenarios/results/`, the run of the A95 variant) |
| Fig. S4 | `visco/nn_flow/FD_branches.ipynb` | |
| Fig. S6 | `visco/nn_flow/barrier_function.ipynb` (A) and `AB_branch_barrier.ipynb` (B, C) | |
| Fig. S13 | `loading_scenarios/fig_sm_invariants_energy.py` | the plane-strain and tension tests, and the results made from them (`loading_scenarios/results/`) |
| Fig. S15 | `paper_figures/branch_character/fig_branches.py` (data: `branch_timescales.py`, `character_all.py`) | |
| Fig. S-D1 A, D | `visco/nn_flow/fig_sd1_A_schematic.py`, `visco/nn_flow/fig_sd1_D_epochs_to_target.py` | |
| Fig. S-F1 | `loading_scenarios/fem/fem_algorithm_figure.py` | |
| Fig. S-F2 | `loading_scenarios/fem/channel_sm_figure.py` (from the channel-die runs of `crown_channel.py` and `results/channel/friction_calibration.json`) | the channel-die tests of the crown disks |
| The verification tests that Appendix F refers to (`loading_scenarios/fem/results/checks.txt`, `results/channel/checks_*.txt`) | `loading_scenarios/fem/fem_checks.py`, `fem_planestrain.py --check`, `fem_friction_checks.py` | the plane-strain and tension tests, and the results made from them (part `activity` of `fem_checks.py`) |

The multi-panel layouts, which place these panels and add titles and panel letters, and the schematics are
manuscript sources and are not included. Figs. 7C, S-F1 and S-F2 are included as published, in
`loading_scenarios/figures/fem/`; Figs. 7C and S-F2 cannot be redrawn until the channel-die tests are public. Figs. 10,
S13 and S14, which show the plane-strain and tension tests, are held back with them.

## Not included

- The videos made from these results.
- The multi-panel layouts and the schematics (manuscript sources).
- The plane-strain compression and uniaxial tension tests of Shen and Boyce (2026), which are not yet public: their
  workbooks and every data or result file made from them, that is, the inputs and results of Figs. 10, S13 and S14
  (the model results in `loading_scenarios/results/`, and the run of the A95 variant drawn in Fig. 10B with its
  comparison to the published model), these three figures, and the results of the part `activity` of the
  finite-element checks. They are held back until the tests are public. The code that makes them is included, and so
  is `loading_scenarios/results/node_checks.txt`, the report of `ls_node.py`, which uses none of these tests. A few
  summary values derived from these tests remain in public files, none of them a measured stress: the strain extents
  of the tests (the calibrated range in `loading_scenarios/fem/fem_crown.py`, repeated in the finite-element logs and
  the coin results), the largest model-internal ratios over the test paths in
  `loading_scenarios/fem/results/checks.txt`, and the model stresses at the tests' peak strains that
  `loading_scenarios/predict_newdata.py` keeps as a smoke-test reference.
- The channel-die tests of the printed crown disks (B. Shen, Dec 2026; the force records and videos in
  `loading_scenarios/fem/experimental/`), which are not yet public. The scripts of Figs. 7C and S-F2 and of the
  friction calibration (`crown_channel_figure.py`, `channel_sm_figure.py` and `channel_friction_calibration.py` in
  `loading_scenarios/fem/`) need them. The twelve channel-die finite-element runs and the result of the calibration
  (`friction_calibration.json`), in `loading_scenarios/fem/results/channel/`, are included, and so are Figs. 7C and
  S-F2 as published, which cannot be redrawn until the tests are public.
- All but three of the certificate's reference solutions, and its intermediate outputs: `visco/certificate/cert.py`
  regenerates them.
- The PNG previews of the panels, and exploratory runs that the paper does not use.

## How the NODE model works

The code below is a small, self-contained version of the model in `hyper/`. Copy the blocks in order into a notebook
and run them (Python 3.10 or later, `pip install jax optax matplotlib`). The example trains on toy data and plots the
result in under a minute on a CPU. Section 7 says where each piece lives in the real code.

### 1. The idea

Write the strain energy of an incompressible material as a sum of functions of the invariants of
$`\mathbf C = \mathbf F^{\mathsf T}\mathbf F`$:

```math
\psi(\mathbf C) = \psi_1(I_1) + \psi_2(I_2) + \psi_4(I_4) + \dots
```

The stress needs only the derivatives $`\psi_i' = \partial\psi/\partial I_i`$:

```math
\mathbf S = 2\sum_i \psi_i'\,\frac{\partial I_i}{\partial \mathbf C} + p\,\mathbf C^{-1}
```

So we never write $`\psi`$: we learn each $`\psi_i'`$ directly, as a NODE that is positive and grows with its
invariant. Growing means $`\psi_i`$ is convex in $`I_i`$; positive means the material resists deformation. The NODE
construction follows Tac, Sahli Costabal and Buganza Tepole (2022), *Data-driven tissue mechanics with polyconvex
neural ordinary differential equations*, CMAME, [doi:10.1016/j.cma.2022.115248](https://doi.org/10.1016/j.cma.2022.115248).

### 2. A NODE in a few lines

```python
import jax
import jax.numpy as jnp
from jax import random

jax.config.update("jax_enable_x64", True)


def init_mlp(key, sizes):
    """Weights of a small network, e.g. sizes = (7, 32, 32, 1)."""
    keys = random.split(key, len(sizes) - 1)
    return [(random.normal(k, (m, n)) * jnp.sqrt(2.0 / m), jnp.zeros(n))
            for k, m, n in zip(keys, sizes[:-1], sizes[1:])]


def mlp(layers, x):
    for W, b in layers[:-1]:
        x = jnp.tanh(x @ W + b)
    W, b = layers[-1]
    return x @ W + b


def node(f_net, x, z, steps=40):
    """Integrate dy/ds = f(y, z) * y over s in [0, 1] from y(0) = x >= 0 (explicit Euler); return y(1)."""
    h = 1.0 / steps

    def step(y, _):
        f = mlp(f_net, jnp.concatenate([jnp.atleast_1d(y), z]))[0]
        return y + h * f * y, None

    y1, _ = jax.lax.scan(step, x, None, length=steps)
    return y1
```

- **Input:** the invariant shifted so that it is 0 at rest, for example $`x = I_1 - 3`$.
- **Grows with x:** two trajectories of a one-dimensional ODE cannot cross, so a larger start gives a larger end.
- **Never negative:** the right-hand side is $`f\,y`$, so $`y = 0`$ is a fixed point and a start $`x \ge 0`$ stays
  $`\ge 0`$.
- **Material:** z is appended to the input of $`f`$, so each material follows its own flow.

### 3. Invariants as inputs

| Invariant | Definition | ∂I/∂**C** | NODE input | Notes |
|---|---|---|---|---|
| I<sub>1</sub> | tr **C** | **I** | I<sub>1</sub> − 3 | isotropic; the one used in `hyper/` |
| I<sub>2</sub> | ½ [(tr **C**)² − tr **C**²] | I<sub>1</sub> **I** − **C** | I<sub>2</sub> − 3 | isotropic |
| I<sub>4</sub> | **a**<sub>0</sub> · **C** **a**<sub>0</sub> | **a**<sub>0</sub> ⊗ **a**<sub>0</sub> | max(I<sub>4</sub> − 1, 0) | fibres along **a**<sub>0</sub> (anisotropy) |

Every invariant adds the same kind of term to the stress, $`2\,\psi_i'\,\partial I_i/\partial\mathbf C`$. Choose
them in `INVARIANTS`:

```python
INVARIANTS = ("I1",)               # e.g. ("I1", "I2") or ("I1", "I2", "I4")
a0 = jnp.array([1.0, 0.0, 0.0])    # fibre direction for I4 (it can also be learned: [cos t, sin t, 0])


def stress_S(C, z, nets):
    """Second Piola-Kirchhoff stress, incompressible, with S33 = 0 (thin sample, free faces)."""
    I = jnp.eye(3)
    I1 = jnp.trace(C)
    I2 = 0.5 * (I1**2 - jnp.trace(C @ C))
    I4 = a0 @ C @ a0
    terms = {  # name: (NODE input, dI/dC, positive value at rest?)
        "I1": (jnp.maximum(I1 - 3.0, 0.0), I, True),
        "I2": (jnp.maximum(I2 - 3.0, 0.0), I1 * I - C, True),
        "I4": (jnp.maximum(I4 - 1.0, 0.0), jnp.outer(a0, a0), False),  # fibres: no stress in compression
    }
    S = jnp.zeros((3, 3))
    for name in INVARIANTS:
        x, dI_dC, at_rest = terms[name]
        dpsi = node(nets[name]["f"], x, z)  # psi_i' minus its value at rest
        if at_rest:
            dpsi = dpsi + jax.nn.softplus(mlp(nets[name]["E"], z)[0])  # value at rest, > 0
        S = S + 2.0 * dpsi * dI_dC
    p = -S[2, 2] * C[2, 2]  # pressure from S33 = 0 (no out-of-plane shear)
    return S + p * jnp.linalg.inv(C)


def P_biaxial(lam1, lam2, z, nets):
    """Nominal stresses (P11, P22) for F = diag(lam1, lam2, 1/(lam1 lam2)).
    Uniaxial test of an isotropic material: lam2 = lam1**-0.5 (then P22 = 0)."""
    F = jnp.diag(jnp.array([lam1, lam2, 1.0 / (lam1 * lam2)]))
    P = F @ stress_S(F.T @ F, z, nets)
    return P[0, 0], P[1, 1]
```

- **At rest** each $`\psi_i'`$ equals $`\mathrm{softplus}(E_i(\mathbf z))`$. The small network $`E`$ sets the initial
  stiffness of each material, and the NODE adds the stiffening.
- **What the data can identify:** along a uniaxial test of an isotropic material, $`I_1`$ and $`I_2`$ change
  together, so `hyper/` keeps $`I_1`$ only. To learn $`I_2`$ or $`I_4`$, fit biaxial tests (both outputs of
  `P_biaxial`) or shear.
- **More inputs follow the same pattern** (input and $`\partial I/\partial\mathbf C`$): a second fibre family,
  $`I_5 = \mathbf a_0\cdot\mathbf C^2\mathbf a_0`$, or mixed invariants such as $`J = \alpha I_1 + (1-\alpha) I_4`$.

### 4. The material vector z

```python
Q1 = ["AgBlack", "X"]          # family of the soft phase: Agilus black, or absent
Q2 = ["VeroWhite", "X"]        # family of the rigid phase: Vero white, or absent
EMB_DIM = 2                    # length of each family vector
Z_DIM = 2 + 2 * EMB_DIM        # z = [A/100, P/100, emb(q1), emb(q2)]


def build_z(A, P, q1, q2, emb):
    """A and P in physical units; q1 and q2 are family indices; emb holds the learned family vectors."""
    numbers = jnp.array([A / 100.0, P / 100.0])  # scaled to about 1
    return jnp.concatenate([numbers, emb["Q1"][q1], emb["Q2"][q2]])
```

- **Numbers** (the Shore A value, the soft-phase percentage P) go in directly, scaled to about 1.
- **Families go through embeddings**, like words in a language model: each family name has its own learned vector,
  trained together with the networks. Families that behave alike end up with nearby vectors.
- **You can add more to z** in the same way: other numbers (a temperature, a print orientation), other families, or a
  learned number for a property you do not know (the notebook learns the A of DM8530 and Vero White this way).

### 5. Training

Everything trainable (networks and family vectors) sits in one dictionary `theta`, and a single gradient updates all
of it.

```python
import optax


def init_model(key):
    k = random.split(key, 2 * len(INVARIANTS) + 2)
    nets = {name: {"f": init_mlp(k[2 * i], (1 + Z_DIM, 32, 32, 1)),  # f(y, z)
                   "E": init_mlp(k[2 * i + 1], (Z_DIM, 32, 1))}      # E(z)
            for i, name in enumerate(INVARIANTS)}
    emb = {"Q1": 0.05 * random.normal(k[-2], (len(Q1), EMB_DIM)),     # family vectors start small
           "Q2": 0.05 * random.normal(k[-1], (len(Q2), EMB_DIM))}
    return {"nets": nets, "emb": emb}


def predict_P11(theta, data):  # uniaxial tests
    def one(row):
        z = build_z(row["A"], row["P"], row["q1"], row["q2"], theta["emb"])
        return P_biaxial(row["lam"], row["lam"] ** -0.5, z, theta["nets"])[0]
    return jax.vmap(one)(data)


def loss_fn(theta, data):
    mse = jnp.mean((predict_P11(theta, data) - data["P11"]) ** 2)
    l2 = sum(jnp.sum(w**2) for w in jax.tree_util.tree_leaves(theta))
    return mse + 1e-6 * l2


# Toy data: uniaxial curves of five materials from a known law. Use the real CSV instead (section 7).
def toy_P11(lam, A):
    mu = 0.05 + 2.0 * (A / 100.0) ** 4  # MPa
    return mu * jnp.exp(0.3 * (lam**2 + 2 / lam - 3)) * (lam - lam**-2)


materials = [  # A, P, q1, q2    (q1: 0 AgBlack, 1 X; q2: 0 VeroWhite, 1 X)
    (30, 100.00, 0, 1),
    (50, 91.70, 0, 0),
    (70, 81.90, 0, 0),
    (85, 74.70, 0, 0),
    (95, 63.80, 0, 0),
]
lam = jnp.linspace(0.7, 1.5, 30)
rows = [dict(lam=l, A=A, P=P, q1=q1, q2=q2, P11=toy_P11(l, A)) for A, P, q1, q2 in materials for l in lam]
data = {key: jnp.array([r[key] for r in rows]) for key in rows[0]}

theta = init_model(random.PRNGKey(0))
opt = optax.adam(3e-3)
opt_state = opt.init(theta)


@jax.jit
def train_step(theta, opt_state, data):
    loss, grads = jax.value_and_grad(loss_fn)(theta, data)
    updates, opt_state = opt.update(grads, opt_state, theta)
    return optax.apply_updates(theta, updates), opt_state, loss


history = []
for step in range(3000):
    theta, opt_state, loss = train_step(theta, opt_state, data)
    history.append(float(loss))
    if step % 500 == 0:
        print(f"step {step:5d}   loss {history[-1]:.2e}")
```

Tips from the real model:

- Use 64-bit floats (`jax_enable_x64`) and scale every input to about 1.
- Check the sign convention: in compression ($`\lambda < 1`$) the data have $`P_{11} < 0`$.
- Look at the error of each material, not only the total: a mean squared error in MPa favours the stiff materials.
- To test whether z generalises, leave one material out of training and predict it.

### 6. Look at the result

```python
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#355C7D", "#4E7290", "#6A8CA8", "#88A6BE", "#A7BED1"]  # A30 ... A95, as in the preprint


def node_path(f_net, x, z, steps=40):
    """The flow of node(), returning y after every step."""
    h = 1.0 / steps

    def step(y, _):
        y = y + h * mlp(f_net, jnp.concatenate([jnp.atleast_1d(y), z]))[0] * y
        return y, y

    _, ys = jax.lax.scan(step, x, None, length=steps)
    return jnp.concatenate([jnp.atleast_1d(x), ys])


fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9, 2.8))

ax1.semilogy(history, color="black", lw=1.2)
ax1.set(xlabel="Training step", ylabel="Loss")

lam_fine = jnp.linspace(0.7, 1.5, 100)
y_label = float("-inf")
for (A, P, q1, q2), color in zip(materials, COLORS):
    z = build_z(A, P, q1, q2, theta["emb"])
    model = jax.vmap(lambda l: P_biaxial(l, l**-0.5, z, theta["nets"])[0])(lam_fine)
    ax2.plot(lam_fine, model, color=color, lw=1.8)
    ax2.plot(lam[::2], toy_P11(lam[::2], A), "o", ms=4, mfc=color, mec="white", mew=0.7)
    y_label = max(float(model[-1]), y_label + 0.3)  # keeps the labels apart
    ax2.text(1.53, y_label, f"A{A}", va="center")
ax2.set(xlabel=r"Stretch $\lambda$", ylabel=r"$P_{11}$ [MPa]", xlim=(0.68, 1.64))

s = jnp.linspace(0.0, 1.0, 41)
for (A, P, q1, q2), color in zip(materials, COLORS):
    if A in (30, 95):
        z = build_z(A, P, q1, q2, theta["emb"])
        for x in (0.15, 0.3, 0.45, 0.6):
            path = node_path(theta["nets"]["I1"]["f"], jnp.array(x), z)
            ax3.plot(s, path, color=color, lw=1.4)
        ax3.text(1.03, float(path[-1]), f"A{A}", va="center")
ax3.set(xlabel=r"NODE time $s$", ylabel=r"NODE state $y$", xlim=(0, 1.16))

for ax, letter in zip((ax1, ax2, ax3), "abc"):
    ax.set_title(f"({letter})", loc="left", fontweight="bold")
fig.tight_layout()
plt.show()
```

<p align="center"><img src="docs/figures/toy_example.png" alt="Training loss, fit of the five toy materials and NODE trajectories" width="100%"></p>

**(a)** The loss during training. **(b)** Model (lines) against the toy data (dots) for the five materials, one model
for all of them. **(c)** NODE trajectories $`y(s)`$ of A30 and A95 from four starting values $`x = I_1 - 3`$: the same
inputs follow a different flow for each material, and the trajectories of one material never cross. The figure is made by
`python docs/readme_figures.py`, which runs the code of this README.

### 7. Where each piece lives in this repository

| Piece | Where |
|---|---|
| Training data (uniaxial equilibrium curves, all materials) | `hyper/DataConverted/UC_EQ_ALL_AgVe_MULTI.csv`, described in `hyper/multimatNODE_BoyceData_Josue/README.md` |
| z vector: A, P, family embeddings, learned A of DM8530 and Vero White | `hyper/multimatNODE_BoyceData_Josue/multimatNODE_training.ipynb`, CELL 7 |
| NODE and stress (I<sub>1</sub> only) | same notebook, CELL 9; library version in `multimatNODE.py` |
| Loss and batches | same notebook, CELL 11 |
| Training (Adam, 4000 epochs; saves `multimatNODE_model.pkl`) | same notebook, CELL 12J |
| More invariants (I<sub>2</sub>, two fibre families, mixed invariants J<sub>1</sub>–J<sub>6</sub>), ICNN and CANN alternatives | `hyper/multimatNODE_BoyceData_Josue/NODE_ICNN_CANN_MF_fns_I1ext.py`, function `NODE_S` (written for an older JAX) |
| Leave-one-material-out test of z | `hyper/multimatNODE_BoyceData_Josue/LMO_Aseries_Ponly_fair_5fold_ready.ipynb` |
| Viscoelastic version: the only material input is the standardized P (P<sub>z</sub>); branch A takes it through the MLP 1-8-2 of Cell A4 (since 27 Dec 2026), branches B and C through `build_Zhat_visco_P_only` in Cell A7_core_ABNODE_UNIFIED, which also defines their springs (Arruda–Boyce or NODE) and their neural-network flow | `visco/nn_flow/nn_flow.ipynb` |

The notebooks find the project folder by themselves, so open them from inside the repository.

## Viscoelasticity

Three branches act in parallel and their stresses add. Branch A is the equilibrium response: an Arruda–Boyce spring
whose two parameters, μ<sub>A</sub> and N<sub>A</sub> ≥ 1.6, come from an MLP 1-8-2 fitted to the equilibrium curves;
since 27 Dec 2026 its input is the standardized P, as for B and C. Branches B and C are a spring in series with a
dashpot, which makes them rate dependent. Their springs are NODE springs or Arruda–Boyce springs; the paper compares
both.

```mermaid
flowchart LR
    LAM["Stretch λ"] --> TAU["Driving stress τ_eff"]
    TAU --> GD["Flow rate γ̇"]
    ZV["Material vector z"] --> GD
    GD --> LV["Internal variable λᵥ"]
    LV --> TAU

    classDef box fill:#FFFFFF,stroke:#8C959F,color:#1F2328
    classDef mat fill:#E3EBF2,stroke:#355C7D,color:#1B2B3A
    classDef core fill:#355C7D,stroke:#355C7D,color:#FFFFFF
    class LAM,TAU,LV box
    class ZV mat
    class GD core
```

- **Internal variable $`\lambda_v`$:** the stretch of the dashpot. The stretch splits as
  $`\lambda = \lambda_e\,\lambda_v`$; $`\lambda_v`$ starts at 1 and remembers the loading history.
- **Driving stress $`\tau_{\mathrm{eff}}`$:** how hard the spring pulls on the dashpot. In a uniaxial test
  $`\tau_{\mathrm{eff}} = \tfrac{\alpha}{\sqrt 3}\,\lvert \lambda_e^2 - \lambda_e^{-1} \rvert`$, with $`\alpha`$ the
  stiffness of the spring.
- **Flow rate $`\dot\gamma`$:** how fast the dashpot flows,
  $`\dot\gamma = \tau_{\mathrm{eff}}\,\phi_\theta(\tau_{\mathrm{eff}}, \lambda_v, \mathbf z)`$, where $`\phi_\theta \ge 0`$
  is a neural network. Because $`\phi_\theta \ge 0`$, the dissipation is never negative.
- **Update in time:** $`\dot\lambda_v = \sqrt{2/3}\;\dot\gamma\;\lambda_v\;\mathrm{sign}(\lambda_e^2 - \lambda_e^{-1})`$.
- **Material vector z:** in the viscoelastic model z is reduced to the standardized P,
  $`P_z = (P - 81.822)/12.6248`$ (its other entries are set to zero). The springs and the flow rate take it, and so does
  branch A (since 27 Dec 2026), so one model covers every material.

Where in the code: `visco/nn_flow/nn_flow.ipynb` (neural-network flow), `visco/semiclosed_flow/semiclosed_flow.ipynb`
(closed-form flow laws) and `visco/bc_integrator.py` (time integration of $`\lambda_v`$).

## Data credits

The uniaxial compression, plane-strain compression and uniaxial tension tests come from the companion study:

> B. Shen and M. C. Boyce. *Composition-dependent nonlinear viscoelastic–viscoplastic behavior and constitutive
> framework for digitally mixed polymers spanning the glass transition.* arXiv:2609.04399, 2026.
> https://doi.org/10.48550/arXiv.2609.04399

- The uniaxial compression tests in `data_uniaxial/` and `data_visco/` are included here.
- The plane-strain compression and uniaxial tension tests of Figs. 10, S13 and S14 are not yet public; the results and
  figures made from them are held back until they are.
- The VeroWhite volume fractions φ<sub>V</sub> behind the P values are those of Table 1 of that study (v2).

If you use the test data, please cite that study as well.

The channel-die tests of the printed crown disks (Fig. 7C, Appendix F; B. Shen, Dec 2026) are new tests of this paper
and are not yet public; the finite-element runs of these tests, the result of their friction calibration
(`loading_scenarios/fem/results/channel/friction_calibration.json`) and Figs. 7C and S-F2 are included.

## Citation

If you use this code or these data, please cite:

> J. García-Ávila, B. Shen, M. K. Rausch, M. C. Boyce and A. Buganza-Tepole. *Data-Driven Discovery of
> Composition-Dependent Constitutive Models for Hyperelasticity and Viscoelasticity of Digital Materials.*
> arXiv:2609.04541v2, 2026. https://arxiv.org/abs/2609.04541v2

A revised version is under review; this section will give the journal reference once it is published.

```bibtex
@misc{garciaavila2026digital,
  title         = {Data-Driven Discovery of Composition-Dependent Constitutive Models for Hyperelasticity and
                   Viscoelasticity of Digital Materials},
  author        = {Garc{\'i}a-{\'A}vila, Josu{\'e} and Shen, Beijun and Rausch, Manuel K. and Boyce, Mary C. and
                   Buganza-Tepole, Adri{\'a}n},
  year          = {2026},
  eprint        = {2609.04541},
  archivePrefix = {arXiv},
  note          = {Version 2},
  url           = {https://arxiv.org/abs/2609.04541v2}
}
```

The NODE construction builds on:

> V. Tac, F. Sahli Costabal and A. Buganza Tepole. *Data-driven tissue mechanics with polyconvex neural ordinary
> differential equations.* Computer Methods in Applied Mechanics and Engineering, 2022.
> https://doi.org/10.1016/j.cma.2022.115248

## Credits

| Author | Affiliation | Contribution |
|---|---|---|
| Josué García-Ávila | Mechanical Engineering, Columbia University | Conceptualization, methodology, investigation, formal analysis, data curation, software, validation, visualization, writing |
| Beijun Shen | Mechanical Engineering, Columbia University | Formal analysis, data curation, writing (review and editing) |
| Manuel K. Rausch | University of Texas at Austin | Methodology, funding acquisition, resources, writing (review and editing) |
| Mary C. Boyce | Mechanical Engineering, Columbia University | Methodology, supervision, resources, writing (review and editing) |
| Adrián Buganza-Tepole (corresponding author) | Mechanical Engineering, Columbia University | Conceptualization, methodology, supervision, funding acquisition, resources, writing (review and editing) |

ABT acknowledges support of ARO under awards W911NF-24-1-0244 and W911NF-26-1-A010. ABT and MKR also acknowledge
support from ONR under award N00014-251-2237.

## License

The code (`.py`, `.ipynb` and `.ps1` files) is released under the [MIT License](LICENSE). The data, trained models,
results, figures and documentation are released under [CC BY 4.0](LICENSE-DATA): reuse them freely, citing the paper.
Third-party trademarks and logos are not licensed. The Columbia University crown (the coin of Figs. 1E and 7C, `loading_scenarios/fem/geometry/columbia_crown_round.png` and the files made from it) is a trademark of Columbia University, used here with permission; it is not covered by the licenses of this repository.
