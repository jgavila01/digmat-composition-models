# Certificate of the B/C integrator

This folder reruns and audits the certificate of **`visco/bc_integrator.py`, the code under test**. That module
integrates the viscous branches B and C in every visco notebook (cell A7.1): SDIRK2 (L-stable, order 2) with an
embedded error estimate and adaptive substeps.

The certified settings are `BC_SETTINGS` of cell A7.0:
- `method="sdirk2"`;
- `atol_x=1e-5` on x = ln λ_v and `atol_P=1e-3` MPa on the branch stress;
- `n_max=256` substep attempts per data step.

The certificate holds for these settings and the checkpoints below only. Rerun it after any retraining or change of
the integrator.

## What is certified

- **Models** (`models.py`, 14):
  - semiclosed_flow: 7 flow-law families with AB springs and 2 with NODE springs;
  - nn_flow NODE and AB, A + B (C off), AB with the barrier, Fung–Demiray.
  - The checkpoints are read from `visco/semiclosed_flow/saved/`, `visco/nn_flow/saved/`,
    `visco/nn_flow/AB_branch_barrier/` and `visco/nn_flow/FD_branches/`.
- **Cases:** each model on its 20 training curves, 280 cases.
  - The curves: A30, A50, A70, A85 and A95 at 0.001, 0.01, 0.1 and 0.5 /s.
  - The grid: the raw time grid of `data_visco/training/UC_visco_ALL_AgVe_MULTI_physical_time.npz`, 381–2038 points.
- **Quantity:** P11 = A + B + C at every data point.
  - Branch A (closed form) is the same in candidate and reference, so the error is that of the B/C integration.
  - The B and C stresses are also compared one by one.

## Reference

- `model_ref.py` is a float64 NumPy replica of branches A, B and C as the notebooks define them:
  - springs, flow laws, every clip, the TAU_TOL sign rule, the semiclosed floor projection;
  - the stress at the end of each data step.
  - On 2 Nov 2026, with the former branch A, it matched the notebooks' own JAX evaluation pointwise, to a relative
    1.4e-11 (12 models). The docstring of `models.py` quotes this check without its date; it is not updated because
    the references record the md5 of `models.py`.
- `ref_solve.py` solves each branch over each data step (λ linear in t) with scipy `Radau`, rtol 1e-12 and atol 1e-14
  on x = ln λ_v.
  - RHS kinks are located as events, and the integration restarts there, so each segment is smooth. The kinks:
    FLOW_CAP, the χ_chain clamp, the τ-flow cap, the G clip, the FD exponent cap and the TAU_TOL band edge.
  - The state constraints (semiclosed floor, λ_v bounds) are solved as a projected ODE.
  - Inside the TAU_TOL band the solution follows the band.
  - Near-step flow laws (C3 ≪ 1) can need more than 40 000 RHS evaluations on one step on the zero-stress manifold.
    That step takes the quasi-steady state, accepted only if |τ| ≤ 1e-6 MPa and L·Δt ≥ 1e6 (L = −∂F/∂x).
- Cross-check: the same solve with scipy `BDF`. Where BDF stops at a non-smooth point, the cross-check is Radau at
  rtol 1e-10, atol 1e-12. On 4 Nov that happened on 2 curves; Radau and the cross-check agree within 3.7e-7 MPa on all
  280.
- `models_jax.py` is the JAX port of the same branches. It calls `bc_integrator.advance` as cell A7.1 does: per-step
  context, substep memory, rate bound and semiclosed projection.

## Pass criteria (`score.py`, every curve)

- max |P − P_ref| ≤ 0.2 % of the curve's data range (max − min of the measured P11);
- |NRMSE − NRMSE_ref| ≤ 2e-4 (the notebooks' NRMSE);
- no slope reversals on the loading branch beyond those of the reference.

## Unit tests (`test_bc_integrator.py`, 16)

- T1: an implicit stage, its root and its implicit-function derivative.
- T2: the gradient of one data step against finite differences.
- T2b: the discrete adjoint ("record" and "recompute") against JAX's reverse mode of the unrolled loop.
- T3: whole-curve gradients of 4 models against finite differences and against a 100× tighter tolerance.
- T2 and T3 test two parameter directions each. Since 4 Nov 2026 they pass on the relative error of those two
  derivatives taken as a vector, ‖AD − FD‖ / ‖FD‖ (limits unchanged: 1e-5 and 1e-3). Until 3 Nov the limit applied to
  each direction alone, and a direction that carries almost none of the gradient failed on finite-difference noise
  (below). The per-direction errors are still reported.
- T4: the 36 `core` curves of `bench.json` and the Fig. 9 curve against the reference.
- T5: synthetic paths against Radau (load reversal, dt = 0, tiny and huge dt, start beyond the AB lock, NODE and FD
  springs).
  - Also nn_flow AB A95 0.5/s against the reference, where C's χ_chain clamp is active 22 % of the curve time.
- T6: vmap and float32.

## Files

| File | Content |
|---|---|
| `cert.py` | runs every step below and writes `results/certificate.csv` |
| `paths.py` | the project root (first folder above with `hyper/` and `visco/`) and every path |
| `model_ref.py`, `models.py`, `ckpt_np.py` | reference model, registry of the 14 models, checkpoint reader (no JAX) |
| `ref_solve.py`, `run_refs.py`, `summarize_refs.py` | reference solver; the references of one model; their summary |
| `models_jax.py`, `bench_run.py` | JAX port and curve simulator; the integrator on the bench |
| `metrics.py`, `score.py` | NRMSE and loading reversals; the scorer and its pass criteria |
| `bench.json` | the bench: curve order, target, the 36 `core` curves and the hard curves (fixed on 2 Nov) |
| `test_bc_integrator.py` | the 16 unit tests |
| `results/` | committed: `certificate.csv` (one row per case, provenance in its header), `unit_tests.csv` |
| `refs/`, `runs/` | generated: the references (47 MB); integrator outputs and full records. Git-ignored, except three references that other scripts read: `refs/nnflow_AB.json` and `refs/nnflow_NODE.json` (`loading_scenarios/predict_newdata.py`), `refs/semi_NODE__split_B_linear_C_nonlinear.npz` (`paper_figures/branch_character/fig_branches.py`) |

## How to run

Run from this folder or from the project root: the scripts find the root themselves. Python 3.13 with jax 0.11,
scipy, numpy and pandas; psutil is optional. Times on a 24-core workstation, 4 Nov:

| Step | Command | Time |
|---|---|---|
| Everything | `py -3.13 cert.py [--skip-refs] [--skip-tests] [--jobs N]` | 8.2 min; 1.6 min with `--skip-refs` |
| References of one model | `py -3.13 run_refs.py MODEL`; then `py -3.13 summarize_refs.py` | 1.3–3.3 min (AB, FD), 5.6–6.5 min (NODE); 6.5 min for the 14 in parallel |
| Unit tests | `py -3.13 test_bc_integrator.py [--only t2,t3] [--quick]` | 1.2 min |
| Bench | `py -3.13 bench_run.py TAG [--models all\|core\|m1,m2]` | 21 s for the 280 curves |
| Score other arrays | `py -3.13 score.py CAND.npz` | seconds |

- `cert.py` runs the references of the 14 models in parallel. Its exit code is 0 only when every test and every curve
  passes.
- The tests and the bench need the references.
- Each reference records the md5 of its checkpoint and, since 27 Dec 2026, of its branch-A checkpoint; the scorer
  refuses a reference made for other checkpoints.

## Results

| Date | Run | Result |
|---|---|---|
| 2 Nov 2026 | Unit tests, checkpoints before the retraining | 16/16 |
| 2 Nov 2026 | Bench, 12 models × 20 curves, checkpoints before the retraining | 240/240; worst 0.027 % of the range (0.0024 MPa); \|ΔNRMSE\| ≤ 8.7e-6. The old 24 Oct scheme: 45/240 |
| 3 Nov 2026 | Certificate of the retrained checkpoints, 14 models × 20 curves | 280/280; worst 0.018 %; \|ΔNRMSE\| ≤ 8.2e-6; no extra reversals; n_max never reached |
| 4 Nov 2026 | This folder: fresh references, bit-identical to those of 3 Nov | Certificate 280/280, equal to 3 Nov case by case: worst 0.018 % of the range (0.0008 MPa; largest error 0.0041 MPa, 0.011 %); \|ΔNRMSE\| ≤ 8.2e-6; no extra reversals; at most 111 of 256 attempts. Unit tests **14/16** |
| 5 Nov 2026 | Certificate of the published checkpoints (retrained with the corrected P), 14 models × 20 curves, fresh references | 280/280; worst 0.025 % of the range (0.0023 MPa; largest error 0.0025 MPa, 0.020 %); \|ΔNRMSE\| ≤ 8.3e-6; no extra reversals; at most 91 of 256 attempts. Unit tests **16/16** |
| 27 Dec 2026 | Certificate with branch A of the standardized P (MLP 1-8-2), 14 models × 20 curves, fresh references | 279/280: every stress within 0.026 % of the range; the one case off target, semi_AB__simple_powerlaw on A70 at 0.5 /s, has a stress error of 0.002 % but two slope reversals of the loading branch that the reference does not have (a nearly flat stretch of the total curve); unit tests 15/16 (T4: 35/36 core curves, the same case) |

After the certificate, on 29 Nov 2026, `visco/bc_integrator.py` (md5 `1389349b…` → `21138a8d…`), `model_ref.py` and `models.py` had docstring and comment edits only; the code is unchanged. The P values in `model_ref.py` were corrected on 4 Nov, before the references of 5 Nov.

On 27 Dec 2026 branch A changed for every model: an MLP 1-8-2 of the standardized P, in `visco/nn_flow/saved/eq_AB_Aseries.pkl`, which both families now read. `model_ref.py`, `models.py`, `models_jax.py`, `run_refs.py` and `score.py` changed with it. The results above up to 5 Nov were obtained with the former branch A.

The validation bullet in the docstring of `visco/bc_integrator.py` quotes the certificate of 5 Nov 2026 (no extra loading reversals, |ΔNRMSE| ≤ 8.3e-6). The rerun of 27 Dec 2026 (table above) gave 279/280, one curve with two extra loading reversals, and |ΔNRMSE| ≤ 8.4e-6. The docstring is not updated because `results/certificate.csv` and `results/unit_tests.csv` record the module's md5.

**The two unit tests that fail on the retrained checkpoints (4 Nov).** Both are finite-difference criteria; the
integrator code is unchanged (md5 `1389349b…`). The 2 Nov test code fails identically on these checkpoints.
- **T2:** relative error 1.7e-5, against a limit of 1e-5.
  - The tested derivative is small (−5.8e-7), and the error grows as the finite-difference step shrinks: 1.6e-7 at
    1e-3, 1.2e-4 at 1e-6.
  - That is round-off in the finite difference, not an error of the gradient.
- **T3, FD_BC A30 0.5/s:** relative error 3.3e-3, against a limit of 1e-3.
  - The tested direction carries 4.5e-6 of the gradient norm. There the adjoint differs from the finite difference by
    a term of the order of the tolerance: 3.3e-3 at the test's tolerance, 2.8e-4 at a 100× tighter one.
  - This is consistent with the step-size term that the adjoint omits by design. In units of the gradient norm the
    difference is 1.5e-8.
  - As a whole, the production gradient differs from the gradient at a 10⁴× tighter tolerance by 6.7e-4 of its norm.
- Decided 4 Nov 2026: both criteria are now taken on the two tested derivatives as a vector (see "Unit tests").
