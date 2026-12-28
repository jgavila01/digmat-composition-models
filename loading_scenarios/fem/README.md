# Finite elements with the trained viscoelastic model (FE core)

A 2D incompressible JAX finite-element model whose material law is the paper's trained viscoelastic model (A + B + C:
B and C of 4 Nov 2026, branch A of 27 Dec 2026), with the AB springs or the NODE springs in B and C, and a composition
per element (24 Nov 2026): the
plane-stress core (`fem_core.py`) and a plane-strain element for parts held between two walls (`fem_planestrain.py`,
17 Dec 2026). An evaluation tool: nothing is trained, and no file outside this folder and `../figures/fem/` is
written. The finite-element example of the paper is the channel-die test of the printed crown disks (an A30 disk with
an A60, A70 or A95 crown, plane strain, with the friction of the channel walls; section "Channel-die tests of the
printed crown disks"): Fig. 7C, and Figs. S-F1 and S-F2 of the Supplementary Material (Appendix F, which describes
the verification tests in words and refers to this code; their results are `results/checks.txt` and
`results/channel/checks_*.txt`). The crown coin in plane stress with two load cycles, the example until 17 Dec
2026, is kept for the promotional video (`../videos/`, not included).

**Status: every check passes for both spring types** (`results/checks.txt`, summary at its end).

**The crown logo.** The coin is cut from the Columbia University crown logo (`geometry/columbia_crown_round.png`), a
trademark of Columbia University used here with permission; it is not covered by the licenses of this repository.
The coin runs (`results/crown_A60crown_AB_m20` and `crown_A60crown_NODE_m20`: `.npz`, `_force.csv`, `_log.txt`) are
included. The channel-die runs are included too (`results/channel/`: the 12 runs with their logs, the check reports
and `friction_calibration.json`), so `fem_algorithm_figure.py` redraws Fig. S-F1 in seconds. Fig. 7C, Fig. S-F2 and
the friction calibration (`crown_channel_figure.py`, `channel_sm_figure.py`, `channel_friction_calibration.py`) also
need the channel-die tests, which are not yet public; the PNG files of Figs. 7C, S-F1 and S-F2 are included as
published (`../figures/fem/`). The checks (`fem_checks.py`, the
verification tests of Appendix F) need the code, the published model and the training curves; their
part `activity` also runs the model along the plane-strain and tension tests, which are not yet public (see
`../README.md`). Its part files (`results/parts/activity_AB.json` and `activity_NODE.json`), which hold one row per
test path, are held back with the tests; `results/checks.txt` was written with them and keeps their summary (the
largest values over all paths), and without them `fem_checks.py --report` lists the part as missing.

| File | What |
|---|---|
| `fem_core.py` | Material parameters from the checkpoints (through `../ls_models.py` and `../ls_node.py`, read only), 2 x 2 tensor functions, springs and flow in JAX, the material point (local update, consistent tangent), Q1 elements, sparse assembly, Newton, time stepping, load programs, boundary conditions of the homogeneous tests |
| `fem_checks.py` | The checks (activity of the saturation and cap, patch tests, tangent, series patch, timing, A60 through the material update, time integrator: backward Euler against SDIRK2) and the report |
| `results/checks.txt` | The report: every check with its numbers, PASS/FAIL, summary (verification tests of Appendix F) |
| `results/parts/` | Raw results of each check part (JSON with the md5 of the code that wrote it, NPZ curves), except the part `activity` (see above). Since 25 Nov the md5 of `fem_checks.py` covers only its check code (above the figures banner) |
| `fem_crown.py` | The crown coin squeezed between two rigid frictionless platens in plane stress: the A60-crown case with two load cycles (section "Crown coin, A60 crown in an A30 disk: two load cycles"), the paper's example until 17 Dec 2026, kept for the promotional video; its geometry, mesh and contact are those of `crown_channel.py`. It also runs the one-cycle cases of a first design (`A95crown`, `A30crown`), which the paper does not use and whose runs are not included |
| `fem_lion.py` | Helper module of `fem_crown.py`, which imports `make_branch_fn`, `QI`, `gauss_F`, `principal_max`, `log_strain_max` and `viscous_log_max` from it. Written for a demonstration plate with a lion-logo inlay that the paper does not use; that logo and those runs are not included |
| `crown_figures.py` | Drawing helpers (style, colours, the disk and its crown) used by `crown_channel_figure.py` and `channel_sm_figure.py`; its own two figures need the first-design runs, which are not included |
| `fem_algorithm_figure.py` | `../figures/fem/fem_algorithm_sm.png`: the numerical implementation, Fig. S-F1 of the Supplementary Material (section "The numerical implementation in one figure"); reads saved results only |
| `fem_planestrain.py` | Plane-strain element for a part held between two walls (lam3 = 1): mean dilatation (Q1-P0) with a volumetric penalty, the material point of `fem_core.py` evaluated unchanged at the isochoric deformation, Newton on the mixed form; optional wall friction (Tresca with elastic slip); its checks (`--check`) |
| `crown_channel.py` | The channel-die tests of the printed crown disks (section "Channel-die tests of the printed crown disks"): the coin of `fem_crown.py` in plane strain, 10.5 mm deep, one load-unload cycle, optional wall friction. `--recal` and `--crown-k` are sensitivity options that the paper does not use: `--recal` reads `../results/recalibration.csv`, written by `../recalibrate_newdata.py` in a recalibration study with the former branch A (before 27 Dec 2026); neither file is included, and the variant names are those of that study (R1 is a refit on compression only; R2b and R3 are R3 and R4 of `../paper_style.py`) |
| `fem_friction_checks.py` | Checks of the wall friction (tangent against central differences, sticking and sliding; \|tau_w\| <= tau_s; dissipation of every step >= 0; a rigid translation gives 2 tau_s A) -> `results/channel/checks_friction.txt` (verification tests of Appendix F) |
| `channel_friction_figure.py` | The 3D render of the channel die (`render3d`, with the inch layout and arrow helpers) for panel C of Fig. 7, used by `crown_channel_figure.py` |
| `channel_friction_calibration.py` | f_p of each crown (measured) and tau_s from the A60 tests, used for the three crowns; p_w and the implied mu_eff (section "Channel-die tests") -> `results/channel/friction_calibration.json` |
| `channel_sm_figure.py` | `../figures/fem/channel_friction_sm.png` and its caption: Fig. S-F2, the force against platen displacement of the three crowns (tests, FE without and with friction) |
| `crown_channel_figure.py` | `../figures/fem/crown_A60.png` and its caption: panel C of the paper's Fig. 7 (geometry and mesh, sigma_1 and NODE - AB of the A60 crown, force against platen displacement of the three crowns: tests and FE with friction); `--force a60` draws the A60 crown alone |

`fem_checks.py --check-figures` also draws diagnostic figures into `results/check_figures/` (not written by default and
not included; the numbers are in `results/checks.txt`).

## Formulation

**Kinematics** (thin plate, plane stress, incompressible): F = [[F2, 0], [0, lam3]], lam3 = 1 / det F2;
b2 = F2 F2^T, b33 = lam3^2, I1 = tr b2 + b33.

**Branch A** (equilibrium Arruda-Boyce spring of `ls_models.BranchA`): sigma_A = alpha_A(I1) (b2 - b33 I), its own
sigma_33 = 0.

**Branches B and C** (the Maxwell branches of `ls_models.BranchBC`).
- Internal variable per Gauss point and branch: Cv^-1 (3 x 3 in block form: in-plane 2 x 2 and the 33 entry), I at rest.
- Elastic left Cauchy-Green be = F Cv^-1 F^T; logarithmic elastic strain E = 1/2 ln be (deviatoric).
- Spring: s = alpha(I1e) dev(be), I1e = tr be, tau = sqrt(s:s / 2). alpha of the AB spring (with the chain-stretch clamp
  of the trained code) or of the NODE spring (the 16 exponential steps of `ls_node.SpringNODE`, replicated exactly).
- Flow, the trained law in tensor form (zero viscous spin, coaxial with be): L_v be = -2 Dv be,
  Dv = gdot s / (sqrt 2 tau) = phi(tau, I1v) s / sqrt 2, gdot = tau phi, phi = softplus(clip(g([tau, I1v, 0, 0, Z]),
  -13.8, 6)), I1v = tr Cv = tr(be^-1 b). Written with phi, tau = 0 is a regular point. On a diagonal path this is
  exactly the ODE of `ls_models.simulate`, d ln lam_v / dt = gdot s / (sqrt 2 tau).

**Stress.** sigma2 = sigma_A + sigma_B + sigma_C (sigma_33 = 0). sigma_b = alpha(I1e) (be2 - be33 I) carries the trained
saturation in invariant form: T = V^-1/2 sigma_b V^-1/2 (V = b2^1/2; the eigenvalues of T are those of sigma_b V^-1,
i.e. (s_i - s_3) / lam_i in the coaxial case), T_sat = P_SCALE tanh(T / P_SCALE), sigma_b = V^1/2 T_sat V^1/2. First
Piola: P2 = sigma2 F2^-T (J = 1). On a diagonal state this is exactly the trained P11 and P22 (checked to 1.5e-12).

**Time integration of B and C within a load step** [t_n, t_n+1].
- F(t) is linear in t between F_n and F_n+1, like the reference's lam(t) between samples.
- The step is split into `n_sub` equal substeps (default 8). Each substep is a 2-stage, L-stable SDIRK2 (Alexander,
  gamma = 1 - 1/sqrt 2) whose two implicit stages are backward-Euler exponential-map updates:
  - a stage at configuration Fc over a duration hk from a starting state Cv0^-1: be_tr = Fc Cv0^-1 Fc^T,
    E_tr = dev(1/2 ln be_tr), solve E = E_tr - hk phi(tau(E), I1v(E)) s(E) / sqrt 2 (unknowns E11, E22, E12;
    E33 = -E11 - E22), then Cv^-1 = Fc^-1 exp(2E) Fc^-T;
  - stage 1 at F(t_a + gamma h) with hk = gamma h gives E1;
  - explicit part: E* = E_tr1 + ((1 - gamma)/gamma)(E1 - E_tr1), the stage-1 flow applied for (1 - gamma) h;
  - stage 2 at F(t_b) with hk = gamma h, from Cv*^-1 = F1^-1 exp(2E*) F1^-T, gives E2 and Cv_b^-1.
- Each stage solution is coaxial with its trial (s is an isotropic function of E), so this is the exponential map in the
  principal logarithmic elastic strains, with no eigenvector formed. On a diagonal path it is exactly SDIRK2 in
  x = ln lam_v.
- Local Newton: a FIXED number of iterations (6), started from the better of two guesses (the previous solution, the
  elastic trial), with a step cap of 0.25 in log strain. Its derivative is the implicit-function derivative
  (`jax.custom_jvp`, dE = -J^-1 dR), the exact consistent tangent of the converged update. The final local residual is
  reported at every Gauss point. At the chosen setting it is at most 1e-14 (checks (1)-(7) and the channel-die runs);
  away from it, it reaches 1.2e-13 in the integrator check (8), 9.6e-13 in the SDIRK2 rows of the time-step study and
  1.1e-3 in its backward-Euler rows, where six iterations do not converge on the longest steps, so the tangent there
  is not that of a converged update.
- `scheme="be"` is plain backward Euler (one exponential-map stage per substep), the formulation first planned. It is
  kept only for the time-step study (decision 1).

**Degenerate eigenvalues** (rest, in-plane equibiaxial states). exp, log and tanh of a symmetric 2 x 2 matrix are the
closed form f(M) = a I + b (M - m I), m = tr M / 2, with a and b entire functions of q = ((M11 - M22)/2)^2 + M12^2 and
their Taylor series below q = 1e-2. Equal eigenvalues are regular points of the functions and of all their derivatives.
The out-of-plane direction is a separate scalar (block structure), so lam2 = lam3 (in-plane uniaxial) is not a
degeneracy either.

**Elements.** Q1, 2 x 2 Gauss points; f_e = sum P2 : dN/dX detJ t0; K_e = sum B^T (dP2/dF2) B detJ t0 with dP2/dF2 by
`jax.jacfwd` through the whole load step (substeps and stages). Sparse assembly (scipy) and Newton on the free dofs
(tolerance 1e-10 of the reaction scale); a load step whose Newton fails is split in halves, at most 4 times. In plane
stress with lam3 = 1/det F2 there is no volumetric constraint in the plane, so full integration does not lock.
Units: mm and MPa; forces in N per mm of thickness (t0 = 1).

**Load programs.** `load_program(targets, rate, n_leg=...)` gives a piecewise-linear stretch program at
|d lam / dt| = rate (the engineering clock of `ls_models.clock`): n_leg steps per leg, preceded at t = 0 and at every
reversal by geometric steps from 1e-3 s growing by 1.25 up to the regular step (about 30 extra steps per reversal).

## Decisions and approximations (with the options considered)

1. **SDIRK2 substeps instead of plain backward Euler.** The plan named one backward-Euler (BE) exponential-map step
   per load step. On the patch paths BE stays above the tolerance at any affordable step. The error concentrates in two
   events:
   - the fast branch C swings from loading to unloading within about 0.1 s after a reversal;
   - the A95 branch C starts to flow abruptly ("yield onset") 1-3 s after it.

   Max error at 50 / 100 / 200 / 400 steps per leg (`results/checks.txt`):

   | | BE | SDIRK2, 8 substeps |
   |---|---|---|
   | Uniaxial tension A70, AB | 7.1e-3 / 7.0e-3 / 6.9e-3 / 6.9e-3 | 4.9e-6 / 4.9e-6 / 4.9e-6 / 4.8e-6 |
   | Uniaxial tension A95, AB | 3.3e-2 / 1.9e-2 / 1.1e-2 / 5.7e-3 | 1.4e-5 / 3.7e-6 / 9.3e-7 / 2.6e-7 |
   | Uniaxial tension A95, NODE | 5.5e-2 / 3.1e-2 / 1.8e-2 / 9.9e-3 | 3.8e-5 / 9.4e-6 / 2.4e-6 / 6.4e-7 |
   | Uniaxial compression A95 0.01 /s, NODE | 2.0e-2 / 3.7e-2 / 2.4e-2 / 1.5e-2 | 2.3e-5 / 6.2e-4 / 1.4e-4 / 3.1e-5 |

   The grading after reversals resolves the first event; the substeps resolve the second.
2. **Chosen setting: SDIRK2, 8 substeps, 100 load steps per leg, plus the grading.**
   - The hardest case is the yield onset of the A95 branch C in uniaxial compression at 0.01 /s. Its error is erratic in
     n and in the number of substeps m, because it depends on where the onset falls inside a step. At 100 steps per
     leg, m = 1 / 2 / 4 / 8 gives 1.1e-2 / 1.7e-4 / 2.3e-3 / 6.2e-4 (NODE) and 1.7e-2 / 5.8e-3 / 8.0e-4 / 3.7e-5 (AB).
   - With 8 substeps every patch test passes with a margin of at least 3. With 4 substeps that case fails (2.3e-3).
     4 substeps cost about half of 8; see the cost below.
3. **The tau cap of the trained code is dropped** (tau_f = min(tau, lam1 P_SCALE / sqrt 3)). It is a hard min that is never
   reached: tau / cap <= 0.18 (AB) and 0.23 (NODE) on the 20 training curves, <= 0.023 on the 15 test blocks and
   <= 0.09 on the patch paths (`results/checks.txt`, (0)). The FE monitors tau / cap_min at every Gauss point (with the
   smallest principal stretch, so conservatively).
4. **The tanh saturation is kept**, in the invariant form above. It is smooth and acts a little: up to 4.0e-3 (AB) and
   4.5e-3 (NODE) of the peak stress on the A95 training curve at 0.5 /s, <= 1.2e-4 on the test blocks, <= 2.4e-4 on
   the patch paths. Kept, the FE reproduces the trained code exactly on diagonal states. max |T| / P_SCALE is monitored.
5. **The lam_v bound of the training code** ([0.2, 1.5] on lam_v,1) **is not in the FE.** It is a numerical guard that
   never acted in training; the reference runs with it widened. On the patch paths it
   is not reached even as trained (0 hits).
6. **The AB chain-stretch clamp is kept** as trained (x = lam_chain / sqrt N <= 1 - 1e-4).
   - The AB spring C of A95 sits at x = 0.99934 at rest (N = 1.0013). It reaches the clamp on the A95 training curve at
     0.5 /s (x = 1.00046); on the patch paths the FE solution stays below (x <= 0.99980).
   - Its alpha is very steep there. On realistic paths the material point converges to 1e-15, but states with a large
     elastic strain in C (far from any path) make the local problem hard.
7. **Kinematics inside a load step: F linear in t.** In plane strain this is exactly the reference's path. In uniaxial
   stress the lateral stretch is linear in t inside the step instead of following lam^-1/2: an O(dt^2) path difference.
   At the step ends the FE's lateral stretch differs from lam^-1/2 by <= 2.2e-4 at the chosen setting
   (`results/checks.txt`, (3)) and by up to 7.3e-4 with 25 steps per leg (time-step study).
8. **Model assumptions inherited from `ls_models`**: isotropic, I1-only springs, J2 coaxial flow, zero viscous spin;
   plane stress (thin plate). None is new here.
9. **Reference code.** The element and solver layout follows an earlier strip finite-element code of ours for another
   material (not public). Its shape-function derivatives contract the transpose
   of inv(J0) (`"gaj,egji->egai"`), which is right only for its rectangular elements (J0 diagonal). Here it is `"gaj,egij->egai"`: with the transposed form the distorted
   patch test failed (|F - mean F| = 0.16 instead of 1e-15).

## Checks (`results/checks.txt`)

Reference: `ls_models.simulate` (Radau on every sample interval, rtol 1e-11, atol 1e-13) at the same samples, with AB or
NODE springs. Patch: 3 x 2 Q1 elements on 3 x 2 mm with two interior nodes moved. Tolerance of (1)-(3) and (5):
max |dP| / max |P| < 2e-3. Worst value over materials and rates:

| Check | AB springs | NODE springs |
|---|---|---|
| (1) Uniaxial tension (lateral edges free), 0.01 /s, to 1.5 / 1.4 / 1.25 (A30 / A70 / A95); time-step study | 4.9e-6 | 1.4e-5 |
| (2) Plane strain (u2 = 0 everywhere), to 0.6 at 0.01 and 0.001 /s | 2.7e-4 | 1.2e-4 |
| (3) Uniaxial compression to 0.5 at 0.01 and 0.001 /s; time-step study on A95 at 0.01 /s | 1.2e-4 | 6.2e-4 |
| (4) Tangent against central differences: material point (8 states, incl. rest and in-plane equibiaxial) / element | 4.1e-7 / 1.7e-9 | 2.3e-8 / 1.1e-8 |
| (5) Series patch A30 / A95 against an independent series solution: force / split of stretch | 1.4e-6 / 1.2e-8 | 1.6e-6 / 2.5e-8 |
| (6) Cost per Newton iteration, 2000 elements, 8 substeps (4 substeps) | 0.51 s (0.27 s) | 7.1 s (3.5 s) |
| (7) A60 Black (held out of training) through the FE material update: uniaxial compression to 0.5 at 0.01 /s | 8.5e-6 | 8.0e-5 |
| (8) Time integrator at one Gauss point: observed order, backward Euler / SDIRK2 (A30; A60) | 1.00 / 1.92; 1.00 / 1.84 | 1.00 / 1.94; 0.93 / 1.90 |

- Every patch test is exactly homogeneous (|F - mean F| <= 2e-11 over the Gauss points of the distorted patch). The
  global Newton takes at most 2 iterations per load step and converges quadratically (5.1e-1, 2.6e-2, 2.6e-4, 3.2e-8,
  1.4e-14 N/mm on a 5 % step from rest).
- The JAX ports equal the NumPy originals: springs and flow to <= 4e-15; the stress at dt = 0 on diagonal states to
  <= 1.5e-12 (P11 and P22, with the saturation). Objectivity, P2(Q F) = Q P2(F), holds to <= 1.4e-12.
- (4) takes each internal state from driving the material point from rest along a path: rest, in-plane equibiaxial
  stretch and compression (equal in-plane eigenvalues), uniaxial tension and compression, and two non-proportional
  paths (stretch, shear and rotation; then the shear reversed). At rest the flow term phi(tau) s has a |s| s part
  (phi depends on the norm tau): it is differentiable, but central differences converge only linearly in h there. The
  4.1e-7 is that case after a Richardson step; at the other states the plain differences agree to <= 1.1e-8.
- (5) uses plane strain because it is the only boundary condition under which two materials in series are each exactly
  homogeneous with Q1 elements (with free lateral edges the shared interface nodes force an equal lateral contraction).
  The independent reference integrates each bar with Radau and finds the equal-force split at every sample by root
  finding. Both elements carry the same force to 1e-10 of the peak.

## How to run

```
cd "loading_scenarios/fem"
py -3.13 -B fem_checks.py --part ut --spring AB     # parts: activity ut ps uc tangent series timing a60 integrator; --spring AB|NODE
py -3.13 -B fem_checks.py --part timing --spring AB --n-sub 4   # timing with 4 substeps (8 without --n-sub); also --spring NODE
py -3.13 -B fem_checks.py --report                  # results/checks.txt; exit code 0 if all pass (add --check-figures for the figures, in results/check_figures)
```
The parts are independent and can run in parallel: every part for both spring types, and `timing` also with 4
substeps (20 parts in all). The longest is the NODE uniaxial-tension study (about 10 min). Run `timing` alone, because
other jobs distort it. `--report` rewrites `results/checks.txt`: without the held-back parts `activity_*.json`, its
section (0) then reads "missing" (restore the published file with `git checkout -- results/checks.txt`).

```python
import numpy as np, fem_core as FC
tab = FC.MaterialTable("NODE", ["A30 Black", "A95 Grey"])  # or "AB"; any of the six A-series materials (A60 Black included)
X, conn = FC.rect_mesh(40, 20, 40.0, 20.0)                 # mm
mat = np.zeros(len(conn), int)                             # index into tab.materials, one per element
fe = FC.PlaneStressFE(X, conn, mat, tab)                   # n_sub=8, scheme="sdirk2" by default
lam, t, ends = FC.load_program([1.0, 1.3, 1.0], 0.01, n_leg=100)
fixed, vals, rdofs, H = FC.bc_uniaxial(X, lam)             # or your own fixed dofs and their values per step
out = fe.run(t, fixed, vals, reactions={"right": rdofs}, save_at=tuple(range(len(t))))
P11 = out["right"] / H                                     # nominal stress [MPa]
k = int(ends[1])                                           # Gauss-point fields of step k (F2, P2, Cauchy, state, monitors):
F, P, sigma, state, info = fe.gauss_fields(out["saved"][k]["U"], out["saved"][k - 1]["U"],
                                           out["saved"][k - 1]["state"], t[k] - t[k - 1])
```
- Monitors per step in `out`: `res_B`, `res_C` (local residuals), `err_B`, `err_C` (SDIRK2 error indicator), `x_B`,
  `x_C` (AB: chain stretch over the locking stretch; NODE: I1e - 3), `tau_over_cap`, `T_over_PS`, `newton`, `cuts`.
- A `Kernel` (the jitted element routines for one MaterialTable and one setting) can be shared by several meshes. Each
  new mesh size or setting compiles once (5-15 s).
- Cost scales with the substeps: on 2000 elements one Newton iteration costs 0.51 s (AB) and 7.1 s (NODE) with 8
  substeps, 0.27 s and 3.5 s with 4 (`results/checks.txt`, part 6), and a load step takes 2-5 iterations. 4 substeps
  are a defensible speed-up for a demonstration, at the accuracy of decision 2 (up to 2.3e-3 at the A95 yield onset).
- Use `load_program` (grading after reversals) with about 100 steps per leg. After a run, check `res_B` and `res_C`,
  `cuts`, `tau_over_cap` (< 1) and, for AB, `x_C` (the clamp). Stress concentrations (inlay corners, contact edges) see
  larger strain increments than the patch tests: if a load step needs cuts, refine the load steps rather than the
  substeps.

## Crown coin, A60 crown in an A30 disk: two load cycles (the former example, kept for the promotional video)

The finite-element example of the paper until 17 Dec 2026, then replaced by the channel-die tests of the printed crown
disks (next section); its runs are kept for the promotional video (`../videos/`). It combines the composition held
out of training (A60 Black, Fig. 7 of the paper) with a soft composition in one printed part, under a load history
with unloading, recovery and reloading.

**Material.** A60 Black is the composition held out of training in the paper's Fig. 7: P = 86.8 (phi_V = 13.2 %),
evaluated like any composition, every branch at P = 86.8 (27 Dec 2026: branch A takes the standardized P through an
MLP 1-8-2, as B and C; the energy mixture of A50 and A70 used before was removed). Both spring variants are
available: AB springs (the paper's AB model without the barrier parameters) and NODE springs. The model objects are
those of `../ls_models.py` and `../ls_node.py` (`Model('A60 Black')`, `ModelNODE('A60 Black')`; the notebook's A60
metrics are checked there, check 3).

**Coin and mapping `A60crown`.** The Columbia crown (white in the logo) is A60, the stiff phase; the disk (blue) is A30,
the soft phase. Coin of 40 mm diameter and 2 mm thickness, plane stress, half model with mirror symmetry, body-fitted
O-grid of 2400 Q1 elements (mesh m20; 600 elements in the coarse mesh m10), rigid frictionless platens (Signorini
contact by a primal active set), SDIRK2 with 8 substeps per load step (details in the docstring of `fem_crown.py`).

**Load program.** Two load-unload cycles at a diametral strain rate of 0.01 /s, to 6 % and then 12 %, each unloaded to
zero force (lift-off of the top platen) and followed by 60 s at zero force. In detail: regular steps of 0.0025 in the
diametral strain eps_d = g / D (0.25 s), graded from 1e-3 s by a factor 1.25 after each start of contact and each
reversal; the step in which the top platen loses the coin is cut back by bisection (6 halvings) to the last state with
contact; the recovery steps grow from 1e-3 s by 1.25 up to 2 s. For the second cycle the platen starts again from its
initial position (g = 0) and comes down at the same rate while the coin keeps recovering; the step in which it meets
the coin is cut back by bisection, and the loading leg starts there with graded steps. Frames every 0.5 s while the
platen moves and every second recovery step; the peak, lift-off and end of each cycle also store the Gauss-point fields.

**Calibrated range.** The range check (largest equivalent log strain of every Gauss point against the range of the
data, interpolated in the mode of deformation; `ENVELOPE` in `fem_crown.py`) needs the range of A60: compression to a true strain of
1.123 (the deepest of its eight test curves, lambda 0.325); A60 was not tested in plane strain or tension, so those take
the values of A70 (0.48 and 0.38), the nearest composition tested in both and the smaller range of the two neighbours
with such data.

**Runs** (redone on 27 Dec 2026 with the branch A above; `results/crown_A60crown_<spring>_m20.npz`, `_force.csv`,
`_log.txt`; forces for the whole coin):

| | AB springs | NODE springs |
|---|---|---|
| Peak force, cycle 1 (eps_d 0.06) / cycle 2 (0.12) | 1.683 N / 3.729 N | 1.586 N / 3.536 N |
| Contact half-width at the second peak | 6.79 mm | 6.79 mm |
| Lift-off (zero force) at eps_d, cycle 1 / cycle 2 | 0.0194 / 0.0312 | 0.0194 / 0.0261 |
| Diametral strain at the end of each 60-s recovery | 2.2e-6 / 4.0e-6 (full recovery) | 1.4e-7 / 2.4e-7 (full recovery) |
| Dissipated energy, whole test | 5.35 mJ (B 60 %, C 40 %; 81 % in the A30 disk) | 4.90 mJ (B 60 %, C 40 %; 84 % in the A30 disk) |
| Energy balance W_ext = Psi + D | within 4.4e-3 of the work (2.8e-3 at the end) | within 4.6e-3 of the work (2.7e-3 at the end) |
| Largest eps_eq / calibrated range (A30, A60) | 0.23, 0.13 (at the second peak) | 0.23, 0.13 (at the second peak) |
| Steps, element evaluations, Newton order | 331, 1109, 1.96 | 333, 1131, 1.87 |
| Wall time (24 cores, below-normal priority) | 11.6 min | 138.6 min (other runs in parallel) |

With AB springs the platen force falls quickly at the start of each unloading, the coin leaves the top platen at 32 %
(cycle 1) and 26 % (cycle 2) of the peak diametral strain and recovers its shape within each 60-s hold, so the second
loading retraces the first (from 0.1 mm to 2 mm of platen displacement the forces of the two loadings differ by less
than 0.1 %). NODE springs give peak forces 5-6 % lower, the same lift-off in cycle 1, a later lift-off in cycle 2 (at
22 % of the peak diametral strain) and the same full recovery.

**Two notes on the run logs.**
- The logs record the md5 of the code that made the runs. `../ls_models.py` and `fem_lion.py` are unchanged since.
  `fem_crown.py`, `fem_core.py` and `../ls_node.py` were edited after the runs in docstrings, comments and printed text
  only, and `../ls_node.py` also lost its biaxial check (check 5, not used by the runs), so their md5s no longer match
  the logs.
- The logs give the crown as 503 elements, 21.0 % of the elements. The crown covers 19.5 % of the coin's area
  (Appendix F of the Supplementary Material).

**Checks.** (7) A60 through the FE material update, `fem_checks.py --part a60`: homogeneous uniaxial compression to
lam 0.5 at 0.01 /s on the distorted patch, in the table of the coin (A30 + A60), against `ls_models.simulate` on the
same model: max |dP| / max |P| = 8.5e-6 (AB) and 8.0e-5 (NODE), tolerance 2e-3; A30 in that table equals A30 in a table
of trained materials only bit for bit. (8) Time integrator, `fem_checks.py --part integrator`: one Gauss point driven
along the coin's program in uniaxial compression (load-unload to lam 0.85, 60 s at rest, load-unload to lam 0.7, 60 s
at rest; uniform steps h from 0.5 s to 1/128 s, one substep per step) against the Radau reference: backward Euler
converges at order 1.00 (A30) and 0.93-1.00 (A60), SDIRK2 at order 1.84-1.94 over the four smallest steps (the ratios
of successive errors approach 4). At the substep of the runs (0.25 s / 8 = 0.03125 s) the error is 1.1e-6 (A30) and
3.5e-5 (A60) with SDIRK2 against 3.5e-4 and 2.8e-3 with backward Euler (NODE springs; AB: 1.3e-6 and 3.6e-6 against
3.2e-4 and 1.7e-4). Steps longer than about 0.1 s lie outside the asymptotic range of both schemes. The global Newton
converges quadratically with either scheme, since the tangent is the derivative of the discrete update in both (one
load step on the patch, NODE springs: 4.1e-2, 2.9e-4, 1.5e-8, 1.3e-15 N/mm with SDIRK2; 3.9e-2, 2.6e-4, 1.1e-8,
1.9e-15 N/mm with backward Euler). Smoke test before the first runs (with the earlier branch A): the AB run on the
coarse mesh m10 (4.5 min): peak forces 1.703 N and 3.750 N, lift-off at eps_d 0.0193 and 0.0308, largest eps_eq /
calibrated range 0.24 (A30) and 0.14 (A60).

**Figure.** The former Fig. 7C of this example (`crown_A60_figure.py`) was removed on 18 Dec 2026 with the change of
example; `../figures/fem/crown_A60.png` is now drawn by `crown_channel_figure.py` (next section).

**How to run** (from `loading_scenarios/fem`):
```
py -3.13 -B fem_crown.py --mapping A60crown --spring AB --mesh m10     # smoke test, about 5 min
py -3.13 -B fem_crown.py --mapping A60crown --spring AB                # about 12 min
py -3.13 -B fem_crown.py --mapping A60crown --spring NODE              # about 2 h (138.6 min above)
py -3.13 -B fem_checks.py --part a60 --spring AB                       # checks (7) and (8); also --spring NODE
py -3.13 -B fem_checks.py --part integrator --spring AB
```


## Channel-die tests of the printed crown disks (plane strain, wall friction)

**Tests** (not yet public, `experimental/`): disks of 40 mm diameter and 10.5 mm thickness, an A30 Black matrix with
the crown in A60 Black, A70 Black or A95 Grey through the thickness, compressed across the vertical diameter between
flat platens inside a channel whose walls hold the two faces (plane strain): the top platen moves 4.8 mm (diametral
strain 0.12) at 0.4 mm/s (0.01 /s) and back; two tests per crown, with videos.

**Plane strain** (`fem_planestrain.py`). With lam3 = 1 the incompressibility acts in the plane (det F2 = 1) and Q1
displacement elements lock, so the element is the mean-dilatation (Q1-P0) element of Simo, Taylor and Pister (1985)
with a volumetric penalty: the isochoric part Fb2 = J^-1/3 F2 is exactly the plane-stress kinematics of `fem_core.py`
evaluated at Fb2, so the validated material point is used unchanged; its 3D deviatoric stress plus the element
pressure p_e = kappa (theta_e - 1) give the stress (sigma_33 is the wall pressure). kappa = 1e4 x the largest
instantaneous small-strain modulus / 3 of the table. Newton runs on the mixed form (the element pressures as condensed
unknowns, started at the converged pressures): with the penalty pressure in the geometric term the first iterates of a
step near the contact go far off and can invert elements. Tolerance 1e-8 of the reaction (the penalty raises the
round-off floor). Checks (`results/channel/checks_planestrain_AB.txt` and `_NODE.txt`): homogeneous plane strain on the
distorted patch against `ls_models.simulate` (mode plane_strain, whose free face is the free in-plane edge here), A30,
A60, A70 and A95: P11 within 1.9e-4 (AB) and 6.7e-4 (NODE) and sigma_33 within 5.3e-4 and 7.8e-4 of the reference
(penalty factor 1e4), patch homogeneous to 5e-14, element tangent against central differences 2.9e-10 (AB) and
3.0e-10 (NODE).

**Friction** (two sources with different roles, one number each; notation tau_w, tau_s, b_w so as not to clash with
the Kirchhoff stress and the Cauchy-Green tensor of the paper).
- Disk-wall friction acts on the disk, so it is part of the FE model. The two faces slide on the walls: Tresca friction
  with elastic slip. At every Gauss point an anchor (two extra state columns) and the trial shear k (u - anchor),
  k = tau_s / u_e (u_e = 0.01 mm); a face sticks while the shear is below the sliding stress tau_s and slides at tau_s
  otherwise (a return map, rate independent). The wall shear tau_w of the two faces enters the plane-strain model as the
  in-plane body force b_w = 2 tau_w / t (t the depth, 10.5 mm), opposing the slip; |b_w| = 2 tau_s / t where the faces
  slide. A velocity-regularized law was tried first and failed at the load reversal (the switch width v_eps dt is tiny
  in the short steps after the reversal); a Coulomb law with the plane-strain wall pressure gave A95 2.5 times the
  friction of A70, while the tests show similar friction in the three disks. Checks (`fem_friction_checks.py` ->
  `results/channel/checks_friction.txt`): tangent against central differences 4.6e-12 (all points sticking) and
  7.0e-11 (all sliding); |tau_w| / tau_s <= 1 + 1e-15 over a random history, whose every step dissipates a
  non-negative energy (to round-off); a rigid translation gives the force 2 tau_s A exactly.
- Platen-wall friction acts on the platen only, so it is not in the FE model: a constant force f_p opposing the
  platen motion, added to the FE force, F = F_FE + f_p sign(v_p).
- Calibration (`channel_friction_calibration.py` -> `results/channel/friction_calibration.json`; the script needs the
  tests, and its output is included; since 21 Dec 2026 one tau_s for the three crowns): f_p = minus the force plateau
  of the unloading leg after lift-off (median for 0.3 < delta < 1.0 mm, mean of the two tests), measured on each
  crown: 5.81 / 2.15 / 5.83 N (A60 / A70 / A95).
  tau_s, the effective friction stress, from ONE experiment, the A60 tests: at delta = 4 mm the loop width of the tests
  exceeds that of the frictionless FE (AB springs) by 2 f (f = 10.96 N); f - f_p is the disk-wall friction at the
  platen; the power balance on each leg, F_w v_p = integral of 2 tau_s |v| dA, gives F_w = 2 tau_s A with A = integral
  of |v| / v_p dA (frictionless FE velocity at 4 mm; about half the disk area), so f - f_p = tau_s (A_load + A_unload)
  = tau_s (678 + 685 mm2): tau_s = 3.78 kPa, used as 3.8 kPa for A60, A70 and A95.
- Why one friction stress (Tresca) and not one friction coefficient (Coulomb): the interface is the same in the three
  disks (mostly the A30 matrix on oiled steel); the crown only changes how hard the disk pushes on the walls: the mean
  wall pressure p_w (frictionless FE, 4 mm, loading) follows the platen force, 32 / 43 / 88 kPa, while the tests show
  nearly the same friction (f 11.0 / 9.6 / 11.7 N; tau_s test by test 4.51/3.06, 5.87/5.38, 4.11/5.08 kPa, no trend
  with p_w). The friction coefficient that one tau_s implies, mu_eff = tau_s / p_w, is 0.12 / 0.09 / 0.04. Carrying
  mu_eff of A60 instead (tau_s = mu_eff p_w: 4.9 and 10.1 kPa) gave A95 more error than no friction (AB 12.8 % vs
  11.1 %; analysis of 21 Dec 2026, with the earlier branch A).
- Not modelled: the static friction of the tests (the early force peaks, at 0.1-0.2 mm likely the top platen breaking
  free, at about 0.45 mm in A95 the crown breaking free; the stick-slip saw-tooth along the loading of A70 and A95,
  whose force drops coincide with jumps of the crown in the videos).

**Runs** (`results/channel/channel_<mapping>_<spring>_m20[_tau<tau_s>kPa]`; 27 Dec 2026, branch A of the P_z head; the logs
record the md5 of the code, which no longer matches for `fem_crown.py`, `fem_core.py` and `../ls_node.py`, edited after
the runs as noted for the coin runs; mesh m20; AB 18-29 min and NODE 82-97 min each with the six runs at once; 0 halved steps; energy balance, friction work included, within 1.7e-3 of the work at the end and
8.7e-3 at every instant, largest early in the loading while the work is still small; 2.1e-3 without friction; every
Gauss point within the range of the data, at most 0.79 of it). With friction: tau_s = 3.8 kPa for the three crowns.
Force against the mean of the two tests, both legs 0.3-4.75 mm, RMSE in % of the mean test peak:

| | A60 crown | A70 crown | A95 crown |
|---|---|---|---|
| Peak force, tests | 42.1 / 38.2 N | 55.9 / 49.1 N | 86.1 / 84.0 N |
| Peak force, NODE without / with friction (+ f_p) | 26.5 / 37.7 N | 35.3 / 42.7 N | 75.9 / 86.9 N |
| Peak force, AB without / with friction (+ f_p) | 27.9 / 39.1 N | 37.4 / 44.9 N | 81.2 / 92.1 N |
| RMSE, NODE without / with friction | 22.9 / 5.6 % | 17.0 / 6.2 % | 11.0 / 4.1 % |
| RMSE, AB without / with friction | 22.0 / 6.1 % | 15.1 / 4.6 % | 11.1 / 6.9 % |
| Lift-off: tests / NODE with friction | 2.61-2.78 / 2.33 mm | 2.75-2.78 / 2.26 mm | 2.02-2.05 / 1.98 mm |

The mean of the loading and unloading legs at 3-4.4 mm (where a friction of equal magnitude on both legs cancels)
differs from the tests, with friction, by -3 to +6 % (A60), -14 to -6 % (A70) and +5 to +12 % (A95) with NODE springs;
with AB springs +2 to +10 %, -11 to -3 % and +14 to +23 %.

**How to run** (from `loading_scenarios/fem`):
```
py -3.13 -B fem_planestrain.py --check [--spring NODE]                   # the element checks (a few minutes)
py -3.13 -B fem_friction_checks.py                                       # the wall-friction checks (seconds)
py -3.13 -B crown_channel.py --mapping A70crown --spring NODE            # no wall friction
py -3.13 -B crown_channel.py --mapping A70crown --spring NODE --wall-tau 3.8   # tau_s = 3.8 kPa
py -3.13 -B channel_friction_calibration.py                              # f_p of each crown, tau_s of A60 (needs the tests)
py -3.13 -B crown_channel_figure.py                                      # Fig. 7C (--force a60: the A60 crown alone; needs the tests)
py -3.13 -B channel_sm_figure.py                                         # Fig. S-F2, force of the three crowns (needs the tests)
py -3.13 -B fem_algorithm_figure.py                                      # Fig. S-F1, the implementation
```

## The numerical implementation in one figure

`../figures/fem/fem_algorithm_sm.png` (`fem_algorithm_figure.py`; saved results only, JAX not imported), the figure
of the Supplementary Material (Fig. S-F1); its text, with the pseudocode of the global Newton, is in Appendix F of the
Supplementary Material.
- A: the model at each Gauss point (spring A in parallel with the Maxwell branches B and C, in the paper's notation)
  and the update of one Gauss point over a load step in one diagram, in the plane-strain element of the channel-die
  runs: the isochoric deformation and branch A; the 8 substeps x 2 SDIRK2 stages of B and C, each stage an elastic
  trial, a local Newton and an exponential map; the deviatoric stress plus the element pressure p_e, and sigma_33 on
  the walls; on the right, the JAX transformations (jit + vmap over all Gauss points, jacfwd for dP_dev/dF, lax.scan
  over the substeps, custom_jvp for the local Newton) and the cost of one call.
- B: the global Newton residual against the iteration in every Newton solve of the channel-die run of the A60 crown
  disk with wall friction (NODE springs; one solve highlighted; median order 1.69), and the error against the step
  size of backward Euler and SDIRK2 at one Gauss point (check (8), A30, NODE springs: orders 1 and 2).
- Not drawn: the P_SCALE tanh cap on the B and C stresses that the trained model carries (and the FE keeps). It
  changes the total stress by at most 3e-4 of the peak on the test and patch paths.
