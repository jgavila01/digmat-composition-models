"""Plane-stress, incompressible finite elements (JAX) with the trained visco model of the paper (A + B + C: B and C of
4 Nov 2026, branch A of 27 Dec 2026) as the material law, with AB springs or with NODE springs in B and C, and a
composition per element.

24 Nov 2026. An evaluation tool: nothing is trained. The checkpoints are read
through ls_models.py / ls_node.py (one folder up, imported read only, no bytecode written). The element and solver
layout follows an earlier strip finite-element code of ours for another material (not public; Q1 elements, 2 x 2 Gauss
points, element tangents by jax.jacfwd, scipy sparse assembly, Newton). Formulation, approximations and checks:
README.md of this folder and fem_checks.py (-> results/checks.txt).

Kinematics (thin plate, plane stress, J = 1)
  F = [[F2, 0], [0, lam3]], lam3 = 1 / det F2;  b2 = F2 F2^T,  b33 = lam3^2,  I1 = tr b2 + b33.
Branch A (equilibrium Arruda-Boyce spring, alpha_A of ls_models.BranchA: mu_A, N_A from the MLP 1-8-2 of the
  standardized composition P_z, the descriptor of B and C)
  sigma_A = alpha_A(I1) (b2 - b33 I)                       (in plane; its own sigma_33 = 0)
  A60 Black (held out of training) is evaluated like any composition: every branch at its own P = 86.8
  (ls_models.p_of). 27 Dec 2026: branch A is the P_z head, and the former branch A of A60 (the energy mixture
  0.5 A50 + 0.5 A70) is removed.
Branches B and C (Maxwell branches of ls_models.BranchBC)
  Internal variable per Gauss point and branch: Cv^-1 (3 x 3, block: in-plane 2 x 2 and the 33 entry), I at rest.
  Elastic left Cauchy-Green be = F Cv^-1 F^T, logarithmic elastic strain E = 1/2 ln be (deviatoric, tr E = 0).
  Spring: s = alpha(I1e) dev(be) (Kirchhoff = Cauchy, J = 1), I1e = tr be, tau = sqrt(s:s / 2).
  Flow (zero viscous spin, coaxial with be), the trained law with the tau cap dropped (shown inactive):
      L_v be = -2 Dv be,   Dv = gdot s / (sqrt 2 tau) = phi(tau, I1v) s / sqrt 2,
      gdot = tau phi,  phi = softplus(clip(g([tau, I1v, 0, 0, Z]), -13.8, 6)),  I1v = tr Cv = tr(be^-1 b).
  On a diagonal path this is ls_models.simulate's ODE d ln lam_v / dt = gdot s / (sqrt 2 tau), and tau = 0 is a
  regular point (no division by tau).
  Time integration inside a load step [t_n, t_n+1]: F(t) linear in t between F_n and F_n+1 (as the reference's
  lam(t) between samples), n_sub equal substeps, each one a 2-stage L-stable SDIRK2 (Alexander, gamma = 1 - 1/sqrt 2)
  whose two implicit stages are backward-Euler exponential-map updates:
      stage at configuration Fc over a duration hk from the starting state Cv0^-1:
          be_tr = Fc Cv0^-1 Fc^T,  E_tr = dev(1/2 ln be_tr),
          E = E_tr - hk phi(tau(E), I1v(E)) s(E) / sqrt 2      (local Newton, 3 unknowns E11, E22, E12; E33 = -E11 - E22)
          be = exp(2 E),  Cv^-1 = Fc^-1 be Fc^-T.
      stage 1: Fc = F(t_a + gamma h), hk = gamma h, from Cv_a^-1                         -> E1
      explicit part: E* = E_tr1 + ((1 - gamma) / gamma) (E1 - E_tr1)  (= E_tr1 - (1 - gamma) h Dv1), Cv*^-1 = F1^-1 exp(2 E*) F1^-T
      stage 2: Fc = F(t_b), hk = gamma h, from Cv*^-1                                    -> E2, Cv_b^-1
  The stage solution is coaxial with its trial (s is an isotropic function of E), so the update is the exponential map
  in the principal logarithmic elastic strains with no eigenvectors formed. On a diagonal path it is exactly SDIRK2 in
  x = ln lam_v. scheme="be" gives plain backward Euler (one exponential-map stage per substep, the formulation of the
  plan), kept for the time-step study: on the patch paths it stays above the tolerance even with 400 steps per leg
  (README.md, results/checks.txt).
  The local Newton has a FIXED number of iterations (n_local) from the better of two guesses (previous solution,
  elastic trial), with a step cap; its derivative is the implicit-function derivative (jax.custom_jvp,
  dE = -J^-1 dR), the exact consistent tangent of the converged update. The final local residual is reported.
Degenerate eigenvalues (rest, in-plane equibiaxial states): every tensor function of a symmetric 2 x 2 matrix (exp,
  log, tanh) is the closed form f(M) = a I + b (M - m I), m = tr M / 2, with a and b entire functions of
  q = ((M11 - M22) / 2)^2 + M12^2 and their Taylor series below q = 1e-2. Equal eigenvalues are regular points of the
  functions and of all their derivatives. The out-of-plane direction is handled as a separate scalar (block structure),
  so lam2 = lam3 (uniaxial in plane) is not a degeneracy either.
Stress of B and C with the saturation of the trained code, P_b = P_SCALE tanh(P_b / P_SCALE) per branch, in invariant
  form: sigma_b = alpha(I1e) (be2 - be33 I) (own sigma_33 = 0), T = V^-1/2 sigma_b V^-1/2 (V = b2^1/2; its eigenvalues
  are those of sigma_b V^-1, i.e. (s_i - s_3) / lam_i in the coaxial case), T_sat = P_SCALE tanh(T / P_SCALE) (2 x 2
  isotropic function), sigma_b = V^1/2 T_sat V^1/2. On a diagonal state this is exactly the trained P11 and P22.
Total: sigma2 = sigma_A + sigma_B + sigma_C (sigma_33 = 0),  P2 = sigma2 F2^-T (J = 1).
Weak form (thickness t0): f_e = sum_gp P2 : dN/dX detJ t0;  K_e = sum_gp B^T (dP2/dF2) B detJ t0, dP2/dF2 by jax.jacfwd
  through the whole step update (substeps and stages).
Units: mm and MPa; forces in N per mm of thickness (t0 = 1), so P11 = force / edge length.

Usage
  import fem_core as FC
  tab = FC.MaterialTable("AB", ["A30 Black", "A95 Grey"])          # or "NODE"
  X, conn = FC.rect_mesh(20, 10, 20.0, 10.0)
  fe = FC.PlaneStressFE(X, conn, mat_elem, tab)                     # mat_elem: index into tab.materials per element
  lam, t, turns = FC.load_program([1.0, 1.3, 1.0], 0.01, dlam=0.003)
  fixed, vals, rdofs, H = FC.bc_uniaxial(X, lam)
  out = fe.run(t, fixed, vals, reactions={"right": rdofs})
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True          # nothing is written next to ls_models.py / ls_node.py
HERE = Path(__file__).resolve().parent  # loading_scenarios/fem
LS = HERE.parent                        # loading_scenarios
if str(LS) not in sys.path:
    sys.path.insert(0, str(LS))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sps  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

jax.config.update("jax_enable_x64", True)

import ls_models as LM  # noqa: E402
import ls_node as LN  # noqa: E402

# constants of the trained code (ls_models.py, ls_node.py)
P_SCALE = LM.P_SCALE
XCHAIN_MAX = LM.XCHAIN_MAX
LINV_EPS = LM.LINV_EPS
G_MIN, G_MAX = LM.G_MIN, LM.G_MAX
NODE_STEPS, NODE_EPS = LN.NODE_STEPS, LN.NODE_EPS
SQRT2, SQRT3 = math.sqrt(2.0), math.sqrt(3.0)
GAMMA = 1.0 - 1.0 / SQRT2               # SDIRK2 (Alexander): L-stable, stiffly accurate, order 2
C_EXPL = (1.0 - GAMMA) / GAMMA          # explicit weight of stage 1 in stage 2, relative to gamma
MATERIALS = ("A30 Black", "A50 Black", "A60 Black", "A70 Black", "A85 Grey", "A95 Grey")
# A60 Black, the composition held out of training (Fig. 7 of the paper), is evaluated like the trained materials:
# ls_models.Model / ls_node.ModelNODE with every branch at its own P = 86.8 (ls_models.p_of). 27 Dec 2026: the former
# A60 rule (branch A = the energy mixture 0.5 A50 + 0.5 A70, MIXED) is removed.

# defaults of the time integration (fem_checks.py: time-step study; README.md)
N_SUB = 8          # substeps per load step
N_LOCAL = 6        # local Newton iterations (fixed)
STEP_CAP = 0.25    # largest local Newton correction of a logarithmic strain component
H_MIN = 1e-3       # load_program: first step [s] at t = 0 and after every reversal ...
RATIO = 1.25       # ... growing geometrically by this ratio up to the regular step


# ======================================================================================================================
# Material parameters (read from the trained checkpoints through ls_models / ls_node)
# ======================================================================================================================
def _head_parts(h):
    """(first-layer weights, first-layer bias with the fixed inputs folded in, [(W, b) of the other layers])."""
    return np.asarray(h.W0, float), np.asarray(h.b0, float), [(np.asarray(W, float), np.asarray(b, float))
                                                             for W, b in h.rest]


def _model(spring, material):
    """The paper's model at one material, A60 Black included (ls_models.Model or ls_node.ModelNODE: every branch at the
    material's P; LM.simulate accepts both)."""
    return LM.Model(material) if spring == "AB" else LN.ModelNODE(material)


class MaterialTable:
    """The trained A + B + C model at a list of A-series materials (A60 Black included), for one spring kind ("AB" or
    "NODE").

    Per material (arrays, one row per material): branch A (muA, NA); AB springs (muB, NB, muC, NC) or NODE springs
    (cB, cC and the first-layer biases fb0B, fb0C of f); the first-layer biases gb0B, gb0C of the flow heads. The
    material enters every network only through its P: branch A through mu_A, N_A of the P_z head (ls_models.BranchA),
    B and C through Z = z(P), which ls_models.Head folds into the first bias; the other weights of B and C are shared
    by all materials (checked here). 27 Dec 2026: the arrays of the mixed branch A of A60 Black (wA, muA2, NA2, wA2)
    are removed; A60 has its own muA, NA like every material."""

    def __init__(self, spring, materials):
        if spring not in ("AB", "NODE"):
            raise ValueError(spring)
        self.spring, self.materials = spring, list(materials)
        self.models = [_model(spring, m) for m in self.materials]
        arr = {"muA": [m.A.mu for m in self.models], "NA": [m.A.N for m in self.models]}
        shared = {}
        for br in ("B", "C"):
            gW0, gb0s, grest = None, [], None
            for m in self.models:
                W0, b0, rest = _head_parts(getattr(m, br).g)
                if gW0 is None:
                    gW0, grest = W0, rest
                elif not (np.array_equal(W0, gW0) and all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
                                                          for a, b in zip(rest, grest))):
                    raise ValueError("flow head weights differ between materials")
                gb0s.append(b0)
            if not np.all(np.isfinite(gW0[2:])):
                raise ValueError("flow head")
            shared["g" + br] = (gW0[:2], grest)            # inputs [tau, I1v, 0, 0]: rows 2 and 3 multiply zeros
            arr["gb0" + br] = gb0s
            if spring == "AB":
                arr["mu" + br] = [getattr(m, br).spring.mu for m in self.models]
                arr["N" + br] = [getattr(m, br).spring.N for m in self.models]
            else:
                fW0, fb0s, frest = None, [], None
                for m in self.models:
                    sp = getattr(m, br).spring
                    if sp.n_steps != NODE_STEPS:
                        raise ValueError("NODE step count")
                    W0, b0, rest = _head_parts(sp.f)
                    if fW0 is None:
                        fW0, frest = W0, rest
                    elif not (np.array_equal(W0, fW0) and all(np.array_equal(a[0], b[0]) and
                                                              np.array_equal(a[1], b[1]) for a, b in zip(rest, frest))):
                        raise ValueError("NODE weights differ between materials")
                    fb0s.append(b0)
                shared["f" + br] = (fW0[0], frest)          # input [y]: one row
                arr["fb0" + br] = fb0s
                arr["c" + br] = [getattr(m, br).spring.c for m in self.models]
        self.arrays = {k: np.asarray(v, float) for k, v in arr.items()}
        self.shared = shared

    def index(self, material):
        return self.materials.index(material)

    def params(self, idx):
        """Per-point parameter dict (numpy) for material indices idx (any shape)."""
        idx = np.asarray(idx, int)
        return {k: v[idx] for k, v in self.arrays.items()}

    def small_strain_modulus(self):
        """3 x sum of alpha(3) over the branches (instantaneous small-strain Young's modulus), per material [MPa]."""
        return np.asarray([3.0 * (m.A.alpha(3.0) + m.B.spring.alpha(3.0) + m.C.spring.alpha(3.0))
                           for m in self.models])


# ======================================================================================================================
# Scalar and 2 x 2 tensor functions (JAX)
# ======================================================================================================================
def _softplus(x):
    return jnp.logaddexp(x, 0.0)


def _cosh_sinhc(q):
    """cosh(sqrt q) and sinh(sqrt q) / sqrt q for q >= 0 (entire functions of q); Taylor series below 1e-2."""
    small = q < 1e-2
    r = jnp.sqrt(jnp.where(small, 1.0, q))
    Cs = 1.0 + q * (1 / 2 + q * (1 / 24 + q * (1 / 720 + q * (1 / 40320 + q / 3628800))))
    Ss = 1.0 + q * (1 / 6 + q * (1 / 120 + q * (1 / 5040 + q * (1 / 362880 + q / 39916800))))
    return jnp.where(small, Cs, jnp.cosh(r)), jnp.where(small, Ss, jnp.sinh(r) / r)


def _atanhc(y):
    """atanh(sqrt y) / sqrt y for 0 <= y < 1; Taylor series below 1e-2."""
    small = y < 1e-2
    x = jnp.sqrt(jnp.where(small, 0.25, y))
    s = 1.0 + y * (1 / 3 + y * (1 / 5 + y * (1 / 7 + y * (1 / 9 + y * (1 / 11 + y * (1 / 13 + y * (1 / 15
                                                                                                   + y / 17)))))))
    return jnp.where(small, s, jnp.arctanh(x) / x)


def exp_s2(a, d, c):
    """exp of the symmetric matrix [[a, c], [c, d]] -> components (11, 22, 12)."""
    m, h = 0.5 * (a + d), 0.5 * (a - d)
    C, S = _cosh_sinhc(h * h + c * c)
    e = jnp.exp(m)
    return e * (C + S * h), e * (C - S * h), e * S * c


def log_s2(a, d, c):
    """log of the symmetric positive definite matrix [[a, c], [c, d]] -> (11, 22, 12)."""
    m, h = 0.5 * (a + d), 0.5 * (a - d)
    l0 = 0.5 * jnp.log(a * d - c * c)
    A = _atanhc((h * h + c * c) / (m * m)) / m
    return l0 + A * h, l0 - A * h, A * c


def tanh_s2(a, d, c, scale):
    """scale tanh(M / scale) of the symmetric matrix M = [[a, c], [c, d]] -> (11, 22, 12)."""
    m, h = 0.5 * (a + d), 0.5 * (a - d)
    Cw, Sw = _cosh_sinhc(4.0 * (h * h + c * c) / (scale * scale))     # cosh(w), sinh(w) / w, w = 2 r / scale
    x2 = 2.0 * m / scale
    den = jnp.cosh(x2) + Cw
    A = scale * jnp.sinh(x2) / den                                     # (f(m + r) + f(m - r)) / 2
    B = 2.0 * Sw / den                                                 # (f(m + r) - f(m - r)) / (2 r)
    return A + B * h, A - B * h, B * c


def _sym(a, d, c):
    return jnp.stack([jnp.stack([a, c]), jnp.stack([c, d])])


def _comps(M):
    return M[0, 0], M[1, 1], 0.5 * (M[0, 1] + M[1, 0])


def _inv2(F):
    det = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    return jnp.stack([jnp.stack([F[1, 1], -F[0, 1]]), jnp.stack([-F[1, 0], F[0, 0]])]) / det, det


def _solve3(J, r):
    """J^-1 r for a 3 x 3 J (adjugate)."""
    a, b, c = J[0, 0], J[0, 1], J[0, 2]
    d, e, f = J[1, 0], J[1, 1], J[1, 2]
    g, h, i = J[2, 0], J[2, 1], J[2, 2]
    A, B, C = e * i - f * h, f * g - d * i, d * h - e * g
    det = a * A + b * B + c * C
    x0 = A * r[0] + (c * h - b * i) * r[1] + (b * f - c * e) * r[2]
    x1 = B * r[0] + (a * i - c * g) * r[1] + (c * d - a * f) * r[2]
    x2 = C * r[0] + (b * g - a * h) * r[1] + (a * e - b * d) * r[2]
    return jnp.stack([x0, x1, x2]) / det


def _safe_sqrt(q):
    pos = q > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, q, 1.0)), 0.0)


def _mlp_rest(h, rest):
    for W, b in rest:
        h = jnp.tanh(h) @ W + b
    return h


# ======================================================================================================================
# Springs and flow (JAX ports of ls_models / ls_node; fem_checks.py compares them with the NumPy originals)
# ======================================================================================================================
def _inv_langevin(x):
    x = jnp.clip(x, -1.0 + LINV_EPS, 1.0 - LINV_EPS)
    return x * (3.0 - x * x) / (1.0 - x * x)


def alpha_A(I1, mu, N):
    """ls_models.BranchA.alpha."""
    lc = jnp.sqrt(I1 / 3.0)
    sqrtN = jnp.sqrt(jnp.maximum(N, 1.0))
    return (mu / 3.0) * (sqrtN / lc) * _inv_langevin(lc / sqrtN)


def alpha_A_point(I1, prm):
    """alpha_A of a point of a MaterialTable, from its material's muA, NA (27 Dec 2026: one term for every material,
    A60 Black included; the energy mixture of the former mixed branch A is removed)."""
    return alpha_A(I1, prm["muA"], prm["NA"])


def alpha_AB(I1e, mu, N):
    """ls_models.SpringAB.alpha (chain stretch clamped at XCHAIN_MAX of the locking stretch, as trained)."""
    lc = jnp.sqrt(I1e / 3.0)
    sqrtN = jnp.sqrt(jnp.maximum(N, 1.0))
    xc = jnp.clip(lc / sqrtN, 0.0, XCHAIN_MAX)
    return (mu / 3.0) * (sqrtN / lc) * _inv_langevin(xc)


def make_alpha_node(shared_f):
    """ls_node.SpringNODE.alpha: y(0) = I1e - 3, 16 steps y <- y exp(h f(y, Z)), alpha = 2 (y + c) + 1e-6.
    Custom JVP: the derivative in I1e is computed once (one scalar tangent through the 16 steps) and reused by every
    tangent direction (material parameters are constants)."""
    w0 = jnp.asarray(shared_f[0])
    rest = [(jnp.asarray(W), jnp.asarray(b)) for W, b in shared_f[1]]
    hstep = 1.0 / NODE_STEPS

    def raw(I1e, c, fb0):
        def step(y, _):
            f = _mlp_rest(y * w0 + fb0, rest)[0]
            return y * jnp.exp(hstep * f), None
        y, _ = jax.lax.scan(step, I1e - 3.0, None, length=NODE_STEPS)
        return 2.0 * (y + c) + NODE_EPS

    @jax.custom_jvp
    def alpha(I1e, c, fb0):
        return raw(I1e, c, fb0)

    @alpha.defjvp
    def alpha_jvp(primals, tangents):
        I1e, c, fb0 = primals
        a, da = jax.jvp(lambda u: raw(u, c, fb0), (I1e,), (jnp.ones_like(I1e),))
        return a, da * tangents[0]
    return alpha


def flow_state(I1v):
    """The state input of the flow networks of the published model: I1v = tr Cv (ls_models.BranchBC.evaluate)."""
    return I1v


def make_phi(shared_g):
    """phi = softplus(clip(g([tau, s(I1v), 0, 0, Z]), G_MIN, G_MAX)) of ls_models.BranchBC (gdot = tau phi), s the
    flow-state input (flow_state: I1v), with a custom JVP (gradient in (tau, I1v) computed once,
    reused by every tangent direction; the chain rule through s is in the jacfwd of raw)."""
    W0 = jnp.asarray(shared_g[0])
    rest = [(jnp.asarray(W), jnp.asarray(b)) for W, b in shared_g[1]]

    def raw(tau, I1v, gb0):
        gr = _mlp_rest(tau * W0[0] + flow_state(I1v) * W0[1] + gb0, rest)[0]
        return _softplus(jnp.clip(gr, G_MIN, G_MAX))

    @jax.custom_jvp
    def phi(tau, I1v, gb0):
        return raw(tau, I1v, gb0)

    @phi.defjvp
    def phi_jvp(primals, tangents):
        tau, I1v, gb0 = primals
        p, (gt, gv) = raw(tau, I1v, gb0), jax.jacfwd(lambda u, v: raw(u, v, gb0), argnums=(0, 1))(tau, I1v)
        return p, gt * tangents[0] + gv * tangents[1]
    return phi


# ======================================================================================================================
# Material point
# ======================================================================================================================
def make_point(table, n_sub=N_SUB, scheme="sdirk2", n_local=N_LOCAL, saturate=True, step_cap=STEP_CAP):
    """Gauss-point functions of the A + B + C model for a MaterialTable.

    Returns a namespace with
      point(F2n, F2, state, prm, dt) -> (P2 (2, 2), new state (8,), info (8,))
      point_tangent(F2n, F2, state, prm, dt) -> (dP2/dF2 (2, 2, 2, 2), P2, new state, info)
    F2n: in-plane deformation gradient at t_n (where state was computed), F2 at t_n + dt;
    state = (Cv^-1 of B: 11, 22, 12, 33; Cv^-1 of C: 11, 22, 12, 33), (1, 1, 0, 1, 1, 1, 0, 1) at rest;
    prm = per-point parameters (dict, one row of table.params);
    info = (largest final local residual of B, of C; error indicator of B, of C (SDIRK2: (1 - gamma) h |Dv1 - Dv2|,
            log-strain units, largest over the substeps); x_B, x_C (AB: chain stretch / locking stretch; NODE: I1e - 3);
            tau / cap_min (cap_min = lam_min P_SCALE / sqrt 3, the trained cap at the smallest principal stretch);
            max |T_b| / P_SCALE)."""
    kind = table.spring
    if scheme not in ("sdirk2", "be"):
        raise ValueError(scheme)
    phis = {br: make_phi(table.shared["g" + br]) for br in ("B", "C")}
    alpha_node = {br: make_alpha_node(table.shared["f" + br]) for br in ("B", "C")} if kind == "NODE" else None

    def spring_alpha(br, I1e, prm):
        if kind == "AB":
            return alpha_AB(I1e, prm["mu" + br], prm["N" + br])
        return alpha_node[br](I1e, prm["c" + br], prm["fb0" + br])

    def spring_x(br, I1e, prm):
        if kind == "AB":
            return jnp.sqrt(I1e / 3.0) / jnp.sqrt(jnp.maximum(prm["N" + br], 1.0))
        return I1e - 3.0

    # ---- one implicit stage: E = E_tr - hk phi s / sqrt 2 ---------------------------------------------------------
    def residual(br):
        def R(x, xtr, bv, b33, hk, prm):
            E11, E22, E12 = x[0], x[1], x[2]
            E33 = -(E11 + E22)
            be11, be22, be12 = exp_s2(2.0 * E11, 2.0 * E22, 2.0 * E12)
            be33 = jnp.exp(2.0 * E33)
            I1e = be11 + be22 + be33
            a = spring_alpha(br, I1e, prm)
            t3 = I1e / 3.0
            s11, s22, s12, s33 = a * (be11 - t3), a * (be22 - t3), a * be12, a * (be33 - t3)
            tau = _safe_sqrt(0.5 * (s11 * s11 + s22 * s22 + 2.0 * s12 * s12 + s33 * s33))
            bi11, bi22, bi12 = exp_s2(-2.0 * E11, -2.0 * E22, -2.0 * E12)
            I1v = bi11 * bv[0] + bi22 * bv[1] + 2.0 * bi12 * bv[2] + b33 * jnp.exp(-2.0 * E33)
            k = hk * phis[br](tau, I1v, prm["gb0" + br]) / SQRT2
            r = jnp.stack([E11 - xtr[0] + k * s11, E22 - xtr[1] + k * s22, E12 - xtr[2] + k * s12])
            return r, r
        return R

    def make_solve(br):
        R = residual(br)
        J_R = jax.jacfwd(R, argnums=0, has_aux=True)

        def rnorm(x, xtr, bv, b33, hk, prm):
            return jnp.max(jnp.abs(R(x, xtr, bv, b33, hk, prm)[0]))

        @jax.custom_jvp
        def solve(xtr, bv, b33, hk, guess, prm):
            # start from the better of (guess, elastic trial)
            x0 = jnp.where(rnorm(guess, xtr, bv, b33, hk, prm) < rnorm(xtr, xtr, bv, b33, hk, prm), guess, xtr)

            def body(_, x):
                J, r = J_R(x, xtr, bv, b33, hk, prm)
                dx = _solve3(J, r)
                nrm = jnp.max(jnp.abs(dx))
                return x - dx * jnp.minimum(1.0, step_cap / jnp.maximum(nrm, 1e-300))
            return jax.lax.fori_loop(0, n_local, body, x0)

        @solve.defjvp
        def solve_jvp(primals, tangents):
            xtr, bv, b33, hk, guess, prm = primals
            x = solve(xtr, bv, b33, hk, guess, prm)
            J, _ = J_R(x, xtr, bv, b33, hk, prm)
            _, dr = jax.jvp(lambda u, v, w, z: R(x, u, v, w, z, prm)[0], (xtr, bv, b33, hk), tuple(tangents[:4]))
            return x, -_solve3(J, dr)

        def solve_res(xtr, bv, b33, hk, guess, prm):
            x = solve(xtr, bv, b33, hk, guess, prm)
            sg = jax.lax.stop_gradient
            return x, rnorm(sg(x), sg(xtr), sg(bv), sg(b33), sg(hk), prm)
        return solve_res

    solvers = {br: make_solve(br) for br in ("B", "C")}

    # ---- kinematic helpers ------------------------------------------------------------------------------------------
    def trial(ci, Fc):
        """Deviatoric log elastic trial strain (11, 22, 12) at configuration Fc from Cv^-1 = ci, and b of Fc."""
        Btr = Fc @ _sym(ci[0], ci[1], ci[2]) @ Fc.T
        l11, l22, l12 = log_s2(*_comps(Btr))
        lam3 = 1.0 / (Fc[0, 0] * Fc[1, 1] - Fc[0, 1] * Fc[1, 0])
        l33 = jnp.log(lam3 * lam3 * ci[3])
        m = (l11 + l22 + l33) / 3.0
        b2 = Fc @ Fc.T
        return 0.5 * jnp.stack([l11 - m, l22 - m, l12]), jnp.stack(_comps(b2)), lam3 * lam3

    def pull_back(E, Fc):
        """Cv^-1 = Fc^-1 exp(2 E) Fc^-T (in plane) and exp(2 E33) / lam3^2."""
        Finv, det = _inv2(Fc)
        be = _sym(*exp_s2(2.0 * E[0], 2.0 * E[1], 2.0 * E[2]))
        Ci = Finv @ be @ Finv.T
        return jnp.stack([Ci[0, 0], Ci[1, 1], 0.5 * (Ci[0, 1] + Ci[1, 0]), jnp.exp(-2.0 * (E[0] + E[1])) * det * det])

    def branch_update(br, F2n, F2, ci0, dt, prm):
        """Integrate branch br over the load step: (E at F2, Cv^-1 at F2, largest local residual, error indicator)."""
        solve = solvers[br]
        dF = F2 - F2n
        h = dt / n_sub
        xtr0, _, _ = trial(ci0, F2n)                        # elastic strain at the start of the step (guess)

        def substep(carry, j):
            ci, guess, res, err = carry
            ua = j / n_sub
            ub = (j + 1.0) / n_sub
            Fb = F2n + ub * dF
            if scheme == "sdirk2":
                F1 = F2n + (ua + GAMMA * (ub - ua)) * dF
                xt1, b1, b133 = trial(ci, F1)
                E1, r1 = solve(xt1, b1, b133, GAMMA * h, guess, prm)
                Es = xt1 + C_EXPL * (E1 - xt1)
                cs = pull_back(Es, F1)
                xt2, bb, bb33 = trial(cs, Fb)
                E2, r2 = solve(xt2, bb, bb33, GAMMA * h, E1, prm)
                e = C_EXPL * jnp.max(jnp.abs((xt1 - E1) - (xt2 - E2)))
                res, err = jnp.maximum(res, jnp.maximum(r1, r2)), jnp.maximum(err, jax.lax.stop_gradient(e))
            else:
                xt2, bb, bb33 = trial(ci, Fb)
                E2, r2 = solve(xt2, bb, bb33, h, guess, prm)
                res = jnp.maximum(res, r2)
            return (pull_back(E2, Fb), E2, res, err), None

        zero = jnp.zeros((), dtype=F2.dtype)
        (ci, E, res, err), _ = jax.lax.scan(substep, (ci0, xtr0, zero, zero), jnp.arange(n_sub, dtype=F2.dtype))
        return E, ci, res, err

    def branch_stress(br, E, prm, Vh, Vhi):
        be11, be22, be12 = exp_s2(2.0 * E[0], 2.0 * E[1], 2.0 * E[2])
        be33 = jnp.exp(-2.0 * (E[0] + E[1]))
        I1e = be11 + be22 + be33
        a = spring_alpha(br, I1e, prm)
        s11, s22, s12 = a * (be11 - be33), a * (be22 - be33), a * be12       # branch Cauchy, own sigma_33 = 0
        T = Vhi @ _sym(s11, s22, s12) @ Vhi
        t11, t22, t12 = _comps(T)
        tmax = (jnp.abs(0.5 * (t11 + t22)) + _safe_sqrt((0.5 * (t11 - t22)) ** 2 + t12 * t12)) / P_SCALE
        sig = Vh @ _sym(*tanh_s2(t11, t22, t12, P_SCALE)) @ Vh if saturate else _sym(s11, s22, s12)
        t3 = I1e / 3.0
        tau = _safe_sqrt(0.5 * (a * a) * ((be11 - t3) ** 2 + (be22 - t3) ** 2 + 2.0 * be12 ** 2 + (be33 - t3) ** 2))
        return sig, spring_x(br, I1e, prm), tau, tmax

    def point(F2n, F2, state, prm, dt):
        Finv, det = _inv2(F2)
        lam3 = 1.0 / det
        b2 = F2 @ F2.T
        bv = jnp.stack(_comps(b2))
        b33 = lam3 * lam3
        I1 = bv[0] + bv[1] + b33
        sig = alpha_A_point(I1, prm) * (b2 - b33 * jnp.eye(2))
        L = log_s2(*bv)
        Vh, Vhi = _sym(*exp_s2(*(0.25 * v for v in L))), _sym(*exp_s2(*(-0.25 * v for v in L)))
        mb, qb = 0.5 * (bv[0] + bv[1]), (0.5 * (bv[0] - bv[1])) ** 2 + bv[2] ** 2
        lam_min = jnp.sqrt(jnp.minimum(mb - _safe_sqrt(qb), b33))
        cap = lam_min * P_SCALE / SQRT3
        new_state, info = [], []
        for k, br in enumerate(("B", "C")):
            E, ci, res, err = branch_update(br, F2n, F2, state[4 * k:4 * k + 4], dt, prm)
            s_b, xs, tau, tmax = branch_stress(br, E, prm, Vh, Vhi)
            sig = sig + s_b
            new_state.append(ci)
            info.append((res, err, xs, tau / cap, tmax))
        P2 = sig @ Finv.T
        sg = jax.lax.stop_gradient
        inf = jnp.stack([info[0][0], info[1][0], info[0][1], info[1][1], sg(info[0][2]), sg(info[1][2]),
                         sg(jnp.maximum(info[0][3], info[1][3])), sg(jnp.maximum(info[0][4], info[1][4]))])
        return P2, jnp.concatenate(new_state), inf

    def point_aux(F2, F2n, state, prm, dt):
        P2, st, inf = point(F2n, F2, state, prm, dt)
        return P2, (P2, st, inf)

    jac = jax.jacfwd(point_aux, argnums=0, has_aux=True)

    def point_tangent(F2n, F2, state, prm, dt):
        A, (P2, st, inf) = jac(F2, F2n, state, prm, dt)
        return A, P2, st, inf

    class NS:
        pass
    ns = NS()
    ns.point, ns.point_tangent, ns.kind = point, point_tangent, kind
    ns.n_sub, ns.scheme, ns.n_local, ns.saturate = n_sub, scheme, n_local, saturate
    ns.solvers, ns.branch_update, ns.trial, ns.pull_back = solvers, branch_update, trial, pull_back
    return ns


def init_state(n):
    """Internal variables at rest (Cv^-1 = I in B and C) for n points."""
    return np.tile(np.array([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]), (n, 1))


def state_from_lamv(lv_B, lv_C):
    """Diagonal internal state from the viscous principal stretches (3,) of B and C (Cv^-1 = diag(lam_v^-2))."""
    lb, lc = np.asarray(lv_B, float) ** -2.0, np.asarray(lv_C, float) ** -2.0
    return np.array([lb[0], lb[1], 0.0, lb[2], lc[0], lc[1], 0.0, lc[2]])


INFO_NAMES = ("res_B", "res_C", "err_B", "err_C", "x_B", "x_C", "tau_over_cap", "T_over_PS")


# ======================================================================================================================
# Mesh and finite elements
# ======================================================================================================================
def rect_mesh(nx, ny, Lx, Ly, x0=0.0, y0=0.0):
    """Structured Q1 mesh of [x0, x0 + Lx] x [y0, y0 + Ly]; nodes row by row, elements counter-clockwise."""
    x = np.linspace(x0, x0 + Lx, nx + 1)
    y = np.linspace(y0, y0 + Ly, ny + 1)
    X = np.array([[xi, yj] for yj in y for xi in x])

    def nid(i, j):
        return j * (nx + 1) + i
    conn = np.array([[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for j in range(ny) for i in range(nx)])
    return X, conn


_G = 1.0 / math.sqrt(3.0)
GP = np.array([[-_G, -_G], [_G, -_G], [_G, _G], [-_G, _G]])


def _dshape(xi, eta):
    return 0.25 * np.array([[-(1 - eta), -(1 - xi)], [(1 - eta), -(1 + xi)], [(1 + eta), (1 + xi)],
                            [-(1 + eta), (1 - xi)]])


def _shape(xi, eta):
    return 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])


DN = np.array([_dshape(*g) for g in GP])        # (4 gp, 4 nodes, 2)
NSH = np.array([_shape(*g) for g in GP])        # (4 gp, 4 nodes)


class Kernel:
    """Jitted element routines for one MaterialTable and one local integration setting. Mesh arrays and per-point
    parameters are arguments, so every mesh of the same size reuses one compilation."""

    def __init__(self, table, n_sub=N_SUB, scheme="sdirk2", n_local=N_LOCAL, saturate=True):
        self.table = table
        self.fns = make_point(table, n_sub, scheme, n_local, saturate)
        self.n_sub, self.scheme, self.n_local, self.saturate = n_sub, scheme, n_local, saturate
        point_v = jax.vmap(self.fns.point, in_axes=(0, 0, 0, 0, None))
        tangent_v = jax.vmap(self.fns.point_tangent, in_axes=(0, 0, 0, 0, None))

        def gauss_F(Ue, dNdX):
            u = Ue.reshape(-1, 4, 2)
            return (jnp.eye(2)[None, None] + jnp.einsum("eai,egaj->egij", u, dNdX)).reshape(-1, 2, 2)

        def forces(Ue, Uen, state, dt, dNdX, wdet, prm):
            P, st, inf = point_v(gauss_F(Uen, dNdX), gauss_F(Ue, dNdX), state, prm, dt)
            fe = jnp.einsum("egij,egaj,eg->eai", P.reshape(-1, 4, 2, 2), dNdX, wdet).reshape(-1, 8)
            return fe, st, inf

        def forces_tangents(Ue, Uen, state, dt, dNdX, wdet, prm):
            A, P, st, inf = tangent_v(gauss_F(Uen, dNdX), gauss_F(Ue, dNdX), state, prm, dt)
            fe = jnp.einsum("egij,egaj,eg->eai", P.reshape(-1, 4, 2, 2), dNdX, wdet).reshape(-1, 8)
            ke = jnp.einsum("egaj,egijkl,egbl,eg->eaibk", dNdX, A.reshape(-1, 4, 2, 2, 2, 2), dNdX, wdet)
            return fe, ke.reshape(-1, 8, 8), st, inf

        def fields(Ue, Uen, state, dt, dNdX, prm):
            F = gauss_F(Ue, dNdX)
            P, st, inf = point_v(gauss_F(Uen, dNdX), F, state, prm, dt)
            return F, P, st, inf

        self.forces = jax.jit(forces)
        self.forces_tangents = jax.jit(forces_tangents)
        self.fields = jax.jit(fields)
        self.point = jax.jit(self.fns.point)
        self.point_tangent = jax.jit(self.fns.point_tangent)


class PlaneStressFE:
    """Q1 plane-stress incompressible FE model with the visco material, one material index per element."""

    def __init__(self, X, conn, mat_elem, table, kernel=None, thickness=1.0, **kernel_options):
        self.X, self.conn = np.asarray(X, float), np.asarray(conn, int)
        self.n, self.ne = len(self.X), len(self.conn)
        self.ngp = 4 * self.ne
        self.table = table
        self.kernel = kernel if kernel is not None else Kernel(table, **kernel_options)
        if self.kernel.table is not table:
            raise ValueError("kernel built for another MaterialTable")
        self.mat_elem = np.broadcast_to(np.asarray(mat_elem, int), (self.ne,)).copy()
        self.mat_gp = np.repeat(self.mat_elem, 4)
        self.thickness = float(thickness)
        J0 = np.einsum("gai,eaj->egij", DN, self.X[self.conn])        # J0[i, j] = dX_j / dxi_i
        self.detJ = np.linalg.det(J0)
        if np.any(self.detJ <= 0):
            raise ValueError("inverted or clockwise element in the reference mesh")
        # dN/dxi_i = sum_j J0[i, j] dN/dX_j  ->  dN/dX_i = sum_j inv(J0)[i, j] dN/dxi_j. (The earlier strip code
        # contracts the transpose, "gaj,egji->egai", which is the same only for its rectangular elements, J0 diagonal.)
        self.dNdX = np.einsum("gaj,egij->egai", DN, np.linalg.inv(J0))
        self.dofs = np.stack([2 * self.conn, 2 * self.conn + 1], -1).reshape(self.ne, 8)
        self.rc = (np.repeat(self.dofs, 8, 1).ravel(), np.tile(self.dofs, (1, 8)).ravel())
        self._dNdX = jnp.asarray(self.dNdX)
        self._wdet = jnp.asarray(self.detJ * self.thickness)
        self._prm = {k: jnp.asarray(v) for k, v in table.params(self.mat_gp).items()}
        E = table.small_strain_modulus()[self.mat_elem]
        self.f_scale = float(np.max(E)) * float(np.ptp(self.X, 0).max()) * self.thickness

    # ---- evaluation ------------------------------------------------------------------------------------------------
    def init_state(self):
        return init_state(self.ngp)

    def element_forces(self, U, Un, state, dt):
        fe, st, inf = self.kernel.forces(jnp.asarray(U[self.dofs]), jnp.asarray(Un[self.dofs]), jnp.asarray(state),
                                         float(dt), self._dNdX, self._wdet, self._prm)
        return np.asarray(fe), np.asarray(st), np.asarray(inf)

    def element_forces_tangents(self, U, Un, state, dt):
        fe, ke, st, inf = self.kernel.forces_tangents(jnp.asarray(U[self.dofs]), jnp.asarray(Un[self.dofs]),
                                                      jnp.asarray(state), float(dt), self._dNdX, self._wdet, self._prm)
        return np.asarray(fe), np.asarray(ke), np.asarray(st), np.asarray(inf)

    def assemble_vector(self, fe):
        f = np.zeros(2 * self.n)
        np.add.at(f, self.dofs.ravel(), fe.ravel())
        return f

    def assemble_matrix(self, ke):
        return sps.coo_matrix((ke.ravel(), self.rc), shape=(2 * self.n, 2 * self.n)).tocsr()

    def gauss_points(self):
        """Reference coordinates of the Gauss points (ngp, 2)."""
        return np.einsum("ga,eai->egi", NSH, self.X[self.conn]).reshape(-1, 2)

    def gauss_fields(self, U, Un, state_n, dt):
        """(F2, P2, Cauchy sigma2, new state, info) at every Gauss point for the step Un -> U from state_n over dt."""
        F, P, st, inf = self.kernel.fields(jnp.asarray(U[self.dofs]), jnp.asarray(Un[self.dofs]),
                                           jnp.asarray(state_n), float(dt), self._dNdX, self._prm)
        F, P = np.asarray(F), np.asarray(P)
        sig = np.einsum("gij,gkj->gik", P, F)              # sigma = P F^T (J = 1)
        return F, P, sig, np.asarray(st), np.asarray(inf)

    # ---- Newton for one load step -----------------------------------------------------------------------------------
    def solve_step(self, U0, Un, state_n, dt, fixed, values, rtol=1e-10, max_it=20, timing=None, history=None):
        """Equilibrium at t_n + dt from (Un, state_n), with the dofs `fixed` prescribed to `values`. Returns
        (U, new state, nodal internal forces, info, Newton iterations). history (list): the residual norm of every
        iteration is appended (with the tolerance)."""
        U = np.array(U0, float)
        U[fixed] = values
        free = self._free(fixed)
        res, tol = np.inf, np.nan
        for it in range(max_it + 1):
            t0 = time.perf_counter()
            fe, ke, st, inf = self.element_forces_tangents(U, Un, state_n, dt)
            t1 = time.perf_counter()
            f = self.assemble_vector(fe)
            res = np.linalg.norm(f[free], np.inf)
            tol = rtol * max(np.linalg.norm(f[fixed], np.inf), 1e-3 * self.f_scale)
            if timing is not None:
                timing["eval"] += t1 - t0
            if history is not None:
                history.append((float(res), float(tol)))
            if res <= tol:
                return U, st, f, inf, it
            if not np.isfinite(res):
                break
            t2 = time.perf_counter()
            K = self.assemble_matrix(ke)
            t3 = time.perf_counter()
            dU = spla.spsolve(K[free][:, free].tocsc(), -f[free])
            U[free] += dU
            if timing is not None:
                timing["assemble"] += (t3 - t2) + (t2 - t1)
                timing["solve"] += time.perf_counter() - t3
                timing["iterations"] += 1
        raise RuntimeError(f"Newton did not converge (residual {res:.3e}, tolerance {tol:.3e})")

    def _free(self, fixed):
        key = np.asarray(fixed).tobytes()
        if getattr(self, "_free_key", None) != key:
            self._free_key = key
            self._free_dofs = np.setdiff1d(np.arange(2 * self.n), np.asarray(fixed))
        return self._free_dofs

    # ---- time stepping ---------------------------------------------------------------------------------------------
    def run(self, t, fixed, values, reactions=None, track=None, save_at=(), rtol=1e-10, state0=None, U0=None,
            max_cut=4, verbose=False):
        """Quasi-static history: at every time t[k] the dofs `fixed` take values[k] (shape (len(t), len(fixed))),
        linear in t in between. reactions: {name: dof array} -> the sum of the nodal internal forces over those dofs
        at every step; track: {name: dof array} -> the mean displacement of those dofs at every step. save_at: step
        indices whose U, state and Gauss-point info are kept. A load step whose Newton fails is split in halves (at
        most max_cut times). Predictor: the previous increment, scaled by the ratio of the boundary increments (it
        reverses at a turning point)."""
        t = np.asarray(t, float)
        values = np.asarray(values, float)
        fixed = np.asarray(fixed, int)
        U = np.zeros(2 * self.n) if U0 is None else np.array(U0, float)
        U[fixed] = values[0]
        state = self.init_state() if state0 is None else np.array(state0, float)
        reactions = reactions or {}
        track = track or {}
        out = {name: np.zeros(len(t)) for name in reactions}
        out.update({"track_" + name: np.zeros(len(t)) for name in track})
        out.update(newton=np.zeros(len(t), int), cuts=np.zeros(len(t), int))
        for name in INFO_NAMES:
            out[name] = np.zeros(len(t))
        saved = {}
        timing = dict(eval=0.0, assemble=0.0, solve=0.0, iterations=0)
        dU_prev, dg_prev = None, None
        T0 = time.perf_counter()
        fe, _, inf = self.element_forces(U, U, state, 0.0)
        f = self.assemble_vector(fe)
        for k in range(len(t)):
            if k > 0:
                dg = values[k] - values[k - 1]
                pred = np.zeros_like(U)
                if dU_prev is not None and np.dot(dg_prev, dg_prev) > 0:
                    pred = (np.dot(dg, dg_prev) / np.dot(dg_prev, dg_prev)) * dU_prev
                U_new, state_new, f, inf, it, cuts = self._advance(U, state, t[k - 1], t[k], values[k - 1], values[k],
                                                                   fixed, pred, rtol, timing, max_cut)
                dU_prev, dg_prev = U_new - U, dg
                U, state = U_new, state_new
                out["newton"][k], out["cuts"][k] = it, cuts
            for name, d in reactions.items():
                out[name][k] = f[np.asarray(d, int)].sum()
            for name, d in track.items():
                out["track_" + name][k] = U[np.asarray(d, int)].mean()
            for j, name in enumerate(INFO_NAMES):
                out[name][k] = inf[:, j].max()
            if k in save_at:
                saved[k] = dict(U=U.copy(), state=state.copy(), info=inf.copy())
            if verbose and (k % max(1, len(t) // 10) == 0):
                print(f"   step {k}/{len(t) - 1}, t {t[k]:.3f}, Newton {out['newton'][k]}", flush=True)
        out["saved"] = saved
        out["U"], out["state"] = U, state
        out["timing"] = dict(timing, total=time.perf_counter() - T0)
        return out

    def _advance(self, U, state, ta, tb, ga, gb, fixed, pred, rtol, timing, max_cut, depth=0):
        try:
            Un, st, f, inf, it = self.solve_step(U + pred, U, state, tb - ta, fixed, gb, rtol=rtol, timing=timing)
            return Un, st, f, inf, it, 0
        except RuntimeError:
            if depth >= max_cut:
                raise
        tm, gm = 0.5 * (ta + tb), 0.5 * (ga + gb)
        U1, s1, _, _, it1, c1 = self._advance(U, state, ta, tm, ga, gm, fixed, 0.5 * pred, rtol, timing, max_cut,
                                              depth + 1)
        U2, s2, f, inf, it2, c2 = self._advance(U1, s1, tm, tb, gm, gb, fixed, U1 - U, rtol, timing, max_cut,
                                                depth + 1)
        return U2, s2, f, inf, it1 + it2, 1 + c1 + c2


# ======================================================================================================================
# Load programs and boundary conditions of the homogeneous tests
# ======================================================================================================================
def load_program(targets, rate, dlam=None, n_leg=None, h_min=H_MIN, ratio=RATIO):
    """Piecewise-linear stretch program through `targets` (e.g. [1, 1.5, 1]) at |d lam / dt| = rate (the engineering
    clock of ls_models.clock). Each leg has steps of dlam (or n_leg equal steps), preceded at the start of the leg
    (t = 0 and every reversal) by geometric steps growing by `ratio` from h_min seconds. Returns (lam, t, indices of
    the leg ends)."""
    targets = [float(v) for v in targets]
    lam, ends = [targets[0]], [0]
    for a, b in zip(targets[:-1], targets[1:]):
        L = abs(b - a)
        d = L / n_leg if dlam is None else float(dlam)
        s, tot, h = [], 0.0, h_min * rate
        while h_min > 0 and h < d and tot + h < L:
            s.append(h)
            tot += h
            h *= ratio
        m = max(1, int(math.ceil((L - tot) / d - 1e-9)))
        s += [(L - tot) / m] * m
        leg = a + math.copysign(1.0, b - a) * np.cumsum(s)
        leg[-1] = b
        lam.extend(leg.tolist())
        ends.append(len(lam) - 1)
    lam = np.asarray(lam)
    return lam, LM.clock(lam, rate), np.asarray(ends)


def edges(X, tol=1e-9):
    x, y = X[:, 0], X[:, 1]
    return dict(left=np.where(np.abs(x - x.min()) < tol)[0], right=np.where(np.abs(x - x.max()) < tol)[0],
                bottom=np.where(np.abs(y - y.min()) < tol)[0], top=np.where(np.abs(y - y.max()) < tol)[0])


def _unique_fixed(fixed, vals):
    keep = np.sort(np.unique(fixed, return_index=True)[1])
    return fixed[keep], vals[:, keep]


def bc_uniaxial(X, lam):
    """Uniaxial stress along x: u1 = 0 on the left edge, u2 = 0 on the bottom edge (symmetry lines), u1 = (lam - 1) Lx
    on the right edge; the top edge and the lateral motion of the right edge are free. Returns (fixed dofs, values
    (len(lam), n_fixed), x-dofs of the right edge (reaction), height)."""
    e = edges(X)
    Lx, Ly = np.ptp(X[:, 0]), np.ptp(X[:, 1])
    fixed = np.concatenate([2 * e["left"], 2 * e["bottom"] + 1, 2 * e["right"]])
    lam = np.atleast_1d(lam)
    vals = np.zeros((len(lam), len(fixed)))
    vals[:, -len(e["right"]):] = (lam[:, None] - 1.0) * Lx
    fixed, vals = _unique_fixed(fixed, vals)
    return fixed, vals, 2 * e["right"], Ly


def bc_plane_strain(X, lam):
    """Plane strain in the plate's plane (the channel die with a free face): u2 = 0 at every node (lam2 = 1, free
    thickness lam3 = 1 / lam1), u1 = 0 on the left edge, u1 = (lam - 1) Lx on the right edge."""
    e = edges(X)
    Lx, Ly = np.ptp(X[:, 0]), np.ptp(X[:, 1])
    n = len(X)
    fixed = np.concatenate([2 * np.arange(n) + 1, 2 * e["left"], 2 * e["right"]])
    lam = np.atleast_1d(lam)
    vals = np.zeros((len(lam), len(fixed)))
    vals[:, -len(e["right"]):] = (lam[:, None] - 1.0) * Lx
    return fixed, vals, 2 * e["right"], Ly


def bc_equibiaxial(X, lam):
    """Equibiaxial stretch: symmetry on the left and bottom edges, u1 = (lam - 1) Lx on the right edge and
    u2 = (lam - 1) Ly on the top edge."""
    e = edges(X)
    Lx, Ly = np.ptp(X[:, 0]), np.ptp(X[:, 1])
    lam = np.atleast_1d(lam)
    fixed = np.concatenate([2 * e["left"], 2 * e["bottom"] + 1, 2 * e["right"], 2 * e["top"] + 1])
    vals = np.zeros((len(lam), len(fixed)))
    nr, nt = len(e["right"]), len(e["top"])
    vals[:, -(nr + nt):-nt] = (lam[:, None] - 1.0) * Lx
    vals[:, -nt:] = (lam[:, None] - 1.0) * Ly
    fixed, vals = _unique_fixed(fixed, vals)
    return fixed, vals, 2 * e["right"], Ly
