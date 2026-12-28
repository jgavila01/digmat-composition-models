"""Plane-strain finite elements with the trained visco model: the FE core (fem_core.py, read only) for a part held
between two parallel walls (channel die), lam3 = 1. Written for the channel-die tests of the printed crown disks
(crown_channel.py). An evaluation tool: nothing is trained.

Why a new element. In plane stress (fem_core) incompressibility is exact through the free thickness, lam3 = 1 / det F2.
With lam3 = 1 the constraint acts in the plane, det F2 = 1, and Q1 displacement elements lock. The standard remedy is
used: the mean-dilatation (Q1-P0) formulation of Simo, Taylor and Pister (1985) with a volumetric penalty.

Formulation
  F = [[F2, 0], [0, 1]],  J = det F2.
  Isochoric part: Fb2 = J^(-1/3) F2, Fb33 = J^(-1/3) = 1 / det Fb2. This is exactly the plane-stress kinematics of
    fem_core evaluated at Fb2 (its lam3 = 1 / det of the in-plane gradient), so the validated material point
    (fem_core.make_point: branches A, B, C, SDIRK2 substeps, local Newton, saturation) is called unchanged with Fb2.
    The internal variables Cv^-1 of B and C belong to the isochoric deformation.
  The material point returns the incompressible stress with sigma_33 = 0 in every branch, sb2 (2 x 2). Its 3D
    deviatoric part is the isochoric Kirchhoff stress: tau_dev,2 = sb2 - (tr sb2 / 3) I2, tau_dev,33 = -tr sb2 / 3.
  Volumetric part, per element: theta_e = current area / reference area (exact with 2 x 2 Gauss points),
    p_e = kappa_e (theta_e - 1) (Cauchy pressure, positive in tension; energy kappa / 2 (theta - 1)^2 per unit
    reference volume). Kirchhoff stress tau = tau_dev + p_e J I.
  In-plane first Piola P2 = (tau_dev,2 + p_e J I2) F2^-T; out-of-plane (wall) stress sigma_33 = (tau_dev,33 + p_e J) / J.
  f_e = sum_gp P2 : dN/dX w (w = detJ t0). The volumetric part of f_e is p_e d(current volume)/du.
  Tangent: the deviatoric part by jax.jacfwd of P2_dev(F2) through the whole Gauss-point update (as fem_core); the
    volumetric part by jax.jacfwd of the element's volumetric force (it couples the element's Gauss points through
    theta_e).
  Penalty: one kappa for the mesh, KAPPA_FACTOR x max E0 / 3 over the materials of the table (E0 =
    MaterialTable.small_strain_modulus, the instantaneous small-strain Young's modulus of the trained model, all
    branches unrelaxed: A30 25, A60 135, A70 153, A95 62 MPa with AB springs; A30 19.5, A60 3.7, A70 4.0, A95 29.5 MPa
    with NODE springs; 27 Dec 2026, branch A of the P_z head and A60 at its own P = 86.8 in every branch). The
    incompressible limit is KAPPA_FACTOR -> infinity; the checks below measure the penalty error.
  The saturation of B and C (fem_core, invariant form) takes the out-of-plane direction as its reference, as in plane
    stress; the reference plane-strain test (ls_models, mode "plane_strain") takes its free face. The two differ only
    through the nonlinearity of tanh, which is negligible at these stresses (max |T| / P_SCALE is reported).

Checks (python fem_planestrain.py --check; written to results/channel/checks_planestrain.txt)
  (1) Homogeneous plane strain on the distorted 3 x 2 patch of fem_checks.py, lateral face free: compression to lam 0.7
      and back at 0.01 /s (A30, A60, A70, A95) against ls_models.simulate (Radau) in mode "plane_strain", whose free
      face plays the role of the free in-plane edge and whose constrained direction that of the walls: P11 = P11 and
      sigma_33 (FE) = P22 (reference, lam2 = 1). Also the homogeneity of the patch and max |theta - 1|.
  (2) Penalty study: KAPPA_FACTOR = 1e3, 1e4, 1e5 on (1).
  (3) Element tangent against central differences of f_e (distorted patch, mixed materials, after a non-homogeneous
      history).

Usage
  import fem_core as FC, fem_planestrain as PE
  tab = FC.MaterialTable("AB", ["A30 Black", "A95 Grey"])
  fe = PE.PlaneStrainFE(X, conn, mat_elem, tab, thickness=10.5)   # then as fem_core.PlaneStressFE
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import fem_core as FC  # noqa: E402

jax, jnp, spla = FC.jax, FC.jnp, FC.spla
KAPPA_FACTOR = 1e4          # kappa = KAPPA_FACTOR x max E0 / 3 (checks: penalty study)
# Newton tolerance relative to the reaction scale (fem_core: 1e-10). The penalty raises the round-off floor of the
# residual to about eps x kappa / mu of the reaction (1.5e-11 N on the 3 x 2 mm patch of A30 with the factor 1e4), so
# the equilibrium is iterated to 1e-8 of the reaction instead.
RTOL = 1e-8
LS_MAX = 6                  # halvings of a Newton correction in the line search (solve_step)
OUT = HERE / "results" / "channel"


# ======================================================================================================================
# Kernel and finite elements
# ======================================================================================================================
def _det(F):
    return F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]


class PlaneStrainKernel:
    """Jitted element routines of the mean-dilatation plane-strain element for one MaterialTable (mesh arrays, per-point
    parameters and the per-element penalty are arguments)."""

    def __init__(self, table, n_sub=FC.N_SUB, scheme="sdirk2", n_local=FC.N_LOCAL, saturate=True):
        self.table = table
        self.fns = FC.make_point(table, n_sub, scheme, n_local, saturate)
        self.n_sub, self.scheme, self.n_local, self.saturate = n_sub, scheme, n_local, saturate
        point = self.fns.point

        def iso(F2):
            return F2 * _det(F2) ** (-1.0 / 3.0)

        def point_dev(F2, F2n, state, prm, dt):
            """Deviatoric in-plane first Piola stress (2, 2) and (new state, info, tau_dev (11, 22, 12, 33))."""
            Fb = iso(F2)
            Pb, st, inf = point(iso(F2n), Fb, state, prm, dt)
            sb = Pb @ Fb.T                                    # isochoric Cauchy = Kirchhoff, own sigma_33 = 0
            m = (sb[0, 0] + sb[1, 1]) / 3.0
            td = sb - m * jnp.eye(2)
            Finv, _ = FC._inv2(F2)
            Pd = td @ Finv.T
            return Pd, (Pd, st, inf, jnp.stack([td[0, 0], td[1, 1], 0.5 * (td[0, 1] + td[1, 0]), -m]))

        def vol_parts(Ue, dNdX, w):
            """g_e = d(current volume)/du (8,) and theta_e = current / reference volume of one element."""
            F = jnp.eye(2)[None] + jnp.einsum("ai,gaj->gij", Ue.reshape(4, 2), dNdX)
            theta = jnp.sum(_det(F) * w) / jnp.sum(w)
            cof = jnp.stack([jnp.stack([F[:, 1, 1], -F[:, 1, 0]], -1), jnp.stack([-F[:, 0, 1], F[:, 0, 0]], -1)], -2)
            return jnp.einsum("gij,gaj,g->ai", cof, dNdX, w).reshape(8), theta

        dev_v = jax.vmap(lambda F2, F2n, st, prm, dt: point_dev(F2, F2n, st, prm, dt)[1], in_axes=(0, 0, 0, 0, None))
        dev_jac_v = jax.vmap(jax.jacfwd(point_dev, argnums=0, has_aux=True), in_axes=(0, 0, 0, 0, None))
        vol_v = jax.vmap(vol_parts)
        # dg_e/du: constant in plane strain (the cofactor of a 2 x 2 matrix is linear in it)
        geo_v = jax.vmap(jax.jacfwd(lambda Ue, dNdX, w: vol_parts(Ue, dNdX, w)[0]))

        def gauss_F(Ue, dNdX):
            u = Ue.reshape(-1, 4, 2)
            return (jnp.eye(2)[None, None] + jnp.einsum("eai,egaj->egij", u, dNdX)).reshape(-1, 2, 2)

        def forces(Ue, Uen, state, dt, dNdX, wdet, prm, kappa):
            Pd, st, inf, _ = dev_v(gauss_F(Ue, dNdX), gauss_F(Uen, dNdX), state, prm, dt)
            fd = jnp.einsum("egij,egaj,eg->eai", Pd.reshape(-1, 4, 2, 2), dNdX, wdet).reshape(-1, 8)
            g, th = vol_v(Ue, dNdX, wdet)
            return fd + (kappa * (th - 1.0))[:, None] * g, st, inf

        def forces_parts(Ue, Uen, state, dt, dNdX, wdet, prm, kappa):
            """Element forces (penalty pressure), the deviatoric tangent, g_e and theta_e."""
            A, (Pd, st, inf, _) = dev_jac_v(gauss_F(Ue, dNdX), gauss_F(Uen, dNdX), state, prm, dt)
            fd = jnp.einsum("egij,egaj,eg->eai", Pd.reshape(-1, 4, 2, 2), dNdX, wdet).reshape(-1, 8)
            kd = jnp.einsum("egaj,egijkl,egbl,eg->eaibk", dNdX, A.reshape(-1, 4, 2, 2, 2, 2), dNdX, wdet)
            g, th = vol_v(Ue, dNdX, wdet)
            return fd + (kappa * (th - 1.0))[:, None] * g, kd.reshape(-1, 8, 8), g, th, st, inf

        def fields(Ue, Uen, state, dt, dNdX, wdet, prm, kappa):
            F = gauss_F(Ue, dNdX)
            Pd, st, inf, td = dev_v(F, gauss_F(Uen, dNdX), state, prm, dt)
            _, th = vol_v(Ue, dNdX, wdet)
            return F, Pd, st, inf, td, jnp.stack([kappa * (th - 1.0), th], -1)

        self.forces = jax.jit(forces)
        self.forces_parts = jax.jit(forces_parts)
        self.fields = jax.jit(fields)
        self.theta = jax.jit(lambda Ue, dNdX, w: vol_v(Ue, dNdX, w)[1])
        self.geometric = jax.jit(geo_v)


class PlaneStrainFE(FC.PlaneStressFE):
    """Q1-P0 mean-dilatation plane-strain FE model (lam3 = 1) with the visco material; the interface of
    fem_core.PlaneStressFE (solve_step, run, ...). thickness = the out-of-plane depth between the walls."""

    def __init__(self, X, conn, mat_elem, table, kernel=None, thickness=1.0, kappa_factor=KAPPA_FACTOR,
                 **kernel_options):
        kernel = kernel if kernel is not None else PlaneStrainKernel(table, **kernel_options)
        super().__init__(X, conn, mat_elem, table, kernel=kernel, thickness=thickness)
        self.kappa_factor = float(kappa_factor)
        # one penalty for the whole mesh, from the stiffest material of the table: with a per-element kappa the A95
        # crown (E0 = 62 MPa) would be less incompressible than an A70 crown (E0 = 153 MPa, its fast branch C)
        self.kappa = np.full(self.ne, self.kappa_factor * float(np.max(table.small_strain_modulus())) / 3.0)
        self._kappa = jnp.asarray(self.kappa)
        self.V0 = np.asarray(self._wdet).reshape(self.ne, 4).sum(1)       # reference volume of each element
        self.G = np.asarray(self.kernel.geometric(jnp.zeros((self.ne, 8)), self._dNdX, self._wdet))   # dg_e/du
        self.wall_tau, self.wall_slip = 0.0, 0.0

    # ---- friction with the walls (optional; off unless set_wall_friction is called) ---------------------------------
    # Tresca friction with elastic slip, the two faces on the channel walls, smeared over the depth t as an in-plane
    # body force. At every Gauss point a stick point s (the in-plane displacement where the faces are anchored to the
    # walls; stored after the 8 material columns of the state) and the trial shear stress t_tr = k (u - s), k = tau0 /
    # u_e: if |t_tr| <= tau0 the faces stick (t = t_tr, s unchanged), else they slide (t = tau0 t_tr / |t_tr|, s moves
    # to u - t / k): a return map, like 1D plasticity. The body force b = -(2 / t) t (two faces); u_e is the small
    # elastic slip before sliding. Rate independent: no velocity, no dependence on the step size.
    @property
    def wall_on(self):
        return self.wall_tau > 0.0

    def set_wall_friction(self, tau0, slip=1e-2):
        """tau0 [MPa]: the shear stress at which the faces slide on the walls; slip [mm]: the elastic slip u_e."""
        self.wall_tau, self.wall_slip = float(tau0), float(slip)

    def init_state(self):
        st = FC.init_state(self.ngp)
        return np.concatenate([st, np.zeros((self.ngp, 2))], 1) if self.wall_on else st

    def _friction(self, U, slip_n, tangent=True):
        """Element forces (E, 8), tangents (E, 8, 8) and the new stick points (ngp, 2) of the wall friction at U, from
        the stick points slip_n (ngp, 2) of t_n."""
        k = self.wall_tau / self.wall_slip
        c = (2.0 / self.thickness) * np.asarray(self._wdet).reshape(self.ne, 4)          # 2 W / t = 2 detJ (E, 4)
        u = np.einsum("ga,eai->egi", FC.NSH, U[self.dofs].reshape(self.ne, 4, 2))         # (E, 4, 2)
        ttr = k * (u - slip_n.reshape(self.ne, 4, 2))
        r = np.sqrt((ttr ** 2).sum(-1))
        stick = r <= self.wall_tau
        scale = np.where(stick, 1.0, self.wall_tau / np.where(stick, 1.0, r))
        t = ttr * scale[..., None]
        slip = (u - t / k).reshape(-1, 2)
        f = np.einsum("ga,eg,egi->eai", FC.NSH, c, t).reshape(self.ne, 8)
        if not tangent:
            return f, None, slip
        n = ttr / np.where(r > 0, r, 1.0)[..., None]
        eye = np.eye(2)[None, None]
        D = k * scale[..., None, None] * (eye - np.where(stick, 0.0, 1.0)[..., None, None] * n[..., :, None] * n[..., None, :])
        kf = np.einsum("ga,gb,eg,egij->eaibj", FC.NSH, FC.NSH, c, D).reshape(self.ne, 8, 8)
        return f, kf, slip

    def friction_energy(self, U, state, state_n):
        """(energy dissipated by sliding over the step from state_n to state, elastic energy of the stick springs at
        state) [mJ]: sum over the Gauss points of 2 W / t (t . (s - s_n)) and of 2 W / t |t|^2 / (2 k)."""
        if not self.wall_on:
            return 0.0, 0.0
        k = self.wall_tau / self.wall_slip
        c = (2.0 / self.thickness) * np.asarray(self._wdet).reshape(-1)
        u = np.einsum("ga,eai->egi", FC.NSH, U[self.dofs].reshape(self.ne, 4, 2)).reshape(-1, 2)
        s, s_n = state[:, 8:10], state_n[:, 8:10]
        t = k * (u - s)
        return float(np.sum(c * (t * (s - s_n)).sum(-1))), float(np.sum(c * (t ** 2).sum(-1) / (2.0 * k)))

    def element_forces(self, U, Un, state, dt):
        fe, st, inf = self.kernel.forces(jnp.asarray(U[self.dofs]), jnp.asarray(Un[self.dofs]),
                                         jnp.asarray(state[:, :8]), float(dt), self._dNdX, self._wdet, self._prm,
                                         self._kappa)
        fe, st = np.asarray(fe), np.asarray(st)
        if self.wall_on:
            f, _, slip = self._friction(U, state[:, 8:10], tangent=False)
            fe, st = fe + f, np.concatenate([st, slip], 1)
        return fe, st, np.asarray(inf)

    def element_parts(self, U, Un, state, dt):
        out = [np.asarray(v) for v in self.kernel.forces_parts(jnp.asarray(U[self.dofs]), jnp.asarray(Un[self.dofs]),
                                                               jnp.asarray(state[:, :8]), float(dt), self._dNdX,
                                                               self._wdet, self._prm, self._kappa)]
        if self.wall_on:                                      # wall friction: forces, tangent and new stick points
            f, kf, slip = self._friction(U, state[:, 8:10])
            out[0], out[1], out[4] = out[0] + f, out[1] + kf, np.concatenate([out[4], slip], 1)
        return out

    def volumetric_tangent(self, kd, g, p):
        """Element tangents: deviatoric + kappa / V0 g g^T + p dg/du (p: the element pressure of the iteration)."""
        return kd + (self.kappa / self.V0)[:, None, None] * g[:, :, None] * g[:, None, :] + p[:, None, None] * self.G

    def element_forces_tangents(self, U, Un, state, dt):
        """Element forces and the consistent tangent of the penalty form (p = kappa (theta - 1))."""
        fe, kd, g, th, st, inf = self.element_parts(U, Un, state, dt)
        return fe, self.volumetric_tangent(kd, g, self.kappa * (th - 1.0)), st, inf

    def solve_step(self, U0, Un, state_n, dt, fixed, values, rtol=RTOL, max_it=25, timing=None, history=None):
        """Equilibrium at t_n + dt (the interface of fem_core.PlaneStressFE.solve_step), by Newton's method on the
        mixed form: the element pressures are unknowns of the iteration (statically condensed), started at the
        converged pressures of t_n and updated by their linearization, p <- kappa (theta - 1) + kappa / V0 g . dU_e.
        The converged solution is that of the penalty form; the iterates are not: with the penalty pressure
        kappa (theta(U) - 1) in the geometric term, the large volumetric residual that the predictor leaves near the
        contact (it scales with kappa) spoils the first Newton directions and can invert elements. A correction whose
        residual is not finite is halved (at most LS_MAX times). Returns (U, state, nodal forces, info, element
        evaluations - 1)."""
        U = np.array(U0, float)
        U[fixed] = values
        free = self._free(fixed)
        n_eval = 0
        p = self.kappa * (np.asarray(self.kernel.theta(jnp.asarray(Un[self.dofs]), self._dNdX, self._wdet)) - 1.0)

        def evaluate(Ut):
            nonlocal n_eval
            n_eval += 1
            t0 = time.perf_counter()
            fe, kd, g, th, st, inf = self.element_parts(Ut, Un, state_n, dt)
            if timing is not None:
                timing["eval"] += time.perf_counter() - t0
            f = self.assemble_vector(fe)
            r = float(np.linalg.norm(f[free], np.inf))
            return [f, kd, g, th, st, inf, r if np.isfinite(r) else np.inf]

        f, kd, g, th, st, inf, res = evaluate(U)
        tol = np.nan
        for it in range(max_it + 1):
            tol = rtol * max(float(np.linalg.norm(f[fixed], np.inf)), 1e-3 * self.f_scale)
            if history is not None:
                history.append((res, tol))
            if res <= tol:
                return U, st, f, inf, n_eval - 1
            if not np.isfinite(res) or it == max_it:
                break
            t2 = time.perf_counter()
            K = self.assemble_matrix(self.volumetric_tangent(kd, g, p))
            dU = np.zeros_like(U)
            dU[free] = spla.spsolve(K[free][:, free].tocsc(), -f[free])
            if timing is not None:
                timing["solve"] += time.perf_counter() - t2
                timing["iterations"] += 1
            dp = (self.kappa / self.V0) * np.einsum("ea,ea->e", g, dU[self.dofs])
            p_lin = self.kappa * (th - 1.0)
            alpha = 1.0
            for ls in range(LS_MAX + 1):
                cand = evaluate(U + alpha * dU)
                if np.isfinite(cand[-1]):
                    break
                alpha *= 0.5
            if not np.isfinite(cand[-1]):
                break
            U = U + alpha * dU
            p = p_lin + alpha * dp
            f, kd, g, th, st, inf, res = cand
        raise RuntimeError(f"Newton did not converge (residual {res:.3e}, tolerance {tol:.3e})")

    def run(self, *args, rtol=RTOL, **kw):
        return super().run(*args, rtol=rtol, **kw)

    def pressure(self, U):
        """(p_e, theta_e) per element (p_e = kappa (theta_e - 1), the converged pressure)."""
        th = np.asarray(self.kernel.theta(jnp.asarray(U[self.dofs]), self._dNdX, self._wdet))
        return self.kappa * (th - 1.0), th

    def volumetric_energy(self, U):
        """sum_e kappa / 2 (theta_e - 1)^2 x reference volume [mJ]."""
        _, th = self.pressure(U)
        return float(np.sum(0.5 * self.kappa * (th - 1.0) ** 2 * self.V0))

    def gauss_fields(self, U, Un, state_n, dt):
        """(F2, P2, Cauchy sigma2, new state, info, sigma_33, p_e per Gauss point, theta_e per Gauss point)."""
        F, Pd, st, inf, td, pt = self.kernel.fields(jnp.asarray(U[self.dofs]), jnp.asarray(Un[self.dofs]),
                                                    jnp.asarray(state_n[:, :8]), float(dt), self._dNdX, self._wdet,
                                                    self._prm, self._kappa)
        F, td, pt = np.asarray(F), np.asarray(td), np.asarray(pt)
        p, th = np.repeat(pt[:, 0], 4), np.repeat(pt[:, 1], 4)
        sig, s33, P = plane_strain_stress(F, td, p)
        return F, P, sig, np.asarray(st), np.asarray(inf), s33, p, th


def plane_strain_stress(F, tdev, p):
    """Cauchy stress in plane (g, 2, 2), sigma_33 (g,) and first Piola P2 from F2, the deviatoric Kirchhoff stress
    (11, 22, 12, 33) and the element pressure at the Gauss points."""
    J = _det(F)
    tau = np.stack([np.stack([tdev[:, 0] + p * J, tdev[:, 2]], -1), np.stack([tdev[:, 2], tdev[:, 1] + p * J], -1)], -2)
    sig = tau / J[:, None, None]
    P = np.einsum("gij,gkj->gik", tau, np.linalg.inv(F))
    return sig, (tdev[:, 3] + p * J) / J, P


def deviatoric_from_isochoric(sb):
    """tau_dev (11, 22, 12, 33) from the isochoric in-plane stress with own sigma_33 = 0, sb (g, 3) = (11, 22, 12)."""
    m = (sb[:, 0] + sb[:, 1]) / 3.0
    return np.stack([sb[:, 0] - m, sb[:, 1] - m, sb[:, 2], -m], -1)


# ======================================================================================================================
# Checks
# ======================================================================================================================
def _patch_mesh():
    """fem_checks._patch_mesh: 3 x 2 Q1 elements on [0, 3] x [0, 2] mm with the two interior nodes moved."""
    X, conn = FC.rect_mesh(3, 2, 3.0, 2.0)
    X[5] += [0.15, -0.10]
    X[6] += [-0.10, 0.12]
    return X, conn


def check_homogeneous(spring, material, kappa_factor, lam_min=0.7, rate=0.01, n_leg=100, kernel=None, table=None):
    """Plane strain (walls) on the distorted patch, lateral edge free, against ls_models.simulate(mode
    "plane_strain"). Returns a dict of errors and the curves."""
    X, conn = _patch_mesh()
    table = table or FC.MaterialTable(spring, [material])
    fe = PlaneStrainFE(X, conn, 0, table, kernel=kernel, kappa_factor=kappa_factor)
    lam, t, ends = FC.load_program([1.0, lam_min, 1.0], rate, n_leg=n_leg)
    fixed, vals, rdofs, H = FC.bc_uniaxial(X, lam)
    save = tuple(range(len(t)))
    T0 = time.perf_counter()
    out = fe.run(t, fixed, vals, reactions={"right": rdofs}, save_at=save)
    wall = time.perf_counter() - T0
    P11 = out["right"] / (H * fe.thickness)
    s33, hom, th_dev, lam2 = np.zeros(len(t)), 0.0, 0.0, np.zeros(len(t))
    for k in range(1, len(t)):
        sv, sp = out["saved"][k], out["saved"][k - 1]
        F, P, sig, st, inf, s3, p, th = fe.gauss_fields(sv["U"], sp["U"], sp["state"], t[k] - t[k - 1])
        s33[k] = s3.mean()
        hom = max(hom, float(np.abs(F - F.mean(0)).max()))
        th_dev = max(th_dev, float(np.abs(th - 1.0).max()))
        lam2[k] = F[:, 1, 1].mean()
    model = FC._model(spring, material)
    ref = FC.LM.simulate(model, lam, t, "plane_strain", rtol=1e-11, atol=1e-13)
    scale = np.abs(ref["P_total"]).max()
    e11 = np.abs(P11 - ref["P_total"]).max() / scale
    e33 = np.abs(s33[1:] - ref["P22_total"][1:]).max() / np.abs(ref["P22_total"]).max()
    return dict(material=material, spring=spring, kappa_factor=kappa_factor, err_P11=e11, err_s33=e33, hom=hom,
                theta_dev=th_dev, lam2_err=float(np.abs(lam2[1:] - 1.0 / lam[1:]).max()), steps=len(t) - 1,
                newton_max=int(out["newton"].max()), cuts=int(out["cuts"].sum()), T_over_PS=float(out["T_over_PS"].max()),
                res=float(max(out["res_B"].max(), out["res_C"].max())), wall=wall, lam=lam, t=t, P11=P11,
                P11_ref=ref["P_total"], s33=s33, s33_ref=ref["P22_total"], peak=float(scale))


def check_tangent(spring, h=1e-6, seed=0):
    """Element tangent against central differences of f_e on the distorted patch (A30 / A70 / A95 elements), after a
    few steps of a non-homogeneous history. Returns the largest |K - K_fd| / max |K| over the elements."""
    X, conn = _patch_mesh()
    table = FC.MaterialTable(spring, ["A30 Black", "A70 Black", "A95 Grey"])
    fe = PlaneStrainFE(X, conn, np.array([0, 1, 2, 2, 1, 0]), table)
    rng = np.random.default_rng(seed)
    U, state = np.zeros(2 * fe.n), fe.init_state()
    dU = 0.02 * rng.standard_normal(2 * fe.n)
    for k in range(5):                                   # a non-homogeneous history with viscous flow
        Un = U.copy()
        U = U + dU
        _, state, _ = fe.element_forces(U, Un, state, 1.0)
    Un, U1 = U.copy(), U + 0.5 * dU
    fe0, ke, _, _ = fe.element_forces_tangents(U1, Un, state, 0.5)
    err = 0.0
    for d in range(2 * fe.n):
        e = np.zeros(2 * fe.n)
        e[d] = h
        fp, _, _ = fe.element_forces(U1 + e, Un, state, 0.5)
        fm, _, _ = fe.element_forces(U1 - e, Un, state, 0.5)
        col = (fp - fm) / (2 * h)                       # (ne, 8): derivative of every element force wrt dof d
        for el in range(fe.ne):
            loc = np.where(fe.dofs[el] == d)[0]
            if len(loc):
                err = max(err, float(np.abs(col[el] - ke[el][:, loc[0]]).max()))
    return err / float(np.abs(ke).max())


def run_checks(spring="AB"):
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"Plane-strain (channel-die) element checks, fem_planestrain.py, springs {spring}; written "
             f"{time.strftime('%Y-%m-%d %H:%M')}"]
    w = lines.append
    w("(1) homogeneous plane strain on the distorted 3 x 2 patch, lateral edge free, lam 1 -> 0.7 -> 1 at 0.01 /s, "
      "100 steps per leg; reference ls_models.simulate mode plane_strain (Radau, rtol 1e-11); errors relative to the "
      "largest |P| of the reference")
    curves = {}
    for mat in ("A30 Black", "A60 Black", "A70 Black", "A95 Grey"):
        table = FC.MaterialTable(spring, [mat])
        kern = PlaneStrainKernel(table)
        for kf in (1e3, 1e4, 1e5):
            r = check_homogeneous(spring, mat, kf, kernel=kern, table=table)
            curves[(mat, kf)] = r
            w(f"   {mat:9s} kappa factor {kf:7.0e}: P11 {r['err_P11']:.2e}, sigma_33 vs P22 {r['err_s33']:.2e}; "
              f"max |theta - 1| {r['theta_dev']:.1e}; lam2 - 1/lam1 {r['lam2_err']:.1e}; homogeneity |F - mean F| "
              f"{r['hom']:.1e}; peak |P11| {r['peak']:.4f} MPa; Newton max {r['newton_max']}, cuts {r['cuts']}; "
              f"local residual {r['res']:.1e}; max |T|/P_SCALE {r['T_over_PS']:.4f}; {r['wall']:.1f} s")
            print(lines[-1], flush=True)
    t0 = time.perf_counter()
    et = check_tangent(spring)
    w(f"(3) element tangent vs central differences (h 1e-6; A30/A70/A95 patch after a non-homogeneous history): "
      f"max |K - K_fd| / max |K| = {et:.2e} ({time.perf_counter() - t0:.0f} s)")
    print(lines[-1], flush=True)
    path = OUT / f"checks_planestrain_{spring}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez_compressed(OUT / f"checks_planestrain_{spring}.npz",
                        **{f"{m.split()[0]}_{kf:.0e}_{k}": v[k] for (m, kf), v in curves.items()
                           for k in ("lam", "t", "P11", "P11_ref", "s33", "s33_ref")})
    print(f"written {path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--spring", default="AB", choices=("AB", "NODE"))
    a = ap.parse_args()
    if a.check:
        run_checks(a.spring)
