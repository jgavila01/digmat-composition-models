"""Multi-material demonstration of the FE core (fem_core.py, used unchanged): a printed plate whose voxels carry the
Columbia lion as an inlay of four compositions, pulled at 0.01 /s, unloaded at the same rate until the grip force is
zero, then held; AB springs and NODE springs; homogeneous plates (A30, A70, A95) as references.

24 Nov 2026. Not used in the paper: in this repository the file serves as a helper module of fem_crown.py (the lion
logo and the lion runs are not included). Nothing is trained.

What this file adds to fem_core.py (all of it new code here; fem_core is imported, not edited):
  geometry    the lion PNG (fem/geometry/columbia_lion.png, transparent background) -> four pixel classes (navy,
              light blue, white, transparent) by the nearest logo colour -> one class per voxel (Q1 element) by
              majority vote of 6 x 6 samples -> a composition per element (MAPPING: navy A95, light blue A30, white
              and the plate A70; the reason is written at MAPPING). Plate 40 x 60 mm, lion 30 mm wide, centred.
  grips       bottom edge clamped (u1 = u2 = 0 at every bottom node, a rigid grip); top edge in a rigid grip (u1 = 0,
              u2 = g(t) at every top node); the side edges are free
  program     g at d lam / dt = 0.01 /s (lam = 1 + g / H, the engineering clock) to lam = 1.25 with fem_core.load_program
              (its grading after t = 0 and the reversal); unloading at the same rate, stopped where the grip force
              crosses zero (regula falsi on the last step, |F| < 1e-9 of the peak); then the grip is HELD at that
              position for 60 s (steps from 1e-3 s growing by 1.25 up to 5 s)
  time        SDIRK2 with 8 substeps per load step (the validated setting of fem_core) and 50 regular steps per 0.25
              of stretch (half the validated 100; the n = 100 run of the AB inlay is the check)
  driver      fem_core.PlaneStressFE.solve_step for every step (the core's Newton), with the core's halving of a step
              whose Newton fails (at most 4 times); the residual of every Newton iteration is kept
  energy      per Gauss point and branch: the dissipation rate s : Dv = sqrt(2) phi tau^2 (the trained flow,
              Dv = phi s / sqrt 2) integrated in time by the trapezoid rule over every step -> dissipated energy
              density D_B, D_C [MPa = mJ/mm^3]; stored energies psi_A, psi_B, psi_C (closed form of the Pade
              inverse-Langevin springs, Gauss-Legendre quadrature of alpha / 2 for the NODE springs) -> the global
              energy balance  W_ext = int F dg  against  int (psi + D) dV  (a check of the dissipation maps)
  frames      U, element means (max principal Cauchy stress and log strain, D_B, D_C, viscous log stretches, I1e) at
              every whole second of the loading and unloading, at the peak, at zero force and at every other step of
              the hold (about 70 frames); Gauss-point Cauchy stress, Cv^-1 of B and C and D_B, D_C at every frame for
              the h1 inlay runs (the pair AB / NODE) and at the key frames (peak, zero force, end) for the others

Outputs (fem/results/): lion_<case>.npz (fields), lion_<case>_force.csv (force-displacement, one row per step),
lion_<case>_log.txt (run log). <case> = <plate>_<spring>_<mesh>[_<suffix>], e.g. inlay_NODE_h1, plateA95_AB_h1.

Usage (from loading_scenarios/fem):
  py -3.13 -B fem_lion.py --plate inlay --spring NODE --mesh h1            (the main NODE run)
  py -3.13 -B fem_lion.py --plate A95 --spring AB --mesh h1                (a homogeneous reference)
  py -3.13 -B fem_lion.py --plate inlay --spring AB --mesh h05             (finer mesh, lion resampled)
  py -3.13 -B fem_lion.py --plate inlay --spring AB --mesh h05sub          (finer mesh, h1 voxels split 2 x 2)
  py -3.13 -B fem_lion.py ... --n-sub 8 --n-leg 100 --suffix m8n100        (the validated time setting, a check)
  py -3.13 -B fem_lion.py ... --pilot 12                                   (12 steps, timing only, no output)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import fem_core as FC  # noqa: E402

jax, jnp = FC.jax, FC.jnp
LM, LN = FC.LM, FC.LN
RESULTS = HERE / "results"
LION_PNG = HERE / "geometry" / "columbia_lion.png"

# ---- plate, lion, load ---------------------------------------------------------------------------------------------
PLATE_W, PLATE_H = 40.0, 60.0       # mm (x across, y along the pull)
LION_W = 30.0                       # mm, width of the lion's bounding box (its height follows the logo, 35.0 mm)
THICK = 1.0                         # mm (forces are N per mm of thickness)
RATE = 0.01                         # /s, engineering rate of the global stretch lam = 1 + g / H
LAM_MAX = 1.25                      # global stretch at the peak
LAM_FLOOR = 0.95                    # the unloading leg is built down to here; it stops earlier, at zero force
HOLD = 60.0                         # s
HOLD_H0, HOLD_RATIO, HOLD_HMAX = 1e-3, 1.25, 5.0
FRAME_DT = 1.0                      # s, frame spacing in the loading and unloading
MESHES = {"h1": 1.0, "h05": 0.5, "h05sub": 0.5, "h2": 2.0}

# logo colours (the three opaque colours of the PNG) and the composition of each pixel class
CLASSES = ("matrix", "navy", "light", "white")
LOGO_RGB = {"navy": (24, 56, 99), "light": (153, 202, 234), "white": (255, 255, 255)}
# Mapping (decided on a full-cycle h2 pilot of both candidate plates, AB springs, 24 Nov): the plate (matrix) and the
# logo's white are A70, navy A95, light blue A30 -> the three compositions of the 23 Nov plane-strain and tension data
# and of the homogeneous references, and the material map reads as the printed logo on a white plate. With an A50
# plate the A95 lion stayed nearly rigid (mean max principal strain 0.017 at the peak; dissipation and residual strain
# only in the plate); with the A70 plate every composition enters its nonlinear viscous range (A95 0.058, A30 face
# 0.24, A70 plate 0.27) and the lion's mane shows in the dissipation map.
MAPPING = {"matrix": "A70 Black", "navy": "A95 Grey", "light": "A30 Black", "white": "A70 Black"}
SHORT = {"A30 Black": "A30", "A50 Black": "A50", "A70 Black": "A70", "A85 Grey": "A85", "A95 Grey": "A95"}
SQRT2 = math.sqrt(2.0)


# ======================================================================================================================
# Geometry
# ======================================================================================================================
def lion_classes():
    """Pixel classes of the logo (rows from the top): 0 matrix (transparent), 1 navy, 2 light blue, 3 white; and the
    opaque bounding box (r0, r1, c0, c1), inclusive."""
    from PIL import Image
    a = np.asarray(Image.open(LION_PNG).convert("RGBA")).astype(float)
    rgb, alpha = a[..., :3], a[..., 3]
    ref = np.array([LOGO_RGB[c] for c in CLASSES[1:]], float)
    d = ((rgb[..., None, :] - ref) ** 2).sum(-1)
    cls = 1 + d.argmin(-1)
    cls[alpha < 128] = 0
    rows, cols = np.where(cls > 0)
    return cls, (rows.min(), rows.max(), cols.min(), cols.max())


def voxel_classes(h, sub=6):
    """Class of every voxel of the h-mm grid over the plate (ny, nx; row 0 at the bottom): majority of sub x sub
    samples of the logo, which is centred in the plate with width LION_W."""
    cls, (r0, r1, c0, c1) = lion_classes()
    nx, ny = int(round(PLATE_W / h)), int(round(PLATE_H / h))
    s = LION_W / (c1 - c0 + 1)                         # mm per pixel
    lion_h = (r1 - r0 + 1) * s
    xL, yT = 0.5 * (PLATE_W - LION_W), 0.5 * (PLATE_H + lion_h)
    u = (np.arange(sub) + 0.5) / sub
    xs = (np.arange(nx)[:, None] + u[None, :]).ravel() * h          # sample x (nx * sub)
    ys = (np.arange(ny)[:, None] + u[None, :]).ravel() * h
    col = np.floor(c0 + (xs - xL) / s).astype(int)
    row = np.floor(r0 + (yT - ys) / s).astype(int)
    inside_c = (col >= c0) & (col <= c1)
    inside_r = (row >= r0) & (row <= r1)
    samp = np.zeros((len(ys), len(xs)), int)
    rr, cc = np.ix_(np.where(inside_r)[0], np.where(inside_c)[0])
    samp[rr, cc] = cls[row[rr], col[cc]]
    samp = samp.reshape(ny, sub, nx, sub).transpose(0, 2, 1, 3).reshape(ny, nx, sub * sub)
    counts = np.stack([(samp == k).sum(-1) for k in range(len(CLASSES))], -1)
    return counts.argmax(-1), dict(scale_mm_per_px=s, lion_h=lion_h, xL=xL, yT=yT)


def plate_layout(plate, mesh, matrix=None):
    """(X, conn, class per element, materials list, material index per element, geometry info)."""
    h = MESHES[mesh]
    nx, ny = int(round(PLATE_W / h)), int(round(PLATE_H / h))
    X, conn = FC.rect_mesh(nx, ny, PLATE_W, PLATE_H)
    mapping = dict(MAPPING)
    if matrix:
        mapping["matrix"] = matrix
    if plate == "inlay":
        if mesh == "h05sub":
            c1, info = voxel_classes(1.0)
            vc = np.kron(c1, np.ones((2, 2), int))
        else:
            vc, info = voxel_classes(h)
        mats = sorted({mapping[c] for c in CLASSES}, key=lambda m: FC.MATERIALS.index(m))
        cls_e = vc.ravel()
        mat_e = np.array([mats.index(mapping[CLASSES[k]]) for k in cls_e])
    else:
        name = {"A30": "A30 Black", "A50": "A50 Black", "A70": "A70 Black", "A85": "A85 Grey", "A95": "A95 Grey"}[plate]
        mats, cls_e, mat_e, info = [name], np.zeros(nx * ny, int), np.zeros(nx * ny, int), {}
        mapping = {"matrix": name}
    info.update(h=h, nx=nx, ny=ny, mapping=mapping)
    return X, conn, cls_e, mats, mat_e, info


def grips(X):
    """Rigid grips: bottom nodes u1 = u2 = 0; top nodes u1 = 0, u2 = g. Returns (fixed dofs, values(g), top y-dofs,
    bottom y-dofs)."""
    e = FC.edges(X)
    top, bot = e["top"], e["bottom"]
    fixed = np.concatenate([2 * bot, 2 * bot + 1, 2 * top, 2 * top + 1])
    nt = len(top)

    def values(g):
        v = np.zeros(len(fixed))
        v[-nt:] = g
        return v
    return fixed, values, 2 * top + 1, 2 * bot + 1


# ======================================================================================================================
# Branch quantities at the end of a step (dissipation rate, stresses, stored energies)
# ======================================================================================================================
def _linv(x):
    return x * (3.0 - x * x) / (1.0 - x * x)


def _psi_pade(I, mu, N, xmax):
    """Stored energy of the Pade inverse-Langevin spring with alpha = (mu / 3)(sqrt N / lc) Linv(min(lc / sqrt N,
    xmax)), alpha = 2 dW/dI1, from rest (I1 = 3): mu N [x^2 / 2 - ln(1 - x^2)] up to the clamp, linear in lc past it."""
    sqrtN = jnp.sqrt(jnp.maximum(N, 1.0))
    lc = jnp.sqrt(I / 3.0)

    def g(z):
        return 0.5 * z * z - jnp.log1p(-z * z)
    a = jnp.minimum(1.0 / sqrtN, xmax)
    b = jnp.minimum(lc / sqrtN, xmax)
    past = jnp.maximum(lc - jnp.maximum(1.0, xmax * sqrtN), 0.0)
    return mu * sqrtN * sqrtN * (g(b) - g(a)) + mu * sqrtN * _linv(xmax) * past


def make_branch_fn(table):
    """Jitted per-Gauss-point function q(F2, state, prm) -> (sigma total (3), sigma_B (3), sigma_C (3), tau_B, tau_C,
    phi_B, phi_C, d_B, d_C, I1e_B, I1e_C) and psi(F2, state, prm) -> (psi_A, psi_B, psi_C), both vmapped over points.
    The stresses are those of fem_core (branch Cauchy with the saturation in invariant form); d = sqrt(2) phi tau^2 is
    the dissipation rate s : Dv of the trained flow."""
    kind = table.spring
    phis = {br: FC.make_phi(table.shared["g" + br]) for br in ("B", "C")}
    anode = {br: FC.make_alpha_node(table.shared["f" + br]) for br in ("B", "C")} if kind == "NODE" else None
    glx, glw = (jnp.asarray(v) for v in np.polynomial.legendre.leggauss(16))

    def alpha(br, I1e, prm):
        if kind == "AB":
            return FC.alpha_AB(I1e, prm["mu" + br], prm["N" + br])
        return anode[br](I1e, prm["c" + br], prm["fb0" + br])

    def kin(F2, st):
        Finv, det = FC._inv2(F2)
        b33 = 1.0 / (det * det)
        b2 = F2 @ F2.T
        bes = []
        for k in range(2):
            ci = st[4 * k:4 * k + 4]
            Be = F2 @ FC._sym(ci[0], ci[1], ci[2]) @ F2.T
            bes.append((Be[0, 0], Be[1, 1], 0.5 * (Be[0, 1] + Be[1, 0]), b33 * ci[3], ci))
        return b2, b33, bes

    def q(F2, st, prm):
        b2, b33, bes = kin(F2, st)
        I1 = b2[0, 0] + b2[1, 1] + b33
        sig = FC.alpha_A_point(I1, prm) * (b2 - b33 * jnp.eye(2))
        L = FC.log_s2(*FC._comps(b2))
        Vh = FC._sym(*FC.exp_s2(*(0.25 * v for v in L)))
        Vhi = FC._sym(*FC.exp_s2(*(-0.25 * v for v in L)))
        out_s, taus, phs, ds, I1es = [], [], [], [], []
        for k, br in enumerate(("B", "C")):
            be11, be22, be12, be33, ci = bes[k]
            I1e = be11 + be22 + be33
            a = alpha(br, I1e, prm)
            t3 = I1e / 3.0
            tau = FC._safe_sqrt(0.5 * (a * a) * ((be11 - t3) ** 2 + (be22 - t3) ** 2 + 2.0 * be12 ** 2
                                                 + (be33 - t3) ** 2))
            I1v = (ci[0] + ci[1]) / (ci[0] * ci[1] - ci[2] * ci[2]) + 1.0 / ci[3]          # tr Cv
            ph = phis[br](tau, I1v, prm["gb0" + br])
            T = Vhi @ FC._sym(a * (be11 - be33), a * (be22 - be33), a * be12) @ Vhi
            sb = Vh @ FC._sym(*FC.tanh_s2(*FC._comps(T), FC.P_SCALE)) @ Vh
            sig = sig + sb
            out_s.append(jnp.stack(FC._comps(sb)))
            taus.append(tau)
            phs.append(ph)
            ds.append(SQRT2 * ph * tau * tau)
            I1es.append(I1e)
        return jnp.concatenate([jnp.stack(FC._comps(sig)), out_s[0], out_s[1],
                                jnp.stack(taus + phs + ds + I1es)])

    def psi(F2, st, prm):
        b2, b33, bes = kin(F2, st)
        I1 = b2[0, 0] + b2[1, 1] + b33
        # branch A: one term for every material, A60 included (27 Dec 2026: the A60 energy mixture is removed)
        out = [_psi_pade(I1, prm["muA"], prm["NA"], 1.0 - FC.LINV_EPS)]
        for k, br in enumerate(("B", "C")):
            I1e = bes[k][0] + bes[k][1] + bes[k][3]
            if kind == "AB":
                out.append(_psi_pade(I1e, prm["mu" + br], prm["N" + br], FC.XCHAIN_MAX))
            else:
                Lq = I1e - 3.0
                Iq = 3.0 + 0.5 * Lq * (1.0 + glx)
                aq = jax.vmap(lambda u: alpha(br, u, prm))(Iq)
                out.append(0.25 * Lq * jnp.sum(glw * aq))              # int_3^I1e alpha / 2 dI
        return jnp.stack(out)

    return jax.jit(jax.vmap(q)), jax.jit(jax.vmap(psi))


KEY_FRAMES = ("peak", "zero_force", "end")
Q_NAMES = ("s11", "s22", "s12", "sB11", "sB22", "sB12", "sC11", "sC22", "sC12", "tau_B", "tau_C", "phi_B", "phi_C",
           "d_B", "d_C", "I1e_B", "I1e_C")
QI = {n: i for i, n in enumerate(Q_NAMES)}


def gauss_F(fe, U):
    Ue = U[fe.dofs].reshape(-1, 4, 2)
    return (np.eye(2)[None, None] + np.einsum("eai,egaj->egij", Ue, fe.dNdX)).reshape(-1, 2, 2)


def principal_max(a, d, c):
    return 0.5 * (a + d) + np.sqrt((0.5 * (a - d)) ** 2 + c * c)


def log_strain_max(F):
    """Largest in-plane principal logarithmic strain, 1/2 ln of the largest eigenvalue of F2 F2^T."""
    b = np.einsum("gij,gkj->gik", F, F)
    return 0.5 * np.log(principal_max(b[:, 0, 0], b[:, 1, 1], 0.5 * (b[:, 0, 1] + b[:, 1, 0])))


def viscous_log_max(state, k):
    """Largest principal viscous log stretch of branch k (0 = B, 1 = C): -1/2 ln of the smallest eigenvalue of Cv^-1
    over the in-plane block and the 33 entry."""
    ci = state[:, 4 * k:4 * k + 4]
    m, r = 0.5 * (ci[:, 0] + ci[:, 1]), np.sqrt((0.5 * (ci[:, 0] - ci[:, 1])) ** 2 + ci[:, 2] ** 2)
    return -0.5 * np.log(np.minimum(m - r, ci[:, 3]))


# ======================================================================================================================
# The cycle
# ======================================================================================================================
class Cycle:
    def __init__(self, fe, info, n_leg, log, gp_frames=True, pilot=None, max_cut=4):
        self.fe, self.info, self.n_leg, self.log = fe, info, n_leg, log
        self.gp_frames, self.pilot, self.max_cut = gp_frames, pilot, max_cut
        self.fixed, self.values, self.rtop, self.rbot = grips(fe.X)
        self.H = float(np.ptp(fe.X[:, 1]))
        self.W = float(np.ptp(fe.X[:, 0]))
        self.qfn, self.psifn = make_branch_fn(fe.table)
        self.w_gp = np.asarray(fe._wdet).reshape(-1)                 # Gauss weight x detJ x thickness [mm^3]
        self.ne = fe.ne
        self.steps = []                                              # one dict per accepted (sub)step
        self.frames = []
        self.U = np.zeros(2 * fe.n)
        self.state = fe.init_state()
        self.D = np.zeros((fe.ngp, 2))
        self.t, self.g, self.Wext, self.F = 0.0, 0.0, 0.0, 0.0
        self.dU_prev, self.dg_prev = None, None
        self.T0 = time.perf_counter()

    # ---- helpers ---------------------------------------------------------------------------------------------------
    def q_at(self, U, state):
        F = gauss_F(self.fe, U)
        return F, np.asarray(self.qfn(jnp.asarray(F), jnp.asarray(state), self.fe._prm))

    def solve_interval(self, U, state, ta, tb, ga, gb, pred, depth=0):
        """Accepted sub-steps covering [ta, tb] (the core's Newton; a failed step is halved, at most max_cut times)."""
        hist = []
        try:
            Un, st, f, inf, it = self.fe.solve_step(U + pred, U, state, tb - ta, self.fixed, self.values(gb),
                                                    history=hist)
            return [dict(ta=ta, tb=tb, ga=ga, gb=gb, U=Un, state=st, f=f, inf=inf, it=it, hist=hist, depth=depth)]
        except RuntimeError as err:
            self.log(f"      Newton failed on [{ta:.4f}, {tb:.4f}] s (depth {depth}): {err}; halving")
            if depth >= self.max_cut:
                raise
        tm, gm = 0.5 * (ta + tb), 0.5 * (ga + gb)
        first = self.solve_interval(U, state, ta, tm, ga, gm, 0.5 * pred, depth + 1)
        U1, s1 = first[-1]["U"], first[-1]["state"]
        return first + self.solve_interval(U1, s1, tm, tb, gm, gb, U1 - U, depth + 1)

    def commit(self, subs, phase):
        for s in subs:
            dt = s["tb"] - s["ta"]
            F_gp, qv = self.q_at(s["U"], s["state"])
            d_new = qv[:, [QI["d_B"], QI["d_C"]]]
            self.D = self.D + 0.5 * dt * (self.d_prev + d_new)
            self.d_prev = d_new
            Fb = float(s["f"][self.rtop].sum())
            Fbot = float(s["f"][self.rbot].sum())
            self.Wext += 0.5 * (self.F + Fb) * (s["gb"] - s["ga"])
            dU = s["U"] - self.U
            self.U, self.state, self.t, self.g, self.F = s["U"], s["state"], s["tb"], s["gb"], Fb
            inf = s["inf"]
            rec = dict(t=self.t, g=self.g, lam=1.0 + self.g / self.H, F=Fb, F_bottom=Fbot, phase=phase,
                       newton=int(s["it"]), depth=int(s["depth"]), hist=[h[0] for h in s["hist"]],
                       tol=s["hist"][-1][1] if s["hist"] else float("nan"), wall=time.perf_counter() - self.T0,
                       Wext=self.Wext)
            for j, name in enumerate(FC.INFO_NAMES):
                rec[name] = float(inf[:, j].max())
            if self.fe.table.spring == "AB":
                rec["clamp_B"] = int((inf[:, 4] > FC.XCHAIN_MAX).sum())
                rec["clamp_C"] = int((inf[:, 5] > FC.XCHAIN_MAX).sum())
            rec["xC_by_mat"] = [float(inf[self.fe.mat_gp == k, 5].max()) for k in range(len(self.fe.table.materials))]
            self.steps.append(rec)
            self.last = dict(F_gp=F_gp, q=qv, dU=dU)

    def frame(self, kind):
        F_gp, qv = self.last["F_gp"], self.last["q"]
        ps = np.asarray(self.psifn(jnp.asarray(F_gp), jnp.asarray(self.state), self.fe._prm))
        e = dict(step=len(self.steps), t=self.t, g=self.g, lam=1.0 + self.g / self.H, F=self.F, kind=kind,
                 U=self.U.astype(np.float32),
                 E_psi=float((ps * self.w_gp[:, None]).sum()), E_psi_br=(ps * self.w_gp[:, None]).sum(0),
                 E_D=(self.D * self.w_gp[:, None]).sum(0), Wext=self.Wext)
        smax = principal_max(qv[:, 0], qv[:, 1], qv[:, 2])
        emax = log_strain_max(F_gp)
        el = lambda v: v.reshape(self.ne, 4).mean(1).astype(np.float32)  # noqa: E731
        e.update(smax_e=el(smax), emax_e=el(emax), DB_e=el(self.D[:, 0]), DC_e=el(self.D[:, 1]),
                 lvB_e=el(viscous_log_max(self.state, 0)), lvC_e=el(viscous_log_max(self.state, 1)),
                 I1eB_e=el(qv[:, QI["I1e_B"]]), I1eC_e=el(qv[:, QI["I1e_C"]]))
        if self.gp_frames or kind in KEY_FRAMES:
            e.update(sigma_gp=qv[:, 0:3].astype(np.float32), state_gp=self.state.astype(np.float32),
                     D_gp=self.D.astype(np.float32))
        if kind in KEY_FRAMES:
            e.update(psi_gp=ps.astype(np.float32), sigB_gp=qv[:, 3:6].astype(np.float32),
                     sigC_gp=qv[:, 6:9].astype(np.float32), tau_gp=qv[:, 9:11].astype(np.float32),
                     I1e_gp=qv[:, 15:17].astype(np.float32))
        self.frames.append(e)

    def predictor(self, dg, scale_hold=False):
        if self.dU_prev is None:
            return np.zeros_like(self.U)
        if scale_hold:
            return self.dU_prev
        if self.dg_prev is None or self.dg_prev == 0.0:
            return np.zeros_like(self.U)
        return (dg / self.dg_prev) * self.dU_prev

    def step(self, tb, gb, phase):
        ta, ga = self.t, self.g
        pred = self.predictor(gb - ga, scale_hold=(phase == "hold"))
        subs = self.solve_interval(self.U, self.state, ta, tb, ga, gb, pred)
        return subs

    def advance(self, subs, phase):
        U0 = self.U
        g0 = self.g
        self.commit(subs, phase)
        self.dU_prev = self.U - U0
        self.dg_prev = self.g - g0 if phase != "hold" else 0.0

    # ---- the program -----------------------------------------------------------------------------------------------
    def run(self):
        H, log = self.H, self.log
        lam, t, ends = FC.load_program([1.0, LAM_MAX, LAM_FLOOR], RATE, dlam=(LAM_MAX - 1.0) / self.n_leg)
        g_prog = (lam - 1.0) * H
        self.d_prev = np.zeros((self.fe.ngp, 2))
        F_gp, qv = self.q_at(self.U, self.state)
        self.last = dict(F_gp=F_gp, q=qv, dU=np.zeros_like(self.U))
        self.frame("rest")
        k_peak = int(ends[1])
        next_frame = FRAME_DT
        F_peak = None
        n_done = 0
        for k in range(1, len(t)):
            phase = "load" if k <= k_peak else "unload"
            subs = self.step(t[k], g_prog[k], phase)
            Fb = float(subs[-1]["f"][self.rtop].sum())
            if phase == "unload" and Fb <= 0.0:
                self.zero_force(subs, t[k], g_prog[k], F_peak)
                break
            self.advance(subs, phase)
            n_done += 1
            if k == k_peak:
                F_peak = self.F
                self.frame("peak")
                next_frame = math.floor(self.t / FRAME_DT) * FRAME_DT + FRAME_DT
                log(f"   peak: t {self.t:.3f} s, lam {1 + self.g / H:.4f}, F {self.F:.5g} N/mm, "
                    f"wall {time.perf_counter() - self.T0:.0f} s")
            elif self.t >= next_frame - 1e-9:
                self.frame("cycle")
                next_frame = math.floor(self.t / FRAME_DT + 1e-9) * FRAME_DT + FRAME_DT
            if k % 10 == 0:
                s = self.steps[-1]
                log(f"   step {k}/{len(t) - 1} ({phase}): t {self.t:.3f} s, lam {s['lam']:.4f}, F {self.F:.5g} N/mm, "
                    f"Newton {s['newton']}, x_C {s['x_C']:.6f}, wall {s['wall']:.0f} s")
            if self.pilot and n_done >= self.pilot:
                return
        else:
            raise RuntimeError("the force did not reach zero on the unloading leg")
        # hold at the zero-force position (first hold step without a predictor)
        self.dU_prev = None
        t0, g0 = self.t, self.g
        hs, tot, h = [], 0.0, HOLD_H0
        while tot + h < HOLD - 1e-9:
            hs.append(h)
            tot += h
            h = min(h * HOLD_RATIO, HOLD_HMAX)
        hs.append(HOLD - tot)
        if hs[-1] < 0.5 * hs[-2]:                                    # merge a tiny last step
            hs[-2] += hs.pop()
        th = t0 + np.cumsum(hs)
        th[-1] = t0 + HOLD
        for j, tb in enumerate(th):
            subs = self.step(tb, g0, "hold")
            self.advance(subs, "hold")
            if j % 2 == 1 or j == len(th) - 1:
                self.frame("end" if j == len(th) - 1 else "hold")
            if j % 10 == 0:
                s = self.steps[-1]
                log(f"   hold step {j + 1}/{len(th)}: t {self.t:.3f} s, F {self.F:.5g} N/mm, Newton {s['newton']}, "
                    f"wall {s['wall']:.0f} s")

    def zero_force(self, subs_b, tb, gb, F_peak):
        """The unloading step [t, tb] crossed F = 0: regula falsi (Illinois) on the fraction of the step, from the
        committed start state, until |F| < 1e-9 F_peak."""
        log = self.log
        ta, ga, Fa = self.t, self.g, self.F
        Fb = float(subs_b[-1]["f"][self.rtop].sum())
        sa, sb_, fa, fb = 0.0, 1.0, Fa, Fb
        best = subs_b
        side = 0
        for it in range(30):
            s = sb_ - fb * (sb_ - sa) / (fb - fa)
            pred = s * (subs_b[-1]["U"] - self.U)
            subs = self.solve_interval(self.U, self.state, ta, ta + s * (tb - ta), ga, ga + s * (gb - ga), pred)
            fs = float(subs[-1]["f"][self.rtop].sum())
            best = subs
            if abs(fs) < 1e-9 * abs(F_peak):
                break
            if fs > 0:
                sa, fa = s, fs
                if side == +1:
                    fb *= 0.5
                side = +1
            else:
                sb_, fb = s, fs
                if side == -1:
                    fa *= 0.5
                side = -1
        log(f"   zero force after {it + 1} regula-falsi solves: fraction {s:.6f} of the step, F {fs:.3e} N/mm")
        self.advance(best, "unload")
        self.frame("zero_force")
        log(f"   zero force: t {self.t:.3f} s, lam {1 + self.g / self.H:.5f}, wall {time.perf_counter() - self.T0:.0f} s")


# ======================================================================================================================
# Output
# ======================================================================================================================
def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def save(case, args, fe, cyc, X, conn, cls_e, mats, info, wall, logbuf, out=RESULTS):
    out.mkdir(parents=True, exist_ok=True)
    st = cyc.steps
    keys = ("t", "g", "lam", "F", "F_bottom", "newton", "depth", "Wext") + FC.INFO_NAMES
    arr = {f"step_{k}": np.array([s[k] for s in st], float) for k in keys}
    arr["step_phase"] = np.array([s["phase"] for s in st])
    nh = max(len(s["hist"]) for s in st)
    hist = np.full((len(st), nh), np.nan)
    for i, s in enumerate(st):
        hist[i, :len(s["hist"])] = s["hist"]
    arr["step_res_hist"] = hist
    arr["step_tol"] = np.array([s["tol"] for s in st], float)
    arr["step_xC_by_mat"] = np.array([s["xC_by_mat"] for s in st], float)
    if fe.table.spring == "AB":
        arr["step_clamp_B"] = np.array([s["clamp_B"] for s in st], float)
        arr["step_clamp_C"] = np.array([s["clamp_C"] for s in st], float)
    fr = cyc.frames
    for k in ("step", "t", "g", "lam", "F", "E_psi", "Wext"):
        arr[f"frame_{k}"] = np.array([f[k] for f in fr], float)
    arr["frame_kind"] = np.array([f["kind"] for f in fr])
    arr["frame_E_psi_branch"] = np.array([f["E_psi_br"] for f in fr], float)
    arr["frame_E_D_branch"] = np.array([f["E_D"] for f in fr], float)
    arr["U"] = np.stack([f["U"] for f in fr])
    for k in ("smax_e", "emax_e", "DB_e", "DC_e", "lvB_e", "lvC_e", "I1eB_e", "I1eC_e"):
        arr[k] = np.stack([f[k] for f in fr])
    gp_idx = [i for i, f in enumerate(fr) if "sigma_gp" in f]
    arr["gp_frames"] = np.array(gp_idx, int)
    for k in ("sigma_gp", "state_gp", "D_gp"):
        arr[k] = np.stack([fr[i][k] for i in gp_idx])
    key_idx = [i for i, f in enumerate(fr) if f["kind"] in KEY_FRAMES]
    arr["key_frames"] = np.array(key_idx, int)
    for k in ("psi_gp", "sigB_gp", "sigC_gp", "tau_gp", "I1e_gp"):
        arr["key_" + k] = np.stack([fr[i][k] for i in key_idx])
    arr.update(X=X, conn=conn, class_elem=cls_e, mat_elem=fe.mat_elem, materials=np.array(mats),
               class_names=np.array(CLASSES), gauss_xy=fe.gauss_points(), w_gp=cyc.w_gp,
               plate_W=PLATE_W, plate_H=PLATE_H, h=info["h"], rate=RATE, lam_max=LAM_MAX, hold=HOLD)
    np.savez_compressed(out / f"lion_{case}.npz", **arr)
    # force-displacement csv (one row per accepted step)
    lines = ["step,t_s,phase,grip_disp_mm,global_stretch,force_N_per_mm,nominal_stress_MPa,bottom_force_N_per_mm,"
             "newton_iterations,halvings_depth,ext_work_mJ_per_mm"]
    lines.append(f"0,0,rest,0,1,0,0,0,0,0,0")
    for i, s in enumerate(st):
        lines.append(f"{i + 1},{s['t']:.6f},{s['phase']},{s['g']:.8f},{s['lam']:.8f},{s['F']:.8e},"
                     f"{s['F'] / (cyc.W * THICK):.8e},{s['F_bottom']:.8e},{s['newton']},{s['depth']},{s['Wext']:.8e}")
    (out / f"lion_{case}_force.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / f"lion_{case}_log.txt").write_text("\n".join(logbuf) + "\n", encoding="utf-8")


def summary(case, args, fe, cyc, info, mats, wall):
    st = cyc.steps
    F = np.array([s["F"] for s in st])
    k_pk = int(np.argmax(F))
    zf = [s for s in st if s["phase"] == "unload"][-1]
    end = st[-1]
    newton = np.array([s["newton"] for s in st])
    lines = []
    lines.append(f"== summary ({case})")
    lines.append(f"   peak force {F[k_pk]:.5g} N/mm (nominal {F[k_pk] / (cyc.W * THICK):.5g} MPa) at t {st[k_pk]['t']:.3f}"
                 f" s, lam {st[k_pk]['lam']:.4f}")
    lines.append(f"   zero force at t {zf['t']:.4f} s, lam {zf['lam']:.5f} (residual global strain "
                 f"{zf['lam'] - 1:.5f}), F {zf['F']:.2e} N/mm")
    lines.append(f"   end of the hold: t {end['t']:.3f} s, F {end['F']:.5g} N/mm (nominal {end['F'] / (cyc.W * THICK):.5g}"
                 f" MPa)")
    for ph in ("load", "unload", "hold"):
        nn = np.array([s["newton"] for s in st if s["phase"] == ph])
        lines.append(f"   Newton iterations, {ph}: {len(nn)} steps, mean {nn.mean():.2f}, max {nn.max()}, "
                     f"histogram {dict(zip(*np.unique(nn, return_counts=True)))}")
    lines.append(f"   steps halved: {sum(1 for s in st if s['depth'] > 0)} sub-steps from halving")
    lines.append(f"   local residual <= {max(s['res_B'] for s in st):.1e} (B), {max(s['res_C'] for s in st):.1e} (C); "
                 f"tau / cap_min <= {max(s['tau_over_cap'] for s in st):.3f}; max |T| / P_SCALE <= "
                 f"{max(s['T_over_PS'] for s in st):.4f}; SDIRK2 error indicator <= "
                 f"{max(max(s['err_B'], s['err_C']) for s in st):.1e}")
    if fe.table.spring == "AB":
        nB = max(s["clamp_B"] for s in st)
        nC = max(s["clamp_C"] for s in st)
        stepsC = sum(1 for s in st if s["clamp_C"] > 0)
        lines.append(f"   AB chain stretch: x_B <= {max(s['x_B'] for s in st):.6f}, x_C <= {max(s['x_C'] for s in st):.6f} "
                     f"(clamp {FC.XCHAIN_MAX}); Gauss points past the clamp: B up to {nB}, C up to {nC} "
                     f"(in {stepsC} steps)")
        xm = np.array([s["xC_by_mat"] for s in st]).max(0)
        lines.append("   x_C max by material: " + ", ".join(f"{SHORT[m]} {v:.6f}" for m, v in zip(mats, xm)))
    else:
        lines.append(f"   NODE I1e - 3 <= {max(s['x_B'] for s in st):.4f} (B), {max(s['x_C'] for s in st):.4f} (C)")
    # Newton convergence order p = log(r_k+1 / r_k) / log(r_k / r_k-1) over every triple of residuals whose last one
    # is above 1e3 x the round-off floor (1e-12 of the peak force)
    orders = []
    floor = 1e-12 * float(np.abs(F).max())
    for s in st:
        r = s["hist"]
        for k in range(1, len(r) - 1):
            if r[k + 1] > 1e3 * floor and r[k] < r[k - 1] and r[k + 1] < r[k]:
                orders.append(math.log(r[k + 1] / r[k]) / math.log(r[k] / r[k - 1]))
    if orders:
        lines.append(f"   Newton convergence order (triples above the round-off floor, {len(orders)}): median "
                     f"{np.median(orders):.2f}, 10th percentile {np.percentile(orders, 10):.2f}, min "
                     f"{np.min(orders):.2f}")
    # per material at the peak, at zero force and at the end of the hold (element means)
    me = fe.mat_elem
    for f in cyc.frames:
        if f["kind"] in KEY_FRAMES:
            parts = []
            for k, m in enumerate(mats):
                sel = me == k
                Dm = (f["DB_e"] + f["DC_e"])[sel]
                parts.append(f"{SHORT[m]}: strain {f['emax_e'][sel].mean():.4f} (max {f['emax_e'][sel].max():.4f}), "
                             f"stress {f['smax_e'][sel].mean():.4f} (max {f['smax_e'][sel].max():.4f}) MPa, "
                             f"D {Dm.mean():.4g} (max {Dm.max():.4g}) MPa")
            lines.append(f"   {f['kind']} by material (element means of the max principal log strain and Cauchy "
                         f"stress, D = D_B + D_C): " + "; ".join(parts))
    # energy balance at the frames
    for f in cyc.frames:
        if f["kind"] in ("peak", "zero_force", "end"):
            Ein = f["E_psi"] + f["E_D"].sum()
            lines.append(f"   energy at {f['kind']}: external work {f['Wext']:.6g} mJ/mm; stored {f['E_psi']:.6g} "
                         f"(A {f['E_psi_br'][0]:.4g}, B {f['E_psi_br'][1]:.4g}, C {f['E_psi_br'][2]:.4g}); dissipated "
                         f"B {f['E_D'][0]:.6g}, C {f['E_D'][1]:.6g}; balance error "
                         f"{(f['Wext'] - Ein) / max(abs(f['Wext']), 1e-30):.2e} of the work")
    tm = cyc.fe_timing if hasattr(cyc, "fe_timing") else None
    lines.append(f"   wall time {wall:.0f} s ({wall / 60:.1f} min); {len(st)} steps; "
                 f"{int(newton.sum() + len(st))} element evaluations (forces + tangents)")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plate", default="inlay", choices=("inlay", "A30", "A50", "A70", "A85", "A95"))
    ap.add_argument("--spring", default="AB", choices=("AB", "NODE"))
    ap.add_argument("--mesh", default="h1", choices=tuple(MESHES))
    ap.add_argument("--n-sub", type=int, default=8)
    ap.add_argument("--n-leg", type=int, default=50)
    ap.add_argument("--matrix", default=None, help="composition of the matrix (default MAPPING)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--gp-frames", default="auto", choices=("auto", "all", "key"))
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--out", default=str(RESULTS), help="output folder (default fem/results)")
    a = ap.parse_args()
    out = Path(a.out)
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    plate_tag = "inlay" if a.plate == "inlay" else f"plate{a.plate}"
    case = f"{plate_tag}_{a.spring}_{a.mesh}" + (f"_{a.suffix}" if a.suffix else "")
    logbuf = []
    out.mkdir(parents=True, exist_ok=True)
    live = None if a.pilot else open(out / f"lion_{case}_log.txt", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logbuf.append(msg)
        if live:
            live.write(msg + "\n")
            live.flush()

    X, conn, cls_e, mats, mat_e, info = plate_layout(a.plate, a.mesh, a.matrix)
    gp_frames = (a.gp_frames == "all") or (a.gp_frames == "auto" and a.plate == "inlay" and a.mesh == "h1")
    log(f"FE lion demonstration, case {case}; written by fem_lion.py on {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"   code md5: fem_lion {_md5(__file__)}, fem_core {_md5(FC.__file__)}, ls_models {_md5(LM.__file__)}, "
        f"ls_node {_md5(LN.__file__)}; jax {jax.__version__}, x64; {platform.processor()}, {os.cpu_count()} logical "
        f"cores")
    log(f"   plate {PLATE_W:g} x {PLATE_H:g} mm (x across, y along the pull), thickness {THICK:g} mm; Q1 voxels "
        f"{info['h']:g} mm: {info['nx']} x {info['ny']} = {len(conn)} elements, {4 * len(conn)} Gauss points, "
        f"{2 * len(X)} dofs")
    if a.plate == "inlay":
        cnt = {CLASSES[k]: int((cls_e == k).sum()) for k in range(len(CLASSES))}
        log(f"   lion: width {LION_W:g} mm, height {info['lion_h']:.2f} mm, centred; voxel classes {cnt}; "
            f"mapping {info['mapping']}" + (" (h1 voxels split 2 x 2)" if a.mesh == "h05sub" else ""))
    log(f"   materials {mats}; springs {a.spring}; SDIRK2 with {a.n_sub} substeps, {FC.N_LOCAL} local Newton "
        f"iterations; {a.n_leg} regular steps per 0.25 of stretch (d lam {(LAM_MAX - 1) / a.n_leg:g}), grading "
        f"{FC.H_MIN:g} s x {FC.RATIO:g} after t = 0 and the reversal; hold steps {HOLD_H0:g} s x {HOLD_RATIO:g} up to "
        f"{HOLD_HMAX:g} s")
    log(f"   grips: bottom nodes u1 = u2 = 0; top nodes u1 = 0, u2 = g(t); sides free. Program: lam = 1 + g / H at "
        f"{RATE:g} /s to {LAM_MAX:g}, unloading at {RATE:g} /s until the grip force is zero, grip held {HOLD:g} s")
    table = FC.MaterialTable(a.spring, mats)
    t0 = time.perf_counter()
    kern = FC.Kernel(table, n_sub=a.n_sub)
    fe = FC.PlaneStressFE(X, conn, mat_e, table, kernel=kern, thickness=THICK)
    cyc = Cycle(fe, info, a.n_leg, log, gp_frames=gp_frames, pilot=a.pilot)
    cyc.run()
    wall = time.perf_counter() - t0
    if a.pilot:
        st = cyc.steps
        nn = [s["newton"] for s in st]
        log(f"pilot: {len(st)} steps in {wall:.1f} s (incl. compilation), Newton {nn}, "
            f"last step wall {st[-1]['wall'] - st[-2]['wall']:.2f} s, x_C max {max(s['x_C'] for s in st):.6f}")
        return
    # consistency: nodal forces from this file's stresses equal the core's at the last frame
    F_gp, qv = cyc.last["F_gp"], cyc.last["q"]
    sig = np.zeros((fe.ngp, 2, 2))
    sig[:, 0, 0], sig[:, 1, 1], sig[:, 0, 1], sig[:, 1, 0] = qv[:, 0], qv[:, 1], qv[:, 2], qv[:, 2]
    P = np.einsum("gij,gkj->gik", sig, np.linalg.inv(F_gp))
    fe_ = np.einsum("egij,egaj,eg->eai", P.reshape(-1, 4, 2, 2), fe.dNdX, np.asarray(fe._wdet)).reshape(-1, 8)
    f_mine = fe.assemble_vector(fe_)
    fe_core, _, _ = fe.element_forces(cyc.U, cyc.U, cyc.state, 0.0)
    f_core = fe.assemble_vector(fe_core)
    rel = np.abs(f_mine - f_core).max() / max(np.abs(f_core).max(), 1e-30)
    log(f"   check: nodal forces from the saved stresses vs fem_core at the last state: max diff {rel:.1e} of max |f|")
    for ln in summary(case, a, fe, cyc, info, mats, wall):
        log(ln)
    if live:
        live.close()
    save(case, a, fe, cyc, X, conn, cls_e, mats, info, wall, logbuf, out)
    print(f"written {out / ('lion_' + case)}.npz / _force.csv / _log.txt", flush=True)


if __name__ == "__main__":
    main()
