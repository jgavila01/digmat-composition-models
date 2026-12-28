r"""Checks of the wall friction of the channel-die simulations (fem_planestrain.PlaneStrainFE.set_wall_friction).

The friction law: Tresca friction with an elastic slip, the two faces of the disk on the channel walls, smeared over the
thickness t as the in-plane body force b = -(2 / t) tau_w. At every Gauss point a stick point s; the trial shear stress
tau_tr = k (u - s), k = tau_s / u_e; the face sticks while |tau_tr| <= tau_s and slides at |tau_w| = tau_s otherwise
(a return map, like 1D plasticity).

On the distorted 3 x 2 patch of fem_planestrain._patch_mesh (6 mm^2; A30 / A70 / A95 elements, AB springs), thickness
10.5 mm, tau_s = 3.8 kPa (the A60 crown), u_e = 0.01 mm:
  (1) the friction tangent against central differences of the friction forces, with every Gauss point sticking, with
      every Gauss point sliding, and with both (largest |K - K_fd| over the largest |K|);
  (2) the shear stress never exceeds tau_s over a random load history (largest |tau_w| / tau_s);
  (3) a rigid translation of the patch by 1 mm (every point slides) gives the friction force 2 tau_s A along the
      translation (A: the area of the patch; two faces);
  (4) the energy dissipated by sliding is non-negative in every step of that history.
The friction does not involve the material; the springs only build the element. Written to
results/channel/checks_friction.txt.

Usage (from loading_scenarios/fem):  py -3.13 -B fem_friction_checks.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import fem_core as FC  # noqa: E402
import fem_planestrain as PE  # noqa: E402

TAU = 3.8e-3        # MPa: tau_s of the A60 crown (3.8 kPa)
UE = 1e-2           # mm: elastic slip u_e
THICK = 10.5        # mm: thickness of the disk = width of the channel
OUT = HERE / "results" / "channel" / "checks_friction.txt"


def make_fe():
    X, conn = PE._patch_mesh()
    table = FC.MaterialTable("AB", ["A30 Black", "A70 Black", "A95 Grey"])
    fe = PE.PlaneStrainFE(X, conn, np.array([0, 1, 2, 2, 1, 0]), table, thickness=THICK)
    fe.set_wall_friction(TAU, UE)
    return fe


def gp_disp(fe, U):
    """In-plane displacement at every Gauss point (ngp, 2)."""
    return np.einsum("ga,eai->egi", FC.NSH, U[fe.dofs].reshape(fe.ne, 4, 2)).reshape(-1, 2)


def tangent_error(fe, U, slip_n, h=1e-7):
    """Largest |K - K_fd| / max |K| of the friction forces at U, and the number of sticking and sliding points."""
    _, K, _ = fe._friction(U, slip_n)
    err = 0.0
    for d in range(2 * fe.n):
        e = np.zeros(2 * fe.n)
        e[d] = h
        fp, _, _ = fe._friction(U + e, slip_n, tangent=False)
        fm, _, _ = fe._friction(U - e, slip_n, tangent=False)
        col = (fp - fm) / (2 * h)
        for el in range(fe.ne):
            loc = np.where(fe.dofs[el] == d)[0]
            if len(loc):
                err = max(err, float(np.abs(col[el] - K[el][:, loc[0]]).max()))
    stick = (TAU / UE) * np.linalg.norm(gp_disp(fe, U) - slip_n, axis=1) <= TAU
    return err / float(np.abs(K).max()), int(stick.sum()), int((~stick).sum())


def main():
    fe = make_fe()
    rng = np.random.default_rng(0)
    lines = [f"Wall friction checks, fem_friction_checks.py; written {time.strftime('%Y-%m-%d %H:%M')}",
             f"patch 3 x 2 distorted Q1 (area {float(np.asarray(fe._wdet).sum()) / THICK:.4f} mm^2), thickness "
             f"{THICK:g} mm, tau_s {1e3 * TAU:g} kPa, u_e {UE:g} mm"]
    w = lines.append

    # (1) tangent: all sticking (|u - s| ~ u_e / 10), all sliding (~ 10 u_e), mixed (~ u_e)
    for name, amp in (("sticking", 1e-3), ("sliding", 1e-1), ("mixed", 1.2e-2)):
        slip_n = 0.3 * amp * rng.standard_normal((fe.ngp, 2))
        U = amp * rng.standard_normal(2 * fe.n)
        e, ns, nl = tangent_error(fe, U, slip_n)
        w(f"(1) friction tangent vs central differences, {name}: max |K - K_fd| / max |K| = {e:.1e} "
          f"({ns} sticking, {nl} sliding Gauss points)")

    # (2), (4) a random history: increments of about 0.4 u_e per step, 400 steps
    U, s = np.zeros(2 * fe.n), np.zeros((fe.ngp, 2))
    state = np.zeros((fe.ngp, 10))
    t_max, d_min, d_sum, n_slide = 0.0, np.inf, 0.0, 0
    for _ in range(400):
        U = U + 4e-3 * rng.standard_normal(2 * fe.n)
        _, _, s_new = fe._friction(U, s, tangent=False)
        new = state.copy()
        new[:, 8:10] = s_new
        t = (TAU / UE) * (gp_disp(fe, U) - s_new)
        t_max = max(t_max, float(np.linalg.norm(t, axis=1).max()) / TAU)
        dW, _ = fe.friction_energy(U, new, state)
        d_min, d_sum = min(d_min, dW), d_sum + dW
        n_slide += int((np.linalg.norm(s_new - s, axis=1) > 0).sum())
        s, state = s_new, new
    w(f"(2) random history (400 steps of about 0.4 u_e, {n_slide} sliding Gauss-point steps of {400 * fe.ngp}): "
      f"max |tau_w| / tau_s = {t_max:.15f}")
    w(f"(4) the same history: smallest dissipated energy of a step {d_min:.2e} mJ (total {d_sum:.3e} mJ)")

    # (3) rigid translation by 1 mm: every point slides, total force 2 tau_s A along d
    d = np.array([0.6, -0.8])
    f, _, _ = fe._friction(np.tile(d, fe.n), np.zeros((fe.ngp, 2)), tangent=False)
    F = np.zeros(2 * fe.n)
    np.add.at(F, fe.dofs, f)
    Ftot = np.array([F[0::2].sum(), F[1::2].sum()])
    area = float(np.asarray(fe._wdet).sum()) / THICK
    ref = 2.0 * TAU * area * d / np.linalg.norm(d)
    w(f"(3) rigid translation by 1 mm: total friction force ({Ftot[0]:.6e}, {Ftot[1]:.6e}) N; 2 tau_s A along d "
      f"({ref[0]:.6e}, {ref[1]:.6e}) N; relative error {np.linalg.norm(Ftot - ref) / np.linalg.norm(ref):.1e}")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
