"""Friction of the channel-die tests of the crown disks, from the measured force (two tests per crown) and the
frictionless finite-element runs (AB springs).

  f_p   friction of the top platen on the channel walls, measured on each crown's tests. After lift-off (unloading,
        the platen no longer touches the disk) the load cell still reads a force: the platen sliding on the walls.
        f_p = minus the median force on the unloading leg for 0.3 < delta < 1.0 mm, mean of the two tests. In the
        comparisons it is added to the FE force with the sign of the platen motion: F = F_FE + f_p sign(v_p).
  tau_s the effective friction stress of the faces of the disk sliding on the walls (the code's tau0), determined
        from ONE experiment, the tests of the A60 crown, and used unchanged for the A70 and A95 crowns (21 Dec 2026;
        until then one fit per crown):
        f     friction implied by the hysteresis at delta = 4 mm (both legs in contact, away from the reversal):
              friction raises the loading force and lowers the unloading force, so the measured loop is wider than the
              frictionless FE loop by twice the friction force, f = [(F_load - F_unload)_test - (F_load - F_unload)_FE]/2.
        power balance on each leg: the wall part of f, f - f_p, comes from tau_s on the two faces where they slide,
              friction force x platen speed = 2 tau_s x integral of the sliding speed |v| over a face, so
              f - f_p = tau_s (A_load + A_unload) with A = integral of |v| / v_p over the disk area, from the velocity
              field of the frictionless FE run at delta = 4 mm on each leg (about half the disk area).
        Why a friction stress and not a friction coefficient: the tests show a similar friction in the three crowns
              while the mean pressure of the disk on the walls, p_w = -sigma_33 averaged over the disk (frictionless
              FE, delta = 4 mm, loading), differs by a factor of 2.7; mu_eff = tau_s / p_w is reported for each crown
              (mu_eff_implied) and is not constant. The tau_s that each crown's own loop would give (tau_fit_kPa) is
              kept for comparison only.

Writes results/channel/friction_calibration.json; the FE runs use tau_s rounded to 0.1 kPa (crown_channel.py
--wall-tau, tau0_used_kPa). Needs the channel-die tests (experimental/, not yet public), so it cannot be rerun from
this repository; its output, results/channel/friction_calibration.json, is included.
usage: py -3.13 -B channel_friction_calibration.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import openpyxl

HERE = Path(__file__).resolve().parent
XLSX = HERE / "experimental" / "CrownDisk_A60_A70_A95_0p01ps_4p8mm.xlsx"
RES = HERE / "results" / "channel"
SHEETS = {("A60", 1): "Specimen 1", ("A60", 2): "Specimen 2", ("A70", 1): "Specimen 3", ("A70", 2): "Specimen 4",
          ("A95", 1): "Specimen 5", ("A95", 2): "Specimen 6"}
D_REF = 4.0                     # mm, platen displacement where the loop widths are compared
PLATEAU = (0.3, 1.0)            # mm, window of the unloading leg after lift-off (all six tests have lifted off by 1 mm)
CAL_CROWN = "A60"               # the crown whose tests give tau_s (the same value is used for every crown)


def test_curve(wb, mat, test):
    """Platen displacement [mm] and force [N] of one test (columns A, B from row 4)."""
    rows = [r for r in wb[SHEETS[(mat, test)]].iter_rows(min_row=4, values_only=True) if r[0] is not None]
    a = np.array([[r[0], r[1]] for r in rows], float)
    return a[:, 0], a[:, 1]


def legs(d, F):
    """Loading and unloading legs, each made monotone in d for interpolation."""
    i = int(np.argmax(d))
    out = []
    for x, y in ((d[:i + 1], F[:i + 1]), (d[i:][::-1], F[i:][::-1])):
        o = np.maximum.accumulate(x)
        keep = np.r_[True, np.diff(o) > 1e-6]
        out.append((o[keep], y[keep]))
    return out


def platen_friction(d, F):
    i = int(np.argmax(d))
    du, Fu = d[i:], F[i:]
    return -float(np.median(Fu[(du > PLATEAU[0]) & (du < PLATEAU[1])]))


def gauss_shape(X, conn, gxy):
    """Q1 shape functions at the 2 x 2 Gauss points, in the order of the saved Gauss-point coordinates."""
    a = 1.0 / np.sqrt(3.0)
    corners = [(-a, -a), (a, -a), (a, a), (-a, a)]

    def N(xi, eta):
        return 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])

    for perm in itertools.permutations(range(4)):
        Nm = np.array([N(*corners[p]) for p in perm])
        G = np.einsum("ja,eak->ejk", Nm, X[conn]).reshape(-1, 2)
        if np.abs(G - gxy).max() < 1e-9:
            return Nm
    raise RuntimeError("Gauss-point order not recognized")


def sliding_area(z, leg):
    """A = integral of |v| / v_p over the disk (both halves) from the frictionless FE velocity at delta = D_REF."""
    U, t, g = z["U_hist"].astype(float), z["t_hist"], z["g_hist"]
    X, conn = z["X"], z["conn"]
    Nm = gauss_shape(X, conn, z["gauss_xy"])
    area_w = z["w_gp"] / float(z["thick"])                    # Gauss weights x det J (the saved weights carry t)
    ipk = int(np.argmax(g))
    ks = np.arange(1, ipk + 1) if leg == "load" else np.arange(ipk + 1, len(g))
    k = int(ks[np.argmin(np.abs(g[ks] - D_REF))])
    dt = t[k] - t[k - 1]
    v = ((U[k] - U[k - 1]) / dt).reshape(-1, 2)
    vp = abs(g[k] - g[k - 1]) / dt
    vg = np.einsum("ja,eak->ejk", Nm, v[conn]).reshape(-1, 2)
    return 2.0 * float(np.sum(area_w * np.linalg.norm(vg, axis=1))) / vp, float(g[k])


def wall_pressure(z, d_ref=D_REF):
    """Mean pressure of the disk on the walls, p_w = - sigma_33 averaged over the disk (current element areas), in the
    frictionless FE at the platen displacement d_ref on loading [kPa]."""
    fg, kind = z["frame_g"], z["frame_kind"].astype(str)
    k = [i for i in range(len(fg)) if kind[i] == "load" and abs(fg[i] - d_ref) < 0.11][0]
    q = (z["X"] + z["U"][k].reshape(-1, 2).astype(float))[z["conn"]]
    a = 0.5 * np.abs(np.sum(q[:, :, 0] * np.roll(q[:, :, 1], -1, 1) - np.roll(q[:, :, 0], -1, 1) * q[:, :, 1], 1))
    return float(np.sum(a * -1e3 * np.asarray(z["s33_e"][k], float)) / a.sum())


def main():
    if not XLSX.exists():
        sys.exit(f"{XLSX.name} not found in experimental/: the channel-die tests are not yet public, so the "
                 "calibration cannot be rerun; its output, results/channel/friction_calibration.json, is included")
    wb = openpyxl.load_workbook(XLSX, data_only=True, read_only=True)
    out = {}
    print(f"delta_ref = {D_REF} mm; plateau window {PLATEAU} mm; tau_s from {CAL_CROWN}, used for every crown")
    for mat in ("A60", "A70", "A95"):
        curves = [test_curve(wb, mat, k) for k in (1, 2)]
        fp_tests = [platen_friction(d, F) for d, F in curves]
        fp = float(np.mean(fp_tests))
        tl = float(np.mean([np.interp(D_REF, *legs(d, F)[0]) for d, F in curves]))
        tu = float(np.mean([np.interp(D_REF, *legs(d, F)[1]) for d, F in curves]))
        z = np.load(RES / f"channel_{mat}crown_AB_m20.npz", allow_pickle=True)
        g = np.r_[0.0, z["step_g"]]
        F = np.r_[0.0, 2.0 * z["step_F"]]                     # half model -> whole disk
        ph = np.concatenate([["load"], z["step_phase"]])
        sel = ph != "free"
        (gl, Fl), (gu, Fu) = legs(g[sel], F[sel])
        fl, fu = float(np.interp(D_REF, gl, Fl)), float(np.interp(D_REF, gu, Fu))
        f = 0.5 * ((tl - tu) - (fl - fu))
        (AL, gL), (AU, gU) = sliding_area(z, "load"), sliding_area(z, "unload")
        out[mat] = dict(f_p_tests_N=fp_tests, f_p_N=fp, test_load_N=tl, test_unload_N=tu, fe_load_N=fl,
                        fe_unload_N=fu, f_N=f, wall_N=f - fp, A_load_mm2=AL, A_unload_mm2=AU, A_steps_mm=[gL, gU],
                        disk_area_mm2=float(np.pi * float(z["R"]) ** 2), p_w_kPa=wall_pressure(z),
                        tau_fit_kPa=(f - fp) / (AL + AU) * 1e3)    # N/mm2 -> kPa; this crown's own loop
    tau = out[CAL_CROWN]["tau_fit_kPa"]
    for mat, c in out.items():
        c.update(tau0_kPa=tau, tau0_used_kPa=round(tau, 1), mu_eff_implied=tau / c["p_w_kPa"],
                 tau_source=f"{CAL_CROWN} tests" if mat == CAL_CROWN else f"same tau_s as {CAL_CROWN}")
        print(f"{mat}: f_p {c['f_p_tests_N'][0]:.2f}, {c['f_p_tests_N'][1]:.2f} -> {c['f_p_N']:.2f} N | loop width at "
              f"{D_REF} mm: test {c['test_load_N']:.2f} - {c['test_unload_N']:.2f}, FE {c['fe_load_N']:.2f} - "
              f"{c['fe_unload_N']:.2f} -> f {c['f_N']:.2f} N | A {c['A_load_mm2']:.0f} + {c['A_unload_mm2']:.0f} mm2 | "
              f"p_w {c['p_w_kPa']:.2f} kPa | tau_s {tau:.3f} kPa ({c['tau_source']}; used {round(tau, 1):g}; own "
              f"loop {c['tau_fit_kPa']:.2f}) | implied mu_eff {c['mu_eff_implied']:.4f}")
    (RES / "friction_calibration.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print("written", RES / "friction_calibration.json")


if __name__ == "__main__":
    main()
