"""Channel-die (plane-strain) compression of the printed crown disks: finite elements with the trained visco model
(A + B + C; AB or NODE springs in B and C), to compare with the tests in experimental/. Nothing is trained.

The tests (experimental/CrownDisk_A60_A70_A95_0p01ps_4p8mm.xlsx, videos in experimental/Crown/; 16 Dec 2026)
  Disks of 40 mm diameter and 10.5 mm thickness: an A30 Black matrix with the Columbia crown of A60 Black, A70 Black or
  A95 Grey through the thickness. Each disk is compressed across its vertical diameter between flat platens inside a
  channel whose walls hold its two faces (plane strain). The top platen moves down 4.8 mm (diametral strain 0.12) at
  0.4 mm/s (0.01 /s) and back to its start at the same speed. Two tests per crown; columns: platen displacement [mm],
  force [N], time [s].

The model
  coin      fem_crown.py: geometry/columbia_crown_round.png, half model with mirror symmetry (u1 = 0 on x = 0),
            body-fitted O-grid (mesh m20: 2400 Q1 elements), the element material by majority of its samples.
  element   fem_planestrain.py: plane strain (lam3 = 1), mean dilatation (Q1-P0) with a volumetric penalty, the
            validated material point of fem_core.py evaluated at the isochoric deformation.
  depth     10.5 mm (the force of the half model x 2 = the coin's force).
  platens   rigid and frictionless (fem_crown.CoinRun: active set over the rim nodes); the bottom platen is fixed and
            its apex node pinned.
  walls     frictionless by default; --wall-tau gives the sliding stress tau_s [kPa] of the wall friction (Tresca with
            the elastic slip --wall-slip, fem_planestrain.PlaneStrainFE.set_wall_friction; output suffix
            _tau<tau_s>kPa). The friction of the top platen on the walls, f_p, is not in the FE: the figures add it to
            the platen force (results/channel/friction_calibration.json).
  program   one load-unload cycle of the diametral strain eps_d = g / D at 0.01 /s to 0.12 and back to g = 0 (steps of
            fem_crown.DEPS, graded from 1e-3 s by 1.25 at the start and at the reversal). When the top platen loses
            the coin (lift-off, located by bisection), the coin recovers freely while the platen keeps moving up to its
            start (steps from 1e-3 s growing by 1.25 up to the regular step); the gap between the platen and the top of
            the coin is monitored (it must stay positive: no re-contact).

Outputs (results/channel/): channel_<case>.npz (steps, frames, the displacement of every step), channel_<case>_force.csv,
channel_<case>_log.txt; <case> = <mapping>_<spring>_<mesh>[_<suffix>], e.g. A95crown_AB_m20.

Usage (from loading_scenarios/fem)
  py -3.13 -B crown_channel.py --mapping A95crown --spring AB              (mesh m20)
  py -3.13 -B crown_channel.py --mapping A95crown --spring AB --mesh m10   (smoke test)
"""
from __future__ import annotations

import argparse
import math
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))    # loading_scenarios: ls_models.py (NumPy only, imported read only)

import numpy as np  # noqa: E402

import fem_crown as CR  # noqa: E402
import ls_models as LM  # noqa: E402

OUT = HERE / "results" / "channel"
THICK = 10.5                # mm, disk thickness = channel width
EPS_PEAK = 0.12             # diametral strain at the reversal (4.8 mm)
MAPPINGS = {"A60crown": {"disk": "A30 Black", "crown": "A60 Black"},
            "A70crown": {"disk": "A30 Black", "crown": "A70 Black"},
            "A95crown": {"disk": "A30 Black", "crown": "A95 Grey"}}
Q_S33, Q_P = 17, 18         # extra columns of the Gauss-point quantities: sigma_33 and the element pressure


RECAL_AB_VARIANTS = ("R1", "R2", "R2b", "R3")
RECAL_CSV = HERE.parent / "results" / "recalibration.csv"
P_DESC = {m: LM.p_of(m) for m in ("A30 Black", "A60 Black", "A70 Black", "A95 Grey")}   # P of the trained or held-out
RECAL_WARNING = ("WARNING: ../results/recalibration.csv was fitted with the published branch A, before the branch A of "
                 "27 Dec 2026 (mu_A, N_A from the P_z head); its factors are applied here to the current model, not "
                 "refitted to it")


def recal_factors(variant, mats):
    """(k_A, k_B, k_C) per material from the per-material refit of the AB springs (recalibrate_newdata.py). A60 Black
    was not refitted (no plane-strain or tension tests): ln k interpolated linearly in P between A30 and A70.
    27 Dec 2026: the factors were fitted with the published branch A; they are applied to the current model with a
    warning (RECAL_WARNING), not refitted."""
    import csv
    rows = [r for r in csv.DictReader(line for line in open(RECAL_CSV, encoding="utf-8") if not line.startswith("#"))
            if r["variant"] == variant]
    k = {r["material"]: tuple(float(r[c]) for c in ("k_A", "k_B", "k_C")) for r in rows}
    if "A60 Black" in mats:
        w = (P_DESC["A30 Black"] - P_DESC["A60 Black"]) / (P_DESC["A30 Black"] - P_DESC["A70 Black"])
        k["A60 Black"] = tuple(math.exp((1 - w) * math.log(a) + w * math.log(b))
                               for a, b in zip(k["A30 Black"], k["A70 Black"]))
    return {m: k[m] for m in mats}


def scale_table(table, k):
    """Multiply mu_A, mu_B and mu_C of every material of an AB MaterialTable (27 Dec 2026: one mu_A per material, A60
    included; the second mu_A of the former mixed branch A of A60 is removed)."""
    for i, m in enumerate(table.materials):
        kA, kB, kC = k[m]
        table.arrays["muA"][i] *= kA
        table.arrays["muB"][i] *= kB
        table.arrays["muC"][i] *= kC


def layout(mesh, mapping):
    """fem_crown.coin_layout (geometry and classes) with the materials of the channel tests."""
    X, conn, cls_e, _, _, info = CR.coin_layout(mesh, "A60crown")
    mp = MAPPINGS[mapping]
    mats = sorted({mp[c] for c in CR.CLASSES}, key=CR.ORDER.index)
    mat_e = np.array([mats.index(mp[CR.CLASSES[c]]) for c in cls_e])
    return X, conn, cls_e, mats, mat_e, dict(info, mapping=mapping, map=mp)


class ChannelRun(CR.CoinRun):
    """fem_crown.CoinRun with the plane-strain post-processing and the program of the channel tests."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.min_gap, self.free_steps = math.inf, 0
        self.W_fric, self.E_stick = 0.0, 0.0   # wall friction (half coin): dissipated by sliding, stick springs [mJ]

    def commit(self, subs, phase):
        """fem_crown's bookkeeping, one sub-step at a time, plus the wall friction: the energy dissipated by sliding
        over the sub-step and the elastic energy of the stick springs at its end (the stick points travel in the
        state)."""
        for s in subs:
            dW, self.E_stick = self.fe.friction_energy(s["U"], s["state"], self.state)
            self.W_fric += dW
            super().commit([s], phase)
            self.steps[-1]["W_fric"], self.steps[-1]["E_stick"] = self.W_fric, self.E_stick

    # ---- Gauss-point quantities: isochoric for the energies, plane-strain Cauchy stress ---------------------------
    def q_at(self, U, state):
        import fem_planestrain as PE
        F = self.FL.gauss_F(self.fe, U)
        J = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
        Fb = F * (J ** (-1.0 / 3.0))[:, None, None]
        qv = np.asarray(self.qfn(self.FC.jnp.asarray(Fb), self.FC.jnp.asarray(state), self.fe._prm))
        p, _ = self.fe.pressure(U)
        pg = np.repeat(p, 4)
        sig, s33, _ = PE.plane_strain_stress(F, PE.deviatoric_from_isochoric(qv[:, 0:3]), pg)
        qv = np.concatenate([qv, s33[:, None], pg[:, None]], 1)
        qv[:, 0], qv[:, 1], qv[:, 2] = sig[:, 0, 0], sig[:, 1, 1], sig[:, 0, 1]
        return Fb, qv

    def frame(self, kind):
        super().frame(kind)
        e = self.frames[-1]
        q = self.last["q"]
        e["s33_e"] = q[:, Q_S33].reshape(self.ne, 4).mean(1).astype(np.float32)
        p, th = self.fe.pressure(self.U)
        e["p_e"], e["theta_e"] = p.astype(np.float32), th.astype(np.float32)
        e["E_vol"] = self.fe.volumetric_energy(self.U)
        e["W_fric"], e["E_stick"] = self.W_fric, self.E_stick

    # ---- the test's program ------------------------------------------------------------------------------------------
    def run_cycle(self, eps_pk):
        FC, log, c = self.FC, self.log, self.cycle
        rec = dict(cycle=c, eps_peak=eps_pk, t_start=self.t, t_contact=self.t, eps_contact=0.0)
        self.lift_bracket = None
        lam, t, ends = FC.load_program([1.0, 1.0 - eps_pk, 1.0], CR.RATE, dlam=self.deps)
        g_prog = (1.0 - lam) * CR.D
        g_prog[-1] = 0.0
        k_peak = int(ends[1])
        t_peak, g_peak, t_end = float(t[k_peak]), float(g_prog[k_peak]), float(t[-1])
        self.program.append(dict(t=t, g=g_prog, k_peak=k_peak, cycle=c))
        next_frame = CR.FRAME_DT
        for k in range(1, len(t)):
            phase = "load" if k <= k_peak else "unload"
            self.advance(t[k], g_prog[k], phase)
            self.n_done += 1
            if phase == "unload" and not self.act_top:
                self.frame("lift_off")
                s2 = self.steps[-2]
                g_lo, g_hi = self.lift_bracket or (s2["g"], self.g)
                log(f"   lift-off in step {k}: last contact at eps_d {s2['eps']:.6f} (F {2 * s2['F']:.4g} N), free at "
                    f"{g_hi / CR.D:.6f} ({CR.LIFT_BISECT} halvings); coin height {self.steps[-1]['H_apex']:.5f} mm; "
                    f"wall {time.perf_counter() - self.T0:.0f} s")
                rec.update(t_liftoff=self.t, g_liftoff=0.5 * (g_lo + g_hi))
                break
            if k == k_peak:
                self.frame("peak")
                rec.update(t_peak=self.t, F_peak=self.F)
                log(f"   peak: t {self.t:.3f} s, eps_d {self.g / CR.D:.4f}, F {2 * self.F:.5g} N (coin), contact "
                    f"half-width {self.steps[-1]['contact_half_width']:.3f} mm, wall {time.perf_counter() - self.T0:.0f} s")
            elif self.t >= next_frame - 1e-9:
                self.frame(phase)
                next_frame = math.floor(self.t / CR.FRAME_DT + 1e-9) * CR.FRAME_DT + CR.FRAME_DT
            if k % 10 == 0 or self.pilot:
                self.progress(k, len(t) - 1, phase)
            if self.pilot and self.n_done >= self.pilot:
                return False
        else:
            raise RuntimeError("the top platen did not lose the coin before returning to its start")
        self.free_recovery(t_end, lambda tt: max(0.0, g_peak - CR.RATE * CR.D * (tt - t_peak)))
        self.frame("end")
        rec.update(t_end=self.t, H_end=self.steps[-1]["H_apex"])
        self.cycles.append(rec)
        return True

    def free_recovery(self, t_end, g_of_t):
        """From lift-off to t_end: the coin is free on top while the platen moves up (g_of_t); steps from HOLD_H0
        growing by HOLD_RATIO up to the regular step. The gap platen - top of the coin is recorded at every step."""
        self.top_on, self.dU_prev = False, None
        h_reg = self.deps / CR.RATE
        L = t_end - self.t
        hs, tot, h = [], 0.0, CR.HOLD_H0
        while tot + h < L - 1e-9:
            hs.append(h)
            tot += h
            h = min(h * CR.HOLD_RATIO, h_reg)
        hs.append(L - tot)
        if len(hs) > 1 and hs[-1] < 0.5 * hs[-2]:
            hs[-2] += hs.pop()
        th = self.t + np.cumsum(hs)
        th[-1] = t_end
        next_frame = math.floor(self.t / CR.FRAME_DT + 1e-9) * CR.FRAME_DT + CR.FRAME_DT
        for j, tb in enumerate(th):
            U0 = self.U
            pred = self.dU_prev if self.dU_prev is not None else np.zeros_like(self.U)
            gb = g_of_t(tb)
            subs = self.solve_interval(self.U, self.state, self.t, tb, self.g, gb, pred, frozenset(), self.act_bot)
            gap = (CR.R - gb) - self.top_y(subs[-1]["U"])
            self.min_gap = min(self.min_gap, gap)
            self.commit(subs, "free")
            self.steps[-1]["gap"] = gap
            self.dU_prev = self.U - U0
            self.free_steps += 1
            if gap < -CR.PEN_TOL:
                self.log(f"      WARNING: the recovering coin reaches the platen at t {self.t:.3f} s (gap {gap:.2e} mm)")
            if self.t >= next_frame - 1e-9 and j < len(th) - 1:
                self.frame("free")
                next_frame = math.floor(self.t / CR.FRAME_DT + 1e-9) * CR.FRAME_DT + CR.FRAME_DT
            if j % 10 == 0:
                s = self.steps[-1]
                self.log(f"   free step {j + 1}/{len(th)}: t {self.t:.3f} s, platen g {self.g:.4f} mm, coin height "
                         f"{s['H_apex']:.5f} mm, gap {gap:.4f} mm, Newton {s['newton']}, wall {s['wall']:.0f} s")


# ======================================================================================================================
# Output
# ======================================================================================================================
def save(case, run, X, conn, cls_e, mats, info, logbuf, out, kappa):
    out.mkdir(parents=True, exist_ok=True)
    arr = CR.step_arrays(run)
    arr["step_gap"] = np.array([s.get("gap", np.nan) for s in run.steps], float)
    arr.update(CR.frame_arrays(run))
    for k in ("s33_e", "p_e", "theta_e"):
        arr[k] = np.stack([f[k] for f in run.frames])
    arr["frame_E_vol"] = np.array([f["E_vol"] for f in run.frames], float)
    arr["frame_W_fric"] = np.array([f["W_fric"] for f in run.frames], float)
    arr["frame_E_stick"] = np.array([f["E_stick"] for f in run.frames], float)
    arr["step_W_fric"] = np.array([s.get("W_fric", 0.0) for s in run.steps], float)
    arr["wall_tau"], arr["wall_slip"] = run.fe.wall_tau, run.fe.wall_slip
    arr["U_hist"] = np.array(run.U_hist, np.float32)
    arr["t_hist"] = np.concatenate([[0.0], arr["step_t"]])
    arr["g_hist"] = np.concatenate([[0.0], arr["step_g"]])
    arr.update(X=X, conn=conn, class_elem=cls_e, mat_elem=run.fe.mat_elem, materials=np.array(mats),
               class_names=np.array(CR.CLASSES), gauss_xy=run.fe.gauss_points(), w_gp=run.w_gp, rim=info["rim"],
               sym=info["sym"], apex_top=info["apex_top"], apex_bot=info["apex_bot"], R=CR.R, D=CR.D, thick=THICK,
               rate=CR.RATE, eps_peak=run.eps_max, deps=run.deps, n=info["n"], kappa=kappa,
               cycle_keys=np.array(CR.CYCLE_KEYS),
               cycle_table=np.array([[c.get(k, np.nan) for k in CR.CYCLE_KEYS] for c in run.cycles],
                                    float).reshape(-1, len(CR.CYCLE_KEYS)))
    np.savez_compressed(out / f"channel_{case}.npz", **arr)
    lines = ["step,t_s,phase,platen_disp_mm,diametral_strain,force_coin_N,force_bottom_coin_N,coin_height_mm,"
             "contact_nodes_top,contact_nodes_bottom,contact_half_width_mm,newton_iterations,active_set_iterations,"
             "halvings_depth,ext_work_coin_mJ,gap_platen_coin_mm"]
    lines.append(f"0,0,rest,0,0,0,0,{CR.D:.8f},1,0,0,0,0,0,0,")
    for i, s in enumerate(run.steps):
        gap = s.get("gap", None)
        lines.append(f"{i + 1},{s['t']:.6f},{s['phase']},{s['g']:.8f},{s['eps']:.8f},{2 * s['F']:.8e},"
                     f"{2 * s['F_bottom']:.8e},{s['H_apex']:.8f},{s['n_top']},{s['n_bot']},"
                     f"{s['contact_half_width']:.6f},{s['newton']},{s['as_it']},{s['depth']},{2 * s['Wext']:.8e},"
                     + ("" if gap is None else f"{gap:.6f}"))
    (out / f"channel_{case}_force.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / f"channel_{case}_log.txt").write_text("\n".join(logbuf) + "\n", encoding="utf-8")


def summary(case, run, mats, wall):
    st = run.steps
    F = np.array([s["F"] for s in st])
    k_pk = int(np.argmax(F))
    s = st[k_pk]
    rec = run.cycles[0] if run.cycles else {}
    L = [f"== summary ({case})",
         f"   peak force {2 * F[k_pk]:.5g} N (coin, depth {THICK:g} mm) at t {s['t']:.3f} s, eps_d {s['eps']:.4f} "
         f"(platen {s['g']:.3f} mm); contact half-width {s['contact_half_width']:.3f} mm"]
    L += CR.envelope_lines(s["env"], mats, "at the peak,")
    if "g_liftoff" in rec:
        L.append(f"   lift-off at eps_d {rec['g_liftoff'] / CR.D:.5f} (platen {rec['g_liftoff']:.3f} mm), t "
                 f"{rec['t_liftoff']:.3f} s")
    if "t_end" in rec:
        L.append(f"   end (platen back at g = 0): t {rec['t_end']:.3f} s, coin height {rec['H_end']:.5f} mm (diametral "
                 f"strain {1 - rec['H_end'] / CR.D:.5f}); smallest gap platen - coin top after lift-off "
                 f"{run.min_gap:.4f} mm ({run.free_steps} free steps)")
    bal = max(abs(x["F"] - x["F_bottom"]) for x in st) / max(abs(F).max(), 1e-30)
    L.append(f"   platen force balance |F_top - F_bottom| <= {bal:.1e} of the peak")
    for ph in ("load", "unload", "free"):
        nn = np.array([x["newton"] for x in st if x["phase"] == ph])
        aa = np.array([x["as_it"] for x in st if x["phase"] == ph])
        if len(nn):
            L.append(f"   {ph}: {len(nn)} steps; element evaluations per step mean {nn.mean():.2f} (max {nn.max()}); "
                     f"active-set solves per step mean {aa.mean():.2f} (max {aa.max()}); unsettled sets "
                     f"{sum(1 for x in st if x['phase'] == ph and not x['as_ok'])}")
    L.append(f"   steps halved: {sum(1 for x in st if x['depth'] > 0)} sub-steps from halving")
    L.append(f"   local residual <= {max(x['res_B'] for x in st):.1e} (B), {max(x['res_C'] for x in st):.1e} (C); "
             f"tau / cap_min <= {max(x['tau_over_cap'] for x in st):.3f}; max |T| / P_SCALE <= "
             f"{max(x['T_over_PS'] for x in st):.4f}; SDIRK2 error indicator <= "
             f"{max(max(x['err_B'], x['err_C']) for x in st):.1e}")
    if run.fe.table.spring == "AB":
        xb = np.array([x["xB_by_mat"] for x in st]).max(0)
        xc = np.array([x["xC_by_mat"] for x in st]).max(0)
        L.append("   AB chain stretch / locking stretch: x_B <= " + ", ".join(f"{CR.SHORT[m]} {v:.6f}"
                                                                          for m, v in zip(mats, xb))
                 + "; x_C <= " + ", ".join(f"{CR.SHORT[m]} {v:.6f}" for m, v in zip(mats, xc))
                 + f"; Gauss points past the clamp: B {max(x['clamp_B'] for x in st)}, C {max(x['clamp_C'] for x in st)}")
    env = np.array([x["env"] for x in st]).max(0)
    L += CR.envelope_lines(env, mats, "whole run,")
    orders = []
    floor = 1e-12 * float(np.abs(F).max())
    for x in st:
        r = x["hist"]
        for k in range(1, len(r) - 1):
            if r[k + 1] > 1e3 * floor and r[k] < r[k - 1] and r[k + 1] < r[k]:
                orders.append(math.log(r[k + 1] / r[k]) / math.log(r[k] / r[k - 1]))
    if orders:
        L.append(f"   Newton order: median {np.median(orders):.2f} ({len(orders)} triples)")
    for f in run.frames:
        if f["kind"] in ("peak", "lift_off", "end"):
            Ein = f["E_psi"] + f["E_D"].sum() + f["E_vol"] + f["W_fric"] + f["E_stick"]
            th = f["theta_e"]
            L.append(f"   {f['kind']}: external work {2 * f['Wext']:.5g} mJ (coin); stored {2 * f['E_psi']:.5g}, dissipated "
                     f"B {2 * f['E_D'][0]:.5g} C {2 * f['E_D'][1]:.5g}, wall friction {2 * f['W_fric']:.5g} (+ stick {2 * f['E_stick']:.2g}), "
                     f"volumetric (penalty) {2 * f['E_vol']:.2e}; "
                     f"balance error {(f['Wext'] - Ein) / max(abs(f['Wext']), 1e-30):.2e} of the work; max |theta - 1| "
                     f"{np.abs(th - 1).max():.1e}; sigma_33 (walls) element mean min {f['s33_e'].min():.4f} MPa")
    L.append(f"   wall time {wall:.0f} s ({wall / 60:.1f} min); {len(st)} steps; "
             f"{int(sum(x['newton'] for x in st))} element evaluations")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mapping", default="A95crown", choices=tuple(MAPPINGS))
    ap.add_argument("--spring", default="AB", choices=("AB", "NODE"))
    ap.add_argument("--mesh", default="m20", choices=tuple(CR.MESHES))
    ap.add_argument("--n-sub", type=int, default=8)
    ap.add_argument("--deps", type=float, default=CR.DEPS)
    ap.add_argument("--kappa-factor", type=float, default=None)
    ap.add_argument("--wall-tau", type=float, default=0.0,
                    help="shear stress at which the faces slide on the walls [kPa] (0: frictionless walls)")
    ap.add_argument("--wall-slip", type=float, default=1e-2, help="elastic slip of the wall friction [mm]")
    ap.add_argument("--recal", default=None, choices=RECAL_AB_VARIANTS,
                    help="spring moduli of a per-material refit (../results/recalibration.csv, AB springs): "
                         "R2 = compression + plane strain, R3 = compression + plane strain + tension (all modes); "
                         "fitted with the published branch A (a warning is printed)")
    ap.add_argument("--crown-k", type=float, default=None,
                    help="sensitivity: multiply mu_A, mu_B and mu_C of the crown material by this factor (AB springs; "
                         "the disk keeps the model of the paper)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--pilot", type=int, default=0, help="run N steps and stop (no output files)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    import fem_core as FC
    import fem_lion as FL
    import fem_planestrain as PE
    kf = PE.KAPPA_FACTOR if a.kappa_factor is None else a.kappa_factor
    out = Path(a.out)
    if a.recal and a.spring != "AB":
        raise SystemExit("--recal: the refit factors of recalibration.csv are those of the AB springs")
    if a.crown_k is not None and a.spring != "AB":
        raise SystemExit("--crown-k scales the moduli of the AB springs")
    if not a.suffix:
        parts = (([a.recal] if a.recal else []) + ([f"crownk{a.crown_k:g}"] if a.crown_k is not None else [])
                 + ([f"tau{a.wall_tau:g}kPa"] if a.wall_tau > 0 else []))
        a.suffix = "_".join(parts)
    case = f"{a.mapping}_{a.spring}_{a.mesh}" + (f"_{a.suffix}" if a.suffix else "")
    logbuf = []
    if not a.pilot:
        out.mkdir(parents=True, exist_ok=True)
    live = None if a.pilot else open(out / f"channel_{case}_log.txt", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logbuf.append(msg)
        if live:
            live.write(msg + "\n")
            live.flush()

    X, conn, cls_e, mats, mat_e, info = layout(a.mesh, a.mapping)
    log(f"FE channel-die test of the crown disk, case {case}; crown_channel.py, {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"   code md5: crown_channel {CR._md5(__file__)}, fem_planestrain {CR._md5(PE.__file__)}, fem_crown "
        f"{CR._md5(CR.__file__)}, fem_core {CR._md5(FC.__file__)}, fem_lion {CR._md5(FL.__file__)}, ls_models "
        f"{CR._md5(FC.LM.__file__)}, ls_node {CR._md5(FC.LN.__file__)}; jax {FC.jax.__version__}, x64; "
        f"{platform.processor()}, {os.cpu_count()} logical cores")
    log(f"   disk D {CR.D:g} mm, depth {THICK:g} mm, plane strain (Q1-P0 mean dilatation, kappa factor {kf:g}); half "
        f"model; O-grid n = {info['n']}: {len(conn)} elements, {2 * len(X)} dofs; crown {int(cls_e.sum())} elements; "
        f"mapping {info['map']}")
    log(f"   program: eps_d = g / D at {CR.RATE:g} /s to {EPS_PEAK:g} and back to g = 0 (d eps {a.deps:g}); free "
        f"recovery after lift-off while the platen returns; springs {a.spring}; SDIRK2 with {a.n_sub} substeps")
    table = FC.MaterialTable(a.spring, mats)
    if a.recal:
        k = recal_factors(a.recal, mats)
        scale_table(table, k)
        log(f"   spring moduli of the refit {a.recal} (../results/recalibration.csv, factors k_A, k_B, k_C on mu_A, mu_B, "
            f"mu_C): " + "; ".join(f"{CR.SHORT[m]} {k[m][0]:.3f} {k[m][1]:.3f} {k[m][2]:.3f}" for m in mats)
            + ("; A60 (not refitted: no plane-strain or tension tests) interpolated in ln k between A30 and A70, "
               "linear in P" if "A60 Black" in mats else ""))
        log("   " + RECAL_WARNING)
    else:
        log("   spring moduli: the model of the paper (no refit factors)")
    if a.crown_k is not None:
        crown_mat = MAPPINGS[a.mapping]["crown"]
        scale_table(table, {m: ((a.crown_k,) * 3 if m == crown_mat else (1.0, 1.0, 1.0)) for m in mats})
        log(f"   SENSITIVITY: mu_A, mu_B and mu_C of the crown ({CR.SHORT[crown_mat]}) multiplied by {a.crown_k:g}; the "
            f"disk keeps the model of the paper; kappa from the unscaled moduli")
    t0 = time.perf_counter()
    fe = PE.PlaneStrainFE(X, conn, mat_e, table, kernel=PE.PlaneStrainKernel(table, n_sub=a.n_sub), thickness=THICK,
                          kappa_factor=kf)
    if a.wall_tau > 0:
        fe.set_wall_friction(tau0=a.wall_tau / 1000.0, slip=a.wall_slip)
        log(f"   wall friction (Tresca, elastic slip): the faces stick to the walls until the shear stress reaches "
            f"{a.wall_tau:g} kPa, then slide with it against the slip; elastic slip {a.wall_slip:g} mm; body force "
            f"2 tau / t (two faces)")
    else:
        log("   walls frictionless")
    log(f"   kappa {fe.kappa[0]:.4g} MPa (factor {kf:g} x max E0 / 3; E0 = "
        + ", ".join(f"{CR.SHORT[m]} {e:.4g}" for m, e in zip(mats, table.small_strain_modulus())) + " MPa)")
    run = ChannelRun(fe, info, log, FC, FL, peaks=[EPS_PEAK], deps=a.deps, gp_frames=False, pilot=a.pilot,
                     keep_U=True)
    run.run()
    wall = time.perf_counter() - t0
    if a.pilot:
        for s in run.steps:
            log(f"   pilot step: t {s['t']:.5f} s, eps_d {s['eps']:.6f}, F {2 * s['F']:.5e} N (coin), F_bottom "
                f"{2 * s['F_bottom']:.5e} N, contact {s['n_top']}/{s['n_bot']}, sets {s['as_it']}, evaluations "
                f"{s['newton']}, residuals {['%.1e' % r for r in s['hist']]} (tol {s['tol']:.1e})")
        log(f"pilot: {len(run.steps)} steps in {wall:.1f} s (incl. compilation)")
        return
    for ln in summary(case, run, mats, wall):
        log(ln)
    if live:
        live.close()
    save(case, run, X, conn, cls_e, mats, info, logbuf, out, fe.kappa[0])
    print(f"written {out / ('channel_' + case)}.npz / _force.csv / _log.txt", flush=True)


if __name__ == "__main__":
    main()
