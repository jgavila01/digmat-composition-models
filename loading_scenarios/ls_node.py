"""The published visco model with NODE springs in B and C, under any diagonal (principal) deformation.
NumPy float64, no jax; checkpoints are only read.

The published visco model has two trained variants of the B and C springs (visco/nn_flow/nn_flow.ipynb):
  AB    Arruda-Boyce springs: ls_models.Model;
  NODE  this module: ls_node.ModelNODE.
Branch A, the flow law of B and C, the 3D form, the stress cap, the kinematics, the clock and the time integration are
the same in both. They are imported from ls_models.py; only the spring of B and C is defined here.

Checkpoints
  B, C  visco/nn_flow/saved/BB3_3branch_NODE_legacyseq_Aseries__PonlyMasked6D.pkl (md5 f866649a...):
        meta alpha_mode_B = alpha_mode_C = "NODE", best_global_epoch = last_global_epoch = 3000, P_SCALE 225,
        integrator "bc_integrator 2026-11-02 sdirk2" (atol_x 1e-5, atol_P 1e-3, n_max 256); key "bb3_params".
  A     visco/nn_flow/saved/eq_AB_Aseries.pkl, the same file as the AB variant: mu_A, N_A from the MLP 1-8-2 of
        P_z = (P - 81.822) / 12.6248 (27 Dec 2026; ls_models.BranchA).

NODE spring (nn_flow.ipynb, cell "A7_core_ABNODE_UNIFIED": _flow_alpha_NODE_scalar, _offset_energy_NODE,
alpha_NODE_B, alpha_NODE_C; ALPHA_NODE_STEPS = 16 in cell A7.config). An I1-only energy, alpha = 2 dPsi/dI1e:
    alpha(I1e) = 2 (y(1) + c) + 1e-6,       c = softplus(E(Z)),       E = mlp_alpha_X (input Z, 1 output)
    y(0) = I1e - 3,   dy/du = f(y, Z) y on u in [0, 1],               f = mlp_alpha_flow_X (input [y, Z], 1 output)
  The notebook integrates y with 16 fixed steps, h = 1/16, of the exponential update y <- y exp(h f(y, Z)). That
  update keeps the sign of y, so alpha >= 2c + 1e-6 when I1e >= 3. The trained model IS this 16-step map, so it is
  replicated step for step here, not refined (results/node_checks.txt, check 1, gives the size of the difference).
  MLPs: two tanh hidden layers of 32, linear output (the notebook's mlp_forward_head).
  Z = [0, (P - 81.822) / 12.6248, 0, 0, 0, 0] (P only, as for AB).
AB spring, for comparison (ls_models.SpringAB, head mlp_eqX):
    alpha(I1e) = (mu/3)(sqrt N/lc) Linv(clip(lc/sqrt N, 0, 1 - 1e-4)), lc = sqrt(I1e/3).
Both springs depend on I1e only and both enter as s_i = alpha(I1e) (lam_e,i^2 - I1e/3). So the 3D form of
ls_models (I1e = sum of lam_e,i^2) applies to NODE with no new assumption. With lam = (l, l^-1/2, l^-1/2) it gives
the notebook's I1e = lam_e^2 + 2/lam_e exactly.

Flow of B and C: the same form in both variants (cell A7.1 v7, evaluate()):
    gdot = tau_f softplus(clip(g([tau_f, I1v, 0, 0, Z]), -13.8, 6)),  tau_f = min(tau, lam_1 P_SCALE/sqrt 3),
    g = mlp_flow_X. Only the weights differ: each checkpoint trained its flow together with its own spring.

Usage (from loading_scenarios/):
    import ls_models as LM, ls_node as LN
    m = LN.ModelNODE("A30 Black")
    out = LM.simulate(m, lam1, t, mode, lam2=None)   # same modes and outputs as with LM.Model (LN.simulate is the same)
  A60 Black, held out of training, is built the same way: LN.ModelNODE("A60 Black") has every branch at its P = 86.8
  (LM.p_of; branch A from the P_z head, as for the trained materials; 27 Dec 2026).
Checks: py -3.13 ls_node.py [--skip-jax]  ->  results/node_checks.txt (about 8 min)
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

import ls_models as LM
from ls_models import BranchA, BranchBC, clock, nrmse, simulate, stretches  # noqa: F401  (shared, re-exported)

NEW_BC_NODE = LM.SAVED / "BB3_3branch_NODE_legacyseq_Aseries__PonlyMasked6D.pkl"
NODE_STEPS = 16        # ALPHA_NODE_STEPS of nn_flow.ipynb (cell A7.config); h = 1 / NODE_STEPS
NODE_EPS = 1e-6        # eps of alpha_NODE_B / alpha_NODE_C


class SpringNODE:
    """NODE spring of nn_flow (B or C): alpha(I1e) = 2 (y(1) + softplus(E(Z))) + 1e-6, 16 exponential steps."""

    def __init__(self, head_flow, head_off, Z, n_steps=NODE_STEPS):
        self.f = LM.Head(head_flow, fixed=Z, n_var=1)          # f(y, Z): inputs [y, Z], Z folded into the first bias
        self.c = LM.softplus(float(LM.Head(head_off)(Z)[0]))  # c = softplus(E(Z))
        self.n_steps = int(n_steps)
        self.h = 1.0 / float(n_steps)

    def y1(self, I1e):
        y = I1e - 3.0
        for _ in range(self.n_steps):
            y = y * math.exp(self.h * float(self.f((y,))[0]))
        return y

    def alpha(self, I1e):
        return 2.0 * (self.y1(I1e) + self.c) + NODE_EPS


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


class ModelNODE:
    """The published visco model with NODE springs at one material (drop-in for ls_models.Model in LM.simulate).
    A trained material or A60 Black (held out of training): every branch at the material's P (LM.p_of; 27 Dec 2026)."""
    spring_kind = "NODE"

    def __init__(self, material, n_steps=NODE_STEPS):
        self.material, self.P = material, LM.p_of(material)
        eq, ck = LM.load_ckpt(LM.NEW_EQ), LM.load_ckpt(NEW_BC_NODE)
        meta = ck["meta"]
        expect = {"alpha_mode_B": "NODE", "alpha_mode_C": "NODE", "use_C": True, "P_SCALE": LM.P_SCALE,
                  "visco_descriptor_mode": "P_ONLY_MASKED_KEEPDIM_ZSCORE"}
        bad = {k: meta.get(k) for k, v in expect.items() if meta.get(k) != v}
        if bad:
            raise ValueError(f"{NEW_BC_NODE.name}: unexpected meta {bad} (expected {expect})")
        bc = ck["bb3_params"].__dict__
        z = LM.z_bc(self.P)
        self.A = BranchA(eq, self.P)
        self.B = BranchBC(SpringNODE(bc["mlp_alpha_flow_B"], bc["mlp_alpha_B"], z, n_steps), bc["mlp_flow_B"], z)
        self.C = BranchBC(SpringNODE(bc["mlp_alpha_flow_C"], bc["mlp_alpha_C"], z, n_steps), bc["mlp_flow_C"], z)
        self.ckpt_md5 = _md5(NEW_BC_NODE)
        self.meta = meta


# ======================================================================================================================
# Checks: py -3.13 ls_node.py [--skip-jax] -> results/node_checks.txt. Read-only use of visco/: the checkpoints, the
# certificate's stored references (visco/certificate/refs, runs) and, for the SDIRK2 replica of check 3, the
# certificate's JAX port (models_jax.py) with visco/bc_integrator.py, imported without writing bytecode.
# ======================================================================================================================
_HERE = Path(__file__).resolve().parent
_SAVED = LM.SAVED
_CERT = LM.ROOT / "visco" / "certificate"
_NPZ = LM.ROOT / "data_visco" / "training" / "UC_visco_ALL_AgVe_MULTI_physical_time.npz"
_A60_XLSX = LM.ROOT / "data_uniaxial" / "RawData" / "A60black.xlsx"
_MATS = ("A30 Black", "A50 Black", "A70 Black", "A85 Grey", "A95 Grey")
_RATES = ("0p001ps", "0p01ps", "0p1ps", "0p5ps")
_GAUGE_RATES = (2.6e-4, 2.9e-3, 1.3e-2, 2.9e-2)     # strain rates of the isotropy check (check 4), 1/s
_A60_P = LM.P_HELD_OUT["A60 Black"]                 # 86.8
_A60_SPECIMENS = {"Specimen 1": 0.5, "Specimen 2": 0.5, "Specimen 3": 0.1, "Specimen 4": 0.1, "Specimen 5": 0.1,
                  "Specimen 6": 0.01, "Specimen 7": 0.01, "Specimen 8": 0.001}   # nn_flow.ipynb cell 54
_A60_RATES = (0.001, 0.01, 0.1, 0.5)
_A60_COLS = ("R²", "RMSE [MPa]", "NRMSE", "NRMSE [%]", "NRMSE load [%]", "NRMSE unload [%]", "N points")
_LOG = []

_CHOICES = """\
NODE springs of the published visco model: implementation checks of ls_node.py (written by `py -3.13 ls_node.py`)

Analysis choices (with the alternatives considered)
- Which NODE. The checkpoint's own training code: nn_flow.ipynb, cell A7_core_ABNODE_UNIFIED, with ALPHA_NODE_STEPS
  = 16 (cell A7.config), the cell that wrote the checkpoint (meta mode_tag NODE, version
  BB3_Aseries_legacy_sequential_stateful_v3). Not used: an earlier NODE implementation, multimatNODE_visco.py (not
  part of this repository; nn_flow imports only EmbeddingParams from it, and only if present; its module name
  survives in the pickled classes of the checkpoints). Its NODE is an equilibrium NODE with explicit Euler,
  y <- y + h F y, 100 steps, y0 = max(I1 - 3, 0). The semiclosed_flow NODE (12 explicit steps, y clipped, g = 10
  tanh(f/10)) is a different model too.
- Discretization of y' = f(y) y. The 16 exponential steps y <- y exp(f/16) are replicated exactly, because the trained
  spring is that map. Rejected: integrating the ODE to convergence. It is a different function: check 1(b) gives the
  difference.
- 3D form. alpha(I1e) with I1e = sum of lam_e,i^2, in the ls_models branch (s_i = alpha (lam_e,i^2 - I1e/3), J2
  coaxial flow, P = P_SCALE tanh(.../P_SCALE)). It is the same spring interface as AB: both springs are I1-only, so
  there is no extra assumption. An I2 dependence cannot be identified from the uniaxial training data.
- Time integration. ls_models.simulate, unchanged: Radau on every sample interval, rtol 1e-9, atol 1e-11.
  - The notebooks integrate with SDIRK2 (visco/bc_integrator.py, atol_x 1e-5, atol_P 1e-3). The certificate showed
    that SDIRK2 agrees with Radau at rtol 1e-12 within 0.026 % of the data range on the 280 training cases
    (certificate of 27 Dec 2026; one case is off target only by two extra slope reversals).
  - Numbers produced by SDIRK2 (the training history, the stored A60 metrics) can therefore differ from a Radau run
    by about that much (the training history also by the change of branch A, see (2)). To separate that from an
    implementation error, check 3 also reruns the notebook's integrator (the SDIRK2 replica). Radau is kept for
    production because it is the reference that SDIRK2 is certified against, and because it is what the AB variant
    uses in every loading-scenario script.
- References, and what is compared with what:
  (2) Training curves, 5 materials x 4 rates, uniaxial compression (data_visco/training/UC_visco_ALL_AgVe_MULTI_
      physical_time.npz, sorted by time as the notebook). Compared with:
      - visco/certificate/refs/nnflow_NODE.npz: Radau, rtol 1e-12, of model_ref.py. That is an independent float64
        replica (on 2 Nov 2026, with the former branch A, it matched the notebooks' JAX evaluation of twelve models
        to 1.4e-11; visco/certificate/models.py). Its checkpoint md5 is checked, and so is the md5 of its branch-A
        checkpoint (recorded since 27 Dec 2026).
      - the training history row of the saved epoch (3000), evaluated by the notebook at the saved parameters
        (JAX + SDIRK2) with the branch A of that training, an MLP 6-32-32-2 of [Shore, P, embeddings]. Branch A is
        now the MLP 1-8-2 of P_z (27 Dec 2026), so the history is reported, not used as a check: its difference
        from this run includes the change of A;
      - the certificate's SDIRK2 run (runs/cert.npz).
      The reference and the SDIRK2 run agree with this run only if they were computed with the current branch A.
      The comparison with the reference is also given branch by branch (A, B, C): B and C do not depend on A.
      The NRMSE is the notebooks' own: rmse / ptp(P_data), with the model clipped to +-10 ptp (the clip never acts).
  (3) A60 Black, a composition held out of training: the stored A60_metrics_NODE.csv and A60_metrics_AB.csv.
      - The protocol is copied from nn_flow.ipynb, cells 54 and 58: the 8 specimens of A60black.xlsx (Specimen 6 at
        0.01 /s); one load-unload cycle per rate to the deepest specimen lambda (n_half = max(1600, ceil(T_half/0.05)
        + 1)); every branch at P = 86.8, as for a trained material (branch A from the P_z head, 27 Dec 2026); the
        sign is flipped so that compression is positive; the model is interpolated to the measured lambda, loading
        and unloading separately; R², RMSE and NRMSE are taken per rate.
      - Control: the AB variant (ls_models springs) through the same code.
  (4) Isotropy: equibiaxial lam(t) against uniaxial compression m = lam^-2, P_eb = -P_uc m^1.5, on synthetic cycles
      1 -> 1.14 -> 1 followed by a 100 s rest, at four strain rates from 2.6e-4 to 2.9e-2 /s.
- Agreement thresholds:
  - against the Radau reference: max |dP| <= 1e-6 of the data range (tolerance-limited);
  - against numbers produced by SDIRK2 with the same model (the training history excepted, see (2)): the
    certificate's criteria, max |dP| <= 0.2 % of the range and |dNRMSE| <= 2e-4, with about 1e-5 expected;
  - SDIRK2 replica against the stored A60 CSVs: round-off (the A60 metrics are printed with 5 decimals).
"""


def _log(s=""):
    print(s, flush=True)
    _LOG.append(s)


def _nrmse_nb(P_model, P_data):
    """The notebooks' NRMSE (nn_flow loss_fn_bb3; certificate metrics.nrmse)."""
    P_data = np.asarray(P_data, float)
    rng = max(float(np.max(P_data) - np.min(P_data)), 1e-8)
    P = np.clip(np.nan_to_num(np.asarray(P_model, float), nan=0.0, posinf=0.0, neginf=0.0), -10 * rng, 10 * rng)
    return float(np.sqrt(np.mean((P - P_data) ** 2)) / rng)


def _cert_import(name):
    """Read-only import of a module of visco/certificate (no bytecode is written there)."""
    import importlib
    import sys
    sys.dont_write_bytecode = True
    for p in (str(LM.ROOT / "visco"), str(_CERT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return importlib.import_module(name)


class _Track:
    """Wraps a spring and records the range of I1e it is evaluated at (every RHS evaluation, trial states included)."""

    def __init__(self, spring):
        self.spring, self.lo, self.hi = spring, math.inf, -math.inf

    def alpha(self, I1e):
        self.lo, self.hi = min(self.lo, I1e), max(self.hi, I1e)
        return self.spring.alpha(I1e)


def _tracked_node(material):
    m = ModelNODE(material)
    m.B.spring, m.C.spring = _Track(m.B.spring), _Track(m.C.spring)
    return m


def _training_curves():
    d = np.load(_NPZ, allow_pickle=True)
    M, R = d["Material"].astype(str), d["rate"].astype(str)
    out = {}
    for m in _MATS:
        for r in _RATES:
            idx = np.where((M == m) & (R == r))[0]
            idx = idx[np.argsort(d["time"][idx].astype(float), kind="mergesort")]
            out[(m, r)] = (d["time"][idx].astype(float), d["F11"][idx].astype(float), d["P11"][idx].astype(float))
    return out


def _train_range_ref():
    """I1e - 3 of the NODE springs on the 20 training curves, per material: max over the end-of-step states of the
    certificate's reference (refs/nnflow_NODE.npz, diag lam_e; uniaxial I1e = lam_e^2 + 2/lam_e)."""
    ref = np.load(_CERT / "refs" / "nnflow_NODE.npz")
    out = {}
    for mat in _MATS:
        out[mat] = {}
        for br in ("B", "C"):
            v = [ref[f"{mat.replace(' ', '_')}__{r}__diag_{br}__lam_e"] for r in _RATES]
            out[mat][br] = max(float(np.max(x ** 2 + 2.0 / x - 3.0)) for x in v)
    return out


def _check0():
    _log("== 0. Provenance")
    for p in (NEW_BC_NODE, LM.NEW_BC, LM.NEW_EQ, _NPZ):
        _log(f"   {p.relative_to(LM.ROOT).as_posix()}: md5 {_md5(p)}")
    m, ab = ModelNODE("A30 Black"), LM.Model("A30 Black")
    me = m.meta
    _log(f"   NODE checkpoint meta: alpha_mode_B/C {me['alpha_mode_B']}/{me['alpha_mode_C']}, best_global_epoch "
         f"{me['best_global_epoch']} = last {me['last_global_epoch']} (run {me['run_id']}), P_SCALE {me['P_SCALE']}, "
         f"{me['bc_integrator']} (atol_x {me['bc_atol_x']}, atol_P {me['bc_atol_P']}, n_max {me['bc_n_max']}), "
         f"spring_law {me['spring_law']}")
    st = m.A.SETTINGS                                   # checked against the checkpoint by ls_models.BranchA
    _log(f"   A30 Black, branch A (the same in both; MLP {'-'.join(map(str, st['layers']))} of {st['descriptor']}): "
         f"mu {m.A.mu:.4f} MPa, N {m.A.N:.3f}")
    _log(f"   A30 Black, NODE: c_B {m.B.spring.c:.4f}, c_C {m.C.spring.c:.4f} MPa; small-strain alpha(3) = 2c + 1e-6: "
         f"B {m.B.spring.alpha(3.0):.4f}, C {m.C.spring.alpha(3.0):.4f} MPa")
    _log(f"   A30 Black, AB:   B mu {ab.B.spring.mu:.4f} MPa, N {ab.B.spring.N:.4f}; C mu {ab.C.spring.mu:.4f} MPa, "
         f"N {ab.C.spring.N:.5f}; alpha(3): B {ab.B.spring.alpha(3.0):.4f}, C {ab.C.spring.alpha(3.0):.4f} MPa")


def _check1(train_rng):
    _log("== 1. The NODE spring alone")
    M = _cert_import("model_ref")
    bc = LM.load_ckpt(NEW_BC_NODE)["bb3_params"].__dict__
    le = np.concatenate([np.linspace(0.6, 1.6, 401), 1.0 + np.linspace(-0.02, 0.02, 81)])
    worst = 0.0
    for mat in _MATS:
        m = ModelNODE(mat)
        Zr = M.zhat_visco(M.MATERIAL_META[mat]["P"])
        for br, sp in (("B", m.B.spring), ("C", m.C.spring)):
            ref = M.SpringNODEnn(bc["mlp_alpha_flow_" + br], bc["mlp_alpha_" + br], Zr)
            a = np.array([sp.alpha(x * x + 2.0 / x) for x in le])
            r = np.array([ref.alpha(x) for x in le])
            worst = max(worst, float(np.max(np.abs(a - r) / np.abs(r))))
    _log(f"   (a) Against SpringNODEnn of visco/certificate/model_ref.py (independent replica; {M.NODE_STEPS['nnflow']}"
         f" steps), 5 materials x B, C, uniaxial lam_e 0.6-1.6 (I1e - 3 up to 0.85): max relative difference "
         f"{worst:.1e}")
    hi = {br: max(v[br] for v in train_rng.values()) for br in ("B", "C")}
    _log(f"   (b) Step count. Relative change of alpha if the 16 steps are replaced, 5 materials, I1e - 3 in "
         f"[0, max of the training curves] (B {hi['B']:.2e}, C {hi['C']:.2e}) and in [0, 0.3]:")
    for n in (8, 32, 4096):
        out = []
        for top in ("train", 0.3):
            w = 0.0
            for mat in _MATS:
                m16, mn = ModelNODE(mat), ModelNODE(mat, n_steps=n)
                for br in ("B", "C"):
                    y = np.linspace(0.0, hi[br] if top == "train" else top, 61)
                    a16 = np.array([getattr(m16, br).spring.alpha(3.0 + v) for v in y])
                    an = np.array([getattr(mn, br).spring.alpha(3.0 + v) for v in y])
                    w = max(w, float(np.max(np.abs(an - a16) / a16)))
            out.append(w)
        _log(f"       {n:5d} steps{' (ODE converged)' if n == 4096 else ''}: {out[0]:.1e} in the training range, "
             f"{out[1]:.1e} up to 0.3")
    m, ab = ModelNODE("A30 Black"), LM.Model("A30 Black")
    _log("   (c) alpha(I1e) [MPa] at A30 Black, NODE against AB (I1e - 3 of the training curves, all materials: "
         f"B up to {hi['B']:.2e}, C up to {hi['C']:.2e}; A30 alone: B {train_rng['A30 Black']['B']:.2e}, "
         f"C {train_rng['A30 Black']['C']:.2e})")
    _log("       I1e - 3     NODE B     AB B     NODE C     AB C")
    for y in (0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.17, 0.3, 1.0):
        I1 = 3.0 + y
        _log(f"       {y:7.4f}  {m.B.spring.alpha(I1):9.4f} {ab.B.spring.alpha(I1):8.4f}  {m.C.spring.alpha(I1):9.4f} "
             f"{ab.C.spring.alpha(I1):8.4f}")


def _check2():
    import json
    import time
    import pandas as pd
    _log("== 2. Training curves (uniaxial compression, 20 curves), NODE; AB through ls_models.Model as the control")
    curves = _training_curves()
    sd = np.load(_CERT / "runs" / "cert.npz")
    trk = {}
    summary = {}
    for var, key, ck in (("NODE", "nnflow_NODE", NEW_BC_NODE), ("AB", "nnflow_AB", LM.NEW_BC)):
        ref = np.load(_CERT / "refs" / f"{key}.npz")
        js = json.loads((_CERT / "refs" / f"{key}.json").read_text(encoding="utf-8"))
        md5_ok = js["ckpt_md5"] == _md5(ck)
        # 27 Dec 2026: the references also record the md5 of their branch-A checkpoint (eq_ckpt_md5, run_refs.py);
        # the older ones carry none (they were computed with the former branch A)
        eq_md5 = js.get("eq_ckpt_md5")
        if eq_md5 is None:
            eq_txt = "not recorded (made before 27 Dec 2026, with the former branch A: P_eq and P_total differ)"
        elif eq_md5 == _md5(LM.NEW_EQ):
            eq_txt = f"{eq_md5[:8]}... = the current file"
        else:
            eq_txt = f"{eq_md5[:8]}... DIFFERS (P_eq and P_total of the reference belong to another branch A)"
        _log(f"   -- {var}: reference refs/{key}.npz (created {js['created']}, Radau rtol {js['rtol']:g}, atol "
             f"{js['atol']:g}); its checkpoint md5 {js['ckpt_md5'][:8]}... "
             f"{'= the current file' if md5_ok else 'DIFFERS'}; its branch-A checkpoint md5 {eq_txt}")
        meta = LM.load_ckpt(ck)["meta"]
        rows = []
        t0 = time.time()
        for mat in _MATS:
            model = _tracked_node(mat) if var == "NODE" else LM.Model(mat)
            for r in _RATES:
                t, lam, P = curves[(mat, r)]
                k = f"{mat.replace(' ', '_')}__{r}"
                sim = LM.simulate(model, lam, t, "uniaxial")
                rng = float(np.ptp(P))
                d = {f: float(np.max(np.abs(sim[f] - ref[f"{k}__{f}"]))) for f in ("P_total", "P_B", "P_C")}
                d_eq = float(np.max(np.abs(sim["P_A"] - ref[f"{k}__P_eq"])))
                n_here, n_ref = _nrmse_nb(sim["P_total"], P), js["curves"][k]["nrmse_ref"]
                P_sd = sd[f"{key}__{k}__P_total"]
                rows.append({"curve": k, "rate": r, "n": len(t), "rng": rng, **d, "d_eq": d_eq, "nrmse": n_here,
                             "nrmse_ref": n_ref, "d_sd_pct": 100 * float(np.max(np.abs(sim["P_total"] - P_sd))) / rng,
                             "nrmse_sd": _nrmse_nb(P_sd, P), "bound": sim["bound_hits"]})
            if var == "NODE":
                trk[mat] = {br: getattr(model, br).spring.hi - 3.0 for br in ("B", "C")}
        tab = pd.DataFrame(rows)
        for _, w in tab.iterrows():
            _log(f"   {w.curve:20s} n {w.n:4d}, range {w.rng:6.3f} MPa | max |P - P_ref|: total {w.P_total:.1e}, B "
                 f"{w.P_B:.1e}, C {w.P_C:.1e}, A {w.d_eq:.1e} MPa | NRMSE {w.nrmse:.7f} (ref {w.nrmse_ref:.7f}) | "
                 f"SDIRK2 run: max |dP| {w.d_sd_pct:.4f} % of range, NRMSE {w.nrmse_sd:.7f}")
        rel = tab.P_total / tab.rng
        _log(f"   {var}: worst max |P - P_ref| {tab.P_total.max():.1e} MPa ({rel.max():.1e} of the data range, "
             f"{tab.curve[rel.idxmax()]}; by branch: A {tab.d_eq.max():.1e}, B {tab.P_B.max():.1e}, C "
             f"{tab.P_C.max():.1e} MPa); max |NRMSE - NRMSE_ref| {np.max(np.abs(tab.nrmse - tab.nrmse_ref)):.1e}; "
             f"against the SDIRK2 run: worst {tab.d_sd_pct.max():.4f} % of the range, max |dNRMSE| "
             f"{np.max(np.abs(tab.nrmse - tab.nrmse_sd)):.1e}; lam_v bound hits {int(tab.bound.sum())}; "
             f"{time.time() - t0:.0f} s")
        h = pd.read_csv(_SAVED / f"BB3_3branch_{var}_legacyseq_Aseries__PonlyMasked6D__history.csv")
        hr = pd.read_csv(_SAVED / f"BB3_3branch_{var}_legacyseq_Aseries__PonlyMasked6D__history_by_rate.csv")
        ep, run = meta["best_global_epoch"], meta["run_id"]
        h = h[(h.global_epoch == ep) & (h.run_id == run)].iloc[0]
        v = tab.nrmse.to_numpy()
        here = {"mean_nrmse": v.mean(), "median_nrmse": np.median(v), "p95_nrmse": np.percentile(v, 95),
                "max_nrmse": v.max()}
        # 27 Dec 2026: the history was computed with the branch A of the training (MLP 6-32-32-2 of [Shore, P,
        # embeddings]); this run uses the P_z head, so the difference is reported, not checked. The two lines below
        # keep their format: videos/video_data.py reads the recomputed mean NRMSE from them.
        _log(f"   {var}: training history at the saved epoch {ep} (run {run}; evaluated by the notebook at the saved "
             f"parameters, JAX + SDIRK2, with the branch A of that training, MLP 6-32-32-2 of [Shore, P, embeddings]) "
             f"| here (Radau, branch A of P_z) | difference")
        dmax = 0.0
        for c, x in here.items():
            dmax = max(dmax, abs(x - h[c]))
            _log(f"      {c:13s} {h[c]:.8f} | {x:.8f} | {x - h[c]:+.1e}")
        for r in _RATES:
            g = hr[(hr.global_epoch == ep) & (hr.run_id == run) & (hr.rate == r)].iloc[0]
            vr = tab.nrmse[tab.rate == r].to_numpy()
            hx = {"mean_nrmse": vr.mean(), "p95_nrmse": np.percentile(vr, 95), "max_nrmse": vr.max()}
            dmax = max(dmax, *(abs(hx[c] - g[c]) for c in hx))
            _log(f"      {r:8s} mean {g.mean_nrmse:.8f} | {hx['mean_nrmse']:.8f} ({hx['mean_nrmse'] - g.mean_nrmse:+.1e});"
                 f" p95 {g.p95_nrmse:.8f} | {hx['p95_nrmse']:.8f} ({hx['p95_nrmse'] - g.p95_nrmse:+.1e}); "
                 f"max {g.max_nrmse:.8f} | {hx['max_nrmse']:.8f} ({hx['max_nrmse'] - g.max_nrmse:+.1e})")
        summary[var] = {"dP_rel": float(rel.max()), "dP": float(tab.P_total.max()),
                        "dN_ref": float(np.max(np.abs(tab.nrmse - tab.nrmse_ref))), "dN_hist": dmax,
                        "mean_nrmse": float(v.mean()), "sd_pct": float(tab.d_sd_pct.max())}
        _log(f"   {var}: largest |difference| from the history {dmax:.1e} (the history belongs to the earlier branch "
             f"A: the difference includes the change of A, so it is not an implementation check)")
    rr = _train_range_ref()
    _log("   I1e - 3 reached by the NODE springs on the training curves, max over every evaluation of this run (over "
         "the end-of-step states of the reference in brackets):")
    for mat, v in trk.items():
        _log(f"      {mat}: B {v['B']:.2e} ({rr[mat]['B']:.2e}), C {v['C']:.2e} ({rr[mat]['C']:.2e})")
    return trk, summary


# ---- A60 (nn_flow.ipynb cells 54 and 58, copied) -----------------------------------------------------------------------
def _a60_experiment():
    import pandas as pd
    sheets = pd.read_excel(_A60_XLSX, sheet_name=list(_A60_SPECIMENS), usecols="A:B", skiprows=3, header=None,
                           names=["true_strain", "true_stress"], engine="openpyxl")
    exp = {}
    for spec, rate in _A60_SPECIMENS.items():
        df = sheets[spec]
        eps = pd.to_numeric(df["true_strain"], errors="coerce").to_numpy(dtype=float)
        sig = pd.to_numeric(df["true_stress"], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(eps) & np.isfinite(sig)
        lam = np.exp(-eps[ok])
        exp[spec] = {"rate": float(rate), "lambda": lam, "P11": sig[ok] / lam, "idx_turn": int(np.argmin(lam))}
    return exp


def _a60_cycle(rate, lmin):
    T_half = (1.0 - lmin) / rate
    n_half = max(1600, int(np.ceil(T_half / min(0.05, 0.10 * min(0.6, 0.6)))) + 1)
    lam = np.concatenate([np.linspace(1.0, lmin, n_half), np.linspace(lmin, 1.0, n_half)[1:]])
    time = np.cumsum(np.abs(np.diff(lam, prepend=lam[0])) / rate)
    time[0] = 0.0
    return lam, time, n_half - 1


def _a60_model(var):
    """A60 Black, held out of training: ModelNODE("A60 Black") for var "NODE", ls_models.Model("A60 Black") otherwise.
    Every branch at P = 86.8. 27 Dec 2026: kept as a compatibility wrapper; branch A is the P_z head at P = 86.8 (the
    energy mixture 0.5 A50 + 0.5 A70 of the trained branches A, used from 3 Nov 2026, was removed)."""
    return ModelNODE("A60 Black") if var == "NODE" else LM.Model("A60 Black")


def _sign(P, idx_turn):
    probe = np.asarray(P, float)[int(0.55 * idx_turn): idx_turn + 1]
    probe = probe[np.isfinite(probe)]
    return -1.0 if (probe.size and np.nanmedian(probe) < 0.0) else 1.0


def _interp_branch(x, y, xq):
    x, y, xq = np.asarray(x, float), np.asarray(y, float), np.asarray(xq, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    o = np.argsort(x)
    xu, idx = np.unique(x[o], return_index=True)
    yu = y[o][idx]
    out = np.full(xq.shape, np.nan)
    inside = (xq >= xu.min()) & (xq <= xu.max())
    out[inside] = np.interp(xq[inside], xu, yu)
    return out


def _a60_metrics(exp, model_P):
    """model_P[rate] = (lam, P11 compression-positive, idx_turn) -> DataFrame as A60_metrics_*.csv."""
    import pandas as pd
    parity = {}
    for spec, e in exp.items():
        lam_m, P_m, im = model_P[e["rate"]]
        ie = e["idx_turn"]
        PL = _interp_branch(lam_m[:im + 1], P_m[:im + 1], e["lambda"][:ie + 1])
        PU = _interp_branch(lam_m[im:], P_m[im:], e["lambda"][ie:])
        Pexp, Pmod = np.asarray(e["P11"], float), np.concatenate([PL, PU[1:]])
        unload = np.arange(len(Pexp)) > ie
        good = np.isfinite(Pexp) & np.isfinite(Pmod)
        parity[spec] = (e["rate"], Pexp[good], Pmod[good], unload[good])
    rows = []
    for rate in sorted({v[0] for v in parity.values()}):
        recs = [v for v in parity.values() if np.isclose(v[0], rate)]
        PE, PM, UL = (np.concatenate([v[i] for v in recs]) for i in (1, 2, 3))
        good = np.isfinite(PE) & np.isfinite(PM)
        PE, PM, UL = PE[good], PM[good], UL[good]
        rngP = np.max(PE) - np.min(PE)

        def rmse(msk):
            return float(np.sqrt(np.mean((PM[msk] - PE[msk]) ** 2)))

        R = rmse(np.ones_like(UL))
        rows.append({"Rate [1/s]": rate, "R²": 1.0 - np.sum((PE - PM) ** 2) / np.sum((PE - np.mean(PE)) ** 2),
                     "RMSE [MPa]": R, "NRMSE": R / rngP, "NRMSE [%]": 100.0 * R / rngP,
                     "NRMSE load [%]": 100.0 * rmse(~UL) / rngP, "NRMSE unload [%]": 100.0 * rmse(UL) / rngP,
                     "N points": int(PE.size)})
    return pd.DataFrame(rows)


def _a60_compare(tag, stored, mine):
    _log(f"   -- {tag}")
    worst = {}
    for i in range(len(stored)):
        rate = stored["Rate [1/s]"][i]
        if not np.isclose(rate, mine["Rate [1/s]"][i]):
            raise RuntimeError("A60 rates differ")
        parts = []
        for c in _A60_COLS:
            a, b = stored[c][i], mine[c][i]
            if c == "N points":
                parts.append(f"N {int(a)} {'=' if int(a) == int(b) else '!= ' + str(int(b))}")
                worst[c] = max(worst.get(c, 0), abs(int(a) - int(b)))
            else:
                parts.append(f"{c} {a:.6f} / {b:.6f} ({b - a:+.1e})")
                worst[c] = max(worst.get(c, 0.0), abs(b - a))
        _log(f"      {rate:g} /s: " + "; ".join(parts))
    _log("      max |difference|: " + ", ".join(f"{c} {v:.1e}" if c != "N points" else f"N {v}" for c, v in
                                              worst.items()))
    return worst


def _check3(skip_jax):
    import time
    import pandas as pd
    _log("== 3. A60 Black (not trained): the stored metrics (stored / here (difference))")
    t0 = time.time()
    exp = _a60_experiment()
    lmin = {r: float(min(e["lambda"][e["idx_turn"]] for e in exp.values() if np.isclose(e["rate"], r)))
            for r in _A60_RATES}
    cyc = {r: _a60_cycle(r, lmin[r]) for r in _A60_RATES}
    # 27 Dec 2026: every branch at P = 86.8 (branch A from the P_z head; the A50/A70 energy mixture was removed)
    models = {"NODE": ModelNODE("A60 Black"), "AB": LM.Model("A60 Black")}
    A = models["NODE"].A                                # the same in both
    _log(f"   data: {len(exp)} specimens, read in {time.time() - t0:.0f} s; model lambda_min "
         + ", ".join(f"{r:g} /s {lmin[r]:.5f} ({len(cyc[r][0])} points)" for r in _A60_RATES)
         + f"; A at P = {A.P:g}: mu {A.mu:.6f} MPa, N {A.N:.6f} (the same in both)")
    stored = {v: pd.read_csv(_SAVED / f"A60_metrics_{v}.csv") for v in ("NODE", "AB")}
    for v in stored:
        _log(f"   stored: visco/nn_flow/saved/A60_metrics_{v}.csv, md5 {_md5(_SAVED / f'A60_metrics_{v}.csv')}")
    radau, worst = {}, {}
    for var in ("NODE", "AB"):
        model = models[var]
        t1 = time.time()
        res = {}
        for r in _A60_RATES:
            lam, t, it = cyc[r]
            sim = LM.simulate(model, lam, t, "uniaxial")
            s = _sign(sim["P_total"], it)
            res[r] = (lam, s * sim["P_total"], it)
        radau[var] = res
        worst[var] = _a60_compare(f"{var}, ls_node / ls_models (Radau), {time.time() - t1:.0f} s", stored[var],
                                  _a60_metrics(exp, res))
    if skip_jax:
        _log("   (SDIRK2 replica skipped: --skip-jax)")
        return worst, None
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    MJ = _cert_import("models_jax")
    cfg = MJ.BCI.BCSettings()
    _log(f"   SDIRK2 replica: the notebook's integrator, visco/bc_integrator.py {MJ.BCI.__version__} (md5 "
         f"{_md5(MJ.BCI.__file__)}), {cfg.describe()}, through the certificate's JAX port (models_jax.py), padded "
         f"to the longest cycle with dt = 0 (no flow), jax {jax.__version__}")
    NP = max(len(c[0]) for c in cyc.values())
    worst_sd = {}
    for var, key in (("NODE", "nnflow_NODE"), ("AB", "nnflow_AB")):
        # branch A at each point from the model of this variant (the JAX port gives B and C only)
        P_eq = {r: np.array([models[var].A.P11(stretches(x, "uniaxial")) for x in cyc[r][0]]) for r in _A60_RATES}
        model, params = MJ.build(key)
        Z = jnp.asarray(MJ.M.zhat_visco(_A60_P), jnp.float64)
        sim = jax.jit(lambda lam, t, Z, model=model, params=params: MJ.simulate(model, params, lam, t, Z, cfg))
        t1 = time.time()
        res, dmax = {}, 0.0
        for r in _A60_RATES:
            lam, t, it = cyc[r]
            n = len(lam)
            pad = lambda v: np.concatenate([v, np.full(NP - n, v[-1])])  # noqa: E731
            out = jax.block_until_ready(sim(jnp.asarray(pad(lam)), jnp.asarray(pad(t)), Z))
            P_tot = P_eq[r] + np.asarray(out["P_B"])[:n] + np.asarray(out["P_C"])[:n]
            s = _sign(P_tot, it)
            res[r] = (lam, s * P_tot, it)
            dmax = max(dmax, float(np.max(np.abs(res[r][1] - radau[var][r][1]))) / float(np.ptp(radau[var][r][1])))
        worst_sd[var] = _a60_compare(f"{var}, SDIRK2 replica ({time.time() - t1:.0f} s with compilation)", stored[var],
                                     _a60_metrics(exp, res))
        _log(f"      SDIRK2 replica against Radau: max |dP| {100 * dmax:.4f} % of the model's range (all rates)")
    return worst, worst_sd


def _cycle_path(rate, lam_max=1.14, n=150, rest=100.0, n_rest=20):
    up = np.linspace(1.0, lam_max, n)
    lam = np.concatenate([up, up[::-1][1:], np.ones(n_rest)])
    dt = (lam_max - 1.0) / (n - 1) / rate
    t = np.arange(2 * n - 1) * dt
    return lam, np.concatenate([t, t[-1] + np.linspace(rest / n_rest, rest, n_rest)])


def _check4():
    import time
    _log("== 4. Isotropy: equibiaxial lam(t) against uniaxial compression m = lam^-2, P_eb = -P_uc m^1.5 (cycles 1 -> "
         "1.14 -> 1 + 100 s rest at the measured gauge rates)")
    m = ModelNODE("A30 Black")
    worst = 0.0
    for r in _GAUGE_RATES:
        lam, t = _cycle_path(r)
        t0 = time.time()
        eb = LM.simulate(m, lam, t, "equibiaxial")
        uc = LM.simulate(m, lam ** -2.0, t, "uniaxial")
        bx = LM.simulate(m, lam, t, "biaxial", lam2=lam)
        pk = float(np.max(np.abs(eb["P_total"])))
        d_map = float(np.max(np.abs(eb["P_total"] + uc["P_total"] * (lam ** -2.0) ** 1.5))) / pk
        d_bx = max(float(np.max(np.abs(bx["P_total"] - eb["P_total"]))),
                   float(np.max(np.abs(bx["P22_total"] - eb["P_total"])))) / pk
        worst = max(worst, d_map)
        _log(f"   NODE rate {r:.1e} /s: peak P_eb {pk:.4f} MPa; max |P_eb - mapped P_uc| / peak {d_map:.1e}; "
             f"max |biaxial(lam, lam) - equibiaxial| / peak {d_bx:.1e}; bound hits {eb['bound_hits']} / "
             f"{uc['bound_hits']} ({time.time() - t0:.0f} s)")
    return worst


def main():
    import argparse
    import time
    ap = argparse.ArgumentParser(description="Implementation checks of ls_node.py -> results/node_checks.txt")
    ap.add_argument("--skip-jax", action="store_true", help="skip the SDIRK2 replica of the A60 metrics (check 3)")
    a = ap.parse_args()
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)   # low priority (Windows): the checks take minutes
    except Exception:
        pass
    T0 = time.time()
    for line in _CHOICES.splitlines():
        _log(line)
    _log(f"Run {time.strftime('%Y-%m-%d %H:%M')}; ls_node.py md5 {_md5(__file__)}; ls_models.py md5 "
         f"{_md5(LM.__file__)}")
    _check0()
    _check1(_train_range_ref())
    trk, s2 = _check2()
    w3, w3sd = _check3(a.skip_jax)
    w4 = _check4()
    _log("== Summary")
    for var in ("NODE", "AB"):
        _log(f"   {var}: training curves against the Radau reference: max |dP| {s2[var]['dP']:.1e} MPa "
             f"({s2[var]['dP_rel']:.1e} of the range), max |dNRMSE| {s2[var]['dN_ref']:.1e}; against the stored "
             f"training history (earlier branch A, reported only): max |d| {s2[var]['dN_hist']:.1e} (mean NRMSE "
             f"{s2[var]['mean_nrmse']:.6f}); against "
             f"the SDIRK2 run: {s2[var]['sd_pct']:.4f} % of the range")
        _log(f"   {var}: A60 metrics, Radau against the stored CSV: max |dNRMSE| {w3[var]['NRMSE']:.1e}, |dR²| "
             f"{w3[var]['R²']:.1e}, |dRMSE| {w3[var]['RMSE [MPa]']:.1e} MPa, N points equal: {w3[var]['N points'] == 0}"
             + ("" if w3sd is None else f"; SDIRK2 replica: max |dNRMSE| {w3sd[var]['NRMSE']:.1e}, |dR²| "
                                         f"{w3sd[var]['R²']:.1e}"))
    _log(f"   NODE isotropy: max |P_eb - mapped P_uc| / peak {w4:.1e}")
    _log(f"Total {time.time() - T0:.0f} s")
    (_HERE / "results" / "node_checks.txt").write_text("\n".join(_LOG) + "\n", encoding="utf-8")
    print("written results/node_checks.txt", flush=True)


if __name__ == "__main__":
    main()
