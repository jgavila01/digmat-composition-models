"""FT-M full refit of the PUBLISHED model with NODE springs, A95 (28 Nov 2026).

Why: a recalibration study of 28 Nov 2026 with the published model (the visco/nn_flow checkpoints)
and NODE springs throughout, with ONE tension curve, the 0 deg print (gauge along X, the print-head scan direction), in
the calibrations that include tension. The recalibration figure was later removed from the paper and its results are
not part of this repository; here the script is used only through ../2026-12-03_a95_win_node/ft_a95_win_node.py (the
A95 inset of Fig. 10B). This script is the full refit (FT-M) of that study:
  R2 = CP    UC 0.5 / 0.1 / 0.01 / 0.001 /s + plane strain 0.01 and 0.001 /s       (tension predicted)
  R3 = CT0   UC + tension 0 deg at 0.01 /s                                           (PS, tension 45 / 90 predicted)
  R4 = CPT0  UC + PS + tension 0 deg                                                 (tension 45 / 90 predicted)
(R1 is the published NODE model itself, no refit.) The evaluation still covers all nine curves.

What: exploration/2026-11-25_ft_multimode/ft_multi_train.py (FT-M, the published-model full refit of 25 Nov 2026, AB
springs) is imported UNCHANGED, with the FT code it uses (archived copies of 25 Nov 2026; their md5s are asserted at
import; see ARCHIVED for the edits of 4 and 27 Dec 2026, which do not change any computation):
  2026-11-25_full_flexibility/ft/ft_model.py (FM) and ft_train.py (FT); 2026-11-25_full_flexibility/ft_inspect/
  inspect_common.py (IC); 2026-11-25_definitive_test/refit_definitive.py (RD) and rule3/rule3_fix.py.
The springs of branches B and C are switched to the NODE springs of ls_node.ModelNODE by assigning module attributes
in this process (Python looks module globals up at call time; done at import, before any jax.jit trace). No file is
modified. The NODE pieces are JAX and NumPy ports of the NODE springs of ls_node.py (written on 26 Nov 2026 for a
retraining study that the paper does not use), reduced to the published configuration (asserted: published
checkpoints, flow input I1v, every optional flow setting off): the flow input stays I1v as published (FM.branch_flow
and IC unchanged), the weights are the published FT-M ones (FT.weights "std" for every curve; no small-strain window
term), and the NODE checkpoint is the published one,
visco/nn_flow/saved/BB3_3branch_NODE_legacyseq_Aseries__PonlyMasked6D.pkl (md5 asserted).
  FM._spring        spring_node: the same kinematics, alpha = the 16-step NODE map of ls_node.SpringNODE (exponential
                    update y <- y exp(f(y) / 16), tanh MLP with a linear output), as lax.fori_loop in jax.checkpoint
                    (same numbers; the 16-step activations are recomputed in the backward pass instead of stored)
  FM.init_params, physical, branch_params, inject, params_to_json, params_from_json: the NODE pytree
                    {"A": {lmu, lN}, "BC": {lc (2,) = ln c, Wf/bf (NODE energy network f, Z folded into bf[0]),
                    Ws/bs (flow network g, Z folded into bs[0])}}, B and C stacked on axis 0; 4808 parameters (AB 2504)
  FT.labels_of      lmu, lN, lc -> "s" (lr 1e-2); Wf, bf, Ws, bs -> "n" (lr 1e-3)
  LM.Model          ls_node.ModelNODE (fail-closed: FT.evaluate, M.evaluate_all and IC build NODE models; an AB
                    attribute read on a NODE spring raises)
  IC.flow_info      flow_info_node: inspect_common.flow_info without the Arruda-Boyce chain stretch (xchain NaN,
                    clamped False); diagnostics only
  M.settings_of     wrapped: springs "NODE", NODE checkpoint and md5, alpha form, parameter counts, provenance
  M.run_extended, M.evaluate_all   wrapped: I1e - 3 visited by the B and C springs on every extended curve (Radau at
                    the best parameters) and d alpha / d I1e >= 0 (convex I1 energy) on [3, max visited] at the start
                    and at the best parameters (JSON block node_springs)
  M.VARIANTS        + CT0 = UC + tension 0 deg, CPT0 = UC + PS + tension 0 deg (FT "std" weights per curve, as CT/CPT)
Unchanged (FT-M): records and data rows (refit_definitive.uc_record / held_record), the objective (FT "std" per training
curve: loading NRMSE^2 over the kept loading rows + unloading NRMSE^2 over the kept unloading rows with data stress >= 0,
summed over the training curves; one padded batch per group UC, T, PS), the integrator (SDIRK2, n_sub 4, n_newton 6,
zone x4 within 0.1 of the turning point, implicit-function gradients), Adam (lr 1e-3 networks / 1e-2 log scalars, cosine
to 1 %, global-norm clip 1), 3000 steps, best = lowest J, rollback with half-size updates on a non-finite step, and the
evaluation at the best parameters (Radau on the nine curves, the unloading extended to stretch 1 for the zero force,
flow monotonicity, JAX vs Radau consistency, JAX vs Radau objective at the start). Start: the published NODE model.

Run:  py -3.13 -B ft_multi_node_pub.py --mat A95 --variant CT0 [--steps 3000] [--out-dir DIR] [--stop-after N]
      (FT-M's options: --n-sub --n-newton --stop-after --no-eval). Default --out-dir: this folder.
Writes ft_multi_<mat>_<variant>.json and .progress.txt into --out-dir; refuses to overwrite an existing JSON.
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
import time

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = os.path.dirname(os.path.abspath(__file__))            # loading_scenarios/exploration/2026-11-28_node_recal
EXP = os.path.dirname(HERE)                                  # loading_scenarios/exploration
LS = os.path.dirname(EXP)                                    # loading_scenarios
# the archived FT-M stack: module -> (folder under exploration/, md5 of the archived file). 4 Dec 2026: ft_model,
# inspect_common and refit_definitive find loading_scenarios from their own location (it was an absolute path) and
# two comments of rule3_fix were reworded; their md5s were updated (25 Nov 2026 files: ft_model c35f06ef...,
# inspect_common 20486c70..., refit_definitive 406399d2..., rule3_fix 299eaced...).
# 27 Dec 2026: rule3_fix no longer quotes residuals on the plane-strain tests (docstring and printed report), and its
# references to notes that are not included were reworded; extend_record and value_at_strain, the functions this
# stack uses, are unchanged (4 Dec 2026 file: rule3_fix 157ecdea632d5e529a535c11f5b2217c).
ARCHIVED = {
    "ft_multi_train": (("2026-11-25_ft_multimode",), "b2140b51860d26a6232971691f10183f"),
    "ft_model": (("2026-11-25_full_flexibility", "ft"), "e2b67a571bb26db99348077b0dee0e81"),
    "ft_train": (("2026-11-25_full_flexibility", "ft"), "c09224ceceafbe3e6f917c122912f89c"),
    "inspect_common": (("2026-11-25_full_flexibility", "ft_inspect"), "085a89cf99b0a1c0ddb2dc6c5ea99ecf"),
    "refit_definitive": (("2026-11-25_definitive_test",), "12e991f868e6abab530caa37c6b6d567"),
    "rule3_fix": (("2026-11-25_definitive_test", "rule3"), "3a71f4d23dbdf085fdfa2591f0500794"),
}


def md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


for _name, (_d, _md5) in ARCHIVED.items():
    _p = os.path.join(EXP, *_d)
    _f = os.path.join(_p, _name + ".py")
    if not os.path.isfile(_f):
        raise FileNotFoundError(_f)
    if md5(_f) != _md5:
        raise RuntimeError(f"{_f}: md5 {md5(_f)} differs from the archived copy {_md5}")
    if _p not in sys.path:
        sys.path.insert(0, _p)
if LS not in sys.path:
    sys.path.insert(0, LS)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import ft_multi_train as M  # noqa: E402  (FT-M unchanged; imports ft_model (jax x64), ft_train, inspect_common)

FM, FT, IC, LM, RD = M.FM, M.FT, M.IC, M.LM, M.RD
import ls_node as LN  # noqa: E402
import rule3_fix as R3  # noqa: E402  (already imported by inspect_common; for the provenance check)

for _mod in (M, FM, FT, IC, RD, R3):
    _name = _mod.__name__
    _want = os.path.normcase(os.path.realpath(os.path.join(EXP, *ARCHIVED[_name][0], _name + ".py")))
    if os.path.normcase(os.path.realpath(_mod.__file__)) != _want:
        raise RuntimeError(f"{_name} imported from {_mod.__file__}, expected the archived copy {_want}")

NODE_STEPS = 16          # ls_node.NODE_STEPS (checked below)
NODE_EPS = 1e-6          # ls_node.NODE_EPS (checked below)
N_MIN_A = 1.6            # ft_model.N_MIN_A (checked below)
N_PARAMS_AB = 2504
PUB_NODE_CKPT = "BB3_3branch_NODE_legacyseq_Aseries__PonlyMasked6D.pkl"
PUB_NODE_MD5 = "f866649aa163e28dc3202259f908cc34"     # ls_node.py docstring (5 Nov 2026 02:11, md5 f866649a...)
ALPHA_FORM = ("alpha(I1e) = 2 (y(1) + c) + 1e-6, y(0) = I1e - 3, 16 exponential steps y <- y exp(f(y, Z) / 16), "
              "f = mlp_alpha_flow_X (Z folded into the first bias), c = softplus(mlp_alpha_X(Z)) (ls_node.SpringNODE); "
              "JAX: lax.fori_loop in jax.checkpoint")
VARIANT_NOTE = ("28 Nov 2026: ONE tension curve in the calibrations with tension, the 0 deg print (gauge along X, "
                "the print-head scan direction): CT0 = UC + tension 0 deg, CPT0 = UC + PS + tension 0 deg; CP = UC + PS "
                "as FT-M; FT 'std' weights per curve (the tension group weighs 1/3 of CT/CPT's)")


def _published_checks():
    """ls_models and ls_node in the published configuration; returns (NODE checkpoint path, md5)."""
    if getattr(LM, "V04_ROOT", None) is not None:      # set only by an earlier ls_models that loaded other checkpoints
        raise RuntimeError("ls_models is not the published configuration; this script runs the published model only")
    flags = {k: getattr(LM, k, d) for k, d in (("FLOW_INPUT", "I1v"), ("FLOW_TAU_INPUT", "linear"),
                                               ("FLOW_MEMORY", "none"), ("FLOW_DIR", "none"),
                                               ("FLOW_HARD", "none"), ("FLOW_NEXP", "none"))}
    want = dict(FLOW_INPUT="I1v", FLOW_TAU_INPUT="linear", FLOW_MEMORY="none", FLOW_DIR="none", FLOW_HARD="none",
                FLOW_NEXP="none")
    if flags != want:
        raise RuntimeError(f"ls_models flow options {flags} differ from the published ones {want}")
    ck = os.path.normcase(os.path.realpath(str(LN.NEW_BC_NODE)))
    want_ck = os.path.normcase(os.path.realpath(os.path.join(str(LM.ROOT), "visco", "nn_flow", "saved", PUB_NODE_CKPT)))
    if ck != want_ck:
        raise RuntimeError(f"NODE checkpoint {ck} is not the published {want_ck}")
    h = md5(ck)
    if h != PUB_NODE_MD5:
        raise RuntimeError(f"NODE checkpoint md5 {h} differs from the published {PUB_NODE_MD5}")
    if (LN.NODE_STEPS, LN.NODE_EPS, FM.N_MIN_A) != (NODE_STEPS, NODE_EPS, N_MIN_A):
        raise RuntimeError("ls_node / ft_model constants differ from this script's")
    if not jax.config.jax_enable_x64:
        raise RuntimeError("jax x64 is off (ft_model enables it at import)")
    return str(LN.NEW_BC_NODE), h


NODE_CKPT, NODE_CKPT_MD5 = _published_checks()


# ---- the NODE alpha in JAX (port of ls_node.SpringNODE) -------------------------------------------------------
def _mlp(Ws, bs, v):
    """ft_model.mlp / ls_models.Head.__call__: tanh MLP with a linear output."""
    h = v @ Ws[0] + bs[0]
    for W, b in zip(Ws[1:], bs[1:]):
        h = jnp.tanh(h) @ W + b
    return h


def _alpha_node(I1e, lc, Wf, bf):
    h = 1.0 / NODE_STEPS

    def body(_, y):
        return y * jnp.exp(h * _mlp(Wf, bf, y[None])[0])

    y = jax.lax.fori_loop(0, NODE_STEPS, body, I1e - 3.0)
    return 2.0 * (y + jnp.exp(lc)) + NODE_EPS


alpha_node = jax.checkpoint(_alpha_node)
alpha_node_plain = _alpha_node            # the same function without the checkpoint (tests)


def spring_node(bp, lam, x, mode):
    """FM._spring with the NODE alpha: (lam_v, s) with s_i = alpha(I1e) (lam_e,i^2 - I1e / 3)."""
    lv = jnp.exp(FM._lv_log(x, mode))
    le = lam / lv
    I1e = jnp.sum(le * le)
    a = alpha_node(I1e, bp["lc"], bp["Wf"], bp["bf"])
    return lv, a * (le * le - I1e / 3.0)


# ---- parameters (copy of node_jax.py) -------------------------------------------------------------------------------------
def init_params_node(material, model=None):
    """The published NODE parameters of `material` (default: a fresh ls_node.ModelNODE) as the FT pytree."""
    m = model if model is not None else LN.ModelNODE(material)
    if getattr(m, "spring_kind", None) != "NODE":
        raise TypeError("init_params_node needs an ls_node.ModelNODE")
    WB, bB = FM._head_np(m.B.g)
    WC, bC = FM._head_np(m.C.g)
    FB, fB = FM._head_np(m.B.spring.f)
    FC, fC = FM._head_np(m.C.spring.f)
    st = lambda X, Y: [np.stack([a, b]) for a, b in zip(X, Y)]  # noqa: E731
    return {"A": {"lmu": np.float64(math.log(m.A.mu)), "lN": np.float64(math.log(m.A.N - N_MIN_A))},
            "BC": {"lc": np.array([math.log(m.B.spring.c), math.log(m.C.spring.c)]),
                   "Wf": st(FB, FC), "bf": st(fB, fC), "Ws": st(WB, WC), "bs": st(bB, bC)}}


def physical_node(params):
    """A: mu, N; B, C: c and alpha3 = 2c + 1e-6 (the small-strain modulus, alpha at I1e = 3)."""
    p = jax.tree_util.tree_map(np.asarray, params)
    out = {"A": {"mu": float(np.exp(p["A"]["lmu"])), "N": float(N_MIN_A + np.exp(p["A"]["lN"]))}}
    for i, br in enumerate("BC"):
        c = float(np.exp(p["BC"]["lc"][i]))
        out[br] = {"c": c, "alpha3": 2.0 * c + NODE_EPS}
    return out


def branch_params_node(params, i):
    """Branch i (0 = B, 1 = C) as plain numpy arrays: c, Wf, bf, Ws, bs."""
    p = jax.tree_util.tree_map(np.asarray, params)["BC"]
    return dict(c=float(np.exp(p["lc"][i])), Wf=[np.array(W[i]) for W in p["Wf"]], bf=[np.array(b[i]) for b in p["bf"]],
                Ws=[np.array(W[i]) for W in p["Ws"]], bs=[np.array(b[i]) for b in p["bs"]])


def inject_node(model, params):
    """Write the FT NODE parameters into an ls_node.ModelNODE in place (the original BranchBC, Head and SpringNODE code
    then runs on the new values). Returns the model."""
    if getattr(model, "spring_kind", None) != "NODE":
        raise TypeError("inject_node needs an ls_node.ModelNODE (LM.Model is ModelNODE after the patch)")
    ph = physical_node(params)
    model.A.mu, model.A.N = ph["A"]["mu"], ph["A"]["N"]
    for i, br in enumerate("BC"):
        b = branch_params_node(params, i)
        obj = getattr(model, br)
        sp = obj.spring
        if not isinstance(sp, LN.SpringNODE) or sp.n_steps != NODE_STEPS:
            raise TypeError(f"{br}: spring {type(sp).__name__} is not a 16-step ls_node.SpringNODE")
        sp.c = b["c"]
        sp.f.W0, sp.f.b0 = b["Wf"][0], b["bf"][0]
        sp.f.rest = list(zip(b["Wf"][1:], b["bf"][1:]))
        obj.g.W0, obj.g.b0 = b["Ws"][0], b["bs"][0]
        obj.g.rest = list(zip(b["Ws"][1:], b["bs"][1:]))
    return model


def params_to_json_node(params):
    p = jax.tree_util.tree_map(lambda a: np.asarray(a).tolist(), params)
    return {"springs": "NODE", "A": p["A"], "BC": p["BC"], "physical": physical_node(params)}


def params_from_json_node(d):
    if d.get("springs") != "NODE":
        raise ValueError("not a NODE parameter set (key 'springs' != 'NODE')")
    bc = d["BC"]
    return {"A": {k: np.float64(d["A"][k]) for k in ("lmu", "lN")},
            "BC": {"lc": np.asarray(bc["lc"], float), **{k: [np.asarray(a, float) for a in bc[k]]
                                                          for k in ("Wf", "bf", "Ws", "bs")}}}


def labels_of_node(params):
    bc = params["BC"]
    return {"A": {"lmu": "s", "lN": "s"},
            "BC": {"lc": "s", **{k: ["n"] * len(bc[k]) for k in ("Wf", "bf", "Ws", "bs")}}}


def n_params(params):
    return int(sum(np.size(x) for x in jax.tree_util.tree_leaves(params)))


# ---- NumPy side (published flow input) ----------------------------------------------
def flow_info_node(branch, lam, x):
    """inspect_common.flow_info (published flow input I1v) for any spring with alpha(I1e): no chain stretch (xchain
    NaN, clamped False). Diagnostics only."""
    lv = np.exp(np.array([x[0], x[1], -x[0] - x[1]]))
    le = lam / lv
    I1e = float(le @ le)
    a = branch.spring.alpha(I1e)
    s = a * (le * le - I1e / 3.0)
    tau = math.sqrt(0.5 * float(s @ s))
    cap = lam[0] * LM.P_SCALE / LM.SQRT3
    tf = min(tau, cap)
    I1v = float(lv @ lv)
    gr = float(branch.g([tf, I1v, 0.0, 0.0])[0])
    gdot = tf * LM.softplus(min(max(gr, LM.G_MIN), LM.G_MAX)) if tau > LM.TAU_TOL else 0.0
    rate1 = gdot * s[0] / (LM.SQRT2 * tau) if tau > LM.TAU_TOL else 0.0
    return dict(tau=tau, tf=tf, I1v=I1v, gr=gr, gdot=gdot, rate1=rate1, xchain=float("nan"), clamped=False,
                cap=tau > cap, ds13=float(s[0] - s[2]), le1=float(le[0]), alpha=a)


class TrackSpring:
    """Wraps a spring and records the range of I1e it is evaluated at (every call: Radau right-hand sides, trial
    states, the stress at the rows). The returned alpha is the wrapped spring's, unchanged."""

    def __init__(self, spring):
        self.spring, self.lo, self.hi, self.n = spring, math.inf, -math.inf, 0

    def alpha(self, I1e):
        if I1e < self.lo:
            self.lo = I1e
        if I1e > self.hi:
            self.hi = I1e
        self.n += 1
        return self.spring.alpha(I1e)


def alpha_monotone(spring, I1_max, n_lin=2001, n_log=141):
    """d alpha / d I1e >= 0 on [3, I1_max] (2001 linear + 141 log-spaced points from 1e-8 above 3): monotone (a convex
    I1 energy, alpha = 2 dPsi/dI1e) if no step drops by more than 1e-12 relative. Returns a dict."""
    top = max(float(I1_max) - 3.0, 1e-8)
    y = np.unique(np.concatenate([np.linspace(0.0, top, n_lin), np.logspace(-8.0, math.log10(top), n_log)]))
    y = y[y <= top]
    a = np.array([spring.alpha(3.0 + v) for v in y])
    d = np.diff(a)
    bad = d < -1e-12 * np.abs(a[1:])
    return dict(I1e_m3_max=top, n_points=int(y.size), monotone=bool(not bad.any()),
                min_slope=float(np.min(d / np.diff(y))), first_drop_at_I1e_m3=float(y[1:][bad][0]) if bad.any() else None,
                alpha_at_3=float(a[0]), alpha_at_max=float(a[-1]))


# ---- the patch ------------------------------------------------------------------------------------------------------------
PATCHED = {}
TRACK = []                  # I1e ranges of the extended runs of the current evaluation
_orig_settings_of = M.settings_of
_orig_run_extended = M.run_extended
_orig_evaluate_all = M.evaluate_all


def settings_of_node(args, steps):
    s = _orig_settings_of(args, steps)
    p0 = init_params_node(M.SHORT[args.mat])
    s.update(springs="NODE", model="published (visco/nn_flow/saved)",
             start="published NODE model (ls_node.ModelNODE)", alpha_form=ALPHA_FORM, node_ckpt=NODE_CKPT,
             node_ckpt_md5=NODE_CKPT_MD5, flow_input=getattr(LM, "FLOW_INPUT", "I1v"),
             weights="FT 'std' for every curve (published FT-M)",
             n_params=n_params(p0), n_params_AB=N_PARAMS_AB, variant_note=VARIANT_NOTE,
             param_groups="s (lr scalars): A lmu, lN; BC lc = ln c (B, C); n (lr networks): Wf, bf (NODE energy network "
                          "f of B, C, Z folded into bf[0]), Ws, bs (flow network g of B, C)",
             port="loading_scenarios/exploration/2026-11-28_node_recal/ft_multi_node_pub.py (JAX and NumPy ports of "
                  "the NODE springs of ls_node.py, published configuration)",
             provenance={n: dict(path=os.path.join(EXP, *d, n + ".py"), md5=h) for n, (d, h) in ARCHIVED.items()}
             | {"ls_models": dict(path=LM.__file__, md5=md5(LM.__file__)),
                "ls_node": dict(path=LN.__file__, md5=md5(LN.__file__)),
                "ft_multi_node_pub": dict(path=os.path.abspath(__file__), md5=md5(os.path.abspath(__file__)))})
    return s


def run_extended_tracked(mat, model, curve):
    """M.run_extended with B and C springs wrapped in TrackSpring for the call (no numeric change)."""
    sB, sC = model.B.spring, model.C.spring
    tB, tC = TrackSpring(sB), TrackSpring(sC)
    model.B.spring, model.C.spring = tB, tC
    try:
        x = _orig_run_extended(mat, model, curve)
    finally:
        model.B.spring, model.C.spring = sB, sC
    TRACK.append(dict(curve=M.key_of(curve[:2]) if curve[0] == "UC" else M.key_of(curve), label=x.get("curve"),
                      B=[tB.lo - 3.0, tB.hi - 3.0], C=[tC.lo - 3.0, tC.hi - 3.0], n_eval_B=tB.n, n_eval_C=tC.n))
    return x


def node_springs(mat, params):
    """Visited I1e - 3 per extended curve and branch; alpha monotone in I1e on [3, max visited] at the start and best."""
    hi = {br: max([t[br][1] for t in TRACK] + [0.0]) for br in "BC"}
    m0 = LN.ModelNODE(mat)
    mb = inject_node(LN.ModelNODE(mat), params)
    mono = {}
    for tag, m in (("init", m0), ("best", mb)):
        mono[tag] = {br: alpha_monotone(getattr(m, br).spring, 3.0 + hi[br]) for br in "BC"}
    return dict(visited_I1e_m3=list(TRACK), max_visited_I1e_m3=hi, alpha_monotone=mono,
                note="I1e - 3 over every spring evaluation of the Radau runs of the extended curves (best parameters); "
                     "alpha monotone non-decreasing in I1e (no drop > 1e-12 relative on 2001 linear + 141 log points) "
                     "= convex I1 energy, on [3, 3 + max visited]")


def evaluate_all_node(mat, params, variant, B, J0, JL0, JU0, n_newton=FM.N_NEWTON):
    TRACK.clear()
    out = _orig_evaluate_all(mat, params, variant, B, J0, JL0, JU0, n_newton)
    t0 = time.perf_counter()
    out["node_springs"] = node_springs(mat, params)
    out["node_springs"]["time_s"] = time.perf_counter() - t0
    return out


def patch():
    """Point the FT-M stack of this process at the NODE springs (module attributes; before any jit trace)."""
    if PATCHED:
        raise RuntimeError("patch called twice")
    if (LM.Model.__module__ != "ls_models" or FM._spring.__module__ != "ft_model"
            or FT.labels_of.__module__ != "ft_train" or IC.flow_info.__module__ != "inspect_common"):
        raise RuntimeError("the FT stack is already patched")
    targets = [(FM, "_spring", spring_node), (FM, "init_params", init_params_node), (FM, "physical", physical_node),
               (FM, "branch_params", branch_params_node), (FM, "inject", inject_node),
               (FM, "params_to_json", params_to_json_node), (FM, "params_from_json", params_from_json_node),
               (FT, "labels_of", labels_of_node), (LM, "Model", LN.ModelNODE), (IC, "flow_info", flow_info_node),
               (M, "settings_of", settings_of_node), (M, "run_extended", run_extended_tracked),
               (M, "evaluate_all", evaluate_all_node)]
    for mod, name, new in targets:
        PATCHED[(mod.__name__, name)] = (mod, getattr(mod, name))
        setattr(mod, name, new)
    # 28 Nov 2026: the single-print tension variants (the 0 deg print)
    M.VARIANTS["CT0"] = M.UC_TAGS + (("tension", 0.01, 0),)
    M.VARIANTS["CPT0"] = M.UC_TAGS + M.PS_TAGS + (("tension", 0.01, 0),)
    # 28 Nov 2026, later: the single tension curve of R3 / R4 is the 90 deg print (was 0 deg); NODE springs, with and
    # without plane strain, fitting only one tension curve (90 deg)
    M.VARIANTS["CT90"] = M.UC_TAGS + (("tension", 0.01, 90),)
    M.VARIANTS["CPT90"] = M.UC_TAGS + M.PS_TAGS + (("tension", 0.01, 90),)
    return [f"{m}.{n}" for m, n in PATCHED]


PATCH_LIST = patch()        # module level: before any jax.jit trace


def _arg(name, default=None):
    return next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == name and i + 1 < len(sys.argv)), default)


def main():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)       # other jobs share the machine
    except Exception:  # noqa: BLE001
        pass
    if "--out-dir" not in sys.argv:
        sys.argv += ["--out-dir", HERE]
    out_dir, mat, var = _arg("--out-dir"), _arg("--mat"), _arg("--variant")
    if mat and var and os.path.exists(os.path.join(out_dir, f"ft_multi_{mat}_{var}.json")):
        raise SystemExit(f"{os.path.join(out_dir, f'ft_multi_{mat}_{var}.json')} exists: not overwritten")
    M.main()


if __name__ == "__main__":
    main()
