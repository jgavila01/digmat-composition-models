"""Checks of the FE core (fem_core.py), 24 Nov 2026 -> results/checks.txt (figures only with --check-figures).

Every check compares the finite elements with the trained model as the paper evaluates it: ls_models.simulate (AB
springs) and ls_models.simulate on ls_node.ModelNODE (NODE springs), Radau on every sample interval, here with
rtol 1e-11 / atol 1e-13 and the lam_v bound of the training code widened (README.md of this folder, decision 5: the
bound is a numerical guard that never acted in training; ../predict_newdata.py, BOUND_OFF and SMOKE_REF: it pins A30
tension).

Parts (each writes results/parts/<part>[_<spring>].json/.npz; run them in parallel, then --report):
  activity  the tanh saturation and the tau cap of the trained code on the training and test paths
  ut        (1) homogeneous uniaxial tension, load-unload at 0.01 /s to lam 1.5 / 1.4 / 1.25, time-step study
  ps        (2) plane strain (u2 = 0 everywhere), compression load-unload to lam 0.6 at 0.01 and 0.001 /s
  uc        (3) uniaxial compression load-unload to lam 0.5 at 0.01 and 0.001 /s
  tangent   (4) consistent tangent against finite differences (material point at degenerate and general states,
                element), JAX ports against the NumPy originals, objectivity, Newton convergence
  series    (5) two elements in series, A30 | A95: equal force and the split of stretch against an independent
                Radau solution of the series problem
  timing    (6) cost per Newton iteration on a 2000-element mesh
  a60       (7) A60 Black (held out of training; every branch at its own P = 86.8, like any composition) in the
                crown's table (A30 + A60): uniaxial compression through the FE material update against
                ls_models.simulate on the same model; A30 in that table against A30 alone (27 Dec 2026: the former
                branch A of A60, the energy mixture 0.5 A50 + 0.5 A70, is removed)
  integrator (8) backward Euler against SDIRK2 at one Gauss point along the coin's program in uniaxial compression
                (error against the step size, orders), and the global Newton with each scheme (informative: not in
                the verdict)
Usage (from loading_scenarios/fem):
  py -3.13 -B fem_checks.py --part ut --spring AB          (every part takes --spring AB or NODE)
  py -3.13 -B fem_checks.py --part activity --spring NODE
  py -3.13 -B fem_checks.py --report
  py -3.13 -B fem_checks.py --check-figures [DIR]
      the check figures from the parts (patch_tests_AB.png, patch_tests_NODE.png, time_step_study.png) into DIR,
      default results/check_figures, never into figures/fem; also together with --report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import fem_core as FC  # noqa: E402

LM, LN = FC.LM, FC.LN
jax, jnp = FC.jax, FC.jnp
PARTS = HERE / "results" / "parts"
CHECK_FIGS = HERE / "results" / "check_figures"  # the check figures (--check-figures); figures/fem is not written

MATS = ("A30 Black", "A70 Black", "A95 Grey")
SHORT = {"A30 Black": "A30", "A60 Black": "A60", "A70 Black": "A70", "A95 Grey": "A95"}
UT_MAX = {"A30 Black": 1.5, "A70 Black": 1.4, "A95 Grey": 1.25}
PS_MIN, UC_MIN = 0.6, 0.5
TOL = 2e-3                               # max |dP| / max |P| of the patch tests
REF_TOL = dict(rtol=1e-11, atol=1e-13)   # the Radau reference
# the chosen setting (fem_core defaults; the study below justifies it)
CHOSEN = dict(n_leg=100, n_sub=FC.N_SUB, scheme="sdirk2", h_min=FC.H_MIN, ratio=FC.RATIO)
N_STUDY = (25, 50, 100, 200, 400)        # steps per leg (SDIRK2, chosen n_sub)
M_STUDY = (1, 2, 4, 8)                   # substeps (SDIRK2, chosen n_leg)
BE_STUDY = (50, 100, 200, 400)           # steps per leg, backward Euler with one substep (the plan's formulation)
SERIES_MAX, SERIES_RATE = 1.2, 0.01


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _widen_bound():
    LM.X_LO, LM.X_HI = math.log(1e-6), math.log(1e6)


def _patch_mesh():
    """3 x 2 Q1 elements on [0, 3] x [0, 2] mm with the two interior nodes moved (a distorted patch)."""
    X, conn = FC.rect_mesh(3, 2, 3.0, 2.0)
    X[5] += [0.15, -0.10]
    X[6] += [-0.10, 0.12]
    return X, conn


def _check_code_md5():
    """md5 of this file up to its figure section (the '# figures' banner), i.e. of the code that computes the checks:
    redrawing a figure or changing the command line does not date the parts."""
    text = Path(__file__).read_bytes().replace(b"\r\n", b"\n")      # the same md5 with LF or CRLF line ends
    i = text.find(b"\n# figures\n")
    j = text.rfind(b"\n# =", 0, i) if i > 0 else -1
    if j < 0:
        raise RuntimeError("fem_checks.py: the figures banner is missing")
    return hashlib.md5(text[:j + 1]).hexdigest()


# Parts written before 25 Nov 2026 carry the md5 of the whole fem_checks.py. The version fd9d3c37 (24 Nov 06:21) wrote
# the 16 parts behind results/checks.txt of 24-25 Nov 2026 (every part was rewritten since). On 25 Nov only its
# docstring, its figure section and command line (the check figures moved behind --check-figures) and this provenance
# rule changed (diff checked), so those parts stay current.
PRE_SPLIT_MD5 = {"fd9d3c3768507ead900124410c2b1dae"}


def _code():
    """md5 of the code a part ran with (the report checks every part against the current files); for fem_checks.py
    the md5 of its check code (_check_code_md5)."""
    return {"fem_core": _md5(FC.__file__), "fem_checks": _check_code_md5(), "ls_models": _md5(LM.__file__),
            "ls_node": _md5(LN.__file__)}


def _is_current(rec, cur):
    """A part's recorded code is the current code. A whole-file md5 in PRE_SPLIT_MD5 counts for fem_checks.py only while
    the check code is still the one diff-checked against that version on 25 Nov (PRE_SPLIT_CHECK_CODE, defined below
    the figures banner so that it does not enter the md5 it pins)."""
    if not isinstance(rec, dict):
        return False
    return rec == cur or (rec.get("fem_checks") in PRE_SPLIT_MD5 and cur["fem_checks"] == PRE_SPLIT_CHECK_CODE
                          and dict(rec, fem_checks=cur["fem_checks"]) == cur)


def _save(name, obj, arrays=None):
    PARTS.mkdir(parents=True, exist_ok=True)
    obj = dict(obj, _code=_code(), _written=time.strftime("%Y-%m-%d %H:%M:%S"))
    (PARTS / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    if arrays:
        np.savez_compressed(PARTS / f"{name}.npz", **arrays)
    print(f"written {PARTS / name}.json", flush=True)


def _load(name):
    p = PARTS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _models(spring):
    return {m: (LM.Model(m) if spring == "AB" else LN.ModelNODE(m)) for m in MATS}


# ======================================================================================================================
# activity of the saturation and of the cap
# ======================================================================================================================
class _Rec:
    """Wraps a branch of ls_models and records tau / cap (the trained cap lam_1 P_SCALE / sqrt 3) at every RHS
    evaluation, the chain-stretch ratio of the AB spring and I1e - 3."""

    def __init__(self, br):
        self.br, self.spring = br, br.spring
        self.tau_cap, self.xc, self.I1e = 0.0, 0.0, 0.0

    def evaluate(self, lam, x):
        lv = np.exp(np.array([x[0], x[1], -x[0] - x[1]]))
        le = lam / lv
        I1e = float(le @ le)
        s = self.spring.alpha(I1e) * (le * le - I1e / 3.0)
        tau = math.sqrt(0.5 * float(s @ s))
        self.tau_cap = max(self.tau_cap, tau / (lam[0] * LM.P_SCALE / math.sqrt(3.0)))
        self.I1e = max(self.I1e, I1e - 3.0)
        if hasattr(self.spring, "sqrtN"):
            self.xc = max(self.xc, math.sqrt(I1e / 3.0) / self.spring.sqrtN)
        return self.br.evaluate(lam, x)

    def P22(self, lam, x):
        return self.br.P22(lam, x)


def _activity_run(model, lam, t, mode, bound_off):
    keep = (LM.X_LO, LM.X_HI)
    if bound_off:
        _widen_bound()
    B, C = model.B, model.C
    model.B, model.C = _Rec(B), _Rec(C)
    try:
        out = LM.simulate(model, lam, t, mode)
        rec = (model.B, model.C)
    finally:
        model.B, model.C = B, C
        LM.X_LO, LM.X_HI = keep
    PS = LM.P_SCALE
    pk = float(np.max(np.abs(out["P_total"])))
    raw = {b: PS * np.arctanh(np.clip(out[b] / PS, -1 + 1e-16, 1 - 1e-16)) for b in ("P_B", "P_C")}
    dP = sum(raw[b] - out[b] for b in raw)
    return dict(peak=pk, tanh_effect=float(np.max(np.abs(dP))) / pk,
                Pb_over_PS=max(float(np.max(np.abs(raw[b]))) for b in raw) / PS,
                tau_over_cap=max(r.tau_cap for r in rec), xc_B=rec[0].xc, xc_C=rec[1].xc,
                I1e3_B=rec[0].I1e, I1e3_C=rec[1].I1e, bound_hits=int(out["bound_hits"]))


def part_activity(spring):
    import ls_newdata as ND
    rows = []
    t0 = time.time()
    for mat in LM.P_NEW:          # the trained materials only: A60 Black (LM.P_HELD_OUT) has no training curves
        m = LM.Model(mat) if spring == "AB" else LN.ModelNODE(mat)
        for r in (0.001, 0.01, 0.1, 0.5):
            c = ND.training_uc(mat, r)
            rows.append(dict(material=mat, path=f"training uniaxial compression {r:g} /s", group="training",
                             **_activity_run(m, c["lam"], c["t"], "uniaxial", bound_off=False)))
        if mat in MATS:
            for b in ND.blocks(material=mat):
                mode = "plane_strain" if b["mode"] == "plane_strain" else "uniaxial"
                name = (f"plane strain {b['rate']:g} /s" if b["mode"] == "plane_strain"
                        else f"tension {b['orientation']} deg {b['rate']:g} /s")
                rows.append(dict(material=mat, path=name, group="test",
                                 **_activity_run(m, b["lam1"], b["t"], mode, bound_off=b["mode"] == "tension")))
            for name, targets, mode, rate in _patch_paths(mat):
                lam, t, _ = FC.load_program(targets, rate, n_leg=CHOSEN["n_leg"])
                rows.append(dict(material=mat, path=name, group="patch",
                                 **_activity_run(m, lam, t, mode, bound_off=True)))
        print(f"   {spring} {mat} done ({time.time() - t0:.0f} s)", flush=True)
    _save(f"activity_{spring}", dict(spring=spring, rows=rows, seconds=time.time() - t0))


def _patch_paths(mat):
    out = [(f"patch uniaxial tension {UT_MAX[mat]} 0.01 /s", [1.0, UT_MAX[mat], 1.0], "uniaxial", 0.01)]
    out += [(f"patch plane strain {PS_MIN} {r:g} /s", [1.0, PS_MIN, 1.0], "plane_strain", r) for r in (0.01, 0.001)]
    out += [(f"patch uniaxial compression {UC_MIN} {r:g} /s", [1.0, UC_MIN, 1.0], "uniaxial", r) for r in (0.01, 0.001)]
    return out


# ======================================================================================================================
# homogeneous patch tests (1) - (3)
# ======================================================================================================================
_KERNELS = {}


def _kernel(table, n_sub, scheme):
    key = (id(table), n_sub, scheme)
    if key not in _KERNELS:
        _KERNELS[key] = FC.Kernel(table, n_sub=n_sub, scheme=scheme)
    return _KERNELS[key]


def _homogeneous(table, mat, mode, targets, rate, n_leg, n_sub, scheme, ref_cache, h_min=None, ratio=None):
    """One FE run on the distorted patch against the Radau reference at the same samples."""
    X, conn = _patch_mesh()
    i = table.index(mat)
    fe = FC.PlaneStressFE(X, conn, i, table, kernel=_kernel(table, n_sub, scheme))
    h_min = CHOSEN["h_min"] if h_min is None else h_min
    ratio = CHOSEN["ratio"] if ratio is None else ratio
    lam, t, ends = FC.load_program(targets, rate, n_leg=n_leg, h_min=h_min, ratio=ratio)
    bc = FC.bc_uniaxial if mode == "uniaxial" else FC.bc_plane_strain
    fixed, vals, rdofs, H = bc(X, lam)
    e = FC.edges(X)
    t0 = time.time()
    out = fe.run(t, fixed, vals, reactions={"R": rdofs}, track={"top_u2": 2 * e["top"] + 1},
                 save_at=(int(ends[1]), len(t) - 1))
    sec = time.time() - t0
    P = out["R"] / (H * fe.thickness)
    key = (mat, mode, tuple(targets), rate, n_leg, h_min, ratio)
    if key not in ref_cache:
        ref_cache[key] = LM.simulate(table.models[i], lam, t, mode, **REF_TOL)
    ref = ref_cache[key]
    Pref = ref["P_total"]
    err = np.abs(P - Pref) / np.max(np.abs(Pref))
    k = int(np.argmax(err))
    where = "loading" if k < ends[1] else ("turning point" if k == ends[1] else
                                           f"unloading, {k - ends[1]} steps after the turn")
    # homogeneity and the lateral stretch
    spread = 0.0
    for kk, sv in out["saved"].items():
        F, _, _, _, _ = fe.gauss_fields(sv["U"], sv["U"], sv["state"], 0.0)
        spread = max(spread, float(np.max(np.abs(F - F.mean(0)))))
    lam2 = 1.0 + out["track_top_u2"] / np.ptp(X[:, 1])
    lam2_err = (float(np.max(np.abs(lam2 - lam ** -0.5))) if mode == "uniaxial"
                else float(np.max(np.abs(lam2 - 1.0))))
    return dict(material=mat, mode=mode, targets=list(targets), rate=rate, n_leg=n_leg, n_sub=n_sub, scheme=scheme,
                h_min=h_min, ratio=ratio, n_steps=len(t) - 1, err=float(err.max()), k=k, turn=int(ends[1]),
                where=where, peak=float(np.max(np.abs(Pref))), newton_max=int(out["newton"].max()),
                newton_mean=float(out["newton"][1:].mean()), cuts=int(out["cuts"].sum()),
                res_local=float(max(out["res_B"].max(), out["res_C"].max())),
                err_ind=float(max(out["err_B"].max(), out["err_C"].max())),
                tau_over_cap=float(out["tau_over_cap"].max()), T_over_PS=float(out["T_over_PS"].max()),
                x_B=float(out["x_B"].max()), x_C=float(out["x_C"].max()), homogeneity=spread,
                lateral_err=lam2_err, bound_hits_ref=int(ref["bound_hits"]), seconds=sec), \
        dict(lam=lam, t=t, P_fe=P, P_ref=Pref, P_A=ref["P_A"], P_B=ref["P_B"], P_C=ref["P_C"])


def _patch_part(name, spring, cases, studies):
    """cases: [(mat, mode, targets, rate)]; studies: which cases get the n and m studies (indices)."""
    _widen_bound()
    table = FC.MaterialTable(spring, list(MATS))
    refs, rows, arrays = {}, [], {}
    t0 = time.time()
    for ci, (mat, mode, targets, rate) in enumerate(cases):
        r, a = _homogeneous(table, mat, mode, targets, rate, CHOSEN["n_leg"], CHOSEN["n_sub"], CHOSEN["scheme"], refs)
        r["role"] = "chosen"
        rows.append(r)
        tag = f"{SHORT[mat]}_{mode}_{rate:g}"
        for k, v in a.items():
            arrays[f"{tag}__{k}"] = v
        print(f"   {spring} {name} {mat} {mode} {targets} {rate}: err {r['err']:.2e} ({r['where']}), Newton <= "
              f"{r['newton_max']}, {r['seconds']:.0f} s", flush=True)
        if ci in studies:
            for n in N_STUDY:
                if n != CHOSEN["n_leg"]:
                    s, _ = _homogeneous(table, mat, mode, targets, rate, n, CHOSEN["n_sub"], CHOSEN["scheme"], refs)
                    s["role"] = "study_n"
                    rows.append(s)
            for m in M_STUDY:
                if m != CHOSEN["n_sub"]:
                    s, _ = _homogeneous(table, mat, mode, targets, rate, CHOSEN["n_leg"], m, CHOSEN["scheme"], refs)
                    s["role"] = "study_m"
                    rows.append(s)
            for n in BE_STUDY:
                s, _ = _homogeneous(table, mat, mode, targets, rate, n, 1, "be", refs)
                s["role"] = "study_be"
                rows.append(s)
            print(f"   {spring} {name} {mat}: studies done ({time.time() - t0:.0f} s)", flush=True)
    # the reference with the lam_v bound as trained (tension: the bound acts)
    bound = []
    if name == "ut":
        keep = (LM.X_LO, LM.X_HI)
        LM.X_LO, LM.X_HI = math.log(0.2), math.log(1.5)
        for mat, mode, targets, rate in cases:
            lam, t, _ = FC.load_program(targets, rate, n_leg=CHOSEN["n_leg"], h_min=CHOSEN["h_min"],
                                        ratio=CHOSEN["ratio"])
            o = LM.simulate(table.models[table.index(mat)], lam, t, mode)
            bound.append(dict(material=mat, bound_hits=int(o["bound_hits"]),
                              peak_with_bound=float(np.max(np.abs(o["P_total"]))),
                              peak_widened=float(np.max(np.abs(refs[(mat, mode, tuple(targets), rate, CHOSEN['n_leg'],
                                                                     CHOSEN['h_min'], CHOSEN['ratio'])]["P_total"])))))
        LM.X_LO, LM.X_HI = keep
    _save(f"{name}_{spring}", dict(spring=spring, part=name, chosen=CHOSEN, rows=rows, bound=bound,
                                   seconds=time.time() - t0), arrays)


def part_ut(spring):
    cases = [(m, "uniaxial", [1.0, UT_MAX[m], 1.0], 0.01) for m in MATS]
    _patch_part("ut", spring, cases, studies=range(len(cases)))


def part_ps(spring):
    cases = [(m, "plane_strain", [1.0, PS_MIN, 1.0], r) for m in MATS for r in (0.01, 0.001)]
    _patch_part("ps", spring, cases, studies=())


def part_uc(spring):
    cases = [(m, "uniaxial", [1.0, UC_MIN, 1.0], r) for m in MATS for r in (0.01, 0.001)]
    _patch_part("uc", spring, cases, studies=(4,))          # the study on A95 at 0.01 /s (the hardest case)


# ======================================================================================================================
# (4) tangent and consistency checks
# ======================================================================================================================
def _rand_spd_det1(rng, scale):
    """Random symmetric positive definite 3 x 3 block (in-plane 2 x 2 + 33) with det 1 -> (11, 22, 12, 33)."""
    A = rng.normal(size=(2, 2)) * scale
    L = 0.5 * (A + A.T)
    w, V = np.linalg.eigh(L)
    C2 = V @ np.diag(np.exp(w)) @ V.T
    c33 = np.exp(rng.normal() * scale)
    s = (np.linalg.det(C2) * c33) ** (-1.0 / 3.0)
    C2, c33 = C2 * s, c33 * s
    return np.array([C2[0, 0], C2[1, 1], C2[0, 1], c33])


def _R2(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _paths():
    """(name, list of F2 from rest, dt): the internal state of every check state comes from driving the material point
    itself along a path from rest (so it is consistent with the trained flow); the tangent is taken on the last step."""
    I = np.eye(2)
    ua = lambda l: np.diag([l, l ** -0.5])                                             # noqa: E731
    n = 20
    s = np.linspace(0.0, 1.0, n + 1)[1:]

    def general(u, sign=1.0):
        th = 0.5 * u
        return _R2(th) @ np.array([[1.0 + 0.15 * u, sign * 0.20 * u], [0.0, 1.0 - 0.07 * u]])
    shear_rev = [general(v) for v in s] + [general(1.0 - 0.6 * v) for v in s[: n // 2]]
    return [("rest (all eigenvalues equal), dt 0.5 s", [I], 0.5),
            ("rest, dt 0 (elastic)", [I], 0.0),
            ("in-plane equibiaxial 1 -> 1.10 (equal in-plane eigenvalues everywhere)", [(1.0 + 0.1 * v) * I for v in s],
             1.0),
            ("in-plane equibiaxial compression 1 -> 0.9, rotated 30 deg (uniaxial tension through the thickness)",
             [_R2(0.5236) @ ((1.0 - 0.1 * v) * I) for v in s], 1.0),
            ("uniaxial 1 -> 1.20 at 0.01 /s (lam2 = lam3)", [ua(1.0 + 0.2 * v) for v in s], 1.0),
            ("uniaxial compression 1 -> 0.6 at 0.01 /s", [ua(1.0 - 0.4 * v) for v in s], 2.0),
            ("general: stretch, shear and rotation together (non-coaxial)", [general(v) for v in s], 0.75),
            ("general: then the shear reversed (non-proportional)", shear_rev, 0.75)]


def _states(point, prm):
    """(name, F2n, F2, state, dt) at the end of each path of _paths(), the next increment continuing the path."""
    out = []
    for name, path, dt in _paths():
        st = jnp.asarray(FC.init_state(1)[0])
        Fp = np.eye(2)
        for F in path[:-1]:
            _, st, _ = point(jnp.asarray(Fp), jnp.asarray(F), st, prm, dt)
            Fp = F
        out.append((name, Fp, path[-1], np.asarray(st), dt))
    return out


def part_tangent(spring):
    import scipy.linalg as sla
    rng = np.random.default_rng(20261124)
    res = {"spring": spring}
    t0 = time.time()
    # 2 x 2 tensor functions
    worst = {"exp": 0.0, "log": 0.0, "tanh": 0.0}
    for k in range(400):
        if k < 100:
            a = rng.normal()
            M = a * np.eye(2) + (10.0 ** -rng.uniform(3, 14)) * rng.normal(size=(2, 2))
        else:
            M = rng.normal(size=(2, 2))
        M = 0.5 * (M + M.T)
        E = sla.expm(M)
        e = np.array(FC.exp_s2(M[0, 0], M[1, 1], M[0, 1]))
        worst["exp"] = max(worst["exp"], float(np.max(np.abs(e - [E[0, 0], E[1, 1], E[0, 1]])) / np.max(np.abs(E))))
        lg = np.array(FC.log_s2(E[0, 0], E[1, 1], E[0, 1]))
        worst["log"] = max(worst["log"], float(np.max(np.abs(lg - [M[0, 0], M[1, 1], M[0, 1]])) /
                                               max(np.max(np.abs(M)), 1e-12)))
        T = 150.0 * M
        w, V = np.linalg.eigh(T)
        Ts = V @ np.diag(225.0 * np.tanh(w / 225.0)) @ V.T
        th = np.array(FC.tanh_s2(T[0, 0], T[1, 1], T[0, 1], 225.0))
        worst["tanh"] = max(worst["tanh"], float(np.max(np.abs(th - [Ts[0, 0], Ts[1, 1], Ts[0, 1]])) /
                                                 np.max(np.abs(Ts))))
    res["tensor_functions_vs_scipy"] = worst
    fd2 = {}
    for name, f, v0 in (("exp", FC.exp_s2, (0.3, 0.3, 0.0)), ("log", FC.log_s2, (1.2, 1.2, 0.0)),
                        ("tanh", lambda a, d, c: FC.tanh_s2(a, d, c, 225.0), (30.0, 30.0, 0.0))):
        g = lambda v: jnp.stack(f(v[0], v[1], v[2]))           # noqa: E731
        v0 = np.array(v0)
        J = np.asarray(jax.jacfwd(g)(jnp.asarray(v0)))
        H = np.asarray(jax.jacfwd(jax.jacfwd(g))(jnp.asarray(v0)))
        h = 1e-6
        Jfd = np.stack([(np.asarray(g(jnp.asarray(v0 + h * np.eye(3)[i]))) - np.asarray(g(jnp.asarray(v0 - h * np.eye(3)[i]))))
                        / (2 * h) for i in range(3)], 1)
        fd2[name] = dict(jac_rel=float(np.max(np.abs(J - Jfd)) / np.max(np.abs(J))), hessian_finite=bool(np.all(np.isfinite(H))))
    res["tensor_functions_degenerate_derivatives"] = fd2
    # JAX ports against the NumPy originals
    table = FC.MaterialTable(spring, list(MATS))
    pt = FC.make_point(table)
    point = jax.jit(pt.point)
    ports = {}
    I1s = 3.0 + np.array([0.0, 1e-6, 1e-4, 1e-3, 3e-3, 1e-2, 0.1, 0.5, 1.5])
    an = {br: FC.make_alpha_node(table.shared["f" + br]) for br in ("B", "C")} if spring == "NODE" else None
    phis = {br: FC.make_phi(table.shared["g" + br]) for br in ("B", "C")}
    for i, m in enumerate(table.models):
        prm = {k: jnp.asarray(v) for k, v in table.params(i).items()}
        d = {"alpha_A": max(abs(float(FC.alpha_A(x, prm["muA"], prm["NA"])) / m.A.alpha(x) - 1) for x in I1s)}
        for br in ("B", "C"):
            sp = getattr(m, br).spring
            if spring == "AB":
                f = lambda x: float(FC.alpha_AB(x, prm["mu" + br], prm["N" + br]))   # noqa: E731
            else:
                f = lambda x: float(an[br](x, prm["c" + br], prm["fb0" + br]))       # noqa: E731
            d["alpha_" + br] = max(abs(f(x) / sp.alpha(x) - 1) for x in I1s)
            g = getattr(m, br).g
            dd = 0.0
            for tau in (0.0, 1e-3, 0.03, 0.3, 3.0, 20.0, 60.0):
                for I1v in (3.0, 3.05, 3.5, 4.5):
                    ref = LM.softplus(min(max(float(g([tau, I1v, 0.0, 0.0])[0]), LM.G_MIN), LM.G_MAX))
                    dd = max(dd, abs(float(phis[br](tau, I1v, prm["gb0" + br])) / ref - 1))
            d["phi_" + br] = dd
        # point at dt = 0 on diagonal states vs ls_models (P11, P22 with the saturation)
        dp = 0.0
        for trial in range(40):
            l1, l2 = math.exp(rng.uniform(-0.6, 0.4)), math.exp(rng.uniform(-0.3, 0.3))
            lam = np.array([l1, l2, 1 / (l1 * l2)])
            xb = rng.uniform(-0.3, 0.3, 2) if trial % 2 else np.log(lam[:2]) - rng.uniform(-0.3, 0.3, 2)
            xc = np.log(lam[:2]) - rng.uniform(-0.03, 0.03, 2) if trial % 3 else rng.uniform(-0.02, 0.02, 2)
            lvb, lvc = np.exp([xb[0], xb[1], -xb[0] - xb[1]]), np.exp([xc[0], xc[1], -xc[0] - xc[1]])
            st = FC.state_from_lamv(lvb, lvc)
            F = jnp.diag(jnp.asarray(lam[:2]))
            P2, _, _ = point(F, F, jnp.asarray(st), prm, 0.0)
            r11 = m.A.P11(lam) + m.B.evaluate(lam, xb)[0] + m.C.evaluate(lam, xc)[0]
            r22 = m.A.P22(lam) + m.B.P22(lam, xb) + m.C.P22(lam, xc)
            sc = max(abs(r11), abs(r22))
            dp = max(dp, abs(float(P2[0, 0]) - r11) / sc, abs(float(P2[1, 1]) - r22) / sc,
                     abs(float(P2[0, 1])) / sc, abs(float(P2[1, 0])) / sc)
        d["point_dt0_vs_ls_models"] = dp
        ports[m.material] = d
    res["ports"] = ports
    # tangent of the material point by finite differences
    tang = []
    tangent = jax.jit(pt.point_tangent)
    for i, m in enumerate(table.models):
        prm = {k: jnp.asarray(v) for k, v in table.params(i).items()}
        Escale = float(table.small_strain_modulus()[i])
        for name, F2n, F2, st, dt in _states(point, prm):
            A, P2, st_new, inf = tangent(jnp.asarray(F2n), jnp.asarray(F2), jnp.asarray(st), prm, dt)
            A = np.asarray(A)
            errs, Afds = {}, {}
            for h in (1e-5, 1e-6, 1e-7):
                Afd = np.zeros((2, 2, 2, 2))
                for a in range(2):
                    for b in range(2):
                        dF = np.zeros((2, 2))
                        dF[a, b] = h
                        Pp = np.asarray(point(jnp.asarray(F2n), jnp.asarray(F2 + dF), jnp.asarray(st), prm, dt)[0])
                        Pm = np.asarray(point(jnp.asarray(F2n), jnp.asarray(F2 - dF), jnp.asarray(st), prm, dt)[0])
                        Afd[:, :, a, b] = (Pp - Pm) / (2 * h)
                errs[h] = float(np.max(np.abs(A - Afd)) / np.max(np.abs(A)))
                Afds[h] = Afd
            # Richardson for a first-order error (at tau = 0 the flow term phi(tau) s has a |s| s part: differentiable,
            # but central differences converge only linearly in h there)
            rich = float(np.max(np.abs(A - (10.0 * Afds[1e-6] - Afds[1e-5]) / 9.0)) / np.max(np.abs(A)))
            # objectivity: superposed rotation of the current configuration (the internal state is referential)
            Q = np.array([[math.cos(0.7), -math.sin(0.7)], [math.sin(0.7), math.cos(0.7)]])
            PQ = np.asarray(point(jnp.asarray(Q @ F2n), jnp.asarray(Q @ F2), jnp.asarray(st), prm, dt)[0])
            obj = float(np.max(np.abs(PQ - Q @ np.asarray(P2))) / max(np.max(np.abs(np.asarray(P2))), 1e-3 * Escale))
            hs = sorted(errs)
            tang.append(dict(material=m.material, state=name, fd_rel={str(k): v for k, v in errs.items()},
                             fd_best=min(min(errs.values()), rich), fd_richardson=rich,
                             fd_order=float(np.log10(errs[hs[-1]] / errs[hs[0]]) / np.log10(hs[-1] / hs[0])),
                             objectivity=obj, res_local=float(max(inf[0], inf[1])),
                             P_scale=float(np.max(np.abs(np.asarray(P2)))), A_scale=float(np.max(np.abs(A))),
                             x_C=float(inf[5])))
            print(f"   {spring} {m.material} {name}: FD {min(errs.values()):.1e}, objectivity {obj:.1e}, local "
                  f"residual {float(max(inf[0], inf[1])):.0e}", flush=True)
    res["material_point"] = tang
    # element tangent by finite differences: distorted patch, A30/A70/A95 mixed, after 10 steps of a non-homogeneous
    # history (left edge clamped, right edge pulled and sheared at 0.01 /s), on the next step
    X, conn = _patch_mesh()
    mat_elem = np.array([0, 1, 2, 2, 1, 0])
    fe = FC.PlaneStressFE(X, conn, mat_elem, table, kernel=FC.Kernel(table))
    e_ = FC.edges(X)
    fixed = np.concatenate([2 * e_["left"], 2 * e_["left"] + 1, 2 * e_["right"], 2 * e_["right"] + 1])
    nr = len(e_["right"])
    tt = np.arange(12) * 1.0
    vals = np.zeros((len(tt), len(fixed)))
    vals[:, -2 * nr:-nr] = 0.03 * tt[:, None]                # u1 = 0.03 mm/s (0.01 /s over 3 mm) ...
    vals[:, -nr:] = 0.015 * tt[:, None]                      # ... and u2 = 0.015 mm/s on the right edge
    hist_out = fe.run(tt[:11], fixed, vals[:11], save_at=(9, 10))
    U_n, st = hist_out["saved"][10]["U"], hist_out["saved"][10]["state"]
    U = U_n + (U_n - hist_out["saved"][9]["U"])                                          # the next increment
    fe_, ke, _, inf_e = fe.element_forces_tangents(U, U_n, st, 1.0)
    worst_e = 0.0
    h = 1e-6
    for e in range(fe.ne):
        Kfd = np.zeros((8, 8))
        for j in range(8):
            Up, Um = U.copy(), U.copy()
            Up[fe.dofs[e, j]] += h
            Um[fe.dofs[e, j]] -= h
            fp = fe.element_forces(Up, U_n, st, 1.0)[0][e]
            fm = fe.element_forces(Um, U_n, st, 1.0)[0][e]
            Kfd[:, j] = (fp - fm) / (2 * h)
        worst_e = max(worst_e, float(np.max(np.abs(ke[e] - Kfd)) / np.max(np.abs(ke[e]))))
    res["element_fd_rel"] = worst_e
    res["element_res_local"] = float(inf_e[:, :2].max())
    # Newton convergence of the global problem: a step of uniaxial tension on the patch (A70) from rest
    fe1 = FC.PlaneStressFE(X, conn, 1, table, kernel=fe.kernel)
    lam = np.array([1.0, 1.05])
    fixed, vals, rd, H = FC.bc_uniaxial(X, lam)
    hist = []
    try:
        fe1.solve_step(np.zeros(2 * len(X)), np.zeros(2 * len(X)), fe1.init_state(), 5.0, fixed, vals[1], rtol=1e-13,
                       history=hist, max_it=12)
    except RuntimeError:
        pass                                          # round-off floor reached before 1e-13: the history is kept
    res["newton_history"] = hist
    res["seconds"] = time.time() - t0
    _save(f"tangent_{spring}", res)


# ======================================================================================================================
# (5) two elements in series
# ======================================================================================================================
def _radau_interval(model, xb, xc, la, lb, ta, tb, mode):
    """The reference's integration over one sample interval (ls_models.simulate, inner loop) for one material."""
    from scipy.integrate import solve_ivp

    def rhs(tt, X):
        f = (tt - ta) / (tb - ta)
        L = LM.stretches(la + f * (lb - la), mode)
        return np.concatenate([model.B.evaluate(L, X[:2])[1], model.C.evaluate(L, X[2:])[1]])
    sol = solve_ivp(rhs, (ta, tb), np.concatenate([xb, xc]), method="Radau", **REF_TOL)
    if not sol.success:
        raise RuntimeError(sol.message)
    xb, xc = sol.y[:2, -1].copy(), sol.y[2:, -1].copy()
    L = LM.stretches(lb, mode)
    return xb, xc, model.A.P11(L) + model.B.evaluate(L, xb)[0] + model.C.evaluate(L, xc)[0]


def _series_reference(ma, mb, lam, t, mode):
    """Two bars of unit length in series (total stretch lam(t)): lam_a + lam_b = 2 lam, equal P11 at every sample,
    each bar integrated with Radau between samples (lam_a, lam_b linear in t there). Returns lam_a, P."""
    from scipy.optimize import brentq
    n = len(lam)
    la, P = np.ones(n), np.zeros(n)
    xa = (np.zeros(2), np.zeros(2))
    xb = (np.zeros(2), np.zeros(2))
    for k in range(1, n):
        def gap(lak, keep=False):
            sa = _radau_interval(ma, *xa, la[k - 1], lak, t[k - 1], t[k], mode)
            sb = _radau_interval(mb, *xb, 2 * lam[k - 1] - la[k - 1], 2 * lam[k] - lak, t[k - 1], t[k], mode)
            return (sa[2] - sb[2], sa, sb) if keep else sa[2] - sb[2]
        d = 2.0 * abs(lam[k] - lam[k - 1]) + 1e-9
        lo, hi = la[k - 1] - d, la[k - 1] + d
        glo, ghi = gap(lo), gap(hi)
        while glo * ghi > 0:
            d *= 2
            lo, hi = la[k - 1] - d, la[k - 1] + d
            glo, ghi = gap(lo), gap(hi)
        la[k] = brentq(gap, lo, hi, xtol=1e-14, rtol=1e-14)
        _, sa, sb = gap(la[k], keep=True)
        xa, xb = (sa[0], sa[1]), (sb[0], sb[1])
        P[k] = 0.5 * (sa[2] + sb[2])
    return la, P


def part_series(spring):
    _widen_bound()
    table = FC.MaterialTable(spring, ["A30 Black", "A95 Grey"])
    X = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    conn = np.array([[0, 1, 4, 3], [1, 2, 5, 4]])
    fe = FC.PlaneStressFE(X, conn, [0, 1], table)
    lam, t, ends = FC.load_program([1.0, SERIES_MAX, 1.0], SERIES_RATE, n_leg=CHOSEN["n_leg"])
    n = len(X)
    left, right, mid = np.array([0, 3]), np.array([2, 5]), np.array([1, 4])
    fixed = np.concatenate([2 * np.arange(n) + 1, 2 * left, 2 * right])
    vals = np.zeros((len(lam), len(fixed)))
    vals[:, -2:] = (lam[:, None] - 1.0) * 2.0
    t0 = time.time()
    out = fe.run(t, fixed, vals, reactions={"left": 2 * left, "right": 2 * right}, track={"mid": 2 * mid},
                 save_at=tuple(range(len(t))))
    sec = time.time() - t0
    la = 1.0 + out["track_mid"]
    lb = 2.0 * lam - la
    P = out["right"] / 1.0
    # element stresses from their own Gauss points
    Pa, Pb = np.zeros(len(t)), np.zeros(len(t))
    for k, sv in out["saved"].items():
        if k == 0:
            continue
        prev = out["saved"][k - 1]
        _, P2, _, _, _ = fe.gauss_fields(sv["U"], prev["U"], prev["state"], t[k] - t[k - 1])
        Pa[k], Pb[k] = P2[:4, 0, 0].mean(), P2[4:, 0, 0].mean()
    pk = float(np.max(np.abs(P)))
    ma, mb = table.models
    ra = LM.simulate(ma, la, t, "plane_strain", **REF_TOL)["P_total"]
    rb = LM.simulate(mb, lb, t, "plane_strain", **REF_TOL)["P_total"]
    t1 = time.time()
    la_ref, P_ref = _series_reference(ma, mb, lam, t, "plane_strain")
    res = dict(spring=spring, n_steps=len(t) - 1, seconds_fe=sec, seconds_ref=time.time() - t1, peak=pk,
               lam_a_max=float(la.max()), lam_b_max=float(lb.max()), lam_max=SERIES_MAX, rate=SERIES_RATE,
               equilibrium=float(np.max(np.abs(out["left"] + out["right"]))) / pk,
               elements_equal_force=float(np.max(np.abs(Pa - Pb))) / pk,
               element_vs_reaction=float(max(np.max(np.abs(Pa[1:] - P[1:])), np.max(np.abs(Pb[1:] - P[1:])))) / pk,
               A30_own_path=float(np.max(np.abs(ra - P))) / pk, A95_own_path=float(np.max(np.abs(rb - P))) / pk,
               split_vs_reference=float(np.max(np.abs(la - la_ref))),
               split_rel=float(np.max(np.abs(la - la_ref))) / float(np.max(np.abs(la_ref - 1.0))),
               force_vs_reference=float(np.max(np.abs(P - P_ref))) / pk,
               newton_max=int(out["newton"].max()), res_local=float(max(out["res_B"].max(), out["res_C"].max())))
    print(f"   series {spring}: {res}", flush=True)
    _save(f"series_{spring}", res, dict(lam=lam, t=t, lam_a=la, lam_b=lb, P=P, la_ref=la_ref, P_ref=P_ref, ra=ra,
                                        rb=rb))


# ======================================================================================================================
# (6) timing
# ======================================================================================================================
def part_timing(spring, n_sub=None):
    n_sub = CHOSEN["n_sub"] if n_sub is None else n_sub
    table = FC.MaterialTable(spring, ["A30 Black", "A95 Grey"])
    X, conn = FC.rect_mesh(50, 40, 50.0, 40.0)
    c = X[conn].mean(1)
    mat = (np.hypot(c[:, 0] - 25.0, c[:, 1] - 20.0) < 10.0).astype(int)
    t0 = time.perf_counter()
    kern = FC.Kernel(table, n_sub=n_sub)
    fe = FC.PlaneStressFE(X, conn, mat, table, kernel=kern)
    build = time.perf_counter() - t0
    fixed, vals, rd, H = FC.bc_uniaxial(X, np.array([1.0, 1.01]))
    U = np.zeros(2 * len(X))
    U[0::2] = 0.01 * X[:, 0]
    U[1::2] = -0.005 * X[:, 1]
    Un = np.zeros(2 * len(X))
    st = fe.init_state()
    t0 = time.perf_counter()
    fe.element_forces_tangents(U, Un, st, 1.0)
    compile_s = time.perf_counter() - t0
    ev, asm, sol = [], [], []
    for _ in range(5):
        t0 = time.perf_counter()
        fe_, ke, st2, inf = fe.element_forces_tangents(U, Un, st, 1.0)
        t1 = time.perf_counter()
        f = fe.assemble_vector(fe_)
        K = fe.assemble_matrix(ke)
        free = fe._free(fixed)
        Kf = K[free][:, free].tocsc()
        t2 = time.perf_counter()
        FC.spla.spsolve(Kf, -f[free])
        t3 = time.perf_counter()
        ev.append(t1 - t0)
        asm.append(t2 - t1)
        sol.append(t3 - t2)
    timing = dict(eval=0.0, assemble=0.0, solve=0.0, iterations=0)
    t0 = time.perf_counter()
    _, _, _, _, its = fe.solve_step(np.zeros(2 * len(X)), Un, st, 1.0, fixed, vals[1], timing=timing)
    step_s = time.perf_counter() - t0
    import os
    res = dict(spring=spring, n_sub=n_sub, scheme="sdirk2", n_local=FC.N_LOCAL, elements=fe.ne, gauss_points=fe.ngp,
               dofs=2 * fe.n, free_dofs=int(len(fe._free(fixed))), build_s=build, compile_first_call_s=compile_s,
               element_eval_s=float(np.median(ev)), assembly_s=float(np.median(asm)), solve_s=float(np.median(sol)),
               per_iteration_s=float(np.median(ev) + np.median(asm) + np.median(sol)),
               step_newton_iterations=int(its), step_s=step_s, local_res=float(inf[:, :2].max()),
               cpu=platform.processor(), cores=os.cpu_count(), jax=jax.__version__)
    print(f"   timing {spring}: {res}", flush=True)
    _save(f"timing_{spring}_m{n_sub}", res)


# ======================================================================================================================
# (7) A60 Black, the composition held out of training, through the FE material update
# ======================================================================================================================
A60_RATE = 0.01


def part_a60(spring):
    """A60 Black (held out of training; every branch at its own P = 86.8, ls_models.p_of, like any composition) in the
    table of the crown coin (A30 + A60): homogeneous uniaxial compression load-unload to lam UC_MIN at 0.01 /s on the
    distorted patch against ls_models.simulate on the same model, as in (3); and A30 in that table against A30 alone
    (adding A60 to the table must leave A30 unchanged). The part records P and mu_A, N_A of A60. 27 Dec 2026: the
    former branch A of A60 (the energy mixture 0.5 A50 + 0.5 A70, with its two weights) is removed."""
    _widen_bound()
    t0 = time.time()
    crown = FC.MaterialTable(spring, ["A30 Black", "A60 Black"])
    alone = FC.MaterialTable(spring, ["A30 Black"])
    refs, rows, arrays = {}, [], {}
    for mat in ("A60 Black", "A30 Black"):
        r, a = _homogeneous(crown, mat, "uniaxial", [1.0, UC_MIN, 1.0], A60_RATE, CHOSEN["n_leg"], CHOSEN["n_sub"],
                            CHOSEN["scheme"], refs)
        r["role"] = "chosen"
        rows.append(r)
        for k, v in a.items():
            arrays[f"{SHORT[mat]}__{k}"] = v
        print(f"   {spring} a60 {mat}: err {r['err']:.2e} ({r['where']}), Newton <= {r['newton_max']}", flush=True)
    rp, ap = _homogeneous(alone, "A30 Black", "uniaxial", [1.0, UC_MIN, 1.0], A60_RATE, CHOSEN["n_leg"],
                          CHOSEN["n_sub"], CHOSEN["scheme"], {})
    same = float(np.max(np.abs(arrays["A30__P_fe"] - ap["P_fe"])) / np.max(np.abs(ap["P_fe"])))
    arrays["A30alone__P_fe"] = ap["P_fe"]
    pm = crown.params(crown.index("A60 Black"))
    _save(f"a60_{spring}", dict(spring=spring, part="a60", chosen=CHOSEN, rows=rows, crown_vs_alone_A30=same,
                                P=LM.p_of("A60 Black"), mu_A=float(pm["muA"]), N_A=float(pm["NA"]),
                                seconds=time.time() - t0), arrays)


# ======================================================================================================================
# (8) time integrator: backward Euler against SDIRK2 at one Gauss point; global Newton with each
# ======================================================================================================================
INT_MATS = ("A30 Black", "A60 Black")
# Representative history: the coin's program at a material point, in uniaxial compression at 0.01 /s: load-unload to
# lam 0.85, 60 s at rest, load-unload to lam 0.7, 60 s at rest (segments: start, end, duration [s]).
INT_SEGMENTS = ((1.0, 0.85, 15.0), (0.85, 1.0, 15.0), (1.0, 1.0, 60.0), (1.0, 0.7, 30.0), (0.7, 1.0, 30.0),
                (1.0, 1.0, 60.0))
INT_H = (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125)   # uniform step [s]; the FE substep is 0.03125 s
INT_FIT = 4                                                        # orders fitted over the INT_FIT smallest h


def _int_path(h):
    """Uniform steps h along INT_SEGMENTS: (lam, t), lam linear in t inside each segment."""
    lam, t = [INT_SEGMENTS[0][0]], [0.0]
    for a, b, T in INT_SEGMENTS:
        n = int(round(T / h))
        s = np.arange(1, n + 1) / n
        lam.extend((a + (b - a) * s).tolist())
        t.extend((t[-1] + T * s).tolist())
    return np.asarray(lam), np.asarray(t)


def _gp_run(kern, prm, lam, t):
    """One Gauss point driven along F2 = diag(lam, lam^-1/2) (uniaxial: sigma_22 = sigma_33 = 0 by symmetry):
    P11 at every sample, the largest final local residual."""
    st = jnp.asarray(FC.init_state(1)[0])
    P = np.zeros(len(lam))
    res = 0.0
    Fn = jnp.diag(jnp.array([lam[0], lam[0] ** -0.5]))
    for k in range(1, len(lam)):
        F = jnp.diag(jnp.array([lam[k], lam[k] ** -0.5]))
        P2, st, inf = kern.point(Fn, F, st, prm, t[k] - t[k - 1])
        P[k] = float(P2[0, 0])
        res = max(res, float(inf[0]), float(inf[1]))
        Fn = F
    return P, res


def part_integrator(spring):
    _widen_bound()
    t0 = time.time()
    table = FC.MaterialTable(spring, list(INT_MATS))
    kern = {sc: FC.Kernel(table, n_sub=1, scheme=sc) for sc in ("be", "sdirk2")}
    lam_c, t_c = _int_path(INT_H[0])
    rows, arrays = [], {"h": np.array(INT_H), "t_coarse": t_c, "lam_coarse": lam_c}
    for mat in INT_MATS:
        i = table.index(mat)
        prm = table.params(i)
        ref = LM.simulate(table.models[i], lam_c, t_c, "uniaxial", **REF_TOL)["P_total"]
        scale = float(np.max(np.abs(ref)))
        arrays[f"{SHORT[mat]}__P_ref"] = ref
        for sc in ("be", "sdirk2"):
            errs, ress, secs = [], [], []
            for h in INT_H:
                lam, t = _int_path(h)
                ts = time.time()
                P, res = _gp_run(kern[sc], prm, lam, t)
                secs.append(time.time() - ts)
                stride = int(round(INT_H[0] / h))
                Pc = P[::stride]
                errs.append(float(np.max(np.abs(Pc - ref)) / scale))
                ress.append(res)
                if h == INT_H[-1] or h == 0.03125:
                    arrays[f"{SHORT[mat]}__{sc}__P_h{h:g}"] = Pc
            lh, le = np.log(np.array(INT_H[-INT_FIT:])), np.log(np.array(errs[-INT_FIT:]))
            order = float(np.polyfit(lh, le, 1)[0])
            rows.append(dict(material=mat, scheme=sc, h=list(INT_H), err=errs, res_local=ress, seconds=secs,
                             order=order, peak=scale))
            arrays[f"{SHORT[mat]}__{sc}__err"] = np.array(errs)
            print(f"   {spring} integrator {mat} {sc}: errors " + ", ".join(f"{e:.1e}" for e in errs)
                  + f"; order {order:.2f} ({time.time() - t0:.0f} s)", flush=True)
    # global Newton with each scheme: the distorted patch (A30), uniaxial compression at 0.01 /s; the 11th step of
    # 0.5 s (lam 0.95 -> 0.945, flow active) from the previous solution (no extrapolation), residual of every iteration
    # down to the round-off floor
    X, conn = _patch_mesh()
    newton = {}
    for sc, m in (("be", 1), ("sdirk2", CHOSEN["n_sub"])):
        fe = FC.PlaneStressFE(X, conn, 0, table, kernel=FC.Kernel(table, n_sub=m, scheme=sc))
        lam = 1.0 - 0.005 * np.arange(12)
        tt = 0.5 * np.arange(12)
        fixed, vals, rd, H = FC.bc_uniaxial(X, lam)
        out = fe.run(tt[:11], fixed, vals[:11], save_at=(9, 10))
        Un, stn = out["saved"][10]["U"], out["saved"][10]["state"]
        hist = []
        try:
            fe.solve_step(Un, Un, stn, 0.5, fixed, vals[11], rtol=1e-14,
                          history=hist, max_it=12)
        except RuntimeError:
            pass                                      # round-off floor reached before 1e-14: the history is kept
        newton[sc] = [float(hh[0]) for hh in hist]
        arrays[f"newton__{sc}"] = np.array(newton[sc])
        print(f"   {spring} integrator Newton {sc} (m = {m}): " + ", ".join(f"{r:.1e}" for r in newton[sc]),
              flush=True)
    _save(f"integrator_{spring}", dict(spring=spring, part="integrator", segments=INT_SEGMENTS, h=list(INT_H),
                                       fit=INT_FIT, rows=rows, newton=newton, seconds=time.time() - t0), arrays)


# ======================================================================================================================
# report
# ======================================================================================================================
def _fmt_row(r):
    return (f"{SHORT[r['material']]} {r['rate']:g} /s: max |dP| / max |P| = {r['err']:.2e} ({r['where']}); peak "
            f"{r['peak']:.4g} MPa; {r['n_steps']} steps; Newton <= {r['newton_max']} (mean {r['newton_mean']:.2f}); "
            f"local residual <= {r['res_local']:.0e}; homogeneity |F - mean F| <= {r['homogeneity']:.0e}; lateral "
            f"stretch error {r['lateral_err']:.1e}")


def report():
    L = []
    w = L.append
    ok = {}
    w("FE core checks: fem_core.py against the trained model (written by fem_checks.py --report)")
    w(f"Run {time.strftime('%Y-%m-%d %H:%M')}; fem_core.py md5 {_md5(FC.__file__)}; fem_checks.py md5 {_md5(__file__)}; "
      f"ls_models.py md5 {_md5(LM.__file__)}; ls_node.py md5 {_md5(LN.__file__)}; jax {jax.__version__}, x64; "
      f"{platform.processor()}")
    cur = _code()
    parts = sorted(PARTS.glob("*.json"))
    recs = {p.stem: json.loads(p.read_text(encoding="utf-8")).get("_code") for p in parts}
    stale = [s for s, rec in recs.items() if not _is_current(rec, cur)]
    pre = sorted({recs[s]["fem_checks"][:8] for s in recs if s not in stale and recs[s] != cur})
    ok[("code", "all")] = not stale
    w(f"Parts read: {len(parts)} ({', '.join(p.stem for p in parts)}); written by the current code (md5 of "
      f"fem_core, fem_checks, ls_models, ls_node): {'all' if not stale else 'NOT ' + ', '.join(stale)}"
      + (f" (fem_checks.py {', '.join(pre)}: same check code, see PRE_SPLIT_MD5)" if pre else ""))
    w("")
    w("Reference: ls_models.simulate (Radau on every sample interval, rtol 1e-11, atol 1e-13) with the model of the paper,")
    w("AB springs (ls_models.Model) or NODE springs (ls_node.ModelNODE), at the same samples as the FE run (lam1 linear in t")
    w("between samples), with the lam_v bound of the training code widened (the FE has no such bound; on the patch paths the")
    w("bound is not reached anyway, see (1)). Tolerance of (1)-(3) and (5): max |dP| / max |P| < " + f"{TOL:g}.")
    w(f"Chosen setting: SDIRK2 with {CHOSEN['n_sub']} substeps per load step, {FC.N_LOCAL} local Newton iterations, "
      f"{CHOSEN['n_leg']} load steps per leg, preceded at t = 0 and at every reversal by geometric steps from "
      f"{CHOSEN['h_min']:g} s growing by {CHOSEN['ratio']:g}. Patch: 3 x 2 Q1 elements on 3 x 2 mm, two interior nodes")
    w("moved (distorted), thickness 1 mm; P11 = reaction / (height x thickness).")
    w("")
    # ---- 0 activity
    w("== 0. The saturation P_SCALE tanh(P_b / P_SCALE) and the cap tau_f = min(tau, lam1 P_SCALE / sqrt 3) of the trained code")
    w("   Paths: training = the 20 training curves (5 materials x 4 rates, uniaxial compression, lam_v bound as trained);")
    w("   test = the 15 blocks of the 23 Nov data (A30, A70, A95: plane strain at 2 rates, tension at 3 orientations);")
    w("   patch = the paths of (1)-(3). tau / cap and the AB chain stretch are maxima over every evaluation of the Radau")
    w("   right-hand side (Newton trial states included), so they are upper bounds of the values on the solution.")
    for spring in ("AB", "NODE"):
        a = _load(f"activity_{spring}")
        if a is None:
            w(f"   {spring}: missing")
            continue
        rows = a["rows"]
        for grp in ("training", "test", "patch"):
            g = [r for r in rows if r["group"] == grp]
            if not g:
                continue
            i1 = max(range(len(g)), key=lambda i: g[i]["tanh_effect"])
            i2 = max(range(len(g)), key=lambda i: g[i]["tau_over_cap"])
            i3 = max(range(len(g)), key=lambda i: g[i]["Pb_over_PS"])
            w(f"   {spring} {grp} paths ({len(g)}): max |unsaturated branch P| / P_SCALE {g[i3]['Pb_over_PS']:.3f} "
              f"({SHORT.get(g[i3]['material'], g[i3]['material'])} {g[i3]['path']}); effect of the tanh on the total P "
              f"<= {g[i1]['tanh_effect']:.1e} of the peak ({SHORT.get(g[i1]['material'], g[i1]['material'])} "
              f"{g[i1]['path']}); tau / cap <= {g[i2]['tau_over_cap']:.3f}")
        if spring == "AB":
            xc = max((r for r in rows if r["group"] != "training"), key=lambda r: r["xc_C"])
            xt = max((r for r in rows if r["group"] == "training"), key=lambda r: r["xc_C"])
            w(f"   AB clamp of the chain stretch (x <= {LM.XCHAIN_MAX}): spring C reaches x = {xt['xc_C']:.6f} on the "
              f"training paths ({xt['material']} {xt['path']}: the clamp acts there), {xc['xc_C']:.6f} on the test "
              f"and patch paths ({SHORT[xc['material']]} {xc['path']})")
    w("   Decision: the cap is a hard min that is never reached (tau / cap < 1 on every path) -> dropped in the FE, with")
    w("   tau / cap_min monitored at every Gauss point (cap_min uses the smallest principal stretch, so it is conservative).")
    w("   The tanh is smooth and acts a little (up to 5e-3 of the peak on the fastest training curves, <= 3e-4 on the test")
    w("   and patch paths) -> kept, in invariant form, so the FE reproduces the trained code; max |T| / P_SCALE is monitored.")
    w("")
    # ---- 1 - 3
    titles = {"ut": "== 1. Homogeneous uniaxial tension (lateral edges free), load-unload at 0.01 /s",
              "ps": "== 2. Plane strain (u2 = 0 at every node, free thickness), compression load-unload to lam 0.6",
              "uc": "== 3. Uniaxial compression (lateral edges free), load-unload to lam 0.5"}
    for part in ("ut", "ps", "uc"):
        w(titles[part])
        for spring in ("AB", "NODE"):
            d = _load(f"{part}_{spring}")
            if d is None:
                w(f"   {spring}: missing")
                ok[(part, spring)] = False
                continue
            ch = [r for r in d["rows"] if r["role"] == "chosen"]
            passed = all(r["err"] < TOL and r["res_local"] < 1e-10 and r["cuts"] == 0 for r in ch)
            ok[(part, spring)] = passed
            w(f"   {spring} springs, chosen setting: {'PASS' if passed else 'FAIL'} (worst {max(r['err'] for r in ch):.2e})")
            for r in ch:
                w("      " + _fmt_row(r) + (f"; to lam {r['targets'][1]}" if part == "ut" else ""))
            mon = (f"      monitors: tau / cap_min <= {max(r['tau_over_cap'] for r in ch):.3f}; max |T| / P_SCALE <= "
                   f"{max(r['T_over_PS'] for r in ch):.3f}; ")
            mon += (f"AB chain stretch x_C <= {max(r['x_C'] for r in ch):.6f} (clamp {LM.XCHAIN_MAX})" if spring == "AB"
                    else f"NODE I1e - 3 <= {max(max(r['x_B'], r['x_C']) for r in ch):.3g}")
            w(mon)
            for b in d["bound"]:
                w(f"      reference with the lam_v bound as trained, {SHORT[b['material']]}: {b['bound_hits']} "
                  f"bound hits, peak {b['peak_with_bound']:.4g} MPa (widened: {b['peak_widened']:.4g} MPa)")
            combos = sorted({(r["material"], r["rate"]) for r in d["rows"] if r["role"] != "chosen"},
                            key=lambda c: (MATS.index(c[0]), -c[1]))
            if combos:
                w("      time-step study (max |dP| / max |P|; n = load steps per leg, m = substeps):")
            for mat, rate in combos:
                rs = [r for r in d["rows"] if r["material"] == mat and r["rate"] == rate]
                sn = sorted((r for r in rs if r["role"] in ("chosen", "study_n")), key=lambda r: r["n_leg"])
                sm = sorted((r for r in rs if r["role"] in ("chosen", "study_m")), key=lambda r: r["n_sub"])
                sb = sorted((r for r in rs if r["role"] == "study_be"), key=lambda r: r["n_leg"])
                lab = f"{SHORT[mat]} {rate:g} /s"
                w(f"         {lab} SDIRK2 m = {CHOSEN['n_sub']}: " +
                  ", ".join(f"n {r['n_leg']} -> {r['err']:.1e}" for r in sn))
                w(f"         {lab} SDIRK2 n = {CHOSEN['n_leg']}: " +
                  ", ".join(f"m {r['n_sub']} -> {r['err']:.1e}" for r in sm))
                w(f"         {lab} backward Euler, one substep: " +
                  ", ".join(f"n {r['n_leg']} -> {r['err']:.1e}" for r in sb))
        w("")
    # ---- 4 tangent
    w("== 4. Consistent tangent and consistency of the JAX material point")
    for spring in ("AB", "NODE"):
        d = _load(f"tangent_{spring}")
        if d is None:
            w(f"   {spring}: missing")
            ok[("tangent", spring)] = False
            continue
        tf = d["tensor_functions_vs_scipy"]
        w(f"   {spring}: 2 x 2 functions against scipy (400 matrices, 100 within 1e-3..1e-14 of a double eigenvalue): exp "
          f"{tf['exp']:.1e}, log {tf['log']:.1e}, tanh {tf['tanh']:.1e} (relative)")
        dd = d["tensor_functions_degenerate_derivatives"]
        w("      derivatives at an exactly double eigenvalue, AD against central differences: " +
          ", ".join(f"{k} {v['jac_rel']:.1e} (second derivatives finite: {v['hessian_finite']})" for k, v in dd.items()))
        for mat, p in d["ports"].items():
            w(f"      {SHORT[mat]} JAX ports against ls_models / ls_node (max relative difference): " +
              ", ".join(f"{k} {v:.1e}" for k, v in p.items()))
        mp = d["material_point"]
        fd_worst = max(r["fd_best"] for r in mp)
        obj_worst = max(r["objectivity"] for r in mp)
        ports_worst = max(max(p.values()) for p in d["ports"].values())
        passed = fd_worst < 1e-6 and d["element_fd_rel"] < 1e-6 and obj_worst < 1e-10 and ports_worst < 1e-10
        ok[("tangent", spring)] = passed
        w(f"      material point dP2/dF2 (jacfwd through the whole load step: 8 substeps x 2 stages) against central "
          f"differences (h = 1e-5, 1e-6, 1e-7, and the Richardson value (10 FD(1e-6) - FD(1e-5)) / 9; the best), 3 "
          f"materials x {len(mp) // 3} states, the internal state of each obtained by driving the material point from rest "
          f"along the named path: worst {fd_worst:.1e}; objectivity (P2(Q F) = Q P2(F), Q a rotation by 0.7 rad) worst "
          f"{obj_worst:.1e}; {'PASS' if passed else 'FAIL'}")
        w("      (At rest the flow term phi(tau) s carries a |s| s part, phi depending on the norm tau: differentiable, but "
          "central differences converge only linearly in h there, as the rest rows show; the Richardson value removes "
          "that first-order term.)")
        for r in mp:
            w(f"         {SHORT[r['material']]} {r['state']}: FD {r['fd_best']:.1e} (h: " +
              ", ".join(f"{k} {v:.1e}" for k, v in r["fd_rel"].items()) + f"; Richardson {r['fd_richardson']:.1e}), "
              f"local residual {r['res_local']:.0e}")
        w(f"      element tangent K_e against central differences of f_e (h = 1e-6; distorted 3 x 2 patch, A30/A70/A95 "
          f"mixed, on the 11th step of a non-homogeneous history: left edge clamped, right edge pulled and sheared): worst "
          f"{d['element_fd_rel']:.1e} (local residual {d['element_res_local']:.0e})")
        hist = [h[0] for h in d["newton_history"]]
        k = next((i for i in range(1, len(hist)) if hist[i] >= hist[i - 1]), len(hist))
        w("      global Newton, uniaxial step 1 -> 1.05 in 5 s from rest (A70, distorted patch), residual per iteration "
          "[N/mm] down to the round-off floor: " + ", ".join(f"{h:.1e}" for h in hist[:k]) + " (quadratic)")
    w("")
    # ---- 5 series
    w(f"== 5. Two elements in series (A30 | A95, unit length each), plane strain (u2 = 0 everywhere: each element "
      f"exactly homogeneous), total stretch 1 -> {SERIES_MAX} -> 1 at {SERIES_RATE:g} /s")
    for spring in ("AB", "NODE"):
        d = _load(f"series_{spring}")
        if d is None:
            w(f"   {spring}: missing")
            ok[("series", spring)] = False
            continue
        passed = (d["equilibrium"] < 1e-8 and d["elements_equal_force"] < 1e-8 and d["A30_own_path"] < TOL and
                  d["A95_own_path"] < TOL and d["force_vs_reference"] < TOL and d["split_rel"] < TOL)
        ok[("series", spring)] = passed
        w(f"   {spring}: {'PASS' if passed else 'FAIL'}; peak P11 {d['peak']:.4g} MPa; lam_A30 up to {d['lam_a_max']:.4f}, "
          f"lam_A95 up to {d['lam_b_max']:.5f}")
        w(f"      equal force: |R_left + R_right| / peak {d['equilibrium']:.1e}; the two elements' own P11 differ by "
          f"{d['elements_equal_force']:.1e} of the peak, and from the reaction by {d['element_vs_reaction']:.1e}")
        w(f"      each element on its own FE stretch history through the reference: A30 {d['A30_own_path']:.1e}, A95 "
          f"{d['A95_own_path']:.1e} of the peak")
        w(f"      against the independent series solution (Radau per bar, equal force found by brentq at every sample): "
          f"split max |dlam_A30| {d['split_vs_reference']:.1e} ({d['split_rel']:.1e} of max |lam_A30 - 1|), force "
          f"{d['force_vs_reference']:.1e} of the peak")
    w("")
    # ---- 7 A60
    w(f"== 7. A60 Black, held out of training (every branch at P = {LM.p_of('A60 Black'):g}, like any composition), "
      f"through the FE material update in the crown's table (A30 + A60): uniaxial compression load-unload to lam "
      f"{UC_MIN} at {A60_RATE:g} /s, as (3)")
    for spring in ("AB", "NODE"):
        d = _load(f"a60_{spring}")
        if d is None:
            w(f"   {spring}: missing")
            ok[("a60", spring)] = False
            continue
        ch = d["rows"]
        same = d.get("crown_vs_alone_A30", d.get("mixed_vs_plain_A30", math.inf))   # key before 27 Dec 2026
        passed = (all(r["err"] < TOL and r["res_local"] < 1e-10 and r["cuts"] == 0 for r in ch) and same < 1e-12)
        ok[("a60", spring)] = passed
        w(f"   {spring} springs: {'PASS' if passed else 'FAIL'}; "
          + (f"branch A of A60 at P = {d['P']:g}: mu_A {d['mu_A']:.6f} MPa, N_A {d['N_A']:.6f}" if "mu_A" in d
             else "branch A of A60 not recorded (part written before 27 Dec 2026)"))
        for r in ch:
            w("      " + _fmt_row(r))
        w(f"      A30 in this table against A30 alone: max |dP| / max |P| = {same:.1e}")
    w("")
    # ---- 8 integrator
    w("== 8. Time integrator at one Gauss point: backward Euler against SDIRK2, one substep per step of uniform size h, "
      "along the coin's program in")
    w("   uniaxial compression at 0.01 /s (load-unload to lam 0.85, 60 s at rest, load-unload to lam 0.7, 60 s at "
      "rest); error = max |dP11| / max |P11|")
    w("   at the samples of the largest h against the reference; global Newton with each scheme (informative, not in "
      "the verdict)")
    for spring in ("AB", "NODE"):
        d = _load(f"integrator_{spring}")
        if d is None:
            w(f"   {spring}: missing")
            continue
        rows = d["rows"]
        name = {"be": "backward Euler", "sdirk2": "SDIRK2"}
        w(f"   {spring} springs: observed order over the {d['fit']} smallest h: " + "; ".join(
            f"{name[sc]} " + ", ".join(f"{SHORT[r['material']]} {r['order']:.2f}" for r in rows if r["scheme"] == sc)
            for sc in ("be", "sdirk2")))
        for r in rows:
            w(f"      {SHORT[r['material']]} {name[r['scheme']]}: " + ", ".join(
                f"h {h:g} s -> {e:.1e}" for h, e in zip(r["h"], r["err"])) + f"; local residual <= "
              f"{max(r['res_local']):.0e}; {sum(r['seconds']):.0f} s")
        for sc, hist in d["newton"].items():
            w(f"      global Newton, {name[sc]} ({1 if sc == 'be' else CHOSEN['n_sub']} substep(s)), patch (A30) step "
              f"lam 0.950 -> 0.945 in 0.5 s, residual per iteration [N/mm]: " + ", ".join(f"{x:.1e}" for x in hist))
    w("")
    # ---- 6 timing
    w("== 6. Cost on a 2000-element mesh (50 x 40 Q1, 8000 Gauss points, A30 plate with an A95 disk), one uniaxial step")
    for f in sorted(PARTS.glob("timing_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        w(f"   {d['spring']}, SDIRK2 m = {d['n_sub']}: element forces + tangents {d['element_eval_s']:.2f} s, assembly "
          f"{d['assembly_s']:.3f} s, sparse solve {d['solve_s']:.3f} s ({d['free_dofs']} free dofs) -> "
          f"{d['per_iteration_s']:.2f} s per Newton iteration; first call (compilation) {d['compile_first_call_s']:.0f} s; "
          f"the step took {d['step_newton_iterations']} iterations ({d['step_s']:.1f} s)")
    w("")
    verdict = all(ok.get((p, s), False) for p in ("ut", "ps", "uc", "tangent", "series", "a60")
                  for s in ("AB", "NODE"))
    verdict = verdict and ok[("code", "all")]
    names = {"ut": "(1) uniaxial tension", "ps": "(2) plane strain", "uc": "(3) uniaxial compression",
             "tangent": "(4) tangent", "series": "(5) series patch", "a60": "(7) A60 Black"}
    w("== Summary")
    for p in ("ut", "ps", "uc", "tangent", "series", "a60"):
        w(f"   {names[p]}: AB {'PASS' if ok.get((p, 'AB')) else 'FAIL'}, NODE "
          f"{'PASS' if ok.get((p, 'NODE')) else 'FAIL'}")
    w(f"   every part written by the current code: {'yes' if ok[('code', 'all')] else 'NO'}")
    w(f"   (1)-(5) and (7) pass for both spring types: {'YES' if verdict else 'NO'}")
    (HERE / "results" / "checks.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return verdict


# ======================================================================================================================
# figures
# ======================================================================================================================
# Check-code md5 that the PRE_SPLIT_MD5 exception is valid for (25 Nov 2026: the fd9d3c37 check code plus the
# provenance rule only). Any later change to the check code dates the old parts: re-run them (all 16) and the
# exception can go. Kept here, outside the hashed check code, on purpose.
PRE_SPLIT_CHECK_CODE = "d307cf9369d29c167513c15b9631d143"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12.5, "axes.titlepad": 6.0,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "axes.grid": False, "axes.linewidth": 0.9,
        "xtick.major.width": 0.9, "ytick.major.width": 0.9, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "legend.fontsize": 11, "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "#2B2B2B",
        "legend.framealpha": 1.0, "savefig.dpi": 300, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic"})
    return plt


RATE_COLOR = {0.01: "#6FAF9D", 0.001: "#4F79A7"}          # the paper's rate colours
DARK = "#2B2B2B"


def _even_markers(x, y, n):
    """Indices of about n points evenly spaced along the curve (arc length in axes-normalized units)."""
    xr = max(float(np.ptp(x)), 1e-12)
    yr = max(float(np.ptp(y)), 1e-12)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x) / xr, np.diff(y) / yr))])
    idx = np.searchsorted(s, np.linspace(0.0, s[-1], n))
    return np.unique(np.clip(idx, 0, len(x) - 1))


def _sci(x):
    """1.2e-04 -> '1.2 x 10^-4' in mathtext."""
    m, e = f"{x:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def figures(out_dir=CHECK_FIGS):
    """The check figures (--check-figures), from the parts: patch_tests_AB.png, patch_tests_NODE.png and
    time_step_study.png in out_dir (default results/check_figures, never figures/fem). Their numbers are in
    results/checks.txt."""
    plt = _style()
    from matplotlib.lines import Line2D
    FIGS = Path(out_dir)
    FIGS.mkdir(parents=True, exist_ok=True)
    cols = [("ut", "uniaxial", [0.01], "Uniaxial tension"), ("ps", "plane_strain", [0.01, 0.001], "Plane strain"),
            ("uc", "uniaxial", [0.01, 0.001], "Uniaxial compression")]
    # patch tests: one figure per spring variant; rows = materials, columns = tests; one number per panel
    for spring in ("AB", "NODE"):
        data = {p: (np.load(PARTS / f"{p}_{spring}.npz") if (PARTS / f"{p}_{spring}.npz").exists() else None)
                for p in ("ut", "ps", "uc")}
        rows = {p: _load(f"{p}_{spring}") for p in ("ut", "ps", "uc")}
        if any(v is None for v in data.values()) or any(v is None for v in rows.values()):
            continue
        fig, axes = plt.subplots(3, 3, figsize=(9.6, 9.4))
        for i, mat in enumerate(MATS):
            for j, (p, mode, rates, title) in enumerate(cols):
                ax = axes[i, j]
                for r in rates:
                    tag = f"{SHORT[mat]}_{mode}_{r:g}"
                    lam, Pf, Pr = data[p][f"{tag}__lam"], data[p][f"{tag}__P_fe"], data[p][f"{tag}__P_ref"]
                    sgn = 1.0 if p == "ut" else -1.0
                    eps, sig, sfe = sgn * np.log(lam), sgn * Pr * lam, sgn * Pf * lam
                    ax.plot(eps, sig, color=RATE_COLOR[r], lw=3.0, alpha=0.7, solid_capstyle="round", zorder=2)
                    idx = _even_markers(eps, sig, 24)
                    ax.plot(eps[idx], sfe[idx], "o", ms=4.0, mfc="white", mec=DARK, mew=0.9, zorder=3)
                err = max(rw["err"] for rw in rows[p]["rows"] if rw["role"] == "chosen" and rw["material"] == mat)
                ax.text(0.04, 0.97, "max error " + _sci(err), transform=ax.transAxes, ha="left", va="top",
                        fontsize=10.5, color=DARK)
                ax.set_title(SHORT[mat], fontsize=12.5)
                ax.set_xlim(0, None)
                ax.set_ylim(0, None)
                if i == 2:
                    ax.set_xlabel("True strain")
                if j == 0:
                    ax.set_ylabel("True stress [MPa]")
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
        handles = [Line2D([], [], color=RATE_COLOR[0.01], lw=3.0, alpha=0.7),
                   Line2D([], [], color=RATE_COLOR[0.001], lw=3.0, alpha=0.7),
                   Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec=DARK, mew=0.9)]
        fig.legend(handles, ["Reference, 0.01 /s", "Reference, 0.001 /s", "Finite elements"], loc="lower center",
                   ncol=3, bbox_to_anchor=(0.5, 0.005))
        fig.tight_layout(rect=(0, 0.05, 1, 0.955), h_pad=1.4, w_pad=1.2)
        for j, (_, _, _, title) in enumerate(cols):
            bb = axes[0, j].get_position()
            fig.text(0.5 * (bb.x0 + bb.x1), 0.985, title, ha="center", va="top", fontsize=13, fontweight="bold")
        fig.text(0.012, 0.012, f"{spring} springs", ha="left", va="bottom", fontsize=12, fontweight="bold",
                 color=DARK)
        out = FIGS / f"patch_tests_{spring}.png"
        fig.savefig(out, dpi=300)
        plt.close(fig)
        print(f"written {out}")
    # time-step study (uniaxial tension): one panel per spring variant
    have = [sp for sp in ("AB", "NODE") if _load(f"ut_{sp}") is not None]
    if have:
        fig, axes = plt.subplots(1, len(have), figsize=(4.4 * len(have) + 0.4, 4.6), squeeze=False, sharey=True)
        MCOL = {"A30 Black": "#4F79A7", "A70 Black": "#7E5AA6", "A95 Grey": "#D06A2C"}
        for ax, spring in zip(axes[0], have):
            d = _load(f"ut_{spring}")
            for mat in MATS:
                rs = [r for r in d["rows"] if r["material"] == mat]
                sn = sorted((r for r in rs if r["role"] in ("chosen", "study_n")), key=lambda r: r["n_leg"])
                sb = sorted((r for r in rs if r["role"] == "study_be"), key=lambda r: r["n_leg"])
                ax.plot([r["n_leg"] for r in sn], [r["err"] for r in sn], "-o", color=MCOL[mat], lw=1.9, ms=5.5,
                        zorder=3)
                ax.plot([r["n_leg"] for r in sb], [r["err"] for r in sb], "--s", color=MCOL[mat], lw=1.4, ms=5.0,
                        mfc="white", zorder=3)
            ax.axhline(TOL, color=DARK, lw=1.0, ls=(0, (1.5, 2.0)), zorder=1)
            ax.text(N_STUDY[-1], TOL * 1.3, "tolerance", fontsize=10.5, color=DARK, ha="right", va="bottom")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([25, 50, 100, 200, 400])
            ax.set_xticklabels(["25", "50", "100", "200", "400"])
            ax.minorticks_off()
            ax.set_xlabel("Load steps per leg")
            ax.set_title(f"{spring} springs")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[0, 0].set_ylabel(r"max $|\Delta P|$ / peak $|P|$")
        fig.text(0.012, 0.985, "Uniaxial tension, 0.01 /s", ha="left", va="top", fontsize=11, color="#5F5F5F")
        handles = [Line2D([], [], color=MCOL[m], lw=1.9) for m in MATS]
        handles += [Line2D([], [], color=DARK, lw=1.9, marker="o", ms=5.5),
                    Line2D([], [], color=DARK, lw=1.4, ls="--", marker="s", ms=5.0, mfc="white")]
        labels = [SHORT[m] for m in MATS] + [f"SDIRK2, {CHOSEN['n_sub']} substeps", "Backward Euler"]
        fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=10.5,
                   handlelength=2.2, columnspacing=1.2)
        fig.tight_layout(rect=(0, 0.1, 1, 0.94), w_pad=1.5)
        out = FIGS / "time_step_study.png"
        fig.savefig(out, dpi=300)
        plt.close(fig)
        print(f"written {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=("activity", "ut", "ps", "uc", "tangent", "series", "timing", "a60",
                                       "integrator"))
    ap.add_argument("--spring", choices=("AB", "NODE"), default="AB")
    ap.add_argument("--n-sub", type=int, default=None, help="timing only: substeps")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--check-figures", nargs="?", const=str(CHECK_FIGS), default=None, metavar="DIR",
                    help="also (or, without --report and --part, only) draw the check figures from the parts, into DIR "
                         "(default results/check_figures)")
    a = ap.parse_args()
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)        # other jobs share the machine
    except Exception:
        pass
    if a.report or (a.check_figures and not a.part):
        ok = report() if a.report else True
        if a.check_figures:
            try:
                figures(a.check_figures)
            except Exception as exc:              # figures never decide the verdict
                print(f"figures failed: {exc!r}")
        sys.exit(0 if ok else 1)
    t0 = time.time()
    {"activity": part_activity, "ut": part_ut, "ps": part_ps, "uc": part_uc, "tangent": part_tangent,
     "series": part_series, "a60": part_a60, "integrator": part_integrator}.get(
        a.part, lambda s: part_timing(s, a.n_sub))(a.spring)
    print(f"part {a.part} {a.spring}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
