"""Multi-mode calibration test (FT-M), 25 Nov 2026: training of one material on one set of curves, then the final
evaluation. Design and rules (recorded before running): loading_scenarios/README.md, "Multi-mode calibration test
(FT-M)". Test only: checkpoints, data, project modules and the FT code (../ft, ../ft_inspect, ../rule3) are only read
and imported unchanged; every output goes to the folder of this script (or --out-dir).

Model and settings: FT's (../ft/ft_model.py, ../ft/ft_train.py): the paper's AB model at one material with full
  flexibility (free (mu, N) of A, B, C and every weight and bias of the B and C flow networks, 2504 parameters), JAX
  float64 SDIRK2 simulator (N_SUB 4, N_NEWTON 6, zone x4 within 0.1 of the turning point), Adam (optax) with global-norm
  clip 1, learning rate 1e-3 (networks) / 1e-2 (log spring scalars), cosine decay to 1 % over the steps, full batch,
  start at the paper's parameters, best = lowest training objective J, rollback to the best state with half-size
  updates on a non-finite step (ft_train.train, line by line); 3000 steps (FT: 1500).
Variants (training curves): FT-C   compression 0.5 / 0.1 / 0.01 / 0.001 /s (the control at the same budget)
                            FT-CP  FT-C + plane strain 0.01 and 0.001 /s (tension held out)
                            FT-CT  FT-C + tension 0 / 45 / 90 deg at 0.01 /s, three curves (plane strain held out)
                            FT-CPT all nine (the ceiling; nothing held out)
Objective: FT's standard one on every training curve (ft_train.weights(r, "std")): loading NRMSE^2 (kept loading rows,
  over the curve's loading range) + unloading NRMSE^2 (kept unloading rows with data stress >= 0, over their own range;
  used when there are more than 4), loading and unloading 1/2-1/2, summed over the training curves.
Simulator: compression and tension in ft_model's "uniaxial" mode, plane strain in its "plane_strain" mode, records and
  signs as in FT's identity check (refit_definitive.uc_record / held_record). One padded batch per group, UC
  (compression), T (tension), PS (plane strain); J = J_UC + J_T + J_PS. J_UC is ft_model.make_loss on the FT compression
  batch, so FT-C runs FT's objective function exactly (same jitted function, same arrays). The lam_v bound of
  ls_models is not applied in JAX: the visited ln lam_v1 of B and C is recorded per group every 50 steps and at the
  best parameters (tension reached 0.604 at the paper's parameters; ls_models runs tension with the bound off).
Evaluation (best parameters):
  (1) as FT: ft_model.inject into ls_models.Model, ls_models.simulate (Radau) on the nine curves (bound on in
      compression and plane strain, off in tension), predict_newdata.metrics + the definitive test's extras
      (ft_train.evaluate, unchanged);
  (2) the unloading extended beyond the data down to stretch 1 at the same rate (the rule-3 fix as implemented in
      ../ft_inspect/inspect_common.run_curve, unchanged, called with the trained model): zero-force strain error
      d_eps0 = (eps0_model - eps0_data) / eps_peak, where the model's zero force is found (data / extension /
      censored), model stress left at the data's zero-force strain (% of the data peak), and the unloading NRMSE over
      every kept unloading row with data stress >= 0 (like for like; the predict_newdata metric counts only rows with
      model stress >= 0);
  (3) flow monotonicity in tau of B and C over the visited rows (data rows and extension): ../ft_inspect/analyze.py
      3a pooled over the nine curves (d gdot/d tau < 0 at visited rows; 60 equal-count ev bins x 3 I1v x 600 tau
      points), 3a' per curve, and the 3a segment test on each curve's own rows;
  (4) JAX vs Radau on the training curves at the best parameters (ft_train.consistency for the three groups);
  (5) JAX vs Radau objective at the paper's parameters, per training curve.

Run:  py -3.13 -B ft_multi_train.py --mat A95 --variant CPT [--steps 3000] [--out-dir DIR]
Writes ft_multi_<mat>_<variant>.json and ft_multi_<mat>_<variant>.progress.txt (one line every 50 steps, then the
evaluation and end lines; this process is its only writer; ft_multi_run.py mirrors it into run.log).
"""
from __future__ import annotations

import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))            # definitive/ft_multi
DEF = os.path.dirname(HERE)                                  # definitive
FTDIR = os.path.join(DEF, "ft")
INSPDIR = os.path.join(DEF, "ft_inspect")
for _p in (INSPDIR, FTDIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import ft_model as FM  # noqa: E402  (jax x64; puts loading_scenarios and definitive on sys.path)
import ft_train as FT  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

import inspect_common as IC  # noqa: E402  (rule-3 extension and the recording Radau simulator)
import ls_models as LM  # noqa: E402
import refit_definitive as RD  # noqa: E402

SHORT = FT.SHORT                                             # A30 -> "A30 Black", ...
STEPS = 3000
UC_TAGS = tuple(("UC", r) for r in RD.UC_RATES)
PS_TAGS = (("plane_strain", 0.01, None), ("plane_strain", 0.001, None))
T_TAGS = (("tension", 0.01, 0), ("tension", 0.01, 45), ("tension", 0.01, 90))
VARIANTS = {"C": UC_TAGS, "CP": UC_TAGS + PS_TAGS, "CT": UC_TAGS + T_TAGS, "CPT": UC_TAGS + PS_TAGS + T_TAGS}
GROUPS = (("UC", "uniaxial"), ("T", "uniaxial"), ("PS", "plane_strain"))     # batch order; J = J_UC + J_T + J_PS
ALL_TAGS = tuple(RD.eval_tags())                             # the nine curves, ft_train.evaluate order
MONO_TOL = 1e-9                                              # analyze.py 3a: a segment is non-monotone above this


# ---- curves ----------------------------------------------------------------------------------------------------------
def key_of(tag):
    """The curve key of ft_train.evaluate ('UC|0.5', 'plane_strain|0.01|None', 'tension|0.01|0')."""
    return "|".join(map(str, tag))


def group_of(tag):
    return "UC" if tag[0] == "UC" else ("PS" if tag[0] == "plane_strain" else "T")


def ic_curve(tag):
    """The curve tuple of inspect_common (mode, rate, orientation)."""
    return (tag[0], tag[1], tag[2] if len(tag) > 2 else None)


def record(mat, tag):
    """refit_definitive's record of one curve (compression: uc_record, no toe shift, as ft_train.records)."""
    return RD.uc_record(mat, tag[1], False) if tag[0] == "UC" else RD.held_record(mat, *tag)


def batches(mat, code, n_sub=FM.N_SUB):
    """{group: dict(batch, recs, tags, mode)} for the training curves of variant `code`, groups in GROUPS order; each
    curve exactly as ft_train.training_batch builds a compression curve (FT's standard weights)."""
    out = {}
    for grp, mode in GROUPS:
        tags = [t for t in VARIANTS[code] if group_of(t) == grp]
        if not tags:
            continue
        recs = [record(mat, t) for t in tags]
        curves = []
        for r in recs:
            if r["sim_mode"] != mode:
                raise ValueError(f"{r['kind']} record in mode {r['sim_mode']}, expected {mode}")
            wL, wU = FT.weights(r, "std")
            curves.append(dict(lam1=r["lam1"], t=r["t"], s=r["s"], sgn=r["sgn"], wL=wL, wU=wU, ip=r["ip"]))
        out[grp] = dict(batch=FM.Batch(curves, mode, n_sub), recs=recs, tags=tags, mode=mode)
    return out


def curve_order(B):
    """Training curves in the order of the per-curve objective terms (groups UC, T, PS)."""
    return [key_of(t) for g in B for t in B[g]["tags"]]


def make_objective(B, n_newton=FM.N_NEWTON):
    """loss(params) -> (J, (J_L per curve, J_U per curve)), curves in curve_order(B). Compression only: FT's objective
    function itself (ft_model.make_loss on the compression batch)."""
    arrays = {g: b["batch"].arrays() for g, b in B.items()}
    lu = FM.make_loss(n_newton)                       # uniaxial batch, sum of w (sgn P11 lam1 - s)^2 per curve
    au = arrays["UC"]
    if list(B) == ["UC"]:
        return lambda p: lu(p, au)
    fp = FM.make_batch_sim("plane_strain", n_newton, False) if "PS" in B else None

    def loss(p):
        J, (JL, JU) = lu(p, au)
        JLs, JUs = [JL], [JU]
        if "T" in B:
            Jt, (JLt, JUt) = lu(p, arrays["T"])
            J = J + Jt
            JLs.append(JLt)
            JUs.append(JUt)
        if fp is not None:
            a = arrays["PS"]
            sp, _, _, _ = fp(p, a)
            r2 = (sp - a["s"]) ** 2
            JLp = jnp.sum(a["wL"] * r2, axis=1)
            JUp = jnp.sum(a["wU"] * r2, axis=1)
            J = J + jnp.sum(JLp + JUp)
            JLs.append(JLp)
            JUs.append(JUp)
        return J, (jnp.concatenate(JLs), jnp.concatenate(JUs))

    return loss


def make_lnlamv(B, n_newton=FM.N_NEWTON):
    """f(params) -> {group: [min, max] of ln lam_v1 of B, then of C, over the data rows of the group's curves}
    (forward JAX simulation; a separate jitted function, the training computation is not touched)."""
    fw = {g: (jax.jit(FM.make_batch_sim(b["mode"], n_newton, False)), b["batch"].arrays(), list(b["batch"].nrows))
          for g, b in B.items()}

    def f(p):
        out = {}
        for g, (sim, a, nr) in fw.items():
            _, _, xr, _ = sim(p, a)
            xr = np.asarray(xr)
            v = np.concatenate([xr[j, :n] for j, n in enumerate(nr)], axis=0)
            out[g] = [float(v[:, 0].min()), float(v[:, 0].max()), float(v[:, 1].min()), float(v[:, 1].max())]
        return out

    return f


# ---- training (ft_train.train with the multi-mode objective) ----------------------------------------------------------
def train(mat, code, steps, out_dir, tag, n_sub=FM.N_SUB, n_newton=FM.N_NEWTON, lr_net=FT.LR_NET,
          lr_scalar=FT.LR_SCALAR, final_frac=FT.LR_FINAL_FRAC, clip=FT.CLIP, log_every=FT.LOG_EVERY, stop_after=None):
    """ft_train.train line by line, on the curves of variant `code`. stop_after (test hook): stop after that step; the
    learning-rate schedule still spans `steps`."""
    prog = os.path.join(out_dir, f"{tag}.progress.txt")
    B = batches(mat, code, n_sub)
    order = curve_order(B)
    loss = make_objective(B, n_newton)
    vg = jax.jit(jax.value_and_grad(loss, has_aux=True))
    params = jax.tree_util.tree_map(jnp.asarray, FM.init_params(mat))
    opt, sn, ss = FT.make_optimizer(params, steps, lr_net, lr_scalar, final_frac, clip)
    state = opt.init(params)
    lnlamv = make_lnlamv(B, n_newton)

    @jax.jit
    def update(p, s, g, scale):
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, jax.tree_util.tree_map(lambda x: scale * x, u)), s

    gidx = {}
    k = 0
    for g, b in B.items():
        gidx[g] = list(range(k, k + len(b["tags"])))
        k += len(b["tags"])
    hist = dict(step=[], J=[], JL=[], JU=[], gnorm=[], lr_net=[], lr_scalar=[], t=[], scale=[], Jc_L=[], Jc_U=[])
    lnv = []
    best_J, best_p, best_s, best_step, skipped, scale = math.inf, None, None, -1, 0, 1.0
    n_upd, best_n = 0, 0               # updates applied so far (= the optimizer's schedule count), at the best step
    t0 = time.perf_counter()
    J0 = None
    FT._append(prog, f"{time.strftime('%H:%M:%S')} {tag}: start; {steps} steps" +
               (f" (stop after step {stop_after})" if stop_after is not None else "") +
               f"; curves {', '.join(order)}; n_sub {n_sub}, n_newton {n_newton}, zone x{FM.ZONE_FACTOR} within "
               f"{FM.ZONE_EPS}; lr net {lr_net:g}, scalars {lr_scalar:g}, cosine to {final_frac:g}; clip {clip:g}")
    step = 0
    for step in range(steps + 1):
        (J, (JL, JU)), g = vg(params)
        Jf = float(J)
        ok = math.isfinite(Jf) and FT._finite_tree(g)
        gn = float(optax.global_norm(g)) if ok else float("nan")
        if J0 is None:
            J0 = Jf
        hist["step"].append(step)
        hist["J"].append(Jf)
        hist["JL"].append(float(jnp.sum(JL)))
        hist["JU"].append(float(jnp.sum(JU)))
        hist["gnorm"].append(gn)
        hist["lr_net"].append(float(sn(n_upd)))
        hist["lr_scalar"].append(float(ss(n_upd)))
        hist["scale"].append(scale)
        hist["t"].append(time.perf_counter() - t0)
        JLn, JUn = np.asarray(JL), np.asarray(JU)
        hist["Jc_L"].append(JLn.tolist())
        hist["Jc_U"].append(JUn.tolist())
        if ok and Jf < best_J:
            best_J, best_p, best_s, best_step, best_n = Jf, FT._np_tree(params), FT._np_tree(state), step, n_upd
        last = step == steps or (stop_after is not None and step >= stop_after)
        if step % log_every == 0 or last or not ok:
            lv = lnlamv(params)
            lnv.append(dict(step=step, **lv))
            el = time.perf_counter() - t0
            grp = " ".join(f"{gg} {float(np.sum(JLn[ii] + JUn[ii])):.6f}" for gg, ii in gidx.items())
            line = (f"{time.strftime('%H:%M:%S')} {tag}: step {step}/{steps} J {Jf:.6f} (L {hist['JL'][-1]:.6f} "
                    f"U {hist['JU'][-1]:.6f}; {grp}) best {best_J:.6f} @ {best_step}; |g| {gn:.2e}; "
                    f"lr {hist['lr_net'][-1]:.1e}; ln lam_v1 " +
                    " ".join(f"{gg} [{min(v[0], v[2]):.3f}, {max(v[1], v[3]):.3f}]" for gg, v in lv.items()) +
                    f"; rollbacks {skipped}; {el / 60:.1f} min")
            FT._append(prog, line)
        if last:
            break
        if ok:
            params, state = update(params, state, g, scale)
            n_upd += 1
        else:
            # non-finite objective or gradient: back to the best parameters and optimizer state, half-size updates
            skipped += 1
            scale *= 0.5
            if best_p is None:
                raise FloatingPointError("non-finite objective or gradient at the paper's parameters")
            params = jax.tree_util.tree_map(jnp.asarray, best_p)
            state = jax.tree_util.tree_map(jnp.asarray, best_s)
            n_upd = best_n
            FT._append(prog, f"{time.strftime('%H:%M:%S')} {tag}: step {step}: non-finite objective or gradient; "
                             f"rolled back to step {best_step}; update scale now {scale:g}")
    train_s = time.perf_counter() - t0
    lv_best = lnlamv(jax.tree_util.tree_map(jnp.asarray, best_p))
    return dict(best_params=best_p, best_J=best_J, best_step=best_step, J0=J0, skipped=skipped, history=hist,
                lnlamv_sampled=lnv, lnlamv_best=lv_best, train_s=train_s, n_eval=len(hist["J"]), last_step=step,
                B=B, order=order)


def lnlamv_summary(samples, best):
    """Visited ln lam_v1 (B and C) per group: range over the sampled steps and at the best parameters; whether it
    leaves the ls_models bound [ln 0.2, ln 1.5] (applied by the Radau evaluation in compression and plane strain)."""
    out = {}
    for g in best:
        lo = min(min(s[g][0], s[g][2]) for s in samples)
        hi = max(max(s[g][1], s[g][3]) for s in samples)
        b = best[g]
        out[g] = dict(sampled_min=lo, sampled_max=hi, best_B=[b[0], b[1]], best_C=[b[2], b[3]],
                      outside_ls_bound_sampled=bool(lo < FM.X_LO or hi > FM.X_HI),
                      outside_ls_bound_best=bool(min(b[0], b[2]) < FM.X_LO or max(b[1], b[3]) > FM.X_HI),
                      ls_bound_applied_in_radau=g != "T")
    return out


# ---- evaluation ------------------------------------------------------------------------------------------------------
def objective_terms(B, sig_by_key):
    """Per-curve objective terms [(key, J_L, J_U)] of the training curves from model stress paths on the data rows."""
    out = []
    for b in B.values():
        for tag, r in zip(b["tags"], b["recs"]):
            s = np.asarray(sig_by_key[key_of(tag)], float)
            wL, wU = FT.weights(r, "std")
            out.append((key_of(tag), float(np.sum(wL * (s - r["s"]) ** 2)), float(np.sum(wU * (s - r["s"]) ** 2))))
    return out


def init_check(mat, B, J0, JL0, JU0):
    """JAX objective at the paper's parameters (step 0: J0 and the per-curve terms) against the same terms computed on
    the Radau paths of ft_train.evaluate at the paper's parameters."""
    _, cur = FT.evaluate(mat, FM.init_params(mat), "paper")
    terms = objective_terms(B, {k: v["sigma_model"] for k, v in cur.items()})
    Jr = float(sum(a + b for _, a, b in terms))
    per = []
    for i, (k, a, b) in enumerate(terms):
        jj = float(JL0[i] + JU0[i])
        per.append(dict(key=k, J_jax=jj, J_radau=a + b, rel=abs(jj - (a + b)) / (a + b) if a + b > 0 else float("nan")))
    return dict(J_jax=J0, J_radau=Jr, rel=abs(J0 - Jr) / Jr, per_curve=per)


def consistency(params, B, curves, n_newton=FM.N_NEWTON):
    """JAX (training integrator, with the Newton residual) vs Radau (ft_train.evaluate's paths) at the given parameters
    on the training curves (ft_train.consistency for the groups UC, T, PS)."""
    p = jax.tree_util.tree_map(jnp.asarray, params)
    out = dict(per_curve=[], J_jax=0.0, J_radau=0.0)
    for g, b in B.items():
        f = jax.jit(FM.make_batch_sim(b["mode"], n_newton, True))
        sig, _, xr, res = f(p, b["batch"].arrays())
        sig, xr, res = np.asarray(sig), np.asarray(xr), np.asarray(res)
        for j, (tag, r) in enumerate(zip(b["tags"], b["recs"])):
            n = r["lam1"].size
            s_rad = np.asarray(curves[key_of(tag)]["sigma_model"])
            wL, wU = FT.weights(r, "std")
            sj = sig[j, :n]
            Jj = float(np.sum((wL + wU) * (sj - r["s"]) ** 2))
            Jr = float(np.sum((wL + wU) * (s_rad - r["s"]) ** 2))
            out["J_jax"] += Jj
            out["J_radau"] += Jr
            out["per_curve"].append(dict(key=key_of(tag), group=g,
                                         max_dsig_over_rngL=float(np.max(np.abs(sj - s_rad)) / r["rngL"]),
                                         J_jax=Jj, J_radau=Jr, newton_res=float(res[j]),
                                         lnlamv1_B=[float(xr[j, :n, 0].min()), float(xr[j, :n, 0].max())],
                                         lnlamv1_C=[float(xr[j, :n, 1].min()), float(xr[j, :n, 1].max())]))
    return out


def run_extended(mat, model, curve):
    """inspect_common.run_curve (unchanged) on `model`: its model lookup is pointed at the given model for the call."""
    saved = IC.get_model
    IC.get_model = lambda m, v: model
    try:
        return IC.run_curve(mat, "given", curve, keep_paths=True)
    finally:
        IC.get_model = saved


def ev_of(I1v):
    """analyze.py: the network's viscous-stretch input as a strain, sqrt((I1v - 3) / 3)."""
    return np.sqrt(np.maximum(np.asarray(I1v, float) - 3.0, 0.0) / 3.0)


def dgdot_dtau(branch, tf, I1):
    """analyze.py: central difference of gdot in tau at the visited rows (h = 1e-4 max(tau, 1e-3))."""
    h = 1e-4 * np.maximum(tf, 1e-3)
    gp, _ = IC.gdot_grid(branch, tf + h, I1)
    gm, _ = IC.gdot_grid(branch, np.maximum(tf - h, 0.0), I1)
    return gp - gm


def segment_test(branch, tf, I1):
    """analyze.py 3a: along tau in [0, tau_max(ev bin)] at fixed I1v (60 equal-count ev bins x 3 I1v values x 600 tau
    points); a segment is non-monotone if gdot drops below its running maximum by more than 1e-9 of its maximum.
    Returns (n_seg, n_bad, worst relative drop, (ev, tau, tau_max) of the worst)."""
    e = ev_of(I1)
    qs = np.unique(np.quantile(e, np.linspace(0, 1, 61)))
    worst = (0.0, None)
    n_seg, n_bad = 0, 0
    for a, b in zip(qs[:-1], qs[1:]):
        sel = (e >= a) & (e <= b)
        if not sel.any():
            continue
        tmax = float(tf[sel].max())
        if tmax <= 0:
            continue
        taus = np.linspace(0.0, tmax, 600)
        for I1v in (3.0 + 3.0 * a * a, 3.0 + 3.0 * (0.5 * (a + b)) ** 2, 3.0 + 3.0 * b * b):
            g, _ = IC.gdot_grid(branch, taus, np.full(taus.size, I1v))
            drop = np.maximum.accumulate(g) - g
            rel = float(drop.max() / max(g.max(), 1e-300))
            n_seg += 1
            if rel > MONO_TOL:
                n_bad += 1
            if rel > worst[0]:
                k = int(np.argmax(drop))
                worst = (rel, (float(np.sqrt((I1v - 3) / 3)), float(taus[k]), tmax))
    return n_seg, n_bad, worst[0], (list(worst[1]) if worst[1] else None)


def mono_pooled(branch, tf, I1, gd, gr):
    """analyze.py 3a for one branch over the pooled visited rows of the nine curves."""
    n_seg, n_bad, wr, w = segment_test(branch, tf, I1)
    return dict(neg_pt=int(np.sum(dgdot_dtau(branch, tf, I1) < 0)), n_pts=int(tf.size), min_gdot=float(gd.min()),
                clip_lo=float(np.mean(gr <= LM.G_MIN)), clip_hi=float(np.mean(gr >= LM.G_MAX)), n_seg=n_seg,
                n_bad=n_bad, worst_rel=wr, worst=w, monotone=n_bad == 0 and int(np.sum(dgdot_dtau(branch, tf, I1) < 0))
                == 0)


def mono_curve(branch, x, br):
    """analyze.py 3a' for one branch on one curve (rows with d gdot/d tau < 0; the largest drop of gdot below its
    running maximum over tau in [0, tau_row] at the row's I1v, 400 points, overall and on rows where the branch flows
    at >= 10 % of the imposed rate), plus the 3a segment test on this curve's own rows."""
    p = x["path"]
    tf, I1 = p[f"tf_{br}"], p[f"I1v_{br}"]
    neg = np.flatnonzero(dgdot_dtau(branch, tf, I1) < 0)
    rel = np.abs(p[f"rate1_{br}"]) / (x["rate"] / p["lam1"])
    drops = []
    for j in neg:
        taus = np.linspace(0.0, tf[j], 400)
        g, _ = IC.gdot_grid(branch, taus, np.full(taus.size, I1[j]))
        cm = np.maximum.accumulate(g)
        drops.append((cm[-1] - g[-1]) / cm[-1] if cm[-1] > 0 else 0.0)
    drops = np.asarray(drops, float)
    fl = rel[neg] >= 0.1 if neg.size else np.zeros(0, bool)
    n_seg, n_bad, wr, w = segment_test(branch, tf, I1)
    return dict(n_rows=int(tf.size), neg_rows=int(neg.size),
                tau_neg=[float(tf[neg].min()), float(tf[neg].max())] if neg.size else None,
                drop_max=float(drops.max()) if neg.size else 0.0, neg_rows_flowing=int(fl.sum()),
                drop_max_flowing=float(drops[fl].max()) if fl.any() else 0.0, n_seg=n_seg, n_bad=n_bad,
                worst_rel=wr, worst=w)


EXT_KEYS = ("n0", "ip", "n_ext", "step", "eps_end", "peak", "eps_pk", "eps0_data", "eps0_model", "eps0_model_raw",
            "where", "j_cross", "d_eps0", "d_eps0_pct", "s_left", "s_left_pct", "eps0_model_definitive",
            "s_last_data_row_pct", "s_stretch1_pct", "nrmse_load", "nrmse_unload", "n_unload_used", "n_unload_rows",
            "n_unload_data_pos", "nrmse_unload_all", "unl_metric_rows", "sigma_end_model", "bound_hits", "rngL")


def evaluate_all(mat, params, variant, B, J0, JL0, JU0, n_newton=FM.N_NEWTON):
    t0 = time.perf_counter()
    evals, curves = FT.evaluate(mat, params, variant)                  # (1) FT's evaluation, unchanged
    model = FM.inject(LM.Model(mat), params)
    ext, paths, mono_c, errors = {}, {}, {}, []
    pool = {br: dict(tf=[], I1=[], gd=[], gr=[]) for br in "BC"}
    dmax = dict(nrmse_load=0.0, nrmse_unload=0.0, sigma_end_model=0.0)
    for tag in ALL_TAGS:
        k = key_of(tag)
        try:
            x = run_extended(mat, model, ic_curve(tag))                  # (2) extended unloading (Radau)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{k}: {type(e).__name__}: {e}")
            continue
        ext[k] = {kk: x[kk] for kk in EXT_KEYS}
        ext[k]["label"] = x["curve"]
        e = next((ev for ev in evals if ev["tag"] == list(map(str, tag)) and ev["ok"]), None)
        if e is not None:                                               # data rows vs the FT evaluation
            for kk in dmax:
                a_, b_ = e[kk], x[kk]
                if np.isfinite(a_) != np.isfinite(b_):
                    dmax[kk] = float("inf")
                elif np.isfinite(a_):
                    dmax[kk] = max(dmax[kk], abs(a_ - b_))
        p = x["path"]
        paths[k] = dict(n0=x["n0"], ip=x["ip"], eps=p["eps"], t=p["t"], s_model=p["s_model"], sA=p["sA"],
                        sB=p["sB"], sC=p["sC"], lnlamv1_B=p["xB"][:, 0], lnlamv1_C=p["xC"][:, 0])
        mono_c[k] = {br: mono_curve(getattr(model, br), x, br) for br in "BC"}         # (3) per curve
        for br in "BC":
            pool[br]["tf"].append(p[f"tf_{br}"])
            pool[br]["I1"].append(p[f"I1v_{br}"])
            pool[br]["gd"].append(p[f"gdot_{br}"])
            pool[br]["gr"].append(p[f"gr_{br}"])
    mono_p = {}
    for br in "BC":
        if pool[br]["tf"]:
            cat = {kk: np.concatenate(v) for kk, v in pool[br].items()}
            mono_p[br] = mono_pooled(getattr(model, br), cat["tf"], cat["I1"], cat["gd"], cat["gr"])   # (3) pooled
    cons = consistency(params, B, curves, n_newton)                                    # (4)
    init = init_check(mat, B, J0, JL0, JU0)                                            # (5)
    return dict(evals=evals, curves=curves, extended=ext, extended_paths=paths, extended_errors=errors,
                extended_vs_eval_maxdiff=dmax, monotonicity=dict(pooled=mono_p, per_curve=mono_c),
                consistency=cons, init_check=init, eval_s=time.perf_counter() - t0)


# ---- output ----------------------------------------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not serializable: {type(o).__name__}")


def peak_memory_mb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        v = getattr(mi, "peak_wset", None)
        return float(v) / 2 ** 20 if v is not None else float("nan")
    except Exception:  # noqa: BLE001
        return float("nan")


def settings_of(args, steps):
    return dict(steps=steps, n_sub=args.n_sub, n_newton=args.n_newton, lr_net=FT.LR_NET, lr_scalar=FT.LR_SCALAR,
                lr_schedule=f"cosine to {FT.LR_FINAL_FRAC:g} x initial", clip_global_norm=FT.CLIP,
                optimizer="optax adam (b1 0.9, b2 0.999, eps 1e-8), ft_train.make_optimizer",
                start="paper (ls_models.Model)", objective="std: per training curve loading NRMSE^2 + unloading "
                "NRMSE^2 (ft_train.weights(r, 'std')), summed over the training curves",
                batches="one padded batch per group: UC (uniaxial), T (uniaxial), PS (plane_strain); J = J_UC + J_T + "
                "J_PS; J_UC = ft_model.make_loss", lam_v_bound="not applied in JAX; Radau evaluation on in "
                "compression and plane strain, off in tension", ls_bound_ln=[FM.X_LO, FM.X_HI],
                integrator="ft_model SDIRK2, n_sub substeps per data interval, zone_factor x n_sub on the unloading "
                "intervals within zone_eps of the turning point, fixed-iteration Newton, implicit-function gradients",
                zone_eps=FM.ZONE_EPS, zone_factor=FM.ZONE_FACTOR, stop_after=args.stop_after,
                jax=jax.__version__, optax=optax.__version__, xla_flags=os.environ.get("XLA_FLAGS", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True, choices=sorted(SHORT))
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--n-sub", type=int, default=FM.N_SUB)
    ap.add_argument("--n-newton", type=int, default=FM.N_NEWTON)
    ap.add_argument("--stop-after", type=int, default=None, help="test hook: stop after this step (the learning-rate "
                    "schedule still spans --steps)")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    mat, code = SHORT[args.mat], args.variant
    tag = f"ft_multi_{args.mat}_{code}"
    variant = f"FT-{code}"
    prog = os.path.join(args.out_dir, f"{tag}.progress.txt")
    t_all = time.perf_counter()
    try:
        tr = train(mat, code, args.steps, args.out_dir, tag, args.n_sub, args.n_newton, stop_after=args.stop_after)
        h = tr["history"]
        p0 = FM.init_params(mat)
        res = dict(material=mat, variant=variant, code=code, objective="std",
                   train_curves=tr["order"], held_out=[key_of(t) for t in ALL_TAGS if key_of(t) not in tr["order"]],
                   curve_order=tr["order"], settings=settings_of(args, args.steps),
                   J_init=tr["J0"], J_best=tr["best_J"], best_step=tr["best_step"], last_step=tr["last_step"],
                   skipped_steps=tr["skipped"], train_s=tr["train_s"], n_objective_evals=tr["n_eval"],
                   s_per_step=tr["train_s"] / max(tr["n_eval"], 1),
                   params_init_physical=FM.physical(p0), params_best=FM.params_to_json(tr["best_params"]),
                   lnlamv=lnlamv_summary(tr["lnlamv_sampled"], tr["lnlamv_best"]),
                   lnlamv_sampled=tr["lnlamv_sampled"], history=h)
        FT._append(prog, f"{time.strftime('%H:%M:%S')} {tag}: training done, J {tr['J0']:.6f} -> {tr['best_J']:.6f} "
                         f"(step {tr['best_step']}), {tr['train_s'] / 60:.1f} min; evaluating (Radau)")
        if not args.no_eval:
            ev = evaluate_all(mat, tr["best_params"], variant, tr["B"], tr["J0"], h["Jc_L"][0], h["Jc_U"][0],
                              args.n_newton)
            res.update(ev)
            c, ic = ev["consistency"], ev["init_check"]
            mp = ev["monotonicity"]["pooled"]
            FT._append(prog, f"{time.strftime('%H:%M:%S')} {tag}: evaluation done ({ev['eval_s'] / 60:.1f} min); JAX "
                             f"vs Radau on the training curves: max |d sigma| / range "
                             f"{max(x['max_dsig_over_rngL'] for x in c['per_curve']):.1e}, J {c['J_jax']:.6f} vs "
                             f"{c['J_radau']:.6f}; at the paper's parameters J {ic['J_jax']:.6f} vs {ic['J_radau']:.6f} "
                             f"(rel {ic['rel']:.1e}); bound hits {sum(e.get('bound_hits', 0) for e in ev['evals'])}; "
                             f"failed curves {sum(not e['ok'] for e in ev['evals'])}; extended "
                             f"{len(ev['extended'])}/9; flow non-monotone segments B {mp.get('B', {}).get('n_bad')}, "
                             f"C {mp.get('C', {}).get('n_bad')}")
        res["peak_working_set_MB"] = peak_memory_mb()
        res["wall_s"] = time.perf_counter() - t_all
        with open(os.path.join(args.out_dir, f"{tag}.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, default=_json_default)
        FT._append(prog, f"{time.strftime('%H:%M:%S')} {tag}: done ({res['wall_s'] / 60:.1f} min; peak working set "
                         f"{res['peak_working_set_MB']:.0f} MB)")
    except Exception as e:  # noqa: BLE001
        FT._append(prog, f"{time.strftime('%H:%M:%S')} {tag}: ERROR {type(e).__name__}: {e}")
        FT._append(prog, traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
