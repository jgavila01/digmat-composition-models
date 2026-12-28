"""Full-flexibility refit (FT), 25 Nov 2026: training of one material and one objective, then the final evaluation.
Design (recorded before running): loading_scenarios/README.md, "Full-flexibility refit (FT)". Test only: checkpoints,
data and project modules are only read; every output goes to the folder of this script (or --out-dir).

Model: the paper's AB model at one material (ft_model.py): free (mu, N) of A, B, C (log-parametrized) and every
  weight and bias of the B and C flow networks (composition folded into the first bias), from the paper's values.
Data: our uniaxial compression training curves at 0.5, 0.1, 0.01, 0.001 /s (refit_definitive.uc_record, no toe
  shift); plane strain and tension held out.
Objectives (J = sum over the four curves; loading and unloading weighted 1/2-1/2):
  std  loading NRMSE^2 (kept loading rows, the curve's loading range) + unloading NRMSE^2
  win  windowed loading of refit_definitive.py (true strain 0.02 | 0.1 | 0.4, each window's NRMSE^2 over its own data
       range, each window 1/3; rows below 0.02 excluded) + unloading NRMSE^2 (= the W5U objective of the definitive
       test)
  unloading rows: kept unloading rows with data stress >= 0, NRMSE over their own data range (refit_definitive.py),
  used when there are more than 4.
Optimizer: Adam (optax), the same for both objectives: global-norm clip 1.0 (as the paper's training), learning rate
  1e-3 for the network weights and 1e-2 for the log spring scalars, cosine decay to 1 % over the steps; 1500 steps
  (1501 objective evaluations, the last one at the final parameters); the best parameters (lowest J) are kept. A step
  with a non-finite objective or gradient rolls back to the best parameters and optimizer state and halves the size
  of every later update (never triggered in the tests).
Final evaluation (best parameters): numpy port injected into ls_models.Model (ft_model.inject), ls_models.simulate
  (Radau) on the 4 compression curves (full path), plane strain 0.01 and 0.001 /s, tension 0/45/90 deg (lam_v bound
  off), predict_newdata.metrics + the definitive test's extras (eval_task); JAX vs Radau consistency on the
  training curves.

Run:  py -3.13 -B ft_train.py --mat A95 --obj win [--steps 1500] [--out-dir DIR]
Writes ft_<mat>_<obj>.json and ft_<mat>_<obj>.progress.txt (one line every 50 steps, then the evaluation and end
lines; this process is its only writer). ft_run.py copies these lines into run.log (single writer: concurrent appends
from several processes to one file are not atomic on Windows).
"""
from __future__ import annotations

import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import ft_model as FM  # noqa: E402  (sets jax x64 and the project paths)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

import ls_models as LM  # noqa: E402
import ls_newdata as ND  # noqa: E402
import predict_newdata as PN  # noqa: E402
import refit_definitive as RD  # noqa: E402

SHORT = {"A30": "A30 Black", "A70": "A70 Black", "A95": "A95 Grey"}
OBJECTIVES = ("std", "win")
STEPS = 1500
LR_NET, LR_SCALAR, LR_FINAL_FRAC = 1e-3, 1e-2, 0.01
CLIP = 1.0
LOG_EVERY = 50
_FAULT_STEP = None        # test hook only: treat this step as non-finite (exercises the rollback); None in real runs


# ---- data and weights ---------------------------------------------------------------------------------------------------
def weights(r, obj):
    """Row weights of one compression record (refit_definitive.uc_record) so that sum w (s_model - s)^2 is the curve's
    term of the objective: wL (loading), wU (unloading)."""
    n = r["lam1"].size
    wL, wU = np.zeros(n), np.zeros(n)
    if obj == "std":
        wL[r["iL"]] = 1.0 / (r["rngL"] ** 2 * r["iL"].size)
    elif obj == "win":
        nw = len(r["wins"])
        for idx, rng in r["wins"]:
            wL[idx] = 1.0 / (rng ** 2 * idx.size * nw)
    else:
        raise ValueError(obj)
    if r["iU"].size > 4:
        wU[r["iU"]] = 1.0 / (r["rngU"] ** 2 * r["iU"].size)
    return wL, wU


def records(mat):
    return [RD.uc_record(mat, rate, False) for rate in RD.UC_RATES]


def training_batch(mat, obj, n_sub=FM.N_SUB):
    recs = records(mat)
    curves = []
    for r in recs:
        wL, wU = weights(r, obj)
        curves.append(dict(lam1=r["lam1"], t=r["t"], s=r["s"], sgn=r["sgn"], wL=wL, wU=wU, ip=r["ip"]))
    return FM.Batch(curves, "uniaxial", n_sub), recs


# ---- optimizer -------------------------------------------------------------------------------------------------------
def labels_of(params):
    return {"A": {"lmu": "s", "lN": "s"},
            "BC": {"lmu": "s", "lN": "s", "Ws": ["n"] * len(params["BC"]["Ws"]), "bs": ["n"] * len(params["BC"]["bs"])}}


def make_optimizer(params, steps, lr_net=LR_NET, lr_scalar=LR_SCALAR, final_frac=LR_FINAL_FRAC, clip=CLIP):
    sn = optax.cosine_decay_schedule(lr_net, max(steps, 1), alpha=final_frac)
    ss = optax.cosine_decay_schedule(lr_scalar, max(steps, 1), alpha=final_frac)
    opt = optax.chain(optax.clip_by_global_norm(clip),
                      optax.multi_transform({"n": optax.adam(sn), "s": optax.adam(ss)}, labels_of(params)))
    return opt, sn, ss


def _finite_tree(t):
    return bool(all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(t)))


def _np_tree(t):
    return jax.tree_util.tree_map(lambda x: np.array(x, copy=True), t)


# ---- logging ---------------------------------------------------------------------------------------------------------
def _append(path, line):
    for _ in range(5):
        try:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            return
        except OSError:
            time.sleep(0.2)


# ---- training --------------------------------------------------------------------------------------------------------
def train(mat, obj, steps, out_dir, tag, n_sub=FM.N_SUB, n_newton=FM.N_NEWTON, lr_net=LR_NET, lr_scalar=LR_SCALAR,
          final_frac=LR_FINAL_FRAC, clip=CLIP, log_every=LOG_EVERY):
    prog = os.path.join(out_dir, f"{tag}.progress.txt")
    b, recs = training_batch(mat, obj, n_sub)
    a = b.arrays()
    loss = FM.make_loss(n_newton)
    vg = jax.jit(jax.value_and_grad(lambda p: loss(p, a), has_aux=True))
    params = jax.tree_util.tree_map(jnp.asarray, FM.init_params(mat))
    opt, sn, ss = make_optimizer(params, steps, lr_net, lr_scalar, final_frac, clip)
    state = opt.init(params)

    @jax.jit
    def update(p, s, g, scale):
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, jax.tree_util.tree_map(lambda x: scale * x, u)), s

    hist = dict(step=[], J=[], JL=[], JU=[], gnorm=[], lr_net=[], lr_scalar=[], t=[], scale=[])
    best_J, best_p, best_s, best_step, skipped, scale = math.inf, None, None, -1, 0, 1.0
    n_upd, best_n = 0, 0               # updates applied so far (= the optimizer's schedule count), at the best step
    t0 = time.perf_counter()
    J0 = None
    _append(prog, f"{time.strftime('%H:%M:%S')} {tag}: start; {steps} steps; n_sub {n_sub}, n_newton {n_newton}, "
                  f"zone x{FM.ZONE_FACTOR} within {FM.ZONE_EPS}; lr net {lr_net:g}, scalars {lr_scalar:g}, cosine to "
                  f"{final_frac:g}; clip {clip:g}")
    for step in range(steps + 1):
        (J, (JL, JU)), g = vg(params)
        Jf = float(J)
        ok = math.isfinite(Jf) and _finite_tree(g) and step != _FAULT_STEP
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
        if ok and Jf < best_J:
            best_J, best_p, best_s, best_step, best_n = Jf, _np_tree(params), _np_tree(state), step, n_upd
        if step % log_every == 0 or step == steps or not ok:
            el = time.perf_counter() - t0
            line = (f"{time.strftime('%H:%M:%S')} {tag}: step {step}/{steps} J {Jf:.6f} (L {hist['JL'][-1]:.6f} "
                    f"U {hist['JU'][-1]:.6f}) best {best_J:.6f} @ {best_step}; |g| {gn:.2e}; lr {hist['lr_net'][-1]:.1e}; "
                    f"rollbacks {skipped}; {el / 60:.1f} min")
            _append(prog, line)
        if step == steps:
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
            _append(prog, f"{time.strftime('%H:%M:%S')} {tag}: step {step}: non-finite objective or gradient; rolled "
                          f"back to step {best_step}; update scale now {scale:g}")
    train_s = time.perf_counter() - t0
    return dict(best_params=best_p, best_J=best_J, best_step=best_step, J0=J0, skipped=skipped, history=hist,
                train_s=train_s, batch=b, recs=recs)


# ---- evaluation (ls_models, Radau) -----------------------------------------------------------------------------------
def run_radau(model, r):
    saved = (LM.X_LO, LM.X_HI)
    try:
        LM.X_LO, LM.X_HI = r["bound"]
        out = LM.simulate(model, r["lam1"], r["t"], r["sim_mode"])
    finally:
        LM.X_LO, LM.X_HI = saved
    return r["sgn"] * out["P_total"] * r["lam1"], out


def evaluate(mat, params, variant):
    """refit_definitive.eval_task with the FT parameters injected into ls_models.Model (original code paths)."""
    model = FM.inject(LM.Model(mat), params)
    evals, curves = [], {}
    for tag in RD.eval_tags():
        if tag[0] == "UC":
            r = RD.uc_record(mat, tag[1], False)
            d = ND.training_uc(mat, tag[1])
        else:
            r = RD.held_record(mat, tag[0], tag[1], tag[2])
            d = r["block"]
        t0 = time.perf_counter()
        key = "|".join(map(str, tag))
        try:
            s_mod, out = run_radau(model, r)
        except Exception as e:  # noqa: BLE001
            evals.append(dict(material=mat, variant=variant, tag=list(map(str, tag)), ok=False,
                              error=f"{type(e).__name__}: {e}"))
            continue
        met = PN.metrics(d, {"sigma": s_mod, "P11": out["P_total"]})
        peak = float(r["s"][r["ip"]])
        e0m, e0d = RD.lift_off(r["eps"], s_mod, r["ip"], peak), RD.lift_off(r["eps"], r["s"], r["ip"], peak)
        epk = float(r["eps"][r["ip"]])
        met.update(material=mat, variant=variant, tag=list(map(str, tag)), ok=True, run_s=time.perf_counter() - t0,
                   eps0_model=e0m, eps0_data=e0d,
                   d_eps0=(e0m - e0d) / epk if np.isfinite(e0m + e0d) else float("nan"),
                   r005=RD.ratio_at(r["eps"], s_mod, r["s"], r["iL"], 0.05),
                   r010=RD.ratio_at(r["eps"], s_mod, r["s"], r["iL"], 0.1), bound_hits=int(out["bound_hits"]),
                   lamv1_B_min=float(np.min(out["lamv1_B"])), lamv1_B_max=float(np.max(out["lamv1_B"])),
                   lamv1_C_min=float(np.min(out["lamv1_C"])), lamv1_C_max=float(np.max(out["lamv1_C"])))
        evals.append(met)
        curves[key] = dict(eps=np.asarray(r["eps"]).tolist(), sigma_data=np.asarray(r["s"]).tolist(),
                           sigma_model=np.asarray(s_mod).tolist())
    return evals, curves


def consistency(params, b, recs, obj, n_newton, curves):
    """JAX (training integrator) vs Radau at the given parameters on the four training curves."""
    f = jax.jit(FM.make_batch_sim("uniaxial", n_newton, True))
    sig, _, xr, res = f(jax.tree_util.tree_map(jnp.asarray, params), b.arrays())
    sig, xr = np.asarray(sig), np.asarray(xr)
    out = dict(per_curve=[], J_jax=0.0, J_radau=0.0)
    for j, r in enumerate(recs):
        n = r["lam1"].size
        key = "|".join(map(str, ("UC", r["rate"])))
        s_rad = np.asarray(curves[key]["sigma_model"])
        wL, wU = weights(r, obj)
        sj = sig[j, :n]
        Jj = float(np.sum((wL + wU) * (sj - r["s"]) ** 2))
        Jr = float(np.sum((wL + wU) * (s_rad - r["s"]) ** 2))
        out["J_jax"] += Jj
        out["J_radau"] += Jr
        out["per_curve"].append(dict(rate=r["rate"], max_dsig_over_rngL=float(np.max(np.abs(sj - s_rad)) / r["rngL"]),
                                     J_jax=Jj, J_radau=Jr, newton_res=float(res[j]),
                                     lnlamv1_min=float(xr[j, :n].min()), lnlamv1_max=float(xr[j, :n].max())))
    return out


# ---- main ------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True, choices=sorted(SHORT))
    ap.add_argument("--obj", required=True, choices=OBJECTIVES)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--n-sub", type=int, default=FM.N_SUB)
    ap.add_argument("--n-newton", type=int, default=FM.N_NEWTON)
    ap.add_argument("--lr-net", type=float, default=LR_NET)
    ap.add_argument("--lr-scalar", type=float, default=LR_SCALAR)
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    mat, obj = SHORT[args.mat], args.obj
    tag = f"ft_{args.mat}_{obj}"
    variant = f"FT-{obj}"
    runlog = os.path.join(args.out_dir, f"{tag}.progress.txt")      # this process's own log (ft_run.py mirrors it)
    t_all = time.perf_counter()
    try:
        tr = train(mat, obj, args.steps, args.out_dir, tag, args.n_sub, args.n_newton, args.lr_net, args.lr_scalar)
        p0 = FM.init_params(mat)
        res = dict(material=mat, objective=obj, variant=variant,
                   settings=dict(steps=args.steps, n_sub=args.n_sub, n_newton=args.n_newton, lr_net=args.lr_net,
                                 lr_scalar=args.lr_scalar, lr_schedule=f"cosine to {LR_FINAL_FRAC:g} x initial",
                                 clip_global_norm=CLIP, optimizer="optax adam (b1 0.9, b2 0.999, eps 1e-8)",
                                 start="paper (ls_models.Model)", integrator="SDIRK2, n_sub equal substeps per data "
                                 "interval (zone_factor x n_sub on the unloading intervals within zone_eps of the "
                                 "turning point), fixed-iteration Newton, implicit-function gradients (ft_model.py)",
                                 zone_eps=FM.ZONE_EPS, zone_factor=FM.ZONE_FACTOR,
                                 jax=jax.__version__, optax=optax.__version__),
                   J_init=tr["J0"], J_best=tr["best_J"], best_step=tr["best_step"], skipped_steps=tr["skipped"],
                   train_s=tr["train_s"], s_per_step=tr["train_s"] / max(args.steps + 1, 1),
                   params_init_physical=FM.physical(p0), params_best=FM.params_to_json(tr["best_params"]),
                   history=tr["history"])
        _append(runlog, f"{time.strftime('%H:%M:%S')} {tag}: training done, J {tr['J0']:.6f} -> {tr['best_J']:.6f} "
                        f"(step {tr['best_step']}), {tr['train_s'] / 60:.1f} min; evaluating (Radau)")
        if not args.no_eval:
            t0 = time.perf_counter()
            evals, curves = evaluate(mat, tr["best_params"], variant)
            res["evals"], res["curves"] = evals, curves
            res["consistency"] = consistency(tr["best_params"], tr["batch"], tr["recs"], obj, args.n_newton, curves)
            res["eval_s"] = time.perf_counter() - t0
            c = res["consistency"]
            _append(runlog, f"{time.strftime('%H:%M:%S')} {tag}: evaluation done ({res['eval_s'] / 60:.1f} min); "
                            f"JAX vs Radau on the training curves: max |d sigma| / range "
                            f"{max(x['max_dsig_over_rngL'] for x in c['per_curve']):.1e}, J {c['J_jax']:.6f} vs "
                            f"{c['J_radau']:.6f}; bound hits {sum(e.get('bound_hits', 0) for e in evals)}; "
                            f"failed curves {sum(not e['ok'] for e in evals)}")
        res["wall_s"] = time.perf_counter() - t_all
        with open(os.path.join(args.out_dir, f"{tag}.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh)
        _append(runlog, f"{time.strftime('%H:%M:%S')} {tag}: done ({res['wall_s'] / 60:.1f} min)")
    except Exception as e:  # noqa: BLE001
        _append(runlog, f"{time.strftime('%H:%M:%S')} {tag}: ERROR {type(e).__name__}: {e}")
        _append(runlog, traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
