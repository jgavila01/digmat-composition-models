"""Run visco/bc_integrator.py on the bench (the certified models x 20 training curves, or a subset) and score it
against the references in refs/.

usage: py -3.13 bench_run.py TAG [--models all|core|m1,m2] [--method sdirk2] [--atol_x 1e-5] [--atol_P 1e-3]
                             [--n_max 256] [--repeat N]
Defaults: BC_SETTINGS of the notebooks (cell A7.0). "core": the 36 hard (model, curve) pairs of bench.json.
Writes runs/TAG.npz (<model>__<curve>__P_total, __P_B, __P_C) and runs/TAG.json (settings, integrator md5, checkpoint
md5 per model, scores, substep statistics, timings).
Every curve is padded to the longest one (2038 points; the padding has dt = 0, so it does not flow), so each model
compiles once; the forward time per model is measured after compilation (one process, below-normal priority).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except ImportError:
    pass
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import numpy as np  # noqa: E402

import models_jax as MJ  # noqa: E402
import paths  # noqa: E402
import score as SC  # noqa: E402

M, MR, BCI = MJ.M, MJ.MR, MJ.BCI


def pairs_for(selection, bench):
    if selection == "all":
        return [(m, c) for m in MR.MODELS for c in bench["curve_order"]]
    if selection == "core":
        return [tuple(p) for p in bench["core"]]
    return [(m, c) for m in selection.split(",") for c in bench["curve_order"]]


def main():
    d = BCI.BCSettings()
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--models", default="all")
    ap.add_argument("--method", default=d.method)
    ap.add_argument("--atol_x", type=float, default=d.atol_x)
    ap.add_argument("--atol_P", type=float, default=d.atol_P)
    ap.add_argument("--n_max", type=int, default=d.n_max)
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()

    pairs = pairs_for(a.models, SC.bench())
    cfg = BCI.BCSettings(method=a.method, atol_x=a.atol_x, atol_P=a.atol_P, n_max=a.n_max)
    desc = cfg.describe()
    out = {"tag": a.tag, "created": time.strftime("%Y-%m-%d %H:%M"), "settings": desc,
           "settings_fields": cfg._asdict(), "integrator": paths.rel(BCI.__file__),
           "integrator_md5": paths.md5(BCI.__file__), "integrator_version": BCI.__version__,
           "jax": jax.__version__, "target": SC.TARGET, "models": {}}
    print(f"[{time.strftime('%H:%M:%S')}] {a.tag}: {out['integrator']} (md5 {out['integrator_md5']}) | {desc} | "
          f"{len(pairs)} (model, curve) pairs", flush=True)

    curves = {c["key"]: c for c in M.load_curves()}
    NP = max(len(c["t"]) for c in curves.values())
    arrays = {}
    for model_key in dict.fromkeys(m for m, _ in pairs):
        cks = [c for m, c in pairs if m == model_key]
        ref = SC.ref_info(model_key)            # checks that the reference belongs to this checkpoint
        model, params = MJ.build(model_key)
        sim = jax.jit(lambda lam, t, Z, params=params, model=model: MJ.simulate(model, params, lam, t, Z, cfg))
        t0 = time.time()
        c0 = curves[cks[0]]
        pad = lambda v, n: np.concatenate([v, np.full(NP - n, v[-1])])
        jax.block_until_ready(sim(pad(c0["lam"], len(c0["t"])), pad(c0["t"], len(c0["t"])), MJ.zhat(c0["material"])))
        t_compile = time.time() - t0
        rows = {}
        t_run = 0.0
        for ck in cks:
            c = curves[ck]
            n = len(c["t"])
            lam_p, t_p, Z = pad(c["lam"], n), pad(c["t"], n), MJ.zhat(c["material"])
            best = None
            for _ in range(a.repeat):
                t1 = time.time()
                r = jax.block_until_ready(sim(lam_p, t_p, Z))
                dtr = time.time() - t1
                best = dtr if best is None else min(best, dtr)
            t_run += best
            r = {k: np.asarray(v)[:n] for k, v in r.items()}
            P_eq = MJ.p_eq(model_key, c)
            P_tot = P_eq + r["P_B"] + r["P_C"]
            arrays[f"{model_key}__{ck}__P_total"] = P_tot
            arrays[f"{model_key}__{ck}__P_B"] = r["P_B"]
            arrays[f"{model_key}__{ck}__P_C"] = r["P_C"]
            sc = SC.score_curve(model_key, ck, P_tot, r["P_B"], r["P_C"])
            st = {}
            for br in (("B", "C") if model.use_C else ("B",)):
                st[br] = {k: int(np.sum(r[f"{k}_{br}"])) for k in ("n_acc", "n_rej", "n_forced", "n_eval")}
                st[br]["n_acc_max"] = int(np.max(r[f"n_acc_{br}"]))
                st[br]["n_att_max"] = int(np.max(r[f"n_acc_{br}"] + r[f"n_rej_{br}"]))
            rows[ck] = {"score": sc, "stats": st, "seconds": best, "n": n,
                        "xcheck": ref["curves"][ck].get("xcheck", "BDF"),
                        "ref_vs_xcheck_MPa": ref["curves"][ck]["radau_vs_bdf_maxabs_MPa"]["P_total"]}
        res = SC.score({model_key: {ck: arrays[f"{model_key}__{ck}__P_total"] for ck in cks}})
        summ = res[model_key]["summary"]
        evals = sum(v["stats"][b]["n_eval"] for v in rows.values() for b in v["stats"])
        forced = sum(v["stats"][b]["n_forced"] for v in rows.values() for b in v["stats"])
        att_max = max(v["stats"][b]["n_att_max"] for v in rows.values() for b in v["stats"])
        pts = sum(v["n"] for v in rows.values())
        out["models"][model_key] = {"ckpt": MR.MODELS[model_key]["ckpt"], "ckpt_md5": ref["ckpt_md5"],
                                    "ref_created": ref.get("created", ""), "ref_rtol": ref["rtol"],
                                    "ref_atol": ref["atol"], "curves": rows, "summary": summ,
                                    "compile_s": t_compile, "run_s": t_run, "evals_per_point": evals / pts,
                                    "forced": forced, "att_max": att_max}
        print(f"[{time.strftime('%H:%M:%S')}] {model_key:40s} pass {summ['n_pass']:2d}/{summ['n_curves']} worst "
              f"{summ['worst_max_dP_pct']:.4f}% ({summ['worst_curve']}) {summ['worst_max_dP_MPa']:.4f} MPa | "
              f"dNRMSE {summ['max_abs_dnrmse']:.1e} | xrev {summ['extra_rev_total']} | evals/pt "
              f"{evals / pts:6.1f} | forced {forced} | att_max {att_max} | run {t_run:6.2f} s | compile "
              f"{t_compile:5.1f} s", flush=True)
        for ck, v in rows.items():
            if not v["score"]["pass"]:
                s = v["score"]
                print(f"      FAIL {ck:22s} {s['max_dP_pct']:.3f}% {s['max_dP_MPa']:.4f} MPa dN {s['dnrmse']:+.1e} "
                      f"xrev {s['extra_rev']}", flush=True)
    os.makedirs(paths.RUNS, exist_ok=True)
    np.savez_compressed(os.path.join(paths.RUNS, a.tag + ".npz"), **arrays)
    with open(os.path.join(paths.RUNS, a.tag + ".json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    tot = sum(v["summary"]["n_pass"] for v in out["models"].values())
    ncur = sum(v["summary"]["n_curves"] for v in out["models"].values())
    print(f"[{time.strftime('%H:%M:%S')}] {a.tag}: TOTAL pass {tot}/{ncur} | run "
          f"{sum(v['run_s'] for v in out['models'].values()):.1f} s", flush=True)
    return 0 if tot == ncur else 1


if __name__ == "__main__":
    sys.exit(main())
