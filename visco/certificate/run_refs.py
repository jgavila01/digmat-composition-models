"""Reference solutions of one model on the 20 training curves: Radau (the reference) and BDF (cross-check).

usage: py -3.13 run_refs.py MODEL_KEY [--rtol 1e-12] [--atol 1e-14] [--curves KEY,KEY] [--tag TAG]
writes refs/<MODEL_KEY>.npz (arrays per curve) and refs/<MODEL_KEY>.json (summary; md5 of the checkpoint, of the
branch-A checkpoint (eq_ckpt_md5, since 27 Dec 2026; score.py checks both) and of the code); below-normal priority.
--curves without --tag overwrites the model's reference with a partial one.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_ref as M  # noqa: E402
import models  # noqa: E402
import ref_solve as R  # noqa: E402
import metrics  # noqa: E402
import paths  # noqa: E402

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except ImportError:
    pass

CODE = ("model_ref.py", "models.py", "ckpt_np.py", "ref_solve.py", "run_refs.py", "metrics.py")


def summarize_branch(res, br):
    rec = res["rec_" + br]
    d = res.get("diag_" + br)
    s = {"events": rec["events"], "active_time_s": {k: v for k, v in rec["active_time"].items() if k not in ("tau0", "tband")},
         "nfev": rec["nfev"], "nsteps": rec["nsteps"], "seconds": round(rec["seconds"], 2),
         "event_overflow": rec.get("event_overflow", 0)}
    if d is not None:
        if "x_chain" in d:
            s["x_chain_max"] = float(d["x_chain"].max())
            s["n_pts_xchain_clamped"] = int(np.sum(d["x_chain"] > M.XCHAIN_MAX))
        if "gamma_raw" in d:
            s["gamma_raw_max"] = float(d["gamma_raw"].max())
            s["n_pts_flowcap"] = int(np.sum(d["flowcap"] > 0))
            s["n_pts_floor"] = int(np.sum(d["floor_active"] > 0))
            s["n_pts_node_yclip"] = int(np.sum(d["node_yclip"] > 0))
        if "g_raw" in d:
            s["g_raw_min"], s["g_raw_max"] = float(d["g_raw"].min()), float(d["g_raw"].max())
            s["n_pts_taucap"] = int(np.sum(d["taucap"] > 0))
            s["n_pts_gclip"] = int(np.sum(d["gclip"] > 0))
        if "fd_arg" in d:
            s["fd_arg_max"] = float(d["fd_arg"].max())
        s["lam_e_min"], s["lam_e_max"] = float(d["lam_e"].min()), float(d["lam_e"].max())
        s["tanh_arg_absmax"] = float(np.abs(d["tanh_arg"]).max())
    s["x_min"], s["x_max"] = float(res["x_" + br].min()), float(res["x_" + br].max())
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--rtol", type=float, default=1e-12)
    ap.add_argument("--atol", type=float, default=1e-14)
    ap.add_argument("--curves", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    key = a.model
    os.makedirs(paths.REFS, exist_ok=True)
    stem = os.path.join(paths.REFS, key + (("__" + a.tag) if a.tag else ""))
    _, meta, mtime = models.load_params(key)
    arrays, summ = {}, {"model": key, "created": time.strftime("%Y-%m-%d %H:%M"),
                        "spec": {k: v for k, v in models.MODELS[key].items()},
                        "ckpt_md5": models.ckpt_md5(key), "ckpt_mtime": time.ctime(mtime),
                        "eq_ckpt": models.EQ_CKPT[models.MODELS[key]["family"]],
                        "eq_ckpt_md5": models.eq_ckpt_md5(key),
                        "code_md5": {f: paths.md5(os.path.join(HERE, f)) for f in CODE},
                        "rtol": a.rtol, "atol": a.atol, "curves": {}}
    T0 = time.time()
    curves = M.load_curves()
    if a.curves:
        want = set(a.curves.split(","))
        curves = [c for c in curves if c["key"] in want]
    for c in curves:
        row = {}
        t0 = time.time()
        rr = R.solve_model(key, c, "Radau", a.rtol, a.atol)
        row["seconds_radau"] = round(time.time() - t0, 2)
        t0 = time.time()
        try:
            rb = R.solve_model(key, c, "BDF", a.rtol, a.atol, want_diag=False)
            row["xcheck"] = "BDF"
        except RuntimeError as e:
            # 3 Nov: BDF can stop at a non-smooth point that Radau passes ("step size less than spacing"); the
            # cross-check of that curve is then Radau at rtol 1e-10, atol 1e-12 (the "__bdf" arrays hold it)
            rb = R.solve_model(key, c, "Radau", 1e-10, 1e-12, want_diag=False)
            row["xcheck"] = f"Radau 1e-10 (BDF failed: {str(e)[:80]})"
        row["seconds_bdf"] = round(time.time() - t0, 2)
        k = c["key"]
        for f in ("P_total", "P_eq", "P_B", "P_C", "x_B", "x_C"):
            arrays[f"{k}__{f}"] = rr[f]
        for f in ("P_total", "P_B", "P_C", "x_B", "x_C"):
            arrays[f"{k}__{f}__bdf"] = rb[f]
        for br in ("B", "C"):
            for f, v in rr.get("diag_" + br, {}).items():
                arrays[f"{k}__diag_{br}__{f}"] = v
        rng = float(np.ptp(c["P11"]))
        row["data_range"] = rng
        row["nrmse_ref"] = metrics.nrmse(rr["P_total"], c["P11"])
        row["nrmse_bdf"] = metrics.nrmse(rb["P_total"], c["P11"])
        row["radau_vs_bdf_maxabs_MPa"] = {f: float(np.max(np.abs(rr[f] - rb[f]))) for f in ("P_total", "P_B", "P_C")}
        row["radau_vs_bdf_x_maxabs"] = {f: float(np.max(np.abs(rr[f] - rb[f]))) for f in ("x_B", "x_C")}
        row["load_reversals_ref"] = metrics.load_reversals(rr["P_total"], c["iE"])
        row["load_reversals_data"] = metrics.load_reversals(c["P11"], c["iE"])
        row["excess_tv_load_ref"] = metrics.excess_tv(rr["P_total"], c["iE"])
        row["B"] = summarize_branch(rr, "B")
        row["C"] = summarize_branch(rr, "C")
        summ["curves"][k] = row
        print(f"[{time.strftime('%H:%M:%S')}] {key} {k:22s} NRMSE {row['nrmse_ref']:.5f} | Radau-BDF "
              f"{row['radau_vs_bdf_maxabs_MPa']['P_total']:.1e} MPa | rev {row['load_reversals_ref']} | "
              f"{row['seconds_radau']:.1f}+{row['seconds_bdf']:.1f}s | evB {row['B']['events']} evC {row['C']['events']}"
              + ("" if row["xcheck"] == "BDF" else f" | xcheck {row['xcheck']}"),
              flush=True)
    summ["minutes"] = round((time.time() - T0) / 60, 2)
    np.savez_compressed(stem + ".npz", **arrays)
    with open(stem + ".json", "w") as f:
        json.dump(summ, f, indent=1, default=float)
    print(f"done {key} in {summ['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
