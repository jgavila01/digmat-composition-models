"""Certificate of visco/bc_integrator.py: every step, in order (README.md).

  1. references  run_refs.py MODEL for every model of models.py, --jobs processes at once (NODE models, the slowest,
                 first), then summarize_refs.py: refs/<model>.npz|.json|.log, refs/summary.txt, refs/clips.txt
  2. unit tests  test_bc_integrator.py: runs/unit_tests.json, results/unit_tests.csv
  3. bench       bench_run.py cert, the notebooks' settings on every curve of every model: runs/cert.npz|.json
  4. summary     results/certificate.csv, one row per (model, curve)

usage: py -3.13 cert.py [--skip-refs] [--skip-tests] [--jobs 14]
Exit code 0 when every step ran, every unit test passed and every curve is on target.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import models  # noqa: E402
import paths  # noqa: E402

PY = sys.executable
COLUMNS = ["model", "curve", "n_points", "data_range_MPa", "max_dP_MPa", "max_dP_pct", "max_dP_B_MPa", "max_dP_C_MPa",
           "nrmse_ref", "dnrmse", "extra_rev", "max_attempts", "forced_steps", "xcheck", "ref_vs_xcheck_MPa", "pass",
           "tol_max_dP_pct", "tol_abs_dnrmse", "tol_extra_rev", "date", "ckpt_md5"]


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def references(jobs):
    os.makedirs(paths.REFS, exist_ok=True)
    order = sorted(models.MODELS, key=lambda k: "NODE" not in k)

    def one(key):
        with open(paths.REFS / f"{key}.log", "w") as log:
            return key, subprocess.run([PY, "run_refs.py", key], cwd=HERE, stdout=log, stderr=subprocess.STDOUT).returncode

    t0 = time.time()
    with ThreadPoolExecutor(jobs) as ex:
        rc = dict(ex.map(one, order))
    bad = [k for k, v in rc.items() if v != 0]
    stamp(f"references: {len(rc) - len(bad)}/{len(rc)} models in {(time.time() - t0) / 60:.1f} min"
          + (f"; FAILED (see refs/<model>.log): {bad}" if bad else ""))
    subprocess.run([PY, "summarize_refs.py"], cwd=HERE, check=True)
    return not bad


def _g(v):
    return f"{v:.6g}" if isinstance(v, float) else v


def write_csv(run, path):
    T = run["target"]
    n_pass = sum(m["summary"]["n_pass"] for m in run["models"].values())
    n = sum(m["summary"]["n_curves"] for m in run["models"].values())
    with open(path, "w", newline="") as f:
        f.write(f"# Certificate of {run['integrator']} (md5 {run['integrator_md5']}, version "
                f"{run['integrator_version']}), {run['created']}: {n_pass}/{n} curves on target\n"
                f"# Integrator settings: {run['settings']} (jax {run['jax']})\n"
                f"# Reference: scipy Radau rtol 1e-12 atol 1e-14 per data step (ref_solve.py); xcheck = BDF at the same "
                f"tolerances, or Radau rtol 1e-10 where BDF stops\n"
                f"# Pass: max_dP_pct <= {T['max_dP_pct']} and |dnrmse| <= {T['abs_dnrmse']} and extra_rev <= "
                f"{T['extra_rev']} (max_dP_pct: max |P - P_ref| in % of the curve's data range)\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for model, m in run["models"].items():
            for ck, r in m["curves"].items():
                s, st = r["score"], r["stats"]
                w.writerow([_g(x) for x in (
                    model, ck, r["n"], s["data_range"], s["max_dP_MPa"], s["max_dP_pct"], s.get("max_dP_B_MPa", ""),
                    s.get("max_dP_C_MPa", ""), s["nrmse_ref"], s["dnrmse"], s["extra_rev"],
                    max(b["n_att_max"] for b in st.values()), sum(b["n_forced"] for b in st.values()),
                    "BDF" if r["xcheck"] == "BDF" else "Radau rtol 1e-10", r["ref_vs_xcheck_MPa"], s["pass"],
                    T["max_dP_pct"], T["abs_dnrmse"], T["extra_rev"], run["created"], m["ckpt_md5"])])
    return n_pass, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-refs", action="store_true", help="use the references already in refs/")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--jobs", type=int, default=min(len(models.MODELS), 16, os.cpu_count() or 1))
    a = ap.parse_args()
    T0 = time.time()
    ok = True
    if not a.skip_refs:
        stamp(f"1/4 references of {len(models.MODELS)} models, {a.jobs} processes")
        ok &= references(a.jobs)
    if not a.skip_tests:
        stamp("2/4 unit tests")
        ok &= subprocess.run([PY, "test_bc_integrator.py"], cwd=HERE).returncode == 0
    stamp("3/4 bench")
    t_bench = time.time()
    ok &= subprocess.run([PY, "bench_run.py", "cert", "--models", "all"], cwd=HERE).returncode == 0
    out = paths.RUNS / "cert.json"
    if not out.exists() or out.stat().st_mtime < t_bench:
        stamp("bench_run.py wrote no runs/cert.json: no certificate")
        return 1
    with open(out) as f:
        run = json.load(f)
    os.makedirs(paths.RESULTS, exist_ok=True)
    n_pass, n = write_csv(run, paths.RESULTS / "certificate.csv")
    stamp(f"4/4 results/certificate.csv: {n_pass}/{n} curves on target | total {(time.time() - T0) / 60:.1f} min")
    return 0 if ok and n_pass == n else 1


if __name__ == "__main__":
    sys.exit(main())
