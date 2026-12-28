"""Multi-seed leave-material-out study of Figure 5 (A-series, P-only): one fold per call, or every fold in parallel.

The published study (notebook LMO_Aseries_Ponly_fair_5fold_ready.ipynb, next to this file) trains each of five
hyperelastic models (NODE, neo-Hookean, Fung-Demiray, Arruda-Boyce, Arruda-Boyce with the chain-stretch barrier) on
four of the five A-series materials and tests it on the fifth (A30, A50, A70, A85, A95). It uses one seed per fold,

    fold seed = 777 + 100 * (model index) + (material index),

which sets the 15 % validation split and, for the NODE, the initial weights (the closed-form models start from fixed
values). This script repeats every fold with the seed index k = 0, 1, 2, ...:

    fold seed = 777 + 1000 * k + 100 * (model index) + (material index),

so k = 0 is the published study. Nothing else changes, because the script runs the notebook's own code, read from
the notebook file at run time: the cell "CELL 2 - Controls, model functions, and training helpers" (epochs, learning
rates, models, losses), the cell "HOTFIX - JAX-safe NODE prediction" and the function definitions of the cell
"CELL 3 - Run P-only 5-fold LMO for all models" (_train_one_model_fold: split, training, checkpoint chosen on the
validation NRMSE every 250 epochs, held-out metrics). The dataset is built as in the notebook's first cell, and the
script stops if its compositions differ from P = 100, 91.7, 81.9, 74.7, 63.8. The only setting changed is the base
seed PONLY_SEED = 777 + 1000 * k.

Output, one JSON file per fold:

    Saved_Aseries/LMO_5fold_Ponly_fair_Aseries/multiseed/k{k}/{model}__{material}.json

with the notebook's summary row (held-out NRMSE, RMSE, MAE, R2, best epoch, ...), the validation history, the
held-out predictions (stretch, measured and predicted P11) and the selected parameters. The notebook's own fold files
(result.pkl and CSVs) are written to a temporary folder and deleted, so the published results are never touched.
lmo_multiseed_aggregate.py summarizes the JSON files.

Usage (from any folder):

    python lmo_multiseed.py --model NODE_Ponly --material "A30 Black" --k 0     one fold
    python lmo_multiseed.py --all --workers 8 --seeds 5                         every fold not done yet, k = 0..4

Other options: --force recomputes folds that already have a result file; --out DIR writes the result files to DIR
instead of multiseed/ (for tests). With --all every fold runs in its own process, at most --workers at a time, the
NODE folds first (about 4-5 min each; the closed-form folds take seconds); on Windows the processes run at
below-normal priority. A fold that fails is retried once. Progress: multiseed/pool_log.txt; the log of each fold:
multiseed/logs/; at the end multiseed/POOL_FINISHED.json lists the folds done and failed.

Models: NODE_Ponly, NeoHookean_Ponly, Fung_Ponly, ArrudaBoyce_Ponly, ArrudaBoyce_Ponly_barrier.
Materials: "A30 Black", "A50 Black", "A70 Black", "A85 Grey", "A95 Grey".
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
NOTEBOOK = CODE_DIR / "LMO_Aseries_Ponly_fair_5fold_ready.ipynb"
STUDY_DIR = CODE_DIR / "Saved_Aseries" / "LMO_5fold_Ponly_fair_Aseries"
OUT_DIR = STUDY_DIR / "multiseed"

SEED_STEP = 1000
MODELS = ["NODE_Ponly", "NeoHookean_Ponly", "Fung_Ponly", "ArrudaBoyce_Ponly", "ArrudaBoyce_Ponly_barrier"]
MATERIALS = ["A30 Black", "A50 Black", "A70 Black", "A85 Grey", "A95 Grey"]
COMPOSITION_P = {"A30 Black": 100.0, "A50 Black": 91.7, "A70 Black": 81.9, "A85 Grey": 74.7, "A95 Grey": 63.8}

# Notebook cells used, found by these markers (unique in the notebook).
CELL_CONTROLS = "Controls, model functions, and training helpers"
CELL_HOTFIX = "HOTFIX — JAX-safe NODE prediction"
CELL_FOLD = "def _train_one_model_fold("
FOLD_DEFS_END = "# Execute full P-only"   # the fold cell is used up to the comment block before this line


def result_path(model, material, k, out_dir=OUT_DIR):
    return Path(out_dir) / f"k{k}" / f"{model}__{material.replace(' ', '_')}.json"


def notebook_code():
    """The three code blocks of the notebook that define the study (controls, hotfix, fold function)."""
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]

    def one(marker):
        found = [c for c in cells if marker in c]
        if len(found) != 1:
            raise RuntimeError(f"{NOTEBOOK.name}: {len(found)} cells contain {marker!r} (expected 1)")
        return found[0]

    lines = one(CELL_FOLD).splitlines()
    end = next(i for i, line in enumerate(lines) if line.startswith(FOLD_DEFS_END))
    while end > 0 and lines[end - 1].startswith("# ---"):
        end -= 1
    return [one(CELL_CONTROLS), one(CELL_HOTFIX), "\n".join(lines[:end])]


def load_dataset():
    """A-series dataset exactly as in the notebook's first cell."""
    import numpy as np
    import pandas as pd

    candidates = [CODE_DIR / "UC_EQ_ALL_AgVe_MULTI.csv", CODE_DIR.parent / "DataConverted" / "UC_EQ_ALL_AgVe_MULTI.csv"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError("UC_EQ_ALL_AgVe_MULTI.csv not found in: " + ", ".join(map(str, candidates)))
    df_raw = pd.read_csv(path)
    if "lam" not in df_raw.columns:
        df_raw = df_raw.rename(columns={"F11": "lam"})
    df_raw = df_raw.copy()
    df_raw["Material"] = df_raw["Material"].astype(str).str.strip()
    for col in ["lam", "P11", "P"]:
        df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")
    df = df_raw[
        df_raw["Material"].isin(MATERIALS)
        & np.isfinite(df_raw["lam"])
        & np.isfinite(df_raw["P11"])
        & np.isfinite(df_raw["P"])
        & (df_raw["lam"] > 0.0)
    ].copy().reset_index(drop=True)

    p_by_material = df.groupby("Material")["P"].agg(["min", "max"])
    for material, p in COMPOSITION_P.items():
        lo, hi = p_by_material.loc[material, "min"], p_by_material.loc[material, "max"]
        if abs(lo - p) > 1e-9 or abs(hi - p) > 1e-9:
            raise ValueError(f"{path.name}: {material} has P in [{lo}, {hi}], expected {p}")
    return df


def _plain(x):
    """Numpy/JAX/pandas objects -> JSON-ready Python objects (floats keep every digit)."""
    import numpy as np
    import pandas as pd

    if isinstance(x, dict):
        return {str(key): _plain(val) for key, val in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(val) for val in x]
    if isinstance(x, pd.DataFrame):
        return {str(col): _plain(x[col].tolist()) for col in x.columns}
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if hasattr(x, "shape") and hasattr(x, "dtype"):
        return _plain(np.asarray(x).tolist())
    return x


def run_fold(model, material, k, out_dir=OUT_DIR):
    """Train one fold with seed index k through the notebook's code and write its JSON result file."""
    if model not in MODELS or material not in MATERIALS:
        raise ValueError(f"unknown model or material: {model!r}, {material!r}")
    code = notebook_code()

    import jax
    jax.config.update("jax_enable_x64", True)
    import numpy as np
    import optax
    import pandas as pd

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="lmo_multiseed_") as tmp:
        ns = {"__name__": "lmo_notebook", "display": lambda *args, **kwargs: None}
        exec("import sys, json, time, pickle, shutil\nfrom pathlib import Path\nimport numpy as np\n"
             "import pandas as pd\nimport jax\nimport jax.numpy as jnp\nfrom jax import random as jrandom\n"
             "import optax\n", ns)
        ns["PONLY_ROOT"] = Path(tmp)
        ns["MATERIAL_ORDER"] = list(MATERIALS)
        ns["df_data"] = load_dataset()
        for block in code:
            exec(block, ns)
        if list(ns["MODEL_ORDER"]) != MODELS:
            raise RuntimeError(f"notebook MODEL_ORDER {ns['MODEL_ORDER']} differs from {MODELS}")
        published_seed = int(ns["PONLY_SEED"])
        ns["PONLY_ROOT"] = Path(tmp)
        ns["FORCE_RECOMPUTE_PONLY"] = True
        ns["PONLY_SEED"] = published_seed + SEED_STEP * k
        offset = 100 * MODELS.index(model) + MATERIALS.index(material)
        result = ns["_train_one_model_fold"](model, material)

    pred = result["pred_test"]
    record = {
        "study": "A-series P-only leave-material-out study (Figure 5), several seeds",
        "model": model,
        "heldout_material": material,
        "k": int(k),
        "fold_seed": published_seed + SEED_STEP * k + offset,
        "published_fold_seed": published_seed + offset,
        "summary_row": _plain(result["summary_row"]),
        "config": _plain(result["config"]),
        "history": _plain(result["history"]),
        "pred_test": _plain(pred[["lambda", "P11_measured", "P11_predicted"]]),
        "best_params": _plain(result["best_params"]),
        "notebook": NOTEBOOK.name,
        "notebook_code_sha256": hashlib.sha256("\n".join(code).encode("utf-8")).hexdigest(),
        "versions": {"python": platform.python_version(), "jax": jax.__version__, "optax": optax.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "wall_time_sec": time.time() - t0,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path = result_path(model, material, k, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    os.replace(tmp_path, path)
    s = record["summary_row"]
    print(f"k={k} {model} | held-out {material}: NRMSE={s['NRMSE']!r} best_epoch={s['best_epoch']} -> {path}")
    return record


def run_all(workers, seeds, force, out_dir=OUT_DIR):
    """Every (model, material, k < seeds) fold in its own process, at most `workers` at a time, NODE first."""
    out_dir = Path(out_dir)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    finished_marker = out_dir / "POOL_FINISHED.json"
    finished_marker.unlink(missing_ok=True)
    jobs = [(m, h, k) for m in MODELS[:1] for k in range(seeds) for h in MATERIALS]
    jobs += [(m, h, k) for k in range(seeds) for m in MODELS[1:] for h in MATERIALS]
    queue = [(job, 1) for job in jobs if force or not result_path(*job, out_dir).exists()]
    n_todo = len(queue)
    flags = 0x00004000 | 0x08000000 if os.name == "nt" else 0   # BELOW_NORMAL_PRIORITY_CLASS | CREATE_NO_WINDOW
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    pool_log = out_dir / "pool_log.txt"

    def log(msg):
        with open(pool_log, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")

    log(f"start: {n_todo} of {len(jobs)} folds to run, {workers} workers")
    running, done, failed = {}, [], []
    t0 = time.time()
    while queue or running:
        while queue and len(running) < workers:
            (model, material, k), attempt = queue.pop(0)
            log_path = out_dir / "logs" / f"k{k}_{model}__{material.replace(' ', '_')}.log"
            cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--model", model, "--material", material,
                   "--k", str(k), "--force", "--out", str(out_dir)]
            fh = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, creationflags=flags)
            running[proc] = ((model, material, k), attempt, fh, time.time())
            log(f"started k={k} {model} {material} (attempt {attempt})")
        time.sleep(2.0)
        for proc in [p for p in running if p.poll() is not None]:
            job, attempt, fh, t_start = running.pop(proc)
            fh.close()
            ok = proc.returncode == 0 and result_path(*job, out_dir).exists()
            log(f"{'done' if ok else 'FAILED'} k={job[2]} {job[0]} {job[1]} rc={proc.returncode} "
                f"{time.time() - t_start:.0f} s ({len(done) + ok}/{n_todo})")
            if ok:
                done.append(job)
            elif attempt == 1:
                queue.append((job, 2))
            else:
                failed.append(job)
    summary = {"folds_total": len(jobs), "folds_run": len(done), "failed": [list(j) for j in failed],
               "wall_time_sec": time.time() - t0, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    finished_marker.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"finished: {len(done)} done, {len(failed)} failed")
    return 0 if not failed else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--material", choices=MATERIALS)
    ap.add_argument("--k", type=int, help="seed index: fold seed = published fold seed + 1000 k")
    ap.add_argument("--all", action="store_true", help="run every fold not done yet")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=5, help="with --all: k = 0 .. seeds - 1")
    ap.add_argument("--force", action="store_true", help="recompute folds that have a result file")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="folder of the result files")
    args = ap.parse_args()
    if args.all:
        sys.exit(run_all(args.workers, args.seeds, args.force, args.out))
    if args.model is None or args.material is None or args.k is None:
        ap.error("give --model, --material and --k, or --all")
    if result_path(args.model, args.material, args.k, args.out).exists() and not args.force:
        print("result exists (use --force to recompute):", result_path(args.model, args.material, args.k, args.out))
        return
    run_fold(args.model, args.material, args.k, args.out)


if __name__ == "__main__":
    main()
