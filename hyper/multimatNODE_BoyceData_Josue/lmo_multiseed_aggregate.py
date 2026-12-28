"""Summary of the multi-seed leave-material-out study of Figure 5 (fold files written by lmo_multiseed.py).

Reads multiseed/k{k}/{model}__{material}.json and writes three tables next to the published one-seed tables in
Saved_Aseries/LMO_5fold_Ponly_fair_Aseries/ (those are not changed):

  PONLY_LOAO_metrics_multiseed_all_folds.csv           one row per fold (model, held-out material, seed index k)
  PONLY_LOAO_metrics_by_material_model_multiseed.csv   per model x held-out material: mean, SD, min and max over the
                                                       seeds of NRMSE, RMSE, MAE and R2; the NRMSE of each seed; the
                                                       published NRMSE and the check that k = 0 reproduces it
  PONLY_LOAO_overall_by_model_multiseed.csv            per model: for each seed the mean NRMSE over the five held-out
                                                       materials (NRMSE_k0, ...), then the mean, SD, min and max of
                                                       that mean over the seeds

SD is the sample standard deviation over the seeds (ddof = 1). k = 0 reproduces the published fold when every metric
of its summary row (all columns but the wall time) equals the published table bit for bit (k0_identical) and
k0_max_abs_diff is the largest difference. The script stops if a model x material has fewer seeds than the others.

With --figure it then redraws Figure 5, panels A-B and C (paper_figures/Fig05_AB_heldout_nrmse and
Fig05_C_heldout_curves, .png and .pdf, and the copies in the study's figures/ folder) by running, outside Jupyter, the
notebook's cell "FIG.0" and its figure cells paper_figure("Fig05_AB_heldout_nrmse") and
paper_figure("Fig05_C_heldout_curves"), in this order (the second uses the colors and axis style of the first, as in
the notebook); the A-B cell uses the multi-seed tables when they exist.

Usage (from any folder): python lmo_multiseed_aggregate.py [--figure]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lmo_multiseed import CODE_DIR, MATERIALS, MODELS, NOTEBOOK, OUT_DIR, STUDY_DIR

PUBLISHED_CSV = STUDY_DIR / "PONLY_LOAO_metrics_by_material_model.csv"
ALL_FOLDS_CSV = STUDY_DIR / "PONLY_LOAO_metrics_multiseed_all_folds.csv"
BY_MATERIAL_CSV = STUDY_DIR / "PONLY_LOAO_metrics_by_material_model_multiseed.csv"
BY_MODEL_CSV = STUDY_DIR / "PONLY_LOAO_overall_by_model_multiseed.csv"
METRICS = ["NRMSE", "RMSE", "MAE", "R2"]


def read_folds(out_dir=OUT_DIR):
    rows = []
    for path in sorted(Path(out_dir).glob("k*/*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        rows.append({**rec["summary_row"], "k": rec["k"], "fold_seed": rec["fold_seed"]})
    if not rows:
        raise FileNotFoundError(f"no fold files in {out_dir}")
    df = pd.DataFrame(rows)
    df["Model"] = pd.Categorical(df["Model"], MODELS, ordered=True)
    df["Material"] = pd.Categorical(df["Material"], MATERIALS, ordered=True)
    return df.sort_values(["Model", "Material", "k"]).reset_index(drop=True)


def k0_check(folds):
    """Compare every k = 0 fold with the published table, column by column (wall time excluded)."""
    pub = pd.read_csv(PUBLISHED_CSV).set_index(["Model", "Material"])
    cols = [c for c in pub.columns if c not in ("ModelLabel", "wall_time_sec")]
    out = []
    for _, row in folds[folds["k"] == 0].iterrows():
        ref = pub.loc[(str(row["Model"]), str(row["Material"]))]
        a = pd.to_numeric(pd.Series([row.get(c, np.nan) for c in cols]), errors="coerce").to_numpy(float)
        b = pd.to_numeric(ref[cols], errors="coerce").to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        diff = np.where(both_nan, 0.0, np.abs(a - b))
        out.append({"Model": str(row["Model"]), "Material": str(row["Material"]),
                    "NRMSE_published": float(ref["NRMSE"]),
                    "k0_identical": bool(np.all(both_nan | (a == b))),
                    "k0_max_abs_diff": float(np.nanmax(np.where(np.isnan(diff), np.inf, diff)))})
    return pd.DataFrame(out)


def aggregate(out_dir=OUT_DIR, tables_dir=STUDY_DIR):
    folds = read_folds(out_dir)
    n = folds.groupby(["Model", "Material"], observed=True)["k"].nunique()
    if len(n) != len(MODELS) * len(MATERIALS) or n.min() != n.max():
        raise RuntimeError(f"incomplete study: seeds per fold from {n.min()} to {n.max()}, {len(n)} folds")
    labels = folds.groupby("Model", observed=True)["ModelLabel"].first()
    labels.index = labels.index.astype(str)

    g = folds.groupby(["Model", "Material"], observed=True)
    by_mat = g.size().rename("n_seeds").reset_index()
    for metric in METRICS:
        stats = g[metric].agg(["mean", "std", "min", "max"])
        stats.columns = [f"{metric}_{s}" for s in ("mean", "sd", "min", "max")]
        by_mat = by_mat.merge(stats.reset_index(), on=["Model", "Material"])
    wide = folds.pivot_table(index=["Model", "Material"], columns="k", values="NRMSE", observed=True)
    wide.columns = [f"NRMSE_k{k}" for k in wide.columns]
    by_mat = by_mat.merge(wide.reset_index(), on=["Model", "Material"])
    if (folds["k"] == 0).any():
        check = k0_check(folds)
        by_mat["Model"], by_mat["Material"] = by_mat["Model"].astype(str), by_mat["Material"].astype(str)
        by_mat = by_mat.merge(check, on=["Model", "Material"], how="left")
    by_mat.insert(1, "ModelLabel", by_mat["Model"].astype(str).map(labels))

    per_seed = folds.groupby(["Model", "k"], observed=True)["NRMSE"].mean().unstack("k")
    by_model = pd.DataFrame({
        "Model": per_seed.index.astype(str),
        "ModelLabel": [labels[str(m)] for m in per_seed.index],
        "n_seeds": per_seed.shape[1],
        "NRMSE_mean": per_seed.mean(axis=1).to_numpy(),
        "NRMSE_sd": per_seed.std(axis=1, ddof=1).to_numpy(),
        "NRMSE_min": per_seed.min(axis=1).to_numpy(),
        "NRMSE_max": per_seed.max(axis=1).to_numpy(),
    })
    for k in per_seed.columns:
        by_model[f"NRMSE_k{k}"] = per_seed[k].to_numpy()
    pub = pd.read_csv(PUBLISHED_CSV)
    by_model["NRMSE_published"] = by_model["Model"].map(pub.groupby("Model")["NRMSE"].mean())

    tables_dir = Path(tables_dir)
    folds.to_csv(tables_dir / ALL_FOLDS_CSV.name, index=False)
    by_mat.to_csv(tables_dir / BY_MATERIAL_CSV.name, index=False)
    by_model.to_csv(tables_dir / BY_MODEL_CSV.name, index=False)
    print("Wrote to", tables_dir, ALL_FOLDS_CSV.name, BY_MATERIAL_CSV.name, BY_MODEL_CSV.name, sep="\n  ")
    print(by_model[["Model", "n_seeds", "NRMSE_mean", "NRMSE_sd", "NRMSE_min", "NRMSE_max"]].to_string(index=False))
    if "k0_identical" in by_mat:
        print(f"k = 0 identical to the published table: {int(by_mat['k0_identical'].sum())}/{len(by_mat)} folds, "
              f"max |difference| {by_mat['k0_max_abs_diff'].max():.3g}")
    return folds, by_mat, by_model


def redraw_figure(project_root=CODE_DIR.parents[1], study_dir=STUDY_DIR, notebook=NOTEBOOK):
    """Figure 5 A-B and C from the notebook's own figure cells, run outside Jupyter."""
    import matplotlib
    matplotlib.use("Agg")
    cells = ["".join(c["source"]) for c in json.loads(Path(notebook).read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    fig0 = [c for c in cells if "def paper_figure(name)" in c]
    fig_ab = [c for c in cells if c.lstrip().startswith('paper_figure("Fig05_AB_heldout_nrmse")')]
    fig_c = [c for c in cells if c.lstrip().startswith('paper_figure("Fig05_C_heldout_curves")')]
    if len(fig0) != 1 or len(fig_ab) != 1 or len(fig_c) != 1:
        raise RuntimeError("cell FIG.0, the Fig05_AB cell or the Fig05_C cell not found exactly once in the notebook")
    ns = {"__name__": "lmo_notebook_figure", "display": lambda *args, **kwargs: None,
          "PROJECT_ROOT": Path(project_root), "PONLY_ROOT": Path(study_dir), "FIG_DIR_PONLY": Path(study_dir) / "figures",
          "MATERIAL_ORDER": list(MATERIALS), "MODEL_ORDER": list(MODELS)}
    exec(fig0[0], ns)
    exec(fig_ab[0], ns)
    if not ns.get("USE_MULTISEED", False):
        raise RuntimeError("the figure cell did not use the multi-seed tables")
    exec(fig_c[0], ns)
    for stem in ("Fig05_AB_heldout_nrmse", "Fig05_C_heldout_curves"):
        print("Redrew", ns["PROJECT_ROOT"] / "paper_figures" / f"{stem}.png", "and .pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--figure", action="store_true", help="also redraw Figure 5, panels A-B and C")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="folder of the fold files")
    args = ap.parse_args()
    aggregate(args.out)
    if args.figure:
        redraw_figure()


if __name__ == "__main__":
    main()
