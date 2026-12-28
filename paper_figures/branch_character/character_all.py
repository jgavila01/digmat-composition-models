"""Branch character of every evolution-law option (30 Nov 2026): one point per branch, composition and rate,
(median Deborah number De_loc, median local stress exponent m) over the loading window of the compression training
tests, for the published neural-network flow law (NODE and Arruda-Boyce springs) and the seven semi-closed options of
SM Table S2 (Arruda-Boyce springs; Options 2 and 5 also with NODE springs).

Semi-closed checkpoints -> Table S2 options (visco/certificate/model_ref.py SEMI_KINETICS, same order and formulas):
  1 current_powerlaw, 2 split_B_linear_C_nonlinear, 3 simple_powerlaw, 4 simple_powerlaw_f1,
  5 B_taupow__C_statepow, 6 B_linpow__C_statepow, 7 B_full__C_nonlinear.
The semi-closed tests are read from the certified references (visco/certificate/refs, no integration here); the
published-model points come from branch_timescales_character.csv (branch_timescales.py). Only the five training
compositions, only loading of the compression training tests. Checkpoints are only read.

usage: py -3.13 -B character_all.py      -> character_all.csv, character_all_summary.csv (next to this script)
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

OPTIONS = {1: "current_powerlaw", 2: "split_B_linear_C_nonlinear", 3: "simple_powerlaw", 4: "simple_powerlaw_f1",
           5: "B_taupow__C_statepow", 6: "B_linpow__C_statepow", 7: "B_full__C_nonlinear"}
SEMI_ALL = {f"opt{k}_AB": f"semi_AB__{kin}" for k, kin in OPTIONS.items()}
SEMI_ALL.update({"opt2_NODE": "semi_NODE__split_B_linear_C_nonlinear", "opt5_NODE": "semi_NODE__B_taupow__C_statepow"})


def _job(args):
    v, c, rk = args
    import branch_timescales as BT
    BT.SEMI.update(SEMI_ALL)
    sp = BT.semi_params(v, c)
    mu = {"B": sp["mu_B"], "C": sp["mu_C"]}
    T = BT.summarize_test(BT.job_semi(v, c, rk), mu)
    out = []
    for b in "BC":
        q = T[b]
        out.append({"model": v, "composition": c, "branch": b, "rate_key": rk, "rate": BT.RATE[rk],
                    "De_loc_median": q["ttan_median"] / BT.SQRT2 * BT.RATE[rk], "m_median": q["m_median"],
                    "t_loc_median": q["ttan_median"] / BT.SQRT2, "share_peak": T["share_peak"][b],
                    "eps_e_absmax_load": q["eps_e_absmax_load"]})
    return out


def main():
    import pandas as pd
    import branch_timescales as BT
    jobs = [(v, c, rk) for v in SEMI_ALL for c in BT.TRAIN for rk in BT.RATE_KEYS]
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2) - 2))) as ex:
        for r in ex.map(_job, jobs):
            rows += r
    pub = pd.read_csv(HERE / "branch_timescales_character.csv")
    pub = pub[pub.variant.isin(["NODE", "AB"]) & pub.composition.isin(BT.TRAIN)]
    for _, r in pub.iterrows():
        rows.append({"model": f"nn_{r.variant}", "composition": r.composition, "branch": r.branch,
                     "rate_key": r.rate_key, "rate": r.rate, "De_loc_median": r.De_loc_median,
                     "m_median": r.m_median, "t_loc_median": r.t_loc_median, "share_peak": r.share_peak,
                     "eps_e_absmax_load": r.eps_e_absmax_load})
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "character_all.csv", index=False)

    # summary per model: which branch is slower, how linear each branch is
    summ = []
    for mdl, g in df.groupby("model"):
        piv = g.pivot_table(index=["composition", "rate_key"], columns="branch", values="t_loc_median")
        ratio = (piv["B"] / piv["C"]).to_numpy()
        s = {"model": mdl, "B_slower_in_tests": f"{int(np.sum(ratio > 1))}/{len(ratio)}",
             "tB_over_tC_median": float(np.nanmedian(ratio)),
             "tB_over_tC_min": float(np.nanmin(ratio)), "tB_over_tC_max": float(np.nanmax(ratio))}
        for b in "BC":
            gb = g[g.branch == b]
            s[f"m_{b}_median"] = float(np.nanmedian(gb.m_median))
            s[f"m_{b}_min"], s[f"m_{b}_max"] = float(np.nanmin(gb.m_median)), float(np.nanmax(gb.m_median))
            s[f"De_{b}_min"], s[f"De_{b}_max"] = float(np.nanmin(gb.De_loc_median)), float(np.nanmax(gb.De_loc_median))
            s[f"share_{b}_median"] = float(np.nanmedian(gb.share_peak))
        summ.append(s)
    pd.DataFrame(summ).to_csv(HERE / "character_all_summary.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string())


if __name__ == "__main__":
    main()
