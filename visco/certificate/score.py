"""Score candidate B/C integrators against the exact reference (see README.md).

Python API
    import score
    cand = {"semi_AB__B_taupow__C_statepow": {"A30_Black__0p5ps": P_total_array, ...}, ...}
    res = score.score(cand)                        # dict model -> {"curves": {...}, "summary": {...}}
    print(score.table(res))                        # one line per curve + one per model
    score.score_curve(model, curve, P_total, P_B=None, P_C=None)   # one curve

    A candidate array is P11_total (MPa) at the data points of the training curve (curves_train_3branch of the
    notebooks: the raw time grid of UC_visco_ALL_AgVe_MULTI_physical_time.npz, sorted by time, stable). Optional
    branch arrays P_B / P_C are scored too (max |dP| per branch).

Command line
    python score.py CAND.npz [--out res.json] [--models m1,m2] [--quiet]
    CAND.npz keys: "<model>__<curve>__P_total" (optional "__P_B", "__P_C"); models and curves as in bench.json.

Metrics per curve (reference = refs/<model>.npz, scipy Radau rtol 1e-12 atol 1e-14):
    max_dP_MPa, max_dP_pct      max |P_cand - P_ref| over the curve, MPa and % of the data range (ptp of P_data)
    nrmse, nrmse_ref, dnrmse     the notebooks' NRMSE of the candidate and of the reference, and the difference
    rev, rev_ref, extra_rev      loading slope reversals (metrics.load_reversals) and the excess over the reference
    etv, etv_ref, extra_etv      loading excess total variation (MPa) and the excess over the reference
    pass                         max_dP_pct <= 0.2 and |dnrmse| <= 2e-4 and extra_rev <= 0
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics  # noqa: E402
import model_ref as M  # noqa: E402
import models  # noqa: E402
from paths import REFS  # noqa: E402

TARGET = {"max_dP_pct": 0.2, "abs_dnrmse": 2e-4, "extra_rev": 0}
_REF = {}
_INFO = {}
_BENCH = None


def bench():
    global _BENCH
    if _BENCH is None:
        p = os.path.join(HERE, "bench.json")
        if not os.path.exists(p):
            return {"models": {}}
        with open(p) as f:
            _BENCH = json.load(f)
    return _BENCH


def ref_info(model):
    """refs/<model>.json, after checking that it was computed for the model's current checkpoint and, since 27 Dec
    2026, its current branch-A checkpoint (md5 of both; a reference without the branch-A md5 is refused too)."""
    if model not in _INFO:
        with open(os.path.join(REFS, model + ".json")) as f:
            info = json.load(f)
        now = models.ckpt_md5(model)
        if info.get("ckpt_md5") != now:
            raise RuntimeError(f"refs/{model}.json belongs to another checkpoint (md5 {info.get('ckpt_md5')}; "
                               f"{models.MODELS[model]['ckpt']} is now {now}): rerun run_refs.py {model}")
        now_eq = models.eq_ckpt_md5(model)
        if info.get("eq_ckpt_md5") != now_eq:
            raise RuntimeError(f"refs/{model}.json belongs to another branch-A checkpoint (md5 "
                               f"{info.get('eq_ckpt_md5')}; {models.EQ_CKPT[models.MODELS[model]['family']]} is now "
                               f"{now_eq}): rerun run_refs.py {model}")
        _INFO[model] = info
    return _INFO[model]


def ref(model):
    if model not in _REF:
        ref_info(model)
        _REF[model] = dict(np.load(os.path.join(REFS, model + ".npz")))
    return _REF[model]


def curve(key):
    for c in M.load_curves():
        if c["key"] == key:
            return c
    raise KeyError(key)


def score_curve(model, ckey, P_total, P_B=None, P_C=None):
    c = curve(ckey)
    R = ref(model)
    Pr = R[f"{ckey}__P_total"]
    P = np.asarray(P_total, float)
    if P.shape != Pr.shape:
        raise ValueError(f"{model} {ckey}: candidate has {P.shape} points, the curve {Pr.shape}")
    rng = float(np.ptp(c["P11"]))
    d = np.abs(P - Pr)
    r = {"data_range": rng, "max_dP_MPa": float(np.max(d)), "max_dP_pct": float(100.0 * np.max(d) / rng),
         "i_max_dP": int(np.argmax(d)), "lam_at_max": float(c["lam"][int(np.argmax(d))]),
         "nrmse": metrics.nrmse(P, c["P11"]), "nrmse_ref": metrics.nrmse(Pr, c["P11"]),
         "rev": metrics.load_reversals(P, c["iE"]), "rev_ref": metrics.load_reversals(Pr, c["iE"]),
         "etv": metrics.excess_tv(P, c["iE"]), "etv_ref": metrics.excess_tv(Pr, c["iE"])}
    r["dnrmse"] = r["nrmse"] - r["nrmse_ref"]
    r["extra_rev"] = r["rev"] - r["rev_ref"]
    r["extra_etv"] = r["etv"] - r["etv_ref"]
    for br, Pb in (("B", P_B), ("C", P_C)):
        if Pb is not None:
            r[f"max_dP_{br}_MPa"] = float(np.max(np.abs(np.asarray(Pb, float) - R[f"{ckey}__P_{br}"])))
    r["finite"] = bool(np.all(np.isfinite(P)))
    r["pass"] = bool(r["finite"] and r["max_dP_pct"] <= TARGET["max_dP_pct"] and abs(r["dnrmse"]) <= TARGET["abs_dnrmse"]
                     and r["extra_rev"] <= TARGET["extra_rev"])
    return r


def score(cand, branches=None):
    """cand: {model: {curve: P_total}}; branches (optional): {model: {curve: (P_B, P_C)}}."""
    out = {}
    for model, curves in cand.items():
        rows = {}
        for ck, P in curves.items():
            pb = (branches or {}).get(model, {}).get(ck, (None, None))
            rows[ck] = score_curve(model, ck, P, *pb)
        v = list(rows.values())
        hard = set(bench()["models"].get(model, {}).get("hard_curves", []))
        s = {"n_curves": len(v), "n_pass": int(sum(r["pass"] for r in v)),
             "worst_max_dP_pct": max(r["max_dP_pct"] for r in v),
             "worst_curve": max(rows, key=lambda k: rows[k]["max_dP_pct"]),
             "worst_max_dP_MPa": max(r["max_dP_MPa"] for r in v),
             "worst_curve_MPa": max(rows, key=lambda k: rows[k]["max_dP_MPa"]),
             "max_abs_dnrmse": max(abs(r["dnrmse"]) for r in v),
             "mean_nrmse": float(np.mean([r["nrmse"] for r in v])),
             "mean_nrmse_ref": float(np.mean([r["nrmse_ref"] for r in v])),
             "extra_rev_total": int(sum(max(r["extra_rev"], 0) for r in v)),
             "curves_with_extra_rev": int(sum(r["extra_rev"] > 0 for r in v)),
             "hard_pass": f"{sum(rows[k]['pass'] for k in hard if k in rows)}/{len([k for k in hard if k in rows])}"}
        s["pass"] = s["n_pass"] == s["n_curves"]
        out[model] = {"curves": rows, "summary": s}
    return out


def table(res, curves=True):
    lines = []
    for model, r in res.items():
        if curves:
            for ck, x in r["curves"].items():
                lines.append(f"{model:40s} {ck:22s} max|dP| {x['max_dP_MPa']:8.4f} MPa {x['max_dP_pct']:6.3f}% | NRMSE "
                             f"{x['nrmse']:.5f} ref {x['nrmse_ref']:.5f} d {x['dnrmse']:+.1e} | rev {x['rev']:3d} ref "
                             f"{x['rev_ref']:2d} | exTV {x['extra_etv']:+8.4f} | {'ok' if x['pass'] else 'FAIL'}")
        s = r["summary"]
        lines.append(f"== {model:37s} pass {s['n_pass']:2d}/{s['n_curves']} (hard {s['hard_pass']}) | worst max|dP| "
                     f"{s['worst_max_dP_pct']:.3f}% of range ({s['worst_curve']}), {s['worst_max_dP_MPa']:.4f} MPa "
                     f"({s['worst_curve_MPa']}) | max|dNRMSE| "
                     f"{s['max_abs_dnrmse']:.1e} | mean NRMSE {s['mean_nrmse']:.5f} (ref {s['mean_nrmse_ref']:.5f}) | "
                     f"extra reversals {s['extra_rev_total']} on {s['curves_with_extra_rev']} curves")
    return "\n".join(lines)


def load_npz(path, models=None):
    z = np.load(path)
    cand, br = {}, {}
    for k in z.files:
        parts = k.split("__")
        if parts[-1] != "P_total":
            continue
        model, ck = "__".join(parts[:-3]), "__".join(parts[-3:-1])
        if models and model not in models:
            continue
        cand.setdefault(model, {})[ck] = z[k]
        pb = z[f"{model}__{ck}__P_B"] if f"{model}__{ck}__P_B" in z.files else None
        pc = z[f"{model}__{ck}__P_C"] if f"{model}__{ck}__P_C" in z.files else None
        br.setdefault(model, {})[ck] = (pb, pc)
    return cand, br


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--out", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    cand, br = load_npz(a.cand, set(a.models.split(",")) if a.models else None)
    res = score(cand, br)
    print(table(res, curves=not a.quiet))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
