"""Rebuild the time axis of the A-series training file with the physical time.

The tests ran under displacement control at constant crosshead speed
v = rate * H0, so lam(t) = 1 - rate * t on loading and the elapsed time is
t = sum |d lam| / rate. The combined file UC_visco_ALL_AgVe_MULTI.npz (this
folder, built by data_visco/Data/extract_mean_load_unload.ipynb, cell 7) uses
t = eps_true / rate on loading and (2 eps_max - eps_true) / rate on unloading,
i.e. a constant TRUE strain rate.

This script writes UC_visco_ALL_AgVe_MULTI_physical_time.npz next to it, the
training file of every visco notebook. Every field is copied bit-for-bit except
`time`, which is recomputed per (Material, rate) curve in the original row order
as cumsum(|d F11|) / rate_value. It checks the result against the per-curve
files of curves/ (written by build_training_data.ipynb with the physical time).

Run:  python make_physical_time_npz.py
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "UC_visco_ALL_AgVe_MULTI.npz"
DST = HERE / "UC_visco_ALL_AgVe_MULTI_physical_time.npz"
PERCURVE = HERE / "curves"


def main():
    d = np.load(SRC, allow_pickle=True)
    out = {k: d[k] for k in d.files}
    mat = d["Material"].astype(str)
    rate = d["rate"].astype(str)
    t_old = d["time"].astype(float)
    lam = d["F11"].astype(float)
    rv = d["rate_value"].astype(float)
    t_new = np.empty_like(t_old)
    report = []
    for key in sorted(set(zip(mat, rate))):
        idx = np.where((mat == key[0]) & (rate == key[1]))[0]
        idx = idx[np.argsort(t_old[idx], kind="mergesort")]       # chronological order
        r = float(rv[idx[0]])
        dl = np.abs(np.diff(lam[idx], prepend=lam[idx][0]))
        t_new[idx] = np.cumsum(dl) / r
        k_peak = int(np.argmin(lam[idx]))
        report.append((key, len(idx), t_old[idx][k_peak], t_new[idx][k_peak], t_old[idx][-1], t_new[idx][-1]))
    out["time"] = t_new
    np.savez(DST, **out)

    print(f"written {DST}")
    print(f"{'material':10s} {'rate':8s} {'n':>5s} {'t_peak old':>11s} {'t_peak new':>11s} {'t_end old':>10s} {'t_end new':>10s}")
    for (m, r), n, po, pn, eo, en in report:
        print(f"{m:10s} {r:8s} {n:5d} {po:11.3f} {pn:11.3f} {eo:10.3f} {en:10.3f}")

    # independent check against the per-curve engineering-clock files
    worst = 0.0
    for (m, r), *_ in report:
        f = PERCURVE / f"CC__{m}_MultiRate" / f"{m}__{r}__c1__both.npz"
        if not f.exists():
            print("missing per-curve file:", f)
            continue
        p = np.load(f, allow_pickle=True)
        idx = np.where((mat == m) & (rate == r))[0]
        idx = idx[np.argsort(t_old[idx], kind="mergesort")]
        # the combined file stores the turnaround point twice (end of loading and
        # start of unloading); the per-curve file stores it once
        keep = np.r_[True, np.abs(np.diff(lam[idx])) > 0.0]
        lam_c, t_c = lam[idx][keep], t_new[idx][keep]
        if len(p["F11"]) == len(lam_c) and np.allclose(p["F11"], lam_c, atol=1e-10):
            err = float(np.max(np.abs(p["time"] - t_c)))
            worst = max(worst, err)
        else:
            # same points but a different order at the turnaround: compare by matching stretch and phase
            ph_p = np.asarray(p["dir"]) > 0
            ph_c = np.r_[False, np.diff(lam[idx]) > 0][keep]
            errs = []
            for ph in (False, True):
                a = np.sort(np.round(p["F11"][ph_p == ph], 10))
                b = np.sort(np.round(lam_c[ph_c == ph], 10))
                if len(a) == len(b) and np.allclose(a, b, atol=1e-9):
                    ta = np.sort(p["time"][ph_p == ph])
                    tb = np.sort(t_c[ph_c == ph])
                    errs.append(float(np.max(np.abs(ta - tb))))
            msg = f"max |dt| {max(errs):.3e} s (phase-wise)" if len(errs) == 2 else "grids differ; not compared"
            print(f"  {m} {r}: {msg}")
            if len(errs) == 2:
                worst = max(worst, max(errs))
    print(f"max |t_new - t_percurve| over matching curves: {worst:.3e} s")
    unchanged = [k for k in d.files if k != "time" and not np.array_equal(d[k], out[k])]
    print("fields changed besides time:", unchanged or "none")


if __name__ == "__main__":
    main()
