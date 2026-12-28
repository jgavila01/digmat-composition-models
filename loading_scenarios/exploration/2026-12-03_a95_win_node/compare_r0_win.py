"""Published A95 model (R0: the FT-M evaluation at the published parameters, step 0) against the windowed-loss
recalibration (WIN, ft_multi_A95_C.json), same evaluation code (Radau on the nine curves). 3 Dec 2026.

Run:  py -3.13 -B compare_r0_win.py R0_JSON [WIN_JSON]
Prints, per curve: loading and unloading NRMSE (% of the data range) and model/data true stress on the loading branch
at true strain 0.02, 0.05 and 0.10; writes compare_r0_win.txt next to this script.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ratios(c, at=(0.02, 0.05, 0.10)):
    eps, sd, sm = (np.asarray(c[k], float) for k in ("eps", "sigma_data", "sigma_model"))
    ip = int(np.argmax(eps))
    e, d, m = eps[: ip + 1], sd[: ip + 1], sm[: ip + 1]
    out = []
    for a in at:
        if a > e.max():
            out.append(float("nan"))
            continue
        out.append(float(np.interp(a, e, m) / np.interp(a, e, d)))
    return out


def table(d):
    keys = list(d["curves"])
    ev = d["evals"]
    assert len(ev) == len(keys)
    rows = {}
    for k, e in zip(keys, ev):
        rows[k] = dict(load=100 * e["nrmse_load"], unload=100 * e["nrmse_unload"] if e.get("nrmse_unload") is not None else float("nan"),
                       r=ratios(d["curves"][k]))
    return rows


def main():
    r0 = load(sys.argv[1])
    win = load(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "ft_multi_A95_C.json"))
    a, b = table(r0), table(win)
    lines = [f"R0 = published A95 (step {r0.get('best_step')}), WIN = windowed loss (best step {win.get('best_step')} of "
             f"{win.get('last_step')}); J {win.get('J_init'):.5f} -> {win.get('J_best'):.5f}",
             f"{'curve':28s} {'load R0':>8s} {'WIN':>7s} | {'unload R0':>9s} {'WIN':>7s} | model/data at eps 0.02 / 0.05 / 0.10 (R0 -> WIN)"]
    for k in a:
        ra, rb = a[k]["r"], b[k]["r"]
        rr = "  ".join(f"{x:.2f}->{y:.2f}" for x, y in zip(ra, rb))
        lines.append(f"{k:28s} {a[k]['load']:8.2f} {b[k]['load']:7.2f} | {a[k]['unload']:9.2f} {b[k]['unload']:7.2f} | {rr}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(HERE, "compare_r0_win.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
