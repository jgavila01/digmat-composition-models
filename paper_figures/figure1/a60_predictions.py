"""Predictions of the published NODE model for A60 (a composition not used in training) at two strain rates that were
not tested, 0.002 and 0.2 /s (inside the tested range, 0.001 to 0.5 /s), for panel E of Figure 1.

Model: loading_scenarios/ls_node.ModelNODE("A60 Black"). A60 is evaluated like any composition: every branch (A, B and
C) at its P = 86.8 (ls_models.p_of). It is integrated with ls_models.simulate (Radau) in uniaxial compression with the
protocol of the tests: constant crosshead speed, |d lambda/dt| = rate (ls_models.clock), from lambda = 1 to exp(-1.1)
and back; the unloading is cut where the stress reaches zero.
27 Dec 2026: branch A is the MLP of the standardized P for every material; the former A60 branch A (an energy mixture
of the trained A of A50 and A70) is removed.
Run:  py -3.13 -B a60_predictions.py   ->  a60_predictions.npz (lam, P11 per rate) next to this script.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "loading_scenarios"))
import ls_models as LM  # noqa: E402
import ls_node as LN  # noqa: E402

RATES = (0.002, 0.2)              # two rates that were not tested, two decades apart, inside the tested range
EPS_MAX, N_LEG = 1.1, 160


def path(rate):
    lmin = np.exp(-EPS_MAX)
    lam = np.concatenate([np.linspace(1.0, lmin, N_LEG + 1), np.linspace(lmin, 1.0, N_LEG + 1)[1:]])
    return lam, LM.clock(lam, rate)


def main():
    model = LN.ModelNODE("A60 Black")              # every branch at P = 86.8, like a trained composition
    out = {}
    for r in RATES:
        lam, t = path(r)
        o = LM.simulate(model, lam, t, "uniaxial")
        P = -(o["P_A"] + o["P_B"] + o["P_C"])          # compression positive
        k = len(lam)
        unl = np.flatnonzero(P[N_LEG:] <= 0.0)
        if unl.size:
            k = N_LEG + int(unl[0]) + 1
        out[f"lam_{r}"], out[f"P_{r}"] = lam[:k], np.maximum(P[:k], 0.0)
        print(f"A60 NODE at {r} /s: peak |P11| {P.max():.2f} MPa at lam {lam[N_LEG]:.3f}; {k} points kept")
    np.savez(Path(__file__).with_name("a60_predictions.npz"), **out)


if __name__ == "__main__":
    main()
