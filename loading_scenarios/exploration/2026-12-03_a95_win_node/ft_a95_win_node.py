"""A95 recalibration of the PUBLISHED NODE model on uniaxial compression alone, with the windowed small-strain
objective (3 Dec 2026). It makes the lower A95 inset of Fig. 10B, which compares the published model (a loss over all
points) with this recalibration (a loss that weighs the small strains), both trained on compression only.

What: ../2026-11-28_node_recal/ft_multi_node_pub.py (the published NODE model, FT-M full refit of one material; every
check and md5 assertion of that script applies) is imported unchanged and run with variant C: the four compression
curves 0.5 / 0.1 / 0.01 / 0.001 /s; plane strain and tension held out. The only change: ft_train.weights is replaced
at run time by its 'win' objective for every curve (refit_definitive.py: loading NRMSE^2 in the true-strain windows
[0.02, 0.1), [0.1, 0.4), [0.4, peak], each over its own data range and weighted 1/3, rows below 0.02 excluded; plus
the unloading NRMSE^2 as in 'std'). No file is modified.
Schedule: 600 steps (cosine over 600; the AB refit of 25 Nov with this objective had 93 % of its fall by step 300 of
1500), best = lowest J, evaluation at the best parameters on the nine curves (as FT-M).

Run:   py -3.13 -B ft_a95_win_node.py [--steps 600] [--stop-after N] [--no-eval] [--out-dir DIR]
Writes ft_multi_A95_C.json and ft_multi_A95_C.progress.txt into --out-dir (default: this folder); refuses to overwrite
an existing JSON (ft_multi_node_pub.main); the JSON's "objective" field is set to "win" afterwards.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PUB = os.path.join(os.path.dirname(HERE), "2026-11-28_node_recal")
if PUB not in sys.path:
    sys.path.insert(0, PUB)
LS = os.path.dirname(os.path.dirname(HERE))  # loading_scenarios
if LS not in sys.path:
    sys.path.insert(0, LS)

import ls_models  # noqa: E402,F401  (imported first, in the order of the run of 3 Dec 2026)
import ft_multi_node_pub as P  # noqa: E402  (NODE springs patched at import, before any jax trace)

FT = sys.modules["ft_train"]
_ORIG_WEIGHTS = FT.weights


def weights_win(r, obj):
    """FT-M asks for 'std' on every curve; this run uses the windowed objective instead."""
    return _ORIG_WEIGHTS(r, "win")


FT.weights = weights_win


def main():
    defaults = {"--mat": "A95", "--variant": "C", "--steps": "600", "--out-dir": HERE}
    for k, v in defaults.items():
        if k not in sys.argv:
            sys.argv += [k, v]
    path = os.path.join(P._arg("--out-dir"), f"ft_multi_{P._arg('--mat')}_{P._arg('--variant')}.json")
    P.main()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        d["objective"] = "win"
        d["objective_note"] = ("ft_train.weights replaced at run time by the 'win' objective (ft_a95_win_node.py): "
                               "windows [0.02, 0.1), [0.1, 0.4), [0.4, peak], 1/3 each, plus unloading")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(d, f, indent=1)


if __name__ == "__main__":
    main()
