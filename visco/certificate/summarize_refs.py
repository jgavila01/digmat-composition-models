"""Summaries of refs/*.json: reference quality (Radau vs the cross-check), and where the clips / constraints are
active in the exact solution (per model, curve and branch). Writes refs/summary.txt and refs/clips.txt; prints the
short form."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_ref as M  # noqa: E402
import models  # noqa: E402
from paths import REFS  # noqa: E402

CLIP_NAMES = {"xchain": "x_chain clamp (AB, x_chain > 1 - 1e-4)", "flowcap": "FLOW_CAP (semi, gamma_raw > 5)",
              "taucap": "tau_flow cap (nn, tau_eff > lam P_SCALE / sqrt3)", "gclip_lo": "G clip low (nn, g < -13.8)",
              "gclip_hi": "G clip high (nn, g > 6)", "fdcap": "FD exponent cap (b J1 > 40)",
              "floor": "floor (semi loading, lam_v >= min(lam, 1))", "lv_lo": "lam_v >= 0.2", "lv_hi": "lam_v <= 1.5",
              "band": "TAU_TOL band (|tau| <= 1e-12, sign_macro)", "qss": "quasi-steady zero-stress manifold"}


def load(key):
    with open(os.path.join(REFS, key + ".json")) as f:
        return json.load(f)


def main():
    curves = {c["key"]: c for c in M.load_curves()}
    lines, clines = [], []
    tot = {}
    for key in models.MODELS:
        p = os.path.join(REFS, key + ".json")
        if not os.path.exists(p):
            lines.append(f"{key}: no reference")
            continue
        d = load(key)
        rows = d["curves"]
        rb = max(r["radau_vs_bdf_maxabs_MPa"]["P_total"] for r in rows.values())
        rbc = max(rows, key=lambda k: rows[k]["radau_vs_bdf_maxabs_MPa"]["P_total"])
        rev = sum(r["load_reversals_ref"] for r in rows.values())
        revd = sum(r["load_reversals_data"] for r in rows.values())
        secs = sum(r["seconds_radau"] for r in rows.values())
        nob = [ck for ck, r in rows.items() if r.get("xcheck", "BDF") != "BDF"]
        lines.append(f"{key:40s} n={len(rows):2d} mean NRMSE ref {np.mean([r['nrmse_ref'] for r in rows.values()]):.5f} | "
                     f"max |Radau - xcheck| {rb:.1e} MPa ({rbc}) | loading reversals ref {rev} (data {revd}) | "
                     f"Radau {secs:.0f} s | rtol {d['rtol']:g} atol {d['atol']:g}"
                     + (f" | xcheck Radau 1e-10 (BDF stopped): {','.join(nob)}" if nob else ""))
        for ck, r in rows.items():
            dur = float(curves[ck]["t"][-1] - curves[ck]["t"][0])
            for br in ("B", "C"):
                b = r[br]
                act = {k: v for k, v in b["active_time_s"].items() if v > 0}
                extra = []
                if "x_chain_max" in b:
                    extra.append(f"x_chain max {b['x_chain_max']:.5f} ({b['n_pts_xchain_clamped']} pts > 1-1e-4)")
                if "gamma_raw_max" in b:
                    extra.append(f"gamma_raw max {b['gamma_raw_max']:.3g}")
                if "g_raw_min" in b:
                    extra.append(f"g_raw [{b['g_raw_min']:.2f}, {b['g_raw_max']:.2f}]")
                if "fd_arg_max" in b:
                    extra.append(f"b J1 max {b['fd_arg_max']:.3g}")
                ev = {k: v for k, v in b["events"].items() if k != "tband"}
                for k, v in act.items():
                    tot.setdefault((key, k), []).append((ck, br, v / dur))
                if act or ev:
                    clines.append(f"{key:40s} {ck:22s} {br} | active: " +
                                  ", ".join(f"{k} {100 * v / dur:.1f}% of t" for k, v in act.items()) +
                                  f" | events {ev} | " + "; ".join(extra))
    clines.append("")
    clines.append("Totals (model, clip): curves x branches where active, largest time fraction")
    for (key, k), v in sorted(tot.items()):
        worst = max(v, key=lambda z: z[2])
        clines.append(f"  {key:40s} {CLIP_NAMES.get(k, k):45s} {len(v):2d} curve-branches; max {100 * worst[2]:.1f}% "
                      f"of the curve time ({worst[0]} {worst[1]})")
    with open(os.path.join(REFS, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(REFS, "clips.txt"), "w") as f:
        f.write("\n".join(clines) + "\n")
    print("\n".join(lines))
    print("\n".join(clines[-(len(tot) + 2):]))


if __name__ == "__main__":
    main()
