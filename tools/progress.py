"""Progress of the visco trainings: last epoch and best NRMSE of every training history.
usage: python tools/progress.py"""
import csv
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
VIS = PROJ / "visco"
for folder in (VIS / "nn_flow" / "saved", VIS / "semiclosed_flow" / "saved"):
    print(f"== {folder.parent.name}")
    for f in sorted(folder.glob("*__history.csv"), key=lambda p: p.stat().st_mtime):
        rows = list(csv.DictReader(open(f, newline="")))
        if not rows:
            continue
        e = [int(float(r["global_epoch"])) for r in rows]
        v = [float(r["mean_nrmse"]) for r in rows]
        age = (time.time() - f.stat().st_mtime) / 60
        print(f"  {f.name[:62]:62s} epoch {e[-1]:5d} | NRMSE now {v[-1]:.4f}, best {min(v):.4f} | "
              f"updated {age:.0f} min ago")
