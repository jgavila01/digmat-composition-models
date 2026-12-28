"""Re-create the figure of README.md by running the README's own Python blocks.

    python docs/readme_figures.py      (from anywhere; needs jax, optax and matplotlib)

The blocks train the toy model of section 5 (about half a minute on a CPU) and draw the figure of section 6, which
is saved to docs/figures/toy_example.png.
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "toy_example.png"

blocks = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), flags=re.S)
plt.show = lambda *args, **kwargs: None  # keep the figure open so it can be saved
exec(compile("\n".join(blocks), "README.md", "exec"), {"__name__": "__main__"})

OUT.parent.mkdir(parents=True, exist_ok=True)
plt.gcf().savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
