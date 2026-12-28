"""The multi-material disk of panel E of the new Figure 1 (3 Dec 2026): the 3D drawing of the crown disk between two
platens from the published Figure 1 (panel A), recoloured with the composition colours of the figure.

Source: crown_disk_source.png next to this script (1536 x 1024 px, transparent background; the right half is the disk
standing between the platens, with the load arrow; it is the drawing of the published Figure 1). Steps:
  1  crop the right half and keep only the drawing itself (the largest connected shape); this drops a stray letter
     next to the arrow;
  2  recolour the disk A30 (soft) and the crown A60 (stiff), the two materials of the finite-element example of
     Section 7.2.1 (Fig. 7C); each pixel keeps its shading (its brightness relative to the mean of its material), so the 3D look
     stays; the platens and the arrow are unchanged.
Run:  py -3.13 -B crown_disk_image.py   ->  crown_disk.png next to this script.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.colors import rgb_to_hsv, to_rgb
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
SRC = HERE / "crown_disk_source.png"
CROP = (slice(50, 845), slice(850, 1495))          # rows, columns of the disk between the platens
DISK_C, CROWN_C = "#8FB0D6", "#547FBA"             # A30 and A60 in fig1_digital.py
S_DISK, S_CROWN = 0.835, 0.01                      # median saturation of the drawn disk (blue) and crown (light grey)
V_DISK, V_CROWN = 0.545, 0.765                     # their median brightness


def source():
    return np.asarray(Image.open(SRC).convert("RGBA")).astype(float) / 255


def main():
    im = source()[CROP].copy()
    # 1  the drawing only
    lab, n = ndi.label(im[..., 3] > 0.05)
    keep = lab == 1 + int(np.argmax(ndi.sum(np.ones_like(lab), lab, range(1, n + 1))))
    im[~ndi.binary_dilation(keep, iterations=2), 3] = 0.0
    # 2  recolour the disk and the crown, keeping the shading
    hsv = rgb_to_hsv(im[..., :3])
    S, V = hsv[..., 1], hsv[..., 2]
    blue = (S > 0.3) & (im[..., 3] > 0.5)
    disk = ndi.binary_fill_holes(blue)                       # the disk with the crown inside it
    t = np.clip((S - S_DISK) / (S_CROWN - S_DISK), 0.0, 1.0)  # 0 = disk, 1 = crown (blended at the edges)
    v_ref = V_DISK + t * (V_CROWN - V_DISK)
    c = (1 - t)[..., None] * np.array(to_rgb(DISK_C)) + t[..., None] * np.array(to_rgb(CROWN_C))
    new = np.clip(c * (V / v_ref)[..., None], 0.0, 1.0)
    im[disk, :3] = new[disk]
    Image.fromarray(np.round(255 * im).astype(np.uint8), "RGBA").save(HERE / "crown_disk.png")
    print(HERE / "crown_disk.png", im.shape[1], "x", im.shape[0], "px; disk pixels", int(disk.sum()))


if __name__ == "__main__":
    main()
