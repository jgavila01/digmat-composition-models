"""The 3D render of the channel-die test of the printed crown disks, for panel C of Fig. 7 (crown_channel_figure.py):
a shaded orthographic view (painter's order) of the disk (A30 matrix, the crown through the thickness, the FE mesh on
the front face) between the solid back wall and the glass front wall, the fixed bottom platen and the top platen
between the walls (load cell F, motion delta, v_p). Also the inch layout (Inches) and the arrow helper of that figure.
Until 21 Dec 2026 this module also drew the friction-model diagrams of the former Fig. S-F2 (removed with that panel).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon  # noqa: E402

import fem_crown as CR  # noqa: E402  (the disk radius only: numpy + PIL, no JAX)

# ---- colours (crown_figures.py, fem_algorithm_figure.py) -------------------------------------------------------------
DISK, CROWN = "#99CAEA", "#183863"
PLATEN, LOAD, INK, MID, GHOST = "#4A4F57", "#7D8692", "#2B2B2B", "#5F5F5F", "#9AA3AF"
R = CR.R                                            # 20 mm
T = 10.5                                            # mm, disk thickness = channel width
MIRROR = np.array([-1.0, 1.0])


# ======================================================================================================================
# layout helpers: a background axes in inches and drawing axes in mm
# ======================================================================================================================
class Inches:
    def __init__(self, fig):
        self.fig = fig
        self.W, self.H = fig.get_size_inches()
        self.bg = fig.add_axes([0, 0, 1, 1], zorder=0)
        self.bg.set_xlim(0, self.W)
        self.bg.set_ylim(0, self.H)
        self.bg.axis("off")

    def axes(self, x, y, w, h, z=1):
        return self.fig.add_axes([x / self.W, y / self.H, w / self.W, h / self.H], zorder=z)

    def mm_axes(self, x, yc, xlim, ylim, s, z=1):
        """Axes at s inches per mm, its left edge at x [in] and the height y = 0 at yc [in]."""
        ax = self.axes(x, yc + ylim[0] * s, (xlim[1] - xlim[0]) * s, (ylim[1] - ylim[0]) * s, z=z)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.axis("off")
        ax._mm = (x, yc, xlim[0], s)
        return ax

    @staticmethod
    def to_in(ax, x, y):
        x0, yc, xl0, s = ax._mm
        return x0 + (x - xl0) * s, yc + y * s


def arrow(ax, p0, p1, color=INK, lw=1.3, ms=12, z=6, halo=0.0, style="-|>"):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, zorder=z, shrinkA=0,
                        shrinkB=0, joinstyle="miter", capstyle="butt")
    if halo:
        a.set_path_effects([pe.withStroke(linewidth=lw + halo, foreground="white"), pe.Normal()])
    ax.add_patch(a)
    return a



# ======================================================================================================================
# the 3D render (orthographic camera, painter's order: back wall, bottom platen, disk, top platen, glass, load cell)
# ======================================================================================================================
AZ, EL = np.radians(33.0), np.radians(19.0)
VIEW = np.array([np.sin(AZ) * np.cos(EL), np.sin(EL), np.cos(AZ) * np.cos(EL)])      # towards the viewer
RT = np.array([np.cos(AZ), 0.0, -np.sin(AZ)])
UP = np.array([-np.sin(AZ) * np.sin(EL), np.cos(EL), -np.cos(AZ) * np.sin(EL)])
LIGHT = np.array([-0.45, 0.80, 0.55]) / np.linalg.norm([-0.45, 0.80, 0.55])
LAM_FRONT = float(LIGHT[2])
ZF = 0.5 * T                                        # the faces: z = +-ZF
PW3, PH3 = 17.0, 4.0                                # platen half-width and thickness in the render
WT = 3.0                                            # wall thickness in the render
XW = 27.0                                           # walls: x in [-XW, XW]
YB, YT = -R - PH3, R + PH3 + 6.0                    # walls: bottom (= bottom of the bottom platen) and top


def shade(col, n):
    """The colour of a face of normal n: the front face (n = +z) keeps the base colour, faces turned to the light are
    blended towards white, faces turned away darkened."""
    c = np.array(to_rgb(col))
    d = max(0.0, float(np.dot(n, LIGHT))) - LAM_FRONT
    return np.clip(c + (1.0 - c) * 0.85 * d, 0, 1) if d > 0 else np.clip(c * (1.0 + 0.55 * d), 0, 1)


class Cam:
    """Orthographic camera: 3D points [mm] -> inches on the background axes (centre cx, cy; s inches per mm)."""

    def __init__(self, cx, cy, s):
        self.cx, self.cy, self.s = cx, cy, s

    def __call__(self, p):
        p = np.asarray(p, float)
        return np.stack([self.cx + self.s * (p @ RT), self.cy + self.s * (p @ UP)], -1)


def box_faces(x0, x1, y0, y1, z0, z1):
    """The three faces of a box seen by the camera (front +z, top +y, right +x) and their normals."""
    return [(np.array([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]), (0.0, 0.0, 1.0)),
            (np.array([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]), (0.0, 1.0, 0.0)),
            (np.array([(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)]), (1.0, 0.0, 0.0))]


def draw_box(ax, cam, lims, col, z, ec=None, lw=0.6, alphas=(1.0, 1.0, 1.0)):
    out = []
    for (face, n), a in zip(box_faces(*lims), alphas):
        p = Polygon(cam(face), closed=True, fc=(*shade(col, np.array(n)), a), ec=ec if ec else "none", lw=lw,
                    zorder=z, joinstyle="round")
        ax.add_patch(p)
        out.append(p)
    return out


def render3d(P, X, conn, cls_e, cam, fs=13.0, t_label=r"$t$", fills3=None, show_t=True, vp_label=r"$\delta,\ v_p$",
             wall_label="wall"):
    """The render on the background axes of P: the disk (A30 matrix, crown through the thickness, the mesh on the front
    face) between the back wall and the glass front wall, the fixed bottom platen and the top platen between the walls
    (load cell F, motion delta, v_p). cam: the camera (Cam); fs: the size of the labels; fills3: (matrix, crown)
    colours; show_t False: without the channel width; vp_label: the label of the platen arrow. Returns the right edge
    of the render [in]."""
    ax = P.bg
    k = fs / 13.0
    disk_col, crown_col = fills3 if fills3 else (DISK, CROWN)
    draw_box(ax, cam, (-XW, XW, YB, YT, -ZF - WT, -ZF), "#D8DDE3", 2, ec="#A3ABB5", lw=0.7)          # back wall
    draw_box(ax, cam, (-PW3, PW3, -R - PH3, -R, -ZF, ZF), PLATEN, 3)                                  # bottom platen
    th = np.linspace(0.0, 2.0 * np.pi, 241)                     # disk: visible side facets, then the front face
    quads, cols = [], []
    for a, b in zip(th[:-1], th[1:]):
        m = 0.5 * (a + b)
        n = np.array([np.cos(m), np.sin(m), 0.0])
        if n @ VIEW <= 0.0:
            continue
        quads.append(cam([(R * np.cos(a), R * np.sin(a), ZF), (R * np.cos(b), R * np.sin(b), ZF),
                          (R * np.cos(b), R * np.sin(b), -ZF), (R * np.cos(a), R * np.sin(a), -ZF)]))
        cols.append(shade(disk_col, n))
    ax.add_collection(PolyCollection(quads, facecolors=cols, edgecolors=cols, linewidths=0.5, zorder=4))
    t1 = np.arctan2(-VIEW[0], VIEW[1])                          # silhouette: the visible arc of the back rim
    ts = np.linspace(t1, t1 + np.pi, 200)
    if np.cos(ts[100]) * VIEW[0] + np.sin(ts[100]) * VIEW[1] < 0:
        ts = np.linspace(t1 - np.pi, t1, 200)
    back = cam(np.stack([R * np.cos(ts), R * np.sin(ts), np.full_like(ts, -ZF)], 1))
    ax.plot(back[:, 0], back[:, 1], color=INK, lw=0.9, zorder=4.5, solid_capstyle="round")
    for tt in (ts[0], ts[-1]):
        g = cam([(R * np.cos(tt), R * np.sin(tt), ZF), (R * np.cos(tt), R * np.sin(tt), -ZF)])
        ax.plot(g[:, 0], g[:, 1], color=INK, lw=0.9, zorder=4.5, solid_capstyle="round")
    q = X[conn]
    q = np.concatenate([q, q * MIRROR])
    q3 = np.concatenate([q, np.full(q.shape[:2] + (1,), ZF)], 2)
    fc = np.array([to_rgb(crown_col) if c else to_rgb(disk_col) for c in np.concatenate([cls_e, cls_e])])
    ax.add_collection(PolyCollection(cam(q3), facecolors=fc, edgecolors=fc * 0.93, linewidths=0.15, zorder=5))
    rim = np.linspace(0, 2 * np.pi, 361)
    rr = cam(np.stack([R * np.cos(rim), R * np.sin(rim), np.full_like(rim, ZF)], 1))
    ax.plot(rr[:, 0], rr[:, 1], color=INK, lw=0.9, zorder=5.5)
    draw_box(ax, cam, (-PW3, PW3, R, R + PH3, -ZF, ZF), PLATEN, 6)                                     # top platen
    draw_box(ax, cam, (-2.0, 2.0, R + PH3, YT, -2.0, 2.0), "#6B717A", 6)                              # rod
    glass = draw_box(ax, cam, (-XW, XW, YB, YT, ZF, ZF + WT), "#DCE6EF", 7, ec="#7F8A97", lw=1.0,
                     alphas=(0.16, 0.55, 0.55))                                                       # front wall
    for x0, w in ((-26.0, 1.6), (-23.3, 0.7)):                  # two glare streaks on the glass
        pts = cam([(x0, YB, ZF + WT), (x0 + w, YB, ZF + WT), (x0 + w + 4.0, YT, ZF + WT), (x0 + 4.0, YT, ZF + WT)])
        st = Polygon(pts, closed=True, fc=(1, 1, 1, 0.75), ec="none", zorder=7.1)
        ax.add_patch(st)
        st.set_clip_path(glass[0])
    draw_box(ax, cam, (-2.0, 2.0, YT, YT + 2.5, -2.0, 2.0), "#6B717A", 7.5)
    draw_box(ax, cam, (-4.6, 4.6, YT + 2.5, YT + 6.5, -4.6, 4.6), "#5A6068", 7.6)                     # load cell
    a0, a1 = cam((0.0, YT + 16.0, 0.0)), cam((0.0, YT + 8.5, 0.0))
    arrow(ax, a0, a1, color=LOAD, lw=2.2 * k, ms=15 * k, z=8)
    ax.text(a0[0] + 0.14 * k, 0.5 * (a0[1] + a1[1]), vp_label, fontsize=fs, ha="left", va="center",
            color=INK)
    lc = cam((4.6, YT + 4.5, -4.6))
    ax.text(lc[0] + 0.12 * k, lc[1], r"$F$", fontsize=fs, ha="left", va="center", color=INK)
    x_left = cam((-XW, 0.0, ZF + WT))[0]
    x_right = cam((XW, 0.0, -ZF - WT))[0]
    pw_ = cam((-XW + 3.0, YB + 4.0, ZF + WT))                   # the walls (one label)
    ax.plot([x_left - 0.12 * k, pw_[0]], [pw_[1], pw_[1]], color=GHOST, lw=0.9, zorder=8.4)
    ax.text(x_left - 0.16 * k, pw_[1], wall_label, fontsize=11 * k, color=MID, ha="right", va="center",
            linespacing=1.1)
    if show_t:
        ca, cb = np.array([XW, YB, -ZF]), np.array([XW, YB, ZF])    # channel width t below the inner wall corners
        for c in (ca, cb):
            e = cam([c, c + (0.0, -5.5, 0.0)])
            ax.plot(e[:, 0], e[:, 1], color=GHOST, lw=0.7, zorder=8)
        pa, pb = cam(ca + (0.0, -4.0, 0.0)), cam(cb + (0.0, -4.0, 0.0))
        arrow(ax, pa, pb, color=INK, lw=0.9, ms=8, z=8, style="<|-|>")
        ax.text(0.5 * (pa[0] + pb[0]) + 0.06 * k, 0.5 * (pa[1] + pb[1]) - 0.06 * k, t_label, fontsize=fs,
                ha="left", va="top", color=INK)
    return max(x_right + 0.45, 3.85)


