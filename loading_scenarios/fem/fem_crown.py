"""Columbia crown coin squeezed between two rigid platens (diametral compression of a coin), a
demonstration of the FE core (fem_core.py; helpers of fem_lion.py imported). Nothing is trained.

The main case is A60crown, the paper's example until 17 Dec 2026, kept for the promotional video (fem/README.md, section
"Crown coin, A60 crown in an A30 disk: two load cycles"): an A60 crown (A60 Black, the composition held out of
training, Fig. 7 of the paper) in an A30 disk, two load-unload cycles.
The earlier one-cycle cases A95crown and A30crown (a first design, not used in the paper) can still be run with
--mapping.

Model
  coin       D = 40 mm, 2 mm thick, from geometry/columbia_crown_round.png (447 x 447 RGB: blue disk, white crown,
             white background). The disk is fitted from the blue pixels (centre (223.5, 223.5) px, radius 213.5 px =
             20 mm). A point is crown if its pixel is nearer white than the logo blue and r < 19 mm (the background is
             white too); every other point inside the circle is disk.
  materials  MAPPINGS: "A60crown" = white crown A60 (stiff) in a blue A30 disk (soft), the main case (A60: every branch
             at its P = 86.8, like any composition, ls_models.p_of; 27 Dec 2026: the former branch A of A60, the energy
             mixture 0.5 A50 + 0.5 A70, was removed); "A95crown" = A95 crown in an A30 disk; "A30crown" = the swap
             (soft crown in a stiff A95 disk).
  2D         plane stress (a thin coin loaded in its plane, t / D = 0.05): the FE core as validated. The out-of-plane
             stretch lam3 = 1 / det F2 is the thickness change, so the coin can be drawn in 3D afterwards (surface
             relief t0 lam3). A 3D solid model would need a mixed u-p (or F-bar) formulation for incompressibility
             (Q1 displacement elements lock), 3 x 3 tensor functions and a new validation; not now.
  half       the crown and the load are mirror-symmetric about the vertical diameter (mirror IoU of the crown pixels
             0.992): the half x >= 0 is modelled with u1 = 0 on x = 0. Every element samples the logo at its points
             and at their mirror images, so the map is exactly symmetric. The full coin is the mirror image.
  mesh       body-fitted O-grid: a Cartesian core [0, R/2] x [-R/2, R/2] of n x 2n squares and three curved blocks
             (top n x n, side 2n x n, bottom n x n) out to the circle; 6 n^2 Q1 elements (n = 20: 2400 elements, edges
             0.29-0.79 mm, angles 48-135 deg). Each element takes the majority class of 6 x 6 samples (and mirrors).
  platens    two rigid flat platens, frictionless (Signorini contact), by a primal active set over the rim nodes with
             |y| > R sin 20 deg: a free rim node enters when it crosses the platen plane by more than PEN_TOL, an active
             node leaves when its reaction turns tensile; the step is re-solved until the set no longer changes. The
             bottom platen is fixed at y = -R and its apex node is pinned (u2 = 0: the only bilateral support, it
             removes the rigid-body translation); the top platen moves down by g(t).
  program    PROGRAMS: load-unload cycles of the diametral strain eps_d = g / D at 0.01 /s (the engineering clock).
             A60crown: two load-unload cycles at a diametral strain rate of 0.01 /s, to 6 % and then 12 %, each
             unloaded to zero force (lift-off of the top platen) and followed by 60 s at zero force. A95crown: one
             cycle to 0.12; A30crown: one cycle to 0.06 (every case keeps every Gauss point well inside the calibrated
             range, see ENVELOPE). Each leg follows fem_core.load_program (steps of DEPS, graded from 1e-3 s by 1.25
             after each start of contact and each reversal); the unloading stops at lift-off (the active set of the
             top platen empties; located by bisection); then the platen is withdrawn and the coin recovers freely for
             60 s (steps from 1e-3 s growing by 1.25 up to HOLD_HMAX). A later cycle starts with the platen back at its
             initial position (g = 0): it comes down at the same rate while the coin keeps recovering, the step in
             which it meets the coin is cut back by bisection to the first contact, and the loading leg starts there.
             SDIRK2 with 8 substeps per step (the validated setting).
  energy     dissipation per Gauss point and branch and the global balance W_ext = int F dg = int (psi + D) dV, as in
             fem_lion.py (frictionless platens, the pin and the symmetry line do no work).

Outputs (fem/results/ unless --out): crown_<case>.npz (fields at the frames), crown_<case>_force.csv (one row per step),
crown_<case>_log.txt. <case> = <mapping>_<spring>_<mesh>[_<suffix>], e.g. A60crown_NODE_m20. Steps and frames carry
their cycle number; key frames (peak, lift_off, end of each cycle) also hold the Gauss-point fields.

Usage (from loading_scenarios/fem):
  py -3.13 -B fem_crown.py --mapping A60crown --spring NODE                (the run of the video, mesh m20)
  py -3.13 -B fem_crown.py --mapping A60crown --spring AB                  (AB springs; also the other mappings)
  py -3.13 -B fem_crown.py --mapping A60crown --spring AB --mesh m10       (coarse-mesh smoke test, about 5 min)
  py -3.13 -B fem_crown.py ... --pilot 3                                   (3 steps, no output)
  py -3.13 -B fem_crown.py ... --stop peak --replay NODE --out DIR         (loading leg only: strain-range pilot)
  py -3.13 -B fem_crown.py --preview [--pilot-dir DIR]                     (../figures/fem/crown_preview.png; needs
                                                                           fem_figures.py, not in the repository)
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

RESULTS = HERE / "results"
FIGS = HERE.parent / "figures" / "fem"
CROWN_PNG = HERE / "geometry" / "columbia_crown_round.png"

# ---- coin, load ----------------------------------------------------------------------------------------------------
D = 40.0                    # mm, coin diameter
R = 0.5 * D
THICK = 2.0                 # mm; forces in N for this thickness (the half model carries half of the coin's force)
RATE = 0.01                 # /s, d eps_d / dt with eps_d = g / D (engineering clock of the diametral strain)
# Peak diametral strain per mapping, chosen on the AB loading pilots so that the
# most strained Gauss point stays near 0.6 of the calibrated range (ENVELOPE below): A95 crown 0.58 at 0.12 (0.73 at
# 0.15); A30 crown 0.67 at 0.06 (0.85 at 0.08, 1.01 at 0.10: its A30 arches leave the tension data).
# Load program: the peak diametral strain of each load-unload cycle. A60crown: two cycles, to 0.06 and then to 0.12,
# each unloaded at the same rate to zero force (lift-off of the top platen) and followed by HOLD s at zero force; the
# second cycle starts with the platen back at its initial position, which meets the recovered coin on its way down.
PROGRAMS = {"A95crown": (0.12,), "A30crown": (0.06,), "A60crown": (0.06, 0.12)}
EPS_MAX = {m: max(p) for m, p in PROGRAMS.items()}
EPS_FLOOR = -0.02           # the unloading leg is built down to here; it stops at lift-off
DEPS = 0.0025               # regular step of eps_d (48 steps to 0.12, 0.1 mm of platen motion)
HOLD = 60.0                 # s of free recovery after lift-off
HOLD_H0, HOLD_RATIO, HOLD_HMAX = 1e-3, 1.25, 2.0     # (5 s in the one-cycle runs of 25 Nov)
FRAME_DT = 0.5              # s, frame spacing in the loading, unloading and approach (the recovery: every 2nd step)
CORE = 0.5                  # half-size of the O-grid core / R
MESHES = {"m20": 20, "m10": 10, "m28": 28}       # n -> 6 n^2 elements (2400, 600, 4704)
SAMPLES = 6                 # samples per element side for the material map
CAND_DEG = 20.0             # contact candidates: rim nodes with |y| > R sin(CAND_DEG)
PEN_TOL = 1e-4              # mm: a free rim node beyond the platen plane by more than this enters the contact
REL_TOL = 1e-9              # x fe.f_scale [N]: an active node whose reaction is tensile beyond this leaves
MAX_AS = 12                 # active-set iterations per step
LIFT_BISECT = 6             # halvings of the unloading step in which the platen loses the coin (1/64 of a step)
CROWN_RMAX = R - 1.0        # mm: white pixels farther out are the background

# logo colours (the PNG's blue disk and white crown) and the composition of each class
CLASSES = ("disk", "crown")
LOGO_RGB = {"disk": (30, 79, 145), "crown": (255, 255, 255)}
MAPPINGS = {"A95crown": {"disk": "A30 Black", "crown": "A95 Grey"},
            "A30crown": {"disk": "A95 Grey", "crown": "A30 Black"},
            "A60crown": {"disk": "A30 Black", "crown": "A60 Black"}}
ORDER = ("A30 Black", "A50 Black", "A60 Black", "A70 Black", "A85 Grey", "A95 Grey")
SHORT = {"A30 Black": "A30", "A50 Black": "A50", "A60 Black": "A60", "A70 Black": "A70", "A85 Grey": "A85",
         "A95 Grey": "A95"}

# Calibrated range: true (log) strain reached by the data each material was trained on or checked against.
#   compression  the uniaxial-compression training curves (0.001-0.5 /s): largest I1 of branch A over the 4 curves
#                (../results/convexity.csv, I1e_train_max: A30 6.048, A70 6.458, A95 6.330) as a uniaxial compression
#                true strain, lam^2 + 2 / lam = I1;
#   plane_strain the 23 Nov plane-strain data (0.01 and 0.001 /s) and tension the 23 Nov tension data (0.01 /s, three
#                print orientations): their largest true strain (A95 tension 0.24-0.27 -> 0.24).
# A60 Black was not trained: compression = the deepest of its eight test curves (Fig. 7 of the paper, A60black.xlsx,
# lambda 0.325); it has no plane-strain or tension test, so those two take the values of A70, the nearest composition
# tested in both (the smaller range of the two neighbours with such data: the check errs on the safe side).
ENVELOPE = {"A30 Black": dict(compression=1.088, plane_strain=0.69, tension=0.61),
            "A60 Black": dict(compression=1.123, plane_strain=0.48, tension=0.38),
            "A70 Black": dict(compression=1.157, plane_strain=0.48, tension=0.38),
            "A95 Grey": dict(compression=1.136, plane_strain=0.39, tension=0.24)}
RATE_TRAIN_MAX = 0.5        # /s, fastest training rate


# ======================================================================================================================
# Geometry
# ======================================================================================================================
def logo():
    """Pixel classes of the logo (0 disk blue, 1 crown white; rows from the top) and the fitted disk (row and column
    of the centre in pixel-edge coordinates, radius in pixels)."""
    from PIL import Image
    a = np.asarray(Image.open(CROWN_PNG).convert("RGB")).astype(float)
    blue = (a[..., 2] - a[..., 0]) > 60.0
    rows, cols = np.where(blue)
    cy, cx = 0.5 * (rows.min() + rows.max() + 1), 0.5 * (cols.min() + cols.max() + 1)
    rpx = 0.25 * ((rows.max() - rows.min() + 1) + (cols.max() - cols.min() + 1))
    ref = np.array([LOGO_RGB[c] for c in CLASSES], float)
    cls = ((a[..., None, :] - ref) ** 2).sum(-1).argmin(-1)
    return cls, (cy, cx, rpx)


def classify(x, y, lg):
    """Class (0 disk, 1 crown) of the points (x, y) [mm, origin at the centre, y up]."""
    cls, (cy, cx, rpx) = lg
    s = rpx / R
    col = np.clip(np.floor(cx + np.asarray(x) * s).astype(int), 0, cls.shape[1] - 1)
    row = np.clip(np.floor(cy - np.asarray(y) * s).astype(int), 0, cls.shape[0] - 1)
    return np.where(np.hypot(x, y) < CROWN_RMAX, cls[row, col], 0)


def ogrid_half_disk(n, core=CORE):
    """O-grid of the half disk x >= 0 (radius R): core [0, a] x [-a, a] (a = core R) with n x 2n squares; top, side and
    bottom blocks (n x n, 2n x n, n x n) whose node lines run straight from the core edge to equally spaced points of
    the circle. Returns (nodes (N, 2), Q1 connectivity (E, 4), counter-clockwise)."""
    a = core * R
    s, s2, rho = np.linspace(0, 1, n + 1), np.linspace(0, 1, 2 * n + 1), np.linspace(0, 1, n + 1)

    def block(pin, pout):
        return (1 - rho)[None, :, None] * pin[:, None, :] + rho[None, :, None] * pout[:, None, :]

    def arc(th_deg):
        th = np.deg2rad(th_deg)
        return R * np.stack([np.cos(th), np.sin(th)], -1)
    blocks = [np.stack(np.meshgrid(a * s, np.linspace(-a, a, 2 * n + 1), indexing="ij"), -1),
              block(np.stack([a * s, np.full_like(s, a)], -1), arc(90.0 - 45.0 * s)),
              block(np.stack([np.full_like(s2, a), -a + 2 * a * s2], -1), arc(-45.0 + 90.0 * s2)),
              block(np.stack([a * s, np.full_like(s, -a)], -1), arc(-90.0 + 45.0 * s))]
    pts, quads, off = [], [], 0
    for B in blocks:
        ni, nj = B.shape[:2]
        pts.append(B.reshape(-1, 2))
        idx = off + np.arange(ni * nj).reshape(ni, nj)
        quads.append(np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4))
        off += ni * nj
    pts, quads = np.concatenate(pts), np.concatenate(quads)
    _, inv = np.unique(np.round(pts, 7), axis=0, return_inverse=True)
    inv = inv.ravel()
    X = np.zeros((inv.max() + 1, 2))
    cnt = np.zeros(len(X))
    np.add.at(X, inv, pts)
    np.add.at(cnt, inv, 1.0)
    X /= cnt[:, None]
    X[np.abs(X[:, 0]) < 1e-9, 0] = 0.0
    conn = inv[quads]
    xy = X[conn]
    area = 0.5 * np.sum(xy[..., 0] * np.roll(xy[..., 1], -1, 1) - np.roll(xy[..., 0], -1, 1) * xy[..., 1], 1)
    conn[area < 0] = conn[area < 0][:, ::-1]
    return X, conn


def element_samples(X, conn, k=SAMPLES):
    """k x k sample points of every element (E, k^2, 2) through the bilinear map."""
    g = (np.arange(k) + 0.5) / k * 2.0 - 1.0
    xi, eta = (v.ravel() for v in np.meshgrid(g, g))
    N = 0.25 * np.stack([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)], -1)
    return np.einsum("sa,eai->esi", N, X[conn])


def coin_layout(mesh, mapping):
    """(X, conn, class per element, materials, material index per element, node sets and info)."""
    n = MESHES[mesh]
    X, conn = ogrid_half_disk(n)
    lg = logo()
    xy = element_samples(X, conn)
    frac = 0.5 * (classify(xy[..., 0], xy[..., 1], lg).mean(1) + classify(-xy[..., 0], xy[..., 1], lg).mean(1))
    cls_e = (frac > 0.5).astype(int)
    mp = MAPPINGS[mapping]
    mats = sorted({mp[c] for c in CLASSES}, key=ORDER.index)
    mat_e = np.array([mats.index(mp[CLASSES[c]]) for c in cls_e])
    r = np.hypot(X[:, 0], X[:, 1])
    rim = np.where(np.abs(r - R) < 1e-9)[0]
    sym = np.where(X[:, 0] == 0.0)[0]
    apex_top = int(sym[np.argmax(X[sym, 1])])
    apex_bot = int(sym[np.argmin(X[sym, 1])])
    ylim = R * math.sin(math.radians(CAND_DEG))
    cand_top = np.array(sorted(i for i in rim if X[i, 1] > ylim), int)
    cand_bot = np.array(sorted(i for i in rim if X[i, 1] < -ylim and i != apex_bot), int)
    rim = rim[np.argsort(np.arctan2(X[rim, 1], X[rim, 0]))]
    edges = np.linalg.norm(X[conn] - np.roll(X[conn], -1, 1), axis=2)
    info = dict(n=n, mesh=mesh, mapping=mapping, map=mp, rim=rim, sym=sym, apex_top=apex_top, apex_bot=apex_bot,
                cand_top=cand_top, cand_bot=cand_bot, edge_min=float(edges.min()), edge_max=float(edges.max()),
                crown_frac=float(cls_e.mean()), logo_disk=lg[1])
    return X, conn, cls_e, mats, mat_e, info


# ======================================================================================================================
# Strain state against the calibrated range
# ======================================================================================================================
def principal_log(F):
    """Principal log strains (eps_a >= eps_b >= eps_c; the third is the thickness, eps_33 = -(eps_1 + eps_2)), the mode
    m = 3 eps_b / (eps_a - eps_c) (-1 uniaxial tension, 0 plane strain, +1 uniaxial compression = equibiaxial
    tension), the equivalent log strain sqrt(2/3 eps:eps) and I1, per Gauss point."""
    b = np.einsum("gij,gkj->gik", F, F)
    m, r = 0.5 * (b[:, 0, 0] + b[:, 1, 1]), np.sqrt((0.5 * (b[:, 0, 0] - b[:, 1, 1])) ** 2
                                                     + (0.5 * (b[:, 0, 1] + b[:, 1, 0])) ** 2)
    e1, e2 = 0.5 * np.log(m + r), 0.5 * np.log(np.maximum(m - r, 1e-300))
    E = np.sort(np.stack([e1, e2, -(e1 + e2)], 1), 1)[:, ::-1]
    span = E[:, 0] - E[:, 2]
    mode = np.where(span > 1e-12, 3.0 * E[:, 1] / np.maximum(span, 1e-300), 0.0)
    eeq = np.sqrt(2.0 / 3.0 * (E ** 2).sum(1))
    return E, mode, eeq, np.exp(2.0 * E).sum(1)


def envelope_eeq(material, mode):
    """Largest equivalent log strain of the calibrated range at a mode m: linear between uniaxial tension (m = -1),
    plane strain (m = 0, eps_eq = 2 / sqrt 3 eps) and uniaxial compression (m = +1)."""
    e = ENVELOPE[material]
    pts = np.array([e["tension"], 2.0 / math.sqrt(3.0) * e["plane_strain"], e["compression"]])
    return np.interp(mode, [-1.0, 0.0, 1.0], pts)


def log_rate(Fa, Fb, dt):
    """Equivalent log strain rate sqrt(2/3 d:d) of the step Fa -> Fb (incremental log stretch over dt)."""
    dF = np.einsum("gij,gjk->gik", Fb, np.linalg.inv(Fa))
    e, _, eeq, _ = principal_log(dF)
    return eeq / max(dt, 1e-300)


def envelope_stats(F, mat_gp, mats, Fa=None, dt=None):
    """Per material: (largest tensile eps_a, largest compressive -eps_c, largest eps_eq / envelope(mode), 99th
    percentile of that ratio, largest I1 - 3, largest equivalent log strain rate)."""
    E, mode, eeq, I1 = principal_log(F)
    rate = log_rate(Fa, F, dt) if Fa is not None else np.zeros(len(F))
    out = np.zeros((len(mats), 6))
    for k, m in enumerate(mats):
        sel = mat_gp == k
        if not sel.any():
            continue
        ratio = eeq[sel] / envelope_eeq(m, mode[sel])
        out[k] = (E[sel, 0].max(), -E[sel, 2].min(), ratio.max(), np.percentile(ratio, 99), (I1[sel] - 3).max(),
                  rate[sel].max())
    return out


ENV_NAMES = ("eps_tension_max", "eps_compression_max", "eeq_over_envelope_max", "eeq_over_envelope_p99", "I1m3_max",
             "rate_max")


# ======================================================================================================================
# The run: platens (active set), load, unload to lift-off, free recovery
# ======================================================================================================================
class CoinRun:
    def __init__(self, fe, info, log, FC, FL, peaks, deps=DEPS, gp_frames=False, pilot=0, stop=None,
                 keep_U=False, max_cut=4):
        self.fe, self.info, self.log, self.FC, self.FL = fe, info, log, FC, FL
        self.X = fe.X
        self.peaks, self.deps = tuple(float(p) for p in peaks), deps
        self.eps_max = max(self.peaks)
        self.cycle, self.cycles = 1, []
        self.gp_frames, self.pilot, self.stop, self.keep_U, self.max_cut = gp_frames, pilot, stop, keep_U, max_cut
        self.apex_top, self.apex_bot = info["apex_top"], info["apex_bot"]
        self.cand_top = [int(i) for i in info["cand_top"]]
        self.cand_bot = [int(i) for i in info["cand_bot"]]
        self.base_fixed = np.concatenate([2 * info["sym"], [2 * self.apex_bot + 1]]).astype(int)
        self.act_top, self.act_bot = frozenset([self.apex_top]), frozenset()
        self.top_on = True
        self.rel_tol = REL_TOL * fe.f_scale
        self.qfn, self.psifn = FL.make_branch_fn(fe.table)
        self.QI = FL.QI
        self.w_gp = np.asarray(fe._wdet).reshape(-1)
        self.ne = fe.ne
        self.steps, self.frames, self.U_hist, self.env_hist = [], [], [], []
        self.U = np.zeros(2 * fe.n)
        self.state = fe.init_state()
        self.D = np.zeros((fe.ngp, 2))
        self.t, self.g, self.Wext, self.Wplaten, self.F = 0.0, 0.0, 0.0, 0.0, 0.0
        self.f_prev = np.zeros(2 * fe.n)
        self.dU_prev, self.dg_prev = None, None
        self.T0 = time.perf_counter()

    # ---- platens -----------------------------------------------------------------------------------------------------
    def constraints(self, g, act_top, act_bot):
        top, bot = np.array(sorted(act_top), int), np.array(sorted(act_bot), int)
        fixed = np.concatenate([self.base_fixed, 2 * top + 1, 2 * bot + 1]).astype(int)
        vals = np.concatenate([np.zeros(len(self.base_fixed)), (R - g) - self.X[top, 1], -R - self.X[bot, 1]])
        return fixed, vals

    def solve_contact(self, U, state, ta, tb, gb, pred, act_top, act_bot):
        """One step with the active set: re-solved until no rim node penetrates a platen and no active node pulls."""
        guess, hist, n_newton, seen = U + pred, [], 0, set()
        for k in range(MAX_AS):
            fixed, vals = self.constraints(gb, act_top, act_bot)
            Un, st, f, inf, it = self.fe.solve_step(guess, U, state, tb - ta, fixed, vals, history=hist)
            n_newton += it + 1
            y = self.X[:, 1] + Un[1::2]
            add_t = [int(i) for i in self.cand_top if i not in act_top and y[i] > R - gb + PEN_TOL] if self.top_on \
                else []
            rem_t = [i for i in act_top if f[2 * i + 1] > self.rel_tol]
            add_b = [int(i) for i in self.cand_bot if i not in act_bot and y[i] < -R - PEN_TOL]
            rem_b = [i for i in act_bot if f[2 * i + 1] < -self.rel_tol]
            res = dict(U=Un, state=st, f=f, inf=inf, it=n_newton, as_it=k + 1, hist=hist, act_top=act_top,
                       act_bot=act_bot, ok=True)
            if not (add_t or rem_t or add_b or rem_b):
                return res
            seen.add((act_top, act_bot))
            new = (frozenset((set(act_top) - set(rem_t)) | set(add_t)),
                   frozenset((set(act_bot) - set(rem_b)) | set(add_b)))
            if new in seen or k == MAX_AS - 1:
                pen = max([y[i] - (R - gb) for i in add_t] + [-R - y[i] for i in add_b] + [0.0])
                pull = max([f[2 * i + 1] for i in rem_t] + [-f[2 * i + 1] for i in rem_b] + [0.0])
                self.log(f"      active set {'cycles' if new in seen else 'not settled'} at t {tb:.4f} s: accepted "
                         f"with penetration {pen:.2e} mm, tensile reaction {pull:.2e} N")
                res["ok"] = False
                return res
            act_top, act_bot = new
            guess = Un
        raise AssertionError("unreachable")

    def solve_interval(self, U, state, ta, tb, ga, gb, pred, act_top, act_bot, depth=0):
        """Accepted sub-steps covering [ta, tb] (a step whose Newton fails is halved, at most max_cut times)."""
        try:
            r = self.solve_contact(U, state, ta, tb, gb, pred, act_top, act_bot)
            r.update(ta=ta, tb=tb, ga=ga, gb=gb, depth=depth)
            return [r]
        except RuntimeError as err:
            self.log(f"      Newton failed on [{ta:.4f}, {tb:.4f}] s (depth {depth}): {err}; halving")
            if depth >= self.max_cut:
                raise
        tm, gm = 0.5 * (ta + tb), 0.5 * (ga + gb)
        first = self.solve_interval(U, state, ta, tm, ga, gm, 0.5 * pred, act_top, act_bot, depth + 1)
        U1, s1 = first[-1]["U"], first[-1]["state"]
        return first + self.solve_interval(U1, s1, tm, tb, gm, gb, U1 - U, first[-1]["act_top"],
                                           first[-1]["act_bot"], depth + 1)

    # ---- bookkeeping -------------------------------------------------------------------------------------------------
    def q_at(self, U, state):
        F = self.FL.gauss_F(self.fe, U)
        return F, np.asarray(self.qfn(self.FC.jnp.asarray(F), self.FC.jnp.asarray(state), self.fe._prm))

    def forces(self, f, act_top, act_bot):
        top, bot = np.array(sorted(act_top), int), np.array(sorted(act_bot), int)
        Ft = -float(f[2 * top + 1].sum()) if len(top) else 0.0
        Fb = (float(f[2 * bot + 1].sum()) if len(bot) else 0.0) + float(f[2 * self.apex_bot + 1])
        return Ft, Fb

    def heights(self, U):
        y = self.X[:, 1] + U[1::2]
        rim = self.info["rim"]
        return (float(y[self.apex_top] - y[self.apex_bot]), float(y[rim].max() - y[rim].min()))

    def commit(self, subs, phase):
        for s in subs:
            dt = s["tb"] - s["ta"]
            F_prev = self.last["F_gp"]
            F_gp, qv = self.q_at(s["U"], s["state"])
            d_new = qv[:, [self.QI["d_B"], self.QI["d_C"]]]
            self.D = self.D + 0.5 * dt * (self.d_prev + d_new)
            self.d_prev = d_new
            Ft, Fb = self.forces(s["f"], s["act_top"], s["act_bot"])
            # external work, trapezoid over every dof (the free dofs carry no force at equilibrium): it includes the
            # rim nodes that meet a platen inside the step, which the platen force x g(t) alone would miss
            self.Wext += 0.5 * float(np.dot(self.f_prev + s["f"], s["U"] - self.U))
            self.Wplaten += 0.5 * (self.F + Ft) * (s["gb"] - s["ga"])
            self.f_prev = s["f"]
            self.U, self.state, self.t, self.g, self.F = s["U"], s["state"], s["tb"], s["gb"], Ft
            self.act_top, self.act_bot = s["act_top"], s["act_bot"]
            H_apex, H_max = self.heights(self.U)
            top = np.array(sorted(self.act_top), int)
            xc = float((self.X[top, 0] + self.U[2 * top]).max()) if len(top) else 0.0
            inf = s["inf"]
            rec = dict(t=self.t, g=self.g, eps=self.g / D, F=Ft, F_bottom=Fb, phase=phase, cycle=self.cycle,
                       newton=int(s["it"]),
                       as_it=int(s["as_it"]), as_ok=int(s["ok"]), depth=int(s["depth"]), n_top=len(self.act_top),
                       n_bot=len(self.act_bot), contact_half_width=xc, H_apex=H_apex, H_max=H_max,
                       hist=[h[0] for h in s["hist"]], tol=s["hist"][-1][1] if s["hist"] else float("nan"),
                       wall=time.perf_counter() - self.T0, Wext=self.Wext, Wplaten=self.Wplaten)
            for j, name in enumerate(self.FC.INFO_NAMES):
                rec[name] = float(inf[:, j].max())
            if self.fe.table.spring == "AB":
                rec["clamp_B"] = int((inf[:, 4] > self.FC.XCHAIN_MAX).sum())
                rec["clamp_C"] = int((inf[:, 5] > self.FC.XCHAIN_MAX).sum())
            nm = len(self.fe.table.materials)
            rec["xB_by_mat"] = [float(inf[self.fe.mat_gp == k, 4].max()) for k in range(nm)]
            rec["xC_by_mat"] = [float(inf[self.fe.mat_gp == k, 5].max()) for k in range(nm)]
            env = envelope_stats(F_gp, self.fe.mat_gp, self.fe.table.materials, F_prev, dt)
            rec["env"] = env
            self.steps.append(rec)
            self.last = dict(F_gp=F_gp, q=qv)
            if self.keep_U:
                self.U_hist.append(self.U.copy())

    def frame(self, kind):
        F_gp, qv = self.last["F_gp"], self.last["q"]
        FL, jnp = self.FL, self.FC.jnp
        ps = np.asarray(self.psifn(jnp.asarray(F_gp), jnp.asarray(self.state), self.fe._prm))
        E, mode, eeq, _ = principal_log(F_gp)
        det = F_gp[:, 0, 0] * F_gp[:, 1, 1] - F_gp[:, 0, 1] * F_gp[:, 1, 0]
        s1 = FL.principal_max(qv[:, 0], qv[:, 1], qv[:, 2])
        s2 = qv[:, 0] + qv[:, 1] - s1
        ratio = eeq / envelope_eeq_gp(self.fe, mode)
        el = lambda v: v.reshape(self.ne, 4).mean(1).astype(np.float32)  # noqa: E731
        contact = np.zeros(self.fe.n, np.uint8)
        contact[sorted(self.act_top)] = 1
        contact[sorted(self.act_bot)] = 2
        e = dict(step=len(self.steps), t=self.t, g=self.g, eps=self.g / D, F=self.F, kind=kind, cycle=self.cycle,
                 U=self.U.astype(np.float32), contact=contact[self.info["rim"]],
                 E_psi=float((ps * self.w_gp[:, None]).sum()), E_psi_br=(ps * self.w_gp[:, None]).sum(0),
                 E_D=(self.D * self.w_gp[:, None]).sum(0), Wext=self.Wext,
                 e1_e=el(FL.log_strain_max(F_gp)), emin_e=el(E[:, 2]), eeq_e=el(eeq), mode_e=el(mode),
                 env_e=el(ratio), lam3_e=el(1.0 / det), s1_e=el(s1), s2_e=el(s2), DB_e=el(self.D[:, 0]),
                 DC_e=el(self.D[:, 1]), lvB_e=el(FL.viscous_log_max(self.state, 0)),
                 lvC_e=el(FL.viscous_log_max(self.state, 1)), I1eB_e=el(qv[:, self.QI["I1e_B"]]),
                 I1eC_e=el(qv[:, self.QI["I1e_C"]]))
        if self.gp_frames or kind in KEY_FRAMES:
            e.update(sigma_gp=qv[:, 0:3].astype(np.float32), state_gp=self.state.astype(np.float32),
                     D_gp=self.D.astype(np.float32), F_gp=F_gp.reshape(-1, 4).astype(np.float32))
        if kind in KEY_FRAMES:
            e.update(psi_gp=ps.astype(np.float32), sigB_gp=qv[:, 3:6].astype(np.float32),
                     sigC_gp=qv[:, 6:9].astype(np.float32), tau_gp=qv[:, 9:11].astype(np.float32),
                     I1e_gp=qv[:, 15:17].astype(np.float32))
        self.frames.append(e)

    def predictor(self, dg, hold=False):
        if self.dU_prev is None:
            return np.zeros_like(self.U)
        if hold:
            return self.dU_prev
        if not self.dg_prev:
            return np.zeros_like(self.U)
        return (dg / self.dg_prev) * self.dU_prev

    def advance(self, tb, gb, phase):
        U0, g0 = self.U, self.g
        pred = self.predictor(gb - self.g, hold=(phase == "recovery"))
        subs = self.solve_interval(self.U, self.state, self.t, tb, self.g, gb, pred, self.act_top, self.act_bot)
        if phase == "unload" and self.act_top and not subs[-1]["act_top"]:
            subs = self.locate_lift_off(subs, tb, gb, pred)
        self.commit(subs, phase)
        self.dU_prev = self.U - U0
        self.dg_prev = self.g - g0 if phase != "recovery" else 0.0

    def locate_lift_off(self, subs_full, tb, gb, pred):
        """The top platen loses the coin inside [t, tb]: bisect the step fraction (LIFT_BISECT halvings, from the
        committed start) for the last state with contact; returns the sub-steps up to it and the rest of the step."""
        ta, ga, U, st = self.t, self.g, self.U, self.state
        lo, hi, best = 0.0, 1.0, None
        for _ in range(LIFT_BISECT):
            s = 0.5 * (lo + hi)
            sub = self.solve_interval(U, st, ta, ta + s * (tb - ta), ga, ga + s * (gb - ga), s * pred, self.act_top,
                                      self.act_bot)
            if sub[-1]["act_top"]:
                lo, best = s, sub
            else:
                hi = s
        if best is None:
            return subs_full
        last = best[-1]
        rest = self.solve_interval(last["U"], last["state"], last["tb"], tb, last["gb"], gb,
                                   (1.0 - lo) / lo * (last["U"] - U), last["act_top"], last["act_bot"])
        self.lift_bracket = (ga + lo * (gb - ga), ga + hi * (gb - ga))
        return best + rest

    def progress(self, k, n, phase):
        s = self.steps[-1]
        self.log(f"   cycle {self.cycle} step {k}/{n} ({phase}): t {self.t:.3f} s, eps_d {self.g / D:.4f}, F {2 * self.F:.5g} N (coin), "
                 f"contact nodes {s['n_top']}/{s['n_bot']}, Newton {s['newton']} in {s['as_it']} set(s), x_C "
                 f"{s['x_C']:.6f}, wall {s['wall']:.0f} s")

    # ---- the program -----------------------------------------------------------------------------------------------
    def top_y(self, U):
        """Height [mm] of the highest top contact candidate."""
        idx = np.asarray(self.cand_top, int)
        return float((self.X[idx, 1] + U[2 * idx + 1]).max())

    def approach(self):
        """Start of a later cycle: the platen comes down from its initial position (g = 0) at the test rate while the
        coin, free on top, keeps recovering (steps of at most the regular one, each ending where the platen would meet
        the present top). The step in which the coin's top reaches the platen is cut back by bisection (LIFT_BISECT
        halvings) to its last free state; the loading leg starts there. Returns the number of free steps."""
        v, h_reg = RATE * D, self.deps / RATE
        self.top_on, self.dU_prev = False, None
        zero, n = np.zeros_like(self.U), 0
        while True:
            gap = (R - self.g) - self.top_y(self.U)
            if gap <= PEN_TOL:
                break
            dt, ta, ga = min(h_reg, gap / v), self.t, self.g
            subs = self.solve_interval(self.U, self.state, ta, ta + dt, ga, ga + v * dt, zero, frozenset(),
                                       self.act_bot)
            touched = self.top_y(subs[-1]["U"]) > R - (ga + v * dt) + PEN_TOL
            if touched:                                   # the coin's top rose into the platen within the step
                lo, hi, best = 0.0, 1.0, None
                for _ in range(LIFT_BISECT):
                    s = 0.5 * (lo + hi)
                    sub = self.solve_interval(self.U, self.state, ta, ta + s * dt, ga, ga + s * v * dt, zero,
                                              frozenset(), self.act_bot)
                    if self.top_y(sub[-1]["U"]) > R - (ga + s * v * dt) + PEN_TOL:
                        hi = s
                    else:
                        lo, best = s, sub
                if best is None:
                    break
                subs = best
            self.commit(subs, "approach")
            n += 1
            if touched:
                break
        self.top_on, self.dU_prev, self.dg_prev = True, None, None
        return n

    def hold(self):
        """HOLD s at zero force: the top platen is withdrawn and the coin recovers freely (steps from HOLD_H0 growing by
        HOLD_RATIO up to HOLD_HMAX; a frame every second step and at the end)."""
        self.top_on = False
        self.dU_prev = None
        t0 = self.t
        hs, tot, h = [], 0.0, HOLD_H0
        while tot + h < HOLD - 1e-9:
            hs.append(h)
            tot += h
            h = min(h * HOLD_RATIO, HOLD_HMAX)
        hs.append(HOLD - tot)
        if hs[-1] < 0.5 * hs[-2]:
            hs[-2] += hs.pop()
        th = t0 + np.cumsum(hs)
        th[-1] = t0 + HOLD
        for j, tb in enumerate(th):
            self.advance(tb, self.g, "recovery")
            if j % 2 == 1 or j == len(th) - 1:
                self.frame("end" if j == len(th) - 1 else "recovery")
            if j % 10 == 0:
                s = self.steps[-1]
                self.log(f"   recovery step {j + 1}/{len(th)}: t {self.t:.3f} s, coin height {s['H_apex']:.5f} mm "
                         f"(diametral strain {1 - s['H_apex'] / D:.5f}), Newton {s['newton']}, wall {s['wall']:.0f} s")

    def run_cycle(self, eps_pk):
        """One cycle: (after the first, the approach from g = 0), loading at RATE to the peak eps_pk, unloading at RATE to
        lift-off, HOLD s of free recovery. False when a pilot or --stop peak ends the run."""
        FC, log, c = self.FC, self.log, self.cycle
        rec = dict(cycle=c, eps_peak=eps_pk, t_start=self.t)
        self.lift_bracket = None
        if c > 1:
            self.g = 0.0                                  # the platen is back at its initial position
            n_free = self.approach()
            log(f"   cycle {c}: the platen, back at g = 0, meets the coin at t {self.t:.4f} s, eps_d {self.g / D:.6f} "
                f"({n_free} free step(s); coin height {self.heights(self.U)[0]:.5f} mm)")
        rec.update(t_contact=self.t, eps_contact=self.g / D)
        lam, t, ends = FC.load_program([1.0 - self.g / D, 1.0 - eps_pk, 1.0 - EPS_FLOOR], RATE, dlam=self.deps)
        t = self.t + t
        g_prog = (1.0 - lam) * D
        k_peak = int(ends[1])
        self.program.append(dict(t=t, g=g_prog, k_peak=k_peak, cycle=c))
        next_frame = math.floor(self.t / FRAME_DT + 1e-9) * FRAME_DT + FRAME_DT
        for k in range(1, len(t)):
            phase = "load" if k <= k_peak else "unload"
            self.advance(t[k], g_prog[k], phase)
            self.n_done += 1
            if phase == "unload" and not self.act_top:
                self.frame("lift_off")
                s2 = self.steps[-2]                                  # the last sub-step with contact
                g_lo, g_hi = self.lift_bracket or (s2["g"], self.g)
                log(f"   cycle {c}: lift-off in step {k}: last contact at eps_d {s2['eps']:.6f} (F {2 * s2['F']:.4g} N), "
                    f"free at {g_hi / D:.6f} (bisection, {LIFT_BISECT} halvings); the step ends at {self.g / D:.5f}; coin "
                    f"height {self.steps[-1]['H_apex']:.5f} mm (apex to apex), {self.steps[-1]['H_max']:.5f} mm (rim "
                    f"extent); wall {time.perf_counter() - self.T0:.0f} s")
                rec.update(t_liftoff=self.t, g_liftoff=0.5 * (g_lo + g_hi))
                break
            if k == k_peak:
                self.frame("peak")
                rec.update(t_peak=self.t, F_peak=self.F)
                next_frame = math.floor(self.t / FRAME_DT + 1e-9) * FRAME_DT + FRAME_DT
                log(f"   cycle {c} peak: t {self.t:.3f} s, eps_d {self.g / D:.4f}, F {2 * self.F:.5g} N (coin), contact "
                    f"half-width {self.steps[-1]['contact_half_width']:.3f} mm, wall {time.perf_counter() - self.T0:.0f} s")
                if self.stop == "peak":
                    return False
            elif self.t >= next_frame - 1e-9:
                self.frame(phase)
                next_frame = math.floor(self.t / FRAME_DT + 1e-9) * FRAME_DT + FRAME_DT
            if k % 10 == 0 or self.pilot:
                self.progress(k, len(t) - 1, phase)
            if self.pilot and self.n_done >= self.pilot:
                return False
        else:
            raise RuntimeError(f"cycle {c}: the top platen did not lose contact on the unloading leg")
        self.hold()
        rec.update(t_end=self.t, H_end=self.steps[-1]["H_apex"])
        self.cycles.append(rec)
        return True

    def run(self):
        self.d_prev = np.zeros((self.fe.ngp, 2))
        F_gp, qv = self.q_at(self.U, self.state)
        self.last = dict(F_gp=F_gp, q=qv)
        if self.keep_U:
            self.U_hist.append(self.U.copy())
        self.frame("rest")
        self.program, self.n_done = [], 0
        for c, eps_pk in enumerate(self.peaks, start=1):
            self.cycle = c
            if not self.run_cycle(eps_pk):
                return

KEY_FRAMES = ("peak", "lift_off", "end")
CYCLE_KEYS = ("cycle", "eps_peak", "t_start", "t_contact", "eps_contact", "t_peak", "F_peak", "t_liftoff", "g_liftoff",
              "t_end", "H_end")


def envelope_eeq_gp(fe, mode):
    mats = fe.table.materials
    out = np.ones(len(mode))
    for k, m in enumerate(mats):
        sel = fe.mat_gp == k
        out[sel] = envelope_eeq(m, mode[sel])
    return out


# ======================================================================================================================
# Output
# ======================================================================================================================
def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def step_arrays(run):
    st = run.steps
    keys = ("t", "g", "eps", "F", "F_bottom", "cycle", "newton", "as_it", "as_ok", "depth", "n_top", "n_bot",
            "contact_half_width", "H_apex", "H_max", "Wext", "Wplaten") + run.FC.INFO_NAMES
    arr = {f"step_{k}": np.array([s[k] for s in st], float) for k in keys}
    arr["step_phase"] = np.array([s["phase"] for s in st])
    nh = max(len(s["hist"]) for s in st)
    hist = np.full((len(st), nh), np.nan)
    for i, s in enumerate(st):
        hist[i, :len(s["hist"])] = s["hist"]
    arr["step_res_hist"] = hist
    arr["step_tol"] = np.array([s["tol"] for s in st], float)
    arr["step_xB_by_mat"] = np.array([s["xB_by_mat"] for s in st], float)
    arr["step_xC_by_mat"] = np.array([s["xC_by_mat"] for s in st], float)
    arr["step_env"] = np.array([s["env"] for s in st], float)
    if run.fe.table.spring == "AB":
        arr["step_clamp_B"] = np.array([s["clamp_B"] for s in st], float)
        arr["step_clamp_C"] = np.array([s["clamp_C"] for s in st], float)
    return arr


def frame_arrays(run):
    fr = run.frames
    arr = {}
    for k in ("step", "t", "g", "eps", "F", "E_psi", "Wext", "cycle"):
        arr[f"frame_{k}"] = np.array([f[k] for f in fr], float)
    arr["frame_kind"] = np.array([f["kind"] for f in fr])
    arr["frame_E_psi_branch"] = np.array([f["E_psi_br"] for f in fr], float)
    arr["frame_E_D_branch"] = np.array([f["E_D"] for f in fr], float)
    arr["frame_contact"] = np.stack([f["contact"] for f in fr])
    arr["U"] = np.stack([f["U"] for f in fr])
    for k in ("e1_e", "emin_e", "eeq_e", "mode_e", "env_e", "lam3_e", "s1_e", "s2_e", "DB_e", "DC_e", "lvB_e", "lvC_e",
              "I1eB_e", "I1eC_e"):
        arr[k] = np.stack([f[k] for f in fr])
    gp_idx = [i for i, f in enumerate(fr) if "sigma_gp" in f]
    arr["gp_frames"] = np.array(gp_idx, int)
    for k in ("sigma_gp", "state_gp", "D_gp", "F_gp"):
        arr[k] = np.stack([fr[i][k] for i in gp_idx])
    key_idx = [i for i, f in enumerate(fr) if f["kind"] in KEY_FRAMES]
    arr["key_frames"] = np.array(key_idx, int)
    for k in ("psi_gp", "sigB_gp", "sigC_gp", "tau_gp", "I1e_gp"):
        arr["key_" + k] = np.stack([fr[i][k] for i in key_idx])
    return arr


def common_arrays(run, X, conn, cls_e, mats, info):
    return dict(X=X, conn=conn, class_elem=cls_e, mat_elem=run.fe.mat_elem, materials=np.array(mats),
                class_names=np.array(CLASSES), gauss_xy=run.fe.gauss_points(), w_gp=run.w_gp, rim=info["rim"],
                sym=info["sym"], apex_top=info["apex_top"], apex_bot=info["apex_bot"], R=R, D=D, thick=THICK,
                rate=RATE, eps_max=run.eps_max, peaks=np.array(run.peaks), deps=run.deps, hold=HOLD, n=info["n"],
                cycle_keys=np.array(CYCLE_KEYS),
                cycle_table=np.array([[c.get(k, np.nan) for k in CYCLE_KEYS] for c in run.cycles],
                                     float).reshape(-1, len(CYCLE_KEYS)),
                env_names=np.array(ENV_NAMES),
                envelope=np.array([[ENVELOPE[m][k] for k in ("tension", "plane_strain", "compression")]
                                   for m in mats]))


def save(case, run, X, conn, cls_e, mats, info, logbuf, out):
    out.mkdir(parents=True, exist_ok=True)
    arr = step_arrays(run)
    arr.update(frame_arrays(run))
    arr.update(common_arrays(run, X, conn, cls_e, mats, info))
    np.savez_compressed(out / f"crown_{case}.npz", **arr)
    lines = ["step,t_s,phase,platen_disp_mm,diametral_strain,force_coin_N,force_bottom_coin_N,coin_height_mm,"
             "contact_nodes_top,contact_nodes_bottom,contact_half_width_mm,newton_iterations,active_set_iterations,"
             "halvings_depth,ext_work_coin_mJ,cycle"]
    lines.append(f"0,0,rest,0,0,0,0,{D:.8f},1,0,0,0,0,0,0,1")
    for i, s in enumerate(run.steps):
        lines.append(f"{i + 1},{s['t']:.6f},{s['phase']},{s['g']:.8f},{s['eps']:.8f},{2 * s['F']:.8e},"
                     f"{2 * s['F_bottom']:.8e},{s['H_apex']:.8f},{s['n_top']},{s['n_bot']},"
                     f"{s['contact_half_width']:.6f},{s['newton']},{s['as_it']},{s['depth']},{2 * s['Wext']:.8e},"
                     f"{s['cycle']}")
    (out / f"crown_{case}_force.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / f"crown_{case}_log.txt").write_text("\n".join(logbuf) + "\n", encoding="utf-8")


def save_pilot(case, run, X, conn, cls_e, mats, info, out, replay=None):
    """Loading-leg pilot (--stop peak): steps, the displacement of every step, fields at the peak, NODE replay."""
    out.mkdir(parents=True, exist_ok=True)
    arr = step_arrays(run)
    arr.update(frame_arrays(run))
    arr.update(common_arrays(run, X, conn, cls_e, mats, info))
    arr["U_hist"] = np.array(run.U_hist)
    arr["t_hist"] = np.concatenate([[0.0], arr["step_t"]])
    if replay is not None:
        arr.update(replay)
    np.savez_compressed(out / f"crown_pilot_{case}.npz", **arr)


def envelope_lines(env, mats, label):
    lines = []
    for k, m in enumerate(mats):
        e = ENVELOPE[m]
        lines.append(f"   {label} {SHORT[m]}: largest tensile log strain {env[k, 0]:.3f} (tension data to "
                     f"{e['tension']:.2f}), largest compressive {env[k, 1]:.3f} (training to {e['compression']:.2f}), "
                     f"eps_eq / calibrated range: max {env[k, 2]:.2f}, 99th percentile {env[k, 3]:.2f}; I1 - 3 <= "
                     f"{env[k, 4]:.3f}; equivalent log strain rate <= {env[k, 5]:.3f} /s (training to "
                     f"{RATE_TRAIN_MAX} /s)")
    return lines


def summary(case, run, mats, wall):
    st = run.steps
    FC = run.FC
    F = np.array([s["F"] for s in st])
    cyc = np.array([s["cycle"] for s in st])
    lines = [f"== summary ({case}): {len(run.peaks)} cycle(s) to eps_d " + ", ".join(f"{p:g}" for p in run.peaks)]
    for rec in run.cycles or [dict(cycle=1)]:
        c = rec["cycle"]
        sel = np.where(cyc == c)[0]
        if not len(sel):
            continue
        k_pk = int(sel[np.argmax(F[sel])])
        s = st[k_pk]
        head = f"   cycle {c}: " if len(run.peaks) > 1 else "   "
        if c > 1 and "t_contact" in rec:
            lines.append(f"{head}the platen (from g = 0) meets the recovered coin at t {rec['t_contact']:.4f} s, eps_d "
                         f"{rec['eps_contact']:.6f}")
        lines.append(f"{head}peak force {2 * F[k_pk]:.5g} N (coin; nominal 2F / (pi D t) "
                     f"{2 * 2 * F[k_pk] / (math.pi * D * THICK):.4g} MPa) at t {s['t']:.3f} s, eps_d {s['eps']:.4f}; "
                     f"contact half-width {s['contact_half_width']:.3f} mm ({s['n_top']} top / {s['n_bot']} bottom rim "
                     f"nodes of the half)")
        lines += envelope_lines(s["env"], mats, f"{head.strip()} at the peak,".strip())
        if "g_liftoff" in rec:
            lo = [x for x in st if x["phase"] == "unload" and x["cycle"] == c]
            lines.append(f"{head}lift-off at eps_d {rec['g_liftoff'] / D:.5f} (bisection), t {rec['t_liftoff']:.3f} s; "
                         f"at the end of that step (eps_d {lo[-1]['eps']:.5f}) the coin's diametral strain (apex to "
                         f"apex) is {1 - lo[-1]['H_apex'] / D:.5f}")
        if "t_end" in rec:
            lines.append(f"{head}end of the free recovery: t {rec['t_end']:.3f} s, coin diametral strain "
                         f"{1 - rec['H_end'] / D:.5f} (apex to apex)")
    bal = max(abs(x["F"] - x["F_bottom"]) for x in st) / max(abs(F).max(), 1e-30)
    lines.append(f"   platen force balance |F_top - F_bottom| <= {bal:.1e} of the peak")
    for ph in ("approach", "load", "unload", "recovery"):
        nn = np.array([x["newton"] for x in st if x["phase"] == ph])
        aa = np.array([x["as_it"] for x in st if x["phase"] == ph])
        if len(nn):
            lines.append(f"   {ph}: {len(nn)} steps; element evaluations per step mean {nn.mean():.2f} (max {nn.max()}); "
                         f"active-set solves per step mean {aa.mean():.2f} (max {aa.max()}); "
                         f"steps accepted with an unsettled set {sum(1 for x in st if x['phase'] == ph and not x['as_ok'])}")
    lines.append(f"   steps halved: {sum(1 for x in st if x['depth'] > 0)} sub-steps from halving")
    lines.append(f"   local residual <= {max(x['res_B'] for x in st):.1e} (B), {max(x['res_C'] for x in st):.1e} (C); "
                 f"tau / cap_min <= {max(x['tau_over_cap'] for x in st):.3f}; max |T| / P_SCALE <= "
                 f"{max(x['T_over_PS'] for x in st):.4f}; SDIRK2 error indicator <= "
                 f"{max(max(x['err_B'], x['err_C']) for x in st):.1e}")
    xb = np.array([x["xB_by_mat"] for x in st]).max(0)
    xc = np.array([x["xC_by_mat"] for x in st]).max(0)
    if run.fe.table.spring == "AB":
        lines.append(f"   AB chain stretch over the locking stretch (clamp {FC.XCHAIN_MAX}): x_B <= "
                     + ", ".join(f"{SHORT[m]} {v:.6f}" for m, v in zip(mats, xb)) + "; x_C <= "
                     + ", ".join(f"{SHORT[m]} {v:.6f}" for m, v in zip(mats, xc))
                     + f"; Gauss points past the clamp: B {max(x['clamp_B'] for x in st)}, C "
                     f"{max(x['clamp_C'] for x in st)}")
    else:
        lines.append("   NODE I1e - 3 <= " + ", ".join(f"{SHORT[m]} B {b:.4f} C {c:.5f}" for m, b, c in zip(mats, xb, xc)))
    env = np.array([x["env"] for x in st]).max(0)
    lines += envelope_lines(env, mats, "whole run,")
    orders = []
    floor = 1e-12 * float(np.abs(F).max())
    for x in st:
        r = x["hist"]
        for k in range(1, len(r) - 1):
            if r[k + 1] > 1e3 * floor and r[k] < r[k - 1] and r[k + 1] < r[k]:
                orders.append(math.log(r[k + 1] / r[k]) / math.log(r[k] / r[k - 1]))
    if orders:
        lines.append(f"   Newton convergence order ({len(orders)} triples above the round-off floor): median "
                     f"{np.median(orders):.2f}, 10th percentile {np.percentile(orders, 10):.2f}")
    me = run.fe.mat_elem
    for f in run.frames:
        if f["kind"] in KEY_FRAMES:
            parts = []
            for k, m in enumerate(mats):
                sel = me == k
                Dm = (f["DB_e"] + f["DC_e"])[sel]
                parts.append(f"{SHORT[m]}: eps_1 {f['e1_e'][sel].mean():.4f} (max {f['e1_e'][sel].max():.4f}), "
                             f"sigma_1 {f['s1_e'][sel].mean():.4f} (max {f['s1_e'][sel].max():.4f}) MPa, "
                             f"D {Dm.mean():.4g} (max {Dm.max():.4g}) MPa")
            tag = f"{f['kind']}" + (f" {f['cycle']}" if len(run.peaks) > 1 else "")
            lines.append(f"   {tag} by material (element means): " + "; ".join(parts))
            Ein = f["E_psi"] + f["E_D"].sum()
            lines.append(f"   energy at {tag} (half coin): external work {f['Wext']:.6g} mJ; stored "
                         f"{f['E_psi']:.6g} (A {f['E_psi_br'][0]:.4g}, B {f['E_psi_br'][1]:.4g}, C "
                         f"{f['E_psi_br'][2]:.4g}); dissipated B {f['E_D'][0]:.6g}, C {f['E_D'][1]:.6g}; balance error "
                         f"{(f['Wext'] - Ein) / max(abs(f['Wext']), 1e-30):.2e} of the work")
    ev = int(sum(x["newton"] for x in st))
    lines.append(f"   wall time {wall:.0f} s ({wall / 60:.1f} min); {len(st)} steps; {ev} element evaluations")
    return lines


# ======================================================================================================================
# NODE replay of a pilot's kinematics (the NODE springs' range along the AB displacement history)
# ======================================================================================================================
def replay_node(FC, X, conn, mats, mat_e, U_hist, t_hist, log, n_sub=8):
    """Drive every Gauss point of a NODE model along the displacement history of an AB pilot (no equilibrium solve:
    the AB and NODE kinematics agree to about 2 % in the lion runs) and return the largest I1e - 3 of B and C per
    material, and per step."""
    table = FC.MaterialTable("NODE", mats)
    fe = FC.PlaneStressFE(X, conn, mat_e, table, kernel=FC.Kernel(table, n_sub=n_sub), thickness=THICK)
    state = fe.init_state()
    per_step = np.zeros((len(t_hist), len(mats), 2))
    T0 = time.perf_counter()
    for k in range(1, len(t_hist)):
        _, state, inf = fe.element_forces(U_hist[k], U_hist[k - 1], state, t_hist[k] - t_hist[k - 1])
        for m in range(len(mats)):
            sel = fe.mat_gp == m
            per_step[k, m] = inf[sel][:, 4:6].max(0)
    log(f"   NODE replay of {len(t_hist) - 1} steps in {time.perf_counter() - T0:.0f} s: I1e - 3 <= "
        + ", ".join(f"{SHORT[m]} B {per_step[:, i, 0].max():.4f} C {per_step[:, i, 1].max():.5f}"
                    for i, m in enumerate(mats)))
    return dict(node_replay_I1em3=per_step)


# ======================================================================================================================
# Preview figure (geometry, mesh, program; strain states of the pilots if given)
# ======================================================================================================================
def gauss_F_np(X, conn, U):
    """Deformation gradient (2 x 2) at the 2 x 2 Gauss points of every element (numpy; the core's formula)."""
    g = 1.0 / math.sqrt(3.0)
    gp = np.array([[-g, -g], [g, -g], [g, g], [-g, g]])
    DN = np.array([0.25 * np.array([[-(1 - e), -(1 - x)], [(1 - e), -(1 + x)], [(1 + e), (1 + x)],
                                    [-(1 + e), (1 - x)]]) for x, e in gp])
    J0 = np.einsum("gai,eaj->egij", DN, X[conn])
    dNdX = np.einsum("gaj,egij->egai", DN, np.linalg.inv(J0))
    Ue = U.reshape(-1, 2)[conn]
    return (np.eye(2)[None, None] + np.einsum("eai,egaj->egij", Ue, dNdX)).reshape(-1, 2, 2)


def pilot_state(d, eps):
    """(U, eps_d of the step, top and bottom contact rim nodes, step index) of a pilot at the step nearest to eps."""
    e = np.concatenate([[0.0], d["step_eps"]])
    k = int(np.argmin(np.abs(e - eps)))
    U = d["U_hist"][k]
    y = d["X"][:, 1] + U[1::2]
    rim = d["rim"]
    top = rim[y[rim] >= (R - e[k] * D) - 1e-7]
    bot = rim[y[rim] <= -R + 1e-7]
    return U, e[k], top, bot, k


VIEW = (52.0, 17.0)         # preview sketch: rotation about the vertical, elevation [deg]


def _view(p, beta=VIEW[0], alpha=VIEW[1]):
    """Orthographic view of world points (..., 3) (coin plane x-y, thickness z), turned by beta about the vertical and
    seen from alpha above: screen (u, v) and depth w (larger = nearer)."""
    b, a = math.radians(beta), math.radians(alpha)
    p = np.asarray(p, float)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    z1 = -x * math.sin(b) + z * math.cos(b)
    return x * math.cos(b) + z * math.sin(b), y * math.cos(a) - z1 * math.sin(a), y * math.sin(a) + z1 * math.cos(a)


def _cam(beta=VIEW[0], alpha=VIEW[1]):
    b, a = math.radians(beta), math.radians(alpha)
    return np.array([-math.sin(b) * math.cos(a), math.sin(a), math.cos(b) * math.cos(a)])


def _shade(color, f):
    from matplotlib.colors import to_rgb
    c = np.array(to_rgb(color))
    return tuple(np.clip(c * f, 0, 1)) if f <= 1 else tuple(np.clip(c + (1 - c) * (f - 1), 0, 1))


def preview(pilot_dir=None, out=FIGS / "crown_preview.png"):
    """The preview: a the test in 3D (to scale); b the 2D model (half coin, symmetry, platens, contact); c mesh detail;
    d the load program; e, f the strain states at the peak of the two mappings against the calibrated range (from the
    AB loading pilots in pilot_dir, if there)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
    import fem_figures as FF
    import fem_core as FC
    FF.style()

    X, conn, cls_e, mats, mat_e, info = coin_layout("m20", "A95crown")
    fill = {"A95 Grey": FF.MAT_FILL["A95 Grey"], "A30 Black": FF.MAT_FILL["A30 Black"]}
    dot = {"A95 Grey": FF.PLATE_COL["A95"], "A30 Black": FF.PLATE_COL["A30"]}
    DARK = FF.DARK
    PLATEN = "#A9A9A9"
    CONTACT = "#C8471E"
    pilots, dry = {}, None
    if pilot_dir:
        for mapping in MAPPINGS:
            p = Path(pilot_dir) / f"crown_pilot_{mapping}_AB_m20.npz"
            if p.exists():
                pilots[mapping] = dict(np.load(p, allow_pickle=False))
        p = Path(pilot_dir) / "crown_A95crown_AB_m10_dry.npz"
        if p.exists():
            dry = dict(np.load(p, allow_pickle=False))

    def colors(mapping):
        return np.array([fill[MAPPINGS[mapping][CLASSES[c]]] for c in cls_e])

    def full_coin(ax, mapping, edges=False, lw=0.12, z=1):
        cols = colors(mapping)
        ax.add_collection(PolyCollection(X[conn] * np.array([-1.0, 1.0]), facecolors=cols, edgecolors=cols,
                                         linewidths=0.2, zorder=z))
        ax.add_collection(PolyCollection(X[conn], facecolors=cols, edgecolors="white" if edges else cols,
                                         linewidths=lw if edges else 0.2, zorder=z))

    fig = plt.figure(figsize=(10.4, 7.1))
    gs = fig.add_gridspec(2, 3, left=0.07, right=0.985, bottom=0.085, top=0.955, wspace=0.30, hspace=0.34)
    th = np.linspace(0.0, 2.0 * np.pi, 361)

    # ---- (a) the test, drawn in 3D to scale ------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    cam = _cam()
    light = np.array([-0.35, 0.75, 0.55])
    light /= np.linalg.norm(light)
    pw, ph, pd = 34.0, 3.0, 11.0
    t2 = 0.5 * THICK

    def box(y0, y1):
        lim = ((-pw / 2, pw / 2), (y0, y1), (-pd / 2, pd / 2))
        faces = []
        for axis in range(3):
            o = [i for i in range(3) if i != axis]
            for side in (0, 1):
                n = np.zeros(3)
                n[axis] = 1.0 if side else -1.0
                quad = []
                for a_, b_ in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = np.zeros(3)
                    p[axis], p[o[0]], p[o[1]] = lim[axis][side], lim[o[0]][a_], lim[o[1]][b_]
                    quad.append(p)
                faces.append((np.array(quad), n))
        return faces

    def draw_faces(faces, base, z):
        vis = [(q, n) for q, n in faces if n @ cam > 1e-9]
        vis.sort(key=lambda qn: _view(qn[0].mean(0))[2])
        for q, n in vis:
            u, v, _ = _view(q)
            ax.add_patch(Polygon(np.stack([u, v], 1), closed=True, facecolor=_shade(base, 0.62 + 0.45 * max(n @ light, 0)),
                                 edgecolor=DARK, lw=0.6, zorder=z))

    draw_faces(box(-R - ph, -R), PLATEN, 1)
    band, bcol = [], []
    for i in range(360):
        tm = 0.5 * (th[i] + th[i + 1])
        n = np.array([math.cos(tm), math.sin(tm), 0.0])
        if n @ cam <= 0:
            continue
        c0, s0, c1, s1 = R * math.cos(th[i]), R * math.sin(th[i]), R * math.cos(th[i + 1]), R * math.sin(th[i + 1])
        u, v, _ = _view(np.array([[c0, s0, -t2], [c1, s1, -t2], [c1, s1, t2], [c0, s0, t2]]))
        band.append(np.stack([u, v], 1))
        bcol.append(_shade(fill["A30 Black"], 0.50 + 0.40 * max(n @ light, 0)))
    ax.add_collection(PolyCollection(band, facecolors=bcol, edgecolors=bcol, linewidths=0.3, zorder=2))
    cols = colors("A95crown")
    face = []
    for sgn in (-1.0, 1.0):
        P = np.concatenate([X[conn] * np.array([sgn, 1.0]), np.full(conn.shape + (1,), t2)], -1)
        u, v, _ = _view(P)
        face.append(np.stack([u, v], -1))
    ax.add_collection(PolyCollection(np.concatenate(face), facecolors=np.concatenate([cols, cols]),
                                     edgecolors=np.concatenate([cols, cols]), linewidths=0.25, zorder=3))
    u, v, _ = _view(np.stack([R * np.cos(th), R * np.sin(th), np.full_like(th, t2)], 1))
    ax.plot(u, v, color=DARK, lw=0.6, zorder=4)
    draw_faces(box(R, R + ph), PLATEN, 5)
    u0, v0, _ = _view(np.array([[0.0, R + ph + 9.0, 0.0], [0.0, R + ph + 0.8, 0.0]]))
    ax.add_patch(FancyArrowPatch((u0[0], v0[0]), (u0[1], v0[1]), arrowstyle="-|>", mutation_scale=14, color=DARK,
                                 lw=1.4, zorder=6))
    ax.text(u0[0] + 1.4, 0.5 * (v0[0] + v0[1]) + 1.2, r"$g(t)$", fontsize=12, va="center", ha="left", color=DARK)
    for xyz, txt, off in (((5.5, -2.0, t2), "A95", (17.5, -8.0)), ((-10.0, -14.0, t2), "A30", (-18.5, -19.5))):
        u, v, _ = _view(np.array(xyz))
        ax.annotate(txt, xy=(float(u), float(v)), xytext=off, fontsize=11.5, color=DARK, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=DARK, lw=0.8, shrinkA=2, shrinkB=0), zorder=7)
    u, v, _ = _view(np.array([R * math.cos(math.radians(160)), R * math.sin(math.radians(160)), 0.0]))
    ax.annotate(f"t = {THICK:g} mm", xy=(float(u), float(v)), xytext=(-21.0, 10.0), fontsize=10.5, color=DARK,
                ha="center", va="center", arrowprops=dict(arrowstyle="-", color=DARK, lw=0.8, shrinkA=2, shrinkB=0),
                zorder=7)
    ax.text(12.5, 13.0, f"D = {D:g} mm", fontsize=10.5, color=DARK, ha="left", va="center")
    ax.set_xlim(-26.5, 26.5)
    ax.set_ylim(-27.0, 31.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("a", loc="left", fontweight="bold")

    # ---- (b) the 2D model: half coin, symmetry, platens, contact -------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    full_coin(ax, "A95crown", edges=True)
    ax.plot(R * np.cos(th), R * np.sin(th), color=DARK, lw=0.7, zorder=3)
    ax.plot([0, 0], [-R, R], color=DARK, lw=1.0, ls=(0, (4, 2.5)), zorder=4)
    ax.text(-0.8, -15.3, r"$u_1 = 0$", fontsize=10.5, ha="right", va="center", color=DARK, zorder=6)
    ax.text(-15.6, R + 1.0, "frictionless", fontsize=10, ha="right", va="center", color=DARK)
    pw2, ph2 = 30.0, 2.0
    ax.add_patch(Rectangle((-pw2 / 2, R), pw2, ph2, facecolor=PLATEN, edgecolor=DARK, lw=0.7, zorder=5))
    ax.add_patch(Rectangle((-pw2 / 2, -R - ph2), pw2, ph2, facecolor=PLATEN, edgecolor=DARK, lw=0.7, zorder=5))
    ax.add_patch(FancyArrowPatch((0, R + ph2 + 5.0), (0, R + ph2 + 0.3), arrowstyle="-|>", mutation_scale=12,
                                 color=DARK, lw=1.2, zorder=6))
    ax.text(1.0, R + ph2 + 2.8, r"$g(t)$", fontsize=11.5, va="center", ha="left", color=DARK)
    ax.add_patch(Polygon([[0, -R], [-1.0, -R - 1.7], [1.0, -R - 1.7]], closed=True, facecolor="white",
                         edgecolor=DARK, lw=0.8, zorder=7))
    cand = np.concatenate([info["cand_top"], info["cand_bot"]])
    ax.plot(X[cand, 0], X[cand, 1], "o", ms=1.6, color=CONTACT, zorder=6)
    if "A95crown" in pilots:
        _, e_pk, top, bot, _ = pilot_state(pilots["A95crown"], EPS_MAX["A95crown"])
        for nodes in (top, bot):
            ang = np.arctan2(X[nodes, 1], X[nodes, 0])
            if len(ang):
                a_ = np.linspace(ang.min(), ang.max(), 50)
                for sgn in (-1, 1):
                    ax.plot(sgn * R * np.cos(a_), R * np.sin(a_), color=CONTACT, lw=3.2, solid_capstyle="butt",
                            zorder=6)
        a_top = np.arctan2(X[top, 1], X[top, 0]).min()
        ax.annotate(f"contact at\n$\\varepsilon_d$ = {e_pk:.2f}", xy=(R * math.cos(a_top), R * math.sin(a_top)),
                    xytext=(18.0, 24.5), fontsize=10, color=CONTACT, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=CONTACT, lw=0.8, shrinkA=1, shrinkB=2))
    ax.text(R + 0.8, -R + 1.5, f"{len(conn)} Q1\n(half)", fontsize=10, ha="left", va="center", color=DARK)
    ax.set_xlim(-25.0, 25.0)
    ax.set_ylim(-25.5, 29.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("b", loc="left", fontweight="bold")

    # ---- (c) mesh detail --------------------------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    ax.add_collection(PolyCollection(X[conn], facecolors=colors("A95crown"), edgecolors=DARK, linewidths=0.3,
                                     zorder=1))
    ax.plot(X[info["cand_top"], 0], X[info["cand_top"], 1], "o", ms=2.8, color=CONTACT, zorder=4)
    ax.plot([0, 0], [-R, R], color=DARK, lw=1.0, ls=(0, (4, 2.5)), zorder=3)
    ax.set_xlim(-0.4, 12.4)
    ax.set_ylim(7.8, 20.6)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ [mm]")
    ax.set_ylabel(r"$y$ [mm]")
    FF.despine(ax)
    ax.set_title("c", loc="left", fontweight="bold")

    # ---- (d) the load program ----------------------------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    eps_main = EPS_MAX["A95crown"]
    lam, t, ends = FC.load_program([1.0, 1.0 - eps_main, 1.0 - EPS_FLOOR], RATE, dlam=DEPS)
    if dry is not None:
        ph_ = dry["step_phase"]
        ts, es, Hs = dry["step_t"], dry["step_eps"], dry["step_H_apex"]
        k_lo = int(np.where(ph_ == "unload")[0][-1])            # the step that lost contact
        t_lo, e_lo = ts[k_lo - 1], es[k_lo - 1]                 # the last step with contact
        tt, ee = np.concatenate([[0.0], ts[:k_lo]]), np.concatenate([[0.0], es[:k_lo]])
        rec = np.where(ph_ == "recovery")[0]
        tr = np.concatenate([[t_lo], ts[rec]])
        er = np.concatenate([[e_lo], 1.0 - Hs[rec] / D])
        t_free = t_lo
    else:
        lam_u = 1.0 - lam
        tt, ee = t, lam_u
        t_free = t[-1]
        tr = er = None
    t_end = t_free + HOLD
    ax.axvspan(t_free, t_end, color="#EFEFEF", zorder=0, lw=0)
    ax.plot(tt, ee, color=DARK, lw=1.6, zorder=3)
    ax.plot(tt, ee, "o", ms=1.3, color=DARK, zorder=4)
    if tr is not None:
        ax.plot(tr, er, color=CONTACT, lw=1.6, zorder=3)
        ax.plot([t_lo], [e_lo], "o", ms=5.5, mfc="white", mec=DARK, mew=1.2, zorder=5)
        ax.annotate("lift-off", xy=(t_lo, e_lo), xytext=(t_lo + 9.0, e_lo + 0.035), fontsize=10.5, color=DARK,
                    ha="left", va="center", arrowprops=dict(arrowstyle="-", color=DARK, lw=0.7, shrinkA=1, shrinkB=4))
        ax.text(t_end - 1.0, er[-1] + 0.010, "coin", fontsize=10.5, color=CONTACT, ha="right", va="bottom")
    ax.text(0.5 * (t_free + t_end), 0.80 * eps_main, f"free recovery\n{HOLD:g} s", fontsize=10.5, ha="center",
            va="center", color=DARK)
    ax.text(t[ends[1]] + 1.0, eps_main + 0.004, "platen", fontsize=10.5, ha="left", va="bottom", color=DARK)
    ax.text(0.62 * t[ends[1]] + 0.6, 0.40 * eps_main, f"{RATE:g} s$^{{-1}}$", fontsize=10.5, ha="left", va="center",
            color=DARK)
    ax.set_xlim(0, t_end + 1.0)
    ax.set_ylim(0, eps_main * 1.25)
    ax.set_xlabel(r"$t$ [s]")
    ax.set_ylabel(r"$\varepsilon_d$")
    FF.despine(ax)
    ax.set_title("d", loc="left", fontweight="bold")

    # ---- (e, f) the strain states at the peak against the calibrated range -------------------------------------------
    m_axis = np.linspace(-1.0, 1.0, 201)
    for j, mapping in enumerate(MAPPINGS):
        ax = fig.add_subplot(gs[1, 1 + j])
        mp = MAPPINGS[mapping]
        order = ("A30 Black", "A95 Grey")
        for mname in order:
            ax.plot(m_axis, envelope_eeq(mname, m_axis), color=dot[mname], lw=1.6, zorder=3)
            ax.text(1.04, envelope_eeq(mname, 1.0) + (0.05 if mname == "A95 Grey" else -0.05), SHORT[mname],
                    color=dot[mname], fontsize=10.5, ha="left", va="center", clip_on=False)
        if mapping in pilots:
            d = pilots[mapping]
            U, e_pk, _, _, _ = pilot_state(d, EPS_MAX[mapping])
            E, mode, eeq, _ = principal_log(gauss_F_np(d["X"], d["conn"], U))
            mat_gp = np.repeat(d["mat_elem"], 4)
            mats_d = [str(m) for m in d["materials"]]
            for mname in order:
                sel = mat_gp == mats_d.index(mname)
                ax.scatter(mode[sel], eeq[sel], s=2.0, color=dot[mname], alpha=0.35, lw=0, zorder=2, rasterized=True)
                r = eeq[sel] / envelope_eeq(mname, mode[sel])
                i = int(np.argmax(r))
                xm, ym = float(mode[sel][i]), float(eeq[sel][i])
                ax.plot(xm, ym, "o", ms=5.5, mfc="none", mec=dot[mname], mew=1.2, zorder=4)
                ax.annotate(f"{r[i]:.2f}", xy=(xm, ym), xytext=(xm + (0.22 if xm < 0.45 else -0.22), ym + 0.12),
                            fontsize=10, color=dot[mname], ha="center", va="center",
                            arrowprops=dict(arrowstyle="-", color=dot[mname], lw=0.7, shrinkA=1, shrinkB=3))
        ax.set_xlim(-1.08, 1.36)
        ax.set_ylim(0, 1.3)
        ax.set_xticks([-1, 0, 1])
        ax.set_xticklabels(["tension", "plane\nstrain", "compression"])
        ax.set_ylabel(r"$\varepsilon_{eq}$")
        FF.despine(ax)
        ax.set_title("ef"[j], loc="left", fontweight="bold")
        ins = ax.inset_axes([0.0, 0.67, 0.29, 0.33])
        full_coin(ins, mapping)
        ins.plot(R * np.cos(th), R * np.sin(th), color=DARK, lw=0.5)
        ins.set_xlim(-R - 0.5, R + 0.5)
        ins.set_ylim(-R - 0.5, R + 0.5)
        ins.set_aspect("equal")
        ins.axis("off")
        ax.text(0.27, 0.835, f"crown {SHORT[mp['crown']]}, disk {SHORT[mp['disk']]}\n$\\varepsilon_d$ = "
                f"{EPS_MAX[mapping]:g}", transform=ax.transAxes, fontsize=10, color=DARK, ha="left", va="center")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ======================================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mapping", default="A95crown", choices=tuple(MAPPINGS))
    ap.add_argument("--spring", default="NODE", choices=("AB", "NODE"))
    ap.add_argument("--mesh", default="m20", choices=tuple(MESHES))
    ap.add_argument("--n-sub", type=int, default=8)
    ap.add_argument("--peaks", type=float, nargs="+", default=None,
                    help="peak diametral strain of each load-unload cycle (default PROGRAMS[mapping])")
    ap.add_argument("--deps", type=float, default=DEPS)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--gp-frames", default="key", choices=("key", "all"))
    ap.add_argument("--pilot", type=int, default=0, help="run N steps and stop (no output files)")
    ap.add_argument("--stop", default=None, choices=("peak",), help="loading leg only (pilot NPZ to --out)")
    ap.add_argument("--replay", default=None, choices=("NODE",), help="with --stop peak: NODE springs along the run")
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--pilot-dir", default=None)
    a = ap.parse_args()
    if a.peaks is None:
        a.peaks = list(PROGRAMS[a.mapping])
    if a.preview:
        print(f"written {preview(a.pilot_dir)}", flush=True)
        return
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    import fem_core as FC
    import fem_lion as FL
    out = Path(a.out)
    case = f"{a.mapping}_{a.spring}_{a.mesh}" + (f"_{a.suffix}" if a.suffix else "")
    logbuf = []
    quiet = bool(a.pilot) or a.stop == "peak"
    if not quiet:
        out.mkdir(parents=True, exist_ok=True)
    live = None if quiet else open(out / f"crown_{case}_log.txt", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logbuf.append(msg)
        if live:
            live.write(msg + "\n")
            live.flush()

    X, conn, cls_e, mats, mat_e, info = coin_layout(a.mesh, a.mapping)
    log(f"FE crown coin, case {case}; written by fem_crown.py on {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"   code md5: fem_crown {_md5(__file__)}, fem_core {_md5(FC.__file__)}, fem_lion {_md5(FL.__file__)}, "
        f"ls_models {_md5(FC.LM.__file__)}, ls_node {_md5(FC.LN.__file__)}; jax {FC.jax.__version__}, x64; "
        f"{platform.processor()}, {os.cpu_count()} logical cores")
    log(f"   coin D {D:g} mm, thickness {THICK:g} mm, plane stress; half model x >= 0 (u1 = 0 on x = 0); O-grid n = "
        f"{info['n']}: {len(conn)} Q1 elements, {4 * len(conn)} Gauss points, {2 * len(X)} dofs, edges "
        f"{info['edge_min']:.3f}-{info['edge_max']:.3f} mm; crown {int(cls_e.sum())} elements "
        f"({100 * info['crown_frac']:.1f} % of the elements); mapping {info['map']}")
    log(f"   platens: rigid, frictionless, active set over {len(info['cand_top'])} + {len(info['cand_bot'])} rim nodes "
        f"(|y| > R sin {CAND_DEG:g} deg; penetration tolerance {PEN_TOL:g} mm); bottom platen fixed, its apex node "
        f"pinned (u2 = 0); top platen g(t)")
    log(f"   program: {len(a.peaks)} load-unload cycle(s), eps_d = g / D at {RATE:g} /s to "
        + " and then ".join(f"{p:g}" for p in a.peaks)
        + f" (d eps {a.deps:g}, grading {FC.H_MIN:g} s x {FC.RATIO:g} after each start of contact and each "
        f"reversal), each unloaded at {RATE:g} /s to lift-off (zero force) and followed by {HOLD:g} s of free recovery "
        f"(steps {HOLD_H0:g} s x {HOLD_RATIO:g} up to {HOLD_HMAX:g} s); a later cycle starts with the platen back at "
        f"g = 0, which meets the recovered coin on its way down; springs {a.spring}; SDIRK2 with {a.n_sub} substeps")
    table = FC.MaterialTable(a.spring, mats)
    t0 = time.perf_counter()
    fe = FC.PlaneStressFE(X, conn, mat_e, table, kernel=FC.Kernel(table, n_sub=a.n_sub), thickness=THICK)
    run = CoinRun(fe, info, log, FC, FL, peaks=a.peaks, deps=a.deps, gp_frames=(a.gp_frames == "all"),
                  pilot=a.pilot, stop=a.stop, keep_U=(a.stop == "peak"))
    run.run()
    wall = time.perf_counter() - t0
    if a.pilot:
        st = run.steps
        for s in st:
            log(f"   pilot step: t {s['t']:.5f} s, eps_d {s['eps']:.6f}, F {2 * s['F']:.5e} N (coin), F_bottom "
                f"{2 * s['F_bottom']:.5e} N, contact nodes {s['n_top']}/{s['n_bot']}, active-set solves {s['as_it']}, "
                f"element evaluations {s['newton']}, residuals {['%.1e' % r for r in s['hist']]} (tol {s['tol']:.1e})")
        log(f"pilot: {len(st)} steps in {wall:.1f} s (incl. compilation)")
        return
    if a.stop == "peak":
        for ln in summary(case, run, mats, wall):
            log(ln)
        rep = None
        if a.replay:
            rep = replay_node(FC, X, conn, mats, mat_e, np.array(run.U_hist),
                              np.concatenate([[0.0], [s["t"] for s in run.steps]]), log, n_sub=a.n_sub)
        save_pilot(case, run, X, conn, cls_e, mats, info, out, rep)
        (out / f"crown_pilot_{case}_log.txt").write_text("\n".join(logbuf) + "\n", encoding="utf-8")
        print(f"written {out / ('crown_pilot_' + case)}.npz / _log.txt", flush=True)
        return
    for ln in summary(case, run, mats, wall):
        log(ln)
    if live:
        live.close()
    save(case, run, X, conn, cls_e, mats, info, logbuf, out)
    print(f"written {out / ('crown_' + case)}.npz / _force.csv / _log.txt", flush=True)


if __name__ == "__main__":
    main()
